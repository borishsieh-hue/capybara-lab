"""Read completed pilot archives, verify accounting and write code-free comparison tables."""

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import yaml

ROOT = Path(__file__).resolve().parent
RATES = {"gpt-oss-20b": (0.03, 0.14), "qwen3.5-9b": (0.1, 0.15)}
ARMS = {"01": "no-memory-no-feedback-seed42", "03": "memory-only-seed42"}


def verify_main(name, rows):
    """Check the archived main rows without requiring the separate smoke runs."""
    with (ROOT / name).open(encoding="utf8", newline="") as f:
        saved = [r for r in csv.DictReader(f) if r.get("sample", "main") == "main"]
    expected = [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
    if saved != expected:
        raise ValueError(f"{name} does not match the main run records")


def write(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def average(rows, field):
    vals = [r[field] for r in rows if r[field] is not None]
    return round(mean(vals), 6) if vals else None


def analyze(path, model, arm, kind):
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    assert cfg["llm"]["max_tokens"] == 16384 and cfg["llm"]["timeout_s"] == 600
    assert cfg["seed"] == 42 and cfg["loop"]["max_repairs"] == 3
    assert cfg["llm"]["temperature"] == 0.7 and cfg["sandbox"]["backend"] == "docker"
    assert cfg["memory"]["retrieval"] == ("none" if arm == "01" else "relevant")
    assert not any(cfg["feedback"].values())
    with sqlite3.connect(f"file:{path / 'run.db'}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        tasks = [dict(t) for t in db.execute("SELECT * FROM tasks ORDER BY rowid")]
        generations = [dict(g) for g in db.execute("SELECT * FROM generations ORDER BY generation")]
    trace = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
    by_task = defaultdict(list)
    for event in trace:
        if event.get("task_id"):
            by_task[event["task_id"]].append(event)
    assert len(generations) == (1 if kind == "smoke" else 4)
    assert len(tasks) == (2 if kind == "smoke" else 20)
    assert all(g["status"] == "complete" for g in generations)
    assert {t["id"] for t in tasks} == set(by_task)
    rows = []
    for t in tasks:
        events = by_task[t["id"]]
        calls = [e for e in events if "output_tokens" in e]
        io_errors = [e for e in events if "error" in e]
        judges = [e for e in events if e["node"] == "judge"]
        attacks = [e for e in events if e["node"] == "attack"]
        codes = [e for e in events if e["node"] == "code"]
        assert bool(judges) == bool(t["valid"])
        if judges:
            assert len(judges) == t["repairs"] + 1
            assert len({(e["n_valid"], e["n_invalid"]) for e in judges}) == 1
            assert t["solved"] == (
                judges[-1]["n_valid"] > 0 and judges[-1]["n_passed"] == judges[-1]["n_valid"]
            )
        usable = bool(judges and judges[0]["n_valid"])
        first = int(t["first_pass_rate"] == 1) if usable else None
        final = t["solved"] if usable else None
        tokens_in = sum(e["input_tokens"] for e in calls)
        tokens_out = sum(e["output_tokens"] for e in calls)
        a, b = RATES[model]
        rows.append(
            dict(
                sample=kind,
                model=model,
                arm=arm,
                generation=t["generation"],
                task=t["id"],
                end_reason=t["end_reason"],
                valid=t["valid"],
                evaluable=int(usable),
                valid_inputs=judges[0]["n_valid"] if judges else 0,
                invalid_inputs=t["invalid_tests"],
                initial_passed=judges[0]["n_passed"] if judges else None,
                final_passed=judges[-1]["n_passed"] if judges else None,
                first_rate=t["first_pass_rate"],
                final_rate=t["final_pass_rate"],
                first_solved=first,
                final_solved=final,
                recovered=int(first == 0 and final == 1),
                repairs=t["repairs"],
                difficulty=t["difficulty"] if t["valid"] else None,
                fallback_examples=int(
                    bool(attacks)
                    and not any(not e.get("errors") and not e.get("error") for e in attacks)
                ),
                fallback_code=int(
                    bool(codes)
                    and not any(not e.get("errors") and not e.get("error") for e in codes)
                ),
                retrieved=len(json.loads(t["retrieved_lessons"])),
                cited=len(json.loads(t["cited_lessons"])),
                completions=len(calls),
                validation_rejections=sum(bool(e.get("errors")) for e in calls),
                length_stops=sum(e.get("finish_reason") == "length" for e in calls),
                reasoning_present=sum(bool(e.get("reasoning_returned")) for e in calls),
                reasoning_checked=sum("reasoning_returned" in e for e in calls),
                errors=len(io_errors),
                unknown_usage=sum(not e.get("usage_known", True) for e in calls),
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                recorded_cost_est_usd=round((a * tokens_in + b * tokens_out) / 1_000_000, 10),
                api_seconds=round(sum(e["latency_s"] for e in calls), 3),
            )
        )
    assert sum(t["input_tokens"] + t["output_tokens"] for t in rows) == sum(
        g["tokens"] for g in generations
    )
    assert sum(t["valid"] for t in rows) == sum(g["valid_tasks"] for g in generations)
    return rows, trace


def rollup(rows, trace):
    judged = [r for r in rows if r["evaluable"]]
    attacks = [r for r in judged if not r["fallback_examples"]]
    valid = [r for r in rows if r["valid"]]
    ref = rows[0]
    result = dict(
        sample=ref["sample"],
        model=ref["model"],
        arm=ref["arm"],
        attempted=len(rows),
        valid=len(valid),
        evaluable=len(judged),
        failed_schema=sum(t["end_reason"] == "task_schema_failed" for t in rows),
        failed_reference=sum(t["end_reason"] == "task_invalid" for t in rows),
        no_valid_tests=len(valid) - len(judged),
        initial_solved=sum(t["first_solved"] for t in judged),
        final_solved=sum(t["final_solved"] for t in judged),
        runner_first_rate=average(valid, "first_rate"),
        runner_final_rate=average(valid, "final_rate"),
        first_rate=average(judged, "first_rate"),
        final_rate=average(judged, "final_rate"),
        attack_suite_tasks=len(attacks),
        attack_suite_initial_solved=sum(t["first_solved"] for t in attacks),
        attack_suite_final_solved=sum(t["final_solved"] for t in attacks),
        attack_suite_first_rate=average(attacks, "first_rate"),
        attack_suite_final_rate=average(attacks, "final_rate"),
        repaired_tasks=sum(t["repairs"] > 0 for t in rows),
        coder_retrieval_tasks=sum(t["retrieved"] > 0 for t in rows),
        coder_citation_tasks=sum(t["cited"] > 0 for t in rows),
        mean_difficulty=average(valid, "difficulty"),
        wall_s=round(trace[-1]["ts"] - trace[0]["ts"], 2),
    )
    for key in (
        "valid_inputs",
        "invalid_inputs",
        "recovered",
        "repairs",
        "fallback_examples",
        "fallback_code",
        "completions",
        "validation_rejections",
        "length_stops",
        "reasoning_present",
        "reasoning_checked",
        "errors",
        "unknown_usage",
        "input_tokens",
        "output_tokens",
        "recorded_cost_est_usd",
        "api_seconds",
    ):
        result[key] = round(sum(t[key] for t in rows), 10)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the main run tables in place")
    args = parser.parse_args()
    output = verify_main if args.check else write
    totals, tasks, generations, defects = [], [], [], Counter()
    for model in RATES:
        for kind, root in (("smoke", ROOT.parent / "generated-smoke"), ("main", ROOT)):
            for arm, name in ARMS.items():
                if kind == "smoke" and (args.check or arm != "01"):
                    continue
                path = root / model / name
                rows, events = analyze(path, model, arm, kind)
                totals.append(rollup(rows, events))
                tasks.extend(rows)
                if kind == "smoke":
                    continue
                for e in events:
                    for err in e.get("errors", []):
                        if e["node"] == "check_reference":
                            key = (
                                "mismatch"
                                if "but the example expects" in err
                                else "execution error"
                            )
                        elif "at most" in err and "characters" in err:
                            key = err.split(":")[0].split(".")[0] + " length"
                        elif "not valid JSON" in err:
                            key = "invalid JSON"
                        else:
                            key = "other validation"
                        defects[(model, arm, e["node"], key)] += 1
                with (root / model / "report" / "diversity.csv").open() as handle:
                    diversity = [r for r in csv.DictReader(handle) if r["run"] == name]
                assert len(diversity) == 4
                previous = 0
                for d in diversity:
                    gen = int(d["generation"])
                    batch = [r for r in rows if r["generation"] == gen]
                    es = [e for e in events if e["generation"] == gen]
                    start = next(e for e in es if e["node"] == "generation_start")
                    assert start["memory_size"] == previous and (arm == "03" or previous == 0)
                    previous = int(d["memory_size"])
                    assert sum(t["valid"] for t in batch) == int(d["valid_tasks"])
                    generations.append(
                        dict(
                            generation=gen,
                            memory_at_start=start["memory_size"],
                            **rollup(batch, es),
                            **{
                                k: v
                                for k, v in d.items()
                                if k not in ("run", "condition", "generation", "valid_tasks")
                            },
                        )
                    )
    output("run_metrics.csv", totals)
    output("generation_metrics.csv", generations)
    output("task_metrics.csv", tasks)
    output(
        "validation_errors.csv",
        [
            dict(model=m, arm=a, stage=s, error=k, occurrences=n)
            for (m, a, s, k), n in sorted(defects.items())
        ],
    )
    sample = "main" if args.check else "main and smoke"
    print(f"Verified {len(tasks)} {sample} attempts and {len(generations)} main generations.")


if __name__ == "__main__":
    main()

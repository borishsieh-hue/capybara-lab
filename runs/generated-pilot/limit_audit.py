"""Replay only character-limit failures offline. No provider calls or changes to the run DB."""

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

import yaml
from pydantic import Field, ValidationError

from capylab.config import SandboxConfig
from capylab.judge import check_reference
from capylab.llm.structured import extract_json
from capylab.sandbox import DockerSandbox
from capylab.schemas import Example, TaskSpec
from capylab.validation import validate_task

ROOT = Path(__file__).resolve().parent


class Rationale400(TaskSpec):
    rationale: str = Field(default="", max_length=400)


class LongerExample(Example):
    why: str = Field(default="", max_length=240)


class DoubleExplanation(Rationale400):
    description: str = Field(min_length=10, max_length=1200)
    examples: list[LongerExample] = Field(min_length=2, max_length=4)


def audit(directory, docker):
    config = yaml.safe_load((directory / "config.yaml").read_text())
    sandbox = DockerSandbox(SandboxConfig.model_validate(config["sandbox"])) if docker else None
    with sqlite3.connect(f"file:{directory / 'run.db'}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        tasks = db.execute("SELECT * FROM tasks ORDER BY rowid").fetchall()
        lessons = db.execute(
            "SELECT id, approved_generation FROM lessons WHERE approved_generation IS NOT NULL"
        ).fetchall()
    trace = [
        json.loads(line)
        for line in (directory / "trace.jsonl").read_text().splitlines()
        if line.endswith("}")
    ]
    ranges = {
        e["generation"]: tuple(e["difficulty_range"])
        for e in trace
        if e["node"] == "generation_start"
    }
    history = []
    for t in tasks:
        gen = t["generation"]
        ids = {r["id"] for r in lessons if r["approved_generation"] < gen} | {
            f"D{i}" for i in range(10)
        }
        for e in trace:
            if (
                e["node"] != "propose"
                or e["task_id"] != t["id"]
                or not any("characters" in s for s in e.get("errors", []))
            ):
                continue
            fields = sorted(
                set(s.split(":")[0].split(".")[0] for s in e["errors"] if "characters" in s)
            )
            record = dict(
                model=directory.parent.name,
                arm="03" if directory.name.startswith("memory") else "01",
                task=t["id"],
                generation=gen,
                attempt=e["attempt"],
                actual_valid=t["valid"],
                actual_end=t["end_reason"],
                fields="|".join(fields),
                complete=int(len(e["output"]) < 4000),
                rationale_400=None,
                double_explanation=None,
                semantic_ok=None,
                reference_ok=None,
            )
            if record["complete"]:
                parsed = extract_json(e["output"])
                for label, schema in (
                    ("rationale_400", Rationale400),
                    ("double_explanation", DoubleExplanation),
                ):
                    try:
                        candidate = schema.model_validate(parsed)
                    except ValidationError:
                        record[label] = 0
                    else:
                        record[label] = 1
                if record["double_explanation"]:
                    errors = validate_task(
                        candidate,
                        difficulty_range=ranges[gen],
                        known_lesson_ids=ids,
                        past_descriptions=history,
                        forced_skill=None,
                    )
                    record["semantic_ok"] = int(not errors)
                    if sandbox and not errors:
                        issues = check_reference(candidate, sandbox)
                        if any("docker failed" in s.lower() for s in issues):
                            raise RuntimeError("Docker sandbox failed")
                        record["reference_ok"] = int(not issues)
            yield record
        if t["spec"]:
            spec = json.loads(t["spec"])
            history.append(f"{spec['title']} {spec['description']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docker", action="store_true", help="Verify surviving references inside Docker"
    )
    args = parser.parse_args()
    dirs = sorted(path.parent for path in ROOT.glob("*/*-seed42/run.db"))
    if args.docker and (len(dirs) != 4 or not all((d / "summary.json").exists() for d in dirs)):
        parser.error("Finish all four runs before the final reference check.")
    rows = [item for d in dirs for item in audit(d, args.docker)]
    if args.docker and rows:
        with (ROOT / "limit_audit.csv").open("w", newline="") as handle:
            out = csv.DictWriter(handle, fieldnames=list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    for group in (rows, [r for r in rows if r["attempt"] == 1]):
        print(
            "Proposals with a character limit error",
            len(group),
            "tasks",
            len({r["task"] for r in group}),
        )
        for key in (
            "complete",
            "rationale_400",
            "double_explanation",
            "semantic_ok",
            "reference_ok",
        ):
            print(key, dict(Counter(r[key] for r in group)))
        print(
            "Originally invalid tasks with a passing alternative",
            len({r["task"] for r in group if r["reference_ok"] and not r["actual_valid"]}),
        )


if __name__ == "__main__":
    main()

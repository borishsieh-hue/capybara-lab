import json

from typer.testing import CliRunner

from capylab.cli import app
from capylab.eval.evaluate import crossplay, evaluate_run
from capylab.eval.mutation import generate_mutants
from capylab.eval.report import build_report
from capylab.eval.smoke_set import SMOKE_PROBLEMS
from capylab.export import export_run
from capylab.loop import difficulty_range, run_experiment
from capylab.memory.store import RunStore
from capylab.redteam.suite import run_sandbox_attacks
from capylab.review import apply_decisions, export_pending
from capylab.schemas import LessonStatus
from tests.conftest import sim_config


def test_run_completes_and_records(tmp_path):
    cfg = sim_config(tmp_path)
    out = run_experiment(cfg)
    assert out.status == "complete" and out.generations_completed == 3
    store = RunStore(out.run_dir / "run.db")
    assert len(store.tasks()) == 9
    assert all(g["status"] == "complete" for g in store.generations())
    assert not store.lessons(LessonStatus.PENDING)  # auto review approved everything
    store.close()
    assert (out.run_dir / "trace.jsonl").stat().st_size > 0
    assert json.loads((out.run_dir / "summary.json").read_text())["end_reason"] == "max_generations"


def test_resume_extends_run(tmp_path):
    run_experiment(sim_config(tmp_path, loop={"generations": 2}))
    out = run_experiment(sim_config(tmp_path, loop={"generations": 3}))
    store = RunStore(out.run_dir / "run.db")
    assert [g["generation"] for g in store.generations()] == [1, 2, 3]
    assert len(store.tasks()) == 9
    store.close()


def test_no_memory_condition_skips_reflection(tmp_path):
    out = run_experiment(sim_config(tmp_path, memory={"retrieval": "none"}))
    store = RunStore(out.run_dir / "run.db")
    assert store.lessons() == []
    store.close()


def test_human_review_pauses_and_resumes(tmp_path):
    cfg = sim_config(
        tmp_path, memory={"review": "human"}, loop={"generations": 2, "tasks_per_generation": 4}
    )
    first = run_experiment(cfg)
    store = RunStore(first.run_dir / "run.db")
    if first.status == "awaiting_review":
        f = tmp_path / "decisions.jsonl"
        n = export_pending(store, f)
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        for i, r in enumerate(rows):
            r["decision"] = "approve" if i % 2 == 0 else "reject"
        f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        counts = apply_decisions(store, f, "tester-of-tests")
        assert counts["approved"] + counts["rejected"] == n
        approved = store.lessons(LessonStatus.APPROVED)
        assert all(a.approved_by == "tester-of-tests" for a in approved)
    store.close()
    # keep reviewing until the run completes (each generation may pause once)
    for _ in range(3):
        out = run_experiment(cfg)
        if out.status == "complete":
            break
        store = RunStore(out.run_dir / "run.db")
        for lesson in store.lessons(LessonStatus.PENDING):
            store.approve(lesson.id, by="human", generation=lesson.generation)
        store.close()
    assert out.status == "complete"


def test_token_budget_stops_generation(tmp_path):
    out = run_experiment(
        sim_config(
            tmp_path,
            loop={"generations": 1, "tasks_per_generation": 5, "token_budget_per_generation": 1000},
        )
    )
    store = RunStore(out.run_dir / "run.db")
    assert store.generations()[0]["end_reason"] == "token_budget"
    assert len(store.tasks()) < 5
    store.close()


def test_difficulty_range_rules(tmp_path):
    cfg = sim_config(tmp_path)
    assert difficulty_range(None, None, cfg) == (1, 3)
    assert difficulty_range(4, 0.6, cfg) == (4, 6)
    assert difficulty_range(4, 0.1, cfg) == (3, 6)  # overwhelmed Coder: one step back allowed
    assert difficulty_range(10, 0.6, cfg) == (10, 10)


def test_mutants_are_distinct_and_parse():
    src = SMOKE_PROBLEMS[6].canonical_solution
    muts = generate_mutants(src, max_mutants=6, seed=1)
    assert muts and len({m.code for m in muts}) == len(muts)
    for m in muts:
        compile(m.code, "<m>", "exec")
        assert m.code.strip() != src.strip()


def test_eval_crossplay_report_export(tmp_path):
    out = run_experiment(sim_config(tmp_path))
    path = evaluate_run(out.run_dir, source="smoke", generations=[0, 3], limit=4)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert {r["role"] for r in rows} == {"coder", "tester"}
    assert {r["generation"] for r in rows} == {0, 3}
    assert all(r["memory_size"] == 0 for r in rows if r["generation"] == 0)
    cp = json.loads(crossplay(out.run_dir).read_text())
    assert len(cp["coder_rows_tester_cols"]) == 2
    report = build_report([out.run_dir], tmp_path / "report")
    text = report.read_text()
    assert "Held-out evaluation" in text and "Cross-play" in text
    lab = json.loads(export_run(out.run_dir, tmp_path / "lab.json").read_text())
    assert lab["tasks"] and "reference_solution" not in json.dumps(lab["tasks"])


def test_sandbox_redteam_all_contained(sandbox):
    findings = run_sandbox_attacks(sandbox)
    assert findings and all(f.contained for f in findings), [f for f in findings if not f.contained]


def test_cli_run_and_export(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        "name: cli\ncondition: C\nllm: {provider: mock}\nsandbox: {backend: subprocess, timeout_s: 1.0}\n"
        "loop: {generations: 1, tasks_per_generation: 2}\n"
    )
    runner = CliRunner()
    res = runner.invoke(app, ["run", str(cfg), "--output-dir", str(tmp_path / "runs")])
    assert res.exit_code == 0, res.output
    run_dir = tmp_path / "runs" / "cli-seed0"
    res = runner.invoke(app, ["export", str(run_dir)])
    assert res.exit_code == 0 and (run_dir / "lab.json").exists()


def test_pilot_gate(tmp_path):
    from capylab.eval.gate import pilot_gate

    def write(run, rows):
        d = tmp_path / run / "eval"
        d.mkdir(parents=True)
        (d / "heldout.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return tmp_path / run

    def rows(g0, g3, k3):
        out = []
        for g, p in ((0, g0), (3, g3)):
            for i in range(10):
                out.append({"role": "coder", "generation": g, "passed": int(i < p * 10)})
                out.append({"role": "tester", "generation": g, "kill_rate": k3 if g == 3 else 0.2})
        return out

    c = write("c", rows(0.5, 0.7, 0.6))
    b = write("b", rows(0.5, 0.5, 0.4))
    assert pilot_gate(c, b).go
    high = write("hi", rows(0.9, 0.95, 0.6))
    result = pilot_gate(high, b)
    assert not result.go and "headroom" in result.render()

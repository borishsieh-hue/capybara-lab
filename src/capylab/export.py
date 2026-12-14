"""Export a run as one JSON file for the Capybara Lab viewer (web/index.html)."""

from __future__ import annotations

import json
from pathlib import Path

from capylab.memory.store import RunStore
from capylab.memory.weakness import build_weakness_map, weakness_map_json
from capylab.tracing import read_trace


def export_run(run_dir: Path, out: Path, *, max_trace_events: int = 4000) -> Path:
    store = RunStore(run_dir / "run.db")
    try:
        tasks = []
        for t in store.tasks():
            spec = json.loads(t["spec"]) if t["spec"] else None
            if spec:
                spec.pop("reference_solution", None)
            tasks.append(
                {
                    **t,
                    "spec": spec,
                    "skills": json.loads(t["skills"] or "[]"),
                    "cited_lessons": json.loads(t["cited_lessons"] or "[]"),
                    "retrieved_lessons": json.loads(t["retrieved_lessons"] or "[]"),
                }
            )
        data = {
            "run": run_dir.name,
            "condition": store.get_meta("condition"),
            "mode": store.get_meta("mode"),
            "retrieval": store.get_meta("retrieval"),
            "generations": store.generations(),
            "tasks": tasks,
            "lessons": [lesson.model_dump(mode="json") for lesson in store.lessons()],
            # repeats / helpful / harmful per lesson at the end of the run, and retirements
            "lesson_stats": store.lesson_stats(10**6),
            "maintenance": store.maintenance(),
            "weakness_map": weakness_map_json(build_weakness_map(store.skill_table(), 0.8, 2)),
        }
    finally:
        store.close()
    trace_path = run_dir / "trace.jsonl"
    events = read_trace(trace_path) if trace_path.exists() else []
    keep = (
        "generation_start",
        "generation_end",
        "check_reference",
        "retrieve",
        "judge",
        "score",
        "reflect",
        "budget_exhausted",
    )
    data["trace"] = [
        {k: v for k, v in e.items() if k not in ("output", "weakness_map")}
        for e in events
        if e.get("node") in keep or e.get("errors")
    ][-max_trace_events:]
    for name in ("crossplay.json",):
        f = run_dir / "eval" / name
        if f.exists():
            data["crossplay"] = json.loads(f.read_text(encoding="utf-8"))
    heldout = run_dir / "eval" / "heldout.jsonl"
    if heldout.exists():
        data["heldout"] = [
            json.loads(line)
            for line in heldout.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, default=str), encoding="utf-8")
    return out

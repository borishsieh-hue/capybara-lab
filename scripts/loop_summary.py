"""Summarize generation-loop runs: task outcomes, Tester corrections and who answered.

Usage:
    python scripts/loop_summary.py runs/generated-pilot/gpt-oss-20b/* runs/<new>/gpt-oss-20b/*

Each argument is a run directory with run.db and trace.jsonl. The table makes runs before and
after the Tester fixes (PR #17) comparable: reference failures are tasks dropped because the
reference did not reproduce its own examples ("task_invalid"). "Scored" counts valid tasks
with at least one valid test, including tasks where the attack failed and the examples were
used as tests (Chitse's comparison.md counts Tester suites only, so it can be one lower).
With --lessons-from all, lessons are also broken down by source (docs/lesson-sources.md).
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path


def summarize(run: Path) -> dict:
    con = sqlite3.connect(f"file:{run / 'run.db'}?mode=ro", uri=True)
    rows = con.execute("SELECT valid, end_reason, first_pass_rate, solved FROM tasks").fetchall()
    lesson_sources: Counter = Counter()
    for (ev,) in con.execute("SELECT evidence FROM lessons"):
        try:
            outcome = json.loads(ev).get("outcome")
        except (TypeError, ValueError, AttributeError):
            outcome = None
        lesson_sources[outcome or "failure"] += 1  # unlabeled = default failure rule
    lessons = sum(lesson_sources.values())
    con.close()
    ends = Counter(r[1] for r in rows)
    valid = [r for r in rows if r[0]]
    with_tests = [r for r in valid if r[1] != "no_valid_tests"]
    out = {
        "tasks": len(rows),
        "schema_failed": ends.get("task_schema_failed", 0),
        "reference_failed": ends.get("task_invalid", 0),
        "valid": len(valid),
        "with_tests": len(with_tests),
        "solved_first": sum(1 for r in with_tests if r[2] == 1.0),
        "solved_final": sum(1 for r in with_tests if r[3]),
        "lessons": lessons,
        "lesson_sources": lesson_sources,
        "retries": Counter(),
        "refill_valid": 0,
        "refill_proposed": 0,
        "invalid_reasons": Counter(),
        "served": Counter(),
        "duplicates": 0,
    }
    trace = run / "trace.jsonl"
    if trace.exists():
        for line in trace.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            node = e.get("node")
            if node == "reference_retry":
                out["retries"][e.get("outcome", "?")] += 1
            elif node == "refill_inputs":
                out["refill_valid"] += e.get("valid", 0)
                out["refill_proposed"] += e.get("proposed", 0)
            elif node == "lesson_duplicate":
                out["duplicates"] += 1
            elif node == "expected":
                out["invalid_reasons"].update(e.get("reasons") or {})
            if e.get("served_model"):
                out["served"][e["served_model"]] += 1
    return out


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__)
        return 2
    for name in paths:
        run = Path(name)
        if not (run / "run.db").exists():
            continue
        s = summarize(run)
        n = s["tasks"] or 1
        print(run)
        print(
            f"  tasks {s['tasks']}  reference failed {s['reference_failed']} "
            f"({100 * s['reference_failed'] / n:.0f}%)  schema failed {s['schema_failed']}  "
            f"valid {s['valid']}  scored {s['with_tests']}"
        )
        print(
            f"  solved first try {s['solved_first']}/{s['with_tests']}  "
            f"after repair {s['solved_final']}/{s['with_tests']}  lessons {s['lessons']}"
            + (f" {dict(s['lesson_sources'])}" if set(s["lesson_sources"]) - {"failure"} else "")
        )
        if s["retries"] or s["refill_proposed"] or s["invalid_reasons"]:
            print(
                f"  reference retries {dict(s['retries']) or 0}  refill valid "
                f"{s['refill_valid']}/{s['refill_proposed']}  invalid inputs "
                f"{dict(s['invalid_reasons']) or 0}"
            )
        if s["duplicates"]:
            print(f"  duplicate lessons skipped {s['duplicates']}")
        print(f"  answered by: {dict(s['served']) or 'not recorded (before PR #19)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

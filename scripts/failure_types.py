"""Why do solutions fail the hidden tests? Counts failure types from paired runs' traces.

    python scripts/failure_types.py runs/t40v2-empty runs/t40v2-shared runs/t40v2-translated

For each failed first solution (and each failed final solution after repairs), the type of the
first problem found on the hidden tests:

* syntax (look-alike punctuation such as U+2011)  - fixable by a mechanical rule
* syntax (other) / no code                         - output-format problems
* time limit                                       - a call timed out (too slow) or the run did
* recursion limit / memory                         - Python-specific limits
* runtime error                                    - an exception on some test
* wrong answer                                     - ran fine, printed a wrong result

Types other than "wrong answer" are the ones a recurring-failure memory or a checklist could
address. Reads trace.jsonl only (hidden results are analysis data, never shown to the agents).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def classify(result: dict) -> str:
    load, fatal = result.get("load_error") or "", result.get("fatal_error") or ""
    if load:
        if "malformed" in load:
            return "no code"
        if "invalid character" in load or "U+2011" in load or "\u2011" in load:
            return "syntax: look-alike punctuation"
        if "timeout" in load:
            return "time limit"
        if "SyntaxError" in load or "IndentationError" in load:
            return "syntax: other"
        return "load error (other)"
    if fatal:
        if "timeout" in fatal:
            return "time limit"
        if "memory" in fatal.lower() or "oom" in fatal.lower() or "kill" in fatal.lower():
            return "memory limit"
        return "sandbox failure"
    errors = [r.get("error") or "" for r in result.get("results", []) if not r.get("ok")]
    if not errors:
        return "wrong answer"
    first = errors[0]
    if first == "timeout":
        return "time limit"
    if "RecursionError" in first:
        return "recursion limit"
    if "MemoryError" in first:
        return "memory limit"
    return "runtime error"


def failures(run: Path) -> tuple[Counter, Counter, int]:
    first, final, attempts = Counter(), Counter(), 0
    stage_result: dict[tuple, dict] = {}
    outcome: dict[tuple, dict] = {}
    with (run / "trace.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if '"execution"' not in line and '"evaluation"' not in line:
                continue
            e = json.loads(line)
            key = e.get("task")
            if e.get("node") == "execution" and e.get("stage") in ("judge_A", "judge_B"):
                stage_result[(key, e["stage"])] = e["result"]
            elif e.get("node") == "evaluation":
                outcome[key] = e
    for task, e in outcome.items():
        attempts += 1
        if not e.get("A"):
            r = stage_result.get((task, "judge_A"))
            first[classify(r) if r else "no valid hidden run"] += 1
        if not e.get("B"):
            r = stage_result.get((task, "judge_B")) or stage_result.get((task, "judge_A"))
            final[classify(r) if r else "no valid hidden run"] += 1
    return first, final, attempts


def main() -> None:
    total_first, total_final, total = Counter(), Counter(), 0
    for arg in sys.argv[1:]:
        first, final, n = failures(Path(arg))
        total_first += first
        total_final += final
        total += n
    for label, counts in (("first solution", total_first), ("after repairs", total_final)):
        failed = sum(counts.values())
        print(f"\nFailed {label}: {failed} of {total} attempts")
        for kind, c in counts.most_common():
            print(f"  {kind:34} {c:4}  ({c / failed:.0%} of failures)")


if __name__ == "__main__":
    main()

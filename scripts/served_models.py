"""Which model actually answered? Audit the provider-reported model in existing run traces.

Usage:
    python scripts/served_models.py runs/granite-smoke runs/granite-after-2 ...

Paired runs store each raw provider reply, so the reported model is available even for runs
made before the served-model check existed. Generation-loop traces record it only from the
served-model check onward ("not recorded" before that).
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def served_models(trace: Path) -> tuple[Counter, Counter]:
    served: Counter = Counter()
    requested: Counter = Counter()
    for line in trace.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        node = event.get("node")
        if node == "request" and isinstance(event.get("model"), str):
            requested[event["model"]] += 1
        elif node == "response":  # paired runs: raw provider reply
            body = event.get("body") or {}
            served[str(body.get("model", "not reported")) if isinstance(body, dict) else "?"] += 1
        elif "served_model" in event:  # generation loop, after the check was added
            served[str(event["served_model"] or "not reported")] += 1
    return requested, served


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__)
        return 2
    for name in paths:
        trace = Path(name) / "trace.jsonl"
        if not trace.exists():
            print(f"{name}: no trace.jsonl")
            continue
        requested, served = served_models(trace)
        print(name)
        print(f"  requested: {dict(requested) or 'not recorded'}")
        print(f"  reported by provider: {dict(served) or 'not recorded'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

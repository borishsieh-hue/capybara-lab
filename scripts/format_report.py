"""Per-role reply quality of paired-pilot runs: parsed strictly, repaired, or failed.

    python scripts/format_report.py runs/qwen-smoke runs/r1-smoke-4

"repaired" replies needed the lenient pass in ``extract_json``; report the share per
model in the paper. Also shows average output tokens and whether reasoning was seen.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from capylab.llm.structured import parse_quality


def _text_and_reasoning(body: dict) -> tuple[str, bool]:
    msg = (body.get("choices") or [{}])[0].get("message", {}) if "choices" in body else {}
    text = msg.get("content") or body.get("content") or ""
    reasoning = bool(msg.get("reasoning_content") or msg.get("reasoning")) or "</think>" in text
    return text, reasoning


def report(run: Path) -> None:
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for line in (run / "trace.jsonl").open(encoding="utf-8"):
        event = json.loads(line)
        if event.get("node") != "response":
            continue
        role = event.get("call", {}).get("role") or "?"
        text, reasoning = _text_and_reasoning(event.get("body") or {})
        c = counts[role]
        c[parse_quality(text)] += 1
        c["n"] += 1
        c["tokens"] += event.get("call", {}).get("output_tokens") or 0
        c["reasoning"] += reasoning
    print(run)
    for role, c in sorted(counts.items()):
        n = c["n"]
        print(
            f"  {role:8} n={n:<3} strict={c['strict']:<3} repaired={c['repaired']:<3} "
            f"failed={c['failed']:<3} avg_out_tokens={c['tokens'] // max(n, 1):<5} "
            f"reasoning_seen={c['reasoning']}"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for arg in sys.argv[1:]:
        report(Path(arg))

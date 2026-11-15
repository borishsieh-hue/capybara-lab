"""Pilot go/no-go check.

Reads the held-out rows of a memory run (condition C) and a no-memory run
(condition B) and applies the pre-registered pilot criteria:

1. Headroom: generation-0 Coder pass@1 is between ``low`` and ``high``.
   Too high means the model is near the ceiling and improvement cannot show.
2. Direction: at the last evaluated generation, C's Coder pass@1 exceeds B's.
3. Tester direction: at the last generation, C's mutation kill rate is not
   below B's.

With ~30 problems and one seed these are directional checks, not tests of
significance. They decide whether to spend compute on the main experiment.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


def _rows(run_dir: Path) -> list[dict]:
    path = run_dir / "eval" / "heldout.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `capylab eval {run_dir}` first")
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _mean(values: list[float]) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(vals) / len(vals) if vals else float("nan")


def role_mean(rows: list[dict], role: str, generation: int) -> float:
    key = "passed" if role == "coder" else "kill_rate"
    return _mean([r.get(key) for r in rows if r["role"] == role and r["generation"] == generation])


@dataclass
class GateResult:
    checks: list[tuple[str, bool, str]] = field(default_factory=list)

    @property
    def go(self) -> bool:
        return all(ok for _, ok, _ in self.checks)

    def render(self) -> str:
        lines = [
            f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}" for name, ok, detail in self.checks
        ]
        verdict = (
            "GO: run the main experiment"
            if self.go
            else "STOP: discuss before spending more compute"
        )
        return "\n".join([*lines, "", verdict])


def pilot_gate(
    memory_run: Path, baseline_run: Path, low: float = 0.3, high: float = 0.7
) -> GateResult:
    mem, base = _rows(memory_run), _rows(baseline_run)
    gens = sorted({r["generation"] for r in mem} & {r["generation"] for r in base})
    if len(gens) < 2:
        raise ValueError(f"need at least two shared evaluated generations, got {gens}")
    first, last = gens[0], gens[-1]
    res = GateResult()

    g0 = role_mean(mem, "coder", first)
    res.checks.append(
        (
            "headroom",
            low <= g0 <= high,
            f"generation-{first} Coder pass@1 = {g0:.2f} (target {low:.2f}-{high:.2f})",
        )
    )
    c_last, b_last = role_mean(mem, "coder", last), role_mean(base, "coder", last)
    res.checks.append(
        (
            "coder direction",
            c_last > b_last,
            f"generation-{last} pass@1 memory {c_last:.2f} vs no-memory {b_last:.2f}",
        )
    )
    tc, tb = role_mean(mem, "tester", last), role_mean(base, "tester", last)
    res.checks.append(
        (
            "tester direction",
            not (tc < tb),
            f"generation-{last} kill rate memory {tc:.2f} vs no-memory {tb:.2f}",
        )
    )
    return res

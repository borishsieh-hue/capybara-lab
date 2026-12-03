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


# ---------------------------------------------------------------------------
# Pilot for the collapse study (RQ1-RQ3). Replaces the "memory beats no memory" checks above,
# which belong to the course-project question. Direction of collapse is reported, not gated:
# narrowing, no change and widening are all results.


def _slope(xs: list[float], ys: list[float]) -> float:
    pts = [(x, y) for x, y in zip(xs, ys, strict=True) if y == y]  # drop NaN
    if len(pts) < 2:
        return float("nan")
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    return sum((x - mx) * (y - my) for x, y in pts) / den if den else float("nan")


def _last(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows if r[key] == r[key]]
    return vals[-1] if vals else float("nan")


def collapse_pilot(
    full_run: Path,
    baseline_run: Path,
    control_run: Path,
    *,
    low: float = 0.3,
    high: float = 0.7,
    min_control_share: float = 0.8,
) -> GateResult:
    """Checks before the main collapse experiment.

    1. headroom    - generation-0 held-out Coder pass@1 of the full system is in [low, high]
                     (skipped with a note if `capylab eval` has not been run).
    2. sensitivity - the positive control (forced skill) is visibly collapsed: its top skill takes
                     at least ``min_control_share`` of skill mentions and its skill entropy is below
                     the baseline's. If not, the metrics cannot detect collapse.
    3. direction   - always passes; reports the full system's and baseline's per-generation slopes
                     of task Vendi and skill entropy so the team can see which way the loop moves.
    """
    from capylab.eval.diversity import run_diversity

    full, base, ctrl = (run_diversity(p) for p in (full_run, baseline_run, control_run))
    res = GateResult()

    try:
        rows = _rows(full_run)
        gens = sorted({r["generation"] for r in rows})
        g0 = role_mean(rows, "coder", gens[0])
        res.checks.append(
            (
                "headroom",
                low <= g0 <= high,
                f"generation-{gens[0]} Coder pass@1 = {g0:.2f} (target {low:.2f}-{high:.2f})",
            )
        )
    except FileNotFoundError:
        res.checks.append(
            ("headroom", False, f"no held-out results; run `capylab eval {full_run}`")
        )

    c_share, c_ent, b_ent = (
        _last(ctrl, "top_skill_share"),
        _last(ctrl, "skill_entropy"),
        _last(base, "skill_entropy"),
    )
    res.checks.append(
        (
            "sensitivity",
            c_share >= min_control_share and c_ent < b_ent,
            f"positive control top-skill share {c_share:.2f} (need >= {min_control_share:.2f}), "
            f"skill entropy {c_ent:.2f} vs baseline {b_ent:.2f} bits",
        )
    )

    def slopes(rows: list[dict]) -> str:
        g = [r["generation"] for r in rows]
        return (
            f"task Vendi {_slope(g, [r['task_vendi'] for r in rows]):+.3f}/gen, "
            f"skill entropy {_slope(g, [r['skill_entropy'] for r in rows]):+.3f} bits/gen"
        )

    res.checks.append(
        ("direction (info)", True, f"full system: {slopes(full)}; baseline: {slopes(base)}")
    )
    return res

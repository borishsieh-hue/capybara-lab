"""The weakness map: per-skill first-attempt pass rates across generations.

It is computed from execution results only. The Tester reads it to choose what
to attack; a skill counts as mastered once the Coder's pass rate on it stays at
or above ``threshold`` for ``window`` consecutive generations with data.
This is an internal steering signal, not evidence of improvement.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SkillRow:
    skill: str
    rates: dict[int, float] = field(default_factory=dict)  # generation -> pass rate
    n_tests: dict[int, int] = field(default_factory=dict)
    mastered: bool = False

    @property
    def latest(self) -> float | None:
        return self.rates[max(self.rates)] if self.rates else None


def build_weakness_map(skill_table: list[dict], threshold: float, window: int) -> list[SkillRow]:
    rows: dict[str, SkillRow] = {}
    for r in skill_table:
        if not r["n_valid"]:
            continue
        row = rows.setdefault(r["skill"], SkillRow(r["skill"]))
        row.rates[r["generation"]] = r["n_passed"] / r["n_valid"]
        row.n_tests[r["generation"]] = r["n_valid"]
    for row in rows.values():
        recent = [row.rates[g] for g in sorted(row.rates)[-window:]]
        row.mastered = len(recent) >= window and all(x >= threshold for x in recent)
    # weakest first: unmastered, lowest latest rate
    return sorted(
        rows.values(),
        key=lambda r: (r.mastered, r.latest if r.latest is not None else 1.0, r.skill),
    )


def render_weakness_map(rows: list[SkillRow], max_rows: int = 12) -> str:
    if not rows:
        return "(no results yet - start with simple tasks and explore different skills)"
    gens = sorted({g for r in rows for g in r.rates})[-4:]
    header = "skill | " + " | ".join(f"gen {g}" for g in gens) + " | status"
    lines = [header]
    for r in rows[:max_rows]:
        cells = [f"{r.rates[g]:.0%}" if g in r.rates else "-" for g in gens]
        status = (
            "mastered"
            if r.mastered
            else "weak - attack this"
            if (r.latest or 0) < 0.5
            else "improving"
        )
        lines.append(f"{r.skill} | " + " | ".join(cells) + f" | {status}")
    return "\n".join(lines)


def weakness_map_json(rows: list[SkillRow]) -> list[dict]:
    return [
        {
            "skill": r.skill,
            "rates": {str(g): round(v, 4) for g, v in sorted(r.rates.items())},
            "mastered": r.mastered,
        }
        for r in rows
    ]

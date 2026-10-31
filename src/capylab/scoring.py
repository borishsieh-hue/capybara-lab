"""Scores that give each agent a direction.

Scores are shown back to the agents next generation (in their prompts) and
logged for analysis. They are steering signals, NOT evidence of improvement:
evidence comes only from held-out evaluation (``capylab.eval``).

Tester, per task:
    +1 for every valid test the Coder fails on its FIRST attempt (a "kill")
    -1 for every invalid test (reference raised or timed out on that input)
    -3 if the task itself is invalid (reference does not reproduce the examples)
Tester, per generation:
    -5 if the Coder's first-attempt pass rate falls outside the difficulty band
       (too easy means the Tester is not pushing; too hard means nobody learns)
Coder, per task:
    first-attempt and final pass rate on valid tests
"""

from __future__ import annotations

from dataclasses import dataclass

from capylab.schemas import JudgeReport

KILL_POINTS = 1.0
INVALID_TEST_PENALTY = -1.0
INVALID_TASK_PENALTY = -3.0
BAND_PENALTY = -5.0


@dataclass(frozen=True)
class TaskScore:
    tester: float
    kills: int
    invalid_tests: int
    coder_first_pass_rate: float
    coder_final_pass_rate: float
    repairs_used: int
    solved: bool


def score_task(first: JudgeReport, final: JudgeReport, repairs_used: int) -> TaskScore:
    kills = sum(1 for o in first.valid_outcomes if not o.passed)
    invalid = first.n_invalid
    return TaskScore(
        tester=KILL_POINTS * kills + INVALID_TEST_PENALTY * invalid,
        kills=kills,
        invalid_tests=invalid,
        coder_first_pass_rate=first.pass_rate,
        coder_final_pass_rate=final.pass_rate,
        repairs_used=repairs_used,
        solved=final.all_passed,
    )


def invalid_task_score() -> TaskScore:
    return TaskScore(
        tester=INVALID_TASK_PENALTY,
        kills=0,
        invalid_tests=0,
        coder_first_pass_rate=0.0,
        coder_final_pass_rate=0.0,
        repairs_used=0,
        solved=False,
    )


def band_adjustment(first_pass_rate: float, band: tuple[float, float]) -> float:
    lo, hi = band
    return 0.0 if lo <= first_pass_rate <= hi else BAND_PENALTY

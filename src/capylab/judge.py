"""The judge: decides validity and pass/fail by execution, never by an LLM.

1. The Tester's reference solution must reproduce every example in the task.
   Otherwise the task is invalid (Tester penalty, no Coder episode).
2. Expected outputs for attack inputs are computed by running the reference.
   An input on which the reference errors or times out is an INVALID test.
3. The candidate passes a valid test when its output equals the expected one.
"""

from __future__ import annotations

from typing import Any

from capylab.sandbox.base import ExecResult, Sandbox, encode_expected, values_equal
from capylab.schemas import JudgeReport, TaskSpec, TestOutcome


def check_reference(task: TaskSpec, sandbox: Sandbox) -> list[str]:
    """Return errors if the reference solution does not reproduce the examples."""
    calls = [ex.args for ex in task.examples]
    res = sandbox.run(task.reference_solution, task.function_name, calls)
    if not res.usable:
        return [f"reference solution failed to run: {res.load_error or res.fatal_error}"]
    errors: list[str] = []
    for i, (ex, call) in enumerate(zip(task.examples, res.results, strict=True)):
        if not call.ok:
            errors.append(f"reference raised on example {i}: {call.error}")
        elif not values_equal(call.value, encode_expected(ex.expected)):
            errors.append(
                f"reference returns {call.value!r} on example {i} but the example expects {ex.expected!r}"
            )
    return errors


def compute_expected(task: TaskSpec, inputs: list[list[Any]], sandbox: Sandbox) -> ExecResult:
    return sandbox.run(task.reference_solution, task.function_name, inputs)


def judge(
    task: TaskSpec,
    candidate_code: str,
    inputs: list[list[Any]],
    targets: list[str],
    sandbox: Sandbox,
    expected: ExecResult | None = None,
) -> JudgeReport:
    """Run the candidate against attack inputs whose expected outputs come from the reference."""
    if expected is None:
        expected = compute_expected(task, inputs, sandbox)
    targets = targets or [""] * len(inputs)

    if not expected.usable:
        outcomes = [
            TestOutcome(
                args=a,
                target=t,
                valid=False,
                error=f"reference: {expected.load_error or expected.fatal_error}",
            )
            for a, t in zip(inputs, targets, strict=True)
        ]
        return JudgeReport(task_valid=True, outcomes=outcomes)

    valid_idx = [i for i, r in enumerate(expected.results) if r.ok]
    cand = (
        sandbox.run(candidate_code, task.function_name, [inputs[i] for i in valid_idx])
        if valid_idx
        else None
    )

    return compare_results(inputs, targets, expected, cand)


def compare_results(
    inputs: list[list[Any]], targets: list[str], expected: ExecResult, cand: ExecResult | None
) -> JudgeReport:
    """Compare a candidate batch run on just the reference-valid inputs."""
    valid_idx = [i for i, r in enumerate(expected.results) if r.ok]
    outcomes: list[TestOutcome] = []
    cand_by_idx = {}
    if cand is not None and cand.usable:
        cand_by_idx = dict(zip(valid_idx, cand.results, strict=True))
    for i, (args, ref) in enumerate(zip(inputs, expected.results, strict=True)):
        target = targets[i] if i < len(targets) else ""
        if not ref.ok:
            outcomes.append(
                TestOutcome(args=args, target=target, valid=False, error=f"reference: {ref.error}")
            )
            continue
        if cand is None or not cand.usable:
            err = (cand.load_error or cand.fatal_error) if cand else "no candidate run"
            outcomes.append(
                TestOutcome(args=args, target=target, valid=True, expected=ref.value, error=err)
            )
            continue
        c = cand_by_idx[i]
        passed = c.ok and values_equal(c.value, ref.value)
        outcomes.append(
            TestOutcome(
                args=args,
                target=target,
                valid=True,
                expected=ref.value,
                actual=c.value if c.ok else None,
                passed=passed,
                error=None if c.ok else c.error,
            )
        )
    return JudgeReport(task_valid=True, outcomes=outcomes)


def failure_feedback(report: JudgeReport, limit: int = 5) -> str:
    """Compact feedback for a repair round: the failing cases only."""
    lines = []
    for o in [o for o in report.valid_outcomes if not o.passed][:limit]:
        got = f"raised {o.error}" if o.error else f"returned {o.actual!r}"
        lines.append(f"- input {o.args!r}: expected {o.expected!r}, your code {got}")
    return "\n".join(lines) if lines else "(no failing cases)"

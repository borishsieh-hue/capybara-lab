"""Paired observations and call accounting, including incomplete tasks."""

from __future__ import annotations

from collections import Counter


def _rate(n: int, d: int) -> float | None:
    return n / d if d else None


def usage(calls: list[dict]) -> dict:
    """A is a subset of B. Actual spending counts each attempted call once."""
    result = {}
    for group in ("initial", "tester", "repair", "A", "B", "actual"):
        role = "initial" if group == "A" else group
        subset = [c for c in calls if role in ("actual", "B") or c["role"] == role]
        result[f"{group}_calls"] = len(subset)
        for field in ("input_tokens", "output_tokens", "api_s", "usd_est"):
            values = [c[field] for c in subset]
            result[f"{group}_{field}"] = None if None in values else sum(values)
    return result


def summarize(rows: list[dict], planned: int) -> dict:
    status = Counter(r["status"] for r in rows)
    pairs = [r for r in rows if r["status"] == "complete"]
    n = len(pairs)
    first = sum(r["A"] for r in pairs)
    final = sum(r["B"] for r in pairs)
    recovered = sum(not r["A"] and r["B"] for r in pairs)
    regressed = sum(r["A"] and not r["B"] for r in pairs)
    generated = sum(r["generated"] for r in pairs)
    valid = sum(r["valid"] for r in pairs)
    nonempty = sum(bool(r["valid"]) for r in pairs)
    detections = sum(r["detected"] and not r["A"] for r in pairs)
    alarms = sum(r["detected"] and r["A"] for r in pairs)
    # Present only when the Tester supplied its own expected outputs (expected_from: tester).
    checked = sum(r.get("expected_checked", 0) for r in pairs)
    correct = sum(r.get("expected_correct", 0) for r in pairs)
    with_reference = [r for r in pairs if "expected_checked" in r]
    rejected = sum(r["reference_rejected"] for r in with_reference)
    examples = sum(bool(r["examples_checked"]) for r in with_reference)
    return dict(
        planned=planned,
        evaluable=n,
        remaining=planned - len(rows),
        preparation_failures=status["preparation_failure"],
        infrastructure_failures=status["infrastructure_failure"],
        missing=planned - len(rows) + status["interrupted"],
        initial_successes=first,
        final_successes=final,
        pass_at_1=_rate(first, n),
        final_success=_rate(final, n),
        change_pp=_rate(100 * (final - first), n),
        recovered=recovered,
        regressed=regressed,
        recovery_rate=_rate(recovered, n - first),
        regression_rate=_rate(regressed, first),
        generated=generated,
        valid=valid,
        validity_rate=_rate(valid, generated),
        nonempty_suites=nonempty,
        nonempty_rate=_rate(nonempty, n),
        detections=detections,
        detection_rate=_rate(detections, n - first),
        apparent_false_alarms=alarms,
        apparent_false_alarm_rate=_rate(alarms, first),
        expected_checked=checked,
        expected_correct=correct,
        output_accuracy=_rate(correct, checked),
        expected_on_invalid=sum(r.get("expected_on_invalid", 0) for r in pairs),
        references_example_checked=examples,
        references_rejected=rejected,
        reference_rejection_rate=_rate(rejected, examples),
        # Optional Tester corrections (zero unless enabled) and why inputs were rejected.
        reference_retries=sum(r.get("reference_retries", 0) for r in pairs),
        references_fixed=sum(
            bool(r.get("reference_retries")) and not r["reference_rejected"] for r in with_reference
        ),
        refill_generated=sum(r.get("refill_generated", 0) for r in pairs),
        refill_valid=sum(r.get("refill_valid", 0) for r in pairs),
        rejected_reasons=dict(
            sum(
                (
                    Counter({k[9:]: v})
                    for r in pairs
                    for k, v in r.items()
                    if k.startswith("rejected_")
                ),
                Counter(),
            )
        ),
        memory_problems_with_lessons=sum(bool(r.get("memory_ids")) for r in pairs),
        served_models=dict(
            Counter(
                str(c.get("served_model")) for r in rows for c in r["calls"] if "served_model" in c
            )
        ),
        wall_s=sum(r["wall_s"] for r in rows),
        sandbox_s=sum(sum(r["sandbox_s"].values()) for r in rows),
        **usage([c for r in rows for c in r["calls"]]),
    )

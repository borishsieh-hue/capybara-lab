# Tester fixes (December 2026)

The two December pilots showed that the Tester is the bottleneck. In Chitse's generation-loop pilot, 45 of 80 tasks failed their own examples, and 83 of 165 proposals hit a field-length limit. In the paired smoke runs, only 33–59% of Tester inputs were valid. This change adds four fixes. All four are on by default for new runs.

| # | Fix | Where | Default |
| --- | --- | --- | --- |
| 1 | Relaxed field limits, and the limits are stated in the proposal prompt | `schemas.py`, `prompts.py` | always on |
| 2 | Rejection reasons are logged | trace events, paired `tasks.csv` and `summary.json` | always on |
| 3 | Reference retry: when the Tester's reference does not reproduce its examples, the Tester sees the mismatch and may correct the task | `loop.reference_retries`, paired `reference_retries` | `1` (on) |
| 4 | Input refill: the Tester sees its rejected inputs once, with reasons, and may replace them | `loop.refill_invalid_inputs`, paired `refill_invalid_inputs` | `true` (on) |

## 1. Field limits

| Field | Before | Now |
| --- | ---: | ---: |
| `description` | 600 | 1,200 |
| `rationale` | 200 | 400 |
| example `why` | 120 | 240 |

These are the values Chitse replayed offline: 41 of 49 complete replies then passed the schema check. The proposal and correction prompts now list the limits.

## 2. What is logged

Generation loop (`trace.jsonl`):

- `task_rejected` with `stage` (`schema` or `reference`), the errors, and the number of retries used.
- `check_reference` gains `kinds`: `mismatch`, `raised:<ErrorType>` or `failed_to_run`.
- `expected`: number of inputs, number invalid, and `reasons` (for example `{"ValueError": 2, "timeout": 1}`). It also records whether the attack fell back to the task's examples.
- `reference_retry` and `refill_inputs` when those fixes run.

Paired runs (`tasks.csv`, `summary.json`):

- `rejected_<reason>` per task. Reasons for dropped inputs are `malformed`, `too_large`, `arg_count`, `type`, `duplicate` and `over_limit`. Inputs the reference rejected appear as `rejected_reference_<ErrorType>`, for example `rejected_reference_ValueError`.
- `summary.json` gains `rejected_reasons`, `reference_retries`, `references_fixed`, `refill_generated` and `refill_valid`.

## 3 and 4. The corrections and how to switch them off

Both corrections are on by default: one reference correction (as Chitse's pilot report suggested) and one refill round. Every condition gets the same settings.

Runs made before PR #17 had neither correction, including Chitse's 20–21 December pilot and the 21 December smoke runs. Do not pool them with new runs. To reproduce or resume one of those runs, switch both off.

Generation loop:

```yaml
loop:
  reference_retries: 0        # 0 = discard, as before PR #17 (default 1, max 3)
  refill_invalid_inputs: false
```

Paired pilot (same keys at the top level of the paired config):

```yaml
reference_retries: 0
refill_invalid_inputs: false
```

Rules that keep the measurements honest:

- Each correction is its own trace event. Corrections are not counted as schema retries or Coder repairs.
- In paired runs, `generated` includes refill inputs, so the validity rate still counts every input the Tester wrote.
- In the loop, the Tester's score uses the suite after refill. The invalid count before refill is in the `expected` event.
- The Tester never sees the Coder's code, the hidden tests or the canonical solution. The correction prompts show only the Tester's own task, its reference, and what the sandbox reported. Tests check this.
- Run every condition with the same settings. Earlier runs are reproducible with both switches off.

## Before and after

Compare one smoke run and one small generation loop with the same model and seed, before and after. The targets are:

- references that fail their examples: below 25% (now 56% in the loop pilot)
- valid Tester inputs: above 80% (now 33–59% in the smoke runs)
- tasks with at least one valid test

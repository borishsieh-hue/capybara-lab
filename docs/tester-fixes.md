# Tester fixes (December 2026)

The two December pilots showed that the Tester is the bottleneck. In Chitse's generation-loop pilot, 45 of 80 tasks failed their own examples, and 83 of 165 proposals hit a field-length limit. In the paired smoke runs, only 33–59% of Tester inputs were valid. This change adds five fixes. All of them are on by default for new runs.

| # | Fix | Where | Default |
| --- | --- | --- | --- |
| 1 | Relaxed field limits, and the limits are stated in the proposal prompt | `schemas.py`, `prompts.py` | always on |
| 2 | Rejection reasons are logged | trace events, paired `tasks.csv` and `summary.json` | always on |
| 3 | Reference retry: when the Tester's reference does not reproduce its examples, the Tester sees the mismatch and may correct the task | `loop.reference_retries`, paired `reference_retries` | `1` (on) |
| 4 | Input refill: the Tester sees its rejected inputs once, with reasons, and may replace them | `loop.refill_invalid_inputs`, paired `refill_invalid_inputs` | `true` (on) |
| 5 | Input format hint: the Tester prompt spells out the input format for the signature, with an example built from it | `loop.input_shape_hint`, paired `input_shape_hint` | `true` (on) |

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

## 5. Input format hint

The first before/after smoke run (Qwen3.5-9B, 22 December) found the main cause of invalid inputs. With the corrections off, 54 of 96 Tester inputs were dropped before the reference ran: 49 had the wrong number of arguments, 3 had the wrong type and 2 were duplicates. The reference itself rejected none. Per problem:

| Problem | Signature | Valid / written | Wrong argument count |
| --- | --- | ---: | ---: |
| smoke/0 | `average(nums: list)` | 0 / 12 | 11 |
| smoke/1 | `parse_int(text: str)` | 0 / 12 | 12 |
| smoke/3 | `unique_in_order(items: list)` | 0 / 12 | 12 |
| smoke/6 | `max_or_none(nums: list)` | 0 / 12 | 10 |
| smoke/2 | `count_words(text: str)` | 8 / 12 | 4 |
| smoke/4, 5, 7 | int, two floats, str | 34 / 36 | 0 |

A single list argument has to be wrapped twice (`[[1, 2, 3]]`), and the model wrapped it once. The refill round alone recovered only 9 of 52 replacement inputs, so feedback is not enough. The Tester prompt now ends with a note like this:

> Input format: average(nums: list) takes 1 argument. Each test input is ONE list holding exactly 1 value. Two tests would look like {"inputs": [[[1, 2, 3]], [[]]]}. Put one test in each input, and never include the expected output. A list argument stays inside that outer list, so it is wrapped twice.

The note is built from the public signature only. The Coder never sees it.

## 3 and 4. The corrections and how to switch them off

The corrections and the format hint are on by default: one reference correction (as Chitse's pilot report suggested) and one refill round. Every condition gets the same settings.

Runs made before PR #17 had none of these, including Chitse's 20–21 December pilot and the 21 December smoke runs. Do not pool them with new runs. To reproduce or resume one of those runs, switch all three off.

Generation loop:

```yaml
loop:
  reference_retries: 0        # 0 = discard, as before PR #17 (default 1, max 3)
  refill_invalid_inputs: false
  input_shape_hint: false
```

Paired pilot: `configs/paired_no_fixes.yaml` has all three switched off.

Rules that keep the measurements honest:

- Each correction is its own trace event. Corrections are not counted as schema retries or Coder repairs.
- In paired runs, `generated` includes refill inputs, so the validity rate still counts every input the Tester wrote.
- In the loop, the Tester's score uses the suite after refill. The invalid count before refill is in the `expected` event.
- The Tester never sees the Coder's code, the hidden tests or the canonical solution. The correction prompts show only the Tester's own task, its reference, and what the sandbox reported. Tests check this.
- Run every condition with the same settings. Earlier runs are reproducible with all three switches off.

## Before and after

Compare one smoke run and one small generation loop with the same model and seed, before and after. The targets are:

- references that fail their examples: below 25% (now 56% in the loop pilot)
- valid Tester inputs: above 80% (now 33–59% in the smoke runs)
- tasks with at least one valid test

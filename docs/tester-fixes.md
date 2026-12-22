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

## Results: smoke set, 22 December

**Correction (22 Dec):** the `granite-4.2-8b` runs were answered by `Qwen/Qwen3.5-9B`. DeepInfra forwards requests for this retired model to a replacement without failing, and the provider-reported model in every reply of `granite-smoke` and `granite-after-2` is Qwen3.5-9B (`python scripts/served_models.py`). Treat the "Granite" columns as two more Qwen3.5-9B runs. Since PR #19, a run like this stops with a model-mismatch error.

Paired smoke set (8 problems), one run per setting, temperature 0.7. "Before" is the 21 December run on main (no fixes) for GPT-OSS and Granite, and a run with `configs/paired_no_fixes.yaml` for Qwen. "After" has all five fixes on. *Requested as Granite 4.2 8B, answered by Qwen3.5-9B (see the correction above).

| | Qwen3.5-9B before | Qwen3.5-9B after | GPT-OSS-20B before | GPT-OSS-20B after | "Granite" before* | "Granite" after* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Valid Tester inputs | 42/96 (44%) | 107/120 (89%) | 47/96 (49%) | 108/125 (86%) | 46/96 (48%) | 107/128 (84%) |
| Problems with tests | 4/8 | 8/8 | 4/8 | 8/8 | 4/8 | 8/8 |
| Wrong argument count | 49 | 3 | not logged | 0 | not logged | 4 |
| Refill: valid / written | – | 18/24 | – | 21/29 | – | 19/32 |
| Expected outputs correct | 42/42 | 107/107 | 47/47 | 99/103 (96%) | 46/46 | 102/107 (95%) |
| A → B (solved of 8) | 7 → 7 | 7 → 7 | 8 → 8 | 8 → 7 | 7 → 7 | 7 → 7 |
| Cost (USD) | 0.0007 | 0.0011 | 0.0006 | 0.0009 | 0.0008 | 0.0009 |

A run with the first four fixes but no format hint (Qwen) reached 59/148 valid inputs (40%) and 5/8 problems with tests; the refill round recovered 9 of 52. The format hint did most of the work.

What changed:

- The target of more than 80% valid inputs is met for both models (and in all three Qwen runs: 89%, and 84% in the run requested as Granite), and every problem now has tests. The two Qwen runs show the run-to-run spread at temperature 0.7.
- Qwen's Tester caught the one problem its Coder got wrong (detection 1 of 1). Before, no test reached that problem. The Coder still failed to fix it in three repairs.
- The reference-retry fix was not exercised: the smoke problems have no worked examples. HumanEval+ has them.

## New finding: wrong expected outputs now mislead the Coder

With few valid inputs, every expected output was correct. With many, the Tester's reference sometimes computes a wrong answer: 4 of 103 for GPT-OSS and 5 of 107 in the second Qwen run (requested as Granite). For GPT-OSS this cost a problem. The Coder solved all 8 at first; wrong expected outputs made two correct solutions look broken (2 apparent false alarms), and the Coder "repaired" one of them into a wrong solution (8 → 7).

So the bottleneck has moved from "no usable tests" to "tests whose answers may be wrong". This is part of what the study measures (Tester errors misleading the Coder) and should be reported: output accuracy, apparent false alarms and regressions are already in `summary.json`. Whether to reduce it is a design decision for the team. Options include requiring two independent Tester references to agree, or telling the Coder during repair that a test may itself be wrong.

## 6. Rotating demo tasks in the proposal prompt (22 December)

After the five fixes, a repeat of Chitse's loop pilot (GPT-OSS-20B, conditions 01 and 03, 4 × 5 tasks, seed 42) still rejected 9 and 14 of 20 tasks: 15 of 20 references failed their own examples at first in both conditions. The reference retry fixed 6 and 1 of them. The failures were 61 references raising `ValueError` on their own examples and 58 wrong values, almost all in formatted-string parsers (money, units, comma placement). One error quoted `1,299.50`, the value from the prompt's only demo: a currency parser with the skills `parsing` and `edge_cases`.

The proposal prompt now shows one of seven demo tasks from different areas (arrays, strings, number theory, duplicates, simulation, floats, counting), drawn per proposal from the run's random generator, and says the demo is only an illustration. Every demo's reference reproduces its examples (tested). `loop.task_demo: fixed` restores the original single demo. Synthetic-data work makes the same point: Code Alpaca drew on 21 seed tasks with one template, while OSS-Instruct varies the seed per problem to reduce bias (Magicoder, ICML 2024).

Not done yet, pending a team decision: computing example outputs from the reference (as Absolute Zero does) and requiring two independent references to agree (as CodeT and ClarifyGPT use for selection and ambiguity detection).

## Next

- Merge after review, then run the HumanEval+ pilot (20 problems) to exercise the reference retry on real worked examples.
- Decide whether and how to reduce wrong expected outputs (see above).

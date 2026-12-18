# Evaluation protocol

## Paired A/B pilot

Use the [fixed-task protocol](pilot.md). The common denominator is the number of complete
pairs. An unusable model solution fails its attempt. Preparation failures, infrastructure
failures and missing observations are separate counts. All undefined rates are JSON null.

| Field | Definition |
| --- | --- |
| `pass_at_1` | Fraction of initial solutions passing every selected hidden case |
| `final_success` | Fraction of terminal B solutions passing every selected hidden case |
| `change_pp` | 100 times final success minus 100 times initial success |
| `recovery_rate` | Recovered problems divided by initial failures |
| `regression_rate` | Regressions divided by initial successes |
| `validity_rate` | Usable cases divided by all proposed cases |
| `nonempty_rate` | Fraction of pairs with a usable generated suite |
| `detection_rate` | Initial hidden failures flagged by the visible suite divided by initial failures |
| `apparent_false_alarm_rate` | Initial hidden successes flagged by the visible suite divided by initial successes |
| `output_accuracy` | Tester expected outputs equal to the canonical output, over inputs where both ran (`expected_from: tester` only) |
| `expected_on_invalid` | Inputs the canonical solution rejects but the Tester's reference answered |
| `reference_rejection_rate` | Tester references that failed the public worked examples, over references checked against at least one example |

With `expected_from: tester` (default) B's visible expected outputs come from the Tester's own
reference, so a wrong reference can mislead a repair; the canonical solution is never shown and
is used only for the final verdict and the three metrics above. `expected_from: oracle` is the
upper bound in which the Tester's expected outputs are always correct. A and B measure the combined effect of testing and additional attempts. Adaptive repair
success differs from pass@k. Hidden cases can miss bugs. Inspect discrepancies before
attributing errors to the Tester. The harness considers up to twelve generated argument
lists, skips duplicates and oversized or malformed cases, checks available public arity
and supported type hints, and discards reference failures. These checks cannot establish
every semantic precondition.

The initial call contributes to both standalone estimates. Actual call usage includes it
once, along with all Tester and repair attempts, including usage on failed tasks. Each
estimate multiplies input and output token counts by the respective optional rates.
Unknown usage or prices propagate to unknown estimates. Provider billing is independent.
Report selected inputs and sampling explicitly. These engineering evaluations use a
reference comparison and do not certify official full-suite scores.

## Co-evolution and historical course evaluation

The following protocol applies to generation runs only. Its A–F labels refer to
`configs/legacy/`. The current numbered collapse conditions are in
[configs](../configs/README.md).

The claim "the agents co-evolved" must survive three objections: the agents only got better at
their own tasks (circularity), the gain came from a longer prompt rather than useful lessons
(length), and only one side improved (not mutual). The protocol answers each.

## 1. Two kinds of signal

| Signal | Source | Used for |
| --- | --- | --- |
| Training-time scores, weakness map | Tasks the Tester generated | Steering the agents only |
| Held-out evaluation | Problems neither agent ever saw | Every claim of improvement |

Held-out problems never enter memory or prompts during co-evolution.

## 2. What is measured

Evaluation of generation *g* uses the memory snapshot approved by the end of *g*
(`RunStore.snapshot(g)`; *g* = 0 is empty memory). Weights, prompts and temperature are
identical across generations, so differences come from memory alone.

**Coder — held-out pass@1.** For each problem the Coder writes one solution
(`--samples` for more). It passes when its output equals the canonical solution's on every
benchmark input (float tolerance 1e-6 relative).

**Tester — mutation kill rate.** For each problem we generate single-edit mutants of the
canonical solution (comparison, arithmetic and boolean operator swaps, constant +1, dropped
`not`, `return None`) and keep only mutants that the benchmark inputs prove wrong, so an
equivalent mutant can never count as a miss. The Tester sees the problem and the canonical
solution (as it sees its own reference during training) and writes inputs. Kill rate = share of
kept mutants whose output differs from the canonical output on at least one valid input.

**Cross-play.** Cell (*i*, *j*) is the mean pass rate of the generation-*i* Coder's code on the
valid inputs of the generation-*j* Tester. Mutual co-evolution predicts that later Coders
survive earlier Testers better and later Testers break earlier Coders more.

## 3. Conditions and controls

| | Isolates |
| --- | --- |
| A solo + memory | value of a separate Tester |
| B pair, no memory | value of memory |
| C pair + memory, auto review | full system |
| D pair + memory, human review | effect of oversight |
| E decoy memory (length-matched irrelevant text) | content vs. prompt length |
| F random approved lessons | value of relevant retrieval |

3 seeds per condition; same base model, budget and number of generations.

## 4. Statistics

* Per condition × generation: mean with a 95% cluster bootstrap CI that resamples problems.
* Coder: Bayesian logistic mixed model `passed ~ generation * condition + (1 | problem)`.
* Tester: linear mixed model `kill_rate ~ generation * condition + (1 | problem)`.

The evidence for co-evolution is a positive generation slope for **both** roles in C/D that is
larger than in B and E, together with the cross-play pattern above. A null result is reported as
such.

## 5. Process metrics (from `run.db` and traces)

| Proposal metric | Definition |
| --- | --- |
| Task success | held-out pass@1; training first-attempt pass rate per generation |
| Trajectory quality | repair rounds per task; lesson citation rate (retrieved lessons the Coder cites); schema retries (trace `attempt > 1`) |
| Robustness | pass rate on adversarial tests; red-team containment and resistance rates |
| Latency | model latency per task and per generation |
| Cost | input + output tokens per solved task |
| Failure recovery | share of tasks failing on the first attempt that are solved within 3 repairs; task end reasons |

## 6. Failure taxonomy

Code each failed task from its trace (`trace.jsonl`, or the viewer's task panel) into:
wrong algorithm · missed edge case · harmful lesson (a retrieved lesson led the Coder astray) ·
schema loop (structured-output retries exhausted) · invalid task (reference contradicts its
examples) · wrong reference (reference passed its examples but is wrong; found on review).

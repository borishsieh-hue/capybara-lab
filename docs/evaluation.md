# Evaluation protocol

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

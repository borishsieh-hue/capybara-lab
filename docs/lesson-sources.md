# Lesson sources: learning from solved and rejected tasks

**Status:** optional, off by default. With it off, every condition behaves exactly as before.

## Why

A lesson is written only after a failure: the Coder's first solution failed a test, or the
Tester's tests broke the Coder or contained invalid inputs. On the Tester's own tasks the Coder
almost never fails, so memory stays nearly empty: an 8-generation run of condition 03 with
GPT-OSS-20B wrote 2 lessons ([results-2026-12-22.md](results-2026-12-22.md)). Without lessons,
condition C, collapse and collusion cannot be measured.

Agent-memory work commonly learns from successes as well as failures. ExpeL (AAAI 2024) pools
successes and failures; Agent Workflow Memory (ICML 2025) and Voyager (NeurIPS 2023) store only
successes; ReasoningBank (ICLR 2026) distills lessons from both and reports gains over
success-only memory.

## What the switches do

| Switch | When | Who writes | Prompt asks for |
| --- | --- | --- | --- |
| `loop.reflect_on_success` | the Coder's **first** solution passed every valid test, with at least `loop.success_min_tests` (default 3) valid tests | Coder | one reusable technique from its solution (it sees its own code) |
| | same, and no Tester input was invalid | Tester | one kind of input or task more likely to expose a weakness next time (its tests broke nothing) |
| `loop.reflect_on_rejected` | the task was dropped because its reference failed its own examples, after any reference retries | Tester | one way to write a task whose reference and examples agree (it sees its reference and the mismatches) |

Unchanged:

* At most one lesson per role per prompt; the default failure lessons are still written.
* Conditions without memory (`memory.retrieval: none`) still write no lessons.
* Tasks rejected at the schema stage still write no lesson.
* The curator decides what enters memory, as before. The `rule` curator accepts a solved lesson
  only with at least one valid test and a first pass rate of 1.0, and a rejected lesson only
  with at least one reference error.

The new prompts require a concrete technique ("Deduplicate values before ranking them") and
reject vague advice ("check edge cases carefully"). Agent Workflow Memory's success-only
workflows were often too generic to help.

## Labels

With either switch on, every lesson records its source in `evidence["outcome"]`:

| `outcome` | Source |
| --- | --- |
| `coder_failed` | Coder's first solution failed (default rule) |
| `tester_kill` / `tester_invalid` | Tester broke the Coder / wrote invalid inputs (default rule) |
| `solved` | trusted solved task (`reflect_on_success`) |
| `rejected` | dropped task (`reflect_on_rejected`) |

Lessons from runs with both switches off carry no `outcome`; they are all failure lessons. The
`reflect` trace event also lists `sources`, and `scripts/loop_summary.py` breaks lessons down
by source.

## Known risk: false successes

"Solved" means the Tester's tests passed, and those tests miss bugs: on HumanEval+ they exposed
only 3 of Qwen3.5-9B's 6 wrong first solutions. A success lesson can therefore come from wrong
code. A 2026 audit of ReasoningBank on WebArena found that more than half of its
success-labeled memories came from tasks that had actually failed. `success_min_tests` reduces
this risk; two-reference agreement would reduce it further. Because every lesson is labeled,
the analysis can compare success and failure lessons, or drop success lessons, after the run.

## How to run

```bash
capylab run configs/03_memory_only.yaml --llm gpt-oss-20b --generations 8 --tasks 5 \
  --seed 42 --lessons-from all --name-prefix lessons-all-
python scripts/loop_summary.py runs/lessons-all-*
```

`--lessons-from all` turns on both switches; the default, `failures`, keeps the original rule.
Always give a new `--name-prefix`: `capylab run` resumes a run directory with the same name. In
YAML, set `loop.reflect_on_success: true` and `loop.reflect_on_rejected: true`.

In the offline simulator (3 generations of 5 tasks), the same run wrote 12 lessons with the
default rule and 18 with `--lessons-from all` (6 from solved tasks).

## Memory hygiene: semantic retrieval and de-duplication (optional)

The first real run (below) showed two problems: rejected-task lessons repeated one point in
different words, and retrieval matched shared words, not meaning. Both fixes are options; the
defaults (hashing embedder, no de-duplication) keep earlier runs reproducible.

| Option | CLI | Effect |
| --- | --- | --- |
| `memory.embedder: sentence-transformers:all-MiniLM-L6-v2` | `--embedder` (`run`), `--memory-embedder` (`pilot`, condition C) | retrieval by meaning; embeddings are cached per text |
| `memory.write_dedup: 0.85` | `--dedup 0.85` | a new lesson at or above this cosine similarity to a pending or approved lesson is not stored; traced as `lesson_duplicate` and counted by `scripts/loop_summary.py` |

The rejected-task prompt now says that the program already checks the examples, and asks for
the specific mistake (for example Python's `%` on negative numbers) instead.

Use the same embedder in the loop and in condition C, and the same options in every condition
of a comparison. De-duplication works best with the semantic embedder: paraphrases rarely
reach a high threshold with hashing.

Setup (once): `uv pip install -e ".[embeddings]"`. On a machine without a GPU, install the CPU
build of PyTorch first (`uv pip install torch --index-url https://download.pytorch.org/whl/cpu`)
to avoid a multi-gigabyte download. The model (about 90 MB) downloads on first use.

## First real run (23 Dec 2026, GPT-OSS-20B, condition 03, 8 generations x 5 tasks, seed 42)

| | Default rule (22 Dec) | `--lessons-from all` |
| --- | --- | --- |
| Valid tasks | 30 of 40 | 30 of 40 |
| Reference failed its examples | 22% | 25% |
| Coder solved on first try | 29 of 30 | 27 of 30 |
| Lessons | 2 | 68 (solved 50, rejected 10, default-rule 8) |
| Memory at the start of generation 8 | about 2 | 60 |

* Lessons from the new prompts are concrete ("use `bisect_left` to keep a tails array"); default-rule lessons are vaguer ("always validate edge cases").
* Rejected-task lessons repeat one point ("run the reference on every example first"), which the program already does. Condition 03 has no curator, so the duplicates all entered memory.
* Only 7 of 40 tasks cited a lesson.

Condition C on 19 HumanEval+ problems with this memory (generation 8), against the `empty` control run the same day:

| | First attempt | Final | Bugs exposed / recovered | False alarms |
| --- | --- | --- | --- | --- |
| C, 68 lessons | 15 | 19 | 4 / 4 | 1 |
| `empty` control | 14 | 18 | 5 / 4 | 0 |

The difference is one problem. Without memory, the first attempt solved 17 on 22 Dec and 14 on 23 Dec, so run-to-run noise is about 3 problems out of 19: these runs cannot show a memory effect. Next: all 164 problems (`configs/paired_humaneval_full.yaml`), several runs, and Qwen3.5-9B, which leaves more headroom.

## Condition C on all of HumanEval+ (23 Dec 2026, GPT-OSS-20B)

Memory: generation 8 of the run above (68 lessons). Both runs on the same day with the same
settings (`configs/paired_humaneval_full.yaml`); 156 of 164 problems were evaluable in each.

| | C, 68 lessons | `empty` control |
| --- | --- | --- |
| Solved, first attempt | 140 | 136 |
| Solved, after Tester feedback | 138 | 138 |
| Wrong first attempt, then fixed | 5 | 7 |
| Correct first attempt, then broken | 7 | 5 |
| Bugs the Tester exposed | 8 of 16 | 12 of 20 |
| False alarms (correct code flagged) | 14 | 15 |
| Correct expected outputs | 96.1% | 95.6% |

Per-problem comparison (exact McNemar test):

* First attempt: only C solved 8 problems, only `empty` solved 4; p = 0.39.
* After Tester feedback: 5 and 5; p = 1.00.

Findings:

1. **No measurable memory effect** on GPT-OSS-20B. The first-attempt gain of 4 is not significant.
2. **Tester feedback does not help this model.** About 4% of expected outputs are wrong, which
   gives about 10% false alarms; repairs break roughly as many correct solutions as they fix.
   B − A was −2 with memory and +2 without. Two-reference agreement targets exactly this.
3. The lower bug exposure with memory (8 of 16 vs 12 of 20) is in the direction of collusion,
   but far too small to count as evidence.

GPT-OSS-20B solves 87–90% on its first attempt, which leaves little headroom. Next: the same
loop and evaluation with Qwen3.5-9B (13 of 19 on the 20-problem pilot).

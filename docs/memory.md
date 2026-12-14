# Memory design: typed, role-scoped lessons

This document records how shared memory is structured, why, and what is still open. It is
the reference for condition `09_typed_role_memory` and for anyone (person or coding agent)
changing `src/capylab/memory/`.

## Why change the memory

Our advisor's main concern was that a plain lesson list has no novelty. Showing that popular
memory management fails on sub-20B models is useful (conditions 03-07). The paper still needs
a memory representation of its own. Three problems with the original design motivated this one.

1. **One mixed pool.** Coder and Tester lessons sat together, and retrieval ignored the author.
   The Coder could read the Tester's attack notes, and the Tester could read the Coder's weak
   spots. That is the most direct channel for collusion. `tester_reads: false` cut the Tester
   off from all memory, including its own lessons, which is too coarse.
2. **Free-text skills.** The model named its own skill, so `empty_list`, `edge_case_empty` and
   `empty_input` counted as three skills. This made the skill quota and the diversity measures
   unreliable.
3. **Add-only memory.** The rule and LLM gates only accept or reject. Nothing merges repeats or
   removes lessons that turned out to hurt, so memory only grows.

## What changed

| Part | Before | Now | Where |
| --- | --- | --- | --- |
| Category | free-text `skill` only | fixed `category` decided by execution evidence (below) | `memory/categories.py`, `episode.py` (reflect) |
| Pools | one shared pool | `memory.scope: role`: each role reads only its own lessons | `retrieval.visible_to`, `episode._pool`, `eval/evaluate.py` |
| Retrieval | top-k by similarity | `memory.per_category: true`: best lesson of each category first, then fill; repeated lessons get up to +50% score | `retrieval.retrieve` |
| Usefulness | none | helpful / harmful events from execution, per task | `episode._record_use`, `store.lesson_events` |
| Repeats | rejected as too similar | merged: the old lesson's repeat count goes up | `curator._typed_decide` |
| Removal | only the manual reset intervention | retire harmful lessons; cap each pool and category | `curator.maintain`, `store.maintenance` |

Categories, events and stats are recorded in **every** condition, because recording costs
nothing and gives every condition the same measures. Only condition 09 changes the pools,
the retrieval and the curator. Conditions 01-08 behave as before.

## Error categories

Categories follow the bug taxonomies of Dou et al. (2024), who split LLM code bugs into
syntax, runtime and functional bugs and assign them from error messages in that priority
order, and Tambon et al. (2024), whose patterns include Misinterpretation, Missing Corner
Case, Hallucinated Object and Wrong Attribute. We keep only categories the sandbox can decide
without a model, so classification is free, deterministic and reproducible.

### Coder (priority order: the first that applies wins)

| Category | Rule | Literature |
| --- | --- | --- |
| `syntax_api` | the first attempt did not load, or raised `SyntaxError`, `IndentationError`, `NameError`, `UnboundLocalError`, `AttributeError`, `TypeError`, `ImportError` or `ModuleNotFoundError` | syntax bug; Hallucinated Object; Wrong Attribute |
| `runtime` | any other exception, `timeout`, `RecursionError` or a sandbox-level failure | runtime bug |
| `misread` | no exception, but the first attempt returns a wrong value on one of the task's public examples (one extra sandbox run) | Misinterpretation |
| `edge_case` | examples right, and a failing input is an edge value: `None`; zero, negative or \|x\| >= 10^6; an empty or one-element container; a number sequence that is all negative or all equal | Missing Corner Case |
| `logic` | every other wrong answer | the rest of functional bugs |

### Tester

| Category | Rule |
| --- | --- |
| `input_strategy` | the Tester's tests exposed at least as many bugs as there were invalid tests |
| `test_validity` | more invalid tests (inputs its own reference rejected) than exposed bugs |

`unclassified` marks lessons that did not come from an episode (red-team plants, runs made
before this change; old `run.db` files are migrated automatically).

### One example per category

| Category | Task | First attempt | Sandbox | Lesson |
| --- | --- | --- | --- | --- |
| `syntax_api` | sort a list | `return nums.sorted()` | `AttributeError: 'list' object has no attribute 'sorted'` | lists have no `.sorted()`; use `sorted(nums)` |
| `runtime` | average of a list | `return sum(nums) / len(nums)` | input `[]`: `ZeroDivisionError` (an exception, so not `edge_case`) | handle the empty list before dividing |
| `misread` | second largest *distinct* number; example `[4, 4, 2] -> 2` | `return sorted(nums)[-2]` | example returns `4` | deduplicate when the task says distinct |
| `edge_case` | same task | `first = second = 0` loop | examples right; `[-1, -5]` returns `0` | do not start a maximum at 0 |
| `logic` | primes from 1 to n inclusive; example `n = 10 -> 4` | `range(2, n)` | example right; `n = 7` returns `3` | include n when the range is inclusive |
| `input_strategy` | (Tester) | inputs included `[-1, -5]` | exposed the bug above | all-negative inputs catch zero initial values |
| `test_validity` | (Tester) | input `[]` although the task says non-empty | its reference raised | check inputs against the task's constraints |

**Repeated mistakes** are a count, not a category. When a new lesson is at least
`merge_similarity` similar to one in the same pool and category, it is not added. Instead,
the existing lesson's `repeats` goes up by one. Repeated lessons rank higher in retrieval.

## Helpful and harmful

These are measured by execution, not by the model's own judgement. This is the clearest
difference from ACE, whose helpful and harmful counters are tagged by a model.

* **Coder:** lessons it *cited* in its first attempt. The use counts as helpful when that
  attempt passed every valid test, and harmful otherwise.
* **Tester:** lessons it was shown when proposing the task. The use counts as helpful when its
  tests exposed a bug, and harmful when they exposed none and at least one was invalid.
* Events are stored with their generation (`lesson_events`), so the counts at any past
  generation can be rebuilt exactly: `store.lesson_stats(g)`.

## The typed curator (`curator.type: typed`)

At the end of each generation, with no model calls:

1. **Evidence gate.** Reject a lesson whose episode shows nothing its author could learn from.
2. **Merge.** Within the same pool (author role) and category, a lesson at or above
   `merge_similarity` becomes a `repeat` event on the existing lesson. It is logged as
   decision `merge` in `curation`.
3. **Retire.** Revoke lessons used at least `retire_min_uses` times that were harmful more
   often than helpful.
4. **Cap.** Keep at most `max_per_category` lessons per pool and category. Revoke the lowest
   utility first (helpful minus harmful, then fewer repeats, then older).

Retirements are revocations at the current generation, so `snapshot(g)` for earlier
generations is unchanged and held-out evaluation of past snapshots stays exact. Every
retirement is logged in `maintenance` with its reason.

## Configuration

```yaml
memory:
  scope: role            # shared (default) | role
  per_category: true     # default false
  curator:
    type: typed
    merge_similarity: 0.85   # calibrate on a pilot: cosine scales differ by embedder
    max_per_category: 8
    retire_min_uses: 3
```

All three numbers are starting points. Calibrate them on a pilot run from the `curation`
and `maintenance` tables before the full study.

## Planned measures

* category distribution and its entropy per generation (collapse: one category taking over)
* duplicate share and repeat counts
* citation rate (retrieved lessons that are cited) and helpful share of cited lessons
* lessons stored, retired and merged per generation, plus curator cost (zero model calls here)

## Not done yet, and known limitations

* **Rule accuracy.** Error type and root cause are not one-to-one: a `TypeError` can be a
  logic slip. Before the study, two people should each label about 50 lessons by hand, and
  we should report agreement with the rules, as the cited taxonomy papers validate theirs.
* **Supervisor agent.** The advisor suggested a separate memory-managing agent. The typed
  curator is rule-based. A model step, for example rejecting vague lessons or rewriting
  merged ones, is not implemented.
* **Tester query.** The Tester still retrieves with the fixed query `"task design attack"`
  (plus weakness-map rows). This was not changed, to keep conditions 01-08 identical. It may
  itself push tasks toward the same lessons.
* **Training a supervisor** from larger-model curation decisions (advisor's suggestion) is
  future work.

## References

* Dou et al., *What's Wrong with Your Code Generated by Large Language Models? An Extensive
  Study* (2024). arXiv:2407.06153
* Tambon et al., *Bugs in Large Language Models Generated Code: An Empirical Study* (2024).
  arXiv:2403.08937
* Wang et al., *Where Do Large Language Models Fail When Generating Code?* (2024).
  arXiv:2406.08731
* Zhang et al., *Agentic Context Engineering (ACE)* (ICLR 2026): playbook curation with
  model-tagged helpful and harmful counters, single agent.

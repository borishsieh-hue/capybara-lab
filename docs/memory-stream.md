# Building memory from a stream of problems (`capylab stream`)

Stage 2 of the proposal: build memory the way published memory work does (ReasoningBank,
ICLR 2026), with our two roles sharing it.

## What happens per problem (oldest first)

1. The paired protocol runs with the lessons written so far: the Coder answers, the Tester writes
   tests and its own reference (checked against the statement's examples), up to 3 repairs.
   Retrieval is the same as condition C (top-k, default 4).
2. A judge decides whether the problem counts as solved:
   * `judge: tester` (default): the Tester's visible tests, at least `success_min_tests` of them.
     No ground truth, as in ReasoningBank.
     With `examples_fallback`, a problem the Tester cannot judge (reference rejected or too
     few valid tests) is judged by the statement's public worked examples; with
     `examples_gate`, a Tester "solved" must also pass them. These examples are part of the
     statement, visible to any contestant (AlphaCode filters samples the same way); hidden
     tests are never used. Each lesson records `judged_by` (tester, examples,
     tester+examples, hidden), and `summary.json` reports wrong verdicts per source.
   * `judge: hidden`: the benchmark's hidden tests. An upper bound that is not available in
     real use.
3. Each role writes at most one lesson from what it saw:

   | Role | When | Lesson about |
   | --- | --- | --- |
   | Coder | judged failed | what would have prevented the failure (sees its code and the failing visible tests) |
   | Coder | judged solved | a reusable technique from its solution |
   | Tester | its tests broke the Coder | designing inputs that expose such bugs |
   | Tester | no test broke the Coder | inputs more likely to expose a weakness |
   | Tester | its reference failed the examples | the specific mistake |

4. The lessons are approved at once. Problem *i* is generation *i*, so problem *i + 1* reads them.

Hidden results (A = first attempt, B = after repairs) are recorded in `stream.json` for
analysis only; they never reach a prompt.

Lessons must follow the form "When <feature recognisable from a statement>, <specific action>,
because <why>"; advice any competent programmer follows (avoid exponential algorithms, split the
input, test edge cases or the maximum size) and story-specific names are refused in the prompt,
and lessons not in this form are dropped (`lessons_rejected_form` in `summary.json`).

## Two ways to use it

| | Command | Result |
| --- | --- | --- |
| Learn, then test (main) | `capylab stream` on an earlier window, then `capylab pilot --memory-run <run> --memory-generation <last>` on the test window, with an `--memory-mode empty` control | memory effect on unseen later problems |
| Learn while testing (as in ReasoningBank) | `capylab stream` on the test window itself, compared with `capylab pilot` (no memory) on the same window | cumulative success with growing memory |

```bash
capylab stream --config configs/stream_livecodebench_early.yaml --llm gpt-oss-20b --out runs/stream-early --allow-paid
```

Options: `--judge hidden`, `--embedder sentence-transformers:all-MiniLM-L6-v2`,
`--dedup 0.85`, `--resume`.

## Outputs

* `run.db`: the memory, one generation per problem (works as `--memory-run`).
* `stream.json`: per problem, the hidden results, the visible tests, the judged outcome, the
  lessons written and the lessons shown.
* `summary.json`: totals, lessons by source, and how often the judge was wrong
  (`judged_solved_but_wrong` = false successes, `judged_failed_but_right`).

The judge's error counts are the first measurement for the question "who judges success
while memory is built".

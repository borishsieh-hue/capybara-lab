# Retrieval methods and how we measure them

## Methods (condition C and `capylab stream`)

| Option | Values | Meaning |
| --- | --- | --- |
| embedder | `hashing` (default), `sentence-transformers:all-MiniLM-L6-v2` | first ranking: word overlap, or meaning |
| rerank | `none` (default), `bm25`, `rrf`, `llm` | re-order the embedder's top `candidates`: by BM25 keyword score, by fusing both ranks (reciprocal rank fusion), or let the model pick k of them (one extra call per pool per problem) |
| candidates | 10 (default) | how many of the embedder's lessons are re-ranked |
| pools | `shared` (default), `by_role` | one retrieval for both roles, or each role retrieves from its own lessons only |
| k | 4 (default) | lessons shown per role |
| query | `statement` (default), `summary` | retrieve with the problem statement, or with a 2-3 sentence model-written summary of the technique, format and pitfalls (one extra call per problem; agents never see it) |

`pilot`: `--memory-embedder`, `--memory-rerank`, `--memory-candidates`, `--memory-pools`,
`--memory-query`. `stream`: `--embedder`, `--rerank`, `--candidates`, `--pools`, `--query`.

Why `summary`: LiveCodeBench statements are long and often open with a story. MiniLM reads only
about the first 256 tokens, so it mostly sees the story; word matching is diluted by story words.

MiniLM needs `uv pip install torch --index-url https://download.pytorch.org/whl/cpu &&
uv pip install -e ".[embeddings]"`.

## Measuring retrieval (two steps)

1. Label once (paid, about one call per problem per 40 lessons):

   ```bash
   capylab relevance-label --config configs/paired_livecodebench40.yaml \
     --memory-run runs/stream-jan --memory-generation 51 --llm gpt-oss-20b \
     --out runs/labels-jan-test40.json --allow-paid
   ```

   For each test problem the LLM reads the stored lessons and marks the ones that would
   concretely help on that problem (input format, algorithm, edge cases, tests that break a wrong
   solution). Generic advice is not relevant.

2. Compare methods, offline and free:

   ```bash
   capylab retrieval-eval --labels runs/labels-jan-test40.json \
     --config configs/paired_livecodebench40.yaml --memory-run runs/stream-jan --memory-generation 51
   ```

   To include summary-query methods, write the summaries once (about one call per problem) and
   pass them:

   ```bash
   capylab query-summaries --config configs/paired_livecodebench40.yaml --llm gpt-oss-20b \
     --out runs/queries-test40.json --allow-paid
   capylab retrieval-eval ... --queries runs/queries-test40.json
   ```

   Model picks (`rerank: llm`) are written once and passed with `--picks`:

   ```bash
   capylab llm-picks --config configs/paired_livecodebench40.yaml --memory-run runs/stream-jan \
     --memory-generation 51 --queries runs/queries-test40.json --candidates 15 \
     --llm gpt-oss-20b --out runs/picks-test40.json --allow-paid
   capylab retrieval-eval ... --queries runs/queries-test40.json --picks runs/picks-test40.json
   ```

   When the same model labels and picks, its picks are graded by its own judgement: label with
   another model (`relevance-label --llm qwen3.5-9b`) for a fair score.

| Measure | Meaning |
| --- | --- |
| coverage | problems with at least one relevant lesson in memory (best possible; low = memory lacks content) |
| hit@k | problems where at least one shown lesson is relevant |
| precision@k | share of shown lessons that are relevant |
| recall@k | share of a problem's relevant lessons that were shown |

Per-role pools show k lessons to each role (up to 2k in all): compare them with shared pools by
precision, not by hit or recall.

Labels come from one LLM and are not checked by people; use them to compare methods on the same
labels, not as absolute truth.

## Worked-example memory (`memory.kind: examples`)

Instead of one-line lessons, keep the solved problems of a stream run with the Coder's code and
show the Coder the k most similar ones (by the summary query); the Tester sees none.

```bash
capylab build-examples --memory-run runs/stream-jan2-tester --out runs/examples-jan2-tester \
  --llm gpt-oss-20b --allow-paid
capylab pilot --config configs/paired_livecodebench40.yaml --llm gpt-oss-20b \
  --memory-run runs/examples-jan2-tester --memory-generation 0 --memory-kind examples \
  --memory-k 2 --memory-query summary --samples 3 --out runs/t40v2-examples --allow-paid
```

`build-examples` prints how many stored solutions fail the hidden tests (analysis only).

## Decorrelated checks (`--stress`, `--perf-probe`)

The Coder and the Tester are the same model, so the Tester's tests tend to miss the Coder's
mistakes (both overlook the same cases). `--stress` asks the Tester for a brute-force reference
and a random small-input generator, and adds `stress_inputs` (default 40) generated inputs to its
hand-picked ones: differential testing, as in ALGO. `--perf-probe` also asks for one input at the
maximum sizes; a solution that passes the tests must finish on it within the time limit, or the
Coder gets a "too slow" repair turn (no expected output is needed). Rows record
`stress_generated`, `stress_kept`, `probe`, `probe_failures`.

## Fresh solutions instead of repairs (`--resample`)

With `--resample`, a solution that fails the Tester's suite is not repaired: the Coder is asked
for a fresh solution with the original prompt and its own sampling seed (seed + 1000·i). The
budget is the same as repair (1 + `max_repairs` Coder calls). The first solution that passes the
suite (and the speed probe, with `--perf-probe`) is kept; if none passes, the one that passes the
most tests. Rows record `resample_pick` (which attempt was kept); `repairs` counts the extra
solutions. Repair stays the default and is unchanged.

## Memory timing, readers and admission

* `--memory-coder-only`: only the Coder reads lessons; the Tester sees none.
* `--memory-at-repair`: nothing is shown at the first attempt; at each repair the Coder is shown
  lessons retrieved for the problem together with the failing tests (rows: `repair_memory_ids`).
* `capylab lesson-utility` + `--memory-admit FILE`: utility-gated admission. Each Coder lesson is
  tried on the `--neighbors` (3) earlier problems most similar to it, its source problem first; the
  Coder writes a first solution with and without the lesson (2 samples without), and the
  statement's public examples decide pass or fail (no hidden tests). Utility = sum of (pass with)
  minus (pass rate without); lessons with utility > 0 are admitted. `--memory-admit` keeps only
  admitted Coder lessons (Tester lessons are untouched).

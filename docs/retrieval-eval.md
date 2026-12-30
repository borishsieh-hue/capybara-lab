# Retrieval methods and how we measure them

## Methods (condition C and `capylab stream`)

| Option | Values | Meaning |
| --- | --- | --- |
| embedder | `hashing` (default), `sentence-transformers:all-MiniLM-L6-v2` | first ranking: word overlap, or meaning |
| rerank | `none` (default), `bm25`, `rrf` | re-order the embedder's top `candidates`: by BM25 keyword score, or by fusing both ranks (reciprocal rank fusion) |
| candidates | 10 (default) | how many of the embedder's lessons are re-ranked |
| pools | `shared` (default), `by_role` | one retrieval for both roles, or each role retrieves from its own lessons only |
| k | 4 (default) | lessons shown per role |

`pilot`: `--memory-embedder`, `--memory-rerank`, `--memory-candidates`, `--memory-pools`.
`stream`: `--embedder`, `--rerank`, `--candidates`, `--pools`.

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

| Measure | Meaning |
| --- | --- |
| coverage | problems with at least one relevant lesson in memory (best possible; low = memory lacks content) |
| hit@k | problems where at least one shown lesson is relevant |
| precision@k | share of shown lessons that are relevant |
| recall@k | share of a problem's relevant lessons that were shown |

Labels come from one LLM and are not checked by people; use them to compare methods on the same
labels, not as absolute truth.

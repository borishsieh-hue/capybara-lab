# Condition C: B plus a frozen memory snapshot

The paired pilot compares three conditions on the same fixed problems, all scored on hidden tests:

| Condition | Coder | Tester | Memory |
| --- | --- | --- | --- |
| A | one attempt | none | none |
| B | up to 3 repairs from the Tester's failing tests | writes inputs and a reference | none |
| C | as B | as B | lessons from one generation of a generation-loop run, frozen |

The main result is C − B. A run with memory also reports its own initial attempt, which is A with memory.

## How C works

- The snapshot is the set of lessons approved by the end of the chosen generation and not revoked (`RunStore.snapshot`). The loop's agents in the next generation saw the same set.
- `run.db` is copied before it is opened. Nothing is written back, and no lessons are added during evaluation. The trace records the same snapshot before and after each problem.
- For each problem, up to `k` lessons (default 4) are retrieved by similarity to the problem text, with the same function the loop uses. The Coder sees them in every turn. The Tester sees them too unless `tester_reads: false`.
- The manifest stores a fingerprint of the snapshot (count, authors, SHA-256 of the lessons) and the memory settings, so `--resume` refuses a run whose memory changed.

## Controls

These modes keep the same memory block in the prompt and change only its content:

| Mode | Content | Question it answers |
| --- | --- | --- |
| `relevant` | top-k lessons by similarity (C) | does memory help? |
| `random` | k lessons from the snapshot at random | does relevance matter? |
| `decoy` | k length-matched irrelevant texts | does any extra advice text help? |
| `empty` | the block with no lessons | does the block itself change behaviour? |

Recent work found that agents often ignore condensed memory, so a C − B gain only counts if `relevant` also beats `decoy`.

## Running it

```bash
# B: no memory
capylab pilot --config configs/paired_humaneval20.yaml --llm gpt-oss-20b --out runs/he20-gpt-oss --allow-paid

# C: lessons after generation 4 of a loop run (same model, same problems)
capylab pilot --config configs/paired_humaneval20.yaml --llm gpt-oss-20b --out runs/he20-gpt-oss-c4 \
  --memory-run runs/loop-fixes/gpt-oss-20b/memory-only-seed42 --memory-generation 4 --allow-paid

# Control: decoy texts in the same block
capylab pilot --config configs/paired_humaneval20.yaml --llm gpt-oss-20b --out runs/he20-gpt-oss-c4-decoy \
  --memory-run runs/loop-fixes/gpt-oss-20b/memory-only-seed42 --memory-generation 4 --memory-mode decoy --allow-paid
```

The same settings can go in the YAML under `memory:` (`run`, `generation`, `mode`, `k`, `embedder`, `tester_reads`).

Use a snapshot from a loop run of the same model. A snapshot with no lessons makes C equal to the `empty` control. `summary.json` reports `memory_problems_with_lessons`.

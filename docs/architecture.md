# Architecture

## Fixed-task baseline

`capylab pilot` uses `PairedConfig` and `eval/paired_run.py` to load a fixed problem set,
check the run identity, own the archive and create a fresh `eval/paired.Pair` per problem.
The runner has no generation state, lesson store, reviewer, title history or retrieval step.
Only the trusted harness reads the archive. See [pilot operations](pilot.md).

1. The sandbox prepares hidden expectations from the canonical solution. An unusable
   reference or empty hidden suite prevents inference for that problem.
2. The initial Coder and Tester each receive a fresh system and user turn containing the
   public signature and problem text. One Coder generation supplies both conditions.
3. The harness filters proposed argument lists and computes expectations once. It compares
   each B candidate on the same reference-valid cases. Repair messages add only the last
   implementation and bounded feedback from the visible comparison.
4. After B stops, the harness judges A and B against the same hidden expectations. It
   reuses the judgment when the implementations are identical.
5. The runner saves the observation, then rebuilds exports with `eval/paired_metrics.py`.

Both workflows reuse the provider clients, structured JSON extraction, schemas,
sandbox, comparison code, feedback renderer and JSONL tracer. Only the generation workflow
below uses schema-correction turns or the mutation evaluator that shows a reference to
the Tester.

## Co-evolution episode (one generated task)

`src/capylab/episode.py` compiles a LangGraph `StateGraph` over a typed `EpisodeState`.

| Node | Actor | Output | Validation |
| --- | --- | --- | --- |
| `propose` | Tester | `TaskSpec` incl. reference solution | Pydantic shape; difficulty in range; cited lessons exist; not a near-duplicate; reference defines the function; **reference reproduces every example in the sandbox** |
| `retrieve` | system | top-k lesson ids | — |
| `code` | Coder | `CoderSolution` | defines the function; cited lesson ids were shown |
| `attack` | Tester | `AttackTests` (inputs only) | argument count and types match params |
| `judge` | sandbox | `JudgeReport` | expected outputs computed from the reference |
| `repair` | Coder | `CoderSolution` | as `code`; at most `max_repairs` rounds |
| `score` | system | `TaskScore` | — |
| `reflect` | both | ≤ 1 lesson each, stored as *pending*, with an error category from execution ([memory design](memory.md)) | skipped when memory is off |

Every structured call uses `llm/structured.py`: parse JSON, validate, send the errors back, retry
up to `max_schema_retries` times, then give up (the task records the failure reason).

## Generation loop

`src/capylab/loop.py`:

1. Build the episode environment: memory snapshot from the end of the previous generation,
   weakness map, last generation's summary, allowed difficulty range.
2. Run `tasks_per_generation` episodes (stop early on the token budget). Each task is written to
   `run.db` as soon as it ends, which makes runs resumable.
3. Score the generation, including the difficulty-band adjustment.
4. Review: auto (every pending lesson goes through the configured curator: `none` approves
   all, `rule` and `llm` gate them and log each decision to the `curation` table) or pause with
   status `awaiting_review` for a human.
   If `memory.reset_after_generation` is R, every lesson approved up to R is revoked before
   generation R+1 starts.
5. Stop when generations run out or mean difficulty stalls for `stall_generations`.

## Co-evolution data

`<run_dir>/run.db` (SQLite): `lessons`, `tasks`, `skill_results`, `generations`, `curation`, `meta`.
`<run_dir>/trace.jsonl`: one event per node with tokens, latency, outputs and validation errors.
`<run_dir>/eval/`: held-out rows, generated artifacts, cross-play matrix, evaluation trace.

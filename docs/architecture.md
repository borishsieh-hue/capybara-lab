# Architecture

## Episode (one task)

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
| `reflect` | both | ≤ 1 lesson each, stored as *pending* | skipped when memory is off |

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

## Data

`<run_dir>/run.db` (SQLite): `lessons`, `tasks`, `skill_results`, `generations`, `curation`, `meta`.
`<run_dir>/trace.jsonl`: one event per node with tokens, latency, outputs and validation errors.
`<run_dir>/eval/`: held-out rows, generated artifacts, cross-play matrix, evaluation trace.

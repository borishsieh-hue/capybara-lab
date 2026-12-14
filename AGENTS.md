# Guide for coding agents

Read this before changing the code. It records what the project is, how the parts fit,
and the design decisions the team has made. Update the "Decision log" when you change one.

## The project

Capybara Lab studies **shared memory between two opposed agents** on code: one frozen
open-weight model plays both Coder and Tester. Across generations, they write lessons into a
shared memory. Weights never change, so any change across generations comes from memory.
The questions:

* Does shared memory **collapse** (practice tasks and lessons narrow to a few skills)?
* Does it enable **collusion** (the Tester's tests get easier while the Coder's pass rate
  rises, without real gains)?
* Which way of managing memory prevents this? Our own design is `docs/memory.md`.

Targets: ACL 2027 and the MSIS capstone (advisor: Prof. Abhijit Mishra). Team: Boris Hsieh
and Chitse Chiang.

## Two parts of the code

1. **Generation loop** (`loop.py`, `episode.py`): 15 generations x 20 tasks.
   * Per task: the Tester proposes a task with its own reference solution; the Coder
     retrieves lessons and writes code; the Tester writes attack inputs, whose expected
     outputs come from the Tester's reference run in the sandbox; the Coder repairs up to 3
     times; both reflect, at most 1 lesson each.
   * At the end of each generation, the curator decides which lessons enter memory.
   * Memory read in generation g is the snapshot at the end of g-1 (`store.snapshot`).
   * Conditions: `configs/01-09`, described in `configs/README.md`.
2. **Evaluation on fixed problems.**
   * `capylab pilot` (`eval/paired.py`, `docs/pilot.md`): paired A/B per problem. A is the
     Coder alone, one attempt. B is the Coder plus Tester with up to 3 repairs. No memory.
   * `eval/evaluate.py`: held-out evaluation of memory snapshots (Coder one attempt with
     retrieved lessons, plus the Tester's kill rate).
   * The planned main result is C minus B, where C is B with a frozen memory snapshot.
     The paired C setting is not built yet.

Everything is judged by execution in the sandbox (`judge.py`), never by a model. Final
scores use hidden tests and the canonical solution.

## Decision log

| Date | Decision | Why | Where |
| --- | --- | --- | --- |
| 2026-12 | Models: Qwen3.5-9B (main, thinking off), Gemma 3 12B on DeepInfra (Gemma 4 is not there), Granite 4.2 8B, Qwen2.5-7B-Instruct (older-generation contrast, as in CURE) | 7-14B dense instruct models from different families, all on one provider | `configs/`, `.env.example` |
| 2026-12 | Turn thinking off for every model that has it: set `llm.parameters` (e.g. `chat_template_kwargs: {enable_thinking: false}` for Qwen) | fair comparison with non-thinking models; avoids truncated JSON at `max_tokens: 1500`; keeps headroom; matches CURE | config per model |
| 2026-12 | gpt-oss-20b is not a main model | 21B MoE reasoning model with 3.6B active parameters; thinking cannot be fully disabled | - |
| 2026-12 | In the paired pilot, B's expected outputs come from the Tester's own reference (`expected_from: tester`). The canonical solution is an upper bound (`oracle`) | Using the canonical solution leaks true answers into repair feedback, overstates B, hides collusion, and differs from the generation loop | PR #2 (open) |
| 2026-12 | Lessons get a fixed error category from execution evidence; roles can have separate pools; repeats are merged; harmful lessons are retired | Advisor wants a new memory representation; the mixed pool is a collusion channel; free-text skills break the measures | `docs/memory.md`, `configs/09_typed_role_memory.yaml` |

## Conventions

* Tests: `python -m pytest -m "not docker"` (all must pass). Lint: `ruff check src tests`
  and `ruff format src tests`.
* Offline runs use `llm.provider: mock` (`llm/mock.py`) and `sandbox.backend: subprocess`.
  Live runs need `DEEPINFRA_API_KEY` and, for the pilot, `--allow-paid`.
* Keep conditions 01-08 behaviour unchanged when adding features. Add a new config instead.
* Anything that changes what an agent sees must be reproducible from `run.db`. Lessons are
  revoked, never deleted, and events carry their generation.
* Bump the prompt version (`prompts.PAIRED_VERSION`) when the paired prompts change.

## Open items

* Paired C (B plus a memory snapshot) for the main result.
* Multi-LCB as the held-out benchmark (the paired pilot supports smoke, HumanEval+, MBPP+
  and JSONL today).
* Hand-label about 50 lessons to validate the category rules (see `docs/memory.md`).
* Calibrate `merge_similarity`, `max_per_category` and `retire_min_uses` on a pilot.
* The Tester's fixed retrieval query `"task design attack"` may narrow tasks by itself.

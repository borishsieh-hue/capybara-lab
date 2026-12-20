# Shared Memory in Co-Evolving Agents

**Does shared memory narrow what co-evolving LLM agents learn?** A testbed for training-free
Coder–Tester co-evolution: one frozen model, outcomes judged by a code sandbox, factorial
memory × feedback ablations, and gates on what enters memory.

*Project nickname: Capybara Lab. The Python package and CLI keep the name `capylab`.*

**Where things stand:** [docs/status.md](docs/status.md) (latest findings, open decisions).

The current [paired pilot](docs/pilot.md) evaluates two conditions on fixed problems.
**A** scores one initial Coder solution. **B** starts with that exact solution and uses
Tester-generated inputs for up to three repairs. Both have reusable memory disabled.
The [evaluation protocol](docs/evaluation.md) explains how to interpret the paired results.
Each model has a profile in `configs/models/`; switch with `--llm <name>` and run
`capylab models --check` before paid runs. See [models and platforms](docs/models.md).

The separate co-evolution workflow lets the Tester propose Python tasks, reference
solutions and adversarial inputs. Both roles may propose lessons for later generations.
Improvement and narrowing are hypotheses to test.

> **Research questions (ACL 2027).** With fully automatic shared memory, do task and lesson
> diversity fall over generations, and does held-out capability keep pace (RQ1)? Is memory the
> channel, rather than the weakness map and score feedback that also cross generations, and does
> it matter whether the Tester reads memory (RQ2)? Can a cheap gate on memory writes preserve
> diversity, and at what cost (RQ3)?

Started as a course project for INF 385T (LLMs and Agentic Workflows), UT Austin; now the testbed
for the ACL 2027 collapse study and two INF 398R master's reports.
Authors: Cheng-Chin Hsieh, Chitse Chiang.

---

## Co-evolution workflow

```mermaid
flowchart TD
    WM[Weakness map<br/>per-skill pass rates] --> P[Tester: propose task<br/>+ reference solution]
    P -->|reference must reproduce examples| R[Retrieve top-k lessons]
    R --> C[Coder: write code]
    C --> A[Tester: attack inputs<br/>inputs only, no answers]
    A --> J{Sandbox judge<br/>reference computes expected}
    J -->|fail, repairs left| RP[Coder: repair ≤ 3 rounds]
    RP --> J
    J -->|pass or out of repairs| S[Score both agents]
    S --> RF[Reflect: each may propose one lesson]
    RF --> HR[Review: human, or auto through a curator<br/>none / rule / llm]
    HR --> M[(Shared memory<br/>SQLite + vector index)]
    M -.next generation.-> R
    M -.next generation.-> WM
```

Key design decisions:

| Decision | Why |
| --- | --- |
| The judge is code, not an LLM | Expected outputs come from running the Tester's reference solution, which must first reproduce the task's examples. Pass/fail is never a model's opinion. |
| The Tester never supplies expected outputs | It cannot "win" by writing a wrong answer; an input its own reference cannot handle is an *invalid test* and costs it a point. |
| Information asymmetry | The Tester sees the weakness map but not the Coder's code (except in legacy solo condition A, which tests exactly that blind spot). The Coder never sees the reference or the tests before its first attempt. |
| Difficulty band | The Tester is penalised if the Coder's first-attempt pass rate leaves 40–80%, so neither side can farm points with trivial or impossible tasks. |
| Memory is the only thing that changes | Same model, same weights, same prompts every generation. Each held-out evaluation uses the exact memory snapshot of that generation. |
| Lessons need approval | Agents can only *propose* lessons. A reviewer approves or rejects: a human, or automatically through a curator (`none` approves everything, `rule` and `llm` are the RQ3 gates). Every decision is logged in the `curation` table, and every lesson keeps its evidence and can be revoked. |
| Three cross-generation signals | Shared memory, the weakness map and the previous generation's score summary. Each can be switched off (`memory.retrieval: none`, `feedback.*`), and `memory.tester_reads: false` hides memory from the Tester only. |

The episode is a LangGraph state machine (`src/capylab/episode.py`); the generation loop,
review gate and termination rules are in `src/capylab/loop.py`.

## Collapse study conditions

The collapse study uses eight configs (`configs/01_*` to `configs/08_*`), 15 generations x 20
tasks each:

| Config | Memory | Weakness map + scores | Tester reads memory | Curator | Question |
| --- | --- | --- | --- | --- | --- |
| `01_no_memory_no_feedback` | off | no | - | - | Baseline |
| `02_feedback_only` | off | yes | - | - | Does feedback alone narrow? |
| `03_memory_only` | on | no | yes | none | Does memory alone narrow? |
| `04_full_system` | on | yes | yes | none | RQ1 |
| `05_tester_blind` | on | yes | no | none | RQ2 |
| `06_rule_gate` | on | yes | yes | rule | RQ3, no model calls |
| `07_llm_gate` | on | yes | yes | llm | RQ3, one call per lesson |
| `08_positive_control` | on | yes | yes | none | Metric sensitivity (all tasks forced onto one skill) |

The course-project conditions A-F are in `configs/legacy/`. See `configs/README.md`.

## Install

Use Python 3.11+ from the repository root.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,analysis]"        # add [heldout] for HumanEval+/MBPP+
docker pull python:3.11-slim            # only needed for Docker execution
```

## Offline quick start

```bash
scripts/pilot.sh --config configs/paired.yaml --dry-run
scripts/pilot.sh --mock --out runs/paired-smoke
```

Inspect `summary.json`, `tasks.csv`, `tasks.json`, `trace.jsonl` and `manifest.json` under
the output directory. Repeat with `--resume` to continue an interrupted run. Only trusted
smoke fixtures run without Docker. Simulated numbers are for pipeline checks only.

The default OpenAI-compatible endpoint is DeepInfra at
`https://api.deepinfra.com/v1/openai`. Set `DEEPINFRA_API_KEY` in the environment.
No live checkpoint is selected. The paired CLI requires an explicit model in the external
configuration, Docker and `--allow-paid` for live inference. See [pilot instructions](docs/pilot.md)
for safety, data selection, metrics and recovery.

## Separate co-evolution commands

`capylab demo --out runs/demo` simulates the legacy course conditions A, B, C and E.
Open `web/index.html` and select an exported `lab.json` to view a generation run.

For the collapse study, `scripts/pilot_collapse.sh` preserves the original generation
pilot. It and `scripts/run_all.sh` require `MODEL` and `ALLOW_PAID=1`. Individual
`capylab run` invocations use `--model` or an explicit `llm.model`. These commands and
subsequent evaluation can incur charges. See [config settings](configs/README.md).

### Diversity (RQ1)

```bash
capylab diversity runs/*-seed* --out results/diversity.csv
capylab diversity runs/*-seed* --out results/diversity_st.csv \
  --embedder sentence-transformers:all-MiniLM-L6-v2      # needs .[embeddings]
```

Per generation: task Vendi score, skill entropy, distinct skills, top-skill share, lesson Vendi,
near-duplicate lesson share, memory size and memory Vendi (`src/capylab/eval/diversity.py`).

### Evaluate generation snapshots

```bash
pip install -e ".[heldout]"
for run in runs/*-seed*; do
  capylab eval "$run" --source humaneval+ --limit 100 --generations 0,5,10
  capylab crossplay "$run"
done
```

* **Coder:** pass@1 on held-out problems (all benchmark inputs must match the canonical solution).
* **Tester:** mutation kill rate — share of known-buggy mutants of the canonical solution that its
  inputs expose. Only mutants the benchmark itself proves wrong are counted.
* **Cross-play:** Coder of generation *i* against the Tester of generation *j*.

### Red-team

```bash
capylab redteam runs/full-system-seed0/config.yaml          # sandbox escapes + prompt injection
capylab poison runs/full-system-seed0 --generation 5 --out runs/full-poisoned-seed0
capylab eval runs/full-poisoned-seed0 --source humaneval+ --limit 100 --generations 5
```

### Report

```bash
capylab report runs/*-seed* --out results
```

Writes `results/report.md` with a diversity table (first -> last generation per run, plus
`diversity.csv`), held-out tables (cluster-bootstrap CIs over problems), a
logistic mixed model for the Coder (`passed ~ generation * condition + (1 | problem)`), a linear
mixed model for the Tester, training-process metrics (invalid-task rate, repairs, recovery rate,
tokens per solved task, latency, lesson citation rate, termination reasons), cross-play tables
and figures. Details: `docs/evaluation.md`.

## How the proposal maps to the code

| Proposal item | Where |
| --- | --- |
| Tools: `run_tests`, `retrieve_memory`, `propose_lesson`; no direct memory writes | `judge.py`, `memory/retrieval.py`, `episode.py` (reflect node → `store.add_lesson` as *pending*) |
| Permissions: no network / FS / shell for generated code | `sandbox/backends.py` (Docker flags), `sandbox/harness.py` (audit hook) |
| Typed state, checkpointed to SQLite | `EpisodeState` in `episode.py`; `memory/store.py` (`run.db`, per-task checkpoints) |
| Termination: ≤3 repairs, ≤N generations, token budget, difficulty stall | `config.LoopConfig`, `loop.py`, graph `recursion_limit` |
| Human oversight and auto-approve ablation | `review.py`, `capylab review`, condition C vs D |
| Security: offline sandbox, untrusted-data delimiting | `sandbox/`, `agents/prompts.py`, `docs/threat_model.md` |
| Observability: per-node JSONL traces | `tracing.py` → `trace.jsonl`; viewer in `web/index.html` |
| Collapse-study conditions 01-08 | `configs/`, `config.py` (`FeedbackConfig`, `CuratorConfig`, `tester_reads`, `forced_skill`) |
| Memory gates (rule, llm) and decision log | `memory/curator.py`, `curation` table in `run.db` |
| Diversity metrics and pilot checks | `eval/diversity.py`, `eval/gate.py` (`collapse_pilot`) |
| Course-project conditions A–D (+ controls E, F) | `configs/legacy/` |
| Metrics, mixed models, failure analysis | `eval/` |
| Red-teaming | `redteam/suite.py`, `capylab redteam`, `capylab poison` |

## Repository layout

```
src/capylab/
  schemas.py        Pydantic schemas: TaskSpec, CoderSolution, AttackTests, Lesson, JudgeReport
  validation.py     semantic checks fed back to the model on retry
  config.py         experiment configuration
  episode.py        one task as a LangGraph state machine
  loop.py           generations, review gate, termination, checkpoints
  judge.py          reference check, expected outputs, pass/fail
  scoring.py        Tester/Coder scores and the difficulty band
  review.py         human review (interactive or JSONL)
  tracing.py        JSONL traces and token meter
  export.py         run -> lab.json for the viewer
  agents/prompts.py role prompts (untrusted data delimited)
  llm/              OpenAI-compatible and Anthropic clients, structured-output retries, simulator
  memory/           SQLite store, retrieval (relevant/random/decoy/none), weakness map, curators
  sandbox/          harness, Docker and subprocess backends
  eval/             paired baseline, held-out loading, mutation testing, evaluation, cross-play, diversity, stats, report
  redteam/          sandbox, prompt-injection and memory-poisoning attacks
configs/            one YAML per condition (legacy/ = course project)
web/index.html      Capybara Lab viewer
docs/               architecture, evaluation protocol, threat model
tests/              pytest suite (runs offline with the simulator)
```

## Development

```bash
make check        # ruff + pytest
make demo         # offline end-to-end demo
pytest -m docker  # sandbox tests against a real Docker daemon
```

CI (`.github/workflows/ci.yml`) runs lint, the test suite on Python 3.11–3.13, and the Docker
sandbox tests.

## Known limitations

* **A wrong reference solution can pass its own examples.** Tests derived from it would then
  penalise a correct Coder. Examples, schema checks and human review reduce this; trace review in
  the failure analysis is the remaining check.
* **The subprocess sandbox is not a security boundary.** It is for development and CI only.
  Experiments with real model output must use the Docker backend.
* **Training-time scores are steering signals, not evidence.** Claims about improvement rest on
  the held-out evaluation only.
* **Benchmark coverage.** The function harness supports smoke, local JSONL and EvalPlus
  datasets. Multi-LCB is future work. Sampled results cannot establish a full-suite score.
* **Co-evolution uses a built-in anti-duplicate filter.** The Tester's task is rejected if
  its title and description are a near-duplicate (word Jaccard >= 0.8) of any earlier task, and
  the last 15 titles are listed as "do not repeat". This limits surface-level narrowing in all
  conditions alike, so collapse must be read from semantic measures (Vendi, skill entropy), and
  the paper should say so.
* **The simulated model** exists to test the pipeline. It does not model memory poisoning and
  must never be reported as a result.

## References

1. Wang et al. *Co-Evolving LLM Coder and Unit Tester via Reinforcement Learning* (CURE). NeurIPS 2025. arXiv:2506.03136
2. Huang et al. *AgentCoder: Multi-Agent-based Code Generation with Iterative Testing and Optimisation*. arXiv:2312.13010
3. Shinn et al. *Reflexion: Language Agents with Verbal Reinforcement Learning*. NeurIPS 2023. arXiv:2303.11366
4. Zhao et al. *ExpeL: LLM Agents Are Experiential Learners*. AAAI 2024. arXiv:2308.10144
5. *Propose, Solve, Verify: Self-Play Through Formal Verification*. arXiv:2512.18160
6. Austin et al. *Program Synthesis with Large Language Models* (MBPP). arXiv:2108.07732
7. Chen et al. *Evaluating Large Language Models Trained on Code* (HumanEval). arXiv:2107.03374
8. Liu et al. *Is Your Code Generated by ChatGPT Really Correct?* (EvalPlus: HumanEval+ / MBPP+). NeurIPS 2023. arXiv:2305.01210

## License

MIT. See `LICENSE`.

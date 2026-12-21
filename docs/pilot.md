# Paired baseline pilot

See [the architecture](architecture.md) for the design. Each fixed problem
produces two observations from a single initial Coder response. A keeps that response.
B tests it and can repair it up to three times. Neither role has reusable memory. By default the
Tester supplies the expected outputs itself; the canonical solution is used only for the
final hidden-test verdict and to score the Tester's expected outputs.

## Offline checks

From the repository root, activate a Python 3.11+ environment with the project installed.

```bash
python -m pip install -e '.[dev,analysis]'
scripts/pilot.sh --config configs/paired.yaml --dry-run
scripts/pilot.sh --mock --out runs/paired-smoke
scripts/pilot.sh --mock --out runs/paired-smoke --resume
pytest -m 'not docker'
```

The shell entry point forwards options to `capylab pilot`. A dry run validates the YAML
without loading a dataset, opening a client, starting Docker or writing artifacts. It does
not verify model availability or credentials. The built-in simulator and smoke problems use
trusted fixtures with the development subprocess backend when you pass `--mock`. The
figures from this check have no research interpretation.

## External configuration

Copy [the template](../configs/paired.yaml) to a private path. Options are validated
by `PairedConfig`. Unknown keys, including generation and memory settings, are errors.

| Key | Interpretation |
| --- | --- |
| `source` | `smoke`, `jsonl:<path>`, `humaneval+` or `mbpp+`. EvalPlus requires the heldout extra and can download data. Mock mode accepts only smoke or local JSONL. |
| `limit`, `seed` | Optional problem sampling without replacement. A limit requires an explicit seed. The same seed is passed to OpenAI-compatible generation when provided. |
| `max_inputs` | Optional EvalPlus input cap. The loader samples deterministically by task ID. With no cap, the paired runner requests all available inputs. |
| `llm` | Explicit checkpoint in `model` for live use. See [provider settings](../configs/README.md). Both roles use the same client. |
| `rates` | Optional pair of input and output USD rates per million tokens. Estimates only. No price lookup or spending cap. |
| `max_repairs` | From zero through three. Defaults to three. |
| `expected_from` | `tester` (default): the Tester also writes a reference implementation and the sandbox runs it to produce B's expected outputs, as in the generation loop. The reference must first pass any worked examples in the public prompt, or the suite is discarded. `oracle`: the canonical solution produces them, an upper bound in which the Tester never errs. |
| `sandbox` | Docker for all live use and external data. Supply a locally available image. The runner records and uses its inspected ID. |

JSONL uses one `HeldoutProblem` per line with unique `task_id`, public `prompt`
(including signature and public examples), `entry_point`, complete `canonical_solution`
and hidden `inputs` as positional argument lists. Keep pilot, practice and final evaluation
splits disjoint, including language variants. Multi-LCB and frozen-memory evaluation are deferred.

## Live execution safeguards

The default endpoint is `https://api.deepinfra.com/v1/openai`. Set `DEEPINFRA_API_KEY`
in the process environment using your secret manager or a private, ignored environment file.
[.env.example](../.env.example) lists names only. The CLI does not load files automatically.
Keep credentials out of URLs, YAML, shell arguments, prompts and datasets.

Use `--config PATH --out DIRECTORY` with a fresh directory. Live execution also requires
`--allow-paid` on every invocation, including resume. There is no automatic inference on
startup. Review the manifest settings, source, call allowance and provider prices before
authorizing use. A missing limit can select an entire benchmark. Each evaluable problem
can incur one initial call, one Tester call and up to three repairs. No schema or transport
retries are implicit.

## Archive and resume

Keep the output directory private. It contains selected hidden inputs, model responses
and executable code. Never run archived code on the host.

| File | Contents |
| --- | --- |
| `manifest.json` | Start time, effective configuration, prompt version, package source hash, environment versions, Docker image ID, task hashes and selected hidden inputs |
| `trace.jsonl` | Empty memory snapshots, normalized requests, provider responses, call IDs within each task, visible rounds, sandbox outcomes and stopping reasons |
| `tasks.json` | Atomic task checkpoint with original and terminal code, outcomes, stage times and per-call usage |
| `tasks.csv` | Flat task outcomes and usage, including separate A, B and actual totals |
| `summary.json` | [Paired metrics](evaluation.md), failure counts, timings and estimated spend |

Repeat the command with `--resume` and identical settings. A file lock prevents concurrent
writers. The runner checks the manifest and ordered task IDs before continuing. Infrastructure
failure stops the run after checkpointing. Resume skips recorded failures and continues at
the next task. A task interrupted mid-call becomes a missing observation. The runner recovers
logged usage and never reissues a potentially paid request. Missing usage makes the affected
totals unknown. Inspect incomplete runs before analysis.

## Generated problems with matched limits

Use [pilot_generated.py](../scripts/pilot_generated.py) when the Tester should invent
the problems, reference solutions and test inputs. This pilot uses no benchmark. Each
model plays both roles in two separate runs, with the weakness map and score summary
disabled. Recent titles and difficulty adjustment still operate in both runs.

| Observation | Run | Score in each generation of `summary.json` |
| --- | --- | --- |
| A · Coder before test feedback | 01, no shared lessons | `coder_first_pass_rate` |
| B · Coder + Tester after up to three repairs | 01, no shared lessons | `coder_final_pass_rate` |
| C · Coder + Tester with shared lessons | 03, memory enabled | `coder_final_pass_rate` |

A and B use the same starting code and tests. A is the first judged solution and may
include schema retries. Run 03 also records its own first-attempt score. It starts with
empty memory and can use approved lessons from generation two onward. B and C follow
separate task sequences even with the same seed. Compare their diversity over generations.
The scores are mean fractions of generated tests passed per valid task. They do not
establish accuracy on unseen problems.

The [December pilot report](../runs/generated-pilot/comparison.md) and four completed
checkpoints are in `runs/generated-pilot/`. From the repository root with the
environment activated, verify the main tables offline or preview a new run.

```bash
python runs/generated-pilot/analyze.py --check
python scripts/pilot_generated.py --out runs/generated-replication
```

The main tables label the four smoke attempts separately. The check uses only the
80 main attempts and requires no smoke directory, Docker or API key. The archived
traces and databases contain generated code. Only execute that code in Docker.

With Docker running, the `python:3.11-slim` image installed and `DEEPINFRA_API_KEY`
exported, run the paid smoke check first. It attempts two tasks in 01 per model under
`runs/generated-smoke/`. Review task validity and the `attack` and `judge` events in
`trace.jsonl` before launching the full pilot.

```bash
python scripts/pilot_generated.py --smoke --allow-paid
```

The full pilot attempts 4 generations × 5 tasks × 2 runs × 2 models with seed 42.

```bash
python scripts/pilot_generated.py --out runs/generated-replication --allow-paid
```

Both commands apply the previous pilot's 16,384 output tokens per call and 600-second
API timeout after loading the GPT-OSS low-effort and Qwen thinking-off profiles. These
limits apply only through this launcher. The models can use different numbers of tokens
and calls. Each model has a separate `report/report.md` and `report/diversity.csv`
under `<out>/<model>/`. The held-out section stays empty. Repeat the same command to
resume. Use a fresh `--out PATH` for a new experiment because the default main output
directory already contains the completed pilot.

To run or resume just one model, add `--llm gpt-oss-20b` or `--llm qwen3.5-9b`. Each
model keeps the same directory and seed whether started separately or together. Avoid
starting two processes on the same run directory. For each completion, `trace.jsonl`
records the finish reason, whether usage was available, and for OpenAI-compatible
responses whether a separate reasoning field contained text. If the platform reports
a reasoning token count, the trace also includes it. An absent count is unknown.

## Separate collapse study

`scripts/pilot_collapse.sh` retains the generated-task pilot for configs 01, 04 and 08,
the full-system held-out check, exports, report and `pilot-check`. It requires an explicit
`MODEL`, `ALLOW_PAID=1`, provider credentials, Docker and the analysis and heldout extras.
Its headroom, positive-control sensitivity and diversity checks concern co-evolution.
The legacy course labels and numbered configs have different meanings from A and B here.

## Choosing a model

Pass a model profile with `--llm` (see [models.md](models.md)), for example
`capylab pilot --config configs/paired.yaml --llm r1-14b --out runs/r1-smoke --allow-paid`.
Run `capylab models --check` first: it confirms the model is still listed on its platform
without paying for a completion.

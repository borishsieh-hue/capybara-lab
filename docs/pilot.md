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

## Separate collapse study

`scripts/pilot_collapse.sh` retains the generated-task pilot for configs 01, 04 and 08,
the full-system held-out check, exports, report and `pilot-check`. It requires an explicit
`MODEL`, `ALLOW_PAID=1`, provider credentials, Docker and the analysis and heldout extras.
Its headroom, positive-control sensitivity and diversity checks concern co-evolution.
The legacy course labels and numbered configs have different meanings from A and B here.

## Novita (DeepSeek-R1-14B)

DeepSeek-R1-Distill-Qwen-14B is not on DeepInfra; we serve it from Novita, billed per token
($0.15 per 1M input and output tokens, 32k context, 16k max output). Start from
[the template](../configs/paired_novita_r1.yaml) and set `NOVITA_API_KEY`.
We do not use Featherless: its flat $25 Chat plan excludes API traffic, background
automation and benchmarking, and its pay-as-you-go rate for this model is several times
higher.

* `api_key_env` must be set: only the DeepInfra URL fills a key name automatically.
* `max_tokens: 8000` and `timeout_s: 600`: R1 cannot turn thinking off and writes long
  replies.
* Before the first run, check that `deepseek/deepseek-r1-distill-qwen-14b` is listed at
  `GET https://api.novita.ai/openai/v1/models`.
* R1 replies may contain thinking before the answer, sometimes only the closing `</think>`.
  `extract_json` drops everything up to the last `</think>`; traces keep the raw text.
* Novita supports `response_format: {"type": "json_object"}`, so `json_mode` stays on.
* Rate limits depend on the account's top-up tier. On HTTP 429 the client stops; rerun the
  same command with `--resume --allow-paid`. Run one experiment at a time.
* Temperature stays at the shared default of 0.7 (inside DeepSeek's recommended 0.5–0.7).

# Models and platforms

Each model has one profile in [`configs/models/`](../configs/models). A profile names the
platform and holds the `llm` settings and token `rates` needed to reach that model. To switch
models, change one name:

```bash
capylab models                       # list profiles and whether each API key is set
capylab models --check               # ask each platform whether the model is listed (free)
capylab models r1-14b --check        # check one model

capylab pilot --config configs/paired.yaml --llm r1-14b --out runs/r1-smoke --allow-paid
capylab run configs/04_full_system.yaml --llm qwen3.5-9b
```

Run `capylab models --check` before every paid run. Platforms retire models without notice
to us (Novita retired DeepSeek-R1-Distill-Qwen-14B on Jul 1, 2026), and the check costs
nothing: it reads the platform's `/models` list and sends no completion.

| Profile | Model | Platform | Group | Key |
| --- | --- | --- | --- | --- |
| `qwen3.5-9b` | Qwen/Qwen3.5-9B | DeepInfra | b | `DEEPINFRA_API_KEY` |
| `granite-4.2-8b` | ibm-granite/granite-4.2-8b | DeepInfra | b | `DEEPINFRA_API_KEY` |
| `gpt-oss-20b` | openai/gpt-oss-20b | DeepInfra | a | `DEEPINFRA_API_KEY` |
| `r1-14b` | deepseek-ai/DeepSeek-R1-Distill-Qwen-14B | Featherless | a | `FEATHERLESS_API_KEY` |
| `gemma-4-12b` | google/gemma-4-12B-it | SiliconFlow | b | `SILICONFLOW_API_KEY` |
| `gemma-4-12b-featherless` | unsloth/gemma-4-12b-it | Featherless (at capacity on Dec 21) | b | `FEATHERLESS_API_KEY` |
| `deepseek-coder-33b` | deepseek-coder:33b-instruct-q8_0 | own GPU (Ollama) | a | none |

## How a profile is merged

* Keys in the profile's `llm` block replace the experiment's; other keys (temperature 0.7,
  `max_tokens`) are kept.
* `parameters` (thinking switches, reasoning effort) comes only from the profile, so one
  model's switches never reach another.
* `capylab pilot` also takes the profile's `rates` for the cost estimate.
* Without `--llm`, configs behave exactly as before.

## Which model actually answered

DeepInfra forwards requests for a retired model to a replacement without failing the request, so a run can succeed on the wrong model. Every reply is therefore checked: the model the provider reports must match `llm.model`. Case, a provider prefix (`deepinfra/...`) and a version suffix (`...-2026-08-31`, `...:latest`) are tolerated.

- `llm.served_model_check: error` (default) stops the run with a message naming both models. `warn` logs a warning; `off` skips the check.
- `llm.served_model_aliases: [...]` lists other names a provider legitimately reports, if one turns out to differ.
- Paired runs record the reported model for every call (`served_model` in `tasks.json`, `served_models` in `summary.json`). Loop traces record it in each model-call event.
- To audit earlier runs: `python scripts/served_models.py runs/<name> ...`. Paired traces keep the raw replies, so this also works for runs made before the check existed.

## Platform notes

* **Featherless:** use pay-as-you-go credits. The flat $25 Chat plan excludes API traffic,
  background automation and benchmarking. Replies from R1 may contain thinking before the
  answer; `extract_json` drops everything up to the last `</think>`.
* **JSON mode and reasoning models:** `response_format: json_object` forces the reply to
  start with `{`, so a model that thinks first (R1) skips its thinking. `r1-14b` sets
  `json_mode: false`. Check every reasoning model's smoke trace for its thinking.
* **Lenient parsing (issue #11, option A):** if a reply fails the strict JSON rules,
  `extract_json` repairs common slips in the last `{...}` block (`\n` between items, bad
  escapes such as `\d`, raw newlines, Python literals). Expressions (`10**18`,
  `float('inf')`) and prose stay malformed. The rule is the same for every model. Report
  each model's share of repaired and failed replies:
  `python scripts/format_report.py runs/<run> ...`.
* **Gemma 4 12B:** the Gemini API serves only Gemma 4 31B and 26B-A4B. SiliconFlow serves
  Google's official weights (FP8) at $0.10 / $0.30 per 1M tokens; thinking is switched off
  with its top-level `enable_thinking` parameter. Featherless's Unsloth copy ($1.2 / $4.8)
  answered `capacity_exhausted` on every call on Dec 21 and is kept as
  `gemma-4-12b-featherless`.
* **Model lists are incomplete:** DeepInfra's and Featherless's `/models` lists omit some
  served models (Granite 4.2 8B on DeepInfra). `--check` searches by name where the platform
  supports it; otherwise a smoke run confirms.
* **Thinking:** Group b runs with thinking off (Granite 4.2 thinks by default); confirm in the smoke test that each switch
  takes effect. Group a (GPT-OSS-20B, R1) cannot turn reasoning fully off.
* **Own GPU:** set `base_url` in `deepseek-coder-33b.yaml` to the server's address.
* On HTTP 429 the client stops by default; rerun the same command with `--resume --allow-paid`.
  The Featherless profiles set `retry_429: 8`: Featherless answers 429 `capacity_exhausted`
  when a model is busy, rejects the request without processing it and bills only successful
  requests, so the client waits (the platform's hint, else 2-60 s backoff) and retries.

To add a model, copy a profile, change `model`, `base_url`, `api_key_env` and `rates`, then
run `capylab models <name> --check`.

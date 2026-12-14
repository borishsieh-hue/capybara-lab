# Configurations

## Fixed-task pilot

`paired.yaml` is a template for `capylab pilot --config configs/paired.yaml --dry-run`.
It leaves model selection, sampling, seed and pricing to the experiment configuration.
See [the paired pilot](../docs/pilot.md) for the full schema and safe offline commands.

## Model settings

`LLMConfig` defaults to the OpenAI-compatible client with DeepInfra at
`https://api.deepinfra.com/v1/openai` and key variable `DEEPINFRA_API_KEY`.
Set `llm.model` explicitly for live use. Other compatible endpoints can set `llm.base_url`
and `llm.api_key_env` (the variable name only). Changing the endpoint does not forward
the default DeepInfra key. Anthropic uses `provider: anthropic` and `ANTHROPIC_API_KEY`.
The built-in simulator uses `provider: mock`.

Common fields are `temperature`, `max_tokens`, `timeout_s` and OpenAI-compatible
`json_mode`. Supply checkpoint-specific options in `llm.parameters`. The allowlist in
`src/capylab/config.py` covers reasoning and sampling controls. Verify provider support
before use. API headers, messages and model overrides are forbidden in this mapping.

## Collapse study (ACL 2027)

Nine files, one per condition. They differ only in `memory` (retrieval, `tester_reads`,
`scope`, `per_category`, `curator`), `feedback` and, for the positive control, `loop.forced_skill`. Model, sandbox,
loop sizes and budgets are identical: 15 generations x 20 tasks, no early stop
(`stall_generations: 15`), so every run has the same length.

| File | Memory | Tester sees weakness map + scores | Tester reads memory | Curator | Question |
| --- | --- | --- | --- | --- | --- |
| `01_no_memory_no_feedback.yaml` | off | no | - | - | No lessons, weakness map or score feedback |
| `02_feedback_only.yaml` | off | yes | - | - | Does feedback alone narrow the tasks? |
| `03_memory_only.yaml` | every lesson | no | yes | none | Does memory alone narrow the tasks? |
| `04_full_system.yaml` | every lesson | yes | yes | none | RQ1: does co-evolution with shared memory narrow? |
| `05_tester_blind.yaml` | every lesson | yes | **no** | none | RQ2: is it the Tester reading lessons? |
| `06_rule_gate.yaml` | gated | yes | yes | **rule** | RQ3: does a gate with no model calls help? |
| `07_llm_gate.yaml` | gated | yes | yes | **llm** | RQ3: does a model gate do better, at what cost? |
| `08_positive_control.yaml` | every lesson | yes | yes | none | Metric sensitivity: every task forced onto `parsing` |
| `09_typed_role_memory.yaml` | typed, per role | yes | own pool only | **typed** | Our method: error categories from execution, separate Coder/Tester pools, merged repeats, retired harmful lessons ([memory design](../docs/memory.md)) |

Conditions 01-04 form a 2 x 2 factorial (memory x feedback). The positive control is not a
memory condition: it shows the diversity metrics detect a collapse we know is there.

Recent titles still support duplicate filtering. Run with `capylab run CONFIG --model MODEL --seed N`; override sizes with `--generations` and `--tasks`.

### Settings to calibrate in the collapse study

* `memory.curator.max_similarity` (default 0.85) is a cosine threshold, and cosine scales differ
  between embedders. Check the distribution of `max_similarity` in the `curation` table of a
  full-system run before fixing it.
* `memory.curator.skill_quota` (default 0.25) and `quota_min_size` (default 8).
* `memory.reset_after_generation` (unset): set it to run the mid-run memory reset intervention.
* `memory.curator.merge_similarity` (0.85), `max_per_category` (8) and `retire_min_uses` (3)
  for the typed curator. Check the `curation` and `maintenance` tables of a pilot run first.

## Course project (legacy)

`legacy/` holds the INF 385T conditions A-F (solo, no memory, auto, human review, decoy,
random) and the API-model robustness config. They still run; scripts are in `scripts/legacy/`.

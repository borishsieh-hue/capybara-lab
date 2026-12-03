# Configurations

## Collapse study (ACL 2027)

Eight files, one per condition. They differ only in `memory` (retrieval, `tester_reads`,
`curator`), `feedback` and, for the positive control, `loop.forced_skill`. Model, sandbox,
loop sizes and budgets are identical: 15 generations x 20 tasks, no early stop
(`stall_generations: 15`), so every run has the same length.

| File | Memory | Tester sees weakness map + scores | Tester reads memory | Curator | Question |
| --- | --- | --- | --- | --- | --- |
| `01_no_memory_no_feedback.yaml` | off | no | - | - | Baseline: nothing crosses generations |
| `02_feedback_only.yaml` | off | yes | - | - | Does feedback alone narrow the tasks? |
| `03_memory_only.yaml` | every lesson | no | yes | none | Does memory alone narrow the tasks? |
| `04_full_system.yaml` | every lesson | yes | yes | none | RQ1: does co-evolution with shared memory narrow? |
| `05_tester_blind.yaml` | every lesson | yes | **no** | none | RQ2: is it the Tester reading lessons? |
| `06_rule_gate.yaml` | gated | yes | yes | **rule** | RQ3: does a gate with no model calls help? |
| `07_llm_gate.yaml` | gated | yes | yes | **llm** | RQ3: does a model gate do better, at what cost? |
| `08_positive_control.yaml` | every lesson | yes | yes | none | Metric sensitivity: every task forced onto `parsing` |

Conditions 01-04 form a 2 x 2 factorial (memory x feedback). The positive control is not a
memory condition: it shows the diversity metrics detect a collapse we know is there.

Run with `capylab run CONFIG --seed N`; override sizes with `--generations` and `--tasks`.

### Settings to calibrate in the pilot

* `memory.curator.max_similarity` (default 0.85) is a cosine threshold, and cosine scales differ
  between embedders. Check the distribution of `max_similarity` in the `curation` table of a
  full-system run before fixing it.
* `memory.curator.skill_quota` (default 0.25) and `quota_min_size` (default 8).
* `memory.reset_after_generation` (unset): set it to run the mid-run memory reset intervention.

## Course project (legacy)

`legacy/` holds the INF 385T conditions A-F (solo, no memory, auto, human review, decoy,
random) and the API-model robustness config. They still run; scripts are in `scripts/legacy/`.

## Model settings

The defaults point at Ollama (`http://localhost:11434/v1`, `qwen2.5-coder:7b-instruct`). For vLLM
use `http://localhost:8000/v1` and the Hugging Face model id. Set `llm.api_key_env` to the name of
an environment variable if the endpoint needs a key.

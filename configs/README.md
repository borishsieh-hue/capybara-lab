# Configurations

One file per experimental condition. They differ only in `mode` and `memory`; model, sandbox,
loop sizes and budgets are identical so the conditions are comparable.

| File | Condition | mode | memory.retrieval | memory.review |
| --- | --- | --- | --- | --- |
| `A_solo_memory.yaml` | A | solo | relevant | auto |
| `B_pair_no_memory.yaml` | B | pair | none | auto |
| `C_pair_memory_auto.yaml` | C | pair | relevant | auto |
| `D_pair_memory_human.yaml` | D | pair | relevant | human |
| `E_pair_decoy_memory.yaml` | E (control) | pair | decoy | auto |
| `F_pair_random_memory.yaml` | F (control) | pair | random | auto |
| `robustness_C_anthropic.yaml` | C on an API model, 5 x 10 | pair | relevant | auto |
| `sim_smoke.yaml` | offline smoke test (simulated model) | pair | relevant | auto |

Override at the command line: `capylab run CONFIG --seed 1 --generations 3 --tasks 5`.

Model settings: the defaults point at Ollama (`http://localhost:11434/v1`,
`qwen2.5-coder:7b-instruct`). For vLLM use `http://localhost:8000/v1` and the Hugging Face
model id. Set `llm.api_key_env` to the name of an environment variable if the endpoint needs a key.

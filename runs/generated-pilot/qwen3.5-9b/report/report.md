# Capybara Lab results

## Held-out evaluation (mean, 95% cluster-bootstrap CI over problems)

| Condition | Role | Generation | Mean | CI low | CI high | n |
| --- | --- | --- | --- | --- | --- | --- |

## Training-time process metrics

| Run | Cond. | Tasks | Invalid task rate | Mean repairs | Recovery rate | Tokens / solved task | Latency / task (s) | Lesson citation rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no-memory-no-feedback-seed42 | no_memory_no_feedback | 20 | 0.700 | 1.167 | 0.750 | 38965.400 | 72.820 | - |
| memory-only-seed42 | memory_only | 20 | 0.750 | 0.600 | 1.000 | 71299.800 | 156.233 | - |

## Curriculum and memory diversity (first -> last generation)

| Run | Cond. | Task Vendi | Skill entropy (bits) | Top-skill share | Lesson near-dup | Memory size |
| --- | --- | --- | --- | --- | --- | --- |
| no-memory-no-feedback-seed42 | no_memory_no_feedback | 1.982 -> - | 2.252 -> - | 0.333 -> - | - -> - | 0 -> 0 |
| memory-only-seed42 | memory_only | 1.000 -> 1.000 | 1.585 -> 2.000 | 0.333 -> 0.250 | - -> 0.000 | 0 -> 2 |

Per-generation values: `diversity.csv`.

Task end reasons:

- no-memory-no-feedback-seed42: repairs_exhausted 1, solved 5, task_invalid 13, task_schema_failed 1
- memory-only-seed42: solved 5, task_invalid 13, task_schema_failed 2

## Mixed models

### note

```
no evaluation rows
```

## Figures

![heldout_coder.png](heldout_coder.png)
![heldout_tester.png](heldout_tester.png)
![training_difficulty.png](training_difficulty.png)

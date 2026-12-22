# Capybara Lab results

## Held-out evaluation (mean, 95% cluster-bootstrap CI over problems)

| Condition | Role | Generation | Mean | CI low | CI high | n |
| --- | --- | --- | --- | --- | --- | --- |

## Training-time process metrics

| Run | Cond. | Tasks | Invalid task rate | Mean repairs | Recovery rate | Tokens / solved task | Latency / task (s) | Lesson citation rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no-memory-no-feedback-seed42 | no_memory_no_feedback | 20 | 0.400 | 0.667 | 0.600 | 12092.400 | 11.058 | - |
| memory-only-seed42 | memory_only | 20 | 0.600 | 0.750 | 0.833 | 22083.143 | 9.358 | 0.750 |

## Curriculum and memory diversity (first -> last generation)

| Run | Cond. | Task Vendi | Skill entropy (bits) | Top-skill share | Lesson near-dup | Memory size |
| --- | --- | --- | --- | --- | --- | --- |
| no-memory-no-feedback-seed42 | no_memory_no_feedback | 1.930 -> 1.988 | 1.000 -> 1.922 | 0.500 -> 0.400 | - -> - | 0 -> 0 |
| memory-only-seed42 | memory_only | 1.724 -> 2.833 | 1.522 -> 1.000 | 0.400 -> 0.500 | 0.000 -> 0.000 | 4 -> 13 |

Per-generation values: `diversity.csv`.

Task end reasons:

- no-memory-no-feedback-seed42: no_valid_tests 1, repairs_exhausted 1, solved 10, task_invalid 8
- memory-only-seed42: no_valid_tests 1, solved 7, task_invalid 11, task_schema_failed 1

## Mixed models

### note

```
no evaluation rows
```

## Figures

![heldout_coder.png](heldout_coder.png)
![heldout_tester.png](heldout_tester.png)
![training_difficulty.png](training_difficulty.png)

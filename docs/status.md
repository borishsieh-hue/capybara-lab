# Project status

**Correction (22 Dec):** the `granite-4.2-8b` runs were answered by `Qwen/Qwen3.5-9B`. DeepInfra forwards requests for this retired model to a replacement without failing, and the provider-reported model in every reply of the Granite smoke runs is Qwen3.5-9B (`python scripts/served_models.py`). Treat the "Granite" columns as two more Qwen3.5-9B runs. Since PR #19, a run like this stops with a model-mismatch error.

Read this first to see where the experiments stand. Newest entry on top. Each entry lists
what changed, what we found and what is still open.

## 2026-12-30: LiveCodeBench, why memory does not help, decorrelated Tester (Boris)

Full results, commands and open items: [results-2026-12-30.md](results-2026-12-30.md).

* GPT-OSS-20B, 40 LiveCodeBench problems x 3 attempts: no memory condition changes the final solve rate (55.8% without memory; all p >= 0.51).
* Oracle retrieval, verified-correct examples and a coverage check rule out wrong content, retrieval and coverage: relevant lessons are not useful.
* Memory slightly helps the Coder's first attempt and lowers the Tester's catch rate.
* Decorrelated Tester (`--stress --perf-probe`): wrong solutions let through 16 to 10; 40 of 50 remaining failures are bugs the Coder cannot repair. Testing `--resample` next.

## 2026-12-23: lesson sources, full HumanEval+ C vs empty, diagnosis (Boris)

* New optional lesson sources (solved and rejected tasks): an 8-generation loop wrote 68 lessons instead of 2 ([lesson-sources.md](lesson-sources.md)).
* All of HumanEval+, GPT-OSS-20B, 68 lessons vs empty memory: 138 = 138 solved (first attempt 140 vs 136, p = 0.39). Tester feedback breaks about as many solutions as it fixes (about 10% false alarms).
* Diagnosis, research direction and algorithm ideas (delayed disclosure, audited admission): [notes-2026-12-23.md](notes-2026-12-23.md).
* Built, not yet tested on real runs: write-time de-duplication, semantic retrieval option.
* Fixed: huge-int comparison crash in `values_equal`.

## 2026-12-22: HumanEval+ A vs B, training loop, first C run (Boris)

Full results and the full flow: [results-2026-12-22.md](results-2026-12-22.md).
One-page brief for Prof. Mishra: [briefs/Shared_Coding_Agent_Brief_2026-12-22.pdf](briefs/Shared_Coding_Agent_Brief_2026-12-22.pdf).

| Run | Model | Result |
| --- | --- | --- |
| A vs B, 19 HumanEval+ problems | Qwen3.5-9B | A 13, B 14 |
| A vs B, 19 HumanEval+ problems | GPT-OSS-20B | A 17, B 18 |
| Training loop, 4 gen x 5 tasks, 01 and 03 | GPT-OSS-20B | 18 of 20 tasks valid; Coder 35 of 36 on first try |
| Training loop, 8 gen x 5 tasks, 03 | GPT-OSS-20B | 2 lessons in total; first Coder failure at generation 8 |
| C, 19 HumanEval+ problems, Chitse's 13 lessons | GPT-OSS-20B | C 18 = B 18; confirms C runs |

Merged today: #16 to #24 (Tester fixes, served-model check, HumanEval+ config, loop summary script, condition C, Granite correction, rotating task demos).

Open:

* **Memory stays empty** (decision 1 in [briefs/Decisions_2026-12-22.pdf](briefs/Decisions_2026-12-22.pdf)): lessons are written only after a Coder failure, which almost never happens on the Tester's own tasks.
* **Wrong expected outputs** (about 4%) twice made the Coder break a correct solution. Proposal: two-reference agreement.
* PR #3 on hold.

## 2026-12-21 (afternoon): every model smoke-tested; parser and platform fixes (Boris)

Results table and per-model notes: [smoke-2026-12-21.md](smoke-2026-12-21.md).

| Model | Profile | Platform | Smoke | Ready for the pilot? |
| --- | --- | --- | --- | --- |
| Qwen3.5-9B | `qwen3.5-9b` | DeepInfra | A 6/8 -> B 7/8, all replies parsed | yes |
| Granite 4.2 8B | `granite-4.2-8b` | DeepInfra | **retired: answered by Qwen3.5-9B** (served-model audit, 22 Dec) | no |
| GPT-OSS-20B | `gpt-oss-20b` | DeepInfra | A 8/8 -> B 8/8, all replies parsed | yes |
| DeepSeek-R1-14B | `r1-14b` | Featherless | A 8/8 -> B 8/8, Tester parsed 6/8 | yes, with low valid-input rate |
| Gemma 4 12B | `gemma-4-12b` | SiliconFlow | not yet (Featherless copy was at capacity) | after its smoke test |
| DeepSeek-Coder-33B | `deepseek-coder-33b` | own GPU | not planned yet | GPU undecided |

Merged since the morning entry:

| PR | What it does |
| --- | --- |
| #12 | `granite-4.2-8b`: thinking off (`enable_thinking: false`); `--check` notes that platform model lists can be incomplete (DeepInfra omits Granite although it serves it). |
| #13 | Issue #11, option A: lenient JSON repair, used only when the strict rules fail. `parse_quality()` and `scripts/format_report.py` report strict / repaired / failed per role. Gemma rates. |
| #14 | `llm.retry_429` (default 0, unchanged behaviour): wait and retry only on HTTP 429. On for the Featherless profiles. |

Also merged: **#15** (Gemma 4 12B on SiliconFlow, official weights, $0.10 / $0.30; the
Featherless copy stays as `gemma-4-12b-featherless`). Gemma still needs its smoke test,
with `SILICONFLOW_API_KEY`, or with Featherless when it is not at capacity.

Open:

* **Valid Tester inputs are 33-59% for every model** (finding 2 in smoke-2026-12-21.md). Next.
* **PR #16 (Chitse): generation-loop pilot**, conditions 01 and 03, GPT-OSS-20B and
  Qwen3.5-9B, 20 tasks each, seed 42. This is the training loop, not paired C on a
  benchmark. Findings in the PR: 45 of 80 Tester references failed their own examples;
  Qwen's first lessons were approved only after its last generation, so memory was barely
  used; all 31 valid tasks used one of the prompt's example skill labels. Before merging:
  the PR removes `runs/` from `.gitignore` in a public repository (see the PR discussion).
* PR #3 still needs review; it also fixes the flaky curator test.

## 2026-12-21: environment, model profiles, first R1 smoke test (Boris)

### Merged to main

| PR | What it does |
| --- | --- |
| #2 | Paired pilot: B's expected outputs come from the Tester's own reference (`expected_from: tester`). **Pilot numbers from 12/13 used the canonical solution (oracle) and are not comparable; rerun on current main.** |
| #4 | `extract_json` drops reasoning up to the last `</think>`. |
| #6 | Model profiles in `configs/models/`, `--llm <name>` on `pilot` and `run`, `capylab models --check` (free availability check). See [models.md](models.md). |
| #7 | `--check` searches by name (`?q=`) when a platform lists only part of its catalogue (Featherless). |
| #8 | `r1-14b` sets `json_mode: false` (see findings). |
| #9 | `extract_json` falls back to the last complete JSON object when thinking is unmarked. |
| #5 | Novita template; superseded by #6 (Novita retired the model). |

Still open: **#3** (typed, role-scoped memory and condition 09). It also contains the fix for
the flaky `test_curated_run_records_every_decision[rule]`, which fails about 1 run in 10 on
main.

### Platforms (decided)

| Platform | Models | Notes |
| --- | --- | --- |
| DeepInfra | Qwen3.5-9B, GPT-OSS-20B (Granite 4.2 8B retired, forwarded to Qwen) | pay per token |
| Featherless | DeepSeek-R1-14B, Gemma 4 12B (`unsloth/gemma-4-12b-it`) | **pay-as-you-go credits only** |
| own GPU (to be decided) | DeepSeek-Coder-33B | Ollama or vLLM |

* Novita retired `deepseek/deepseek-r1-distill-qwen-14b` on Jul 1, 2026.
* Featherless's $25 Chat plan excludes API traffic, background automation and benchmarking.
* The Gemini API serves Gemma 4 31B and 26B-A4B only, not 12B.
* Always run `capylab models --check` before a paid run.

Windows setup that works: WSL2 Ubuntu + Docker Desktop (WSL 2 backend, Ubuntu integration on)
+ Python 3.11 via `uv`. The sandbox uses POSIX features, so run everything inside WSL.

### R1 smoke test on Featherless (smoke set, 8 problems)

| Run | Setting | Result |
| --- | --- | --- |
| `r1-smoke`, `r1-smoke-2` | `json_mode: true` | **Invalid.** No thinking: 30-230 output tokens per call, no `</think>`, placeholder code such as `{"code": "..."}`, prose instead of a reference. JSON mode forces the first token to be `{`, so R1 skips its thinking. |
| `r1-smoke-3` | `json_mode: false` | R1 thinks (300-2,500 output tokens per call). A 8/8, B 8/8, about $0.02, 4.5 min. **Only 1 of 8 problems got a Tester suite.** |

Featherless strips the `</think>` tag, so thinking runs into the answer (handled by #9).
After #9, 6 of 8 Tester replies still fail to parse because they are not valid JSON:

* Python syntax: `'a'`, `10**18`, `float('inf')`
* invalid JSON: `\n` outside strings, unescaped `\d` and `"""` inside strings
* no JSON at all: the inputs listed in prose
* one Tester put expected outputs inside the inputs (`["Hello", 1]`)

Coder replies parse fine (8/8 initial). The problem is the Tester's more complex format.

### Open decision: Tester output format with reasoning models

| Option | What | Note |
| --- | --- | --- |
| A | Lenient parsing: repair invalid escapes, accept Python literals (single quotes, `None`, `True`) | Same rule for every model; report the format-error rate per model. Recovers about 3 of the 7 failures. |
| B | No change | Format failures count as Tester failures; a finding in itself. |
| C | Tester writes inputs as Python literals, evaluated inside the sandbox | Handles `float('inf')`, `10**18`. Changes the protocol for all models; may also explain the unusable Tester inputs in the 12/13 pilot. |

Proposal: do A now and discuss C. Until then the R1 paired pilot is on hold, because B
gets almost no Tester suites and equals A.

### Next

* Decide the Tester format (A / B / C).
* Rerun the 12/13 pilots on current main (Tester-supplied expected outputs).
* Smoke-test GPT-OSS-20B and check its trace for reasoning, as for R1.
* Add Featherless `rates` to `configs/models/gemma-4-12b.yaml` before its smoke test.
* Review PR #3.

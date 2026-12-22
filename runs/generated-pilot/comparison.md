# Generated Coder–Tester pilot · 20–21 December 2026

**The repair loop worked. This pilot cannot tell us whether shared memory narrows learning.** GPT-OSS used prior lessons on five tasks with usable tests. Qwen completed its entire memory condition before any lessons became available. The two conditions generated different problems. All scores measure agreement with the Tester's own reference on visible cases.

## What reached evaluation

Each of four runs attempted 20 tasks. Four proposals exhausted their schema retries. Another 45 references failed their worked examples. Of the remaining 31 tasks, two had zero usable test inputs and two used public examples after the Tester exhausted its retries. That leaves **27 tasks with usable Tester-generated tests**. The four smoke attempts are separate throughout.

| Model | Run | Invalid schema | Invalid reference | Valid tasks | No usable tests | Examples only | Usable Tester suites |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS-20B | 01 | 0 | 8 | 12 | 1 | 0 | 11 |
| GPT-OSS-20B | 03 | 1 | 11 | 8 | 1 | 0 | 7 |
| Qwen3.5-9B | 01 | 1 | 13 | 6 | 0 | 1 | 5 |
| Qwen3.5-9B | 03 | 2 | 13 | 5 | 0 | 1 | 4 |
| **Total** | | **4** | **45** | **31** | **2** | **2** | **27** |

Of the 45 rejected references, 22 disagreed with expected values without raising errors. The other 23 raised an error on at least one example. Across 31 valid tasks, the judge accepted 196 inputs and excluded 69 that the reference could not answer. These counts include example fallbacks and count each suite once.

## What repair changed

“Initially solved” means the first judged Coder solution passed every usable case. A format correction may precede the first judgment. The Coder saw failure feedback only after this score. The same tests were used for the initial and final judgments. An initial success ended the episode immediately.

| Model | Run | Solved before → after on all usable tasks | Solved before → after with Tester suites only | Recovered / initially failing | Repair rounds |
| --- | --- | --- | --- | --- | ---: |
| GPT-OSS-20B | 01 | 7/11 → 10/11 | 7/11 → 10/11 | 3/4 | 8 |
| GPT-OSS-20B | 03 | 2/7 → 7/7 | 2/7 → 7/7 | 5/5 | 6 |
| Qwen3.5-9B | 01 | 2/6 → 5/6 | 1/5 → 4/5 | 3/4 | 7 |
| Qwen3.5-9B | 03 | 4/5 → 5/5 | 3/4 → 4/4 | 1/1 | 3 |
| **Total** | | **15/29 → 27/29** | **13/27 → 25/27** | **12/14** | **24** |

Both public-example fallbacks passed immediately. The recovery fraction is 85.7% with or without them. No hidden test checked whether a repair generalized. Because only failures receive repair, the visible suite cannot measure regressions on initially successful tasks.

### Mean fraction of test cases passed per task

Each task has equal weight. The runner counts a valid task with no usable tests as zero. The second column of rates excludes those two cases. The last column also excludes the two public-example fallbacks. These are distinct from the all-cases-solved counts above.

| Model | Run | Built-in scoring | Any usable tests | Tester suites only |
| --- | --- | --- | --- | --- |
| GPT-OSS-20B | 01 | 75.4% → 90.6% | 82.3% → 98.9% | 82.3% → 98.9% |
| GPT-OSS-20B | 03 | 59.2% → 87.5% | 67.6% → 100% | 67.6% → 100% |
| Qwen3.5-9B | 01 | 82.0% → 95.0% | 82.0% → 95.0% | 78.4% → 94.0% |
| Qwen3.5-9B | 03 | 80.0% → 100% | 80.0% → 100% | 75.0% → 100% |

## Was memory active?

| Model | Run | Valid tasks by generation | Lessons available at start | Final approved lessons | Coder tasks with retrieval |
| --- | --- | --- | --- | ---: | ---: |
| GPT-OSS-20B | 01 | 2, 5, 3, 2 | 0, 0, 0, 0 | 0 | 0 |
| GPT-OSS-20B | 03 | 2, 0, 3, 3 | 0, 4, 4, 7 | 13 | 6 |
| Qwen3.5-9B | 01 | 2, 2, 2, 0 | 0, 0, 0, 0 | 0 | 0 |
| Qwen3.5-9B | 03 | 1, 1, 2, 1 | 0, 0, 0, 0 | 2 | 0 |

Six valid GPT-OSS memory tasks recorded Coder retrieval and citations. One had no usable tests. GPT-OSS accumulated five Coder and eight Tester lessons, with no near-duplicate lessons detected against earlier generations at the configured 0.9 cosine threshold. Qwen's first four valid tasks produced no initial failures or invalid tests to trigger reflection. Its last task triggered one lesson per role. Both were approved after generation four.

### Diversity over four generations

Dashes mark generations with no valid tasks. Vendi uses hashed title and description embeddings. Its maximum depends on the number of valid tasks, so smaller generations can look less diverse just because of sample size. Entropy uses the distribution of skill mentions. The dominant share is the most frequent skill's share of those mentions.

| Model | Run | Task Vendi | Skill entropy in bits | Dominant skill share |
| --- | --- | --- | --- | --- |
| GPT-OSS-20B | 01 | 1.93, 4.43, 2.80, 1.99 | 1.00, 1.95, 1.45, 1.92 | 50%, 42%, 43%, 40% |
| GPT-OSS-20B | 03 | 1.72, —, 2.75, 2.83 | 1.52, —, 1.56, 1.00 | 40%, —, 43%, 50% |
| Qwen3.5-9B | 01 | 1.98, 1.92, 2.00, — | 2.25, 1.52, 1.92, — | 33%, 40%, 33%, — |
| Qwen3.5-9B | 03 | 1.00, 1.00, 1.99, 1.00 | 1.58, 1.58, 2.25, 2.00 | 33%, 33%, 33%, 25% |

The proposal prompt demonstrates a currency parser with the labels `parsing` and `edge_cases`. **Every valid task (31/31) included at least one of those labels**, including both baselines. Prompt wording is a plausible source of concentration. The data cannot establish a memory effect from this one seed.

## Do the limits need changing?

Keep the 16,384-token output cap for the next pilot. Only four of the 301 main responses reached it, all from Qwen 03. Three came from attempts at the same test suite. Each saved prefix contained a 3,900-character run of identical characters. Together those attempts took 18.9 minutes and 49,152 output tokens before the runner fell back to examples. The fourth was an initial Coder response that was corrected on retry.

**Character limits are causing retries.** Of 165 proposal calls, 83 hit a field-length limit, affecting 72 of the 80 task attempts. The trace stores only the first 4,000 characters. The post-run audit could replay 49 complete replies and skipped 34 clipped replies. It changed no archived scores.

| Offline replay check | Proposals passing |
| --- | ---: |
| Increase only rationale from 200 to 400 characters, schema check | 23/49 |
| Also double description from 600 to 1,200 and example explanation from 120 to 240, schema check | 41/49 |
| Apply the existing semantic checks to those 41 | 37/41 |
| Run those 37 references on their original examples in Docker | 17/37 |

Of those 17 passing alternatives, **16 came from tasks that the pilot already validated on retry**. Only one corresponded to a rejected task. The replay retains the realized history and cannot predict how a different accepted task would affect later generations. The clipped group could differ systematically.

For a follow-up, expose the field lengths in the prompt, use a neutral task template, and test one bounded correction when a reference fails its worked examples. Log that correction separately from Coder repairs. Preserve complete responses privately for later auditing. Predefine a minimum amount of actual memory exposure before interpreting narrowing, run more than one seed, and keep a separate unseen evaluation for capability claims.

## Protocol and compute

Both roles used the same frozen DeepInfra model within each run. Each condition used four generations of five attempts, seed 42, temperature 0.7, a 16,384-token output limit, a 600-second API timeout, two schema retries, three repairs, and Docker with Python 3.11, 256 MB and a two-second per-call execution timeout. Both hid the weakness map and prior scores and retained title filtering and adaptive difficulty. Run 01 skipped reflection. Run 03 automatically approved proposed lessons for future generations and retrieved up to four relevant lessons per role.

GPT-OSS requested low effort. All 161 main responses included a separate reasoning field with content. Qwen requested thinking off and none of its 140 main responses included separate reasoning content. This checks response metadata. It cannot establish internal computation. All 301 main calls reported usage, with no recorded API errors.

| Run | Calls | Input tokens | Output tokens | Wall time | Estimated USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS 01 | 77 | 79,731 | 41,193 | 3m 51s | 0.00816 |
| GPT-OSS 03 | 84 | 103,444 | 51,138 | 3m 15s | 0.01026 |
| Qwen 01 | 73 | 121,925 | 72,902 | 24m 24s | 0.02313 |
| Qwen 03 | 67 | 205,105 | 151,394 | 52m 14s | 0.04322 |
| **Main** | **301** | **510,205** | **316,627** | **1h 18m 39s elapsed** | **0.08477** |
| Smoke | 18 | 25,204 | 13,223 | Separate | 0.00406 |

The main runs overlapped across models. Elapsed time spans the first and last main trace events. Including smoke, the estimated total was **$0.08883** at the recorded profile rates per million input and output tokens of $0.03 and $0.14 for GPT-OSS, and $0.10 and $0.15 for Qwen. Actual billing may differ.

## Evidence

[Run metrics](run_metrics.csv) · [Generation metrics](generation_metrics.csv) · [Task metrics](task_metrics.csv) · [Validation errors](validation_errors.csv) · [Character-limit replay](limit_audit.csv)

The run and task CSVs distinguish smoke and main with the `sample` column. The generation CSV contains only main runs. Empty replay fields indicate an unavailable or inapplicable check. The validation error table counts messages, so a single response may contribute multiple errors.

The pilot ran on the strict JSON parser from commit `47662a0`, before the later lenient parsing changes on main. From the repository root, run `python runs/generated-pilot/analyze.py --check` to reconcile the four main tables with the SQLite task records, trace events, generation totals and memory snapshots. The [analysis script](analyze.py) needs the separate smoke records only when rebuilding the combined tables. The [limit audit](limit_audit.py) only executes reference code with its Docker option. Treat all code in the traces and databases as untrusted.

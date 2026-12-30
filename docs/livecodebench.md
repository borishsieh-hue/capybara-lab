# LiveCodeBench

Status: stage 1 of the proposal in
[briefs/Proposal_LiveCodeBench_Memory_Stream_2026-12-29.pdf](briefs/Proposal_LiveCodeBench_Memory_Stream_2026-12-29.pdf):
the paired run (Coder alone, then Coder + Tester) works on a LiveCodeBench contest-date window.
Stage 2, building memory from earlier problems and testing on later ones, comes after.

## Why

On HumanEval+ GPT-OSS-20B already solves about 87% on its first attempt, and the lessons the
loop writes are algorithm techniques that HumanEval+ rarely needs. LiveCodeBench problems are
contest problems closer to those lessons, are dated, and published GPT-OSS-20B scores are lower.
First check: how much GPT-OSS-20B solves under our own settings.

## How problems become tasks

| LiveCodeBench format | Task the agents see | Compared as |
| --- | --- | --- |
| Standard input (AtCoder, Codeforces) | `def solve(stdin: str) -> str`: the whole input as one string; return what would be printed | printed text: line by line, surrounding whitespace ignored, numbers as numbers (floats within 1e-6) |
| Function call (LeetCode) | the `Solution` method as a top-level function with the same name and parameters | returned values |

* Problems whose signature uses `ListNode`, `TreeNode` or `Node` are skipped.
* There is no canonical solution. Hidden expected outputs are the dataset's public and private
  tests; the public tests (the statement's examples) are also the Tester's reference check.
* `expected_from` must be `tester`. The Tester's expected outputs cannot be checked against a
  canonical solution, so `expected_checked` is not reported.
* Private tests are stored pickled; they are decoded with an unpickler that refuses anything
  except plain strings.
* Large printed outputs are truncated in `trace.jsonl` (first 2,000 characters).

## Run it

```bash
python scripts/fetch_livecodebench.py --out data/lcb                       # downloads test6.jsonl
python scripts/fetch_livecodebench.py --out data/lcb --check 2025-02-01:2025-04-30
capylab pilot --config configs/paired_livecodebench.yaml --llm gpt-oss-20b --out runs/lcb-gpt-oss --allow-paid
```

`data/` is git-ignored. `test6.jsonl` holds the problems added in release v6
(February–April 2025); add `--files test5.jsonl ...` for earlier windows. Source format:
`livecodebench:<dir>:<start>:<end>` with ISO dates, inclusive.

`configs/paired_livecodebench.yaml` raises the sandbox limits for contest problems: 6 s per test,
1 GB memory, 50 MB of returned output per batch.

## Differences from the official LiveCodeBench harness

* Standard-input programs are written as `solve(stdin) -> str`, not as scripts that read
  `sys.stdin`.
* Float tokens are compared with a tolerance; the official checker compares decimals exactly.
* Our time limit is per test in the sandbox, not the official per-problem setting.

Report our numbers as our own paired comparison, not as official LiveCodeBench scores.

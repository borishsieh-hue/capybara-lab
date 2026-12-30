# Running the 131-problem study (for Chitse)

The 40-problem pilot (see [results-2026-12-30.md](results-2026-12-30.md)) cannot resolve
differences under about 6 points. This run repeats the four main conditions on all 131 test
problems, three attempts each, on one machine.

| Condition | Runs |
| --- | --- |
| No memory | `b131-empty-s42`, `-s43`, `-s44` |
| Decorrelated Tester (brute force + random inputs + speed probe), no memory | `b131-stress-s42..44` |
| January lessons, only the Coder reads them | `b131-coderonly-s42..44` |
| January lessons, both roles read their own role's lessons | `b131-shared-s42..44` |

Run all 12 on the **same machine**: each test has a 6-second limit, so machine speed changes how
many solutions time out, and conditions must not be split across machines.

## 1. Set up (once)

```bash
git clone https://github.com/borishsieh-hue/capybara-lab.git && cd capybara-lab
git checkout feat/memory-methods            # PR #29; main lacks --memory-coder-only
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,analysis]"
docker pull python:3.11-slim                # Docker must be running
python scripts/fetch_livecodebench.py --out data/lcb
python scripts/fetch_livecodebench.py --out data/lcb --check 2025-02-01:2025-04-30   # expect 131
read -rsp "DeepInfra key: " DEEPINFRA_API_KEY && export DEEPINFRA_API_KEY && echo
```

Use your own DeepInfra key; never put it in a file in the repository or in chat.
The whole study costs a few US dollars of API use.

## 2. Add the January memory

Boris sends `stream-jan2-tester.zip` (the memory built from the 51 January 2025 problems).
Unzip it so that this file exists: `runs/stream-jan2-tester/run.db`.

```bash
mkdir -p runs && unzip stream-jan2-tester.zip -d runs/ && ls runs/stream-jan2-tester/run.db
```

## 3. Run

Each run uses about 1 GB of memory, plus Docker containers while code executes. Set `PARALLEL`
to (free GB - 2); Boris's 13 GB laptop froze at 12 and is fine at 4.

```bash
free -g | head -2
PARALLEL=6 nohup bash scripts/run_b131.sh > runs/b131.log 2>&1 &
tail -f runs/b131.log            # Ctrl+C stops watching, not the runs
```

The script runs the 12 jobs at most `PARALLEL` at a time. It is safe to start again after a
crash or reboot: finished runs are skipped and interrupted ones resume (`--resume`).
Rough time per run: 1.5 h (empty, coderonly, shared) and 2.5-3 h (stress), so about
22 run-hours in total: about 6 h at `PARALLEL=4`, 4 h at 6, 2.5-3 h at 12.

Progress (remaining of 131 per run):

```bash
for d in runs/b131-*/; do python -c "import json;s=json.load(open('${d}summary.json'));print('%-24s %s left' % ('$d', s['remaining']))"; done
```

## 4. Compare and send back

```bash
python scripts/compare_runs.py \
  empty=runs/b131-empty-s42,runs/b131-empty-s43,runs/b131-empty-s44 \
  stress=runs/b131-stress-s42,runs/b131-stress-s43,runs/b131-stress-s44 \
  coderonly=runs/b131-coderonly-s42,runs/b131-coderonly-s43,runs/b131-coderonly-s44 \
  shared=runs/b131-shared-s42,runs/b131-shared-s43,runs/b131-shared-s44
```

Send Boris the output above and a zip of the results **without the traces**:

```bash
zip -r b131-results.zip runs/b131-*/summary.json runs/b131-*/tasks.json runs/b131-*/manifest.json
```

`trace.jsonl` files hold the full prompts and replies; keep them on your machine.

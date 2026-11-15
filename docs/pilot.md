# Step 1: pilot

Goal: decide in one run whether the main experiment is worth the compute.
Expected time on a laptop with a 7B model: roughly 2 to 4 hours, mostly unattended.

## Setup (once)

```bash
# 1. Model server
brew install ollama            # or https://ollama.com/download
ollama serve                   # leave running in its own terminal
ollama pull qwen2.5-coder:7b-instruct

# 2. Sandbox
#    Install and start Docker Desktop, then:
docker pull python:3.11-slim

# 3. Code
cd capybara-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,analysis,heldout]"
make check                     # lint + tests, should pass
```

## Run

```bash
scripts/pilot.sh
```

No Docker? `SANDBOX=subprocess scripts/pilot.sh` works but runs model-written code with weaker
isolation; use it only on a machine you do not mind risking.

## Read the result

The script ends with three checks:

| Check | Passes when | If it fails |
| --- | --- | --- |
| headroom | generation-0 held-out pass@1 is 0.30–0.70 | too high: use a smaller model or a harder benchmark; too low: check traces for schema failures |
| coder direction | memory beats no memory at the last generation | read lessons in the viewer; if they are task-specific, fix the reflection prompt before scaling |
| tester direction | memory's kill rate is not below no memory's | same |

30 problems and one seed only show direction. Do not report pilot numbers in the paper.

## Send back

`runs/pilot/report/report.md` and, if possible, a zip of `runs/pilot` (it contains the traces).

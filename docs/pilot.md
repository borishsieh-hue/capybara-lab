# Step 1: pilot (collapse study)

Goal: before spending compute on 8 conditions x several seeds x 15 generations, check that
(1) the model has headroom on held-out problems, (2) the diversity metrics can see a collapse
we know is there, and (3) which way the full system moves.

Narrowing, no change and widening are all publishable results, so direction is reported, not
gated. What must pass is headroom and sensitivity: without them a null result means nothing.

## Setup (once)

```bash
brew install ollama            # or https://ollama.com/download
ollama serve                   # leave running in its own terminal
ollama pull qwen2.5-coder:7b-instruct
docker pull python:3.11-slim   # Docker Desktop must be running
cd capybara-lab
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,analysis,heldout]"
make check                     # lint + tests, should pass
```

## Run

```bash
scripts/pilot.sh               # 01 baseline, 04 full system, 08 positive control; 5 gens x 10 tasks
```

## Read the result

| Check | Passes when | If it fails |
| --- | --- | --- |
| headroom | generation-0 held-out pass@1 of the full system is 0.30-0.70 | too high: smaller model or harder benchmark; too low: check traces for schema failures |
| sensitivity | the positive control's top skill takes >= 80% of skill mentions and its skill entropy is below the baseline's | the Tester ignores the forced skill (read propose traces) or the metric is broken |
| direction (info) | always | read the slopes of task Vendi and skill entropy for the full system vs the baseline |

Also calibrate the rule gate: run `configs/06_rule_gate.yaml` for 2 generations and look at the
`max_similarity` values in the `curation` table of `run.db`. Pick `max_similarity` so that
obvious paraphrases are rejected and distinct lessons are not.

One seed and a few generations only show direction. Do not report pilot numbers in the paper.

## Send back

`runs/pilot/report/report.md` and, if possible, a zip of `runs/pilot` (it contains the traces).

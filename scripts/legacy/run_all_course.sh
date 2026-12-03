#!/usr/bin/env bash
# Full protocol: co-evolve every condition x 3 seeds, evaluate held-out, cross-play, report.
# Condition D needs a human: it stops at each generation; run `capylab review` and re-run this script.
set -euo pipefail
SOURCE="${SOURCE:-humaneval+}"
LIMIT="${LIMIT:-100}"
GENS="${GENS:-0,5,10}"

for cfg in configs/legacy/A_*.yaml configs/legacy/B_*.yaml configs/legacy/C_*.yaml configs/legacy/D_*.yaml configs/legacy/E_*.yaml configs/legacy/F_*.yaml; do
  for seed in 0 1 2; do
    capylab run "$cfg" --seed "$seed"
  done
done

for run in runs/*-seed*; do
  if grep -q '"end_reason"' "$run/summary.json" 2>/dev/null; then
    capylab eval "$run" --source "$SOURCE" --limit "$LIMIT" --generations "$GENS"
    capylab crossplay "$run"
    capylab export "$run"
  else
    echo "skipping $run (not finished; awaiting review?)"
  fi
done

capylab redteam configs/legacy/C_pair_memory_auto.yaml --out results/redteam
capylab report runs/*-seed* --out results

#!/usr/bin/env bash
# Main collapse study: 8 conditions x SEEDS, held-out evaluation, diversity and report.
set -euo pipefail
: "${MODEL:?Set MODEL to the chosen checkpoint}"
[ "${ALLOW_PAID:-}" = 1 ] || { echo "Set ALLOW_PAID=1 to authorize inference"; exit 1; }
SEEDS="${SEEDS:-0 1 2}"
SOURCE="${SOURCE:-humaneval+}"
LIMIT="${LIMIT:-100}"
GENS="${GENS:-0,5,10,15}"

for cfg in configs/0*.yaml; do
  for seed in $SEEDS; do
    capylab run "$cfg" --model "$MODEL" --seed "$seed"
  done
done

for run in runs/*-seed*; do
  capylab eval "$run" --source "$SOURCE" --limit "$LIMIT" --generations "$GENS"
  capylab export "$run"
done

capylab diversity runs/*-seed* --out results/diversity.csv
capylab report runs/*-seed* --out results

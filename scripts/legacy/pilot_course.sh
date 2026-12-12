#!/usr/bin/env bash
# Step 1 pilot: memory (C) vs no memory (B), 3 generations x 5 tasks, one seed,
# evaluated on 30 HumanEval+ problems at generations 0 and 3, then the go/no-go gate.
# Requires Docker, the configured provider key and an explicit MODEL.
set -euo pipefail
: "${MODEL:?Set MODEL to the chosen checkpoint}"
[ "${ALLOW_PAID:-}" = 1 ] || { echo "Set ALLOW_PAID=1 to authorize inference"; exit 1; }
OUT="${OUT:-runs/pilot_course}"
GENS="${GENS:-3}"
TASKS="${TASKS:-5}"
LIMIT="${LIMIT:-30}"

echo "== checking prerequisites"
docker image inspect python:3.11-slim >/dev/null
python -c "import evalplus" 2>/dev/null || { echo "Install held-out data support: pip install -e '.[heldout]'"; exit 1; }

mkdir -p "$OUT"
for cfg in configs/legacy/C_pair_memory_auto.yaml configs/legacy/B_pair_no_memory.yaml; do
  name=$(basename "$cfg" .yaml)
  echo "== co-evolution: $name (started $(date +%H:%M))"
  capylab run "$cfg" --model "$MODEL" --name-prefix pilot- --generations "$GENS" --tasks "$TASKS" --output-dir "$OUT"
done

C_RUN="$OUT/pilot-c-pair-memory-auto-seed0"
B_RUN="$OUT/pilot-b-pair-no-memory-seed0"
for run in "$C_RUN" "$B_RUN"; do
  echo "== held-out evaluation: $run (started $(date +%H:%M))"
  capylab eval "$run" --source humaneval+ --limit "$LIMIT" --generations "0,$GENS"
  capylab crossplay "$run"
  capylab export "$run"
done

capylab report "$C_RUN" "$B_RUN" --out "$OUT/report"
echo
echo "== go/no-go"
capylab gate "$C_RUN" "$B_RUN" || true
echo
echo "Review $OUT/report/report.md. Keep traces private."

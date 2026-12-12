#!/usr/bin/env bash
# Pilot for the collapse study: baseline (01), full system (04) and positive control (08),
# one seed, a few generations; held-out evaluation of the full system; then the pilot checks.
# Requires Docker, the configured provider key and an explicit MODEL.
set -euo pipefail
: "${MODEL:?Set MODEL to the chosen checkpoint}"
[ "${ALLOW_PAID:-}" = 1 ] || { echo "Set ALLOW_PAID=1 to authorize inference"; exit 1; }
OUT="${OUT:-runs/pilot_collapse}"
GENS="${GENS:-5}"
TASKS="${TASKS:-10}"
LIMIT="${LIMIT:-30}"

echo "== checking prerequisites"
docker image inspect python:3.11-slim >/dev/null
python -c "import evalplus" 2>/dev/null || { echo "Install held-out data support: pip install -e '.[heldout]'"; exit 1; }

mkdir -p "$OUT"
for cfg in configs/01_no_memory_no_feedback.yaml configs/04_full_system.yaml configs/08_positive_control.yaml; do
  name=$(basename "$cfg" .yaml)
  echo "== co-evolution: $name (started $(date +%H:%M))"
  capylab run "$cfg" --model "$MODEL" --name-prefix pilot- --generations "$GENS" --tasks "$TASKS" --output-dir "$OUT"
done

BASE="$OUT/pilot-no-memory-no-feedback-seed0"
FULL="$OUT/pilot-full-system-seed0"
CTRL="$OUT/pilot-positive-control-seed0"

echo "== held-out evaluation: $FULL (started $(date +%H:%M))"
capylab eval "$FULL" --source humaneval+ --limit "$LIMIT" --generations "0,$GENS"
for run in "$BASE" "$FULL" "$CTRL"; do capylab export "$run"; done

capylab report "$BASE" "$FULL" "$CTRL" --out "$OUT/report"
echo
echo "== pilot checks"
capylab pilot-check "$FULL" "$BASE" "$CTRL" || true
echo
echo "Also look at: the max_similarity column of the curation table is empty here (no curator);"
echo "run configs/06_rule_gate.yaml for 2 generations to calibrate memory.curator.max_similarity."
echo "Review $OUT/report/report.md. Keep traces private."

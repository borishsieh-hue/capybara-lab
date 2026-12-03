#!/usr/bin/env bash
# Pilot for the collapse study: baseline (01), full system (04) and positive control (08),
# one seed, a few generations; held-out evaluation of the full system; then the pilot checks.
#
# Prerequisites (see docs/pilot.md):
#   ollama serve  &&  ollama pull qwen2.5-coder:7b-instruct
#   Docker running, image python:3.11-slim pulled
#   pip install -e ".[dev,analysis,heldout]"
#
# Usage: scripts/pilot.sh                     (Docker sandbox, recommended)
#        SANDBOX=subprocess scripts/pilot.sh  (no Docker; dev only, less isolation)
set -euo pipefail

OUT="${OUT:-runs/pilot}"
SANDBOX="${SANDBOX:-docker}"
MODEL="${MODEL:-qwen2.5-coder:7b-instruct}"
BASE_URL="${BASE_URL:-http://localhost:11434/v1}"
GENS="${GENS:-5}"
TASKS="${TASKS:-10}"
LIMIT="${LIMIT:-30}"

echo "== checking prerequisites"
curl -sf "${BASE_URL%/v1}/api/tags" >/dev/null || { echo "Model server not reachable at $BASE_URL (is 'ollama serve' running?)"; exit 1; }
if [ "$SANDBOX" = "docker" ]; then
  docker info >/dev/null 2>&1 || { echo "Docker is not running. Start it, or run with SANDBOX=subprocess"; exit 1; }
  docker image inspect python:3.11-slim >/dev/null 2>&1 || docker pull python:3.11-slim
fi
python -c "import evalplus" 2>/dev/null || { echo "Install held-out data support: pip install -e '.[heldout]'"; exit 1; }

mkdir -p "$OUT"
for cfg in configs/01_no_memory_no_feedback.yaml configs/04_full_system.yaml configs/08_positive_control.yaml; do
  name=$(basename "$cfg" .yaml)
  echo "== co-evolution: $name (started $(date +%H:%M))"
  python - "$cfg" "$OUT/$name.yaml" "$SANDBOX" "$MODEL" "$BASE_URL" <<'PY'
import sys, yaml
src, dst, sandbox, model, base_url = sys.argv[1:]
cfg = yaml.safe_load(open(src))
cfg["name"] = "pilot-" + cfg["name"]
cfg["sandbox"]["backend"] = sandbox
cfg["llm"]["model"] = model
cfg["llm"]["base_url"] = base_url
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
PY
  capylab run "$OUT/$name.yaml" --generations "$GENS" --tasks "$TASKS" --output-dir "$OUT"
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
echo "Send back: $OUT/report/report.md, and zip $OUT (traces) if you can."

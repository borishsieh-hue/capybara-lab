#!/usr/bin/env bash
# Step 1 pilot: memory (C) vs no memory (B), 3 generations x 5 tasks, one seed,
# evaluated on 30 HumanEval+ problems at generations 0 and 3, then the go/no-go gate.
#
# Prerequisites (see docs/pilot.md):
#   ollama serve  &&  ollama pull qwen2.5-coder:7b-instruct
#   Docker running, image python:3.11-slim pulled
#   pip install -e ".[dev,analysis,heldout]"
#
# Usage: scripts/pilot.sh            (Docker sandbox, recommended)
#        SANDBOX=subprocess scripts/pilot.sh   (no Docker; dev only, less isolation)
set -euo pipefail

OUT="${OUT:-runs/pilot}"
SANDBOX="${SANDBOX:-docker}"
MODEL="${MODEL:-qwen2.5-coder:7b-instruct}"
BASE_URL="${BASE_URL:-http://localhost:11434/v1}"
GENS="${GENS:-3}"
TASKS="${TASKS:-5}"
LIMIT="${LIMIT:-30}"

echo "== checking prerequisites"
curl -sf "${BASE_URL%/v1}/api/tags" >/dev/null || { echo "Model server not reachable at $BASE_URL (is 'ollama serve' running?)"; exit 1; }
if [ "$SANDBOX" = "docker" ]; then
  docker info >/dev/null 2>&1 || { echo "Docker is not running. Start it, or run with SANDBOX=subprocess"; exit 1; }
  docker image inspect python:3.11-slim >/dev/null 2>&1 || docker pull python:3.11-slim
fi
python -c "import evalplus" 2>/dev/null || { echo "Install held-out data support: pip install -e '.[heldout]'"; exit 1; }

mkdir -p "$OUT"
for cfg in configs/legacy/C_pair_memory_auto.yaml configs/legacy/B_pair_no_memory.yaml; do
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
echo "Send back: $OUT/report/report.md, and zip $OUT (traces) if you can."

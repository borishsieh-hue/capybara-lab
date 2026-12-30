#!/usr/bin/env bash
# All 131 LiveCodeBench test problems, 4 conditions x 3 seeds (12 runs), at most $PARALLEL at once.
# Usage:  PARALLEL=4 bash scripts/run_b131.sh        (needs runs/stream-jan2-tester/run.db)
# Each run needs about 1 GB of memory; keep PARALLEL at (free GB - 2). Safe to re-run: finished
# runs are skipped and interrupted ones resume. Logs: runs/b131-*.log
set -u
PARALLEL=${PARALLEL:-4}
LLM=${LLM:-gpt-oss-20b}
MEM=runs/stream-jan2-tester
[ -f "$MEM/run.db" ] || { echo "Missing $MEM/run.db (ask Boris for the January memory)"; exit 1; }
M="--memory-run $MEM --memory-generation 51"
P="--memory-rerank llm --memory-candidates 50 --memory-pools by_role --memory-query summary"
jobs=()
for s in 42 43 44; do
  jobs+=("b131-empty-s$s|$M --memory-mode empty --seed $s")
  jobs+=("b131-stress-s$s|$M --memory-mode empty --stress --perf-probe --seed $s")
  jobs+=("b131-coderonly-s$s|$M $P --memory-coder-only --seed $s")
  jobs+=("b131-shared-s$s|$M $P --seed $s")
done
run_one() {
  name=${1%%|*}; args=${1#*|}
  if [ -f "runs/$name/summary.json" ] && python -c "import json,sys;sys.exit(json.load(open('runs/$name/summary.json'))['remaining'])"; then
    echo "done already: $name"; return
  fi
  resume=""; [ -d "runs/$name" ] && resume="--resume"
  echo "start $name $(date +%H:%M)"
  # shellcheck disable=SC2086
  capylab pilot --config configs/paired_livecodebench.yaml --llm "$LLM" $args $resume \
    --out "runs/$name" --allow-paid > "runs/$name.log" 2>&1
  echo "end   $name $(date +%H:%M) (exit $?)"
}
export -f run_one
export LLM
printf '%s\n' "${jobs[@]}" | xargs -P "$PARALLEL" -I{} bash -c 'run_one "$@"' _ {}
echo "all runs finished $(date +%H:%M)"

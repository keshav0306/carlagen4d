#!/bin/bash
# Appearance control: the five easy scenarios on their generated maps and on stock-town replicas.
#   LANES="3800:0:<roach lane 1> 3820:1:<roach lane 2>" bash run.sh [agent ...]   (default: tfpp interfuser cilrs lbc)
# Both arms: traffic lights forced green (--lights-green), seed 0, same flags as the benchmark. Generated maps get
# the composited background (--background) as in the benchmark; stock towns are rendered with their own art.
# Results: $OUT/generated/<agent>/<scenario>_s0 and $OUT/stock/<agent>/<Town>_<scenario>_s0. Resumable.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$(cd "$HERE/../.." && pwd)
REPO_ROOT=$(cd "$BENCH/../.." && pwd)
PY=${HARNESS_PY:-python}
OUT=${OUT:-${CARLAGEN4D_OUT:-$REPO_ROOT/outputs}/policy_benchmark/stock_towns/runs}
LANES=${LANES:-3800:0}
COMMON="--ambient 0 --max-seconds 60 --blocked-seconds 30 --save-cams 40 --keep-scenario --lights-green"
AGENTS=${*:-tfpp interfuser cilrs lbc}
mkdir -p "$OUT/_logs"
for arm in stock generated; do
  for agent in $AGENTS; do
    extra=""
    [ "$arm" = generated ] && [ "$agent" != roach ] && extra="--background"
    echo "[$(date '+%F %T')] START $agent $arm"
    $PY "$BENCH/harness/sweep.py" --agent "$agent" --jobs "$HERE/jobs_$arm.json" --out "$OUT/$arm/$agent" \
        --timeout 10800 --lanes $LANES -- $COMMON $extra >> "$OUT/_logs/sweep_${arm}_$agent.out" 2>&1
    echo "[$(date '+%F %T')] DONE  $agent $arm: $(ls "$OUT/$arm/$agent"/*/metrics.json 2>/dev/null | wc -l)/5"
  done
done

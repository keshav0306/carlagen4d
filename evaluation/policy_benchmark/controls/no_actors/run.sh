#!/bin/bash
# Scenario-actor control: the 15 benchmark episodes with every non-ego actor removed (make_episodes.py first).
#   LANES="3800:0:<roach lane 1> ..." bash run.sh [agent ...]   (default: roach cilrs tfpp lbc interfuser)
# Same map, background, ego route, seed (0) and flags as the benchmark runs. Results: $OUT/<agent>/<episode>_s0.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
BENCH=$(cd "$HERE/../.." && pwd)
REPO_ROOT=$(cd "$BENCH/../.." && pwd)
PY=${HARNESS_PY:-python}
OUT=${OUT:-${CARLAGEN4D_OUT:-$REPO_ROOT/outputs}/policy_benchmark/no_actors/runs}
JOBS=${JOBS:-${CARLAGEN4D_OUT:-$REPO_ROOT/outputs}/policy_benchmark/no_actors/jobs_no_actors.json}
LANES=${LANES:-3800:0}
COMMON="--ambient 0 --max-seconds 60 --blocked-seconds 30 --save-cams 40"
AGENTS=${*:-roach cilrs tfpp lbc interfuser}
[ -f "$JOBS" ] || { echo "run make_episodes.py first ($JOBS missing)"; exit 1; }
mkdir -p "$OUT/_logs"
for agent in $AGENTS; do
  extra="--background"; tmo=7200
  [ "$agent" = roach ] && { extra=""; tmo=2400; }
  case $agent in vad|uniad) extra="--background --bg-scale 0.5"; tmo=21600;; esac
  echo "[$(date '+%F %T')] START $agent"
  $PY "$BENCH/harness/sweep.py" --agent "$agent" --jobs "$JOBS" --out "$OUT/$agent" --timeout $tmo \
      --lanes $LANES -- $COMMON $extra >> "$OUT/_logs/sweep_$agent.out" 2>&1
  echo "[$(date '+%F %T')] DONE  $agent: $(ls "$OUT/$agent"/*/metrics.json 2>/dev/null | wc -l)/15"
done

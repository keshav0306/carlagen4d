#!/bin/bash
# Closed-loop policy benchmark: every agent on the 15 generated maps, 3 runs (seeds 0, 1, 2) per map.
#
#   LANES="3800:0:<roach lane 1> 3820:1:<roach lane 2>" bash run_benchmark.sh [agent ...]
#
# LANES      space-separated port:gpu:roach_repo, one CARLA server per lane (harness/make_roach_lanes.sh
#            makes the Roach repo copies). Default: one lane, port 3800, GPU 0, $ROACH_REPO.
# JOBS       jobs file (default jobs/policies_15maps_3seeds.json; jobs/policies_15maps.json = one run per map)
# OUT        runs root (default $CARLAGEN4D_OUT/policy_benchmark/runs); results go to $OUT/<agent>/<episode>_s<seed>/
# EXTRA      extra eval_harness flags appended to every agent's (e.g. "--lights-green")
# Agents default to all seven. Resumable: episodes that already have metrics.json are skipped.
#
# Protocol (identical for every agent): no ambient traffic, 60 s simulated-time cap, episode ends after 30 s
# stationary or after 10 consecutive ticks off the drivable surface. Camera/LiDAR agents see the map's composited
# background (--background); UniAD and VAD render it at half resolution (--bg-scale 0.5) for speed. Roach reads
# a privileged BEV raster and needs no rendering.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
PY=${HARNESS_PY:-python}
JOBS=${JOBS:-$HERE/jobs/policies_15maps_3seeds.json}
OUT=${OUT:-${CARLAGEN4D_OUT:-$REPO_ROOT/outputs}/policy_benchmark/runs}
LANES=${LANES:-3800:0}
EXTRA=${EXTRA:-}
COMMON="--ambient 0 --max-seconds 60 --blocked-seconds 30 --save-cams 40"
AGENTS=${*:-roach cilrs tfpp lbc interfuser vad uniad}
mkdir -p "$OUT/_logs"
for agent in $AGENTS; do
  case $agent in
    roach)       flags="";                           tmo=2400 ;;
    cilrs|tfpp)  flags="--background";               tmo=5400 ;;
    lbc)         flags="--background";               tmo=7200 ;;
    interfuser)  flags="--background";               tmo=10800 ;;
    vad|uniad)   flags="--background --bg-scale 0.5"; tmo=21600 ;;
    *) echo "unknown agent $agent"; exit 1 ;;
  esac
  echo "[$(date '+%F %T')] START $agent"
  $PY "$HERE/harness/sweep.py" --agent "$agent" --jobs "$JOBS" --out "$OUT/$agent" --timeout $tmo \
      --lanes $LANES -- $COMMON $flags $EXTRA >> "$OUT/_logs/sweep_$agent.out" 2>&1
  echo "[$(date '+%F %T')] DONE  $agent: $(ls "$OUT/$agent"/*/metrics.json 2>/dev/null | wc -l) episodes with metrics"
done

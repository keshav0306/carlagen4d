#!/usr/bin/env bash
# Closed-loop driving of the data-mixing policies through the policy benchmark harness, with the benchmark
# protocol: no ambient traffic, scripted scenario actors, traffic lights cycling, 60 s limit, blocked after 30 s
# without progress. Generated maps are driven with their composited background.
#
#   bash run_closed_loop.sh <policy runs dir> <out dir> <lane> [<lane> ...]
#     lane = port:gpu[:roach_repo]  (see evaluation/policy_benchmark/harness/sweep.py)
#   UNSTICK=1 bash run_closed_loop.sh ...      controller check: uniform unstick rule, seed-0 checkpoints only
#   SEEDS="0 1 2" (default) selects the checkpoints <mix>_s<seed>; generated_only is evaluated for seed 0.
#
# Needs the "mixpolicy" agent in evaluation/policy_benchmark/harness/agent_registry.py:
#   'mixpolicy': {'adapter': 'policy_adapter:MixPolicyAgent', 'python': None, 'render': True,
#                 'paths': [<repo>/downstream/closed_loop], 'kind': 'camera (1 front RGB), waypoints + PID'}
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY=${PY:-python}
RUNS=$1; OUT=$2; shift 2; LANES=("$@")
JOBS_DIR=${JOBS_DIR:-$OUT/jobs}
SEEDS=${SEEDS:-"0 1 2"}
[ "${UNSTICK:-0}" = 1 ] && SEEDS=0
COMMON="--ambient 0 --max-seconds 60 --blocked-seconds 30 --save-cams 40 --keep-scenario --save-debug"
[ -f "$JOBS_DIR/jobs_generated_val.json" ] || "$PY" "$HERE/make_jobs.py" --out "$JOBS_DIR"
mkdir -p "$OUT/logs"

cell () {   # cell <run name> <generated|hand>
  local run=$1 set=$2 extra="" tmo=1500
  [ "$set" = generated ] && { extra="--background"; tmo=5400; }
  echo "[$(date '+%F %T')] START $run $set"
  MIXPOLICY_UNSTICK=${UNSTICK:-0} MIXPOLICY_CKPT=$RUNS/$run/final_model.pt \
    "$PY" "$REPO/evaluation/policy_benchmark/harness/sweep.py" --agent mixpolicy --jobs "$JOBS_DIR/jobs_${set}_val.json" \
    --out "$OUT/$set/$run" --timeout $tmo --lanes "${LANES[@]}" -- $COMMON $extra >> "$OUT/logs/${run}_${set}.out" 2>&1
  echo "[$(date '+%F %T')] DONE  $run $set: $(ls "$OUT/$set/$run"/*/metrics.json 2>/dev/null | wc -l) episodes"
}
for s in $SEEDS; do
  for set in hand generated; do
    for m in hand_only matched all; do cell ${m}_s$s $set; done
    [ "$s" = 0 ] && cell generated_only_s0 $set
  done
done
"$PY" "$HERE/score.py" "$OUT"

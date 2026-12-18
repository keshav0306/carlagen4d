#!/bin/bash
# DSL / compile-loop ablation: arms A (ours), C (no loop) and B (no DSL) on the 50-prompt
# subset, one driver, one model, one 1200 s graceful wall-clock budget per run.
# Resumable: a prompt whose output dir already holds result.json is skipped.
#   bash run_dsl_ablation.sh [jobs]
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ABL=$(dirname "$HERE")
OUT=${CARLAGEN4D_OUT:-$(dirname "$(dirname "$ABL")")/outputs}/map_ablations/dsl_ablation
J=${1:-5}
mkdir -p "$OUT/traces" "$OUT/logs"
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY}"
for arm in A:A_ours C:C_no_loop B:B_no_dsl; do
  a=${arm%%:*}; name=${arm#*:}
  LLM_TRACE_PATH=$OUT/traces/$name.jsonl \
  python "$ABL/run_arm.py" --arm "$a" --subset "$HERE/subset50.json" --out-root "$OUT/$name" \
    --jobs "$J" --time-budget 1200 > "$OUT/logs/$name.log" 2>&1
done
python "$HERE/tally.py" --root "$OUT"

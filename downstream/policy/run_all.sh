#!/usr/bin/env bash
# Driving-policy data-mixing study: three seeds of hand_only / matched / all, one seed of generated_only
# (ResNet-34, 256x512 input, AdamW 1e-4, batch 32, at most 40 epochs, early stopping with patience 6), then
# open-loop evaluation of every final_model.pt on both validation sources and the held-out test towns.
#   bash run_all.sh [GPU ...]          (default GPU 0; runs are spread round-robin over the given GPUs)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python}
GPUS=("${@:-0}")
OUT=${POLICY_RUNS:-$("$PY" -c "import sys; sys.path.insert(0, '$HERE/../..'); from downstream.common import splits as S; print(S.DOWNSTREAM_OUT)")/policy/runs}
mkdir -p "$OUT/logs"
"$PY" "$HERE/build_cache.py"

JOBS=()
for s in 0 1 2; do for m in hand_only matched all; do JOBS+=("$m $s"); done; done
JOBS+=("generated_only 0")

lane () {   # lane <gpu> <job index offset>
  local gpu=$1 k=$2
  for ((i = k; i < ${#JOBS[@]}; i += ${#GPUS[@]})); do
    set -- ${JOBS[$i]}
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$HERE/train.py" --mix "$1" --seed "$2" --out "$OUT" > "$OUT/logs/$1_s$2.log" 2>&1
  done
}
for k in "${!GPUS[@]}"; do lane "${GPUS[$k]}" "$k" & done
wait

export CUDA_VISIBLE_DEVICES=${GPUS[0]}
"$PY" "$HERE/evaluate.py" --runs "$OUT"/*_s* --source generated --split val
"$PY" "$HERE/evaluate.py" --runs "$OUT"/*_s* --source hand --split val
"$PY" "$HERE/evaluate.py" --runs "$OUT"/*_s* --source hand --split test

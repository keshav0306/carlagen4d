#!/usr/bin/env bash
# Segmentation-conditioned translation of a simulated clip to photorealistic video with NVIDIA
# Cosmos-Transfer2.5 (2B, seg control), using the upstream inference script unchanged.
#   COSMOS_REPO=<cosmos-transfer2.5 clone> bash run_transfer.sh <spec.json> [<spec.json> ...] <out dir>
# Model weights are fetched from Hugging Face on first use (accept the model licence and export HF_TOKEN).
# Several specs in one call share one model load. Set NUM_GPUS>1 to run with torchrun.
set -euo pipefail
COSMOS_REPO=${COSMOS_REPO:?set COSMOS_REPO to the cosmos-transfer2.5 clone (see README.md)}
[ $# -ge 2 ] || { echo "usage: $0 <spec.json> [...] <out dir>" >&2; exit 2; }
OUT=${@: -1}; SPECS=("${@:1:$#-1}")
ABS=(); for s in "${SPECS[@]}"; do ABS+=("$(cd "$(dirname "$s")" && pwd)/$(basename "$s")"); done
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
cd "$COSMOS_REPO"
if [ "${NUM_GPUS:-1}" -gt 1 ]; then
  RUN=(torchrun --nproc_per_node="$NUM_GPUS" --master_port="${MASTER_PORT:-12341}")
else
  RUN=(python)
fi
"${RUN[@]}" examples/inference.py -i "${ABS[@]}" -o "$OUT" --disable-guardrails

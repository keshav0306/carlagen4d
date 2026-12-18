#!/bin/bash
# Map generation on the 30-prompt subset (prompts/subset30.json) for the cost, matched-budget,
# high-level-road-API and open-weight comparisons. Every system writes its usage trace to
# <root>/traces/<system>.jsonl and its maps to <root>/runs/<system>/<prompt id>/.
# No GPU or CARLA server is used. Resumable: prompts with an existing result are skipped.
#
#   bash run_subset30.sh ours            # our agent, unconstrained (1200 s graceful budget)
#   BUDGET=<tokens> bash run_subset30.sh ours_matched
#                                        # same agent, stopped before its next call once its
#                                        # cumulative output reaches BUDGET (set it to the
#                                        # per-prompt output spend of the baseline to match,
#                                        # from cost.json after running that baseline)
#   bash run_subset30.sh high_level_api  # DSL replaced by SUMO node/edge files (needs netconvert)
#   bash run_subset30.sh open_weight     # our agent on an OpenAI-compatible endpoint
#   bash run_subset30.sh omnitester      # baseline, baselines/omnitester
#   bash run_subset30.sh mlscegen        # baseline, baselines/ml_scegen
#
# Credentials: ANTHROPIC_API_KEY for everything except open_weight, which needs
# OPENAI_COMPAT_BASE (e.g. https://host/v1), OPENAI_API_KEY and OPEN_WEIGHT_MODEL.
set -eu
SYS=${1:?system}; J=${JOBS:-5}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$(dirname "$HERE")")
ROOT=${MAP_ABL_ROOT:-${CARLAGEN4D_OUT:-$REPO/outputs}/map_ablations/subset30}
SUBSET=${SUBSET:-$REPO/prompts/subset30.json}
mkdir -p "$ROOT/traces" "$ROOT/logs" "$ROOT/runs"
export LLM_TRACE_PATH=$ROOT/traces/$SYS.jsonl
export ANTHROPIC_MODEL=${ANTHROPIC_MODEL:-claude-sonnet-5}

case "$SYS" in
  ours)
    python "$HERE/run_arm.py" --arm A --subset "$SUBSET" --out-root "$ROOT/runs/ours" \
      --jobs "$J" --time-budget 1200 > "$ROOT/logs/ours.log" 2>&1 ;;
  ours_matched)
    : "${BUDGET:?set BUDGET (output tokens per prompt)}"
    LAYOUT_OUTPUT_TOKEN_BUDGET=$BUDGET \
    python "$HERE/run_arm.py" --arm A --subset "$SUBSET" --out-root "$ROOT/runs/ours_matched" \
      --jobs "$J" --time-budget 1200 > "$ROOT/logs/ours_matched.log" 2>&1 ;;
  high_level_api)
    command -v netconvert >/dev/null || { echo "netconvert (SUMO) must be on PATH"; exit 1; }
    python "$HERE/run_arm.py" --arm D --subset "$SUBSET" --out-root "$ROOT/runs/high_level_api" \
      --jobs "$J" --time-budget 1200 > "$ROOT/logs/high_level_api.log" 2>&1 ;;
  open_weight)
    # Our agent unchanged; only the model changes. Served models are slower than the hosted
    # API, so the wall-clock budget is raised (BUDGET_S) and each call gets a long read timeout.
    # Set LAYOUT_MAX_TOKENS so a single call finishes within the endpoint's request limit.
    # Set OPENAI_DROP_IMAGES=1 for text-only models (renders are replaced by a text note).
    : "${OPENAI_COMPAT_BASE:?}" "${OPENAI_API_KEY:?}" "${OPEN_WEIGHT_MODEL:?}"
    BUDGET_S=${BUDGET_S:-3600}; READ_TIMEOUT=${READ_TIMEOUT:-1800}
    ANTHROPIC_TRANSPORT=openai ANTHROPIC_MODEL=$OPEN_WEIGHT_MODEL \
    ANTHROPIC_READ_TIMEOUT=$READ_TIMEOUT ANTHROPIC_RETRIES=${RETRIES:-3} \
    LAYOUT_MAX_TOKENS=${LAYOUT_MAX_TOKENS:-24000} ANTHROPIC_MAX_TOKENS=${LAYOUT_MAX_TOKENS:-24000} \
    python -u "$HERE/run_arm.py" --arm A --subset "$SUBSET" --out-root "$ROOT/runs/open_weight" \
      --jobs "$J" --time-budget "$BUDGET_S" --timeout $((BUDGET_S + READ_TIMEOUT + 300)) \
      > "$ROOT/logs/open_weight.log" 2>&1 ;;
  omnitester)
    command -v netconvert >/dev/null || { echo "netconvert (SUMO) must be on PATH"; exit 1; }
    python "$REPO/baselines/omnitester/run_manifest.py" --prompts "$SUBSET" \
      --out "$ROOT/runs/omnitester" --seeds 0 > "$ROOT/logs/omnitester.log" 2>&1 ;;
  mlscegen)
    python "$REPO/baselines/ml_scegen/run_manifest.py" --prompts "$SUBSET" \
      --out "$ROOT/runs/mlscegen" --seeds 0 > "$ROOT/logs/mlscegen.log" 2>&1 ;;
  *) echo "unknown system $SYS"; exit 1 ;;
esac
echo "done $SYS -> $ROOT/runs/$SYS"

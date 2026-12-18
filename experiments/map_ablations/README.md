# Map-agent ablations

Experiments on the map agent: cost, a matched output-token budget, the DSL replaced by an
existing high-level road API, an open-weight model, the DSL / compile-loop ablation, and the
validity-to-fidelity ladder over the 250 prompts. No GPU or CARLA server is needed (CARLA's
Python API is used client-side to parse OpenDRIVE). LLM credentials come from environment
variables only.

## Shared driver

| file | purpose |
|---|---|
| `arms.py` | agent arms: A = ours (unmodified LayoutAgent under a graceful wall-clock budget), B = no DSL (writes raw OpenDRIVE, loop kept), C = no loop (DSL, one compile) |
| `high_level_api/arm_d.py` | arm D: same agent, loop and diagnostics, but the model writes SUMO node/edge files compiled by `netconvert`; uses OmniTester's spec, worked example and dangling-link post-pass from `baselines/omnitester/` |
| `run_one.py`, `high_level_api/run_one_d.py` | one prompt, one arm, one process |
| `run_arm.py` | runs one arm over a subset (`--subset`, `--out-root`, `--jobs`, `--time-budget`); resumable |

The budget is checked before each LLM call, so a run can exceed it by one reply; a budget stop
keeps the last map. `LAYOUT_OUTPUT_TOKEN_BUDGET` caps cumulative output tokens the same way.

## Cost, matched budget, high-level road API, open-weight (30 prompts)

`prompts/subset30.json`; outputs in `$CARLAGEN4D_OUT/map_ablations/subset30/{runs,traces,logs}`.

```
bash run_subset30.sh omnitester          # baselines (need netconvert for OmniTester)
bash run_subset30.sh mlscegen
bash run_subset30.sh ours
BUDGET=<tokens> bash run_subset30.sh ours_matched   # BUDGET = a baseline's output tokens per prompt from cost.json
bash run_subset30.sh high_level_api
OPENAI_COMPAT_BASE=... OPENAI_API_KEY=... OPEN_WEIGHT_MODEL=... bash run_subset30.sh open_weight
```

Then, in `cost/` (all take `--root`, default the subset30 output dir):

| script | output |
|---|---|
| `build_cost_table.py` | `cost.json`: calls, output and input tokens (uncached / cache write / cache read) per prompt, from the usage traces |
| `build_runtime_table.py` | `runtime_repairs.json`: runtime, LLM calls and repair iterations per prompt |
| `validate_all_arms.py` | `validity_all_arms.json`: one shared structural checker (`baselines/common/validate_xodr.py`) on every system's maps |
| `complexity_all_arms.py` | roads, junctions, 3+-leg junctions and total length per map |
| `build_judge_manifest.py` | `judge_manifest.json` + renders with one shared renderer, for `evaluation/vlm_judge/judge.py` |

```
python ../../evaluation/vlm_judge/judge.py --manifest <root>/judge_manifest.json --all \
    --methods "Ours" "Ours, matched budget" "High-level road API" "Ours, open-weight" "OmniTester" "ML-SceGen" \
    --out <root>/judge_results.json
python ../../tables/tab_supp_cost_model.py --root <root> --judge <root>/judge_results.json
python ../../tables/tab_supp_cost.py --root <root> --price-input P --price-cache-write P --price-cache-read P --price-output P
```

## DSL / compile-loop ablation (50 prompts)

`dsl_ablation/subset50.json` weights the four prompt sets equally (13/12/13/12, stratified by
family within each set). `bash dsl_ablation/run_dsl_ablation.sh` runs arms A, C and B under
one 1200 s budget and calls `dsl_ablation/tally.py`, which writes `results.json`;
`python ../../tables/tab_dsl_ablation.py <out>/map_ablations/dsl_ablation/results.json`.

## Validity-to-fidelity ladder (250 prompts)

Inputs: the map-evaluation manifest and the judge results over the 250 prompts.

```
python ladder/success_recount.py        # how each of our runs ended (clean finish, call limit, ...)
python ladder/q1_constraints_250.py     # joins the judge and the agent's own final checks per prompt
python ladder/q1_route_scc.py           # optional: agent-independent route connectivity of every map
python ../../tables/tab_supp_q1_ladder.py $CARLAGEN4D_OUT/map_eval/ladder/q1_constraints_250.json
```

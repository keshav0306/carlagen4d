# Tables

Each `tab_*.py` takes result directories / JSON files as arguments and prints one table.

## Closed-loop policy benchmark (`evaluation/policy_benchmark/`)

Inputs are runs roots laid out as `<root>/<agent>/<episode>_s<seed>/` (written by `run_benchmark.sh` and the
control `run.sh` scripts); scoring is `evaluation/policy_benchmark/scoring/rescore.py`. Shared helpers: `_policy_bench.py`.

| script | table | usage |
|---|---|---|
| `tab_policies.py` | DS, RC, collisions, per-category DS of the seven agents on the 15 maps; mean ± std over runs | `--runs <root> [--seeds 0 1 2] [--latex]` |
| `tab_supp_q2_stock.py` | appearance control: easy scenarios on generated maps vs stock-town replicas (DS, lights green) | `--generated <root> --stock <root>` |
| `tab_supp_q2_length.py` | route-length control: DS over the first 200 m per category, gaps to easy, agent means | `--runs <root> [--horizon 200]` |
| `tab_supp_q2_traffic.py` | scenario-actor control: DS with -> without scripted actors (first 200 m, seed 0) | `--with-actors <root> --without-actors <root>` |

## Map generation (`evaluation/map_eval/`, `evaluation/vlm_judge/`, `experiments/map_ablations/`)

Inputs are the metric JSONs written by `evaluation/map_eval/quant/run_all.py`, the VLM-judge results, and the
per-arm run folders of `experiments/map_ablations/`. Shared helpers: `_mapgen.py`, `_table_fmt.py`.
Run any script with `--help` for its arguments.

| script | table |
|---|---|
| `tab_prompt_suite.py` | composition of the 250-prompt evaluation suite |
| `tab_mapgen.py` | map generation over the 250 prompts, pooled over the four prompt sets |
| `tab_mapgen_full.py` | map generation, all metric columns (`--per-set` for one block per prompt set) |
| `tab_supp_q1_ladder.py` | from loadable maps to satisfied prompts |
| `tab_cross_judge.py` | the same judgements scored by two judges from different providers |
| `tab_knn_purity.py` | real-world nearest-neighbour purity of generated map patches |
| `tab_dsl_ablation.py` | removing the DSL or the compile loop |
| `tab_supp_cost_model.py` | 30-prompt subset: finished / maps / valid / judge scores for every system |
| `tab_supp_cost.py` | 30-prompt subset: tokens, cost, calls, repairs, runtime |

## Trajectories (`evaluation/trajectory_eval/`)

| script | table |
|---|---|
| `tab_traj_eval.py` | trajectory generation, ours vs TTSG |
| `tab_traj_eval_shared.py` | trajectory quality on the prompts both methods execute |

## Training data (`downstream/`)

Inputs are the evaluation JSONs written by `downstream/bev/evaluate.py`, `downstream/policy/evaluate.py`,
`downstream/adapt/` and `downstream/closed_loop/score.py`. Shared helper: `_downstream.py`. Each has `--latex`.

| script | table |
|---|---|
| `tab_q3combined.py` | policy open-loop L2 and camera-to-BEV mIoU per training mix, hand-authored and generated val maps |
| `tab_q3bev.py` | camera-to-BEV mIoU and per-class IoU on both val sources |
| `tab_q3bevperclass.py` | camera-to-BEV per-class IoU |
| `tab_bev_test.py` | camera-to-BEV on the held-out test towns (Town06 / Town07 / Town10HD) |
| `tab_q3policy.py` | policy open-loop L2, with the junction / non-junction split |
| `tab_q3policysplit.py` | policy L2 on generated val maps, junction vs non-junction frames |
| `tab_q3adapt.py` | driving-caption generation (ADAPT) |
| `tab_supp_q3_closedloop.py` | closed-loop driving of the data-mixing policies |

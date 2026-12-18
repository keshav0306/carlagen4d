# Trajectory-generation evaluation (ours vs TTSG)

Both methods generate the scenario for each prompt in `prompts/trajectory_prompts_town01.json`
and execute it in CARLA 0.9.15 on stock Town01 (one sample per prompt, seed 0, 300 simulation
steps). Failures stay in the denominator; quality metrics are computed over successful
executions with 95% bootstrap confidence intervals. Outputs default to
`$TRAJ_EVAL_OUT` = `$CARLAGEN4D_OUT/trajectory_eval`.

## Run

```
python export_towns.py 3901 0 Town01          # stock-town OpenDRIVE -> <out>/maps/Town01.xodr
python run_ours.py --port 3901 --gpu 0        # ours: <out>/ours/bundles/<pid>/bundle.json
```

`run_ours.py` hands the exported town to the pipeline through `REUSE_XODR`, so stage 1 reuses
it and stages 2-4 (load, background, foreground trajectory generation) run unchanged. It
health-checks the CARLA server with a real RPC call and restarts it when needed.

TTSG (pinned checkout and plan generation in `baselines/ttsg/`):

```
python baselines/ttsg/evaluation/generate_plans.py --manifest evaluation/trajectory_eval/prompts/trajectory_prompts_town01.json --output <out>/ttsg
python ttsg_harness/ttsg_cli.py build_graph_cache build --map-file <town1.xodr> --cache-dir <cache> --port 3903
python ttsg_harness/run_ttsg_driver.py --plans <out>/ttsg --map-folder <dir with town1.xodr> --cache-dir <cache>
```

`ttsg_harness/` runs the pinned TTSG executor with one fresh CARLA server per prompt and a
raised client timeout (`ttsg_compat.py`); the pinned source is not modified.

## Score

| script | purpose |
|---|---|
| `evaluate_bundles.py` | deterministic metrics per bundle: overall / ego-actor / actor-actor collision (AABB half-extents per actor type in `HALF_EXTENTS`), heading discontinuities; renders the judge's BEV |
| `judge_bundles.py` | VLM judge: motion fidelity and road-geometry consistency (Anthropic Messages API, `ANTHROPIC_API_KEY`, model `JUDGE_MODEL`; or an OpenAI-compatible `JUDGE_ENDPOINT` with `OPENAI_API_KEY`) |
| `summarize_method.py` | aggregates: micro-averaged rates, judge means, bootstrap CIs |
| `tally.py` | drives the three scripts above for every method and writes `<out>/results.json` with a failure breakdown |
| `shared_scenes.py` | restricts both methods to the prompts both execute; writes `<out>/shared_scenes.json` |
| `export_carla4dgen_bundle.py` | converts one of our run directories into the common bundle schema |

```
python tally.py --methods ours,ttsg
python shared_scenes.py
python ../../tables/tab_traj_eval.py $TRAJ_EVAL_OUT/results.json
python ../../tables/tab_traj_eval_shared.py $TRAJ_EVAL_OUT/shared_scenes.json
```

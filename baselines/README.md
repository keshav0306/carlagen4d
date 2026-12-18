# Baselines

Map-generation baselines (run on `prompts/map_eval_250.jsonl`) and the trajectory baseline.
Third-party repositories are not vendored: clone them at the pinned commit and apply our patch.

| Baseline | Kind | Code here | Upstream |
|---|---|---|---|
| OmniTester | reimplementation (no public code) | `omnitester/` | — |
| ML-SceGen | reimplementation (no public code) | `ml_scegen/` | — |
| LCTGen | wrapper + patches | `lctgen/` | github.com/Ariostgx/lctgen @ `9d216cd071002b22f2d460ac61a4688a3a83d027` |
| ScenarioControl | wrapper | `scenariocontrol/` | github.com/princeton-computational-imaging/ScenarioControl @ `7f4367cc4ad50fcce86f3972f2eadd90b204d376` |
| TTSG (trajectories) | wrapper + patch | `ttsg/` | github.com/basiclab/TTSG @ `155e9c148ac668a8e85d91550d9884246288ad38` |

`common/` holds the shared renderer, the OpenDRIVE validity checks (`validate_xodr.py`, needs
[esmini](https://github.com/esmini/esmini); set `ESMINI_ROOT`) and `prompt_io.py`.

All LLM calls use the same model as our system (`claude-sonnet-5`, set `ANTHROPIC_API_KEY`).
Usage traces are written to `$LLM_TRACE_PATH`; outputs go to `$CARLAGEN4D_OUT/baselines/<name>/`.

## OmniTester
Interpreter + SUMO net generator, `netconvert`, self-improvement loop (up to 3 attempts), VLM evaluator.
Needs SUMO (`netconvert` on `PATH`).
```bash
python baselines/omnitester/run_manifest.py --prompts prompts/map_eval_250.jsonl --out map_eval_250 --seeds 0
```

## ML-SceGen
LLM parser → clingo logical layout → OpenDRIVE/OpenSCENARIO. Needs `clingo` and `scenariogeneration`.
```bash
python baselines/ml_scegen/run_manifest.py --prompts prompts/map_eval_250.jsonl --out map_eval_250 --seeds 0
```
Both drivers accept `--sets base ordinary novel complex`, `--limit N` and `--shard i/n`.

## LCTGen
The LLM interpreter is rewired to the Anthropic API; the generator is the released checkpoint.
```bash
git clone https://github.com/Ariostgx/lctgen && cd lctgen && git checkout 9d216cd071002b22f2d460ac61a4688a3a83d027
git apply ../baselines/lctgen/patch_gpt_models.diff ../baselines/lctgen/patch_path_cfg.diff
cp ../baselines/lctgen/non_api_cot_attr_20m_anthropic.yaml lctgen/gpt/cfgs/attr_ind_motion/
export LCTGEN_ROOT=$PWD ANTHROPIC_AGENT_SRC=<repo>/carlagen4d
python <repo>/baselines/lctgen/lctgen_run_manifest.py --prompts <repo>/prompts/map_eval_250.jsonl --out map_eval_250
```

## ScenarioControl
Text-conditioned scene diffusion with the released checkpoints; `sc_prompt_gen.py` encodes prompts (UMT5-XXL) and
samples, `scene_tools.py` renders and exports lane graphs, `sc_metrics.py` computes the control metrics.
```bash
export SC_REPO=/path/to/ScenarioControl SCRATCH_ROOT=/path/to/scratch   # see the upstream README for checkpoints
python baselines/scenariocontrol/run_prompts.py --prompts prompts/map_eval_250.jsonl --run_name map_eval_250 --seeds 0 1 2
```

## TTSG
Trajectory baseline, executed in CARLA 0.9.15 on the stock towns.
```bash
git clone https://github.com/basiclab/TTSG baselines/ttsg/upstream && cd baselines/ttsg/upstream
git checkout 155e9c148ac668a8e85d91550d9884246288ad38 && git apply ../ttsg_local.patch && cd -
export LLM_API_KEY=...            # any OpenAI-compatible endpoint; LLM_CHAT_ENDPOINT overrides the URL
python baselines/ttsg/evaluation/generate_plans.py --output $CARLAGEN4D_OUT/baselines/ttsg --max-retry 3
python baselines/ttsg/evaluation/execute_plans.py --plans $CARLAGEN4D_OUT/baselines/ttsg \
    --output $CARLAGEN4D_OUT/baselines/ttsg --host 127.0.0.1 --port 2000 --map-folder baselines/ttsg/upstream/maps
```
The local patch replaces `eval()` of LLM output with `ast.literal_eval()` and allows an injected chat client.

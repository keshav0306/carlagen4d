# CARLAGen4D

Text prompt → CARLA driving scenario. LLM agents write a road network in a Python layout DSL that compiles to
OpenDRIVE, dress it with background assets, and script actor trajectories that execute in CARLA.

This repository contains the full system, the baselines, every evaluation, the downstream training-data
experiments, video transfer with Cosmos, the 250 map-evaluation prompts, the train / val / test splits, and one
script per table.

## Layout

```
carlagen4d/            the system: agents, layout DSL -> OpenDRIVE compiler, background placement, trajectories, CARLA I/O
run.py                 end-to-end CLI: prompt -> map -> background -> actors (-> render)
blender_*.py, composite.py   Blender background rendering and compositing (called by carlagen4d/carla_manager.py)
verification/          per-stage workers (background, foreground agents) with self-checks
common/paths.py        every path used by the scripts (CARLA_ROOT, CARLAGEN4D_DATA/OUT/CKPT)
scripts/               CARLA start/stop helpers, trajectory validation
tools/                 procedural building / vegetation generators, GLB ingestion and cleanup
assets/                background GLB models (not included; see assets/README.md)

prompts/               map_eval_250.jsonl (250 prompts, 4 sets), subset30.json
splits/                data_mixing.json (train / val / test maps), test_routes/ (32 test-town routes)

baselines/             OmniTester, ML-SceGen (reimplementations), LCTGen, ScenarioControl, TTSG (wrappers + patches)
evaluation/
  map_eval/            structural validity, fidelity, diversity, extent, elevation metrics over the 250 prompts
  vlm_judge/           VLM judge for prompt adherence, topology, geometry, elevation
  trajectory_eval/     trajectory execution and quality, ours vs TTSG
  policy_benchmark/    closed-loop benchmark: 7 driving agents on 15 generated maps, scoring, difficulty controls
experiments/
  map_ablations/       DSL / compile-loop ablation, cost and matched budget, high-level road API, open-weight model,
                       validity -> fidelity ladder
downstream/
  data_collection/     expert driving data on hand-authored towns and generated maps
  bev/                 camera-to-BEV segmentation: training mixes, val / test evaluation
  policy/              driving policy: training mixes, open-loop evaluation
  closed_loop/         closed-loop driving of the trained policies
  adapt/               driving-caption generation (ADAPT) fine-tuning
video_transfer/        Cosmos-Transfer2.5 sim-to-real translation of rendered episodes
tables/                one script per paper table (see tables/README.md)
```

Every directory has its own README with the commands to run it.

## Setup

1. **CARLA 0.9.15**: install it and set `CARLA_ROOT`. Start a server with `scripts/start_carla.sh`.
2. **Python**: `pip install -r requirements.txt` (Python 3.8). The policy benchmark, downstream training and
   Cosmos have their own environments; see `evaluation/policy_benchmark/agents/README.md`,
   `evaluation/policy_benchmark/harness/requirements.txt`, `downstream/README.md` and `video_transfer/README.md`.
3. **LLM access**: `export ANTHROPIC_API_KEY=...` (default model `claude-sonnet-5`, override with
   `ANTHROPIC_MODEL`). For an open-weight model behind an OpenAI-compatible server:
   `ANTHROPIC_TRANSPORT=openai OPENAI_COMPAT_BASE=<url>/v1 OPENAI_API_KEY=... ANTHROPIC_MODEL=<model>`.
   Set `LLM_TRACE_PATH` to log token usage per call.
4. **Paths**: `export CARLAGEN4D_DATA=... CARLAGEN4D_OUT=... CARLAGEN4D_CKPT=...` (defaults: `data/`,
   `outputs/`, `checkpoints/` in the repository).
5. **Background assets**: generate the procedural models with `tools/` and download the third-party models
   into `assets/`; see `assets/README.md`. Blender 4.1 is needed for both (`BLENDER_BIN`).

## Quick start

```bash
# with a CARLA 0.9.15 server running (scripts/start_carla.sh)
python run.py --prompt "a four-way junction in a downtown grid with a pedestrian crossing" \
              --out outputs/demo            # add --render for a simulation video
```

## Map generation evaluation

```bash
# generate maps for the 250 prompts with our agent and each baseline, then
python evaluation/map_eval/quant/run_all.py --help
python tables/tab_mapgen.py --help
```

## Splits

`splits/data_mixing.json`: hand-authored towns train Town01/03/04, val Town02/05, test Town06/07/10HD;
generated maps train (39) / val (8). See `splits/README.md`.

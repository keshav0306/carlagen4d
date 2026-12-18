# Map-generation evaluation (250 prompts)

Text-to-map evaluation of our map agent and four baselines (ScenarioControl, LCTGen,
ML-SceGen, OmniTester) on `prompts/map_eval_250.jsonl` (sets: base, ordinary, novel, complex).
All paths resolve through `common/paths.py`; outputs default to `$CARLAGEN4D_OUT/map_eval/`.
Anything that parses OpenDRIVE needs the CARLA Python API (`$CARLA_ROOT`); no CARLA server
or GPU is started.

## 1. Generate maps

Put every method's output in one tree (`$MAP_EVAL_MAPS`, default `$CARLAGEN4D_OUT/map_eval/maps`):

```
<maps>/<Method>/<set>/<id>/          # a seed_0/ subdirectory is also accepted
  Ours             map.xodr, map_result.json | result.json, map.png
  ScenarioControl  lane_graph.json (or <id>__seed0.json), render.png
  LCTGen           scene.json | ERROR.txt
  ML-SceGen        scenario.xodr | ERROR.txt, scene.png
  OmniTester       map.xodr | ERROR.txt, bev.png
```

- Ours: `python carlagen4d/layout_agent.py "<prompt>" --out <maps>/Ours/<set>/<id>` (one run per prompt).
- Baselines: the runners in `baselines/<name>/` (e.g. `baselines/omnitester/run_manifest.py
  --prompts prompts/map_eval_250.jsonl --out <dir>`); copy or symlink each per-prompt dir into the tree.
- `python render_maponly.py` writes agent-free `render.png` for LCTGen and ML-SceGen;
  ScenarioControl map-only renders come from `baselines/scenariocontrol/scene_tools.py`.

## 2. Manifest

`python build_manifest.py` writes `manifest.json/.csv`: one row per (method, set, prompt) with
status ok / failed / not_attempted, the native artifact, the extracted lane graph and the render.
For Ours, a run record is trusted only when it is at least as new as `map.xodr`.

## 3. Mechanical metrics (`quant/`)

`python quant/run_all.py` runs the six metric groups and merges them into
`quant/results.json` (partials in `quant/partials/`; `QUANT_SCOPES=base,novel` restricts sets).

| script | metric |
|---|---|
| `m1_success.py` | generation success (manifest-adjudicated parseable artifact) |
| `m2_structural.py` | largest-connected-component coverage, orphan and self-intersection rates |
| `m3_fidelity.py` | prompt fidelity: claim assertions, block ratio, CCS / shuffled-prompt gap (SPG) |
| `m4_diversity.py` | occupancy-fingerprint similarity, effective distinct-layout ratio |
| `m5_extent.py` | generated vs requested spatial extent |
| `m6_tierB.py` | OpenDRIVE-only: loadability, route traceability, elevation |
| `graph_extract.py`, `lib.py` | common lane-graph abstraction, shared helpers |
| `lanegraph_to_xodr.py` | optional: convert lane-graph-only outputs to OpenDRIVE for a loadability check |

`prompt_set.py` loads the prompts and holds the directory layout; `novel_families.json` gives
the family label of each novel-set prompt (used for per-family breakdowns and the elevation metric).

## 4. VLM judge

See `evaluation/vlm_judge/`. Run `judge.py --all` on this manifest to produce `results_250.json`.

## 5. Real-world coverage (`real_world/`)

Compares 200 m road-level patches of our maps with nuPlan, CARLA stock towns and the Waymo
retrieval library used by LCTGen.

- `build_v2.py`: clips every corpus into patches and computes road-level descriptors, a
  Weisfeiler-Lehman topology histogram and grade separation (`patches_v2.json`, `fps_v2.npy`).
  Set `NUPLAN_DIR` (nuPlan map patches, gzip-pickled), `LCTGEN_DIR` (LCTGen checkout with
  `data/demo/waymo`) and optionally `CARLA_TOWNS_XODR` (default: CARLA's OpenDrive maps).
- `embed_v2.py`: the 2-D map-space figure (shape / structure / topology / grade separation).
- `corpus_common.py`, `roadlevel.py`: corpus loaders, tiling and road-level merging.

## Tables

From the repository root:

```
python tables/tab_mapgen.py      --quant <out>/map_eval/quant/results.json --judge <out>/map_eval/vlm_judge/results_250.json
python tables/tab_mapgen_full.py --quant ... --judge ... [--per-set]
python tables/tab_knn_purity.py  <out>/map_eval/real_world/patches_v2.json
python tables/tab_prompt_suite.py
```

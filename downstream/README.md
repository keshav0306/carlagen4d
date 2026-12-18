# Downstream: generated scenes as training data

Three tasks train on a mix of hand-authored CARLA towns and CARLAGen4D-generated maps and are evaluated on
held-out maps:

| dir | task |
|---|---|
| `data_collection/` | expert driving data on both sources (carla_garage DataAgent), camera-visible BEV targets |
| `bev/` | camera-to-BEV semantic segmentation (front RGB -> 11-class 50x50 m map) |
| `policy/` | waypoint driving policy, open-loop L2 / collision metrics |
| `closed_loop/` | the trained policies driven closed-loop through the policy benchmark harness |
| `adapt/` | ADAPT driving-caption fine-tuning on generated clips |
| `common/` | split handling (`splits.py`), shared CARLA helpers, BEV colouring |

## Splits

`splits/data_mixing.json` defines the split by map, never by route (routes on one map share its layout):

| source | train | val | test |
|---|---|---|---|
| hand-authored | Town01, Town03, Town04 | Town02, Town05 | Town06, Town07, Town10HD |
| generated | 39 maps | 8 maps | -- |

Every script selects data through `common/splits.py`; nothing hard-codes town or map lists. Validation
data is used for model selection and the reported comparisons; the test towns (routes in
`splits/test_routes/`) are touched only by `bev/evaluate.py --split test`.

## Training mixes

`hand_only`, `matched` (same frame budget as `hand_only`, half of it generated), `all` (every frame of both
sources), `generated_only` (control). Run names are `<mix>_s<seed>`.

## Data layout

Paths resolve through `common/paths.py` (`CARLAGEN4D_DATA`, `CARLAGEN4D_OUT`):

```
$CARLAGEN4D_DATA/downstream/hand_authored/<split>/<scenario>/<route>/   collected CARLA-town routes
$CARLAGEN4D_DATA/downstream/generated/<Town1xxx_Rep0_0>/                 collected generated-map routes
$CARLAGEN4D_DATA/downstream/episodes/<episode>/                          generated episodes (map.xodr, foreground.json, episode.json)
$CARLAGEN4D_OUT/downstream/{bev,policy,adapt,closed_loop}/               indices, runs, evaluations
```

## End to end

```bash
cd downstream
python data_collection/collect_hand_authored.py --split train --lanes 0:3900   # and val, test
python data_collection/collect_generated.py     --split train --lanes 0:3900   # and val
python data_collection/make_front_bev.py
python data_collection/verify_dataset.py
bash bev/run_all.sh 0 1          # GPU ids
bash policy/run_all.sh 0 1
bash closed_loop/run_closed_loop.sh $CARLAGEN4D_OUT/downstream/policy/runs $CARLAGEN4D_OUT/downstream/closed_loop 3830:0
PYTHONPATH=adapt/stubs python adapt/build_dataset.py && PYTHONPATH=adapt/stubs python adapt/finetune.py --seed 0
```

Tables: see `tables/tab_q3*.py`, `tables/tab_bev_test.py`, `tables/tab_supp_q3_closedloop.py`.

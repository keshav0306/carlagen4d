# Camera-to-BEV segmentation

Front RGB (resized to 256x512) -> 11-class semantic map of the 50x50 m ahead of the ego at 0.5 m/px
(road, sidewalk, solid / broken lane marking, stop sign, three traffic-light states, vehicle, walker,
unlabelled). ImageNet ResNet-34 encoder, column-wise MLP view transform over 8 height bins, small conv
decoder. Pixels the camera cannot see are ignored in loss and metric.

| script | what |
|---|---|
| `build_index.py` | (rgb, bev_front) frame lists per source and split, from `splits/data_mixing.json` |
| `train.py --mix {hand_only,matched,all,generated_only} --seed S --gpu G` | AdamW 2e-4, wd 1e-4, cosine, batch 32, 8-40 epochs, early stop (patience 6) on generated-val mIoU; `best.pt` = best generated-val mIoU |
| `evaluate.py --runs ... --source {hand,generated} --split {val,test}` | mIoU, per-class IoU, per-town/map mIoU -> `<run>/eval_<source>_<split>.json` |
| `run_all.sh [GPU ...]` | 3 seeds x 3 mixes + 1 seed generated_only, then all evaluations |

Tables: `tables/tab_q3bev.py`, `tab_q3bevperclass.py`, `tab_q3combined.py` (validation),
`tab_bev_test.py` (test towns Town06/07/10HD).

# Driving policy (open loop)

Front RGB (256x512) + speed + target point + navigation command -> waypoints at 1/2/3 s in the ego frame.
ImageNet ResNet-34, speed and target-point MLPs, one 3-layer MLP head per command (dropout 0.1). No
driving-pretrained weights; initialisation and seed protocol are identical across mixes.

| script | what |
|---|---|
| `build_cache.py` | per-frame samples (future waypoints from `ego_matrix`, 4 Hz) for every source/split |
| `train.py --mix {hand_only,matched,all,generated_only} --seed S` | AdamW 1e-4, wd 1e-4, batch 32, <= 40 epochs, early stop after 6 epochs without 0.01 m gain in generated-val L2; reports `final_model.pt` |
| `evaluate.py --runs ... --source {hand,generated} --split {val,test}` | L2 1/2/3 s, open-loop collision rate, junction / non-junction, per command / map -> `<run>/eval_<source>_<split>.json` |
| `metrics.py` | L2 and box-overlap collision checks |
| `run_all.sh [GPU ...]` | 3 seeds x 3 mixes + 1 seed generated_only, then evaluation |

Tables: `tables/tab_q3policy.py`, `tab_q3policysplit.py`, `tab_q3combined.py`.

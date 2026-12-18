"""Open-loop evaluation of trained policies (<run>/final_model.pt) on any split of either source.

Reports L2 at 1/2/3 s and their average, the open-loop collision rate, the L2 split by junction /
non-junction frames (a frame is "junction" when the expert logged the ego inside a junction), per
navigation command and per map (town or generated map id), plus path-length diagnostics:
  * mean predicted vs ground-truth path length to 3 s (a policy that under-predicts motion collides less often
    by construction), and collisions per metre of predicted path
  * L2 on 'moving' (ground-truth displacement at 3 s > 2 m) vs 'stationary' frames

    python evaluate.py --runs <policy runs dir>/*_s* --source generated --split val
    python evaluate.py --runs <policy runs dir>/*_s* --source hand --split test
Writes <run>/eval_<source>_<split>.json.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from model import PolicyNet  # noqa: E402
from metrics import l2_errors  # noqa: E402
from dataset import PolicyDataset  # noqa: E402
from build_cache import DEFAULT_CACHE  # noqa: E402
from train import compute_collision_for_sample  # noqa: E402
from downstream.common import splits as S  # noqa: E402

CMD_NAMES = {0: 'left', 1: 'right', 2: 'straight', 3: 'lanefollow', 4: 'changelaneleft', 5: 'changelaneright'}


def path_length(seq):
    """seq: (...,3,2) waypoints at 1/2/3 s -> arc length from the origin through the 3 points."""
    pts = np.concatenate([np.zeros(seq.shape[:-2] + (1, 2)), seq], axis=-2)
    return np.sum(np.linalg.norm(np.diff(pts, axis=-2), axis=-1), axis=-1)


@torch.no_grad()
def run_eval(model, samples, device, batch_size=64, collision_subsample=3, img_h=None, img_w=None, workers=8):
    kw = {k: v for k, v in (('img_h', img_h), ('img_w', img_w)) if v is not None}
    loader = DataLoader(PolicyDataset(samples, **kw), batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    all_pred, all_gt, all_coll, all_cmd, all_junc, all_rd = [], [], [], [], [], []
    for batch in loader:
        pred = model(batch['img'].to(device, non_blocking=True), batch['speed'].to(device, non_blocking=True),
                     batch['target_point'].to(device, non_blocking=True), batch['command'].to(device, non_blocking=True)).cpu().numpy()
        all_pred.append(pred)
        all_gt.append(batch['waypoints'].numpy())
        all_cmd.append(batch['command'].numpy())
        all_junc.append(batch['junction'].numpy())
        all_rd.extend(batch['route_dir'])
        coll = np.zeros((pred.shape[0], 3), dtype=bool)
        for bi in range(0, pred.shape[0], collision_subsample):     # boxes I/O dominates: every 3rd frame
            coll[bi] = compute_collision_for_sample(batch['route_dir'][bi], int(batch['fid'][bi]), pred[bi])
        all_coll.append(coll)
    return (np.concatenate(all_pred), np.concatenate(all_gt), np.concatenate(all_coll),
            np.concatenate(all_cmd), np.concatenate(all_junc), all_rd)


def summarize(pred, gt, coll, cmd, junc, rd, source):
    l2 = l2_errors(pred, gt)                     # (N,3)
    l2_avg = l2.mean(axis=-1)
    gt_len, pred_len = path_length(gt), path_length(pred)
    gt_disp3 = np.linalg.norm(gt[:, -1], axis=-1)
    out = {'n': int(len(pred)), 'l2_avg': float(l2_avg.mean()),
           'mean_gt_path_len_3s': float(gt_len.mean()), 'mean_pred_path_len_3s': float(pred_len.mean())}
    for i, h in enumerate(['1s', '2s', '3s']):
        out[f'l2_{h}'] = float(l2[:, i].mean())
        out[f'coll_{h}'] = float(coll[:, i].mean())
        out[f'coll_per_m_{h}'] = out[f'coll_{h}'] / max(float(pred_len.mean()), 0.5)
    junc = junc.astype(bool)
    for name, mask in [('junction', junc), ('non_junction', ~junc)]:
        if mask.sum() > 0:
            out[f'l2_avg_{name}'] = float(l2_avg[mask].mean())
            out[f'n_{name}'] = int(mask.sum())
    moving = gt_disp3 > 2.0
    for name, mask in [('moving', moving), ('stationary', ~moving)]:
        if mask.sum() > 0:
            out[f'l2_avg_{name}'] = float(l2[mask].mean())
            out[f'n_{name}'] = int(mask.sum())
    out['per_command'] = {CMD_NAMES[c]: {'l2_avg': float(l2_avg[cmd == c].mean()), 'n': int((cmd == c).sum())}
                          for c in range(6) if (cmd == c).sum() > 0}
    groups = {r: S.route_group(r, source) for r in set(rd)}
    g = np.array([groups[r] for r in rd])
    out['per_map'] = {m: {'l2_avg': float(l2_avg[g == m].mean()), 'n': int((g == m).sum())} for m in sorted(set(g.tolist()))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', nargs='+', required=True, help='run directories containing final_model.pt')
    ap.add_argument('--source', choices=S.SOURCES, required=True)
    ap.add_argument('--split', choices=S.SPLITS, required=True)
    ap.add_argument('--cache', default=DEFAULT_CACHE)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()

    device = torch.device(a.device)
    with open(a.cache, 'rb') as f:
        samples = pickle.load(f)[f'{a.source}_{a.split}']
    print(f'{a.source}/{a.split}: {len(samples)} samples ({len({s["route_dir"] for s in samples})} routes)', flush=True)
    for run in a.runs:
        ckpt = os.path.join(run, 'final_model.pt')
        if not os.path.exists(ckpt):
            print(f'skip {run}: no final_model.pt')
            continue
        cfg = json.load(open(os.path.join(run, 'config.json'))) if os.path.exists(os.path.join(run, 'config.json')) else {}
        model = PolicyNet(pretrained_backbone=False, backbone_name=cfg.get('backbone', 'resnet34')).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        res = run_eval(model, samples, device, img_h=cfg.get('img_h'), img_w=cfg.get('img_w'), workers=a.workers)
        out = dict(source=a.source, split=a.split, **summarize(*res, source=a.source))
        path = os.path.join(run, f'eval_{a.source}_{a.split}.json')
        json.dump(out, open(path, 'w'), indent=2)
        print(f'{os.path.basename(run.rstrip("/")):20s} L2avg={out["l2_avg"]:.3f} coll3s={out["coll_3s"]:.4f} -> {path}', flush=True)


if __name__ == '__main__':
    main()

"""Train the waypoint driving policy on one data mix.

Mixes (training frames drawn with replacement by a seeded WeightedRandomSampler):
  hand_only       hand-authored train towns only; epoch = number of hand-authored train frames
  matched         equal probability mass on hand-authored and generated frames, same epoch length as
                  hand_only (so half of the frames seen are generated)
  all             equal mass on both sources, epoch = hand-authored + generated train frames
  generated_only  generated train maps only; epoch = number of hand-authored train frames
Advanced: --ratio <generated:hand mass ratio> --epoch_frames hand|full instead of --mix.

Every epoch reports open-loop L2 (1/2/3 s) and open-loop collision rate on both validation sources.
Early stopping: no improvement of at least --min_delta m in generated-val L2 for --patience epochs.
The reported checkpoint is the final one (final_model.pt).

    python train.py --mix matched --seed 0 --device cuda:0
Writes <out>/<mix>_s<seed>/{metrics.csv, config.json, final_model.pt} and <out>/<mix>_s<seed>/viz/.
"""
import argparse
import csv
import json
import os
import pickle
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dataset import PolicyDataset, CHECK_FRAMES  # noqa: E402
from model import PolicyNet  # noqa: E402
from metrics import l2_errors, collision_at_horizon, future_agent_boxes_in_ego0  # noqa: E402
from build_cache import DEFAULT_CACHE  # noqa: E402
from downstream.common import splits as S  # noqa: E402
from downstream.common.bev_vis import col, ego_marker  # noqa: E402

MIXES = {  # mix -> (generated:hand mass ratio, epoch length)
    'hand_only': (0.0, 'hand'),
    'matched': (1.0, 'hand'),
    'all': (1.0, 'full'),
    'generated_only': (float('inf'), 'hand'),
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bev_px(xy):
    return int(round(128 + 2 * xy[0])), int(round(128 + 2 * xy[1]))


def build_mixed_sampler(hand, gen, ratio, epoch_len, seed):
    """ratio = P(draw generated)/P(draw hand-authored); gen empty or ratio==0 -> hand-authored only;
    ratio==inf -> generated only. epoch_len = number of samples drawn per epoch (with replacement)."""
    n_i, n_o = len(hand), len(gen) if gen else 0
    combined = list(hand) + (list(gen) if gen else [])
    if ratio == 0 or n_o == 0:
        weights = [1.0] * n_i
    elif ratio == float('inf'):
        combined = list(gen)
        weights = [1.0] * n_o
    else:
        # equal per-sample weight within a source: the source masses are in the ratio 1 : ratio
        weights = [1.0 / n_i] * n_i + [ratio / n_o] * n_o
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights, num_samples=epoch_len, replacement=True, generator=g)
    return combined, sampler


def make_loader(samples, sampler, batch_size, workers=8, img_h=None, img_w=None):
    kw = {}
    if img_h is not None:
        kw['img_h'] = img_h
    if img_w is not None:
        kw['img_w'] = img_w
    ds = PolicyDataset(samples, **kw)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=workers,
                       pin_memory=True, drop_last=True, persistent_workers=(workers > 0))


def make_eval_loader(samples, batch_size, workers=8, img_h=None, img_w=None):
    kw = {}
    if img_h is not None:
        kw['img_h'] = img_h
    if img_w is not None:
        kw['img_w'] = img_w
    ds = PolicyDataset(samples, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)


@torch.no_grad()
def evaluate(model, samples, device, batch_size=64, collision_subsample=3, img_h=None, img_w=None, workers=8):
    loader = make_eval_loader(samples, batch_size, workers=workers, img_h=img_h, img_w=img_w)
    all_l2 = []
    all_cmd = []
    all_junc = []
    all_coll = np.zeros((0, 3), dtype=bool)
    idx_global = 0
    for batch in loader:
        img = batch['img'].to(device, non_blocking=True)
        speed = batch['speed'].to(device, non_blocking=True)
        tp = batch['target_point'].to(device, non_blocking=True)
        cmd = batch['command'].to(device, non_blocking=True)
        pred = model(img, speed, tp, cmd).cpu().numpy()
        gt = batch['waypoints'].numpy()
        l2 = l2_errors(pred, gt)  # (B,3)
        all_l2.append(l2)
        all_cmd.append(batch['command'].numpy())
        all_junc.append(batch['junction'].numpy())
        # collision: subsample for speed (boxes I/O is the bottleneck)
        B = pred.shape[0]
        coll = np.zeros((B, 3), dtype=bool)
        for bi in range(0, B, collision_subsample):
            rd = batch['route_dir'][bi]
            fid = int(batch['fid'][bi])
            # need frame_ids/meas_cache; reload minimal via metrics helper using route cache
            coll[bi] = compute_collision_for_sample(rd, fid, pred[bi])
        all_coll = np.concatenate([all_coll, coll], axis=0)
        idx_global += B
    all_l2 = np.concatenate(all_l2, axis=0)
    all_cmd = np.concatenate(all_cmd, axis=0)
    all_junc = np.concatenate(all_junc, axis=0)
    return all_l2, all_cmd, all_junc, all_coll


_ROUTE_CACHE = {}


def compute_collision_for_sample(route_dir, fid, pred_xy_seq):
    from dataset import RouteIndex
    if route_dir not in _ROUTE_CACHE:
        _ROUTE_CACHE[route_dir] = RouteIndex(route_dir)
    ridx = _ROUTE_CACHE[route_dir]
    try:
        idx = ridx.frame_ids.index(fid)
    except ValueError:
        return np.zeros(3, dtype=bool)
    out = np.zeros(3, dtype=bool)
    for ki, k in enumerate(CHECK_FRAMES):
        boxes = future_agent_boxes_in_ego0(route_dir, ridx.frame_ids, idx, ridx.meas, k)
        out[ki] = collision_at_horizon(pred_xy_seq, boxes, ki)
    return out


def summarize(l2, cmd, junc, coll, prefix):
    res = {}
    for i, h in enumerate(['1s', '2s', '3s']):
        res[f'{prefix}_l2_{h}'] = float(np.mean(l2[:, i]))
        res[f'{prefix}_coll_{h}'] = float(np.mean(coll[:, i]))
    res[f'{prefix}_l2_avg'] = float(np.mean(l2))
    res[f'{prefix}_ade'] = float(np.mean(l2))
    res[f'{prefix}_fde'] = float(np.mean(l2[:, -1]))
    res[f'{prefix}_n'] = int(len(l2))
    # junction breakdown
    for jflag, jname in [(True, 'junction'), (False, 'nonjunction')]:
        m = junc == jflag
        if m.sum() > 0:
            res[f'{prefix}_l2_avg_{jname}'] = float(np.mean(l2[m]))
            res[f'{prefix}_coll_avg_{jname}'] = float(np.mean(coll[m]))
            res[f'{prefix}_n_{jname}'] = int(m.sum())
    # command breakdown (0=left,1=right,2=straight,3=lanefollow,4=changelaneleft,5=changelaneright)
    for c in range(6):
        m = cmd == c
        if m.sum() > 0:
            res[f'{prefix}_l2_avg_cmd{c}'] = float(np.mean(l2[m]))
            res[f'{prefix}_n_cmd{c}'] = int(m.sum())
    return res


def make_viz_fixed_frames(data):
    """Fixed 8 frames: 4 hand-authored val + 4 generated val, same every epoch/run."""
    picks = []
    for src in S.SOURCES:
        seen_routes, n = set(), 0
        for s in data[f'{src}_val']:
            if s['route_dir'] not in seen_routes and s['fid'] % 17 == 5:
                picks.append(s)
                seen_routes.add(s['route_dir'])
                n += 1
            if n >= 4:
                break
    return picks[:8]


@torch.no_grad()
def render_viz(model, fixed_samples, device, out_path, img_h=None, img_w=None):
    tiles = []
    for s in fixed_samples:
        kw = {}
        if img_h is not None:
            kw['img_h'] = img_h
        if img_w is not None:
            kw['img_w'] = img_w
        ds = PolicyDataset([s], **kw)
        b = ds[0]
        img_t = b['img'].unsqueeze(0).to(device)
        speed_t = b['speed'].unsqueeze(0).to(device)
        tp_t = b['target_point'].unsqueeze(0).to(device)
        cmd_t = b['command'].unsqueeze(0).to(device)
        pred = model(img_t, speed_t, tp_t, cmd_t).cpu().numpy()[0]
        gt = b['waypoints'].numpy()
        rd, fid = s['route_dir'], s['fid']
        rgb = cv2.imread(os.path.join(rd, 'rgb', f'{fid:04d}.jpg'))
        bev = cv2.imread(os.path.join(rd, 'bev_semantics', f'{fid:04d}.png'), cv2.IMREAD_UNCHANGED)
        bev_col = col(bev)
        pts_gt = [(128, 128)] + [bev_px(p) for p in gt]
        pts_pr = [(128, 128)] + [bev_px(p) for p in pred]
        PRED_COLOR = (255, 60, 0)  # BGR: strong blue, not used anywhere in the BEV class palette
        GT_COLOR = (0, 0, 255)     # red
        for a, b_ in zip(pts_gt[:-1], pts_gt[1:]):
            cv2.line(bev_col, a, b_, GT_COLOR, 3)
        for p in pts_gt[1:]:
            cv2.circle(bev_col, p, 4, GT_COLOR, -1)
        for a, b_ in zip(pts_pr[:-1], pts_pr[1:]):
            cv2.line(bev_col, a, b_, PRED_COLOR, 3)
        for p in pts_pr[1:]:
            cv2.circle(bev_col, p, 4, PRED_COLOR, -1)
            cv2.circle(bev_col, p, 4, (255, 255, 255), 1)  # white outline so pred pops off dark bg
        ego_marker(bev_col, centre=True)
        tp = s['target_point']
        tpx = bev_px(tp)
        if 0 <= tpx[0] < 256 and 0 <= tpx[1] < 256:
            cv2.drawMarker(bev_col, tpx, (255, 0, 255), cv2.MARKER_STAR, 10, 2)
        rgb_r = cv2.resize(rgb, (256, 128))
        pad = np.full((128, 256, 3), 255, np.uint8)
        rgb_pad = np.vstack([rgb_r, pad])
        tile = np.hstack([rgb_pad, bev_col])
        cv2.putText(tile, f'{s["domain"]}:{os.path.basename(rd.rstrip("/"))}_f{fid}', (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tiles.append(tile)
    rows = [np.hstack(tiles[j:j + 2]) for j in range(0, len(tiles), 2)]
    grid = np.vstack(rows)
    cv2.putText(grid, 'red=GT  blue=pred  magenta*=target_point', (4, grid.shape[0] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.imwrite(out_path, grid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mix', choices=sorted(MIXES), default=None)
    ap.add_argument('--ratio', type=float, default=None, help='generated:hand mass ratio (instead of --mix)')
    ap.add_argument('--epoch_frames', choices=['hand', 'full'], default='hand',
                    help="with --ratio: 'hand' = epoch of hand-authored train size, 'full' = hand + generated")
    ap.add_argument('--name', default=None, help='run name, default <mix>_s<seed>')
    ap.add_argument('--cache', default=DEFAULT_CACHE)
    ap.add_argument('--out', default=os.path.join(S.DOWNSTREAM_OUT, 'policy', 'runs'))
    ap.add_argument('--epochs', type=int, default=40, help='maximum number of epochs')
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--eval_val_subsample', type=int, default=1, help='use every Nth validation sample')
    ap.add_argument('--backbone', type=str, default='resnet34', choices=['resnet18', 'resnet34', 'resnet50'])
    ap.add_argument('--img_h', type=int, default=None, help='input height (default: dataset.IMG_H)')
    ap.add_argument('--img_w', type=int, default=None, help='input width (default: dataset.IMG_W)')
    ap.add_argument('--patience', type=int, default=6, help='early stop after this many epochs without generated-val L2 '
                                                             'improvement; 0 = train exactly --epochs')
    ap.add_argument('--min_delta', type=float, default=0.01, help='minimum generated-val L2 improvement (m)')
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    if args.mix:
        args.ratio, args.epoch_frames = MIXES[args.mix]
    elif args.ratio is None:
        ap.error('give --mix or --ratio')
    name = args.name or S.run_name(args.mix or f'ratio{args.ratio:g}_{args.epoch_frames}', args.seed)
    patience = args.patience or None

    set_seed(args.seed)
    device = torch.device(args.device)
    with open(args.cache, 'rb') as f:
        data = pickle.load(f)
    hand_train, gen_train = data['hand_train'], data['generated_train']
    val = {src: data[f'{src}_val'][::args.eval_val_subsample] for src in S.SOURCES}

    epoch_len = len(hand_train) if args.epoch_frames == 'hand' else len(hand_train) + len(gen_train)
    combined, sampler = build_mixed_sampler(hand_train, gen_train, args.ratio, epoch_len, args.seed)
    train_loader = make_loader(combined, sampler, args.batch_size, workers=args.workers, img_h=args.img_h, img_w=args.img_w)

    model = PolicyNet(pretrained_backbone=True, backbone_name=args.backbone).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(train_loader))
    lossfn = nn.SmoothL1Loss()

    run_dir = os.path.join(args.out, name)
    viz_dir = os.path.join(run_dir, 'viz')
    os.makedirs(viz_dir, exist_ok=True)
    fixed_viz = make_viz_fixed_frames(data)
    csv_path = os.path.join(run_dir, 'metrics.csv')
    all_rows = []
    best_l2, best_epoch, patience_ctr, stopped_epoch = float('inf'), -1, 0, None

    def save_config():
        cfg = vars(args).copy()
        cfg.update(name=name, stopped_epoch=stopped_epoch, best_epoch=best_epoch,
                   best_val_generated_l2_avg=None if best_l2 == float('inf') else best_l2)
        with open(os.path.join(run_dir, 'config.json'), 'w') as f:
            json.dump(cfg, f, indent=2)

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        train_loss_sum, n_batches = 0.0, 0
        for batch in train_loader:
            img = batch['img'].to(device, non_blocking=True)
            speed = batch['speed'].to(device, non_blocking=True)
            tp = batch['target_point'].to(device, non_blocking=True)
            cmd = batch['command'].to(device, non_blocking=True)
            gt = batch['waypoints'].to(device, non_blocking=True)
            loss = lossfn(model(img, speed, tp, cmd), gt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            train_loss_sum += loss.item()
            n_batches += 1

        model.eval()
        row = dict(epoch=epoch, train_loss=train_loss_sum / max(n_batches, 1), time_s=time.time() - t0)
        for src in S.SOURCES:
            l2, cmd_, junc, coll = evaluate(model, val[src], device, img_h=args.img_h, img_w=args.img_w, workers=args.workers)
            row.update(summarize(l2, cmd_, junc, coll, f'val_{src}'))
        all_rows.append(row)
        print(f'[{name}] epoch {epoch} loss={row["train_loss"]:.4f} hand_val_l2={row["val_hand_l2_avg"]:.3f} '
              f'generated_val_l2={row["val_generated_l2_avg"]:.3f} ({row["time_s"]:.0f}s)', flush=True)
        render_viz(model, fixed_viz, device, os.path.join(viz_dir, f'epoch_{epoch:03d}.jpg'), img_h=args.img_h, img_w=args.img_w)
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in all_rows for k in r}))
            w.writeheader()
            w.writerows(all_rows)
        save_config()

        cur = row['val_generated_l2_avg']
        if cur < best_l2 - args.min_delta:
            best_l2, best_epoch, patience_ctr = cur, epoch, 0
        else:
            patience_ctr += 1
        if patience is not None and patience_ctr >= patience:
            stopped_epoch = epoch
            print(f'[{name}] early stop at epoch {epoch} (best generated-val L2 @ epoch {best_epoch})', flush=True)
            break
    else:
        stopped_epoch = args.epochs - 1
    save_config()
    torch.save(model.state_dict(), os.path.join(run_dir, 'final_model.pt'))
    print(f'[{name}] done (stopped_epoch={stopped_epoch}, best_epoch={best_epoch})')


if __name__ == '__main__':
    main()

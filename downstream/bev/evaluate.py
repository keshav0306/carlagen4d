"""Evaluate trained camera-to-BEV checkpoints (<run>/best.pt) on any split of either source.

Same metric as training: mIoU over camera-visible (non-IGNORE) pixels, nanmean over the 11 classes, no
augmentation. Also reports per-class IoU and the mIoU of each town / generated map.

    python evaluate.py --runs <bev runs dir>/*_s* --source hand --split test     # held-out test towns
    python evaluate.py --runs <bev runs dir>/*_s* --source generated --split val
Writes <run>/eval_<source>_<split>.json.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dataset import BEVDataset, load_index, IGNORE, NUM_CLASSES, CLASS_NAMES, IMG_H, IMG_W  # noqa: E402
from model import RGB2BEV  # noqa: E402
from build_index import DEFAULT_INDEX  # noqa: E402
from downstream.common import splits as S  # noqa: E402


def iou(c):
    tp = np.diag(c).astype(float)
    d = c.sum(0) + c.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, tp / d, np.nan)


@torch.no_grad()
def confusion(model, loader, device):
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    per_route = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64))
    for x, y, paths in loader:
        p = model(x.to(device)).argmax(1).cpu().numpy()
        t = y.numpy()
        for i in range(len(t)):
            v = t[i] != IGNORE
            c = np.bincount(t[i][v] * NUM_CLASSES + p[i][v], minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
            conf += c
            per_route[os.path.dirname(os.path.dirname(paths[i]))] += c
    return conf, per_route


def load_model(run_dir, device, ckpt="best.pt"):
    backbone = "resnet34"
    if os.path.isfile(os.path.join(run_dir, "args.json")):
        backbone = json.load(open(os.path.join(run_dir, "args.json"))).get("backbone", backbone)
    m = RGB2BEV(backbone_name=backbone).to(device)
    with torch.no_grad():
        m(torch.randn(2, 3, IMG_H, IMG_W, device=device))       # build the lazy column MLP before loading
    m.load_state_dict(torch.load(os.path.join(run_dir, ckpt), map_location=device))
    return m.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run directories containing best.pt")
    ap.add_argument("--source", choices=S.SOURCES, required=True)
    ap.add_argument("--split", choices=S.SPLITS, required=True)
    ap.add_argument("--index", default=DEFAULT_INDEX)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", a.gpu)
    device = torch.device("cuda:0")
    frames = load_index(a.index)[f"{a.source}_{a.split}"]
    routes = sorted({os.path.dirname(os.path.dirname(r)) for r, _ in frames})
    group = {rd: S.route_group(rd, a.source) for rd in routes}
    print(f"{a.source}/{a.split}: {len(frames)} frames, {len(routes)} routes", flush=True)
    loader = DataLoader(BEVDataset(frames, train=False), batch_size=64, shuffle=False, num_workers=a.workers, pin_memory=True)
    for run in a.runs:
        if not os.path.isfile(os.path.join(run, a.ckpt)):
            print(f"skip {run}: no {a.ckpt}")
            continue
        conf, per_route = confusion(load_model(run, device, a.ckpt), loader, device)
        ious = iou(conf)
        per_group = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64))
        for rd, c in per_route.items():
            per_group[group.get(rd, "unknown")] += c
        out = {"source": a.source, "split": a.split, "n_frames": len(frames), "n_routes": len(routes),
               "miou": float(np.nanmean(ious)), "acc": float(np.diag(conf).sum() / max(conf.sum(), 1)),
               "per_class_iou": {CLASS_NAMES[i]: (None if np.isnan(v) else float(v)) for i, v in enumerate(ious)},
               "per_map_miou": {g: float(np.nanmean(iou(c))) for g, c in sorted(per_group.items())}}
        path = os.path.join(run, f"eval_{a.source}_{a.split}.json")
        json.dump(out, open(path, "w"), indent=1)
        print(f"{os.path.basename(run.rstrip('/')):20s} mIoU {out['miou']:.4f} -> {path}", flush=True)


if __name__ == "__main__":
    main()

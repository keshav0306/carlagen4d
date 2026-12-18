"""Train the camera-to-BEV model on one data mix and track both validation sources every epoch.

Mixes (frames re-drawn every epoch with a seeded RNG):
  hand_only       hand-authored train towns only
  matched         same frame count as hand_only, half hand-authored and half generated
                  (generated frames repeated if there are fewer of them)
  all             every hand-authored and every generated train frame
  generated_only  generated train maps only
  ratio:<r>       all hand-authored frames plus r times as many generated frames

Model selection: early stopping on the generated-map validation mIoU (patience 6, at least 8 epochs, at most
40); best.pt is the checkpoint with the best generated-map validation mIoU.

    python train.py --mix matched --seed 0 --gpu 0
Writes <out>/<mix>_s<seed>/{history.json, stop_info.json, args.json, best.pt, viz/}.
"""
import argparse
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dataset import (BEVDataset, load_index, IGNORE, NUM_CLASSES, CLASS_NAMES, IMG_H, IMG_W,  # noqa: E402
                     IMAGENET_MEAN, IMAGENET_STD)
from model import RGB2BEV  # noqa: E402
from build_index import DEFAULT_INDEX  # noqa: E402
from downstream.common import splits as S  # noqa: E402
from downstream.common.bev_vis import col, legend_bar, ego_marker  # noqa: E402


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def build_train_frames(idx, mix, seed, frame_cap=None):
    rng = random.Random(seed)
    hand = list(idx["hand_train"])
    gen = list(idx["generated_train"])
    rng.shuffle(hand)
    rng.shuffle(gen)
    if mix == "hand_only":
        frames = hand
    elif mix == "all":
        frames = hand + gen
    elif mix == "matched":
        n = len(hand)
        n_hand = n // 2
        n_gen = n - n_hand
        frames = hand[:n_hand] + (gen * (n_gen // len(gen) + 1))[:n_gen]
    elif mix.startswith("ratio:"):
        n_gen = int(len(hand) * float(mix.split(":")[1]))
        frames = hand + ((gen * (n_gen // len(gen) + 1))[:n_gen] if n_gen > 0 else [])
    elif mix == "generated_only":
        frames = gen
    else:
        raise ValueError(mix)
    rng.shuffle(frames)
    if frame_cap:
        frames = frames[:frame_cap]
    return frames


def compute_iou(conf_mat):
    ious = []
    for c in range(NUM_CLASSES):
        tp = conf_mat[c, c]
        denom = conf_mat[:, c].sum() + conf_mat[c, :].sum() - tp
        ious.append(np.nan if denom == 0 else tp / denom)
    return np.array(ious)


@torch.no_grad()
def evaluate(model, loader, device):
    """mIoU over camera-visible (non-IGNORE) pixels, nanmean over the 11 classes."""
    model.eval()
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    correct = total = 0
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        pred = model(x).argmax(1)
        valid = y != IGNORE
        p = pred[valid].cpu().numpy()
        t = y[valid].cpu().numpy()
        correct += (p == t).sum()
        total += valid.sum().item()
        conf += np.bincount(t * NUM_CLASSES + p, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
    ious = compute_iou(conf)
    return dict(miou=float(np.nanmean(ious)), acc=float(correct / max(total, 1)),
                per_class_iou={CLASS_NAMES[i]: (None if np.isnan(ious[i]) else float(ious[i])) for i in range(NUM_CLASSES)})


@torch.no_grad()
def save_viz(model, device, frames, out_path):
    """The same fixed validation frames every epoch: camera | ground truth | prediction."""
    import torchvision.transforms as T
    from PIL import Image
    model.eval()
    resize = T.Resize((IMG_H, IMG_W))
    to_tensor = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    rows = []
    for (rgb_p, bev_p), source in frames:
        img = Image.open(rgb_p).convert("RGB")
        pred = model(to_tensor(resize(img)).unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
        gt = np.array(Image.open(bev_p))
        rgb_cv = cv2.cvtColor(np.array(img.resize((300, 150))), cv2.COLOR_RGB2BGR)
        rgb_pad = np.vstack([rgb_cv, np.zeros((150, 300, 3), np.uint8)])
        gt_big = cv2.resize(ego_marker(col(gt), centre=False), (300, 300), interpolation=cv2.INTER_NEAREST)
        pred_big = cv2.resize(ego_marker(col(pred), centre=False), (300, 300), interpolation=cv2.INTER_NEAREST)
        tile = np.hstack([rgb_pad, gt_big, pred_big])
        cv2.putText(tile, f"{source} {os.path.basename(rgb_p)}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        rows.append(tile)
    grid = np.vstack(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, np.vstack([grid, legend_bar(grid.shape[1])]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mix", required=True, help="hand_only | matched | all | generated_only | ratio:<r>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--index", default=DEFAULT_INDEX)
    ap.add_argument("--out", default=os.path.join(S.DOWNSTREAM_OUT, "bev", "runs"))
    ap.add_argument("--run_name", default=None, help="default <mix>_s<seed>")
    ap.add_argument("--max_epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6, help="early stop on a generated-val mIoU plateau")
    ap.add_argument("--min_epochs", type=int, default=8, help="never stop before this many epochs")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--backbone", default="resnet34", choices=["resnet18", "resnet34", "resnet50"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--frame_cap", type=int, default=None, help="cap frames per epoch (smoke tests)")
    ap.add_argument("--epoch_cap", type=int, default=None, help="hard cap on epochs (smoke tests)")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu))
    device = torch.device("cuda:0")
    set_seed(args.seed)
    idx = load_index(args.index)
    name = args.run_name or S.run_name(args.mix.replace(":", ""), args.seed)
    run_dir = os.path.join(args.out, name)
    os.makedirs(os.path.join(run_dir, "viz"), exist_ok=True)

    model = RGB2BEV(backbone_name=args.backbone).to(device)
    with torch.no_grad():
        model(torch.randn(2, 3, IMG_H, IMG_W).to(device))      # build the lazy column MLP before the optimiser
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.max_epochs)
    crit = nn.CrossEntropyLoss(ignore_index=IGNORE)

    val = {src: DataLoader(BEVDataset(idx[f"{src}_val"], train=False), batch_size=64, shuffle=False,
                           num_workers=args.workers, pin_memory=True) for src in S.SOURCES}
    rng = random.Random(12345)
    viz_frames = [(p, "hand") for p in rng.sample(idx["hand_val"], 4)] + \
                 [(p, "generated") for p in rng.sample(idx["generated_val"], 4)]

    history, best, best_epoch, bad = [], -1.0, -1, 0
    n_epochs = args.epoch_cap or args.max_epochs
    for epoch in range(n_epochs):
        t0 = time.time()
        frames = build_train_frames(idx, args.mix, seed=args.seed * 1000 + epoch, frame_cap=args.frame_cap)
        loader = DataLoader(BEVDataset(frames, train=True), batch_size=args.bs, shuffle=True,
                            num_workers=args.workers, pin_memory=True, drop_last=True)
        model.train()
        tot, nb = 0.0, 0
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        m = {src: evaluate(model, val[src], device) for src in S.SOURCES}
        rec = dict(epoch=epoch, train_loss=tot / max(nb, 1), n_train_frames=len(frames),
                   val_hand=m["hand"], val_generated=m["generated"], sec=time.time() - t0, lr=sched.get_last_lr()[0])
        history.append(rec)
        print(f"[{name}] epoch {epoch} loss {rec['train_loss']:.4f} hand_val_mIoU {m['hand']['miou']:.4f} "
              f"generated_val_mIoU {m['generated']['miou']:.4f} ({rec['sec']:.0f}s, n={len(frames)})", flush=True)
        save_viz(model, device, viz_frames, os.path.join(run_dir, "viz", f"epoch_{epoch:03d}.jpg"))
        json.dump(history, open(os.path.join(run_dir, "history.json"), "w"), indent=2)

        if m["generated"]["miou"] > best + 1e-4:
            best, best_epoch, bad = m["generated"]["miou"], epoch, 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        else:
            bad += 1
        if epoch + 1 >= args.min_epochs and bad >= args.patience:
            print(f"[{name}] early stop at epoch {epoch} (best generated-val mIoU @ epoch {best_epoch})", flush=True)
            break

    stop = dict(stopped_epoch=history[-1]["epoch"], best_epoch=best_epoch, best_val_generated_miou=best,
                n_epochs_run=len(history), early_stopped=len(history) < n_epochs)
    json.dump(stop, open(os.path.join(run_dir, "stop_info.json"), "w"), indent=2)
    json.dump(vars(args), open(os.path.join(run_dir, "args.json"), "w"), indent=2)
    print(f"[{name}] done {stop}")


if __name__ == "__main__":
    main()

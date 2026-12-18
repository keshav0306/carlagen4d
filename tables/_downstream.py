"""Shared helpers for the downstream (data-mixing) table scripts: run discovery, metric loading, formatting."""
import csv
import glob
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from downstream.common import splits as S  # noqa: E402

MIX_LABELS = S.MIX_LABELS
TABLE_ORDER = S.TABLE_ORDER
TRAINED = ("hand_only", "matched", "all")       # rows compared for bold; the generated-only control is excluded


def runs_by_mix(runs_dir):
    """{mix: [run_dir, ...]} for run directories named <mix>_s<seed>."""
    out = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, "*_s*"))):
        if not os.path.isdir(d):
            continue
        mix, seed = S.parse_run_name(os.path.basename(d))
        if seed is not None and mix in MIX_LABELS:
            out.setdefault(mix, []).append(d)
    return out


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ── camera-to-BEV ──────────────────────────────────────────────────────────────────────────────────
def bev_metrics(run_dir, source, split="val"):
    """mIoU / per-class IoU of a BEV run on one source: eval_<source>_<split>.json if present (evaluate.py),
    else the training history at the selected epoch (best generated-val mIoU)."""
    p = os.path.join(run_dir, f"eval_{source}_{split}.json")
    if os.path.isfile(p):
        d = load_json(p)
        return {"miou": d["miou"], "per_class_iou": d["per_class_iou"], "per_map_miou": d.get("per_map_miou", {})}
    if split != "val":
        raise FileNotFoundError(p)
    hist = load_json(os.path.join(run_dir, "history.json"))
    stop = os.path.join(run_dir, "stop_info.json")
    if os.path.isfile(stop):
        best = load_json(stop)["best_epoch"]
        rec = next(h for h in hist if h["epoch"] == best)
    else:
        rec = max(hist, key=lambda h: h["val_generated"]["miou"])
    return rec[f"val_{source}"]


# ── driving policy ─────────────────────────────────────────────────────────────────────────────────
def _last_csv_row(run_dir):
    with open(os.path.join(run_dir, "metrics.csv")) as f:
        rows = list(csv.DictReader(f))
    return {k: (float(v) if v not in ("", None) else None) for k, v in rows[-1].items()}


def policy_metrics(run_dir, source, split="val"):
    """Open-loop L2 of the final checkpoint: eval_<source>_<split>.json if present (evaluate.py), else the last
    epoch of metrics.csv. Keys: l2_avg, l2_avg_junction, l2_avg_non_junction."""
    p = os.path.join(run_dir, f"eval_{source}_{split}.json")
    if os.path.isfile(p):
        return load_json(p)
    if split != "val":
        raise FileNotFoundError(p)
    r = _last_csv_row(run_dir)
    pre = f"val_{source}_"
    return {"l2_avg": r.get(pre + "l2_avg"), "l2_avg_junction": r.get(pre + "l2_avg_junction"),
            "l2_avg_non_junction": r.get(pre + "l2_avg_nonjunction")}


# ── aggregation / formatting ───────────────────────────────────────────────────────────────────────
def mean_std(vals, ddof=0):
    v = np.array([x for x in vals if x is not None], float)
    if len(v) == 0:
        return None, None, 0
    return float(v.mean()), (float(v.std(ddof=ddof)) if len(v) > 1 else None), len(v)


def fmt(m, s=None, digits=3):
    if m is None:
        return "--"
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if s is not None else "")


def best_rows(table, col, lower_is_better, rows=TRAINED):
    """The mix with the best mean in column `col` among the trained mixes."""
    cand = [(table[r][col][0], r) for r in rows if r in table and table[r][col][0] is not None]
    if not cand:
        return None
    return (min if lower_is_better else max)(cand)[1]


def print_table(header, rows, latex=False, bold=None):
    """rows: list of (label, [cell strings]); bold: {col index: row label to mark}."""
    bold = bold or {}
    if latex:
        print(" & ".join(header) + r" \\")
        print(r"\midrule")
        for label, cells in rows:
            cells = [rf"\textbf{{{c}}}" if bold.get(j) == label else c for j, c in enumerate(cells)]
            print(" & ".join([label] + [c.replace("±", r"$\pm$") for c in cells]) + r" \\")
        return
    w0 = max(len(header[0]), *(len(r[0]) for r in rows))
    ws = [max(len(header[j + 1]), *(len(r[1][j]) + (1 if bold.get(j) == r[0] else 0) for r in rows))
          for j in range(len(header) - 1)]
    print(header[0].ljust(w0) + "  " + "  ".join(h.rjust(w) for h, w in zip(header[1:], ws)))
    print("-" * (w0 + 2 + sum(ws) + 2 * (len(ws) - 1)))
    for label, cells in rows:
        cells = [c + "*" if bold.get(j) == label else c for j, c in enumerate(cells)]
        print(label.ljust(w0) + "  " + "  ".join(c.rjust(w) for c, w in zip(cells, ws)))
    if bold:
        print("* best of the trained mixes (the generated-only control is excluded)")

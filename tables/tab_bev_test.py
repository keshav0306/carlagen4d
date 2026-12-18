"""Camera-to-BEV on the held-out hand-authored test towns (Town06 / Town07 / Town10HD, in neither the training
nor the validation towns): mIoU (mean ± std over seeds), per-class IoU (seed mean) and per-town mIoU.

    python ../downstream/bev/evaluate.py --runs <bev runs dir>/*_s* --source hand --split test   # once
    python tab_bev_test.py --runs <bev runs dir> [--latex]
"""
import argparse

import _downstream as D

CLASSES = ["road", "sidewalk", "lane_solid", "lane_broken", "stop_sign", "tl_green", "tl_yellow", "tl_red",
           "vehicle", "walker", "unlabeled"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ddof", type=int, default=1)
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    table, towns = {}, set()
    for mix, runs in D.runs_by_mix(a.runs).items():
        ms = [D.bev_metrics(r, "hand", a.split) for r in runs]
        table[mix] = {"miou": D.mean_std([m["miou"] for m in ms], a.ddof)}
        for c in CLASSES:
            table[mix][c] = D.mean_std([m["per_class_iou"].get(c) for m in ms])
        for m in ms:
            towns |= set(m.get("per_map_miou", {}))
        for t in towns:
            table[mix][t] = D.mean_std([m.get("per_map_miou", {}).get(t) for m in ms])
    order = [m for m in D.TABLE_ORDER if m in table]
    keys = ["miou"] + CLASSES
    rows = [(D.MIX_LABELS[m], [D.fmt(*table[m]["miou"][:2])] + [D.fmt(table[m][c][0]) for c in CLASSES]) for m in order]
    bold = {j: D.MIX_LABELS.get(D.best_rows(table, k, False)) for j, k in enumerate(keys)}
    print(f"Per-class IoU on the hand-authored {a.split} towns")
    D.print_table(["Training data", "mIoU"] + CLASSES, rows, a.latex, bold)
    tk = sorted(towns)
    if tk:
        print(f"\nmIoU per {a.split} town (seed mean)")
        rows = [(D.MIX_LABELS[m], [D.fmt(table[m].get(t, (None,))[0]) for t in tk]) for m in order]
        D.print_table(["Training data"] + tk, rows, a.latex, {j: D.MIX_LABELS.get(D.best_rows(table, t, False)) for j, t in enumerate(tk)})
    print("seeds:", {D.MIX_LABELS[m]: table[m]["miou"][2] for m in order})


if __name__ == "__main__":
    main()

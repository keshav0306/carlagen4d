"""Camera-to-BEV per-class IoU on both validation sources (seed mean) for the given classes ("lane" is the
solid lane marking). --classes all prints every class.

    python tab_q3bevperclass.py --runs <bev runs dir> [--classes road lane_solid vehicle | all] [--latex]
"""
import argparse
import os
import sys

import _downstream as D

sys.path.insert(0, os.path.join(D.REPO, "downstream", "bev"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--classes", nargs="+", default=["road", "lane_solid", "vehicle"])
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    if a.classes == ["all"]:
        a.classes = ["unlabeled", "road", "sidewalk", "lane_solid", "lane_broken", "stop_sign",
                     "tl_green", "tl_yellow", "tl_red", "vehicle", "walker"]
    table, cols = {}, [(s, c) for s in ("hand", "generated") for c in a.classes]
    for mix, runs in D.runs_by_mix(a.runs).items():
        m = {s: [D.bev_metrics(r, s) for r in runs] for s in ("hand", "generated")}
        table[mix] = {f"{s}_{c}": D.mean_std([x["per_class_iou"].get(c) for x in m[s]]) for s, c in cols}
    order = [m for m in D.TABLE_ORDER if m in table]
    keys = [f"{s}_{c}" for s, c in cols]
    rows = [(D.MIX_LABELS[m], [D.fmt(table[m][k][0]) for k in keys]) for m in order]
    bold = {j: D.MIX_LABELS.get(D.best_rows(table, k, False)) for j, k in enumerate(keys)}
    D.print_table(["Training data"] + [f"{'hand' if s == 'hand' else 'gen'} {c}" for s, c in cols], rows, a.latex, bold)


if __name__ == "__main__":
    main()

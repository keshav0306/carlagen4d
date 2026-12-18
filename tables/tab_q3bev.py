"""Camera-to-BEV perception: mIoU over camera-visible pixels on the hand-authored and the generated validation
maps (mean ± std over seeds, checkpoint selected by generated-val mIoU) and per-class IoU on both sources
(seed mean) for the classes that separate the mixes ("lane" is the solid lane marking).

    python tab_q3bev.py --runs <bev runs dir> [--classes road lane_solid vehicle] [--latex]
"""
import argparse

import _downstream as D

SHORT = {"lane_solid": "lane", "lane_broken": "lane (broken)", "tl_green": "TL green", "tl_yellow": "TL yellow",
         "tl_red": "TL red", "stop_sign": "stop sign"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--classes", nargs="+", default=["road", "lane_solid", "vehicle"])
    ap.add_argument("--ddof", type=int, default=1)
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    table, cols = {}, ["miou_hand", "miou_gen"] + [f"{s}_{c}" for s in ("hand", "gen") for c in a.classes]
    for mix, runs in D.runs_by_mix(a.runs).items():
        m = {s: [D.bev_metrics(r, src) for r in runs] for s, src in (("hand", "hand"), ("gen", "generated"))}
        table[mix] = {"miou_hand": D.mean_std([x["miou"] for x in m["hand"]], a.ddof),
                      "miou_gen": D.mean_std([x["miou"] for x in m["gen"]], a.ddof)}
        for s in ("hand", "gen"):
            for c in a.classes:
                table[mix][f"{s}_{c}"] = D.mean_std([x["per_class_iou"].get(c) for x in m[s]])
    order = [m for m in D.TABLE_ORDER if m in table]
    rows = [(D.MIX_LABELS[m], [D.fmt(*table[m][c][:2]) if c.startswith("miou") else D.fmt(table[m][c][0]) for c in cols])
            for m in order]
    bold = {j: D.MIX_LABELS.get(D.best_rows(table, c, False)) for j, c in enumerate(cols)}
    header = ["Training data", "mIoU hand-auth.", "mIoU CARLAGen4D"] + \
             [f"{'hand' if s == 'hand' else 'gen'} {SHORT.get(c, c)}" for s in ("hand", "gen") for c in a.classes]
    D.print_table(header, rows, a.latex, bold)
    print("seeds:", {D.MIX_LABELS[m]: table[m]["miou_hand"][2] for m in order})


if __name__ == "__main__":
    main()

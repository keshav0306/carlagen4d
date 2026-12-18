"""tab:mapgen -- text-to-map generation over the 250 prompts, pooled over the four sets.

Tier A columns (all methods): Success, Ext.(->1), SPG, VLM. Tier B (OpenDRIVE only): Load, Elev.
Definitions and pooling are in _mapgen.py; methods whose output cannot express Tier B print n/a.

usage:
  python tables/tab_mapgen.py --quant $CARLAGEN4D_OUT/map_eval/quant/results.json \
      --judge $CARLAGEN4D_OUT/map_eval/vlm_judge/results_250.json
"""
import argparse

from _mapgen import METHODS, load_quant, pooled
from _table_fmt import fmt, print_md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", required=True, help="quant results.json or partials/ dir")
    ap.add_argument("--judge", required=True, help="VLM judge results over the 250 prompts")
    a = ap.parse_args()
    P = pooled(load_quant(a.quant), a.judge)
    rows = [[m, fmt(P[m]["success"], pct=True), fmt(P[m]["ext"]), fmt(P[m]["spg"], 3),
             fmt(P[m]["vlm"]), fmt(P[m]["load"], pct=True), fmt(P[m]["elev"], pct=True)]
            for m in METHODS]
    print_md(["Method", "Success", "Ext.->1", "SPG", "VLM", "Load", "Elev."], rows)


if __name__ == "__main__":
    main()

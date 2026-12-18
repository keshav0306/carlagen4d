"""tab:mapgen_full -- text-to-map generation over the 250 prompts, all columns.

Adds the connectivity (Conn.: fraction of lane nodes in the largest connected component) and
layout-diversity (Div.: effective distinct-layout ratio) columns to tab:mapgen, and prints the
SPG sample size N per method. Optionally prints the per-set breakdown of every column.

usage:
  python tables/tab_mapgen_full.py --quant $CARLAGEN4D_OUT/map_eval/quant/results.json \
      --judge $CARLAGEN4D_OUT/map_eval/vlm_judge/results_250.json [--per-set]
"""
import argparse

from _mapgen import METHODS, load_quant, pooled
from _table_fmt import fmt, print_md

HEADER = ["Method", "Success", "Conn.", "Div.", "Ext.->1", "SPG", "SPG N", "VLM", "Load", "Elev."]


def row(m, r):
    return [m, fmt(r["success"], pct=True), fmt(r["conn"]), fmt(r["div"]), fmt(r["ext"]),
            fmt(r["spg"], 3), r["spg_n"], fmt(r["vlm"]), fmt(r["load"], pct=True),
            fmt(r["elev"], pct=True)]


def restrict(q, scope):
    """Copy of the quant results keeping only one prompt set (for --per-set)."""
    def keep(d):
        return {k: v for k, v in d.items() if "|" not in k or k.endswith("|" + scope)}
    return {
        "m1_success": {"overall": q["m1_success"].get(scope, {})},
        "m2_structural": keep(q["m2_structural"]),
        "m3_fidelity": {"spg_control": keep(q["m3_fidelity"]["spg_control"])},
        "m4_diversity": keep(q["m4_diversity"]),
        "m5_extent": {"summary": keep(q["m5_extent"]["summary"])},
        "m6_tierB": {"loadability": keep(q["m6_tierB"]["loadability"]),
                     "elevation": {m: {"fraction_non_flat_of_generated": _elev(e, scope)}
                                   for m, e in q["m6_tierB"]["elevation"].items()
                                   if isinstance(e, dict)}},
    }


def _elev(e, scope):
    rows = [r for r in e.get("rows", []) if r.get("scope") == scope and "non_flat" in r]
    return sum(r["non_flat"] for r in rows) / len(rows) if rows else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quant", required=True, help="quant results.json or partials/ dir")
    ap.add_argument("--judge", required=True, help="VLM judge results over the 250 prompts")
    ap.add_argument("--per-set", action="store_true", help="also print one table per prompt set")
    a = ap.parse_args()
    q = load_quant(a.quant)
    P = pooled(q, a.judge)
    print("Pooled over all prompt sets")
    print_md(HEADER, [row(m, P[m]) for m in METHODS])
    if a.per_set:
        scopes = sorted(k for k in q["m1_success"] if k != "overall")
        for sc in scopes:
            Ps = pooled(restrict(q, sc), ext_exclude_base=False)
            print(f"\nPrompt set: {sc} (VLM: see the pooled table)")
            print_md(HEADER, [row(m, Ps[m]) for m in METHODS])


if __name__ == "__main__":
    main()

"""Driving policy: open-loop L2 (m, averaged over 1/2/3 s; mean ± std over seeds) on the hand-authored and the
generated validation maps, plus the generated-map L2 split into junction / non-junction frames (seed mean).

    python tab_q3policy.py --runs <policy runs dir> [--latex]
Reads <run>/eval_<source>_val.json (downstream/policy/evaluate.py), falling back to the last epoch of metrics.csv.
"""
import argparse

import _downstream as D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--ddof", type=int, default=0)
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    table = {}
    for mix, runs in D.runs_by_mix(a.runs).items():
        g = [D.policy_metrics(r, "generated") for r in runs]
        table[mix] = {"hand": D.mean_std([D.policy_metrics(r, "hand")["l2_avg"] for r in runs], a.ddof),
                      "gen": D.mean_std([m["l2_avg"] for m in g], a.ddof),
                      "junc": D.mean_std([m.get("l2_avg_junction") for m in g]),
                      "nonjunc": D.mean_std([m.get("l2_avg_non_junction") for m in g])}
    order = [m for m in D.TABLE_ORDER if m in table]
    rows = [(D.MIX_LABELS[m], [D.fmt(*table[m]["hand"][:2], digits=2), D.fmt(*table[m]["gen"][:2], digits=2),
                               D.fmt(table[m]["junc"][0], digits=2), D.fmt(table[m]["nonjunc"][0], digits=2)]) for m in order]
    bold = {j: D.MIX_LABELS.get(D.best_rows(table, c, True)) for j, c in enumerate(["hand", "gen", "junc", "nonjunc"])}
    D.print_table(["Training data", "L2 hand-auth.", "L2 CARLAGen4D", "CARLAGen4D junction", "CARLAGen4D non-junction"],
                  rows, a.latex, bold)
    print("seeds:", {D.MIX_LABELS[m]: table[m]["hand"][2] for m in order})


if __name__ == "__main__":
    main()

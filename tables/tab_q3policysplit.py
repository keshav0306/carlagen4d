"""Driving policy L2 on the generated validation maps split by region: frames whose ego pose is inside a
junction vs the rest (mean over seeds).

    python tab_q3policysplit.py --runs <policy runs dir> [--latex]
"""
import argparse

import _downstream as D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    table = {}
    for mix, runs in D.runs_by_mix(a.runs).items():
        g = [D.policy_metrics(r, "generated") for r in runs]
        table[mix] = {"junc": D.mean_std([m.get("l2_avg_junction") for m in g]),
                      "nonjunc": D.mean_std([m.get("l2_avg_non_junction") for m in g])}
    order = [m for m in D.TABLE_ORDER if m in table]
    rows = [(D.MIX_LABELS[m], [D.fmt(table[m]["junc"][0], digits=2), D.fmt(table[m]["nonjunc"][0], digits=2)]) for m in order]
    bold = {j: D.MIX_LABELS.get(D.best_rows(table, c, True)) for j, c in enumerate(["junc", "nonjunc"])}
    D.print_table(["Training data", "L2 junction", "L2 non-junction"], rows, a.latex, bold)


if __name__ == "__main__":
    main()

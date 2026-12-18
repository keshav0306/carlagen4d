"""Generated scenes as training data: driving-policy open-loop L2 and camera-to-BEV mIoU per training mix,
on the hand-authored and the generated validation maps (mean ± std over seeds).

    python tab_q3combined.py --policy-runs <policy runs dir> --bev-runs <bev runs dir> [--latex]
Policy: final checkpoint, L2 averaged over 1/2/3 s (downstream/policy). BEV: checkpoint with the best
generated-val mIoU (downstream/bev).
"""
import argparse

import _downstream as D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-runs", required=True)
    ap.add_argument("--bev-runs", required=True)
    ap.add_argument("--policy-ddof", type=int, default=0, help="std degrees of freedom for the policy columns")
    ap.add_argument("--bev-ddof", type=int, default=1, help="std degrees of freedom for the BEV columns")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    pol, bev = D.runs_by_mix(a.policy_runs), D.runs_by_mix(a.bev_runs)
    table = {}
    for mix in D.TABLE_ORDER:
        if mix not in pol and mix not in bev:
            continue
        p, b = pol.get(mix, []), bev.get(mix, [])
        table[mix] = {
            "pol_hand": D.mean_std([D.policy_metrics(r, "hand")["l2_avg"] for r in p], a.policy_ddof),
            "pol_gen": D.mean_std([D.policy_metrics(r, "generated")["l2_avg"] for r in p], a.policy_ddof),
            "bev_hand": D.mean_std([D.bev_metrics(r, "hand")["miou"] for r in b], a.bev_ddof),
            "bev_gen": D.mean_std([D.bev_metrics(r, "generated")["miou"] for r in b], a.bev_ddof),
        }
    cols = [("pol_hand", 2, True), ("pol_gen", 2, True), ("bev_hand", 3, False), ("bev_gen", 3, False)]
    rows = [(D.MIX_LABELS[m], [D.fmt(*table[m][c][:2], digits=d) for c, d, _ in cols]) for m in table]
    bold = {j: D.MIX_LABELS.get(D.best_rows(table, c, low)) for j, (c, _, low) in enumerate(cols)}
    seeds = {m: (table[m]["pol_hand"][2], table[m]["bev_hand"][2]) for m in table}
    D.print_table(["Training data", "Policy L2 hand-auth.", "Policy L2 CARLAGen4D", "BEV mIoU hand-auth.",
                   "BEV mIoU CARLAGen4D"], rows, a.latex, bold)
    print("seeds (policy, BEV):", {D.MIX_LABELS[m]: s for m, s in seeds.items()})


if __name__ == "__main__":
    main()

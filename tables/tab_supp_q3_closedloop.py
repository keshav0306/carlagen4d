"""Closed-loop driving of the data-mixing policies: route completion (episode mean per training seed) and
collisions per km driven (including driving off the route), mean ± std over training seeds, on the
hand-authored validation towns and the generated validation maps.

    python ../downstream/closed_loop/score.py <closed-loop out dir>        # once (writes scored.json)
    python tab_supp_q3_closedloop.py --scored <closed-loop out dir>/scored.json [--latex]
    python tab_supp_q3_closedloop.py --scored <...>/scored.json --by-group  # RC per scenario group
"""
import argparse
import collections
import json

import numpy as np

import _downstream as D

SETS = (("hand", "Hand-authored val towns"), ("generated", "Generated val maps"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--by-group", action="store_true", help="also print RC per scenario group (pooled seeds)")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    d = json.load(open(a.scored))
    summ, eps = d["summary"], d["episodes"]
    for key, title in SETS:
        if key not in summ:
            continue
        s = summ[key]
        order = [m for m in D.TABLE_ORDER if m in s]
        table = {m: {"rc": (s[m]["rc_mean"],), "cpk": (s[m]["coll_per_km_mean"],)} for m in order}
        rows = [(D.MIX_LABELS[m], [str(s[m]["n_episodes"]),
                                   D.fmt(s[m]["rc_mean"], s[m]["rc_std"] if s[m]["n_seeds"] > 1 else None),
                                   D.fmt(s[m]["coll_per_km_mean"], s[m]["coll_per_km_std"] if s[m]["n_seeds"] > 1 else None, 1),
                                   " ".join(f"{k:.2f}" for k in s[m]["km_per_seed"])]) for m in order]
        bold = {1: D.MIX_LABELS.get(D.best_rows(table, "rc", False)), 2: D.MIX_LABELS.get(D.best_rows(table, "cpk", True))}
        print(f"\n{title}")
        D.print_table(["Training data", "Episodes", "RC", "Collisions/km", "km per seed"], rows, a.latex, bold)
        if a.by_group:
            groups = sorted({e["group"] for e in eps if e["maps"] == key})
            g = collections.defaultdict(list)
            for e in eps:
                if e["maps"] == key:
                    g[(e["mix"], e["group"])].append(e["rc"])
            print(f"RC by scenario group ({title}, seeds pooled)")
            D.print_table(["Training data"] + groups,
                          [(D.MIX_LABELS[m], [D.fmt(np.mean(g[(m, gr)]) if g[(m, gr)] else None) for gr in groups]) for m in order])


if __name__ == "__main__":
    main()

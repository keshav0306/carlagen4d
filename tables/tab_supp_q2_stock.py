"""Difficulty control: appearance. The five easy scenarios on their generated maps vs on stock-town replicas.

The stock arm replays each easy scenario transplanted onto a matching stock CARLA junction
(evaluation/policy_benchmark/controls/stock_towns/); the generated arm replays the original episodes. Both arms
run with traffic lights forced green (--lights-green) and the same flags, for the camera-only agents. Reports
mean DS over the five scenarios per arm, the change (stock - generated) and the agent mean. Only scenarios
finished in both arms are paired.

usage:
  python tables/tab_supp_q2_stock.py --generated $CARLAGEN4D_OUT/policy_benchmark/stock_towns/runs/generated \
      --stock $CARLAGEN4D_OUT/policy_benchmark/stock_towns/runs/stock [--seed 0]
"""
import argparse
import re

import numpy as np

from _policy_bench import merged, CAMERA_AGENTS, AGENT_NAMES

TOWN = re.compile(r"^Town\d+[A-Za-z]*_")


def arm(root, agent, seed):
    """{source episode name: score}; stock-run names carry a 'TownXX_' prefix, which is dropped."""
    return {TOWN.sub("", ep): s[seed] for ep, s in merged([root], agent).items() if seed in s}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generated", required=True, help="runs root, generated maps, lights green")
    ap.add_argument("--stock", required=True, help="runs root, stock-town replicas, lights green")
    ap.add_argument("--agents", nargs="+", default=CAMERA_AGENTS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    print(f"{'Agent':12s}{'Generated':>11s}{'Stock town':>12s}{'Change':>9s}{'n':>4s}")
    gs, ss = [], []
    for ag in a.agents:
        g, s = arm(a.generated, ag, a.seed), arm(a.stock, ag, a.seed)
        eps = sorted(set(g) & set(s))
        if not eps:
            continue
        mg, ms = float(np.mean([g[e]["ds"] for e in eps])), float(np.mean([s[e]["ds"] for e in eps]))
        gs.append(mg); ss.append(ms)
        print(f"{AGENT_NAMES.get(ag, ag):12s}{mg:11.3f}{ms:12.3f}{ms - mg:+9.2f}{len(eps):4d}")
        print("   per scenario: " + "  ".join(f"{e.split('_')[-1]} {g[e]['ds']:.2f}->{s[e]['ds']:.2f}" for e in eps))
    if gs:
        print("-" * 48)
        print(f"{'Mean':12s}{np.mean(gs):11.3f}{np.mean(ss):12.3f}{np.mean(ss) - np.mean(gs):+9.2f}")


if __name__ == "__main__":
    main()

"""Difficulty control: scenario actors. Driving score with -> without the scripted scenario actors.

Compares runs of the 15-map benchmark (with actors) against runs of the same episodes with every non-ego actor
removed (evaluation/policy_benchmark/controls/no_actors/), same seed, flags and scoring. Only episodes finished in
both arms are paired. Default: first H = 200 m of each route (scoring as tab_supp_q2_length.py) and seed 0; the
full-route agent means are printed underneath.

usage:
  python tables/tab_supp_q2_traffic.py --with-actors $CARLAGEN4D_OUT/policy_benchmark/runs \
      --without-actors $CARLAGEN4D_OUT/policy_benchmark/no_actors/runs [--seed 0] [--horizon 200]
"""
import argparse

import numpy as np

from _policy_bench import merged, AGENT_NAMES, CATS, category


def arm(root, agent, seed, horizon):
    return {ep: s[seed] for ep, s in merged([root], agent, horizon).items() if seed in s}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-actors", required=True, help="runs root of the benchmark runs")
    ap.add_argument("--without-actors", required=True, help="runs root of the no-actor control runs")
    ap.add_argument("--agents", nargs="+", default=["roach", "tfpp", "interfuser", "cilrs", "lbc"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=float, default=200.0)
    a = ap.parse_args()

    rows = {}
    for ag in a.agents:
        w, n = arm(a.with_actors, ag, a.seed, a.horizon), arm(a.without_actors, ag, a.seed, a.horizon)
        pairs = {ep: (w[ep], n[ep]) for ep in w if ep in n}
        if not pairs:
            continue
        rows[ag] = {}
        for key in ("ds_h", "ds"):
            rows[ag][key] = {c: (float(np.mean([p[0][key] for ep, p in pairs.items() if category(ep) == c])),
                                 float(np.mean([p[1][key] for ep, p in pairs.items() if category(ep) == c])),
                                 sum(category(ep) == c for ep in pairs))
                             for c in CATS if any(category(ep) == c for ep in pairs)}

    print(f"Driving score over the first {a.horizon:g} m, with -> without scenario actors (seed {a.seed})")
    print(f"{'Agent':12s}" + "".join(f"{c:>18s}" for c in ("Easy", "Junction", "Elevation")))
    for ag, r in rows.items():
        print(f"{AGENT_NAMES.get(ag, ag):12s}" + "".join(
            (f"{r['ds_h'][c][0]:9.2f} -> {r['ds_h'][c][1]:4.2f}" if c in r["ds_h"] else f"{'-':>18s}") for c in CATS))
    for key, lab in (("ds_h", "Mean"), ("ds", "Mean, full route")):
        m = {c: [r[key][c] for r in rows.values() if c in r[key]] for c in CATS}
        print(f"{lab:12s}" if key == "ds_h" else f"{lab}:", end="")
        if key == "ds_h":
            print("".join(f"{np.mean([x[0] for x in m[c]]):9.2f} -> {np.mean([x[1] for x in m[c]]):4.2f}" if m[c] else f"{'-':>18s}"
                          for c in CATS))
        else:
            print("  " + "   ".join(f"{c} {np.mean([x[0] for x in m[c]]):.2f} -> {np.mean([x[1] for x in m[c]]):.2f}"
                                    for c in CATS if m[c]))
    print("\npaired episodes per agent: " + ", ".join(
        f"{AGENT_NAMES.get(ag, ag)} {sum(v[2] for v in r['ds'].values())}" for ag, r in rows.items()))


if __name__ == "__main__":
    main()

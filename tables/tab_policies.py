"""Driving policies on the 15 held-out generated maps (5 easy / 5 junction / 5 elevation).

Columns: DS (driving score), RC (route completion), Col. (total collisions over the 15 maps), and DS restricted
to the easy / junction / elevation maps. Every column is computed per run (seed), then reported as mean ± sample
standard deviation over the runs; an agent with a single complete run is reported without ±.
Scoring: evaluation/policy_benchmark/scoring/rescore.py (off-road truncation, forward-only progress).

usage:
  python tables/tab_policies.py --runs $CARLAGEN4D_OUT/policy_benchmark/runs [--runs <more roots>] \
      [--agents roach cilrs lbc interfuser tfpp uniad vad] [--latex]
"""
import argparse
import json
import os

import numpy as np

from _policy_bench import merged, complete_seeds, mean_std, fmt, ALL_AGENTS, AGENT_NAMES, CATS, category, REPO

JOBS = os.path.join(REPO, "evaluation", "policy_benchmark", "jobs", "policies_15maps.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", action="append", required=True, help="runs root(s): <root>/<agent>/<episode>_s<seed>/")
    ap.add_argument("--agents", nargs="+", default=ALL_AGENTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="only use these runs (default: every complete run)")
    ap.add_argument("--jobs", default=JOBS, help="episode list (default: the 15-map benchmark)")
    ap.add_argument("--json", default=None, help="also write per-seed rows here")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    episodes = [j["name"] for j in json.load(open(a.jobs))]

    cols = ["DS", "RC", "Col.", "Easy", "Junction", "Elevation"]
    print(f"{'Agent':11s}" + "".join(f"{c:>16s}" for c in cols) + "   runs")
    out = {}
    for ag in a.agents:
        sc = merged(a.runs, ag)
        if a.seeds is not None:
            sc = {ep: {k: v for k, v in s.items() if k in a.seeds} for ep, s in sc.items()}
        seeds, eps = complete_seeds(sc, episodes)
        if not seeds:
            print(f"{AGENT_NAMES.get(ag, ag):11s}  (no complete run)")
            continue
        per_seed = []
        for k in seeds:
            row = [np.mean([sc[e][k]["ds"] for e in eps]), np.mean([sc[e][k]["rc"] for e in eps]),
                   sum(sc[e][k]["col"] for e in eps)]
            row += [np.mean([sc[e][k]["ds"] for e in eps if category(e) == c]) for c in CATS]
            per_seed.append(row)
        P = np.array(per_seed, float)
        cells = [mean_std(P[:, i]) for i in range(P.shape[1])]
        out[ag] = dict(seeds=seeds, per_seed=P.tolist())
        if a.latex:
            def cell(i):
                m, s = cells[i]
                nd = 1 if i == 2 and s is not None else (0 if i == 2 else 3)
                return f"{m:.{nd}f}" + ("" if s is None else f"\\pmstd{{{s:.{nd}f}}}")
            print(f"{AGENT_NAMES.get(ag, ag):11s} & " + " & ".join(cell(i) for i in range(6)) + r" \\")
        else:
            txt = [fmt(*cells[i], nd=(1 if i == 2 else 3)) for i in range(6)]
            print(f"{AGENT_NAMES.get(ag, ag):11s}" + "".join(f"{t:>16s}" for t in txt) + f"   {len(seeds)} (seeds {seeds})")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

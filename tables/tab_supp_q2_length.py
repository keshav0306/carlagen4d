"""Difficulty control: route length. Driving score over the first H metres (default 200 m) of every route.

Each episode of the 15-map benchmark is re-scored over a horizon H' = min(H, route goal): RC_H = progress up to
H' / H', and only infractions before the ego first reached H' count (scoring/rescore.py, score_run(horizon=H)).
Routes shorter than H are therefore scored over their full length. Per agent, category means are computed per
complete run and averaged over runs (as in tab_policies.py). Columns: easy / junction / elevation and the
junction - easy and elevation - easy gaps. Two summary rows: the agent mean at H, and the agent mean over the
full route (equal to the mean of tab_policies.py's category columns). Also printed: the agent-mean gaps per run,
for the agents that have every run.

usage:
  python tables/tab_supp_q2_length.py --runs $CARLAGEN4D_OUT/policy_benchmark/runs [--horizon 200]
"""
import argparse
import json
import os

import numpy as np

from _policy_bench import merged, complete_seeds, ALL_AGENTS, AGENT_NAMES, CATS, category, REPO

JOBS = os.path.join(REPO, "evaluation", "policy_benchmark", "jobs", "policies_15maps.json")


def cat_means(sc, eps, seed, key):
    return {c: float(np.mean([sc[e][seed][key] for e in eps if category(e) == c])) for c in CATS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", action="append", required=True)
    ap.add_argument("--agents", nargs="+", default=["roach", "tfpp", "interfuser", "cilrs", "lbc", "uniad", "vad"])
    ap.add_argument("--horizon", type=float, default=200.0)
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="only use these runs (default: every complete run)")
    ap.add_argument("--jobs", default=JOBS)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    episodes = [j["name"] for j in json.load(open(a.jobs))]

    res = {}
    for ag in a.agents:
        sc = merged(a.runs, ag, a.horizon)
        if a.seeds is not None:
            sc = {ep: {k: v for k, v in s.items() if k in a.seeds} for ep, s in sc.items()}
        seeds, eps = complete_seeds(sc, episodes)
        if not seeds:
            continue
        per_h = {k: cat_means(sc, eps, k, "ds_h") for k in seeds}
        per_f = {k: cat_means(sc, eps, k, "ds") for k in seeds}
        res[ag] = dict(seeds=seeds, per_seed_h=per_h,
                       h={c: float(np.mean([per_h[k][c] for k in seeds])) for c in CATS},
                       full={c: float(np.mean([per_f[k][c] for k in seeds])) for c in CATS})

    H = f"{a.horizon:g} m"
    print(f"Driving score over the first {H} (mean over runs)")
    print(f"{'Agent':16s}{'Easy':>8s}{'Junction':>10s}{'Elevation':>11s}{'Jct-easy':>10s}{'Elev-easy':>11s}{'runs':>6s}")

    def line(name, m, n=""):
        return (f"{name:16s}{m['easy']:8.2f}{m['junction']:10.2f}{m['elevation']:11.2f}"
                f"{m['junction'] - m['easy']:+10.2f}{m['elevation'] - m['easy']:+11.2f}{n:>6}")

    for ag, r in res.items():
        print(line(AGENT_NAMES.get(ag, ag), r["h"], str(len(r["seeds"]))))
    if res:
        mh = {c: float(np.mean([r["h"][c] for r in res.values()])) for c in CATS}
        mf = {c: float(np.mean([r["full"][c] for r in res.values()])) for c in CATS}
        print("-" * 72)
        print(line(f"Mean, {H}", mh))
        print(line("Mean, full route", mf))
        full_runs = [ag for ag, r in res.items() if len(r["seeds"]) == max(len(x["seeds"]) for x in res.values())]
        seeds = res[full_runs[0]]["seeds"]
        if len(seeds) > 1:
            print(f"\njunction - easy at {H}, agent mean per run ({', '.join(AGENT_NAMES.get(x, x) for x in full_runs)}):")
            for k in seeds:
                m = {c: np.mean([res[ag]["per_seed_h"][k][c] for ag in full_runs]) for c in CATS}
                print(f"  seed {k}: {m['junction'] - m['easy']:+.2f}   (elevation - easy {m['elevation'] - m['easy']:+.2f})")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Route-level bootstrap confidence intervals for the per-category driving scores of the 15-map benchmark.

Resampling unit = route: each replicate draws 5 routes with replacement within each category and applies the
SAME draw to every agent (all agents drive the same routes, so agent means and contrasts stay paired); B = 20000.
Per cell: mean, 95% percentile-bootstrap CI and a t-interval (df = 4; the percentile bootstrap under-covers at
n = 5). Per contrast (junction - easy, elevation - easy): bootstrap CI, Welch t-interval and P(contrast >= 0).
Horizons: full route, 200 m and 100 m (length-matched scoring, scoring/rescore.py). Uses one run per agent.

  python bootstrap_ci.py --runs $CARLAGEN4D_OUT/policy_benchmark/runs [--seed 0] [--json out.json]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scoring"))
from rescore import collect, category, CATS, AGENT_NAMES  # noqa: E402


def tci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--agents", nargs="+", default=["roach", "tfpp", "interfuser", "cilrs", "lbc", "uniad", "vad"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--B", type=int, default=20000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    hors = [("full", None, "ds"), ("200 m", 200.0, "ds_h"), ("100 m", 100.0, "ds_h")]
    data = {}
    for hname, H, key in hors:
        for ag in a.agents:
            sc = {ep: s[a.seed] for ep, s in collect(a.runs, ag, H, warn=False).items() if a.seed in s}
            data[(hname, ag)] = {c: [sc[e][key] for e in sorted(sc) if category(e) == c] for c in CATS}
    agents = [ag for ag in a.agents if all(len(data[("full", ag)][c]) == 5 for c in CATS)]
    if not agents:
        sys.exit("no agent has all 15 episodes for this seed")
    draws = {c: rng.integers(0, 5, size=(a.B, 5)) for c in CATS}
    out = {}
    for hname, _, _ in hors:
        M = {ag: {c: np.array(data[(hname, ag)][c]) for c in CATS} for ag in agents}
        M["agent mean"] = {c: np.mean([M[ag][c] for ag in agents], 0) for c in CATS}
        boot = {k: {c: v[c][draws[c]].mean(1) for c in CATS} for k, v in M.items()}
        print(f"\n## horizon {hname}   mean [bootstrap 95%]; contrasts: mean [95%] P(>=0)")
        res = {}
        for k in list(agents) + ["agent mean"]:
            cell, txt = {}, []
            for c in CATS:
                lo, hi = np.percentile(boot[k][c], [2.5, 97.5])
                cell[c] = dict(mean=float(M[k][c].mean()), boot95=[float(lo), float(hi)], t95=[float(v) for v in tci(M[k][c])])
                txt.append(f"{c} {M[k][c].mean():.2f} [{lo:.2f},{hi:.2f}]")
            for c in ("junction", "elevation"):
                d = boot[k][c] - boot[k]["easy"]
                x, y = M[k][c], M[k]["easy"]
                se = np.sqrt(x.var(ddof=1) / 5 + y.var(ddof=1) / 5)
                dfw = se ** 4 / ((x.var(ddof=1) / 5) ** 2 / 4 + (y.var(ddof=1) / 5) ** 2 / 4) if se > 0 else 4
                dm = float(x.mean() - y.mean())
                h = stats.t.ppf(0.975, dfw) * se
                lo, hi = np.percentile(d, [2.5, 97.5])
                cell[f"{c}-easy"] = dict(mean=dm, boot95=[float(lo), float(hi)], t95=[dm - h, dm + h],
                                         p_ge0=float((d >= 0).mean()))
                txt.append(f"{c}-easy {dm:+.2f} [{lo:+.2f},{hi:+.2f}] {cell[f'{c}-easy']['p_ge0']:.2f}")
            res[k] = cell
            print(f"  {AGENT_NAMES.get(k, k):11s} " + "  ".join(txt))
        out[hname] = res
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

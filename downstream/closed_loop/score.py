"""Score closed-loop runs of the data-mixing policies.

Per episode (with the policy benchmark's rescoring, evaluation/policy_benchmark/scoring/rescore.py):
  rc          route completion: the trajectory is cut where the ego leaves the drivable surface, then the
              furthest arc length reached along the route with a forward-only matcher, over the goal distance
  ds          rc x the episode's infraction penalty
  collisions  number of collision events (scenario actors and static layout objects)
  km          distance actually driven (raw odometer from states.jsonl, including any driving off the route)
Per (map set, mix, seed): mean rc over episodes, and collisions per km = total collisions / total km.

    python score.py <closed-loop out dir>          -> <out>/scored.json (one row per episode)
Layout read: <out>/<hand|generated>/<mix>_s<seed>/<episode>/{metrics.json, route.json, states.jsonl, map_raster.h5}
"""
import argparse
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "evaluation", "policy_benchmark", "scoring"))
sys.path.insert(0, REPO)
from rescore import truncate_off_road, monotone_progress  # noqa: E402
from downstream.common import splits as S  # noqa: E402


def score_episode(d):
    met = json.load(open(os.path.join(d, "metrics.json")))
    route = np.asarray(json.load(open(os.path.join(d, "route.json")))["route_xy"], float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    goal = met.get("goal_m") or s[-1]
    st = [json.loads(l) for l in open(os.path.join(d, "states.jsonl")) if l.strip()]
    xy = np.array([[t["x"], t["y"]] for t in st if not (t["x"] == 0.0 and t["y"] == 0.0)])
    if len(xy) == 0:
        return None
    km = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))) / 1000.0 if len(xy) > 1 else 0.0
    xy_on, _ = truncate_off_road(xy, os.path.join(d, "map_raster.h5"), route)
    reached, _ = monotone_progress(route, s, xy_on)
    rc = min(1.0, reached / max(goal, 1e-6))
    pen = met.get("infraction_penalty") or 1.0
    c = met.get("collisions") or 0
    coll = c if isinstance(c, list) else []
    n_coll = len(c) if isinstance(c, list) else int(c)
    return dict(rc=rc, ds=rc * pen, outcome=met.get("outcome"), collisions=n_coll, km=km,
                layout_collisions=sum(1 for x in coll if isinstance(x, dict) and x.get("kind") == "layout"))


def collect(out_dir):
    rows = []
    for d in sorted(glob.glob(os.path.join(out_dir, "*", "*", "*"))):
        if not os.path.isfile(os.path.join(d, "metrics.json")):
            continue
        maps, run, ep = d.rstrip("/").split("/")[-3:]
        mix, seed = S.parse_run_name(run)
        r = score_episode(d)
        if r:
            rows.append(dict(maps=maps, mix=mix, seed=seed, episode=ep, group=ep.split("_")[-3] if maps == "hand" else ep.split("_")[0], **r))
    return rows


def summarize(rows):
    """{maps: {mix: {n_episodes, n_seeds, rc_mean, rc_std, coll_per_km_mean, coll_per_km_std, km_per_seed}}}"""
    out = {}
    for maps in sorted({r["maps"] for r in rows}):
        out[maps] = {}
        for mix in S.TABLE_ORDER:
            rs = [r for r in rows if r["maps"] == maps and r["mix"] == mix]
            if not rs:
                continue
            by = collections.defaultdict(list)
            for r in rs:
                by[r["seed"]].append(r)
            rc = [np.mean([r["rc"] for r in v]) for v in by.values()]
            km = [sum(r["km"] for r in v) for v in by.values()]
            cpk = [sum(r["collisions"] for r in v) / max(k, 1e-9) for v, k in zip(by.values(), km)]
            out[maps][mix] = dict(n_episodes=len(rs), n_seeds=len(by), rc_mean=float(np.mean(rc)), rc_std=float(np.std(rc)),
                                  coll_per_km_mean=float(np.mean(cpk)), coll_per_km_std=float(np.std(cpk)),
                                  km_per_seed=[round(k, 3) for k in km],
                                  blocked_frac=float(np.mean([r["outcome"] == "blocked" for r in rs])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    a = ap.parse_args()
    rows = collect(a.out_dir)
    summ = summarize(rows)
    json.dump({"episodes": rows, "summary": summ}, open(os.path.join(a.out_dir, "scored.json"), "w"), indent=1)
    for maps, d in summ.items():
        for mix, v in d.items():
            print(f"{maps:10s} {mix:15s} seeds {v['n_seeds']} episodes {v['n_episodes']:3d}  RC {v['rc_mean']:.3f} ± {v['rc_std']:.3f}  "
                  f"coll/km {v['coll_per_km_mean']:.1f} ± {v['coll_per_km_std']:.1f}  blocked {v['blocked_frac']:.2f}")
    print("wrote", os.path.join(a.out_dir, "scored.json"))


if __name__ == "__main__":
    main()

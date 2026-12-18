"""Benchmark scoring of one evaluated episode, from the files the harness writes (no simulator needed).

Every table of the policy benchmark scores episodes with score_run() below:

  1. Off-road truncation. The trajectory (states.jsonl, every 0.5 s) is cut where the ego leaves the
     drivable surface, tested against the map's own road raster (map_raster.h5, see onroad.py). Distance
     from the route is the wrong test: a car can be far from its route and still on a road, or close to
     it and already on grass.
  2. Forward-only route matching. The harness's online matcher can fall back to a full nearest-point
     search after an excursion, and the generated maps contain ramps and loops whose plan view crosses
     itself, so a car at the bottom of a ramp can match a point near its top. Here progress is matched in
     a forward window only and is held (never re-seeded) while the ego is more than OFF_ROUTE_M from it.
  3. Route completion RC = furthest arc length reached / goal; driving score DS = RC x infraction penalty
     (pedestrian 0.5, vehicle 0.6, layout 0.65, red light 0.7, multiplied per infraction).
  4. Optional horizon H (length-matched scoring): RC_H = min(progress, H') / H' with H' = min(H, goal), and
     DS_H counts only the infractions before the ego first reached H' (all of them if it never did).

CLI: re-score every run under a runs root laid out as <root>/<agent>/<episode>[_s<seed>]/ and print
per-agent means; --json writes the per-episode rows.
  python rescore.py --runs <root> [--horizon 200] [--json rows.json]
"""
import argparse
import collections
import functools
import glob
import json
import os
import re

import numpy as np

from onroad import road_test, cut_off_road, raster_matches_route

OFF_ROUTE_M, WINDOW = 5.0, 60
PENALTY = {"pedestrian": 0.5, "vehicle": 0.6, "layout": 0.65, "red_light": 0.7}
CATS = ("easy", "junction", "elevation")
AGENT_NAMES = {"roach": "Roach", "tfpp": "TF++", "interfuser": "InterFuser", "cilrs": "CILRS", "lbc": "LBC",
               "uniad": "UniAD", "vad": "VAD"}


def truncate_off_road(xy, h5, route):
    """Cut the trajectory where the ego left the drivable surface.

    Skipped when the saved raster is not the map the episode ran on (the route itself does not lie on it);
    no off-road judgement can be made from a wrong raster.
    """
    on = road_test(h5)
    if not raster_matches_route(route, on):
        return xy, False
    k = cut_off_road(xy, on)
    return (xy[:k + 1], True) if k is not None else (xy, False)


def progress_trace(route, s, xy):
    """Furthest arc length reached after every sample, matching forward-only and never re-seeding."""
    i, best, out = 0, 0.0, []
    for p in xy:
        hi = min(len(route), i + WINDOW)
        d = np.linalg.norm(route[i:hi] - p, axis=1)
        j = int(d.argmin())
        if d[j] <= OFF_ROUTE_M:
            i = i + j
            best = max(best, s[i])
        out.append(best)
    return np.array(out)


def monotone_progress(route, s, xy):
    """(furthest arc length reached, fraction of samples off the route)."""
    tr = progress_trace(route, s, xy)
    i, off = 0, 0
    for p in xy:
        hi = min(len(route), i + WINDOW)
        d = np.linalg.norm(route[i:hi] - p, axis=1)
        j = int(d.argmin())
        if d[j] > OFF_ROUTE_M:
            off += 1
            continue
        i = i + j
    return (float(tr[-1]) if len(tr) else 0.0), off / max(len(xy), 1)


def load_states(d):
    st = [json.loads(l) for l in open(os.path.join(d, "states.jsonl")) if l.strip()]
    return [t for t in st if not (t["x"] == 0.0 and t["y"] == 0.0)]      # (0, 0) = teardown sentinel


@functools.lru_cache(maxsize=None)
def score_run(d, horizon=None):
    """Score one run directory. Returns None if it has no metrics.json, {'error': ...} if the agent errored,
    else dict(rc, ds, col, outcome, goal[, rc_h, ds_h when horizon is given])."""
    mp = os.path.join(d, "metrics.json")
    if not os.path.isfile(mp):
        return None
    met = json.load(open(mp))
    if met.get("agent_errors") or met.get("outcome") == "agent_error":
        return {"error": met.get("agent_errors") or "agent_error"}
    route = np.asarray(json.load(open(os.path.join(d, "route.json")))["route_xy"], float)
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    goal = met.get("goal_m") or s[-1]
    st = load_states(d)
    if not st:
        return None
    xy = np.array([[t["x"], t["y"]] for t in st])
    ts = np.array([t["t"] for t in st])
    xy, deviated = truncate_off_road(xy, os.path.join(d, "map_raster.h5"), route)
    ts = ts[:len(xy)]
    prog = progress_trace(route, s, xy)
    reached = float(prog.max()) if len(prog) else 0.0
    rc = min(1.0, reached / max(goal, 1e-6))
    cols = met.get("collisions") or []
    out = dict(rc=rc, ds=rc * (met.get("infraction_penalty") or 1.0), col=len(cols), outcome=met.get("outcome"),
               goal=float(goal), off_road=bool(deviated), replayed_actors=met.get("replayed_actors"))
    if horizon is not None:
        H = min(float(horizon), goal)
        k = np.nonzero(prog >= H)[0]
        t_h = ts[k[0]] if len(k) else float("inf")      # infractions after first reaching H do not count
        events = [(c.get("t", 0.0), c["kind"]) for c in cols] + \
                 [(r.get("t", 0.0) if isinstance(r, dict) else 0.0, "red_light") for r in met.get("red_lights") or []]
        pen = 1.0
        for t, kind in events:
            if t <= t_h + 1e-6:
                pen *= PENALTY.get(kind, 1.0)
        out["rc_h"] = min(1.0, min(reached, H) / max(H, 1e-6))
        out["ds_h"] = out["rc_h"] * pen
    return out


_SEED = re.compile(r"^(.*)_s(\d+)$")


def split_name(name):
    """'easy_G01_E27_s1' -> ('easy_G01_E27', 1); a name without a seed suffix is seed 0."""
    m = _SEED.match(name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


def category(episode):
    return episode.split("_")[0]


def collect(runs_root, agent, horizon=None, warn=True):
    """{episode: {seed: score}} for <runs_root>/<agent>/*; errored or unfinished runs are left out."""
    out = collections.defaultdict(dict)
    for d in sorted(glob.glob(os.path.join(runs_root, agent, "*"))):
        if not os.path.isdir(d) or os.path.basename(d).startswith("_"):
            continue
        sc = score_run(d, horizon)
        if sc is None:
            continue
        if "error" in sc:
            if warn:
                print(f"[skip] {agent}/{os.path.basename(d)}: agent error")
            continue
        ep, seed = split_name(os.path.basename(d))
        out[ep][seed] = sc
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="runs root: <root>/<agent>/<episode>[_s<seed>]/")
    ap.add_argument("--horizon", type=float, default=None, help="also score over the first H metres")
    ap.add_argument("--json", default=None, help="write per-episode rows here")
    a = ap.parse_args()
    rows = []
    for agent in sorted(os.listdir(a.runs)):
        if not os.path.isdir(os.path.join(a.runs, agent)):
            continue
        for ep, seeds in collect(a.runs, agent, a.horizon).items():
            for seed, sc in seeds.items():
                rows.append(dict(agent=agent, episode=ep, seed=seed, group=category(ep), **sc))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    print(f"{'agent':12s}{'n':>4s}{'DS':>8s}{'RC':>8s}" + ("" if a.horizon is None else f"{'DS@H':>8s}{'RC@H':>8s}")
          + "".join(f"{c:>11s}" for c in CATS))
    for agent in sorted({r["agent"] for r in rows}):
        rs = [r for r in rows if r["agent"] == agent]
        line = f"{AGENT_NAMES.get(agent, agent):12s}{len(rs):4d}{np.mean([r['ds'] for r in rs]):8.3f}{np.mean([r['rc'] for r in rs]):8.3f}"
        if a.horizon is not None:
            line += f"{np.mean([r['ds_h'] for r in rs]):8.3f}{np.mean([r['rc_h'] for r in rs]):8.3f}"
        for c in CATS:
            v = [r["ds"] for r in rs if r["group"] == c]
            line += f"{np.mean(v):11.3f}" if v else f"{'-':>11s}"
        print(line)


if __name__ == "__main__":
    main()

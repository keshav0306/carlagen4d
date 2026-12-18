"""Audit the harness's online route-completion value against the forward-only re-scoring, for every run.

The harness's `ego_progress()` returns the arc length of the nearest route point; its forward-window search
falls back to a FULL search whenever the nearest point is more than 5 m away, so once the ego leaves the route
the value it returns is whichever route point happens to be closest in absolute terms, and metrics.json's
route_completion is taken from a single sample, the ego's final location. This recomputes, from the states on
disk, the progress the agent can actually claim (furthest arc length reached while within OFF_ROUTE_M of the
route) and lists the runs where the two disagree. Nothing is re-simulated. The benchmark tables use
rescore.py, which additionally truncates at the first off-road excursion.

  python audit_rc.py --runs <root> [--json audit.json]      (<root>/<agent>/<episode>[_s<seed>]/)
"""
import json, os, glob, collections
import numpy as np

OFF_ROUTE_M = 5.0


def states(d):
    out = []
    with open(os.path.join(d, "states.jsonl")) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s = json.loads(line)
            if s.get("x") == 0.0 and s.get("y") == 0.0:     # teardown sentinel, not a position
                continue
            out.append(s)
    return out


def audit(d):
    met = json.load(open(os.path.join(d, "metrics.json")))
    route = np.asarray(json.load(open(os.path.join(d, "route.json")))["route_xy"], float)
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    goal = met.get("goal_m") or seg[-1]
    st = states(d)
    if not st:
        return None
    xy = np.array([[s["x"], s["y"]] for s in st])
    dist = np.linalg.norm(xy[:, None, :] - route[None, :, :], axis=2)
    nearest = dist.min(1)
    arc = seg[dist.argmin(1)]

    on = nearest <= OFF_ROUTE_M
    # progress the agent can actually claim: furthest arc length reached while ON the route,
    # and only counting forward movement
    claimed = float(np.maximum.accumulate(np.where(on, arc, 0.0))[-1]) if on.any() else 0.0
    rc_fixed = min(1.0, claimed / max(goal, 1e-6))
    return dict(rc_reported=met.get("route_completion"), rc_fixed=round(rc_fixed, 4),
                ds_reported=met.get("driving_score"),
                ds_fixed=round(rc_fixed * (met.get("infraction_penalty") or 1.0), 4),
                max_off_route_m=round(float(nearest.max()), 1),
                off_route_frac=round(float((~on).mean()), 3),
                ended_off_route=bool(nearest[-1] > OFF_ROUTE_M),
                outcome=met.get("outcome"))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = []
    for agent in sorted(os.listdir(a.runs)):
        for d in sorted(glob.glob(os.path.join(a.runs, agent, "*"))):
            if not os.path.isfile(os.path.join(d, "metrics.json")):
                continue
            r = audit(d)
            if r:
                r.update(agent=agent, episode=os.path.basename(d))
                rows.append(r)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)

    bad = [r for r in rows if r["rc_reported"] - r["rc_fixed"] > 0.05]
    print(f"runs audited: {len(rows)}")
    print(f"runs that END off-route: {sum(r['ended_off_route'] for r in rows)}")
    print(f"runs where the online RC exceeds the claimable RC by >0.05: {len(bad)}\n")
    print(f"{'agent':11s}{'episode':26s}{'RC rep':>8}{'RC fix':>8}{'DS rep':>8}{'DS fix':>8}{'maxoff':>8}")
    for r in sorted(bad, key=lambda r: r["rc_fixed"] - r["rc_reported"]):
        print(f"{r['agent']:11s}{r['episode']:26s}{r['rc_reported']:8.2f}{r['rc_fixed']:8.2f}"
              f"{r['ds_reported']:8.2f}{r['ds_fixed']:8.2f}{r['max_off_route_m']:8.0f}")
    print("\nper-agent mean DS / RC (online -> claimable):")
    per = collections.defaultdict(list)
    for r in rows:
        per[r["agent"]].append(r)
    for ag, rs in per.items():
        print(f"  {ag:11s} n={len(rs):3d}  DS {np.mean([r['ds_reported'] for r in rs]):.3f}"
              f" -> {np.mean([r['ds_fixed'] for r in rs]):.3f}"
              f"   RC {np.mean([r['rc_reported'] for r in rs]):.3f}"
              f" -> {np.mean([r['rc_fixed'] for r in rs]):.3f}")


if __name__ == "__main__":
    main()

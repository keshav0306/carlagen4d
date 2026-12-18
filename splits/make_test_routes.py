"""Generate lb1_split-format ControlLoss routes on Town06 / Town07 (carla_garage ships none for them).

Matches the existing ControlLoss routes in format (start + end waypoint, one ControlLoss trigger on the
route) and in route length: lengths are drawn within the [min, max] of the 16 Town10HD lb1 ControlLoss
routes measured with the same GlobalRoutePlanner (2 m). Trigger placed at the same relative position
along the route as the reference median. Offline (carla.Map from xodr), seeded, deterministic.
  python make_test_routes.py --n 8   -> test_routes/ControlLoss/Town0{6,7}_Scenario1_<k>.xml
"""
import argparse, glob, math, os, random, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import paths
paths.add_src_to_path()
import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner
OD = paths.OPENDRIVE_DIR
HERE = os.path.dirname(os.path.abspath(__file__))
LB1 = os.path.join(HERE, "test_routes", "ControlLoss")  # the 16 Town10HD reference routes


def plan(grp, a, b):
    p = grp.trace_route(a, b)
    xy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in p])
    L = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))) if len(xy) > 1 else 0.0
    return p, L


def ref_stats():
    m = carla.Map("Town10HD", open(f"{OD}/Town10HD.xodr").read()); g = GlobalRoutePlanner(m, 2.0)
    Ls, fr = [], []
    for f in sorted(glob.glob(f"{LB1}/Town10HD_*.xml")):
        s = open(f).read()
        pos = [tuple(map(float, x)) for x in re.findall(r'<position x="([-\d.]+)" y="([-\d.]+)" z="([-\d.]+)"', s)]
        tp = tuple(map(float, re.search(r'<trigger_point x="([-\d.]+)" y="([-\d.]+)"', s).groups()))
        p, L = plan(g, carla.Location(*pos[0]), carla.Location(*pos[-1]))
        xy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in p])
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        k = int(np.argmin(np.linalg.norm(xy - np.array(tp), axis=1)))
        Ls.append(L); fr.append(cum[k] / max(L, 1e-6))
    return np.array(Ls), float(np.median(fr))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Ls, frac = ref_stats()
    lo, hi = float(Ls.min()), float(Ls.max())
    print(f"Town10HD reference: n={len(Ls)} length min/median/max {lo:.0f}/{np.median(Ls):.0f}/{hi:.0f} m, trigger at {frac:.2f} of route")
    out = os.path.join(HERE, "test_routes", "ControlLoss"); os.makedirs(out, exist_ok=True)
    for town in ("Town06", "Town07"):
        m = carla.Map(town, open(f"{OD}/{town}.xodr").read()); g = GlobalRoutePlanner(m, 2.0)
        cand = [w for w in m.generate_waypoints(8.0) if w.lane_type == carla.LaneType.Driving and not w.is_junction]
        rng = random.Random(f"{a.seed}-{town}"); made, tries, used = [], 0, []
        targets = list(np.quantile(Ls, np.linspace(0.05, 0.95, a.n)))      # spread lengths like the reference
        while len(made) < a.n and tries < 20000:
            tries += 1
            s, e = rng.choice(cand), rng.choice(cand)
            if s.transform.location.distance(e.transform.location) < 40: continue
            if any(s.transform.location.distance(u) < 60 for u in used): continue   # spread starts out
            p, L = plan(g, s.transform.location, e.transform.location)
            tgt = targets[len(made)]
            if not (len(p) > 5 and abs(L - tgt) < 0.15 * tgt and lo <= L <= hi): continue
            xy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in p])
            cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            k = int(np.searchsorted(cum, frac * L)); w = p[min(k, len(p) - 1)][0]
            if w.is_junction:                                        # trigger on a straight-ish lane, like lb1
                continue
            t = w.transform
            i = len(made)
            xml = (f'<routes><route id="0" town="{town}">\n      <waypoints>\n'
                   f'         <position x="{s.transform.location.x:.6f}" y="{s.transform.location.y:.6f}" z="0.0" />\n'
                   f'         <position x="{e.transform.location.x:.6f}" y="{e.transform.location.y:.6f}" z="0.0" />\n'
                   f'      </waypoints>\n      <scenarios>\n         <scenario name="ControlLoss_1" type="ControlLoss">\n'
                   f'            <trigger_point x="{t.location.x}" y="{t.location.y}" yaw="{t.rotation.yaw}" z="0.0" />\n'
                   f'         </scenario>\n      </scenarios>\n   </route>\n   </routes>\n')
            open(os.path.join(out, f"{town}_Scenario1_{i}.xml"), "w").write(xml)
            made.append(L); used.append(s.transform.location)
        print(f"{town}: {len(made)} routes, lengths {[round(x) for x in made]} ({tries} tries)")


if __name__ == "__main__":
    main()

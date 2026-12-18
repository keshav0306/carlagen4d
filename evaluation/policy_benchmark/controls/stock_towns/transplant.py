"""Topological transplant of an easy generated scenario onto a stock town junction.

Every agent point is expressed relative to the ego's junction J on the generated map and re-placed at
the same coordinates on a stock junction J':
  arm point      : (arm, lane rank among same-direction driving lanes, travel with/against lane,
                    distance from the junction boundary along the lane, signed lateral offset)
  junction point : (in-lane, out-lane, fraction of the connector arc, signed lateral offset)
  anything else  : (e.g. inside a second junction) path-distance extrapolation from the agent's
                    nearest mapped point along the stock lane continuation.
Arms of J are matched to arms of J' by direction after the rotation that aligns the ego's
approach arm, and must have the same number of driving lanes each way. Validation recomputes the
lane features on the stock map and compares them point by point with the generated map.
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_common import *

STEP = 0.25
D = carla.LaneType.Driving

def ang(a): return (a + math.pi) % (2 * math.pi) - math.pi
def yaw(wp): return math.radians(wp.transform.rotation.yaw)
def right(wp):
    r = wp.transform.get_right_vector(); return r.x, r.y
def slat(wp, x, y):
    rx, ry = right(wp); l = wp.transform.location
    return (x - l.x) * rx + (y - l.y) * ry

def road_lanes(wp):
    """driving lanes of wp's road at this s: {lane_id: wp}"""
    out, seen = {}, set()
    for first in (wp,):
        for mover in ("get_left_lane", "get_right_lane"):
            w, flips = first, 0
            while w is not None and (w.road_id, w.lane_id) not in seen and len(seen) < 40:
                seen.add((w.road_id, w.lane_id))
                if w.lane_type == D and w.road_id == wp.road_id: out[w.lane_id] = w
                nxt = getattr(w, mover)()
                # crossing the centre line flips the lane's own left/right
                if nxt is not None and (nxt.lane_id > 0) != (w.lane_id > 0):
                    mover = "get_right_lane" if mover == "get_left_lane" else "get_left_lane"
                w = nxt
            seen.discard((first.road_id, first.lane_id))
    out[wp.lane_id] = wp
    return out

def lane_rank(wp):
    ls = road_lanes(wp); s = wp.lane_id > 0
    same = [l for l in ls if (l > 0) == s]; opp = [l for l in ls if (l > 0) != s]
    return sorted(same, key=abs).index(wp.lane_id), len(same), len(opp)

def walk(wp, dist, forward):
    """move along the lane; returns wp (stops early at a lane end)."""
    w, d = wp, 0.0
    while d < dist - 1e-6:
        st = min(STEP, dist - d)
        nx = w.next(st) if forward else w.previous(st)
        if not nx: break
        # straightest continuation
        w = min(nx, key=lambda n: abs(ang(yaw(n) - yaw(w)))); d += st
    return w

def junction_arms(J):
    """arm list: {road, angle (pointing AWAY from J), lanes: {(rank, inbound): boundary_wp}}"""
    arms = {}
    for a, b in J.get_waypoints(D):
        for w, inbound in ((a, True), (b, False)):
            o = (w.previous(STEP) if inbound else w.next(STEP))
            o = [x for x in o if not x.is_junction]
            if not o: continue
            o = o[0]
            # boundary point: on the road lane, at the junction edge
            key = o.road_id
            outward = ang(yaw(o) + math.pi) if inbound else yaw(o)
            arm = arms.setdefault(key, {"road": key, "angles": [], "lanes": {}})
            arm["angles"].append(outward)
            r, ns, no = lane_rank(o)
            arm["lanes"][(r, inbound)] = o
            arm["n"] = (ns, no) if inbound else (no, ns)   # (n_inbound, n_outbound)
    for arm in arms.values():
        xs = sum(math.cos(t) for t in arm["angles"]); ys = sum(math.sin(t) for t in arm["angles"])
        arm["angle"] = math.atan2(ys, xs)
    return arms

def arm_coord(m, J, arms, x, y, hdg):
    """arm coordinate of a point, or None if its lane does not reach J within 400 m."""
    wp = m.get_waypoint(carla.Location(x, y, 0), project_to_road=True, lane_type=D)
    if wp is None or wp.is_junction: return None
    with_lane = math.cos(hdg - yaw(wp)) > 0
    lat = slat(wp, x, y)
    for forward in (True, False):        # forward along the lane = lane is inbound to J at that end
        w, d = wp, 0.0
        while d < 400:
            nx = w.next(STEP) if forward else w.previous(STEP)
            if not nx: break
            n = nx[0]
            if n.is_junction:
                if n.get_junction().id == J.id and w.road_id in arms:
                    r, _, _ = lane_rank(w)
                    return {"arm": w.road_id, "rank": r, "inbound": forward, "with": with_lane,
                            "d": d, "lat": lat}
                break
            w = n; d += STEP
    return None

def build_maps(J, arms):
    return {k: v for k, v in arms.items()}

def match_arms(garms, sarms, dyaw):
    """gen arm -> stock arm by direction after rotation dyaw and equal lane counts."""
    mp = {}
    for gk, ga in garms.items():
        best = None
        for sk, sa in sarms.items():
            dd = abs(ang(sa["angle"] - (ga["angle"] + dyaw)))
            if dd < math.radians(30) and sa.get("n") == ga.get("n"):
                if best is None or dd < best[0]: best = (dd, sk)
        if best: mp[gk] = best[1]
    return mp

def place_arm(sarm, c, sm):
    b = sarm["lanes"].get((c["rank"], c["inbound"]))
    if b is None: return None
    # inbound lane: points lie BEFORE the boundary (move backward); outbound: after (move forward)
    w = walk(b, c["d"], forward=not c["inbound"])
    rx, ry = right(w); l = w.transform.location
    return l.x + c["lat"] * rx, l.y + c["lat"] * ry, w

def connector(sm, s_in, s_out):
    """stock connecting lane points from inbound boundary wp s_in to outbound boundary wp s_out."""
    for first in s_in.next(1.0):
        if not first.is_junction: continue
        pts, w = [s_in, first], first
        while w.is_junction and len(pts) < 400:
            nx = w.next(STEP)
            if not nx: break
            w = nx[0]; pts.append(w)
        if (w.road_id, w.lane_id) == (s_out.road_id, s_out.lane_id) or \
           w.transform.location.distance(s_out.transform.location) < 2.0:
            return pts
    return None

def cum(pts):
    s = [0.0]
    for a, b in zip(pts, pts[1:]): s.append(s[-1] + math.hypot(b[0]-a[0], b[1]-a[1]))
    return s

def transplant(ep, town, s_junction_id, s_anchor_arm, write=None):
    gm, sm = gen_map(ep), stock_map(town)
    fg = json.load(open(f"{EPI}/{ep}/foreground.json"))
    agents = fg["agents"]
    ego = next(a for a in agents if a["is_ego"])
    et = [w["waypoint"] for w in ego["trajectory"]]
    Jg = None
    for w in et:
        wp = gm.get_waypoint(carla.Location(w["x"], w["y"], 0), project_to_road=True, lane_type=D)
        if wp.is_junction: Jg = wp.get_junction(); break
    garms = junction_arms(Jg)
    Js = next(j for j in _junctions(sm) if j.id == s_junction_id)
    sarms = junction_arms(Js)
    # ego approach arm on the generated map
    g_in = None
    for i, w in enumerate(et):
        h = _hdg(et, i)
        c = arm_coord(gm, Jg, garms, w["x"], w["y"], h)
        if c and c["inbound"]: g_in = c["arm"]; break
    dyaw = ang(sarms[s_anchor_arm]["angle"] - garms[g_in]["angle"])
    amap = match_arms(garms, sarms, dyaw)
    report = {"town": town, "junction": s_junction_id, "gen_junction": Jg.id,
              "gen_arms": len(garms), "stock_arms": len(sarms), "arm_map": {str(k): v for k, v in amap.items()},
              "dyaw_deg": round(math.degrees(dyaw), 1), "agents": []}
    if g_in not in amap: report["error"] = "approach arm unmatched"; return report, None
    new_agents = []
    for a in agents:
        tr = [w["waypoint"] for w in a.get("trajectory") or []]
        if not tr: new_agents.append(a); continue
        n = len(tr)
        coords = []
        for i, w in enumerate(tr):
            h = _hdg(tr, i)
            wp = gm.get_waypoint(carla.Location(w["x"], w["y"], 0), project_to_road=True, lane_type=D)
            if wp.is_junction and wp.get_junction().id == Jg.id:
                coords.append(("J", slat(wp, w["x"], w["y"])))
            else:
                c = arm_coord(gm, Jg, garms, w["x"], w["y"], h)
                coords.append(("A", c) if c and c["arm"] in amap else ("X", None))
        out = [None] * n
        for i, (k, c) in enumerate(coords):
            if k == "A":
                r = place_arm(sarms[amap[c["arm"]]], c, sm)
                if r: out[i] = (r[0], r[1])
        # junction runs: connector between the matched in/out lanes, by arc fraction
        i = 0
        while i < n:
            if coords[i][0] != "J": i += 1; continue
            j = i
            while j + 1 < n and coords[j + 1][0] == "J": j += 1
            pa = coords[i - 1][1] if i > 0 and coords[i - 1][0] == "A" else None
            pb = coords[j + 1][1] if j + 1 < n and coords[j + 1][0] == "A" else None
            if pa and pb:
                s_in = sarms[amap[pa["arm"]]]["lanes"].get((pa["rank"], True))
                s_out = sarms[amap[pb["arm"]]]["lanes"].get((pb["rank"], False))
                con = connector(sm, s_in, s_out) if s_in and s_out else None
                if con:
                    gpts = [(tr[i-1]["x"], tr[i-1]["y"])] + [(tr[k]["x"], tr[k]["y"]) for k in range(i, j+1)] + [(tr[j+1]["x"], tr[j+1]["y"])]
                    gs = cum(gpts); cpts = [(w.transform.location.x, w.transform.location.y) for w in con]; cs = cum(cpts)
                    for k in range(i, j + 1):
                        f = gs[k - i + 1] / gs[-1]; target = f * cs[-1]
                        q = next(t for t in range(len(cs)) if cs[t] >= target - 1e-9) if target < cs[-1] else len(cs) - 1
                        w = con[q]; rx, ry = right(w); lat = coords[k][1]
                        out[k] = (w.transform.location.x + lat * rx, w.transform.location.y + lat * ry)
            i = j + 1
        # fallback: extrapolate unmapped points along the path from the nearest mapped neighbour
        for i in range(n):
            if out[i] is not None: continue
            src = next((k for k in list(range(i - 1, -1, -1)) if out[k] is not None), None)
            sgn = 1
            if src is None:
                src = next((k for k in range(i + 1, n) if out[k] is not None), None); sgn = -1
            if src is None: continue
            gd = sum(math.hypot(tr[k+1]["x"]-tr[k]["x"], tr[k+1]["y"]-tr[k]["y"]) for k in range(min(i, src), max(i, src)))
            sx, sy = out[src]
            swp = sm.get_waypoint(carla.Location(sx, sy, 0), project_to_road=True, lane_type=D)
            gwp_src = gm.get_waypoint(carla.Location(tr[src]["x"], tr[src]["y"], 0), project_to_road=True, lane_type=D)
            travel_with = math.cos(_hdg(tr, src) - yaw(gwp_src)) > 0
            fwd = (sgn > 0) == travel_with
            w = walk(swp, gd, forward=fwd)
            # lateral offset measured against the SAME lane the walk follows (the source point's lane),
            # walked the same distance on the generated map -- not against the point's own nearest lane,
            # which is a full lane width off when the actor is mid lane-change
            gref = walk(gwp_src, gd, forward=fwd)
            lat = slat(gref, tr[i]["x"], tr[i]["y"])
            rx, ry = right(w); l = w.transform.location
            out[i] = (l.x + lat * rx, l.y + lat * ry)
            coords[i] = ("E", None)
        rec = {"type": a["type"], "is_ego": a["is_ego"], "n": n,
               "kinds": {k: sum(1 for c in coords if c[0] == k) for k in "AJXE"}}
        if any(p is None for p in out):
            rec["unmapped"] = sum(p is None for p in out); report["agents"].append(rec); new_agents.append(None); continue
        # new trajectory with stock z / yaw / road ids
        new_tr = []
        for i, (x, y) in enumerate(out):
            w = dict(a["trajectory"][i]); wp0 = dict(w["waypoint"])
            nx_ = out[min(i + 1, n - 1)]; pv = out[max(i - 1, 0)]
            yy = math.degrees(math.atan2(nx_[1] - pv[1], nx_[0] - pv[0])) if nx_ != pv else wp0["yaw"]
            swp = sm.get_waypoint(carla.Location(x, y, 0), project_to_road=True, lane_type=D)
            wp0.update({"x": round(x, 3), "y": round(y, 3), "z": round(swp.transform.location.z, 3),
                        "yaw": round(yy, 2), "road_id": swp.road_id, "lane_id": swp.lane_id,
                        "section_id": swp.section_id, "is_junction": swp.is_junction})
            w["waypoint"] = wp0; new_tr.append(w)
        na = dict(a); na["trajectory"] = new_tr
        # spawn fields: the GRP edge index of the first point on the stock map
        f0 = new_tr[0]["waypoint"]; swp = sm.get_waypoint(carla.Location(f0["x"], f0["y"], f0["z"]), project_to_road=True, lane_type=D)
        k, L, dd = spawn_index(grp(town, sm), swp.road_id, swp.section_id, swp.lane_id, swp.transform.location)
        na.update({"start_road_id": swp.road_id, "start_lane_id": swp.lane_id, "start_section_id": swp.section_id,
                   "start_distance_along_lane": k})
        na["transplant"] = {"from_episode": ep, "town": town, "junction": s_junction_id}
        # validation: generated vs stock features, point by point
        gl = cum([(t["x"], t["y"]) for t in tr]); sl_ = cum(out)
        agree, total = 0, 0
        for i in range(n):
            gx, gy = tr[i]["x"], tr[i]["y"]
            g = _feat(gm, gx, gy, _hdg(tr, i), ped=_is_ped(a))
            s = _feat(sm, out[i][0], out[i][1], math.atan2(*(lambda p, q: (q[1]-p[1], q[0]-p[0]))(out[max(i-1,0)], out[min(i+1,n-1)])) if n > 1 else 0, ped=_is_ped(a))
            total += 1; agree += (g == s)
        # shape: heading profile on the stock map vs the generated heading + alignment rotation, compared at
        # equal path-length fractions (so a larger stock junction only shifts, it does not count as a bend);
        # lane-change kinks are excluded by smoothing over ~6 m
        def _hprof(pts):
            cs = cum(pts); L = cs[-1] or 1.0; out = []
            for f in [k / 40 for k in range(41)]:
                t = f * L
                a = max(t - 3.0, 0); b = min(t + 3.0, L)
                pa = _at(pts, cs, a); pb = _at(pts, cs, b)
                out.append(math.atan2(pb[1] - pa[1], pb[0] - pa[0]))
            return out
        gp = [(t["x"], t["y"]) for t in tr]
        if gl[-1] > 8 and not _is_ped(a):
            hg = _hprof(gp); hs = _hprof(out)
            dev = [abs(math.degrees(ang(y2 - (y1 + dyaw)))) for y1, y2 in zip(hg, hs)]
            rec["hdg_dev_mean"] = round(sum(dev) / len(dev), 1); rec["hdg_dev_max"] = round(max(dev), 1)
        rec.update({"feature_agreement": round(agree / total, 3), "len_gen": round(gl[-1], 1),
                    "len_stock": round(sl_[-1], 1), "spawn": [swp.road_id, swp.section_id, swp.lane_id, k]})
        report["agents"].append(rec); new_agents.append(na)
    report["score"] = min((r.get("feature_agreement", 0) for r in report["agents"]), default=0)
    if any(x is None for x in new_agents): report["score"] = 0
    fg2 = dict(fg); fg2["agents"] = new_agents
    return report, fg2

def _at(pts, cs, t):
    for k in range(1, len(cs)):
        if cs[k] >= t:
            f = (t - cs[k-1]) / ((cs[k] - cs[k-1]) or 1.0)
            return (pts[k-1][0] + f * (pts[k][0] - pts[k-1][0]), pts[k-1][1] + f * (pts[k][1] - pts[k-1][1]))
    return pts[-1]

def _is_ped(a): return a["type"] == "pedestrian" or "walker" in (a.get("blueprint") or "")

def _feat(m, x, y, h, ped=False):
    loc = carla.Location(x, y, 0)
    if ped:
        wp = m.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Any)
        t = str(wp.lane_type) if wp else "none"
        return ("P", "Driving" if t == "Driving" else "off")
    wp = m.get_waypoint(loc, project_to_road=False, lane_type=D)
    if wp is None: return None
    if wp.is_junction: return ("J",)
    r, ns, no = lane_rank(wp)
    return ("L", r, ns, no, math.cos(h - yaw(wp)) > 0)

def _hdg(tr, i):
    a = tr[max(i - 1, 0)]; b = tr[min(i + 1, len(tr) - 1)]
    if (a["x"], a["y"]) == (b["x"], b["y"]): return math.radians(tr[i]["yaw"])
    return math.atan2(b["y"] - a["y"], b["x"] - a["x"])

_jcache = {}
def _junctions(m):
    if m.name not in _jcache:
        js = {}
        for w in m.generate_waypoints(2.0):
            if w.is_junction:
                j = w.get_junction(); js[j.id] = j
        _jcache[m.name] = list(js.values())
    return _jcache[m.name]

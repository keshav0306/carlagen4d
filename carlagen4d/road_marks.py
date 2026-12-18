"""
road_marks.py — lane-marking paint geometry from a CARLA map, for the Blender composite.

CARLA does not paint road marks on worlds generated from OpenDRIVE, but it parses them: each
waypoint carries ``left_lane_marking`` / ``right_lane_marking`` (type, color, width). This
walks every non-junction driving lane and emits flat quads a few cm above the road surface:

  Solid / Broken (3 m dash, 6 m gap) / SolidSolid / SolidBroken / BrokenSolid / BrokenBroken,
  white or yellow, plus stop bars at stop signs and traffic lights and a dashed bar at yield
  signs (from the map's landmarks).

Output (sidecar ``road_marks``): {"white": [quad, ...], "yellow": [...]} where a quad is
[x1, y1, z1, ..., x4, y4, z4] in CARLA world coordinates, counter-clockwise seen from above.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List

STEP = 1.0            # m between samples along a line
LIFT = 0.03           # m above the road surface
DASH, GAP = 3.0, 6.0
DOUBLE_GAP = 0.12     # m between the two lines of a double mark
STOP_BAR = 0.45       # m, thickness of a stop bar


def _mark_key(m):
    return (str(m.type), str(m.color), round(float(m.width or 0.12), 2))


def _lines(mtype: str) -> List[tuple]:
    """(lateral sign, pattern) per painted line; + is towards the lane's outer side."""
    t = mtype.split(".")[-1]
    return {"Solid": [(0, "solid")], "Broken": [(0, "broken")],
            "SolidSolid": [(-1, "solid"), (1, "solid")], "BrokenBroken": [(-1, "broken"), (1, "broken")],
            "SolidBroken": [(-1, "solid"), (1, "broken")], "BrokenSolid": [(-1, "broken"), (1, "solid")],
            "BottsDots": [(0, "broken")]}.get(t, [])


def _color(mcolor: str) -> str:
    return "yellow" if mcolor.split(".")[-1] == "Yellow" else "white"


def _strip_quads(pts, width, pattern, out):
    """pts: [(x, y, z, nx, ny)] along the line (n = unit lateral); append quads."""
    hw = width / 2.0
    run = 0.0
    for (x0, y0, z0, nx0, ny0), (x1, y1, z1, nx1, ny1) in zip(pts, pts[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-3 or seg > 4 * STEP:            # skip joins across gaps
            run += seg
            continue
        pieces = [(0.0, 1.0)]
        if pattern == "broken":
            pieces = []
            a = 0.0
            while a < 1.0:
                ph = (run + a * seg) % (DASH + GAP)
                if ph < DASH:
                    b = min(1.0, a + (DASH - ph) / seg)
                    pieces.append((a, b))
                else:
                    b = min(1.0, a + (DASH + GAP - ph) / seg)
                a = b if b > a else 1.0
        for a, b in pieces:
            if b - a < 1e-3:
                continue
            xa, ya, za = x0 + (x1 - x0) * a, y0 + (y1 - y0) * a, z0 + (z1 - z0) * a
            xb, yb, zb = x0 + (x1 - x0) * b, y0 + (y1 - y0) * b, z0 + (z1 - z0) * b
            na = (nx0 + (nx1 - nx0) * a, ny0 + (ny1 - ny0) * a)
            nb = (nx0 + (nx1 - nx0) * b, ny0 + (ny1 - ny0) * b)
            q = [xa - na[0] * hw, ya - na[1] * hw, za + LIFT, xb - nb[0] * hw, yb - nb[1] * hw, zb + LIFT,
                 xb + nb[0] * hw, yb + nb[1] * hw, zb + LIFT, xa + na[0] * hw, ya + na[1] * hw, za + LIFT]
            # CARLA is left-handed (y down in a top view): make the winding CCW in Blender's frame
            out.append([round(v, 3) for v in q])
        run += seg


def build_road_marks(cmap) -> Dict[str, List[List[float]]]:
    import carla
    groups = defaultdict(list)
    for wp in cmap.generate_waypoints(STEP):
        if wp.is_junction or wp.lane_type != carla.LaneType.Driving:
            continue
        groups[(wp.road_id, wp.section_id, wp.lane_id)].append(wp)
    out = {"white": [], "yellow": []}
    lane_ids = defaultdict(set)
    for (rid, sid, lid) in groups:
        lane_ids[(rid, sid)].add(lid)
    for (rid, sid, lid), wps in groups.items():
        wps.sort(key=lambda w: w.s if lid < 0 else -w.s)          # driving order
        ids = lane_ids[(rid, sid)]
        # outer edge of every lane; the center line once per road section
        edges = [("right", 1.0)]
        inner_most = lid == -1 or (lid == 1 and -1 not in ids)
        if inner_most:
            edges.append(("left", -1.0))
        for which, sign in edges:
            runs, cur, key = [], [], None
            for w in wps:
                m = w.right_lane_marking if which == "right" else w.left_lane_marking
                k = _mark_key(m) if m is not None else None
                if k != key and cur:
                    runs.append((key, cur))
                    cur = []
                key = k
                r = w.transform.get_right_vector()
                n = math.hypot(r.x, r.y) or 1.0
                nx, ny = r.x / n * sign, r.y / n * sign                # unit vector towards this edge
                off = w.lane_width / 2.0
                loc = w.transform.location
                cur.append((loc.x + nx * off, loc.y + ny * off, loc.z, nx, ny))
            if cur:
                runs.append((key, cur))
            for key, pts in runs:
                if key is None:
                    continue
                mtype, mcolor, width = key
                lines = _lines(mtype)
                if not lines:
                    continue
                width = max(0.10, min(width or 0.12, 0.3))
                for lat, pattern in lines:
                    d = lat * (width / 2.0 + DOUBLE_GAP / 2.0)
                    shifted = [(x + nx * d, y + ny * d, z, nx, ny) for (x, y, z, nx, ny) in pts]
                    _strip_quads(shifted, width, pattern, out[_color(mcolor)])
    _stop_bars(cmap, out)
    return out


def _stop_bars(cmap, out):
    import carla
    for kind, pattern in (("1000001", "solid"), ("206", "solid"), ("205", "broken")):
        for lm in cmap.get_all_landmarks_of_type(kind):
            for val in lm.get_lane_validities():
                lo, hi = sorted((val[0], val[1]), key=abs)
                sign = 1 if hi > 0 else -1
                for lid in range(abs(lo), abs(hi) + 1):
                    wp = cmap.get_waypoint_xodr(lm.road_id, sign * lid, lm.s)
                    if wp is None or wp.lane_type != carla.LaneType.Driving:
                        continue
                    f, r = wp.transform.get_forward_vector(), wp.transform.get_right_vector()
                    loc, hw = wp.transform.location, wp.lane_width / 2.0
                    # a bar across the lane, drawn as a "line" running along the lateral axis
                    fn = math.hypot(f.x, f.y) or 1.0
                    pts = [(loc.x + r.x * t, loc.y + r.y * t, loc.z, f.x / fn, f.y / fn) for t in (-hw, hw)]
                    if pattern == "broken":
                        n = 6
                        for k in range(n):
                            if k % 2 == 0:
                                a, b = -hw + 2 * hw * k / n, -hw + 2 * hw * (k + 1) / n
                                seg = [(loc.x + r.x * t, loc.y + r.y * t, loc.z, f.x / fn, f.y / fn) for t in (a, b)]
                                _strip_quads(seg, STOP_BAR, "solid", out["white"])
                    else:
                        _strip_quads(pts, STOP_BAR, "solid", out["white"])

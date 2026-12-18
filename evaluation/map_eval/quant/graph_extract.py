#!/usr/bin/env python3
"""Extract the common Tier-A lane-graph abstraction from each method's native
output. xodr methods need the CARLA Python API (client-side parsing only).

Common graph dict (returned by extract()):
  {
    "ok": True,
    "nodes": [ {"nid": int, "pts": [[x,y],...], "length": float,
                "in_junction": bool_or_None}, ... ],
    "edges": [ [nid_a, nid_b], ... ]     # directed successor relation
    "extent": (xmin, xmax, ymin, ymax),  # method's own true generation extent
    "z_range": (zmin, zmax) or None,     # None if the format carries no elevation
    "n_junction_like": int or None,      # count of distinct >=3-way meeting points (xodr only, from OpenDRIVE junction ids)
    "note": str or None,
  }
  or {"ok": False, "reason": str}

Node/edge definitions per source format (stated precisely so this is
reimplementable):

- xodr (Ours / ML-SceGen / OmniTester): parsed via carla.Map(name, xodr_content)
  (client-side, no server). One node per distinct DRIVING lane segment
  (road_id, section_id, lane_id), built from carla.Map.generate_waypoints(step)
  grouped by that key and ordered by s. Edges: carla.Map.get_topology() returns
  pairs of waypoints (entry of one lane segment, entry of the next); each pair
  is mapped to its owning node key and added as a directed edge. z_range is the
  min/max world-Z over all sampled waypoints. n_junction_like = number of
  distinct OpenDRIVE junction ids referenced by any sampled waypoint
  (wp.get_junction().id for wp.is_junction lanes).
- ScenarioControl: one node per lane object with type=="lane" (id = its own
  "id" field), pts = its 20-pt centerline (2-D only, z_range = None). Edges
  from its own explicit "successors" field (index -> successor lane id),
  restricted to ids that exist in this scene (a few successor ids reference
  agents/signals and are dropped).
- LCTGen: one node per polyline with kind=="lane_center" (no explicit
  successor/predecessor field in this format). Edges are INFERRED: for every
  ordered pair of distinct polylines (i, j), add a directed edge i->j iff the
  endpoint of i is within EPS=1.0 m of the start point of j. This is a stated
  heuristic (LCTGen's native scene.json carries no adjacency), documented here
  rather than silently presented as ground truth.
"""
import math
import os

import numpy as np

import lib

EPS_LCTGEN_ADJ = 1.0  # metres, endpoint-proximity threshold for inferred LCTGen adjacency


def _xodr_extract(xodr_path, step=2.0):
    carla = lib._get_carla()
    xodr = open(xodr_path).read()
    m = carla.Map("m", xodr)
    wps = m.generate_waypoints(step)
    groups = {}
    for wp in wps:
        key = (wp.road_id, wp.section_id, wp.lane_id)
        groups.setdefault(key, []).append(wp)
    if not groups:
        return {"ok": False, "reason": "no driving waypoints"}
    key_to_nid = {k: i for i, k in enumerate(groups.keys())}
    nodes = []
    xs, ys, zs = [], [], []
    junction_ids = set()
    n_degenerate = 0
    for key, pts in groups.items():
        pts.sort(key=lambda w: w.s)
        poly = []
        length = 0.0
        in_junction = pts[0].is_junction
        had_nonfinite = False
        for k, wp in enumerate(pts):
            loc = wp.transform.location
            if not (math.isfinite(loc.x) and math.isfinite(loc.y)):
                had_nonfinite = True
                continue  # drop this sample point; keep the finite prefix/suffix as a shorter polyline
            poly.append([loc.x, loc.y])
            xs.append(loc.x); ys.append(loc.y); zs.append(loc.z)
            if len(poly) > 1:
                px, py = poly[-2]
                length += math.hypot(loc.x - px, loc.y - py)
            if wp.is_junction:
                try:
                    junction_ids.add(wp.get_junction().id)
                except Exception:
                    pass
        if had_nonfinite:
            n_degenerate += 1
        if len(poly) < 2:
            continue  # nothing usable left after dropping non-finite samples
        nodes.append({"nid": key_to_nid[key], "pts": poly, "length": length, "in_junction": in_junction})
    # edges via get_topology(): pairs of waypoints (entry-of-A, entry-of-B) meaning A->B connects
    edges = set()
    topo = m.get_topology()
    for wp_a, wp_b in topo:
        ka = (wp_a.road_id, wp_a.section_id, wp_a.lane_id)
        kb = (wp_b.road_id, wp_b.section_id, wp_b.lane_id)
        if ka in key_to_nid and kb in key_to_nid and ka != kb:
            edges.add((key_to_nid[ka], key_to_nid[kb]))
    if not xs:
        return {"ok": False, "reason": "all sampled waypoints were non-finite (degenerate xodr geometry)"}
    extent = (min(xs), max(xs), min(ys), max(ys))
    z_range = (min(zs), max(zs))
    return {
        "ok": True,
        "nodes": nodes,
        "edges": [list(e) for e in edges],
        "extent": extent,
        "z_range": z_range,
        "n_junction_like": len(junction_ids),
        "n_degenerate_nodes": n_degenerate,
        "note": (f"{n_degenerate} lane node(s) had non-finite (NaN/inf) waypoint coordinates from CARLA's "
                 "generate_waypoints() and were truncated -- a genuine degenerate-geometry defect in the "
                 "source xodr, not a parsing bug here") if n_degenerate else None,
    }


def _scenariocontrol_extract(json_path):
    import json as _json
    d = _json.load(open(json_path))
    lanes = [ln for ln in d.get("lanes", []) if ln.get("type") == "lane"]
    if not lanes:
        return {"ok": False, "reason": "no lane-type entries"}
    ids = {ln["id"] for ln in lanes}
    nodes = []
    for ln in lanes:
        pts = [[p[0], p[1]] for p in ln["points"]]
        length = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        nodes.append({"nid": ln["id"], "pts": pts, "length": length, "in_junction": None})
    edges = []
    for ln in lanes:
        for succ in ln.get("successors", []):
            if succ in ids:
                edges.append([ln["id"], succ])
    half = d.get("fov_m", 64.0) / 2.0
    return {
        "ok": True,
        "nodes": nodes,
        "edges": edges,
        "extent": (-half, half, -half, half),
        "z_range": None,
        "n_junction_like": None,
        "note": "centerline-only, no lane width, no elevation; fixed 64x64 m ego-tile",
    }


def _lctgen_extract(json_path):
    import json as _json
    d = _json.load(open(json_path))
    polys = [pl for pl in d.get("polylines", []) if pl.get("kind") == "lane_center"]
    if not polys:
        return {"ok": False, "reason": "no lane_center polylines"}
    nodes = []
    for i, pl in enumerate(polys):
        pts = [[p[0], p[1]] for p in pl["points"]]
        length = sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1))
        nodes.append({"nid": i, "pts": pts, "length": length, "in_junction": None})
    starts = np.array([n["pts"][0] for n in nodes])
    ends = np.array([n["pts"][-1] for n in nodes])
    edges = []
    for i, e in enumerate(ends):
        d2 = np.hypot(starts[:, 0] - e[0], starts[:, 1] - e[1])
        for j in np.where(d2 < EPS_LCTGEN_ADJ)[0]:
            if j != i:
                edges.append([i, int(j)])
    xs = np.concatenate([np.array(n["pts"])[:, 0] for n in nodes])
    ys = np.concatenate([np.array(n["pts"])[:, 1] for n in nodes])
    return {
        "ok": True,
        "nodes": nodes,
        "edges": edges,
        "extent": (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())),
        "z_range": None,
        "n_junction_like": None,
        "note": "centerline-only, no lane width, no elevation; adjacency INFERRED by endpoint "
                f"proximity <{EPS_LCTGEN_ADJ} m (no native adjacency field); retrieved from a fixed "
                "30-template Waymo library",
    }


def cluster_junctions(graph, radius=6.0, angle_bin_deg=25.0):
    """Format-agnostic branch-point clustering, used as a common 'how many
    ARMS meet at each junction-like point' proxy across all five methods
    (xodr topology-graph nodes for the 3 .xodr methods; raw lane/polyline
    nodes for ScenarioControl and LCTGen -- same algorithm, no format-
    specific logic).

    Method:
      1. Collect every node polyline's two endpoints (start, end) as
         labelled points. Union-find merge any two endpoints within
         `radius` metres of each other into one spatial cluster (this
         absorbs the fact that a real junction is usually represented by
         several near-coincident lane endpoints, one per lane, not one).
      2. For each cluster, for every node that touches it via one of its
         endpoints, compute the BEARING (angle, degrees) from the cluster
         centroid to that node's FAR point (its opposite endpoint) --
         i.e. the direction the lane leaves the junction in. This is what
         turns "8 lane segments touching this point" (a junction with 2
         lanes/arm in each of 4 directions) into "4 arms": lanes leaving
         in the same rough direction are the same physical road arm, not
         separate ways.
      3. Circularly cluster those bearings: sort them, and merge any two
         whose angular gap is < angle_bin_deg into the same arm group
         (wrap-around at 360 handled). arm_count for the cluster = number
         of resulting groups. A cluster with arm_count >= 3 is counted as
         a junction-like point (an ordinary road-to-road joint has
         arm_count 2, a dead end has arm_count 1).
    Returns (n_junction_like_clusters, list of per-cluster arm_counts).
    """
    nodes = graph["nodes"]
    pts, far_pts, owner = [], [], []
    for n in nodes:
        p = n["pts"]
        if len(p) < 2:
            continue
        pts.append(p[0]); far_pts.append(p[-1]); owner.append(n["nid"])
        pts.append(p[-1]); far_pts.append(p[0]); owner.append(n["nid"])
    if not pts:
        return 0, []
    pts = np.asarray(pts, dtype=np.float64)
    far_pts = np.asarray(far_pts, dtype=np.float64)
    parent = list(range(len(pts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(len(pts)):
        d = np.hypot(pts[:, 0] - pts[i, 0], pts[:, 1] - pts[i, 1])
        for j in np.where(d < radius)[0]:
            if j != i:
                union(i, j)

    clusters = {}
    for i in range(len(pts)):
        r = find(i)
        clusters.setdefault(r, []).append(i)

    arm_counts = []
    for idxs in clusters.values():
        idxs = list(idxs)
        cx = pts[idxs, 0].mean(); cy = pts[idxs, 1].mean()
        seen_nodes = set()
        bearings = []
        for i in idxs:
            nid = owner[i]
            if nid in seen_nodes:
                continue
            seen_nodes.add(nid)
            fx, fy = far_pts[i]
            ang = math.degrees(math.atan2(fy - cy, fx - cx)) % 360
            bearings.append(ang)
        bearings.sort()
        if not bearings:
            arm_counts.append(0)
            continue
        groups = 1
        for k in range(1, len(bearings)):
            if bearings[k] - bearings[k - 1] >= angle_bin_deg:
                groups += 1
        # wrap-around: if first and last are within the bin too, they're the same group
        if len(bearings) > 1 and (360 - bearings[-1] + bearings[0]) < angle_bin_deg:
            groups -= 1
        arm_counts.append(max(groups, 1))

    n_junction_like = sum(1 for c in arm_counts if c >= 3)
    return n_junction_like, arm_counts


def has_cycle(graph):
    """True if the directed successor graph contains a cycle among >=3
    distinct nodes (a loose proxy for 'roundabout / closed loop present'),
    format-agnostic. Uses networkx on the (nid, nid) edge list already
    produced by every extract() backend."""
    import networkx as nx
    G = nx.DiGraph()
    G.add_nodes_from(n["nid"] for n in graph["nodes"])
    G.add_edges_from(tuple(e) for e in graph["edges"] if e[0] != e[1])
    try:
        cyc = nx.find_cycle(G)
        return len(cyc) >= 3
    except nx.NetworkXNoCycle:
        return False


def extract(method, map_id, source):
    art, err = lib.artifact_path(method, map_id, source)
    ok, reason = lib.generation_ok(method, map_id, source)
    if not ok:
        return {"ok": False, "reason": reason}
    try:
        if method in ("Ours", "ML-SceGen", "OmniTester"):
            return _xodr_extract(art)
        if method == "ScenarioControl":
            return _scenariocontrol_extract(art)
        if method == "LCTGen":
            return _lctgen_extract(art)
    except Exception as e:
        return {"ok": False, "reason": f"parse exception: {type(e).__name__}: {e}"}
    return {"ok": False, "reason": "unknown method"}

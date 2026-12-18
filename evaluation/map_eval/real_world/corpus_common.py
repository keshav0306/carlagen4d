#!/usr/bin/env python3
"""Shared graph/tiling/descriptor/fingerprint utilities for the real-world comparison.

Reuses (does not reimplement): quant/lib.py's carla.Map() xodr loader and
rasterize() occupancy fingerprint, quant/graph_extract.py's junction
clustering (cluster_junctions) and cycle detector (has_cycle). See the README.

Anything that parses .xodr needs the CARLA Python API (client-side only).
No CARLA server, no GPU, ever.

Corpus locations (environment variables):
  CARLA_TOWNS_XODR  directory of stock-town .xodr files (default: CARLA's OpenDrive map dir)
  NUPLAN_DIR        directory of nuPlan map patches (*.gz, gzip-pickled dicts with
                    lines/states and lines/mask, as produced by the ScenarioDreamer/SLEDGE
                    nuPlan preprocessing)
  LCTGEN_DIR        LCTGen checkout (its data/demo/waymo retrieval library is read)

TILING RULE (applies uniformly to every corpus so that extent cannot do the
work of "diversity"):
  Every corpus is cut into non-overlapping PATCH_SIZE_M x PATCH_SIZE_M
  windows over its own node bounding box, grid-aligned at (xmin, ymin), same
  soft-centroid-assignment rule as the original tiling.py. PATCH_SIZE_M=200
  (matched to nuPlan's measured extent: median 199.5 m, p10 182 m, p90
  199.8 m -- see README). A patch is kept iff it has >=6 lane nodes and
  >=100 m of total lane length (thresholds scaled down from the 350m-tile
  thresholds (6 nodes / 150 m) in proportion to patch area, (200/350)^2 =
  0.327 -> 150*0.327 ~= 49; we use a slightly more conservative 100 m to
  avoid keeping degenerate slivers).
  We measured extent for every corpus before deciding what needs tiling
  (measured before tiling): nuPlan is
  ALREADY a single ~200 m window per sample (median max(dx,dy) ~197-200 m
  measured on a 3000-file subsample) and is used as one patch per file, not
  re-tiled. Waymo/LCTGen scenes are NOT already ~200 m (measured median
  ~311 m, range 200-739 m over all 30 retrieval-library files) so they go
  through the same tile_graph() as CARLA and Ours -- this was an empirical
  check, not an assumption.
"""
import glob
import json
import math
import os
import sys

import numpy as np

QUANT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "quant")
sys.path.insert(0, QUANT_DIR)
import lib as qlib  # noqa: E402
import graph_extract as ge  # noqa: E402

PATCH_SIZE_M = 200.0
MIN_NODES = 6
MIN_LENGTH_M = 100.0

FEATURE_NAMES = [
    "log_n_nodes",
    "n_junction_like",
    "junction_density_km2",
    "mean_arm_count",
    "max_arm_count",
    "cycle_present",
    "curvature_mean",
    "curvature_p90",
    "elev_range_m",          # excluded from nuPlan comparisons -- see README
    "road_density_kmkm2",
    "edge_node_ratio",
    "extent_m",
]
ELEV_IDX = FEATURE_NAMES.index("elev_range_m")


# --------------------------------------------------------------- graph utils

def tile_graph(graph, patch_size=PATCH_SIZE_M, min_nodes=MIN_NODES,
                min_length=MIN_LENGTH_M, z_by_nid=None):
    """Same soft-centroid-assignment tiling as the superseded
    diversity_fig/tiling.py, parameterised to PATCH_SIZE_M=200 here."""
    nodes = [n for n in graph["nodes"] if len(n["pts"]) >= 2]
    if not nodes:
        return []
    xmin, xmax, ymin, ymax = graph["extent"]
    nx = max(int(math.ceil((xmax - xmin) / patch_size)), 1)
    ny = max(int(math.ceil((ymax - ymin) / patch_size)), 1)

    def cell_of(n):
        pts = np.asarray(n["pts"])
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        ix = min(int((cx - xmin) // patch_size), nx - 1)
        iy = min(int((cy - ymin) // patch_size), ny - 1)
        return ix, iy

    cells = {}
    node_by_nid = {}
    for n in nodes:
        c = cell_of(n)
        cells.setdefault(c, []).append(n["nid"])
        node_by_nid[n["nid"]] = n

    edge_set = set(tuple(e) for e in graph.get("edges", []))
    patches = []
    for (ix, iy), nids in cells.items():
        nid_set = set(nids)
        sub_nodes = [node_by_nid[nid] for nid in nids]
        total_len = sum(n.get("length", 0.0) for n in sub_nodes)
        if len(sub_nodes) < min_nodes or total_len < min_length:
            continue
        sub_edges = [list(e) for e in edge_set if e[0] in nid_set and e[1] in nid_set]
        xs = np.concatenate([np.asarray(n["pts"])[:, 0] for n in sub_nodes])
        ys = np.concatenate([np.asarray(n["pts"])[:, 1] for n in sub_nodes])
        z_range = None
        if z_by_nid:
            zmins = [z_by_nid[n["nid"]][0] for n in sub_nodes if n["nid"] in z_by_nid]
            zmaxs = [z_by_nid[n["nid"]][1] for n in sub_nodes if n["nid"] in z_by_nid]
            if zmins:
                z_range = (min(zmins), max(zmaxs))
        patches.append({
            "ok": True, "nodes": sub_nodes, "edges": sub_edges,
            "extent": (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())),
            "z_range": z_range,
            "note": f"tile ({ix},{iy}) of a {nx}x{ny} grid, patch_size={patch_size}m",
        })
    return patches


def _node_curvatures(pts):
    out = []
    p = np.asarray(pts, dtype=np.float64)
    if len(p) < 3:
        return out
    for i in range(1, len(p) - 1):
        v1 = p[i] - p[i - 1]
        v2 = p[i + 1] - p[i]
        n1, n2 = np.hypot(*v1), np.hypot(*v2)
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cosang = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        ang = math.acos(cosang)
        seg_len = 0.5 * (n1 + n2)
        out.append(ang / max(seg_len, 1e-6))
    return out


def descriptor_from_graph(graph):
    """Same 12-feature descriptor as diversity_fig/descriptors.py (justified
    unchanged in README: it already separates lane-count/topology/curvature/
    elevation/density/extent axes; changing it would re-open exactly the
    scaling-sensitivity problem this replacement is fixing elsewhere)."""
    nodes = [n for n in graph["nodes"] if len(n["pts"]) >= 2]
    if len(nodes) < 2:
        return None
    xmin, xmax, ymin, ymax = graph["extent"]
    extent_m = max(xmax - xmin, ymax - ymin)
    area_km2 = max((xmax - xmin) * (ymax - ymin), 1.0) / 1e6

    n_junction_like, arm_counts = ge.cluster_junctions(graph)
    junction_arms = [a for a in arm_counts if a >= 3]
    mean_arm = float(np.mean(junction_arms)) if junction_arms else 0.0
    max_arm = float(np.max(junction_arms)) if junction_arms else 0.0

    try:
        cyc = ge.has_cycle(graph)
    except Exception:
        cyc = False

    curvs, total_len = [], 0.0
    for n in nodes:
        curvs.extend(_node_curvatures(n["pts"]))
        total_len += n.get("length", 0.0)
    curv_mean = float(np.mean(curvs)) if curvs else 0.0
    curv_p90 = float(np.percentile(curvs, 90)) if curvs else 0.0

    z_range = graph.get("z_range")
    elev_range = float(z_range[1] - z_range[0]) if z_range else 0.0

    n_edges = len(graph.get("edges", []))
    edge_node_ratio = n_edges / max(len(nodes), 1)
    road_density = (total_len / 1000.0) / area_km2

    fv = np.array([
        math.log1p(len(nodes)), float(n_junction_like), n_junction_like / area_km2,
        mean_arm, max_arm, 1.0 if cyc else 0.0, curv_mean, curv_p90,
        elev_range, road_density, edge_node_ratio, extent_m,
    ], dtype=np.float64)
    extra = {"n_nodes": len(nodes), "n_edges": n_edges, "n_junction_like": n_junction_like,
             "extent_m": extent_m, "area_km2": area_km2, "elev_range_m": elev_range,
             "cycle_present": bool(cyc)}
    return fv, extra


def fingerprint_from_graph(graph, grid=40):
    pts_list = [n["pts"] for n in graph["nodes"] if len(n["pts"]) >= 2]
    if not pts_list:
        return None
    return qlib.rasterize(pts_list, grid=grid)


# ----------------------------------------------------------- xodr / CARLA IO

def xodr_extract_with_z(xodr_path, step=2.0):
    carla = qlib._get_carla()
    xodr = open(xodr_path).read()
    m = carla.Map("m", xodr)
    wps = m.generate_waypoints(step)
    groups = {}
    for wp in wps:
        key = (wp.road_id, wp.section_id, wp.lane_id)
        groups.setdefault(key, []).append(wp)
    if not groups:
        return {"ok": False, "reason": "no driving waypoints"}, None
    key_to_nid = {k: i for i, k in enumerate(groups.keys())}
    nodes, z_by_nid = [], {}
    xs, ys, zs = [], [], []
    for key, pts in groups.items():
        pts.sort(key=lambda w: w.s)
        poly, node_zs, length = [], [], 0.0
        for wp in pts:
            loc = wp.transform.location
            if not (math.isfinite(loc.x) and math.isfinite(loc.y) and math.isfinite(loc.z)):
                continue
            poly.append([loc.x, loc.y]); node_zs.append(loc.z)
            xs.append(loc.x); ys.append(loc.y); zs.append(loc.z)
            if len(poly) > 1:
                px, py = poly[-2]
                length += math.hypot(loc.x - px, loc.y - py)
        if len(poly) < 2:
            continue
        nid = key_to_nid[key]
        nodes.append({"nid": nid, "pts": poly, "length": length})
        z_by_nid[nid] = (min(node_zs), max(node_zs))
    edges = set()
    for wp_a, wp_b in m.get_topology():
        ka = (wp_a.road_id, wp_a.section_id, wp_a.lane_id)
        kb = (wp_b.road_id, wp_b.section_id, wp_b.lane_id)
        if ka in key_to_nid and kb in key_to_nid and ka != kb:
            edges.add((key_to_nid[ka], key_to_nid[kb]))
    if not xs:
        return {"ok": False, "reason": "all sampled waypoints non-finite"}, None
    graph = {"ok": True, "nodes": nodes, "edges": [list(e) for e in edges],
             "extent": (min(xs), max(xs), min(ys), max(ys)), "z_range": (min(zs), max(zs))}
    return graph, z_by_nid


def list_carla_town_files():
    d = os.environ.get("CARLA_TOWNS_XODR", qlib.PS.paths.OPENDRIVE_DIR)
    return sorted(glob.glob(os.path.join(d, "*.xodr")))


def ours_xodr_path(map_id, source):
    row = qlib.MANIFEST.get(("Ours", map_id, source)) or {}
    return row.get("native_path")


# ---------------------------------------------------------------- nuPlan IO

NUPLAN_DIR = os.environ.get("NUPLAN_DIR", os.path.join(qlib.PS.paths.DATA, "nuplan_patches"))


def nuplan_graph_from_dict(d):
    """d: gzip-pickled dict with d['lines']['states'] (n_lanes,n_pts,3) xyz
    and d['lines']['mask'] (n_lanes,n_pts) validity. One node per valid lane
    row; edges inferred from d['G']['states'] adjacency matrix when nonzero
    (else left empty -- G was empty in every file we sampled).
    z_range is DROPPED (elev_range_m forced to 0 and excluded from the
    feature vector at comparison time) because nuPlan's z here is a fixed
    ~6.3 m normalisation window, not real grade."""
    import numpy as _np
    states = _np.asarray(d["lines"]["states"], dtype=_np.float64)
    mask = _np.asarray(d["lines"]["mask"]).astype(bool)
    n_lanes = states.shape[0]
    nodes = []
    xs, ys = [], []
    for i in range(n_lanes):
        pts = states[i][mask[i]]
        if len(pts) < 2:
            continue
        poly = pts[:, :2].tolist()
        length = float(_np.sum(_np.hypot(_np.diff(pts[:, 0]), _np.diff(pts[:, 1]))))
        nodes.append({"nid": i, "pts": poly, "length": length})
        xs.extend(pts[:, 0].tolist()); ys.extend(pts[:, 1].tolist())
    if not nodes:
        return {"ok": False, "reason": "no valid lane rows"}
    edges = []
    G = _np.asarray(d.get("G", {}).get("states", []))
    valid_nids = {n["nid"] for n in nodes}
    if G.ndim == 2 and G.shape[0] == n_lanes:
        ii, jj = _np.nonzero(G)
        for a, b in zip(ii.tolist(), jj.tolist()):
            if a != b and a in valid_nids and b in valid_nids:
                edges.append([a, b])
    return {"ok": True, "nodes": nodes, "edges": edges,
            "extent": (min(xs), max(xs), min(ys), max(ys)), "z_range": None}


def list_nuplan_files():
    return sorted(glob.glob(os.path.join(NUPLAN_DIR, "*.gz")))


# --------------------------------------------------------- Waymo/LCTGen IO

LCTGEN_DIR = os.environ.get("LCTGEN_DIR", os.path.join(qlib.PS.paths.REPO, "baselines", "lctgen", "upstream"))
LCTGEN_PKL_DIR = os.path.join(LCTGEN_DIR, "data", "demo", "waymo")

# Waymo Open Dataset map-feature type codes actually observed in this pkl
# (col index 2 of the 'lane' array): 1=LANE_FREEWAY, 2=LANE_SURFACE_STREET
# are drivable-lane centerline points; everything else (road lines, road
# edges, stop signs, crosswalks, speed bumps) is a non-lane map feature and
# is excluded here, same "driving lane only" filter graph_extract.py applies
# to every other format via kind=="lane_center".
LCTGEN_LANE_TYPES = {1, 2}


def _ensure_lctgen_importable():
    if LCTGEN_DIR not in sys.path:
        sys.path.insert(0, LCTGEN_DIR)
    import trafficgen.utils.typedef as typedef  # noqa: F401
    main_mod = sys.modules["__main__"]
    if not hasattr(main_mod, "RoadLineType"):
        main_mod.RoadLineType = typedef.RoadLineType
    if not hasattr(main_mod, "RoadEdgeType"):
        main_mod.RoadEdgeType = typedef.RoadEdgeType


def list_lctgen_pkls():
    return sorted(glob.glob(os.path.join(LCTGEN_PKL_DIR, "*.pkl")))


def lctgen_graph_from_pkl(path):
    """Raw Waymo lane array -> common graph dict. One node per distinct
    lane id (col 3) restricted to LCTGEN_LANE_TYPES; edges from
    center_info[lane_id]['exit'] (native successor field) when present,
    else (no fallback needed here -- exit populated for all ids we saw)."""
    _ensure_lctgen_importable()
    import pickle
    import numpy as _np
    with open(path, "rb") as f:
        d = pickle.load(f)
    lane = _np.asarray(d["lane"], dtype=_np.float64)
    if lane.ndim != 2 or lane.shape[1] < 4:
        return {"ok": False, "reason": "unexpected lane array shape"}
    keep = _np.isin(lane[:, 2], list(LCTGEN_LANE_TYPES))
    lane = lane[keep]
    if len(lane) == 0:
        return {"ok": False, "reason": "no LANE_FREEWAY/LANE_SURFACE_STREET points"}
    ids = lane[:, 3].astype(int)
    uniq_ids = sorted(set(ids.tolist()))
    nodes = []
    xs, ys = [], []
    for lid in uniq_ids:
        pts = lane[ids == lid][:, :2]
        if len(pts) < 2:
            continue
        length = float(_np.sum(_np.hypot(_np.diff(pts[:, 0]), _np.diff(pts[:, 1]))))
        nodes.append({"nid": lid, "pts": pts.tolist(), "length": length})
        xs.extend(pts[:, 0].tolist()); ys.extend(pts[:, 1].tolist())
    if not nodes:
        return {"ok": False, "reason": "all lane-id groups too short"}
    valid_nids = {n["nid"] for n in nodes}
    edges = []
    center_info = d.get("center_info", {})
    for lid, info in center_info.items():
        if lid not in valid_nids:
            continue
        for succ in info.get("exit", []):
            if succ in valid_nids:
                edges.append([lid, succ])
    return {"ok": True, "nodes": nodes, "edges": edges,
            "extent": (min(xs), max(xs), min(ys), max(ys)), "z_range": None}


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)

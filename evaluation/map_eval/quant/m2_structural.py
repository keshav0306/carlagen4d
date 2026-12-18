#!/usr/bin/env python3
"""Metric 2 -- Structural validity (Tier A, all 5 methods).

Adopted protocol: ScenarioControl's own sc_metrics.py::structural_validity()
checks bidirectional links, no dangling links, non-degenerate geometry, and
G0/G1 continuity at links -- but it operates on ScenarioControl's own
road_points/lane_conn arrays, which the other 4 methods do not have. We
reimplement the SAME CATEGORY of checks (connectivity / dangling / duplicate
or self-intersecting geometry) on the common lane-graph
abstraction (graph_extract.extract) so the checks are uniform across all 5
methods. ML-SceGen's own paper (Sec. III) similarly "verifies the validity
of the final parameters" before emitting -- i.e. every baseline treats this
category as a prerequisite gate, matching the framing here.

Precise definitions (all computed per successfully-generated sample):
  - connected_component_coverage: build an UNDIRECTED graph over lane nodes
    using the (possibly directed) edges from graph_extract; coverage =
    |largest connected component| / |all nodes|. 1.0 = single connected
    network; lower values mean the generator produced disconnected islands
    of road.
  - orphan_rate: fraction of nodes with total degree 0 (neither a successor
    nor a predecessor edge to any other node) -- "dangling lane" in the
    strict sense of "touches nothing else in the network". Computed only
    for graphs with >1 node (a single-node graph has no possible edges and
    is not counted as orphaned).
  - self_intersect_rate: fraction of node polylines that are geometrically
    self-intersecting (shapely LineString(pts).is_simple == False) -- a
    lane whose own centerline crosses itself, always a geometry defect.
  - duplicate_pair_rate: fraction of (node) pairs within the SAME sample
    whose centerlines are near-identical -- resample both to 20 points by
    arclength, mean pointwise distance < DUP_EPS=0.5 m, AND both polylines
    span > 5 m (to avoid false positives on tiny stub segments). Reported
    as (#duplicate pairs) / (#nodes) since pair-count doesn't have a
    natural [0,1] denominator; a well-formed network should have ~0.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
import graph_extract as ge

DUP_EPS = 0.5
DUP_MIN_LEN = 5.0


def _resample(pts, n=20):
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return np.repeat(pts, n, axis=0) if len(pts) else np.zeros((n, 2))
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    if total < 1e-6:
        return np.repeat(pts[:1], n, axis=0)
    targets = np.linspace(0, total, n)
    out = np.zeros((n, 2))
    for k, t in enumerate(targets):
        i = np.searchsorted(cum, t) - 1
        i = max(0, min(i, len(pts) - 2))
        seg_len = cum[i + 1] - cum[i]
        frac = (t - cum[i]) / seg_len if seg_len > 1e-9 else 0.0
        out[k] = pts[i] * (1 - frac) + pts[i + 1] * frac
    return out


def analyze(graph):
    nodes = graph["nodes"]
    n = len(nodes)
    if n == 0:
        return None
    id_list = [nd["nid"] for nd in nodes]
    idx = {nid: i for i, nid in enumerate(id_list)}
    adj = [set() for _ in range(n)]
    for a, b in graph["edges"]:
        if a in idx and b in idx:
            adj[idx[a]].add(idx[b])
            adj[idx[b]].add(idx[a])

    # connected components (undirected, BFS)
    visited = [False] * n
    comp_sizes = []
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]; visited[start] = True; size = 0
        while stack:
            u = stack.pop(); size += 1
            for w in adj[u]:
                if not visited[w]:
                    visited[w] = True
                    stack.append(w)
        comp_sizes.append(size)
    coverage = max(comp_sizes) / n if comp_sizes else None

    orphan = sum(1 for i in range(n) if len(adj[i]) == 0)
    orphan_rate = orphan / n if n > 1 else 0.0

    try:
        from shapely.geometry import LineString
        self_x = 0
        for nd in nodes:
            if len(nd["pts"]) >= 3:
                try:
                    if not LineString(nd["pts"]).is_simple:
                        self_x += 1
                except Exception:
                    pass
        self_intersect_rate = self_x / n
    except Exception:
        self_intersect_rate = None

    lengths = [nd.get("length", 0.0) for nd in nodes]
    resampled = [_resample(nd["pts"]) for i, nd in enumerate(nodes) if lengths[i] > DUP_MIN_LEN]
    dup_pairs = 0
    for i in range(len(resampled)):
        for j in range(i + 1, len(resampled)):
            d = np.mean(np.linalg.norm(resampled[i] - resampled[j], axis=1))
            if d < DUP_EPS:
                dup_pairs += 1
    dup_pair_rate = dup_pairs / n

    return {
        "n_nodes": n,
        "connected_component_coverage": coverage,
        "orphan_rate": orphan_rate,
        "self_intersect_rate": self_intersect_rate,
        "duplicate_pair_count": dup_pairs,
        "duplicate_pair_rate": dup_pair_rate,
        "n_degenerate_nodes": graph.get("n_degenerate_nodes", 0),
        "degenerate_node_rate": (graph.get("n_degenerate_nodes", 0) / n) if n else 0.0,
    }


def run():
    out = {}
    for method in lib.METHODS:
        for scope, ids in lib.SCOPE_PAIRS:
            per_sample = {}
            for map_id in ids:
                g = ge.extract(method, map_id, scope)
                if not g.get("ok"):
                    per_sample[map_id] = None
                    continue
                per_sample[map_id] = analyze(g)
            valid = [v for v in per_sample.values() if v is not None]
            agg = {}
            if valid:
                for k in ["connected_component_coverage", "orphan_rate", "self_intersect_rate", "duplicate_pair_rate", "degenerate_node_rate"]:
                    vals = [v[k] for v in valid if v[k] is not None]
                    agg[k] = float(np.mean(vals)) if vals else None
            out[f"{method}|{scope}"] = {"n_analyzed": len(valid), "aggregate": agg, "per_sample": per_sample}
    return out


if __name__ == "__main__":
    r = run()
    lib.save_json(r, os.path.join(lib.PARTIALS, "m2_structural.json"))
    for k, v in r.items():
        a = v["aggregate"]
        if a:
            print(f"{k:28s} n={v['n_analyzed']:3d} coverage={a.get('connected_component_coverage'):.3f} "
                  f"orphan={a.get('orphan_rate'):.3f} selfx={a.get('self_intersect_rate')} dup={a.get('duplicate_pair_rate'):.4f}")
        else:
            print(f"{k:28s} n=0")

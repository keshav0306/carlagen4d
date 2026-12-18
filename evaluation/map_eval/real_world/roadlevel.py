"""Collapse a lane-level road graph to a ROAD-level one, and describe it.

Why this exists: the diversity descriptors were computed on lane-level graphs, where
`cluster_junctions` counts direction clusters. On real logged data (nuPlan) a four-way
crossing with turn pockets, slip lanes and driveways yields six clusters, so it scores
the same arity as a genuine six-way radial junction. Measured on the existing corpora,
arm count correlates +0.70 with lane count inside nuPlan -- the feature was tracking lane
clutter, which real data has in abundance, rather than topology, which is what prompted
generation produces. Everything here works on merged carriageways instead.
"""
import math
import numpy as np


def _heading(pts):
    a = np.asarray(pts, float)
    d = a[-1] - a[0]
    return math.atan2(d[1], d[0])


def _ang_close(h1, h2, tol):
    d = abs((h1 - h2 + math.pi) % (2 * math.pi) - math.pi)
    return min(d, math.pi - d) < tol          # undirected: opposite lanes are the same road


def collapse_to_roads(graph, lat_tol=6.0, ang_tol=math.radians(20.0)):
    """Merge lane polylines that are near-parallel and laterally within `lat_tol` metres
    into a single road. Union-find over pairwise compatibility; the merged road's polyline
    is the member whose length is greatest (a representative centreline, not an average,
    so geometry stays on the real surface)."""
    nodes = [n for n in graph.get("nodes", []) if len(n.get("pts", [])) >= 2]
    if not nodes:
        return []
    cen = np.array([np.asarray(n["pts"], float).mean(0) for n in nodes])
    hdg = np.array([_heading(n["pts"]) for n in nodes])
    parent = list(range(len(nodes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if not _ang_close(hdg[i], hdg[j], ang_tol):
                continue
            # lateral offset = distance between centroids projected across the shared heading
            d = cen[j] - cen[i]
            h = hdg[i]
            lat = abs(-math.sin(h) * d[0] + math.cos(h) * d[1])
            lon = abs(math.cos(h) * d[0] + math.sin(h) * d[1])
            if lat <= lat_tol and lon <= 60.0:
                union(i, j)

    groups = {}
    for k, n in enumerate(nodes):
        groups.setdefault(find(k), []).append(n)
    roads = []
    for g in groups.values():
        rep = max(g, key=lambda n: n.get("length", 0.0))
        roads.append({"pts": rep["pts"], "length": sum(n.get("length", 0.0) for n in g),
                      "n_lanes": len(g)})
    return roads


def road_endpoints(roads):
    out = []
    for r in roads:
        a = np.asarray(r["pts"], float)
        out.append((a[0], a[-1]))
    return out


def junction_arity(roads, radius=18.0):
    """Cluster road ENDPOINTS; a junction's arity is the number of distinct roads meeting
    there. Counting roads rather than lane-direction clusters is the whole point."""
    eps = []
    for ri, (p0, p1) in enumerate(road_endpoints(roads)):
        eps.append((p0, ri)); eps.append((p1, ri))
    used = [False] * len(eps)
    arities = []
    for i in range(len(eps)):
        if used[i]:
            continue
        members = {eps[i][1]}
        used[i] = True
        for j in range(i + 1, len(eps)):
            if used[j]:
                continue
            if np.hypot(*(eps[i][0] - eps[j][0])) <= radius:
                used[j] = True
                members.add(eps[j][1])
        if len(members) >= 3:
            arities.append(len(members))
    return arities


def grade_separations(graph, z_by_nid=None, dz_min=2.0, xy_tol=4.0):
    """Count crossing pairs whose heights differ -- the feature that makes an overpass,
    a flyover or a cloverleaf topologically distinct and which no existing descriptor
    encodes. Returns 0 when the source carries no usable z (e.g. nuPlan)."""
    nodes = [n for n in graph.get("nodes", []) if len(n.get("pts", [])) >= 2]
    polys = []
    for n in nodes:
        a = np.asarray(n["pts"], float)
        if a.shape[1] >= 3:
            polys.append(a)
        elif z_by_nid and n["nid"] in z_by_nid:
            # z_by_nid stores (zmin, zmax) per lane, not per point. Interpolate linearly
            # along the polyline: a ramp's endpoints are what matter for deciding whether
            # two roads cross at different heights.
            z0, z1 = z_by_nid[n["nid"]]
            z = np.linspace(z0, z1, len(a)).reshape(-1, 1)
            polys.append(np.hstack([a, z]))
    if len(polys) < 2:
        return 0
    n_cross = 0
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            A, B = polys[i][::3], polys[j][::3]
            d = np.hypot(A[:, None, 0] - B[None, :, 0], A[:, None, 1] - B[None, :, 1])
            close = d <= xy_tol
            if not close.any():
                continue
            ia, ib = np.nonzero(close)
            if np.abs(A[ia, 2] - B[ib, 2]).max() >= dz_min:
                n_cross += 1
    return n_cross

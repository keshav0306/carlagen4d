"""Rebuild the corpora at ROAD level, with the tiling and elevation defects fixed.

Changes from an earlier centroid-assignment tiling, each addressing a measured defect:
  1. Tiles CLIP polylines at the patch boundary. The old tiling assigned whole lanes by
     centroid and never cut them, so 67% of our patches fell outside nuPlan's extent range
     (ours reached 600 m against nuPlan's exact 200 m cap) -- extent was doing the work of
     "novelty" on its own.
  2. Descriptors are computed on merged carriageways, not lanes. Lane-level arm counts
     correlate +0.70 with lane count inside nuPlan, so the old arity feature tracked lane
     clutter, which real data has in abundance.
  3. Grade separation is counted (crossing pairs with |dz| >= 2 m). No previous descriptor
     encoded it, which is why a cloverleaf scored as "curvy roads, no junctions".
  4. A Weisfeiler-Lehman label histogram is emitted per patch, so a topology-only view is
     available that involves no hand-chosen arity threshold at all.
"""
import collections, gzip, json, math, os, pickle, random, sys, time, zlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "quant"))
import corpus_common as C                     # noqa: E402
import lib as qlib                      # noqa: E402
from roadlevel import collapse_to_roads, grade_separations   # noqa: E402

OUT_DIR = os.environ.get("REAL_WORLD_OUT", os.path.join(qlib.PS.EVAL_ROOT, "real_world"))
os.makedirs(OUT_DIR, exist_ok=True)
PATCH = 200.0
NUPLAN_N = int(os.environ.get("NUPLAN_N", "600"))
WL_ITERS = 2


def clip_tiles(graph, z_by_nid=None, patch=PATCH, min_nodes=6, min_len=100.0):
    """Cut polylines at patch boundaries so every patch really is <= patch metres."""
    nodes = [n for n in graph["nodes"] if len(n["pts"]) >= 2]
    if not nodes:
        return []
    xmin, xmax, ymin, ymax = graph["extent"]
    nx = max(int(math.ceil((xmax - xmin) / patch)), 1)
    ny = max(int(math.ceil((ymax - ymin) / patch)), 1)
    cells = collections.defaultdict(list)
    for n in nodes:
        a = np.asarray(n["pts"], float)
        z = z_by_nid.get(n["nid"]) if z_by_nid else None
        zs = np.linspace(z[0], z[1], len(a)) if z else np.zeros(len(a))
        ix = np.clip(((a[:, 0] - xmin) // patch).astype(int), 0, nx - 1)
        iy = np.clip(((a[:, 1] - ymin) // patch).astype(int), 0, ny - 1)
        # split the polyline wherever it leaves its current cell
        start = 0
        for k in range(1, len(a) + 1):
            if k == len(a) or (ix[k] != ix[start] or iy[k] != iy[start]):
                seg, segz = a[start:k], zs[start:k]
                if len(seg) >= 2:
                    L = float(np.sum(np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))))
                    cells[(ix[start], iy[start])].append(
                        {"nid": f"{n['nid']}_{start}", "pts": seg[:, :2].tolist(),
                         "length": L, "z": (float(segz.min()), float(segz.max()))})
                start = k
    out = []
    for (cx, cy), sub in cells.items():
        if len(sub) < min_nodes or sum(s["length"] for s in sub) < min_len:
            continue
        xs = [p[0] for s in sub for p in s["pts"]]; ys = [p[1] for s in sub for p in s["pts"]]
        out.append({"ok": True, "nodes": sub, "edges": [],
                    "extent": (min(xs), max(xs), min(ys), max(ys)),
                    "z_by_nid": {s["nid"]: s["z"] for s in sub}})
    return out


def wl_histogram(roads, radius=18.0, iters=WL_ITERS):
    """WL label histogram over the road-level junction graph: nodes are junction clusters,
    edges are the roads joining them. Topology only -- no coordinates, no arity threshold."""
    eps = []
    for ri, r in enumerate(roads):
        a = np.asarray(r["pts"], float)
        eps.append((a[0], ri)); eps.append((a[-1], ri))
    used = [False] * len(eps); clusters = []
    for i in range(len(eps)):
        if used[i]:
            continue
        used[i] = True; mem = {eps[i][1]}
        for j in range(i + 1, len(eps)):
            if not used[j] and np.hypot(*(eps[i][0] - eps[j][0])) <= radius:
                used[j] = True; mem.add(eps[j][1])
        clusters.append(mem)
    road_to_cl = collections.defaultdict(list)
    for ci, mem in enumerate(clusters):
        for r in mem:
            road_to_cl[r].append(ci)
    adj = collections.defaultdict(list)
    for r, cls in road_to_cl.items():
        for a in cls:
            for b in cls:
                if a != b:
                    adj[a].append(b)
    labels = {c: str(min(len(adj[c]), 8)) for c in range(len(clusters))}
    hist = collections.Counter(labels.values())
    for _ in range(iters):
        new = {}
        for c in range(len(clusters)):
            sig = labels[c] + "|" + ",".join(sorted(labels[n] for n in adj[c]))
            # zlib.crc32 rather than hash(): str hashing is salted per process, which would
            # make the WL vocabulary differ between runs.
            new[c] = str(zlib.crc32(sig.encode()) % 997)
        labels = new
        hist.update(labels.values())
    return hist


def describe(patch):
    roads = collapse_to_roads(patch)
    if len(roads) < 2:
        return None
    xmin, xmax, ymin, ymax = patch["extent"]
    area = max((xmax - xmin) * (ymax - ymin), 1.0) / 1e6
    lens = [r["length"] for r in roads]
    lanes = [r["n_lanes"] for r in roads]
    curv = []
    for r in roads:
        curv.extend(C._node_curvatures(r["pts"]))
    gs = grade_separations(patch, patch.get("z_by_nid"))
    fv = [math.log1p(len(roads)), float(np.mean(lanes)), float(np.max(lanes)),
          sum(lens) / 1000.0 / area, float(np.mean(curv)) if curv else 0.0,
          float(np.percentile(curv, 90)) if curv else 0.0,
          max(xmax - xmin, ymax - ymin)]
    return fv, wl_histogram(roads), gs


FEATS = ["log_n_roads", "mean_lanes_per_road", "max_lanes_per_road",
         "road_density_kmkm2", "curvature_mean", "curvature_p90", "extent_m"]


def emit(graph, z, cid, corpus, store, fps):
    for t in clip_tiles(graph, z):
        r = describe(t)
        if r is None:
            continue
        fv, hist, gs = r
        fp = C.fingerprint_from_graph(t)
        store.append({"corpus": corpus, "id": cid, "fv": fv,
                      "wl": dict(hist), "grade_sep": gs})
        fps.append(np.asarray(fp, float))


def main():
    store, fps = [], []
    t0 = time.time()
    import lib as L
    for scope in os.environ.get("REAL_WORLD_SETS", "base,novel").split(","):
        ids = L.SCOPE_IDS[scope]
        for k, mid in enumerate(ids):
            row = L.MANIFEST.get(("Ours", mid, scope))
            if not row or row.get("status") != "ok":
                continue
            try:
                g, z = C.xodr_extract_with_z(row["native_path"])
            except Exception:
                continue
            emit(g, z, mid, f"ours_{scope}", store, fps)
        print(f"ours_{scope}: {len([s for s in store if s['corpus']=='ours_'+scope])} patches "
              f"({time.time()-t0:.0f}s)", flush=True)

    for f in C.list_carla_town_files():
        try:
            g, z = C.xodr_extract_with_z(f)
        except Exception:
            continue
        emit(g, z, os.path.basename(f), "carla", store, fps)
    print(f"carla: {len([s for s in store if s['corpus']=='carla'])} patches", flush=True)

    # Waymo == LCTGen's retrieval library; it is the same corpus under two names.
    for f in C.list_lctgen_pkls():
        try:
            g = C.lctgen_graph_from_pkl(f)
        except Exception:
            continue
        if not g or not g.get("ok"):
            continue
        emit(g, None, os.path.basename(f), "waymo", store, fps)
    print(f"waymo: {len([s for s in store if s['corpus']=='waymo'])} patches", flush=True)

    files = C.list_nuplan_files()
    rng = random.Random(0)
    for f in rng.sample(files, min(NUPLAN_N, len(files))):
        try:
            with gzip.open(f, "rb") as fh:
                g = C.nuplan_graph_from_dict(pickle.load(fh))
        except Exception:
            continue
        if not g.get("ok"):
            continue
        emit(g, None, os.path.basename(f), "nuplan", store, fps)
    print(f"nuplan: {len([s for s in store if s['corpus']=='nuplan'])} patches "
          f"({time.time()-t0:.0f}s)", flush=True)

    np.save(os.path.join(OUT_DIR, "fps_v2.npy"), np.array(fps))
    json.dump({"features": FEATS, "patch_size_m": PATCH, "records": store},
              open(os.path.join(OUT_DIR, "patches_v2.json"), "w"))
    print("wrote patches_v2.json:", len(store), "patches")


if __name__ == "__main__":
    main()

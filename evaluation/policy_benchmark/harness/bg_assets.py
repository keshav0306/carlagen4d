"""
bg_assets.py — the CARLA4DGen background (GLB buildings/vegetation, grass ground, lane paint)
of an episode's map, prepared for sensor-level compositing during TF++ data collection and
closed-loop evaluation.

  build(episode_dir) → <episode_dir>/bg/
      scene_params.json   sidecar: assets (after the audit fix-up), ground polygons, road marks,
                          TF++ camera intrinsics (1024×512, 110°), default sun
      scene.blend         blender_setup_scene.py output, EEVEE
      assets.npz          static geometry (assets + ground) as one triangle mesh in CARLA world
                          coordinates, for LiDAR raycasting
      bg.json             provenance

resolve(episode_dir) is what the harness calls: it returns <episode_dir>/bg if built, else
$CARLAGEN4D_BG_DIR/<episode name>/ (the released bundles, see ../episodes/README.md), and only
otherwise builds the bundle, from the map's background-agent record (gen_record.json, written by the
CARLAGen4D background stage; location $CARLAGEN4D_BG_RECORDS/<map_id>/gen_record.json).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_env as BE  # noqa: E402

BLENDER = BE.BLENDER_BIN
BG_RECORDS = os.environ.get("CARLAGEN4D_BG_RECORDS", os.path.join(BE.paths.OUT, "backgrounds"))
CAM_W, CAM_H, CAM_FOV = 1024, 512, 110.0            # TF++ config: camera_width/height/fov
EEVEE_SAMPLES = 16

EXPORT_MESH = r'''
import bpy, sys, numpy as np
out = sys.argv[sys.argv.index("--") + 1]
dg = bpy.context.evaluated_depsgraph_get()
V, F, off = [], [], 0
def top(o):
    while o.parent is not None:
        o = o.parent
    return o
for o in bpy.data.objects:
    if o.type != "MESH":
        continue
    if not (top(o).name.startswith("AssetRoot") or o.name.startswith("Ground_")):
        continue
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    mw = np.array(o.matrix_world)
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    co = (np.c_[co, np.ones(len(co))] @ mw.T)[:, :3]
    tri = np.empty(len(me.loop_triangles) * 3, dtype=np.int64); me.loop_triangles.foreach_get("vertices", tri)
    if len(tri):
        V.append(np.c_[co[:, 1], co[:, 0], co[:, 2]])     # Blender (x, y, z) -> CARLA (y, x, z)
        F.append(tri.reshape(-1, 3) + off)
        off += len(co)
    ev.to_mesh_clear()
np.savez(out, v=np.concatenate(V).astype(np.float32), f=np.concatenate(F).astype(np.int32))
print("[export] triangles", sum(len(f) for f in F))
'''


GROUND_BELOW_ROAD = 0.2          # same as src/bg_scene_dressing.py
EDGE_STEP_M = 5.0                # ground outlines are densified so they can follow slopes
BRIDGE_DROP_M = 4.0              # a road sample with another road this much lower within
BRIDGE_RADIUS_M = 8.0            # this radius is an elevated structure, not terrain
RAMP_RADIUS_M = 30.0             # ... and so is a sample higher than the lowest road within this radius
RAMP_GRADE = 0.12                # by more than a natural slope (grade x radius) plus RAMP_MARGIN_M:
RAMP_MARGIN_M = 1.0              # interchange ramps climbing to a deck, which raised grass slabs


def terrain_height(cmap):
    """z(x, y) of the ground the map sits on, from its road surface: every driving waypoint (2 m) is a
    terrain sample, except samples on elevated structures (another road at least BRIDGE_DROP_M lower
    within BRIDGE_RADIUS_M — a bridge or overpass); heights between roads are inverse-distance
    weighted from the nearest samples. On flat maps this is the road height everywhere, so it
    reproduces the old flat ground; on hills the ground follows the slope, and under a bridge it
    stays at the lower road instead of snapping to the deck."""
    import numpy as np
    from scipy.spatial import cKDTree
    pts = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z] for w in cmap.generate_waypoints(2.0)])
    if len(pts) == 0:
        return lambda x, y: 0.0
    tree = cKDTree(pts[:, :2])
    keep = np.ones(len(pts), bool)
    for i, nb in enumerate(tree.query_ball_point(pts[:, :2], r=BRIDGE_RADIUS_M)):
        if nb and pts[nb, 2].min() < pts[i, 2] - BRIDGE_DROP_M:
            keep[i] = False
    for i, nb in enumerate(tree.query_ball_point(pts[:, :2], r=RAMP_RADIUS_M)):
        if keep[i] and nb and pts[i, 2] > pts[nb, 2].min() + RAMP_GRADE * RAMP_RADIUS_M + RAMP_MARGIN_M:
            keep[i] = False
    ground = pts[keep] if keep.any() else pts
    gtree = cKDTree(ground[:, :2])
    k = min(8, len(ground))

    def z_at(x: float, y: float) -> float:
        d, idx = gtree.query([x, y], k=k)
        d, idx = np.atleast_1d(d), np.atleast_1d(idx)
        w = 1.0 / np.maximum(d, 0.5) ** 2
        return float((ground[idx, 2] * w).sum() / w.sum())
    return z_at


def _terrain_polygon(poly: dict, z_at) -> dict:
    """A flat recorded ground polygon (one z) → the same outline, densified to EDGE_STEP_M, with every
    vertex at terrain height − GROUND_BELOW_ROAD (blender_setup_scene.py reads per-vertex z)."""
    def ring(points):
        out = []
        for i, p in enumerate(points):
            q = points[(i + 1) % len(points)]
            n = max(1, int(math.hypot(q["x"] - p["x"], q["y"] - p["y"]) // EDGE_STEP_M))
            for j in range(n):
                x = p["x"] + (q["x"] - p["x"]) * j / n
                y = p["y"] + (q["y"] - p["y"]) * j / n
                out.append({"x": x, "y": y, "z": z_at(x, y) - GROUND_BELOW_ROAD})
        return out
    return dict(poly, outer_loop=ring(poly["outer_loop"]), holes=[ring(h) for h in (poly.get("holes") or []) if len(h) >= 3])


def _record_for(map_id: str) -> str:
    return os.path.join(BG_RECORDS, map_id, "gen_record.json")


def resolve(episode_dir: str) -> str:
    """The background bundle of an episode: <episode_dir>/bg, else $CARLAGEN4D_BG_DIR/<name>, else build it."""
    for d in (os.path.join(episode_dir, "bg"), os.path.join(BE.BG_DIR, os.path.basename(os.path.normpath(episode_dir)))):
        if os.path.isfile(os.path.join(d, "bg.json")) and os.path.isfile(os.path.join(d, "scene.blend")):
            return d
    return build(episode_dir)


def build(episode_dir: str, map_id: str = None, force: bool = False) -> str:
    episode_dir = os.path.abspath(episode_dir)
    bg = os.path.join(episode_dir, "bg")
    done = os.path.join(bg, "bg.json")
    if os.path.isfile(done) and not force:
        return bg
    if map_id is None:
        map_id = json.load(open(os.path.join(episode_dir, "episode.json")))["map_id"]
    rec = json.load(open(_record_for(map_id)))
    os.makedirs(bg, exist_ok=True)
    t0 = time.time()

    sys.path[:0] = [BE.paths.SRC, BE.paths.CARLA_PYTHONAPI]
    import carla
    from road_marks import build_road_marks
    cmap = carla.Map("episode", open(os.path.join(episode_dir, "map.xodr")).read())

    # the recorded background on the terrain under it: each asset rests on the terrain height at its
    # own position and the ground follows slopes (the recording had one flat height per block, taken
    # from whichever road a z=0 lookup snapped to — wrong on hills and under bridges)
    z_at = terrain_height(cmap)
    assets = []
    for a in rec["glb_assets"]:
        a = dict(a)
        loc = a["asset_world_location"]
        a["ground_z"] = z_at(loc["x"], loc["y"])
        assets.append({k: a[k] for k in ("asset_world_location", "glb_path", "scale", "roll_offset_deg",
                                         "pitch_offset_deg", "yaw_offset_deg", "ground_z")})
    ground_polygons = [_terrain_polygon(p, z_at) for p in (rec.get("ground_polygons") or []) if len(p.get("outer_loop") or []) >= 3]
    fx = CAM_W / 2.0 / math.tan(math.radians(CAM_FOV / 2.0))
    params = {
        "camera_world_transform": {"x": 0.0, "y": 0.0, "z": 2.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "camera_intrinsics": {"fx": fx, "fy": fx, "cx": CAM_W / 2.0, "cy": CAM_H / 2.0, "width": CAM_W, "height": CAM_H,
                              "fov_deg": CAM_FOV},
        "image_w": CAM_W, "image_h": CAM_H, "coord_frame": "UE4_left_handed_Z_up",
        "assets": assets, "ground_polygons": ground_polygons,
        "road_marks": build_road_marks(cmap), "sun": rec.get("sun_params") or {"azimuth_deg": 150.0, "altitude_deg": 60.0, "energy": 4.5},
    }
    json.dump(params, open(os.path.join(bg, "scene_params.json"), "w"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    gpu = os.environ.get("TFPP_BLENDER_GPU")                 # keep Blender's EGL context off GPU 0 (see bg_composite)
    shim = os.path.join(HERE, "egl_device_shim", "egl_device_shim.so")
    if gpu is not None and os.path.isfile(shim):
        env.update(LD_PRELOAD=shim, EGL_DEVICE_INDEX=str(gpu))
    with open(os.path.join(bg, "setup.log"), "w") as log:
        # blender_setup_scene.py is the CARLAGen4D background renderer's scene builder
        setup = os.environ.get("BLENDER_SETUP_SCENE", os.path.join(BE.paths.REPO, "blender_setup_scene.py"))
        subprocess.run([BLENDER, "--background", "--python", setup, "--",
                        "--params", os.path.join(bg, "scene_params.json"), "--output-dir", bg,
                        "--blend-out", os.path.join(bg, "scene.blend"), "--samples", str(EEVEE_SAMPLES),
                        "--engine", "BLENDER_EEVEE"], cwd=os.path.dirname(setup), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        script = os.path.join(bg, "_export_mesh.py")
        open(script, "w").write(EXPORT_MESH)
        subprocess.run([BLENDER, "--background", os.path.join(bg, "scene.blend"), "--python", script, "--",
                        os.path.join(bg, "assets.npz")], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    json.dump({"map_id": map_id, "record": _record_for(map_id), "assets": len(assets),
               "ground_polygons": len(params["ground_polygons"]), "terrain": "road-sampled heightfield",
               "ground_z_range": [round(min(a["ground_z"] for a in assets), 2), round(max(a["ground_z"] for a in assets), 2)] if assets else None, "road_mark_quads": {k: len(v) for k, v in params["road_marks"].items()},
               "engine": "BLENDER_EEVEE", "samples": EEVEE_SAMPLES, "camera": [CAM_W, CAM_H, CAM_FOV],
               "seconds": round(time.time() - t0, 1)}, open(done, "w"), indent=1)
    return bg


if __name__ == "__main__":
    print(build(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, force="--force" in sys.argv))

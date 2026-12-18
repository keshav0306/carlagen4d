"""
Parametric procedural building generator  (run under Blender's Python).

Self-contained: builds whole, textured low-poly buildings from primitives — no
external asset packs needed. Each building is authored standing in +Z with its
base on z=0, then exported as a single-mesh GLB (glTF, +Y up). Those GLBs are
then ingested by tools/ingest_glb.py, which measures them the same way the
renderer does, so footprints stay correct for the designer's placement checks.

Per-category styling:
  residential : 2-3 floors, gabled/hip roof, warm walls, sparse windows, small
  commercial  : 4-9 floors, flat parapet roof, dense glass grid, cool walls
  industrial  : 1-2 tall floors, wide flat roof + roof units, roller doors,
                horizontal metal banding, few windows

Run (with Blender 4.1; BLENDER_BIN points at it):
  $BLENDER_BIN --background --python tools/gen_buildings.py -- \
      --out-dir assets --manifest tools/generated_manifest.json \
      --residential 6 --commercial 6 --industrial 4 --seed 7
Then ingest:
  $BLENDER_BIN --background --python tools/ingest_glb.py -- \
      --manifest tools/generated_manifest.json --assets carlagen4d/assets.json --glb-root carlagen4d
"""
import argparse
import json
import math
import os
import random
import sys

import bpy
import bmesh
import mathutils

# ── palettes (approx sRGB) ───────────────────────────────────────────────────
RESI_WALLS = [(0.82, 0.74, 0.60), (0.75, 0.55, 0.45), (0.70, 0.72, 0.66),
              (0.86, 0.80, 0.70), (0.62, 0.47, 0.40), (0.80, 0.78, 0.74)]
COMM_WALLS = [(0.55, 0.60, 0.66), (0.42, 0.48, 0.55), (0.68, 0.70, 0.72),
              (0.35, 0.42, 0.50), (0.58, 0.62, 0.60)]
INDU_WALLS = [(0.60, 0.60, 0.58), (0.68, 0.64, 0.55), (0.52, 0.54, 0.56),
              (0.72, 0.70, 0.66)]
ROOF_COL = (0.22, 0.22, 0.24)
RESI_ROOF = [(0.45, 0.22, 0.18), (0.30, 0.28, 0.30), (0.38, 0.30, 0.22)]
WINDOW_COL = (0.20, 0.32, 0.42)
GLASS_COL = (0.35, 0.52, 0.62)
DOOR_COL = (0.28, 0.20, 0.15)


def _argv():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def mat(name, rgb, emission=0.0, rough=0.85, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    r, g, b = rgb
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = metal
    if emission > 0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (r, g, b, 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission
    return m


def box(name, cx, cy, cz, sx, sy, sz, material):
    """Axis-aligned box centered at (cx,cy,cz) with full sizes (sx,sy,sz)."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= sx; v.co.y *= sy; v.co.z *= sz
    bm.to_mesh(mesh); bm.free()
    obj.location = (cx, cy, cz)
    obj.data.materials.append(material)
    return obj


def gable_prism(name, cx, cy, base_z, w, l, h, material):
    """Triangular-prism roof spanning w (x) × l (y), ridge along y at height h."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    hw, hl = w / 2.0, l / 2.0
    z0, z1 = base_z, base_z + h
    v = [bm.verts.new((-hw, -hl, z0)), bm.verts.new((hw, -hl, z0)),
         bm.verts.new((hw, hl, z0)), bm.verts.new((-hw, hl, z0)),
         bm.verts.new((0.0, -hl, z1)), bm.verts.new((0.0, hl, z1))]
    bm.faces.new((v[0], v[1], v[2], v[3]))            # bottom
    bm.faces.new((v[0], v[4], v[5], v[3]))            # left slope
    bm.faces.new((v[1], v[2], v[5], v[4]))            # right slope
    bm.faces.new((v[0], v[1], v[4]))                  # front gable
    bm.faces.new((v[3], v[5], v[2]))                  # back gable
    bm.to_mesh(mesh); bm.free()
    obj.location = (cx, cy, 0.0)
    obj.data.materials.append(material)
    return obj


def window_grid(parts, w, l, base_z, floors, fh, win_mat,
                cols_per_m=0.16, inset=0.06, sill=0.9, wz=1.3, ww=1.1):
    """Add window panels to all four façades, one row per floor."""
    hw, hl = w / 2.0, l / 2.0
    faces = [("y-", 0.0, -hl, w, 0), ("y+", 0.0, hl, w, 0),
             ("x-", -hw, 0.0, l, 1), ("x+", hw, 0.0, l, 1)]
    for tag, fx, fy, span, axis in faces:
        n = max(1, int(span * cols_per_m))
        step = span / n
        for fi in range(floors):
            cz = base_z + fi * fh + sill + wz / 2.0
            for ci in range(n):
                off = -span / 2.0 + step * (ci + 0.5)
                if axis == 0:      # façade faces ±y, windows spread along x
                    cx, cy, sx, sy = off, fy + (inset if fy < 0 else -inset), ww, 0.12
                else:              # façade faces ±x, windows spread along y
                    cx, cy, sx, sy = fx + (inset if fx < 0 else -inset), off, 0.12, ww
                parts.append(box(f"win_{tag}_{fi}_{ci}", cx, cy, cz, sx, sy, wz, win_mat))


def finalize(parts, name):
    """Join all parts into one mesh object, name it, return it."""
    for o in bpy.data.objects:
        o.select_set(False)
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = name
    return obj


# ── per-category builders ────────────────────────────────────────────────────
def build_residential(rng, name):
    w = rng.uniform(10, 15); l = rng.uniform(8, 12)
    floors = rng.randint(2, 3); fh = rng.uniform(3.0, 3.4)
    body_h = floors * fh
    wall = mat("resi_wall", rng.choice(RESI_WALLS))
    roof = mat("resi_roof", rng.choice(RESI_ROOF))
    win = mat("resi_win", WINDOW_COL, emission=0.25)
    door = mat("resi_door", DOOR_COL)
    parts = [box("body", 0, 0, body_h / 2.0, w, l, body_h, wall)]
    window_grid(parts, w, l, 0.0, floors, fh, win, cols_per_m=0.12, wz=1.2, ww=1.0)
    # front door
    parts.append(box("door", 0, -l / 2.0 + 0.05, 1.05, 1.0, 0.14, 2.1, door))
    # gabled roof (ridge along y) or hip-ish flat cap
    if rng.random() < 0.75:
        parts.append(gable_prism("roof", 0, 0, body_h, w + 0.6, l + 0.6,
                                  rng.uniform(2.0, 3.2), roof))
    else:
        parts.append(box("roof", 0, 0, body_h + 0.2, w + 0.5, l + 0.5, 0.4, roof))
    return finalize(parts, name), "residential"


def build_commercial(rng, name):
    w = rng.uniform(12, 20); l = rng.uniform(10, 16)
    floors = rng.randint(4, 9); fh = rng.uniform(3.4, 3.9)
    body_h = floors * fh
    wall = mat("comm_wall", rng.choice(COMM_WALLS), metal=0.2, rough=0.6)
    glass = mat("comm_glass", GLASS_COL, emission=0.35, rough=0.2, metal=0.4)
    para = mat("comm_para", ROOF_COL)
    parts = [box("body", 0, 0, body_h / 2.0, w, l, body_h, wall)]
    window_grid(parts, w, l, 0.0, floors, fh, glass, cols_per_m=0.24,
                sill=0.6, wz=2.2, ww=1.4, inset=0.04)
    # ground-floor storefront band
    parts.append(box("store", 0, -l / 2.0 + 0.03, 1.4, w * 0.85, 0.1, 2.4, glass))
    # parapet ring (four thin walls on the roof edge)
    pz = body_h + 0.5
    parts.append(box("par_n", 0, l / 2.0, pz, w, 0.3, 1.0, para))
    parts.append(box("par_s", 0, -l / 2.0, pz, w, 0.3, 1.0, para))
    parts.append(box("par_e", w / 2.0, 0, pz, 0.3, l, 1.0, para))
    parts.append(box("par_w", -w / 2.0, 0, pz, 0.3, l, 1.0, para))
    # rooftop HVAC unit
    parts.append(box("hvac", rng.uniform(-2, 2), rng.uniform(-2, 2), body_h + 0.9,
                     2.2, 1.8, 1.2, para))
    return finalize(parts, name), "commercial"


def build_industrial(rng, name):
    w = rng.uniform(16, 26); l = rng.uniform(14, 22)
    floors = 1; fh = rng.uniform(7.0, 10.0)
    body_h = fh
    wall = mat("indu_wall", rng.choice(INDU_WALLS), metal=0.35, rough=0.7)
    band = mat("indu_band", (0.4, 0.4, 0.42), metal=0.4, rough=0.6)
    roofm = mat("indu_roof", ROOF_COL, metal=0.3)
    door = mat("indu_door", (0.35, 0.37, 0.40), metal=0.5, rough=0.5)
    win = mat("indu_win", WINDOW_COL, emission=0.2)
    parts = [box("body", 0, 0, body_h / 2.0, w, l, body_h, wall)]
    # horizontal metal banding
    for bz in (body_h * 0.33, body_h * 0.66):
        parts.append(box(f"band_{int(bz)}", 0, 0, bz, w + 0.05, l + 0.05, 0.3, band))
    # roller doors on the front façade
    nd = rng.randint(2, 3)
    for di in range(nd):
        off = -w / 2.0 + w * (di + 0.5) / nd
        parts.append(box(f"door_{di}", off, -l / 2.0 + 0.04, 2.4, 3.2, 0.12, 4.6, door))
    # clerestory windows high on the sides
    window_grid(parts, w, l, body_h * 0.7, 1, 1.6, win, cols_per_m=0.14,
                sill=0.0, wz=1.2, ww=1.6, inset=0.05)
    # flat roof cap + roof units
    parts.append(box("roof", 0, 0, body_h + 0.2, w + 0.3, l + 0.3, 0.4, roofm))
    for _ in range(rng.randint(2, 4)):
        parts.append(box("unit", rng.uniform(-w / 3, w / 3), rng.uniform(-l / 3, l / 3),
                         body_h + 0.9, rng.uniform(1.5, 3.0), rng.uniform(1.5, 3.0),
                         1.2, roofm))
    return finalize(parts, name), "industrial"


BUILDERS = {"residential": build_residential,
            "commercial": build_commercial,
            "industrial": build_industrial}


def export_glb(obj, path):
    for o in bpy.data.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB",
                              use_selection=True, export_yup=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="dir to write .glb files")
    ap.add_argument("--manifest", required=True, help="ingestion manifest to write")
    ap.add_argument("--glb-prefix", default="../assets",
                    help="glb_path prefix stored in the manifest")
    ap.add_argument("--residential", type=int, default=6)
    ap.add_argument("--commercial", type=int, default=6)
    ap.add_argument("--industrial", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(_argv())

    os.makedirs(args.out_dir, exist_ok=True)
    plan = ([("residential", i) for i in range(args.residential)] +
            [("commercial", i) for i in range(args.commercial)] +
            [("industrial", i) for i in range(args.industrial)])
    manifest = []
    th = {"residential": None, "commercial": None, "industrial": None}  # auto per-cat
    print(f"[gen] generating {len(plan)} buildings → {args.out_dir}")
    for cat, i in plan:
        reset()
        rng = random.Random(args.seed * 1000 + hash(cat) % 997 + i)
        aid = f"proc_{cat}_{i:02d}"
        obj, category = BUILDERS[cat](rng, aid)
        fname = f"{aid}.glb"
        export_glb(obj, os.path.join(args.out_dir, fname))
        entry = {"glb": f"{args.glb_prefix}/{fname}", "id": aid, "category": category,
                 "label": f"Proc {cat.title()} {i:02d}",
                 "type": "house" if cat == "residential" else "building",
                 "description": f"Procedurally generated {cat} building",
                 "angle_offset": [0, 0, 0]}
        # preserve real proportions: target_height = authored height
        dims = obj.dimensions
        entry["target_height"] = round(dims.z, 3)
        manifest.append(entry)
        print(f"[gen]  {aid}: footprint≈{dims.x:.1f}×{dims.y:.1f}  height≈{dims.z:.1f}")

    json.dump(manifest, open(args.manifest, "w"), indent=2)
    print(f"[gen] wrote manifest ({len(manifest)} entries) → {args.manifest}")


if __name__ == "__main__":
    main()

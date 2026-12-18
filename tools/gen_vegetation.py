#!/usr/bin/env python3
"""Procedural low-poly VEGETATION generator (Blender bpy).

Generates three families of ground vegetation as individual GLBs plus an
ingestion manifest (same format as gen_buildings.py, consumable by
tools/ingest_glb.py):

  * trees  — trunk + foliage; variants: conifer (stacked cones), broadleaf
             (blobby sphere), slim/columnar. category "tree".
  * bushes — 2-4 clustered low spheres. category "bush".
  * grass  — a clump of crossed blade cards. category "grass".

Run inside Blender:
  $BLENDER_BIN -b -P tools/gen_vegetation.py -- \
      --out-dir assets --manifest tools/vegetation_manifest.json \
      --trees 6 --bushes 4 --grass 4 --seed 11
"""
import argparse
import json
import math
import os
import random
import sys

import bmesh
import bpy


# ── palettes (approx sRGB) ───────────────────────────────────────────────────
FOLIAGE = [(0.20, 0.42, 0.16), (0.26, 0.50, 0.20), (0.16, 0.36, 0.14),
           (0.34, 0.52, 0.24), (0.22, 0.46, 0.22), (0.30, 0.44, 0.18)]
CONIFER = [(0.14, 0.32, 0.20), (0.18, 0.36, 0.22), (0.12, 0.28, 0.18)]
TRUNK = [(0.32, 0.22, 0.14), (0.28, 0.20, 0.13), (0.38, 0.28, 0.18)]
BUSH = [(0.24, 0.44, 0.20), (0.30, 0.48, 0.22), (0.20, 0.40, 0.18),
        (0.36, 0.50, 0.24)]
GRASS = [(0.32, 0.48, 0.18), (0.38, 0.52, 0.22), (0.28, 0.44, 0.16),
         (0.42, 0.54, 0.24)]


def _argv():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def mat(name, rgb, rough=0.9, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    r, g, b = rgb
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = metal
    return m


def _link(mesh_name, material):
    mesh = bpy.data.meshes.new(mesh_name)
    obj = bpy.data.objects.new(mesh_name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj, mesh


def cone(name, cx, cy, base_z, radius, height, material, segments=8, r_top=0.0):
    obj, mesh = _link(name, material)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=segments,
                          radius1=radius, radius2=r_top, depth=height)
    for v in bm.verts:
        v.co.z += height / 2.0            # base at z=0 before offset
    bm.to_mesh(mesh); bm.free()
    obj.location = (cx, cy, base_z)
    return obj


def cylinder(name, cx, cy, base_z, radius, height, material, segments=8):
    return cone(name, cx, cy, base_z, radius, height, material,
                segments=segments, r_top=radius)


def sphere(name, cx, cy, cz, radius, material, subdiv=1, squash=1.0):
    obj, mesh = _link(name, material)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius)
    for v in bm.verts:
        v.co.z *= squash
    bm.to_mesh(mesh); bm.free()
    obj.location = (cx, cy, cz)
    return obj


def blade_card(name, cx, cy, w, h, material, angle):
    """A thin double-sided vertical quad (grass blade card)."""
    obj, mesh = _link(name, material)
    bm = bmesh.new()
    hw = w / 2.0
    ca, sa = math.cos(angle), math.sin(angle)
    dx, dy = hw * ca, hw * sa
    v0 = bm.verts.new((-dx, -dy, 0.0))
    v1 = bm.verts.new((dx, dy, 0.0))
    v2 = bm.verts.new((dx * 0.6, dy * 0.6, h))
    v3 = bm.verts.new((-dx * 0.6, -dy * 0.6, h))
    bm.faces.new((v0, v1, v2, v3))
    bm.to_mesh(mesh); bm.free()
    obj.location = (cx, cy, 0.0)
    return obj


def finalize(parts, name):
    for o in bpy.data.objects:
        o.select_set(False)
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = name
    return obj


# ── per-family builders ──────────────────────────────────────────────────────
def build_tree(rng, name):
    """One of three tree silhouettes."""
    kind = rng.choice(["conifer", "broadleaf", "slim"])
    trunk_m = mat("trunk", rng.choice(TRUNK), rough=0.95)
    if kind == "conifer":
        total_h = rng.uniform(7.0, 12.0)
        trunk_h = total_h * 0.18
        r = rng.uniform(1.8, 2.8)
        fol = mat("conifer", rng.choice(CONIFER), rough=0.9)
        parts = [cylinder("trunk", 0, 0, 0, r * 0.16, trunk_h, trunk_m, 6)]
        tiers = rng.randint(3, 5)
        cz = trunk_h
        step = (total_h - trunk_h) / tiers
        for ti in range(tiers):
            rr = r * (1.0 - ti / (tiers + 0.5))
            parts.append(cone(f"tier{ti}", 0, 0, cz, rr, step * 1.5, fol, 8))
            cz += step
        cat = "tree"
    elif kind == "broadleaf":
        total_h = rng.uniform(6.0, 10.0)
        trunk_h = total_h * 0.4
        r = rng.uniform(2.6, 4.0)
        fol = mat("leaf", rng.choice(FOLIAGE), rough=0.9)
        parts = [cylinder("trunk", 0, 0, 0, r * 0.14, trunk_h, trunk_m, 6)]
        crown_z = trunk_h + r * 0.7
        for bi in range(rng.randint(2, 4)):
            ox = rng.uniform(-r * 0.4, r * 0.4)
            oy = rng.uniform(-r * 0.4, r * 0.4)
            oz = crown_z + rng.uniform(-r * 0.2, r * 0.3)
            parts.append(sphere(f"crown{bi}", ox, oy, oz,
                                r * rng.uniform(0.6, 0.9), fol, subdiv=1,
                                squash=rng.uniform(0.8, 1.05)))
        cat = "tree"
    else:  # slim / columnar
        total_h = rng.uniform(8.0, 13.0)
        trunk_h = total_h * 0.3
        r = rng.uniform(1.3, 2.0)
        fol = mat("leaf", rng.choice(FOLIAGE + CONIFER), rough=0.9)
        parts = [cylinder("trunk", 0, 0, 0, r * 0.16, trunk_h, trunk_m, 6)]
        parts.append(sphere("crown", 0, 0, trunk_h + (total_h - trunk_h) * 0.5,
                            r, fol, subdiv=1,
                            squash=(total_h - trunk_h) / (2 * r)))
        cat = "tree"
    return finalize(parts, name), cat


def build_bush(rng, name):
    fol = mat("bush", rng.choice(BUSH), rough=0.92)
    n = rng.randint(2, 4)
    r = rng.uniform(0.7, 1.2)
    parts = []
    for bi in range(n):
        ox = rng.uniform(-r * 0.7, r * 0.7)
        oy = rng.uniform(-r * 0.7, r * 0.7)
        rr = r * rng.uniform(0.7, 1.0)
        parts.append(sphere(f"lobe{bi}", ox, oy, rr * 0.7, rr, fol,
                            subdiv=1, squash=rng.uniform(0.7, 0.9)))
    return finalize(parts, name), "bush"


def build_grass(rng, name):
    gm = mat("grass", rng.choice(GRASS), rough=0.95)
    n = rng.randint(10, 18)
    spread = rng.uniform(0.9, 1.6)
    parts = []
    for gi in range(n):
        ox = rng.uniform(-spread, spread)
        oy = rng.uniform(-spread, spread)
        h = rng.uniform(0.35, 0.7)
        w = rng.uniform(0.25, 0.45)
        ang = rng.uniform(0, math.pi)
        parts.append(blade_card(f"blade{gi}", ox, oy, w, h, gm, ang))
    return finalize(parts, name), "grass"


BUILDERS = {"tree": build_tree, "bush": build_bush, "grass": build_grass}
TYPE_MAP = {"tree": "tree", "bush": "prop", "grass": "prop"}


def export_glb(obj, path):
    for o in bpy.data.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB",
                              use_selection=True, export_yup=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--glb-prefix", default="../assets")
    ap.add_argument("--trees", type=int, default=6)
    ap.add_argument("--bushes", type=int, default=4)
    ap.add_argument("--grass", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(_argv())

    os.makedirs(args.out_dir, exist_ok=True)
    plan = ([("tree", i) for i in range(args.trees)] +
            [("bush", i) for i in range(args.bushes)] +
            [("grass", i) for i in range(args.grass)])
    manifest = []
    print(f"[veg] generating {len(plan)} vegetation assets → {args.out_dir}")
    for fam, i in plan:
        reset()
        rng = random.Random(args.seed * 1000 + hash(fam) % 997 + i)
        aid = f"proc_{fam}_{i:02d}"
        obj, category = BUILDERS[fam](rng, aid)
        fname = f"{aid}.glb"
        export_glb(obj, os.path.join(args.out_dir, fname))
        dims = obj.dimensions
        entry = {"glb": f"{args.glb_prefix}/{fname}", "id": aid,
                 "category": category, "label": f"Proc {fam.title()} {i:02d}",
                 "type": TYPE_MAP[fam],
                 "description": f"Procedurally generated {fam}",
                 "angle_offset": [0, 0, 0],
                 "target_height": round(dims.z, 3)}
        manifest.append(entry)
        print(f"[veg]  {aid}: footprint≈{dims.x:.1f}×{dims.y:.1f} height≈{dims.z:.1f}")

    json.dump(manifest, open(args.manifest, "w"), indent=2)
    print(f"[veg] wrote manifest ({len(manifest)} entries) → {args.manifest}")


if __name__ == "__main__":
    main()

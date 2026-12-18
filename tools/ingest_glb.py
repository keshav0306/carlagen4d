"""
Scalable GLB → catalogue ingestion tool  (run under Blender's Python).

Given a manifest of GLB files, this computes the catalogue metadata that the
CARLA4DGen bg pipeline needs (footprint width×length, height, scale, z_offset,
angle_offset) *exactly the way the renderer measures it* — by importing each
GLB into Blender (which applies the glTF Y-up→Z-up conversion and the embedded
scene/unit scale), centering it, applying a target scale + orientation, and
reading the resulting world-space bounding box. It then merges the entries into
`carlagen4d/assets.json`.

Why Blender and not raw trimesh:
  The hand-tuned catalogue dims do NOT equal raw trimesh AABB × scale (glTF unit
  scale + Y-up→Z-up are applied by Blender's importer, e.g. an asset with
  catalogue scale=1.0 whose raw mesh is ~0.1 m but renders at ~11 m). Measuring
  inside Blender guarantees the footprint matches what actually renders, so the
  designer's "all 4 corners inside boundary" validation stays correct.

Pipeline replicated per asset (see blender_setup_scene.py):
  import_scene.gltf → center at AABB centre → scale (uniform) → rotate by
  angle_offset(roll,pitch,yaw) → measure world AABB.
  width  = world X extent
  length = world Y extent
  height = world Z extent
  z_offset = height / 2         (mesh is centered, so lift half-height to ground)

Auto-scale:
  scale is chosen so the asset's *height* equals a target real-world height
  (per-category default, override per manifest entry). This uniformly absorbs
  arbitrary GLB units (0.01 / 1.0 / 4.0 / 100× …) into one sane number.

Manifest (JSON list); only `glb`, `id`, `category` are required:
  [
    {"glb": "../assets/new_house.glb", "id": "row_house_a",
     "category": "residential", "label": "Row House A",
     "type": "house", "description": "Two-storey row house",
     "target_height": 12.0, "angle_offset": [0,0,0],
     "color": "#4A90D9", "icon": "H"}
  ]

Run (with Blender 4.1; BLENDER_BIN points at it):
  $BLENDER_BIN --background --python tools/ingest_glb.py -- \
      --manifest tools/new_assets.json \
      --assets   carlagen4d/assets.json \
      --glb-root carlagen4d                    # dir that '../assets/..' resolves against
  # add --update to overwrite existing ids, --dry-run to only print.
"""
import argparse
import json
import math
import os
import sys

import bpy
import mathutils

DEFAULT_TARGET_HEIGHT = {
    "residential": 12.0,
    "commercial": 14.0,
    "industrial": 12.0,
    "tree": 10.0,
}
DEFAULT_COLOR = {
    "residential": "#4A90D9",
    "commercial": "#D97F4A",
    "industrial": "#888888",
    "tree": "#3E8E41",
}
DEFAULT_ICON = {
    "residential": "H", "commercial": "B", "industrial": "F", "tree": "T",
}


def _argv_after_ddash():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o not in before and o.type == "MESH"]


def world_aabb(objs):
    lo = mathutils.Vector((1e18, 1e18, 1e18))
    hi = mathutils.Vector((-1e18, -1e18, -1e18))
    for o in objs:
        for v in o.bound_box:
            w = o.matrix_world @ mathutils.Vector(v)
            lo = mathutils.Vector((min(lo.x, w.x), min(lo.y, w.y), min(lo.z, w.z)))
            hi = mathutils.Vector((max(hi.x, w.x), max(hi.y, w.y), max(hi.z, w.z)))
    return lo, hi


def measure(glb_abs, target_height, angle_offset):
    """Replicate the renderer's transform chain and return (w,l,h,scale).

    Order matters: apply the orientation FIRST (some GLBs need a roll to stand
    up), then measure the world AABB, then choose a uniform scale so the upright
    height == target_height. Uniform scale commutes with the rotation, so the
    scaled extents are just the measured extents × scale.
    """
    reset_scene()
    meshes = import_glb(glb_abs)
    if not meshes:
        raise RuntimeError(f"no mesh objects in {glb_abs}")

    bpy.ops.object.empty_add(type="PLAIN_AXES")
    root = bpy.context.active_object
    for m in meshes:
        m.parent = root
    root.rotation_euler = (math.radians(angle_offset[0]),
                           math.radians(angle_offset[1]),
                           math.radians(angle_offset[2]))
    bpy.context.view_layer.update()

    lo, hi = world_aabb(meshes)
    ex, ey, ez = hi.x - lo.x, hi.y - lo.y, hi.z - lo.z
    scale = float(target_height) / max(ez, 1e-9)
    w, l, h = ex * scale, ey * scale, ez * scale
    return round(w, 4), round(l, 4), round(h, 4), round(scale, 6)


def build_entry(spec, w, l, h, scale):
    cat = spec["category"]
    return {
        "id": spec["id"],
        "label": spec.get("label", spec["id"].replace("_", " ").title()),
        "type": spec.get("type", "building" if cat != "tree" else "tree"),
        "category": cat,
        "width": w,
        "length": l,
        "height": h,
        "z_offset": round(h / 2.0, 4),
        "angle_offset": spec.get("angle_offset", [0, 0, 0]),
        "floors": spec.get("floors"),
        "color": spec.get("color", DEFAULT_COLOR.get(cat, "#888888")),
        "icon": spec.get("icon", DEFAULT_ICON.get(cat, "B")),
        "description": spec.get("description", spec.get("label", spec["id"])),
        "glb_path": spec["glb"],
        "carla_bp_id": spec.get("carla_bp_id"),
        "scale": scale,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--assets", required=True, help="path to assets.json to merge into")
    ap.add_argument("--glb-root", default=".",
                    help="dir that relative glb_path values resolve against")
    ap.add_argument("--update", action="store_true", help="overwrite existing ids")
    ap.add_argument("--dry-run", action="store_true", help="print, do not write")
    args = ap.parse_args(_argv_after_ddash())

    manifest = json.load(open(args.manifest))
    catalogue = json.load(open(args.assets))
    assets = catalogue["assets"]

    added, skipped, failed = [], [], []
    print(f"\n{'id':30s} {'cat':12s} {'w×l×h':22s} {'scale':>10s}")
    print("-" * 78)
    for spec in manifest:
        aid = spec["id"]
        if aid in assets and not args.update:
            skipped.append(aid); print(f"{aid:30s} (exists — skip; use --update)")
            continue
        cat = spec["category"]
        th = float(spec.get("target_height", DEFAULT_TARGET_HEIGHT.get(cat, 12.0)))
        ang = spec.get("angle_offset", [0, 0, 0])
        glb_abs = os.path.realpath(os.path.join(args.glb_root, spec["glb"]))
        if not os.path.isfile(glb_abs):
            failed.append((aid, f"GLB not found: {glb_abs}"))
            print(f"{aid:30s} ERROR GLB not found: {glb_abs}")
            continue
        try:
            w, l, h, scale = measure(glb_abs, th, ang)
        except Exception as exc:
            failed.append((aid, str(exc)))
            print(f"{aid:30s} ERROR {exc}")
            continue
        entry = build_entry(spec, w, l, h, scale)
        assets[aid] = entry
        added.append(aid)
        print(f"{aid:30s} {cat:12s} {f'{w}×{l}×{h}':22s} {scale:>10.5f}")

    print("-" * 78)
    print(f"added={len(added)} skipped={len(skipped)} failed={len(failed)}")
    for aid, why in failed:
        print(f"  FAILED {aid}: {why}")

    if args.dry_run:
        print("\n[dry-run] assets.json NOT modified.")
        return
    if added:
        bak = args.assets + ".bak"
        if not os.path.exists(bak):
            json.dump(catalogue, open(bak, "w"), indent=2)
            print(f"[backup] {bak}")
        json.dump(catalogue, open(args.assets, "w"), indent=2)
        print(f"[write] merged {len(added)} entries → {args.assets} "
              f"(total {len(assets)})")


if __name__ == "__main__":
    main()

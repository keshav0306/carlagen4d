"""
blender_render_asset.py
=======================
Blender script (run via `blender --background --python blender_render_asset.py`)
that:
  1. Reads scene_params.json produced by carla_setup.py.
  2. Imports multiple GLB assets and places them at their world positions.
  3. Converts the CARLA/UE4 camera pose → Blender camera pose.
  4. Configures the camera (focal length, sensor) to match CARLA intrinsics.
  5. Renders to:
       blender_asset.png   – RGBA (assets on black background)
       blender_depth.exr   – 32-bit Z-depth in metres (from camera origin)

Coordinate system conversion
─────────────────────────────
CARLA / Unreal Engine 4           Blender
  X  = forward                      X  = right
  Y  = right (left-handed!)         Y  = forward
  Z  = up                           Z  = up
  Left-handed system                Right-handed system

The transform chain:
  1. Convert location:  (X,Y,Z)_UE → (Y, X, Z)_Blender
  2. Convert rotation (UE roll/pitch/yaw, intrinsic, left-handed):
       pitch_bl = -pitch_ue
       yaw_bl   = -(yaw_ue - 90)
       roll_bl  = roll_ue
  3. Build a Blender rotation matrix from (roll_bl, pitch_bl, yaw_bl) using ZYX
     Euler order.
  4. Camera looks down its LOCAL -Z axis with +Y up.

Planar Surface Extension
────────────────────────
When an asset entry has "planar_surface": true, the following fields are used:
  - outer_loop  : list of {x, y} dicts in CARLA frame defining a closed polygon
  - asset_world_location.z : height (Z) above the ground plane (Z=0)

The GLB is assumed to be a homogeneous, roughly flat tile. The script will:
  1. Compute the AABB of the polygon in CARLA XY.
  2. Compute the axis-aligned bounding box of the GLB tile.
  3. Scale ONE tile to fill the AABB exactly (non-uniform XY scale allowed).
  4. If the GLB's native aspect ratio differs from the AABB's aspect ratio,
     the scaled tile alone already covers everything — no tiling needed, because
     we allow non-uniform scale.  However, to preserve the appearance of the
     material (avoid stretching), we use UNIFORM scaling to cover the longest
     axis and tile in the shorter axis direction.  This means:
       a. Scale uniformly so that the tile covers the AABB in the LONGER axis.
       b. Tile (repeat) copies along the SHORTER axis until the AABB is covered.
       c. Trim the tile row/column that overshoots by using Blender's object
          clipping via a Bool modifier with a cube cutter, OR (simpler / no
          modifier needed) just leave the overshoot — it falls outside the
          camera frustum or behind the polygon boundary and doesn't matter for
          the final render.
  5. A parent Empty ("PlanarRoot_NNN") is placed at the AABB centre in Blender
     coordinates at the requested Z height.  All tile copies are children.

Usage
─────
blender --background --python blender_render_asset.py -- \
        --params output/scene_params.json \
        --output-dir output
"""

import bpy
import sys
import os
import json
import math
from mathutils import Vector, Euler, Matrix
import mathutils
import numpy as np

# ── parse CLI args (everything after the bare '--') ───────────────────────────
argv = sys.argv
if "--" in argv:
    argv = argv[argv.index("--") + 1:]
else:
    argv = []

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--params",     required=True,  help="Path to scene_params.json")
ap.add_argument("--output-dir", default="output")
ap.add_argument("--samples",    default=128, type=int,
                help="Cycles samples (lower = faster, higher = less noise)")
ap.add_argument("--engine",     default="CYCLES",
                choices=["CYCLES", "BLENDER_EEVEE"],
                help="Render engine")
args = ap.parse_args(argv)

os.makedirs(args.output_dir, exist_ok=True)

# ── load scene params ─────────────────────────────────────────────────────────
with open(args.params, "r") as fh:
    params = json.load(fh)

cam_t    = params["camera_world_transform"]   # UE4 frame
K        = params["camera_intrinsics"]
assets   = params["assets"]                   # list of asset dicts
W        = int(params.get("image_w", K.get("width",  1920)))
H        = int(params.get("image_h", K.get("height", 1080)))
fov_deg  = float(K["fov_deg"])

print(f"[blender] Camera transform : {cam_t}")
print(f"[blender] Number of assets : {len(assets)}")

# ─────────────────────────────────────────────────────────────────────────────
#  Coordinate conversion helpers
# ─────────────────────────────────────────────────────────────────────────────

def carla_loc_to_blender(x, y, z):
    """
    bx = +carla_y  (right   -> Blender +X)
    by = +carla_x  (forward -> Blender +Y)
    bz = +carla_z  (up      -> Blender +Z)
    """
    return Vector((y, x, z))


def _carla_LH_rotmat(roll_deg, pitch_deg, yaw_deg):
    """3x3 rotation matrix for UE4/CARLA left-handed RPY (intrinsic Rz*Ry*Rx)."""
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    Rx = Matrix(((1,  0,            0          ),
                 (0,  math.cos(r),  math.sin(r)),
                 (0, -math.sin(r),  math.cos(r))))
    Ry = Matrix((( math.cos(p), 0, -math.sin(p)),
                 ( 0,           1,  0           ),
                 ( math.sin(p), 0,  math.cos(p))))
    Rz = Matrix((( math.cos(y), -math.sin(y), 0),
                 ( math.sin(y),  math.cos(y), 0),
                 ( 0,            0,           1)))
    return Rz @ Ry @ Rx


def carla_rot_to_blender_cam(roll_deg, pitch_deg, yaw_deg):
    """
    Full camera rotation matrix for Blender.
    M_bl  = R_loc @ M_carla_LH @ R_loc   (R_loc is its own inverse)
    Final = M_bl @ Rx(+90deg)             (camera base alignment)
    """
    R_loc = Matrix(((0, 1, 0), (1, 0, 0), (0, 0, 1)))
    M_lh  = _carla_LH_rotmat(roll_deg, pitch_deg, yaw_deg)
    M_bl  = R_loc @ M_lh @ R_loc
    Rx90  = Matrix.Rotation(math.radians(90.0), 3, 'X')
    return M_bl @ Rx90


def compute_focal_mm(fov_deg, sensor_w_mm=36.0):
    return (sensor_w_mm / 2.0) / math.tan(math.radians(fov_deg) / 2.0)


# ─────────────────────────────────────────────────────────────────────────────
#  Bounding-box helper
# ─────────────────────────────────────────────────────────────────────────────

def get_world_bbox(objects):
    """
    Return (min_corner, max_corner) as mathutils.Vector in world space,
    computed over every mesh object in *objects*.
    Returns None if no mesh objects found.
    """
    min_w = Vector(( float('inf'),  float('inf'),  float('inf')))
    max_w = Vector((-float('inf'), -float('inf'), -float('inf')))
    found = False
    for obj in objects:
        if obj.type != 'MESH':
            continue
        found = True
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            min_w = Vector((min(min_w.x, wc.x),
                            min(min_w.y, wc.y),
                            min(min_w.z, wc.z)))
            max_w = Vector((max(max_w.x, wc.x),
                            max(max_w.y, wc.y),
                            max(max_w.z, wc.z)))
    return (min_w, max_w) if found else None


# ─────────────────────────────────────────────────────────────────────────────
#  Planar surface builder
# ─────────────────────────────────────────────────────────────────────────────

def build_planar_surface(idx, asset_def, source_objects):
    """
    Tile the GLB source objects to cover the axis-aligned bounding box
    of the polygon defined by outer_loop (CARLA XY frame).

    Strategy
    ────────
    1.  Compute AABB of the polygon in CARLA frame → (aabb_cx, aabb_cy) centre,
        aabb_w (X extent), aabb_h (Y extent).
    2.  Convert AABB centre to Blender frame.
        Note: CARLA X→Blender Y, CARLA Y→Blender X, so
              aabb_w_carla (along CARLA-X) → aabb_d_blender (along Blender-Y)
              aabb_h_carla (along CARLA-Y) → aabb_w_blender (along Blender-X)
    3.  Measure the GLB tile's XY dims in Blender space.  The caller has
        already baked pre_scale into matrix_world XY, so these dims are in
        real-world metres.
    4.  Compute independent per-axis stretch factors:
          scale_x = aabb_bx / tile_bx
          scale_y = aabb_by / tile_by
        One single tile is placed; no tiling grid is needed.
    5.  The tile Empty receives scale (scale_x, scale_y, pre_scale):
          XY — stretched to cover the AABB exactly (non-uniform allowed).
          Z  — pre_scale only, so thickness is not distorted by the XY fit.
    6.  The tile Empty is parented to a PlanarRoot Empty at the AABB centre
        at the requested Z height.
    7.  Returns the root Empty.
    """

    # ── 1. Polygon AABB in CARLA frame ────────────────────────────────────
    outer_loop = asset_def["outer_loop"]  # list of {"x": ..., "y": ...}
    xs_carla = [pt["x"] for pt in outer_loop]
    ys_carla = [pt["y"] for pt in outer_loop]

    cx_carla = (max(xs_carla) + min(xs_carla)) / 2.0
    cy_carla = (max(ys_carla) + min(ys_carla)) / 2.0
    aabb_w_carla = max(xs_carla) - min(xs_carla)   # extent along CARLA-X
    aabb_h_carla = max(ys_carla) - min(ys_carla)   # extent along CARLA-Y

    # Z height comes from asset_world_location.z
    z_height = float(asset_def["asset_world_location"]["z"])

    print(f"[blender] PlanarSurface {idx}: CARLA AABB  cx={cx_carla:.3f} cy={cy_carla:.3f} "
          f"w(X)={aabb_w_carla:.3f} h(Y)={aabb_h_carla:.3f}  z={z_height:.3f}")

    # ── 2. AABB centre in Blender frame ───────────────────────────────────
    # carla_loc_to_blender: bx=carla_y, by=carla_x, bz=carla_z
    aabb_centre_bl = carla_loc_to_blender(cx_carla, cy_carla, z_height)

    # AABB extents in Blender frame:
    #   CARLA-X extent → Blender-Y extent
    #   CARLA-Y extent → Blender-X extent
    aabb_bx = aabb_h_carla   # Blender X ← CARLA Y
    aabb_by = aabb_w_carla   # Blender Y ← CARLA X

    print(f"[blender] PlanarSurface {idx}: Blender AABB centre={aabb_centre_bl} "
          f"Bx={aabb_bx:.3f} By={aabb_by:.3f}")

    # ── 3. Measure tile dims in Blender space ────────────────────────────
    # source_objects already have scale pre-applied to their matrix_world
    # (done by the caller before invoking this function), so bound_box
    # corners transformed by matrix_world give real-world metre sizes.
    tile_min = Vector(( float('inf'),  float('inf'),  float('inf')))
    tile_max = Vector((-float('inf'), -float('inf'), -float('inf')))
    for src in source_objects:
        if src.type != 'MESH':
            continue
        for corner in src.bound_box:
            wc = src.matrix_world @ Vector(corner)
            tile_min = Vector((min(tile_min.x, wc.x),
                               min(tile_min.y, wc.y),
                               min(tile_min.z, wc.z)))
            tile_max = Vector((max(tile_max.x, wc.x),
                               max(tile_max.y, wc.y),
                               max(tile_max.z, wc.z)))

    if tile_min.x == float('inf'):
        raise RuntimeError(f"[blender] PlanarSurface {idx}: no mesh found in source GLB")

    tile_dim = tile_max - tile_min
    tile_cx  = (tile_min.x + tile_max.x) / 2.0
    tile_cy  = (tile_min.y + tile_max.y) / 2.0
    tile_bx  = tile_dim.x      # tile width  in Blender X (already scaled)
    tile_by  = tile_dim.y      # tile depth  in Blender Y (already scaled)

    if tile_bx <= 0 or tile_by <= 0:
        raise RuntimeError(f"[blender] PlanarSurface {idx}: degenerate tile dims "
                           f"bx={tile_bx} by={tile_by}")

    print(f"[blender] PlanarSurface {idx}: tile dims (post-scale)  Bx={tile_bx:.4f} By={tile_by:.4f}")

    # ── 4. Non-uniform XY scale to cover the AABB exactly in one tile ─────
    # Each axis is scaled independently — no tiling needed, no uniform
    # scale constraint.  The tile empty carries (scale_x, scale_y, pre_scale)
    # so XY fills the AABB exactly while Z uses the raw pre_scale from JSON.
    scale_x = aabb_bx / tile_bx   # stretch to cover Blender-X exactly
    scale_y = aabb_by / tile_by   # stretch to cover Blender-Y exactly

    print(f"[blender] PlanarSurface {idx}: non-uniform tile scale  "
          f"Sx={scale_x:.4f} Sy={scale_y:.4f}  "
          f"covers AABB ({aabb_bx:.3f} × {aabb_by:.3f})")

    # ── 5. Create the root Empty ──────────────────────────────────────────
    bpy.ops.object.empty_add(type='PLAIN_AXES', location=aabb_centre_bl)
    planar_root = bpy.context.active_object
    planar_root.name = f"PlanarRoot_{idx:03d}"

    # ── 6. Create single tile ─────────────────────────────────────────────
    bpy.ops.object.select_all(action='DESELECT')
    tile_copies = []
    for src in source_objects:
        copy = src.copy()
        copy.data = src.data   # share mesh datablock — zero extra VRAM
        bpy.context.collection.objects.link(copy)
        copy.select_set(True)
        tile_copies.append(copy)

    bpy.ops.object.empty_add(type='PLAIN_AXES')
    tile_empty = bpy.context.active_object
    tile_empty.name = f"Tile_{idx:03d}_00_00"

    for obj in tile_copies:
        obj.parent = tile_empty

    # Re-centre tile copies so the pivot sits at the tile bbox centre
    for obj in tile_copies:
        obj.location.x -= tile_cx
        obj.location.y -= tile_cy

    # Non-uniform scale: XY fills AABB exactly; Z uses pre_scale (from caller)
    # so thickness is not stretched by the XY fit.
    tile_empty.scale = (scale_x, scale_y, pre_scale)

    # Single tile sits at the root origin (centre of AABB)
    tile_empty.location = Vector((0.0, 0.0, 0.0))
    tile_empty.parent = planar_root

    print(f"[blender] PlanarSurface {idx}: 1 tile placed  "
          f"covering AABB {aabb_bx:.3f}×{aabb_by:.3f} m²  "
          f"at z={z_height:.3f}")

    return planar_root


# ─────────────────────────────────────────────────────────────────────────────
#  Scene setup
# ─────────────────────────────────────────────────────────────────────────────

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)

scene = bpy.context.scene

# ── render settings ───────────────────────────────────────────────────────────
scene.render.engine = args.engine
scene.render.resolution_x = W
scene.render.resolution_y = H
scene.render.resolution_percentage = 100
scene.render.film_transparent = True

if args.engine == "CYCLES":
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.refresh_devices()
    for dev in prefs.devices:
        dev.use = True
    if any(d.type in ("CUDA", "OPTIX", "HIP", "METAL") for d in prefs.devices):
        scene.cycles.device = "GPU"
    else:
        scene.cycles.device = "CPU"

# ── compositor node tree (RGBA + depth EXR) ───────────────────────────────────
scene.use_nodes = True
tree = scene.node_tree
tree.nodes.clear()

view_layer = scene.view_layers[0]
view_layer.use_pass_z = True

rl = tree.nodes.new("CompositorNodeRLayers")
rl.location = (0, 0)

links = tree.links

rgba_out = tree.nodes.new("CompositorNodeOutputFile")
rgba_out.location = (500, 120)
rgba_out.format.file_format = "PNG"
rgba_out.format.color_mode  = "RGBA"
rgba_out.format.color_depth = "8"
rgba_out.base_path = os.path.abspath(args.output_dir)
rgba_out.file_slots[0].path = "blender_asset"
links.new(rl.outputs["Image"], rgba_out.inputs[0])

combine = tree.nodes.new("CompositorNodeCombineXYZ")
combine.location = (280, -120)
links.new(rl.outputs["Depth"], combine.inputs["X"])

depth_out = tree.nodes.new("CompositorNodeOutputFile")
depth_out.location = (500, -120)
depth_out.format.file_format = "OPEN_EXR_MULTILAYER"
depth_out.format.exr_codec   = "NONE"
depth_out.base_path = os.path.abspath(args.output_dir)
depth_out.file_slots[0].path = "blender_depth"
links.new(combine.outputs["Vector"], depth_out.inputs[0])

# ─────────────────────────────────────────────────────────────────────────────
#  Import unique GLBs once, then instance for each asset
# ─────────────────────────────────────────────────────────────────────────────

# Step 1: collect unique GLB paths and import each exactly once,
#         storing the resulting objects keyed by canonical path.
glb_to_objects: dict[str, list[bpy.types.Object]] = {}

for asset_def in assets:
    glb_path = os.path.realpath(asset_def["glb_path"])   # canonicalise
    if glb_path in glb_to_objects:
        print(f"[blender] GLB already imported, skipping: {glb_path}")
        continue

    print(f"[blender] Importing GLB: {glb_path}")
    bpy.ops.import_scene.gltf(filepath=glb_path)
    imported = list(bpy.context.selected_objects)
    if not imported:
        raise RuntimeError(f"No objects imported from {glb_path}")
    print(f"[blender]   Imported {len(imported)} object(s).")

    # Move imported objects into a dedicated collection so we can
    # duplicate them cleanly later without polluting the scene root.
    lib_col_name = f"__GLBLib__{os.path.basename(glb_path)}"
    lib_col = bpy.data.collections.new(lib_col_name)
    # Do NOT link to scene — acts as an off-scene library
    for obj in imported:
        # Unlink from all current scene collections, add to library collection
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        lib_col.objects.link(obj)

    glb_to_objects[glb_path] = imported


# ─────────────────────────────────────────────────────────────────────────────
#  Place assets  (regular GLB  OR  planar surface)
# ─────────────────────────────────────────────────────────────────────────────

# Step 2: for each asset entry, duplicate (deep copy) from the library
#         and place the copy at the correct world location.
for idx, asset_def in enumerate(assets):
    glb_path  = os.path.realpath(asset_def["glb_path"])
    source_objects = glb_to_objects[glb_path]

    # ── Branch: planar surface ────────────────────────────────────────────
    if asset_def.get("planar_surface", False):
        # Apply pre_scale to XY only in matrix_world so that
        # build_planar_surface measures correctly-sized XY tile dims.
        # Z is intentionally left unscaled here — the tile empty will
        # carry pre_scale on its Z axis so the thickness scales correctly
        # without being double-applied during the bbox measurement.
        pre_scale = float(asset_def.get("scale", 1.0))
        xy_scale_mat = Matrix((
            (pre_scale, 0,         0, 0),
            (0,         pre_scale, 0, 0),
            (0,         0,         1, 0),
            (0,         0,         0, 1),
        ))
        xy_scale_inv = Matrix((
            (1.0 / pre_scale, 0,              0, 0),
            (0,               1.0 / pre_scale, 0, 0),
            (0,               0,               1, 0),
            (0,               0,               0, 1),
        ))
        for src in source_objects:
            src.matrix_world = xy_scale_mat @ src.matrix_world
        build_planar_surface(idx, asset_def, source_objects)
        # Restore so other assets sharing the same GLB are not affected.
        for src in source_objects:
            src.matrix_world = xy_scale_inv @ src.matrix_world
        continue

    # ── Branch: regular asset (original behaviour) ────────────────────────
    asset_loc = asset_def["asset_world_location"]
    scale     = float(asset_def.get("scale", 1.0))
    roll_offset  = float(asset_def.get("roll_offset_deg",  0.0))
    pitch_offset = float(asset_def.get("pitch_offset_deg", 0.0))
    yaw_offset   = float(asset_def.get("yaw_offset_deg",   0.0))

    print(f"[blender] Asset {idx}: instancing {os.path.basename(glb_path)}  scale={scale}")

    # Deep-copy every source object (geometry + materials are shared via
    # Blender's internal datablock linking — no actual mesh duplication).
    bpy.ops.object.select_all(action='DESELECT')
    copied = []
    for src in source_objects:
        copy = src.copy()
        if src.data:
            copy.data = src.data   # shared datablock — zero extra VRAM
        bpy.context.collection.objects.link(copy)
        copy.select_set(True)
        copied.append(copy)

    # Parent under a new empty root for this asset instance
    bpy.ops.object.empty_add(type='PLAIN_AXES')
    asset_root = bpy.context.active_object
    asset_root.name = f"AssetRoot_{idx:03d}"

    for obj in copied:
        obj.parent = asset_root

    # ── re-centre: shift children so bbox centre sits at root origin ──────
    min_corner = mathutils.Vector(( float('inf'),  float('inf'),  float('inf')))
    max_corner = mathutils.Vector((-float('inf'), -float('inf'), -float('inf')))

    for obj in copied:
        for v in obj.bound_box:
            wv = obj.matrix_world @ mathutils.Vector(v)
            min_corner = mathutils.Vector((min(min_corner.x, wv.x),
                                           min(min_corner.y, wv.y),
                                           min(min_corner.z, wv.z)))
            max_corner = mathutils.Vector((max(max_corner.x, wv.x),
                                           max(max_corner.y, wv.y),
                                           max(max_corner.z, wv.z)))

    center = (min_corner + max_corner) / 2.0
    for obj in copied:
        obj.location -= center

    # ── place at UE4 → Blender world position ─────────────────────────────
    asset_bl_loc = carla_loc_to_blender(
        asset_loc["x"], asset_loc["y"], asset_loc["z"]
    )
    asset_root.location = asset_bl_loc
    asset_root.scale    = (scale, scale, scale)

    asset_root.rotation_euler = (
        math.radians(roll_offset),
        math.radians(pitch_offset),
        math.radians(yaw_offset),
    )

    print(f"[blender]   Placed at Blender location {asset_bl_loc}  scale={scale}")


# ── world lighting (uniform white HDRI-style) ─────────────────────────────────
world = scene.world
world.use_nodes = True
w_nodes = world.node_tree.nodes
w_links = world.node_tree.links
w_nodes.clear()

bg = w_nodes.new(type='ShaderNodeBackground')
bg.inputs['Color'].default_value    = (1, 1, 1, 1)
bg.inputs['Strength'].default_value = 1.0

w_out = w_nodes.new(type='ShaderNodeOutputWorld')
w_links.new(bg.outputs['Background'], w_out.inputs['Surface'])

# ── camera ────────────────────────────────────────────────────────────────────
bpy.ops.object.camera_add()
cam_obj  = bpy.context.active_object
cam_data = cam_obj.data
cam_obj.name = "CarlaCamera"

sensor_w               = 36.0
cam_data.sensor_width  = sensor_w
cam_data.sensor_height = sensor_w * H / W
cam_data.lens_unit     = 'MILLIMETERS'
cam_data.lens          = compute_focal_mm(fov_deg, sensor_w)
cam_data.clip_start    = 0.01
cam_data.clip_end      = 1000.0

cam_bl  = carla_loc_to_blender(cam_t["x"], cam_t["y"], cam_t["z"])
cam_mat = carla_rot_to_blender_cam(cam_t["roll"], cam_t["pitch"], cam_t["yaw"])
cam_obj.location       = cam_bl
cam_obj.rotation_euler = cam_mat.to_euler('XYZ')
scene.camera           = cam_obj

print(f"[blender] Camera CARLA ({cam_t['x']:.2f}, {cam_t['y']:.2f}, {cam_t['z']:.2f})"
      f" yaw={cam_t['yaw']:.1f} -> Blender {cam_bl}")
print(f"[blender] Camera focal length = {cam_data.lens:.2f} mm  (fov={fov_deg} deg)")

# ── render ────────────────────────────────────────────────────────────────────
print("[blender] Starting render …")
bpy.ops.render.render(write_still=False)
print("[blender] Render complete.")
print(f"[blender] RGBA  → {os.path.join(args.output_dir, 'blender_asset0001.png')}")
print(f"[blender] Depth → {os.path.join(args.output_dir, 'blender_depth0001.exr')}")

# ─────────────────────────────────────────────────────────────────────────────
#  Per-asset diagnostics
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 64)
print("  ASSET DIAGNOSTICS")
print("=" * 64)

root_prefixes = ("AssetRoot_", "PlanarRoot_")

for root_obj in sorted(
    (o for o in bpy.data.objects
     if any(o.name.startswith(p) for p in root_prefixes)),
    key=lambda o: o.name,
):
    is_planar = root_obj.name.startswith("PlanarRoot_")
    idx       = root_obj.name.split("_")[-1]
    label     = "Planar" if is_planar else "Asset"

    # Collect all mesh descendants
    def collect_mesh_descendants(root):
        result = []
        for obj in bpy.data.objects:
            # Walk up parent chain
            cur = obj
            while cur is not None:
                if cur == root:
                    if obj.type == 'MESH':
                        result.append(obj)
                    break
                cur = cur.parent
        return result

    mesh_children = collect_mesh_descendants(root_obj)

    # ── world-space bounding box over all mesh descendants ────────────────
    min_w = Vector(( float('inf'),  float('inf'),  float('inf')))
    max_w = Vector((-float('inf'), -float('inf'), -float('inf')))

    for obj in mesh_children:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            min_w = Vector((min(min_w.x, wc.x),
                            min(min_w.y, wc.y),
                            min(min_w.z, wc.z)))
            max_w = Vector((max(max_w.x, wc.x),
                            max(max_w.y, wc.y),
                            max(max_w.z, wc.z)))

    if min_w.x == float('inf'):
        print(f"\n[{label} {idx}] {root_obj.name}  — no mesh descendants found, skipping.")
        continue

    dim              = max_w - min_w
    bb_centre_world  = (min_w + max_w) / 2.0
    origin_world     = root_obj.matrix_world.translation.copy()
    origin_vs_centre = origin_world - bb_centre_world
    scale_val        = root_obj.scale.copy()

    print(f"\n[{label} {idx}] {root_obj.name}")
    print(f"  GLB path          : {assets[int(idx)]['glb_path']}")
    if is_planar:
        loop = assets[int(idx)].get("outer_loop", [])
        print(f"  Outer loop pts    : {len(loop)}")
    print(f"  Scale (x, y, z)   : ({scale_val.x:.4f}, {scale_val.y:.4f}, {scale_val.z:.4f})")
    print(f"  Dimensions (m)")
    print(f"    Width  (X)      : {dim.x:.4f}")
    print(f"    Depth  (Y)      : {dim.y:.4f}")
    print(f"    Height (Z)      : {dim.z:.4f}")
    print(f"  BBox min  (world) : ({min_w.x:.4f}, {min_w.y:.4f}, {min_w.z:.4f})")
    print(f"  BBox max  (world) : ({max_w.x:.4f}, {max_w.y:.4f}, {max_w.z:.4f})")
    print(f"  BBox centre       : ({bb_centre_world.x:.4f}, {bb_centre_world.y:.4f}, {bb_centre_world.z:.4f})")
    print(f"  Origin (world)    : ({origin_world.x:.4f}, {origin_world.y:.4f}, {origin_world.z:.4f})")
    print(f"  Origin vs centre  : ({origin_vs_centre.x:.4f}, {origin_vs_centre.y:.4f}, {origin_vs_centre.z:.4f})")

print("\n" + "=" * 64)
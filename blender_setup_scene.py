"""
blender_setup_scene.py
======================
Run ONCE to import all GLB assets and save a reusable .blend file.
No render happens here — just scene setup + save.

Usage
─────
blender --background --python blender_setup_scene.py -- \
        --params output/scene_params.json \
        --output-dir output \
        --blend-out output/scene.blend

After this, use blender_render_camera.py for each camera pose.
"""

import bpy
import sys
import os
import struct
import json
import math
from mathutils import Vector, Euler, Matrix
import mathutils

# ── CLI args ──────────────────────────────────────────────────────────────────
argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--params",     required=True)
ap.add_argument("--output-dir", default="output")
ap.add_argument("--blend-out",  default="output/scene.blend",
                help="Where to save the reusable .blend file")
ap.add_argument("--samples",    default=128, type=int)
ap.add_argument("--engine",     default="CYCLES",
                choices=["CYCLES", "BLENDER_EEVEE"])
args = ap.parse_args(argv)

os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(os.path.dirname(os.path.abspath(args.blend_out)), exist_ok=True)


# ── Cycles device ─────────────────────────────────────────────────────────────
def enable_cycles_gpu():
    """Turn on GPU rendering and return the device string for scene.cycles.device.

    ``compute_device_type`` defaults to NONE, and without setting it
    ``prefs.devices`` lists only the CPU — so the old check always fell through
    to CPU and every render ran on the processor. The preference lives in the
    session, not in the .blend, so the batch renderer must call this too.
    Honours CUDA_VISIBLE_DEVICES (Blender only sees the allowed GPUs).
    """
    # OPT-IN. On this host CUDA/OptiX rendering reliably wedges Blender in an
    # uninterruptible D state inside the NVIDIA UVM driver
    # (uvm_gpu_retain_by_uuid) — frames render, then the process never exits and
    # cannot be killed, stalling the caller that waits on it. CPU rendering is
    # slower but dependable, so it stays the default until the driver issue is
    # resolved. Set BLENDER_USE_GPU=1 to try the GPU.
    if os.environ.get("BLENDER_USE_GPU", "").strip() not in ("1", "true", "yes"):
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    backends = [b.strip().upper() for b in os.environ.get(
        "BLENDER_CYCLES_BACKENDS", "CUDA,OPTIX,HIP,METAL,ONEAPI").split(",") if b.strip()]
    for backend in backends:
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue                      # backend not compiled in
        prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if not gpus:
            continue
        for d in prefs.devices:
            d.use = (d.type == backend)   # GPU only; mixing in the CPU is slower
        print(f"[blender] Cycles on {backend}: "
              f"{', '.join(d.name for d in gpus)}")
        return "GPU"
    print("[blender] WARNING: no Cycles GPU backend available — rendering on CPU")
    return "CPU"

# ── load params ───────────────────────────────────────────────────────────────
with open(args.params, "r") as fh:
    params = json.load(fh)

cam_t   = params["camera_world_transform"]
K       = params["camera_intrinsics"]
assets  = params["assets"]

# Drop assets whose GLB is absent. bpy.ops.import_scene.gltf() raises
# "Error: Please select a file" on a missing path, which aborts the whole
# scene build — one missing catalogue file would otherwise lose all 300
# rendered frames. Filtering here (rather than skipping inside the import
# loop) keeps the later placement loop's glb_to_objects[...] lookup total.
_missing = sorted({a["glb_path"] for a in assets
                   if not os.path.isfile(os.path.realpath(a["glb_path"]))})
if _missing:
    print(f"[setup] WARNING: skipping {len(_missing)} asset(s) with no GLB on disk:")
    for _m in _missing:
        print(f"[setup]   missing: {_m}")
    assets = [a for a in assets
              if os.path.isfile(os.path.realpath(a["glb_path"]))]
print(f"[setup] {len(assets)} asset(s) to place.")
W       = int(params.get("image_w", K.get("width",  1920)))
H       = int(params.get("image_h", K.get("height", 1080)))
fov_deg = float(K["fov_deg"])

# ── coordinate helpers (identical to original) ────────────────────────────────
def carla_loc_to_blender(x, y, z):
    return Vector((y, x, z))

def _carla_LH_rotmat(roll_deg, pitch_deg, yaw_deg):
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    Rx = Matrix(((1, 0, 0), (0, math.cos(r), math.sin(r)), (0, -math.sin(r), math.cos(r))))
    Ry = Matrix(((math.cos(p), 0, -math.sin(p)), (0, 1, 0), (math.sin(p), 0, math.cos(p))))
    Rz = Matrix(((math.cos(y), -math.sin(y), 0), (math.sin(y), math.cos(y), 0), (0, 0, 1)))
    return Rz @ Ry @ Rx

def carla_rot_to_blender_cam(roll_deg, pitch_deg, yaw_deg):
    R_loc = Matrix(((0, 1, 0), (1, 0, 0), (0, 0, 1)))
    M_bl  = R_loc @ _carla_LH_rotmat(roll_deg, pitch_deg, yaw_deg) @ R_loc
    return M_bl @ Matrix.Rotation(math.radians(90.0), 3, 'X')

def compute_focal_mm(fov_deg, sensor_w_mm=36.0):
    return (sensor_w_mm / 2.0) / math.tan(math.radians(fov_deg) / 2.0)

def build_planar_surface(idx, asset_def, source_objects, pre_scale):
    outer_loop  = asset_def["outer_loop"]
    xs_carla    = [pt["x"] for pt in outer_loop]
    ys_carla    = [pt["y"] for pt in outer_loop]
    cx_carla    = (max(xs_carla) + min(xs_carla)) / 2.0
    cy_carla    = (max(ys_carla) + min(ys_carla)) / 2.0
    aabb_w_carla = max(xs_carla) - min(xs_carla)
    aabb_h_carla = max(ys_carla) - min(ys_carla)
    z_height     = float(asset_def["asset_world_location"]["z"])

    aabb_centre_bl = carla_loc_to_blender(cx_carla, cy_carla, z_height)
    aabb_bx = aabb_h_carla
    aabb_by = aabb_w_carla

    tile_min = Vector(( 1e18,  1e18,  1e18))
    tile_max = Vector((-1e18, -1e18, -1e18))
    for src in source_objects:
        if src.type != 'MESH':
            continue
        for corner in src.bound_box:
            wc = src.matrix_world @ Vector(corner)
            tile_min = Vector((min(tile_min.x, wc.x), min(tile_min.y, wc.y), min(tile_min.z, wc.z)))
            tile_max = Vector((max(tile_max.x, wc.x), max(tile_max.y, wc.y), max(tile_max.z, wc.z)))

    tile_dim = tile_max - tile_min
    tile_cx  = (tile_min.x + tile_max.x) / 2.0
    tile_cy  = (tile_min.y + tile_max.y) / 2.0
    scale_x  = aabb_bx / tile_dim.x
    scale_y  = aabb_by / tile_dim.y

    bpy.ops.object.empty_add(type='PLAIN_AXES', location=aabb_centre_bl)
    planar_root = bpy.context.active_object
    planar_root.name = f"PlanarRoot_{idx:03d}"

    sem_index = semantic_index_for(asset_def["glb_path"])
    bpy.ops.object.select_all(action='DESELECT')
    tile_copies = []
    for src in source_objects:
        copy = src.copy()
        copy.data = src.data
        copy.pass_index = sem_index
        bpy.context.collection.objects.link(copy)
        copy.name = f"SEM{sem_index:02d}_{copy.name}"   # Cryptomatte hashes the name, so carry the class in it
        copy.select_set(True)
        tile_copies.append(copy)

    bpy.ops.object.empty_add(type='PLAIN_AXES')
    tile_empty = bpy.context.active_object
    tile_empty.name = f"Tile_{idx:03d}_00_00"

    for obj in tile_copies:
        obj.parent = tile_empty
        obj.location.x -= tile_cx
        obj.location.y -= tile_cy

    tile_empty.scale    = (scale_x, scale_y, pre_scale)
    tile_empty.location = Vector((0.0, 0.0, 0.0))
    tile_empty.parent   = planar_root
    return planar_root

# ── clear default scene ───────────────────────────────────────────────────────
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
scene = bpy.context.scene

# ── render settings ───────────────────────────────────────────────────────────
scene.render.engine              = args.engine
scene.render.resolution_x        = W
scene.render.resolution_y        = H
scene.render.resolution_percentage = 100
scene.render.film_transparent    = True

if args.engine == "CYCLES":
    scene.cycles.samples        = args.samples
    scene.cycles.use_denoising  = True
    scene.cycles.device         = enable_cycles_gpu()

# ── compositor (output paths are overridden at render time) ───────────────────
scene.use_nodes = True
tree = scene.node_tree
tree.nodes.clear()
view_layer = scene.view_layers[0]
view_layer.use_pass_z = True
# Object-index pass: the CARLA semantic camera only sees the CARLA layer, so every building, tree
# and hedge that Blender composites into the RGB was previously missing from the semantic label
# (the frames came back as sky + unlabelled road). Each asset is tagged with its CARLA semantic id
# below and rendered into this pass, so the compositor can paint the same pixels it blends.
# EEVEE has no object-index pass (verified: 'IndexOB' is absent from the Render Layers node under
# BLENDER_EEVEE but present under CYCLES), so the class raster comes from Cryptomatte instead, which
# EEVEE does support. Each object's id is a float derived from a MurmurHash3 of its name, so naming
# every asset with its class prefix lets the compositor recover the class exactly.
view_layer.use_pass_cryptomatte_object = True
view_layer.pass_cryptomatte_depth = 2

rl = tree.nodes.new("CompositorNodeRLayers");  rl.location = (0, 0)
links = tree.links

rgba_out            = tree.nodes.new("CompositorNodeOutputFile")
rgba_out.location   = (500, 120)
rgba_out.format.file_format  = "PNG"
rgba_out.format.color_mode   = "RGBA"
rgba_out.format.color_depth  = "8"
rgba_out.base_path           = os.path.abspath(args.output_dir)
rgba_out.file_slots[0].path  = "blender_asset"
rgba_out.name                = "RGBA_Output"   # named so render script can find it
links.new(rl.outputs["Image"], rgba_out.inputs[0])

depth_out           = tree.nodes.new("CompositorNodeOutputFile")
depth_out.location  = (500, -120)
# Single-layer OPEN_EXR (not MULTILAYER): for multilayer the node treats
# base_path as a FILE prefix and writes "<output_dir>0001.exr" one level UP,
# which the compositor can't find (it then loaded a stale parent EXR). Single
# layer treats base_path as a directory and file_slots[0].path as the filename,
# so the depth lands predictably at "<output_dir>/blender_depth0001.exr".
depth_out.format.file_format = "OPEN_EXR"
depth_out.format.exr_codec   = "NONE"
depth_out.format.color_mode  = "RGB"
depth_out.format.color_depth = "32"
depth_out.base_path          = os.path.abspath(args.output_dir)
depth_out.file_slots[0].path = "blender_depth"
depth_out.name               = "Depth_Output"  # named so render script can find it
depth_rgb = tree.nodes.new("CompositorNodeCombineColor")
depth_rgb.mode = "RGB"
for channel in ("Red", "Green", "Blue"):
    links.new(rl.outputs["Depth"], depth_rgb.inputs[channel])
links.new(depth_rgb.outputs["Image"], depth_out.inputs[0])

index_out           = tree.nodes.new("CompositorNodeOutputFile")
index_out.location  = (500, -360)
index_out.format.file_format = "OPEN_EXR"
index_out.format.exr_codec   = "NONE"
index_out.format.color_mode  = "RGB"
index_out.format.color_depth = "32"
index_out.base_path          = os.path.abspath(args.output_dir)
index_out.file_slots[0].path = "blender_index"
index_out.name               = "Index_Output"  # named so render script can find it
index_out.format.color_mode = "RGBA"          # Cryptomatte packs (id0, cov0, id1, cov1)
if "CryptoObject00" in rl.outputs:
    links.new(rl.outputs["CryptoObject00"], index_out.inputs[0])
else:
    print("[setup] WARNING: no Cryptomatte pass on this engine - asset semantic labels disabled")
    tree.nodes.remove(index_out)


# ── CARLA semantic ids for the Blender assets ─────────────────────────────────
# Matched to CARLA's CityScapes tag numbering, which is what the semantic camera writes, so the
# composited labels are drawn from the same vocabulary as the CARLA layer underneath them.
SEM_BUILDING, SEM_FENCE, SEM_POLE, SEM_VEGETATION, SEM_TERRAIN, SEM_OTHER = 3, 5, 5, 9, 10, 22
SEM_ROAD_LINE = 24
SEM_KEYWORDS = (
    (("building", "residential", "skyscraper", "house", "shop", "apartment", "tower", "nyc", "city_"), SEM_BUILDING),
    (("tree", "bush", "shrub", "hedge", "plant", "palm", "pine", "foliage"), SEM_VEGETATION),
    (("grass", "lawn", "terrain", "dirt", "ground"), SEM_TERRAIN),
    (("fence", "wall", "railing", "barrier"), SEM_FENCE),
    (("pole", "lamp", "streetlight", "sign", "post"), SEM_POLE),
)


def _mm3_32(key: bytes, seed: int = 0) -> int:
    """MurmurHash3 x86_32 - the hash Cryptomatte uses to turn an object name into an id."""
    c1, c2, mask = 0xcc9e2d51, 0x1b873593, 0xffffffff
    h, nblocks = seed, len(key) // 4
    for i in range(nblocks):
        k = int.from_bytes(key[i * 4:i * 4 + 4], "little")
        k = (k * c1) & mask
        k = ((k << 15) | (k >> 17)) & mask
        k = (k * c2) & mask
        h ^= k
        h = ((h << 13) | (h >> 19)) & mask
        h = (h * 5 + 0xe6546b64) & mask
    k, tail = 0, key[nblocks * 4:]
    for i, b in enumerate(tail):
        k |= b << (8 * i)
    if tail:
        k = (k * c1) & mask
        k = ((k << 15) | (k >> 17)) & mask
        k = (k * c2) & mask
        h ^= k
    h ^= len(key)
    h ^= h >> 16
    h = (h * 0x85ebca6b) & mask
    h ^= h >> 13
    h = (h * 0xc2b2ae35) & mask
    h ^= h >> 16
    return h


def cryptomatte_id(name: str) -> float:
    """Object name -> the float id Cryptomatte writes, per the Cryptomatte specification."""
    h = _mm3_32(name.encode("utf-8"))
    exponent = (h >> 23) & 255
    if exponent in (0, 255):                 # NaN/Inf patterns are remapped by the spec
        h ^= 1 << 23
    return struct.unpack("<f", struct.pack("<I", h))[0]


def semantic_index_for(glb_path):
    """CARLA semantic id for an asset, matched on its file name."""
    stem = os.path.basename(glb_path).lower()
    for keys, sem in SEM_KEYWORDS:
        if any(k in stem for k in keys):
            return sem
    return SEM_OTHER          # rendered, so better labelled 'other' than left as sky


# ── import GLBs once, keyed by canonical path ─────────────────────────────────
glb_to_objects: dict[str, list] = {}

for asset_def in assets:
    glb_path = os.path.realpath(asset_def["glb_path"])
    if glb_path in glb_to_objects:
        continue
    print(f"[setup] Importing GLB: {glb_path}")
    bpy.ops.import_scene.gltf(filepath=glb_path)
    imported = list(bpy.context.selected_objects)
    if not imported:
        raise RuntimeError(f"No objects imported from {glb_path}")

    lib_col = bpy.data.collections.new(f"__GLBLib__{os.path.basename(glb_path)}")
    for obj in imported:
        for col in list(obj.users_collection):
            col.objects.unlink(obj)
        lib_col.objects.link(obj)

    glb_to_objects[glb_path] = imported
    print(f"[setup]   {len(imported)} object(s) stored.")

# ── place assets ──────────────────────────────────────────────────────────────
for idx, asset_def in enumerate(assets):
    glb_path       = os.path.realpath(asset_def["glb_path"])
    source_objects = glb_to_objects[glb_path]

    if asset_def.get("planar_surface", False):
        pre_scale = float(asset_def.get("scale", 1.0))
        xy_scale_mat = Matrix(((pre_scale,0,0,0),(0,pre_scale,0,0),(0,0,1,0),(0,0,0,1)))
        xy_scale_inv = Matrix(((1/pre_scale,0,0,0),(0,1/pre_scale,0,0),(0,0,1,0),(0,0,0,1)))
        for src in source_objects:
            src.matrix_world = xy_scale_mat @ src.matrix_world
        build_planar_surface(idx, asset_def, source_objects, pre_scale)
        for src in source_objects:
            src.matrix_world = xy_scale_inv @ src.matrix_world
        continue

    asset_loc    = asset_def["asset_world_location"]
    scale        = float(asset_def.get("scale", 1.0))
    roll_offset  = float(asset_def.get("roll_offset_deg",  0.0))
    pitch_offset = float(asset_def.get("pitch_offset_deg", 0.0))
    yaw_offset   = float(asset_def.get("yaw_offset_deg",   0.0))

    sem_index = semantic_index_for(glb_path)
    bpy.ops.object.select_all(action='DESELECT')
    copied = []
    for src in source_objects:
        copy = src.copy()
        if src.data:
            copy.data = src.data
        copy.pass_index = sem_index
        bpy.context.collection.objects.link(copy)
        copy.name = f"SEM{sem_index:02d}_{copy.name}"   # Cryptomatte hashes the name, so carry the class in it
        copy.select_set(True)
        copied.append(copy)

    bpy.ops.object.empty_add(type='PLAIN_AXES')
    asset_root = bpy.context.active_object
    asset_root.name = f"AssetRoot_{idx:03d}"
    for obj in copied:
        obj.parent = asset_root

    # Centre the model on its visible geometry, measured AFTER the copies hang off the root
    # (the root is still at the origin, unscaled, unrotated). Measuring before re-parenting
    # used the original node hierarchy and included helper EMPTYs, so GLBs with a node
    # hierarchy were shifted metres away from their planned position.
    bpy.context.view_layer.update()
    min_c = mathutils.Vector(( 1e18,  1e18,  1e18))
    max_c = mathutils.Vector((-1e18, -1e18, -1e18))
    for obj in ([o for o in copied if o.type == 'MESH'] or copied):
        for v in obj.bound_box:
            wv = obj.matrix_world @ mathutils.Vector(v)
            min_c = mathutils.Vector((min(min_c.x,wv.x), min(min_c.y,wv.y), min(min_c.z,wv.z)))
            max_c = mathutils.Vector((max(max_c.x,wv.x), max(max_c.y,wv.y), max(max_c.z,wv.z)))
    center = (min_c + max_c) / 2.0
    for obj in copied:
        obj.location -= center

    asset_root.location       = carla_loc_to_blender(asset_loc["x"], asset_loc["y"], asset_loc["z"])
    asset_root.scale          = (scale, scale, scale)
    asset_root.rotation_euler = (math.radians(roll_offset), math.radians(pitch_offset), math.radians(yaw_offset))
    # Sit the model on the ground: catalogue z offsets do not always match a model's real
    # extent (buildings floating several metres up or sunk into the grass). With ground_z in
    # the sidecar, move the asset so its lowest point after scale and rotation is there.
    if asset_def.get("ground_z") is not None:
        bpy.context.view_layer.update()
        lowest = min((obj.matrix_world @ mathutils.Vector(v)).z for obj in copied for v in obj.bound_box)
        asset_root.location.z += float(asset_def["ground_z"]) - lowest
    print(f"[setup] Asset {idx} placed.")

# ── ground surfaces (fill block interiors so no bare CARLA terrain shows) ──────
# Each polygon is a filled n-gon in CARLA world coords, built as opaque grass so
# it composites over CARLA's default brown terrain AND catches asset shadows.
ground_polys = params.get("ground_polygons", []) or []
for gi, gpoly in enumerate(ground_polys):
    loop = gpoly.get("outer_loop", [])
    if len(loop) < 3:
        continue
    gz_poly = float(gpoly.get("z", 0.0))
    # Micro-stagger each ground a few mm in Z by draw index so that any residual
    # overlap between adjacent block grounds resolves to the topmost surface
    # instead of z-fighting (which renders as a black wedge in the lit scene).
    # (2 mm steps: grounds sit GROUND_BELOW_ROAD = 0.2 m under the road, so the stagger must
    # stay well inside that for maps with dozens of plots)
    gz_poly += min(gi, 50) * 0.002
    # Build the outer loop and any road holes as separate contours, then
    # triangulate the polygon-with-holes so grass can reach the curb while the
    # road corridors stay as genuine holes (a single n-gon face cannot express
    # holes). tessellate_polygon takes [outer, hole0, hole1, ...] and returns
    # triangles indexing into the concatenated contour vertices.
    import mathutils
    # per-vertex z (terrain-following grounds on maps with elevation) when given, else the polygon's z
    stagger = gz_poly - float(gpoly.get("z", 0.0))
    outer_verts = [tuple(carla_loc_to_blender(pt["x"], pt["y"], float(pt["z"]) + stagger if "z" in pt else gz_poly))
                   for pt in loop]
    contours = [[mathutils.Vector(v) for v in outer_verts]]
    for hole in (gpoly.get("holes", []) or []):
        if len(hole) >= 3:
            hv = [tuple(carla_loc_to_blender(pt["x"], pt["y"], float(pt["z"]) + stagger if "z" in pt else gz_poly))
                  for pt in hole]
            contours.append([mathutils.Vector(v) for v in hv])

    verts = [tuple(v) for c in contours for v in c]
    if len(contours) == 1:
        # No holes → keep the cheap single n-gon (auto-triangulated by Blender).
        faces = [list(range(len(verts)))]
        # Ensure CCW winding so the face normal points +Z (up).
        area2 = 0.0
        for i in range(len(verts)):
            x1, y1 = verts[i][0], verts[i][1]
            x2, y2 = verts[(i + 1) % len(verts)][0], verts[(i + 1) % len(verts)][1]
            area2 += x1 * y2 - x2 * y1
        if area2 < 0:
            verts = list(reversed(verts))
    else:
        tris = mathutils.geometry.tessellate_polygon(contours)
        faces = []
        for tri in tris:
            a, b, c = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            # Force each triangle CCW in XY so its normal points +Z (up).
            cross_z = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            faces.append([tri[0], tri[2], tri[1]] if cross_z < 0 else list(tri))
    gmesh = bpy.data.meshes.new(f"GroundMesh_{gi:03d}")
    gobj = bpy.data.objects.new(f"Ground_{gi:03d}", gmesh)
    gobj.pass_index = SEM_TERRAIN
    bpy.context.collection.objects.link(gobj)
    gobj.name = f"SEM{SEM_TERRAIN:02d}_{gobj.name}"
    gmesh.from_pydata(verts, [], faces)
    gmesh.update()
    col = gpoly.get("color", [0.14, 0.22, 0.10])
    gmat = bpy.data.materials.new(f"GroundMat_{gi:03d}")
    gmat.use_nodes = True
    gbsdf = gmat.node_tree.nodes.get("Principled BSDF")
    gbsdf.inputs["Base Color"].default_value = (col[0], col[1], col[2], 1.0)
    gbsdf.inputs["Roughness"].default_value = 0.95
    if "Specular IOR Level" in gbsdf.inputs:
        gbsdf.inputs["Specular IOR Level"].default_value = 0.1
    elif "Specular" in gbsdf.inputs:
        gbsdf.inputs["Specular"].default_value = 0.1
    gobj.data.materials.append(gmat)
    print(f"[setup] Ground polygon {gi} ({len(verts)} verts) at z={gz_poly:.2f}")

# ── lane markings (road_marks.build_road_marks) ────────────────────────────────
# Flat paint quads a few cm above CARLA's road surface; the depth composite keeps them on
# the road and behind anything nearer (vehicles, other roads, buildings).
# Paint has to read against CARLA's road. A generated map gets an untextured light-grey road
# surface, so at 0.80 the paint sat only ~11/255 above it; the same scanline in stock Town03
# shows ~27. These values plus a little emission put the markings clearly above the road in
# sun and in shade, which is what the hand-built CARLA towns look like.
MARK_COLORS = {"white": (0.96, 0.96, 0.94), "yellow": (0.95, 0.63, 0.03)}
MARK_EMISSION = 0.35        # lifts paint that falls in a building or vehicle shadow
for mcol, quads in (params.get("road_marks") or {}).items():
    if not quads:
        continue
    verts, faces = [], []
    for q in quads:
        pts = [carla_loc_to_blender(q[3 * k], q[3 * k + 1], q[3 * k + 2]) for k in range(4)]
        area2 = sum(pts[i].x * pts[(i + 1) % 4].y - pts[(i + 1) % 4].x * pts[i].y for i in range(4))
        if area2 < 0:
            pts.reverse()                           # normal up (+Z)
        base = len(verts)
        verts.extend(tuple(v) for v in pts)
        faces.append([base, base + 1, base + 2, base + 3])
    mmesh = bpy.data.meshes.new(f"RoadMarks_{mcol}")
    mobj = bpy.data.objects.new(f"RoadMarks_{mcol}", mmesh)
    mobj.pass_index = SEM_ROAD_LINE
    bpy.context.collection.objects.link(mobj)
    mobj.name = f"SEM{SEM_ROAD_LINE:02d}_{mobj.name}"
    mmesh.from_pydata(verts, [], faces)
    mmesh.update()
    mmat = bpy.data.materials.new(f"RoadMarkMat_{mcol}")
    mmat.use_nodes = True
    mb = mmat.node_tree.nodes.get("Principled BSDF")
    c = MARK_COLORS.get(mcol, MARK_COLORS["white"])
    mb.inputs["Base Color"].default_value = (c[0], c[1], c[2], 1.0)
    mb.inputs["Roughness"].default_value = 0.45
    # socket names differ between Blender 3.x ("Emission") and 4.x ("Emission Color")
    for _ename in ("Emission Color", "Emission"):
        if _ename in mb.inputs:
            mb.inputs[_ename].default_value = (c[0], c[1], c[2], 1.0)
            break
    if "Emission Strength" in mb.inputs:
        mb.inputs["Emission Strength"].default_value = MARK_EMISSION
    # one-sided like CARLA's road surface: from under a bridge the deck is invisible, so its paint
    # must be too (it rendered as lines floating in the sky)
    mmat.use_backface_culling = True
    mobj.data.materials.append(mmat)
    try:
        mobj.visible_shadow = False                 # paint casts no shadow
    except AttributeError:
        pass
    print(f"[setup] road marks: {len(faces)} {mcol} quad(s)")

# ── world lighting ─────────────────────────────────────────────────────────────
# A dim sky-tinted ambient provides fill; the CARLA-matched sun (below) is the
# key light and casts the directional shadows.
world = scene.world
world.use_nodes = True
w_nodes = world.node_tree.nodes
w_links = world.node_tree.links
w_nodes.clear()
bg      = w_nodes.new(type='ShaderNodeBackground')
bg.inputs['Color'].default_value    = (0.52, 0.60, 0.72, 1.0)
bg.inputs['Strength'].default_value = 0.55
w_out = w_nodes.new(type='ShaderNodeOutputWorld')
w_links.new(bg.outputs['Background'], w_out.inputs['Surface'])

# ── sun (matches CARLA weather sun_azimuth/altitude → consistent shadows) ──────
sun_params = params.get("sun") or {}
if sun_params:
    az = math.radians(float(sun_params.get("azimuth_deg", 150.0)))
    alt = math.radians(float(sun_params.get("altitude_deg", 60.0)))
    # Unit vector pointing TOWARD the sun in CARLA world (x,y,z up).
    to_sun_carla = Vector((math.cos(alt) * math.cos(az),
                           math.cos(alt) * math.sin(az),
                           math.sin(alt)))
    # CARLA→Blender axis swap (x,y)->(y,x); light travels opposite to sun dir.
    to_sun_bl = Vector((to_sun_carla.y, to_sun_carla.x, to_sun_carla.z))
    light_dir_bl = -to_sun_bl
    bpy.ops.object.light_add(type='SUN')
    sun_obj = bpy.context.active_object
    sun_obj.name = "CarlaSun"
    sun_obj.data.energy = float(sun_params.get("energy", 4.5))
    sun_obj.data.angle = math.radians(2.0)          # soft-edged shadows
    sun_obj.rotation_euler = light_dir_bl.to_track_quat('-Z', 'Y').to_euler()
    print(f"[setup] Sun az={math.degrees(az):.0f} alt={math.degrees(alt):.0f} "
          f"energy={sun_obj.data.energy}")

# ── camera (pose from params — will be overridden at render time) ─────────────
bpy.ops.object.camera_add()
cam_obj       = bpy.context.active_object
cam_data      = cam_obj.data
cam_obj.name  = "CarlaCamera"

sensor_w               = 36.0
cam_data.sensor_width  = sensor_w
cam_data.sensor_height = sensor_w * H / W
cam_data.lens_unit     = 'MILLIMETERS'
cam_data.lens          = compute_focal_mm(fov_deg, sensor_w)
cam_data.clip_start    = 0.01
cam_data.clip_end      = 1000.0

cam_bl        = carla_loc_to_blender(cam_t["x"], cam_t["y"], cam_t["z"])
cam_mat       = carla_rot_to_blender_cam(cam_t["roll"], cam_t["pitch"], cam_t["yaw"])
cam_obj.location       = cam_bl
cam_obj.rotation_euler = cam_mat.to_euler('XYZ')
scene.camera           = cam_obj

# ── store asset metadata in a custom property for reference ──────────────────
# This lets blender_render_camera.py verify it's loading the right scene.
scene["scene_params_path"] = os.path.abspath(args.params)
scene["image_w"]           = W
scene["image_h"]           = H
scene["fov_deg"]           = fov_deg

# ── Cryptomatte id -> semantic class table ────────────────────────────────────
# The compositor reads float ids out of the Cryptomatte pass; this maps them back to the CARLA
# class encoded in each object's SEMnn_ name prefix.
_sem_table = {}
for _obj in bpy.data.objects:
    if _obj.name.startswith("SEM") and _obj.name[3:5].isdigit():
        _sem_table[f"{cryptomatte_id(_obj.name):.9g}"] = int(_obj.name[3:5])
with open(os.path.join(os.path.abspath(args.output_dir), "sem_crypto.json"), "w") as _f:
    json.dump(_sem_table, _f)
print(f"[setup] semantic id table: {len(_sem_table)} object(s)")

# ── save .blend ───────────────────────────────────────────────────────────────
blend_path = os.path.abspath(args.blend_out)
bpy.ops.wm.save_as_mainfile(filepath=blend_path)
print(f"\n[setup] Scene saved to: {blend_path}")
print(f"[setup] Assets placed: {len(assets)}")
print(f"[setup] Resolution: {W}×{H}  FOV: {fov_deg}°")
print("[setup] Done. Now run blender_render_camera.py for each camera pose.")

# See blender_render_camera.py: GPU teardown can hang in --background mode and
# the caller blocks on this process. The .blend is already saved above.
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
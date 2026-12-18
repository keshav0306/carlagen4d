"""Clean a messy Sketchfab-style GLB into a single, origin-centered, upright mesh.

Removes stray Camera/Light/small helper meshes (e.g. a 2x2x2 Cube), bakes the
full parent-chain transform into geometry, joins the remaining building meshes,
recenters XY at origin with the base at z=0, applies transforms, and re-exports.

Run:  blender --background --python clean_glb.py -- <src.glb> <out.glb> [--report]
"""
import bpy, sys, math, mathutils

argv = sys.argv[sys.argv.index("--") + 1:]
SRC = argv[0]
OUT = argv[1] if len(argv) > 1 else None
REPORT_ONLY = "--report" in argv

# fresh scene
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)


def world_bbox(obj):
    cs = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    xs = [c.x for c in cs]; ys = [c.y for c in cs]; zs = [c.z for c in cs]
    return (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))


print("\n=== IMPORTED HIERARCHY ===")
for o in bpy.context.scene.objects:
    par = o.parent.name if o.parent else "-"
    dims = tuple(round(d, 2) for d in o.dimensions)
    line = f"{o.type:7s} {o.name:28s} parent={par:24s} dims={dims}"
    if o.type == 'MESH':
        bb = world_bbox(o)
        line += f" wbboxXY=[{bb[0]:.2f},{bb[3]:.2f}]x[{bb[1]:.2f},{bb[4]:.2f}] z=[{bb[2]:.2f},{bb[5]:.2f}]"
    print(line)

if REPORT_ONLY:
    print("=== report only, exiting ===")
    sys.exit(0)

# ── delete non-geometry helpers ───────────────────────────────────────────────
for o in list(bpy.context.scene.objects):
    if o.type in ('LIGHT', 'CAMERA'):
        bpy.data.objects.remove(o, do_unlink=True)

# ── bake parent-chain transforms into each mesh, then drop parents ────────────
bpy.ops.object.select_all(action='SELECT')
for o in bpy.context.scene.objects:
    if o.type == 'MESH':
        bpy.context.view_layer.objects.active = o
        break
bpy.ops.object.visual_transform_apply()
bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')

# ── drop stray tiny helper meshes (e.g. 2x2x2 Cube) ───────────────────────────
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
big = [max(o.dimensions) for o in meshes]
keep_thresh = 0.25 * max(big) if big else 0.0
building = []
for o in meshes:
    if max(o.dimensions) < keep_thresh:
        print(f"[clean] dropping stray mesh {o.name} dims={tuple(round(d,2) for d in o.dimensions)}")
        bpy.data.objects.remove(o, do_unlink=True)
    else:
        building.append(o)

# ── join remaining building meshes ────────────────────────────────────────────
bpy.ops.object.select_all(action='DESELECT')
for o in building:
    o.select_set(True)
bpy.context.view_layer.objects.active = building[0]
if len(building) > 1:
    bpy.ops.object.join()
b = bpy.context.active_object
b.name = "building"

# bake current world transform into mesh data
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# ── recenter: XY centroid at origin, base (min z) at z=0 ──────────────────────
bb = world_bbox(b)
cx = (bb[0] + bb[3]) / 2.0
cy = (bb[1] + bb[4]) / 2.0
zmin = bb[2]
b.data.transform(mathutils.Matrix.Translation((-cx, -cy, -zmin)))
b.data.update()

bb = world_bbox(b)
print(f"[clean] final wbbox X[{bb[0]:.3f},{bb[3]:.3f}] Y[{bb[1]:.3f},{bb[4]:.3f}] Z[{bb[2]:.3f},{bb[5]:.3f}]")
print(f"[clean] final dims WxLxH = {bb[3]-bb[0]:.3f} x {bb[4]-bb[1]:.3f} x {bb[5]-bb[2]:.3f}")

bpy.ops.object.select_all(action='DESELECT')
b.select_set(True)
bpy.ops.export_scene.gltf(filepath=OUT, use_selection=True, export_format='GLB')
print(f"[clean] exported -> {OUT}")

"""
blender_render_server.py — a long-lived Blender (EEVEE) that renders the background layer of a
pre-built scene on request, so closed-loop runs do not pay Blender's start-up per frame.

    blender --background <scene.blend> --python blender_render_server.py -- --out-dir /dev/shm/x

Protocol (one JSON object per line):
  stdin   {"cmd": "render", "cams": [{"name", "x", "y", "z", "roll", "pitch", "yaw"}, ...]}
          {"cmd": "sun", "azimuth_deg", "altitude_deg", "energy", "ambient"}
          {"cmd": "quit"}
  stdout  "@@READY" once loaded, then "@@DONE <json>" after each command, where the render
          result lists <out-dir>/<name>/blender_asset0001.png (RGBA) and blender_depth0001.exr.
Poses are CARLA world transforms (UE4 left-handed, degrees), like blender_render_camera.py.
"""
import json
import math
import os
import sys
import time

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[argv.index("--out-dir") + 1] if "--out-dir" in argv else os.path.join(os.environ.get("TMPDIR", "/tmp"), "bg_render")
os.makedirs(OUT, exist_ok=True)


def carla_loc_to_blender(x, y, z):
    return Vector((y, x, z))


def _carla_lh_rotmat(roll_deg, pitch_deg, yaw_deg):
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    rx = Matrix(((1, 0, 0), (0, math.cos(r), math.sin(r)), (0, -math.sin(r), math.cos(r))))
    ry = Matrix(((math.cos(p), 0, -math.sin(p)), (0, 1, 0), (math.sin(p), 0, math.cos(p))))
    rz = Matrix(((math.cos(y), -math.sin(y), 0), (math.sin(y), math.cos(y), 0), (0, 0, 1)))
    return rz @ ry @ rx


def carla_rot_to_blender_cam(roll_deg, pitch_deg, yaw_deg):
    r_loc = Matrix(((0, 1, 0), (1, 0, 0), (0, 0, 1)))
    return r_loc @ _carla_lh_rotmat(roll_deg, pitch_deg, yaw_deg) @ r_loc @ Matrix.Rotation(math.radians(90.0), 3, "X")


scene = bpy.context.scene
cam = bpy.data.objects["CarlaCamera"]
scene.camera = cam
tree = scene.node_tree
rgba_node, depth_node = tree.nodes["RGBA_Output"], tree.nodes["Depth_Output"]
# Object-index pass carrying each Blender asset's CARLA semantic id. Absent from .blend files
# built before the semantic fix, so every use is guarded and the pipeline still runs without it.
index_node = tree.nodes.get("Index_Output")
sun = bpy.data.objects.get("CarlaSun")
world_bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None) if scene.world else None


def set_sun(msg):
    if sun is not None:
        az, alt = math.radians(float(msg.get("azimuth_deg", 150.0))), math.radians(float(msg.get("altitude_deg", 60.0)))
        to_sun = Vector((math.cos(alt) * math.cos(az), math.cos(alt) * math.sin(az), math.sin(alt)))
        light_dir = -Vector((to_sun.y, to_sun.x, to_sun.z))
        sun.rotation_euler = light_dir.to_track_quat("-Z", "Y").to_euler()
        sun.data.energy = float(msg.get("energy", 4.5))
    if world_bg is not None and "ambient" in msg:
        world_bg.inputs["Strength"].default_value = float(msg["ambient"])


print("@@READY", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    t0 = time.time()
    if msg.get("cmd") == "quit":
        break
    if msg.get("cmd") == "sun":
        set_sun(msg)
        print("@@DONE " + json.dumps({"ok": True}), flush=True)
        continue
    out = {}
    for c in msg.get("cams", []):
        d = os.path.join(OUT, c["name"])
        os.makedirs(d, exist_ok=True)
        # optional per-camera intrinsics (default: the scene's, i.e. TF++'s 1024x512 / 110 deg)
        if c.get("width") and c.get("height"):
            bpy.context.scene.render.resolution_x = int(c["width"])
            bpy.context.scene.render.resolution_y = int(c["height"])
        if c.get("fov"):
            cam.data.sensor_fit = "HORIZONTAL"          # CARLA's fov is horizontal
            cam.data.angle = math.radians(float(c["fov"]))
        cam.location = carla_loc_to_blender(c["x"], c["y"], c["z"])
        cam.rotation_euler = carla_rot_to_blender_cam(c["roll"], c["pitch"], c["yaw"]).to_euler("XYZ")
        rgba_node.base_path, rgba_node.file_slots[0].path = d, "blender_asset"
        depth_node.base_path, depth_node.file_slots[0].path = d, "blender_depth"
        if index_node is not None:
            index_node.base_path, index_node.file_slots[0].path = d, "blender_index"
        bpy.ops.render.render(write_still=False)
        out[c["name"]] = {"rgba": os.path.join(d, "blender_asset0001.png"), "depth": os.path.join(d, "blender_depth0001.exr")}
        if index_node is not None:
            out[c["name"]]["index"] = os.path.join(d, "blender_index0001.exr")
    print("@@DONE " + json.dumps({"ok": True, "files": out, "seconds": round(time.time() - t0, 3)}), flush=True)
sys.stdout.flush()
os._exit(0)

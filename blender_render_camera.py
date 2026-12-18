"""
blender_render_camera.py
========================
Loads the pre-built .blend (from blender_setup_scene.py), moves the camera
to a new CARLA pose, and renders.  GLB import is skipped entirely — this
script runs in a fraction of the time of the full pipeline.

Usage
─────
# Single pose:
blender --background --python blender_render_camera.py -- \
        --blend    output/scene.blend \
        --x 10.0 --y 5.0 --z 2.0 \
        --roll 0 --pitch -5 --yaw 90 \
        --output-dir output/frame_001

# Batch — pass a JSON file of poses:
blender --background --python blender_render_camera.py -- \
        --blend      output/scene.blend \
        --poses-json output/camera_poses.json \
        --output-dir output/frames

camera_poses.json format
────────────────────────
[
  {"name": "frame_001", "x": 10.0, "y": 5.0, "z": 2.0, "roll": 0, "pitch": -5, "yaw":  90},
  {"name": "frame_002", "x": 12.0, "y": 5.0, "z": 2.0, "roll": 0, "pitch": -5, "yaw": 100},
  ...
]

If --poses-json is given it takes priority over the individual x/y/z/roll/pitch/yaw flags.
"""

import bpy
import sys
import os
import json
import math
from mathutils import Vector, Matrix

# ── CLI ───────────────────────────────────────────────────────────────────────
argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--blend",      required=True,  help="Path to the pre-built .blend file")
ap.add_argument("--output-dir", default="output")
ap.add_argument("--poses-json", default=None,   help="JSON file with list of camera poses")
# Single-pose flags (used when --poses-json is not given):
ap.add_argument("--x",     type=float, default=0.0)
ap.add_argument("--y",     type=float, default=0.0)
ap.add_argument("--z",     type=float, default=2.0)
ap.add_argument("--roll",  type=float, default=0.0)
ap.add_argument("--pitch", type=float, default=0.0)
ap.add_argument("--yaw",   type=float, default=0.0)
ap.add_argument("--name",  type=str,   default="frame",
                help="Output filename stem for single-pose mode")
args = ap.parse_args(argv)

# ── coordinate helpers ────────────────────────────────────────────────────────
def carla_loc_to_blender(x, y, z):
    return Vector((y, x, z))

def _carla_LH_rotmat(roll_deg, pitch_deg, yaw_deg):
    r, p, y = math.radians(roll_deg), math.radians(pitch_deg), math.radians(yaw_deg)
    Rx = Matrix(((1,0,0),(0,math.cos(r),math.sin(r)),(0,-math.sin(r),math.cos(r))))
    Ry = Matrix(((math.cos(p),0,-math.sin(p)),(0,1,0),(math.sin(p),0,math.cos(p))))
    Rz = Matrix(((math.cos(y),-math.sin(y),0),(math.sin(y),math.cos(y),0),(0,0,1)))
    return Rz @ Ry @ Rx

def carla_rot_to_blender_cam(roll_deg, pitch_deg, yaw_deg):
    R_loc = Matrix(((0,1,0),(1,0,0),(0,0,1)))
    M_bl  = R_loc @ _carla_LH_rotmat(roll_deg, pitch_deg, yaw_deg) @ R_loc
    return M_bl @ Matrix.Rotation(math.radians(90.0), 3, 'X')

# ── build list of poses to render ─────────────────────────────────────────────
if args.poses_json:
    with open(args.poses_json, "r") as fh:
        poses = json.load(fh)
    print(f"[render] Loaded {len(poses)} poses from {args.poses_json}")
else:
    poses = [{"name": args.name,
              "x": args.x, "y": args.y, "z": args.z,
              "roll": args.roll, "pitch": args.pitch, "yaw": args.yaw}]

# ── load the pre-built blend file ─────────────────────────────────────────────
blend_path = os.path.abspath(args.blend)
print(f"[render] Loading .blend: {blend_path}")
bpy.ops.wm.open_mainfile(filepath=blend_path)

scene   = bpy.context.scene


# ── Cycles device ─────────────────────────────────────────────────────────────
def enable_cycles_gpu():
    """Enable GPU rendering in THIS Blender session.

    ``compute_device_type`` is a user preference, not part of the .blend, so the
    scene's ``cycles.device = "GPU"`` alone silently falls back to CPU here.
    Honours CUDA_VISIBLE_DEVICES. Mirrors blender_setup_scene.enable_cycles_gpu.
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
            continue
        prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == backend]
        if not gpus:
            continue
        for d in prefs.devices:
            d.use = (d.type == backend)
        print(f"[render] Cycles on {backend}: {', '.join(d.name for d in gpus)}")
        return "GPU"
    print("[render] WARNING: no Cycles GPU backend available — rendering on CPU")
    return "CPU"


if scene.render.engine == "CYCLES":
    scene.cycles.device = enable_cycles_gpu()

cam_obj = scene.camera
if cam_obj is None or cam_obj.name != "CarlaCamera":
    # Fallback: find by name
    cam_obj = bpy.data.objects.get("CarlaCamera")
    if cam_obj is None:
        raise RuntimeError("CarlaCamera not found in the .blend file.")
    scene.camera = cam_obj

# ── find compositor output nodes (named in setup script) ─────────────────────
tree      = scene.node_tree
rgba_node  = tree.nodes.get("RGBA_Output")
depth_node = tree.nodes.get("Depth_Output")
index_node = tree.nodes.get("Index_Output")   # may be absent in a .blend built before the semantic pass
if rgba_node is None or depth_node is None:
    raise RuntimeError("Output nodes 'RGBA_Output'/'Depth_Output' not found. "
                       "Re-run blender_setup_scene.py.")

# ── render loop ───────────────────────────────────────────────────────────────
for pose in poses:
    name       = pose.get("name", "frame")
    # In batch (multi-pose) mode write each pose into its OWN sub-directory so
    # successive frames don't overwrite blender_asset0001.png / depth. In
    # single-pose mode keep the flat output-dir for backward compatibility.
    if len(poses) > 1:
        out_dir = os.path.join(args.output_dir, name)
    else:
        out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    # Update camera pose
    cam_bl = carla_loc_to_blender(pose["x"], pose["y"], pose["z"])
    cam_mat = carla_rot_to_blender_cam(pose["roll"], pose["pitch"], pose["yaw"])
    cam_obj.location       = cam_bl
    cam_obj.rotation_euler = cam_mat.to_euler('XYZ')

    # Point compositor outputs to this frame's directory
    rgba_node.base_path          = out_dir
    rgba_node.file_slots[0].path = "blender_asset"
    depth_node.base_path         = out_dir
    depth_node.file_slots[0].path = "blender_depth"
    if index_node is not None:
        index_node.base_path         = out_dir
        index_node.file_slots[0].path = "blender_index"

    print(f"[render] Rendering '{name}'  "
          f"CARLA ({pose['x']:.2f}, {pose['y']:.2f}, {pose['z']:.2f})  "
          f"yaw={pose['yaw']:.1f}")

    bpy.ops.render.render(write_still=False)

    print(f"[render]   → {out_dir}/blender_asset0001.png")
    print(f"[render]   → {out_dir}/blender_depth0001.exr")

print(f"\n[render] Done. {len(poses)} frame(s) rendered.")

# Blender's CUDA/OptiX teardown can hang indefinitely in --background mode
# (process idles at 0% CPU after the last frame). The caller blocks on this
# process, so a hang would stall the pipeline forever. Every frame is already
# written to disk by the compositor output nodes, so leave immediately.
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
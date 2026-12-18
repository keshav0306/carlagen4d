#!/usr/bin/env python3
"""Export stock CARLA town OpenDRIVE once per fresh server.

CARLA 0.9.15 can segfault when a single server cycles through several towns,
so each town gets its own server lifecycle.

    python export_towns.py [PORT] [GPU] [Town01,Town02]
Writes $TRAJ_EVAL_OUT/maps/<Town>.xodr (default $CARLAGEN4D_OUT/trajectory_eval/maps).
"""
import os, subprocess, sys, time, socket
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import paths  # noqa: E402

TRAJ_OUT = Path(os.environ.get("TRAJ_EVAL_OUT", os.path.join(paths.OUT, "trajectory_eval")))
OUT = TRAJ_OUT / "maps"; OUT.mkdir(parents=True, exist_ok=True)
LOGS = TRAJ_OUT / "logs"; LOGS.mkdir(parents=True, exist_ok=True)
PY = sys.executable
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 3901
GPU = sys.argv[2] if len(sys.argv) > 2 else "0"
TOWNS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["Town01"]

SNIP = """
import carla, sys, pathlib, time
town, port, out = sys.argv[1], int(sys.argv[2]), pathlib.Path(sys.argv[3])
c = carla.Client('127.0.0.1', port); c.set_timeout(300.0)
w = c.load_world(town); time.sleep(5)
out.write_text(w.get_map().to_opendrive())
print('ok', town, out.stat().st_size)
"""


def up(port):
    s = socket.socket(); s.settimeout(2)
    try:
        s.connect(("127.0.0.1", port)); return True
    except Exception:
        return False
    finally:
        s.close()


for town in TOWNS:
    dst = OUT / f"{town}.xodr"
    if dst.exists() and dst.stat().st_size > 1000:
        print("cached", town); continue
    subprocess.run(["pkill", "-f", f"carla-rpc-port={PORT}"], check=False)
    time.sleep(8)
    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = GPU; env.pop("DISPLAY", None)
    log = open(LOGS / f"carla{PORT}.log", "a")
    subprocess.Popen(["./CarlaUE4.sh", "-RenderOffScreen", "-vulkan", "-nosound",
                      f"-carla-rpc-port={PORT}", "-quality-level=Low",
                      f"-graphicsadapter={GPU}"],
                     cwd=paths.CARLA_ROOT, stdout=log,
                     stderr=subprocess.STDOUT, env=env)
    for _ in range(60):
        time.sleep(5)
        if up(PORT):
            break
    time.sleep(12)
    r = subprocess.run([PY, "-c", SNIP, town, str(PORT), str(dst)],
                       capture_output=True, text=True)
    print(town, r.returncode, (r.stdout + r.stderr).strip()[-200:])

subprocess.run(["pkill", "-f", f"carla-rpc-port={PORT}"], check=False)

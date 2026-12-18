"""Isolated trajectory-fix validation.

Loads an existing map + foreground.json, spawns the agents, steps CARLA for a
number of ticks and reports whether each agent's plan was actually installed and
whether it stays on-road (no drift / falling through the void).
"""
import os
import sys
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "carlagen4d")
sys.path.insert(0, SRC)

import carla  # noqa: E402
from carla_manager import CARLAManager, CARLAConfig  # noqa: E402
from scenario_pipeline import _deserialize_trajectory  # noqa: E402

OUT = os.environ.get("VAL_OUT",
    os.path.join(os.environ.get("CARLAGEN4D_OUT", "outputs"), "scenarios"))
STEPS = int(os.environ.get("VAL_STEPS", "60"))

cfg = CARLAConfig(host=os.environ.get("CARLA_HOST", "localhost"),
                  port=int(os.environ.get("CARLA_PORT", "2000")))
mgr = CARLAManager(cfg)
mgr.connect(town_name=None)
mgr.load_opendrive_map(os.path.join(OUT, "map.xodr"))
cmap = mgr.world.get_map()

with open(os.path.join(OUT, "foreground.json")) as fh:
    aj = json.load(fh)
for a in aj.get("agents", []):
    if a.get("trajectory"):
        a["trajectory"] = _deserialize_trajectory(a["trajectory"], cmap)

mgr.spawn_agents_from_json(aj)

print("\n===== PLAN INSTALL CHECK =====")
for ag in mgr.agents:
    tid = ag._vehicle.type_id
    if "pedestrian" in tid:
        n = len(getattr(ag, "_traj_queue", []) or [])
        print(f"  PED  id={ag._vehicle.id} traj_queue={n}")
    else:
        lp = getattr(ag, "_local_planner", None)
        q = getattr(lp, "_locations_queue", None)
        if q is None:
            q = getattr(lp, "_waypoints_queue", None)
        n = len(q) if q is not None else -1
        print(f"  VEH  id={ag._vehicle.id} plan_points={n} planner={type(lp).__name__}")

print("\n===== STEP + ON-ROAD CHECK =====")
for t in range(STEPS):
    for ag in mgr.agents:
        c = ag.run_step()
        if "pedestrian" in ag._vehicle.type_id:
            continue
        ag._vehicle.apply_control(c)
    mgr.tick()
    time.sleep(0.03)
    if t % 10 == 0 or t == STEPS - 1:
        print(f"-- t={t}")
        for ag in mgr.agents:
            loc = ag._vehicle.get_location()
            onroad_wp = cmap.get_waypoint(loc, project_to_road=False,
                                          lane_type=carla.LaneType.Driving)
            proj = cmap.get_waypoint(loc, project_to_road=True)
            lane_off = loc.distance(proj.transform.location) if proj else -1.0
            kind = "PED" if "pedestrian" in ag._vehicle.type_id else "VEH"
            print(f"   {kind} id={ag._vehicle.id} "
                  f"pos=({loc.x:6.1f},{loc.y:6.1f},z={loc.z:6.1f}) "
                  f"onroad={onroad_wp is not None} lane_off={lane_off:4.1f}")

print("\nDONE")

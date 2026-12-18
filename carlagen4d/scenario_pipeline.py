from __future__ import annotations

import base64
import concurrent.futures
import inspect
import io
import json
import math
import os
import textwrap
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

import carla
import sys
sys.path.append("carla_manager")
from carla_manager import CARLAManager, CARLAConfig
from agents.navigation.global_route_planner import GlobalRoutePlanner

from base_agent import BaseAgent
from traj_utils import TrajectoryContext, TRAJECTORY_UTILS_API
from asset_placer_agent import AssetPlacerAgent
from traj_agent import TrajectoryAgent


BLENDER_BIN=os.environ.get("BLENDER_BIN","blender")
RENDER_SAMPLES=128                     # Cycles samples; lower = faster

# ─────────────────────────────────────────────────────────────────────────────
# Trajectory serialisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _serialise_waypoint(wp) -> Dict:
    """Convert a carla.Waypoint to a JSON-serialisable dict."""
    loc = wp.transform.location
    rot = wp.transform.rotation
    return {
        "road_id":    wp.road_id,
        "lane_id":    wp.lane_id,
        "section_id": wp.section_id,
        "x": round(loc.x, 4), "y": round(loc.y, 4), "z": round(loc.z, 4),
        "pitch": round(rot.pitch, 3), "yaw": round(rot.yaw, 3), "roll": round(rot.roll, 3),
        "is_junction": wp.is_junction,
    }


def _serialise_trajectory(trajectory: List[Tuple]) -> List[Dict]:
    return [{"waypoint": _serialise_waypoint(wp), "road_option": int(ro)}
            for wp, ro in trajectory]

def _deserialize_waypoint(data: Dict, carla_map: carla.Map) -> carla.Waypoint:
    """
    Reconstruct a carla.Waypoint from a serialized dict.
    Requires access to carla.Map.
    """
    loc = carla.Location(
        x=data["x"],
        y=data["y"],
        z=data["z"]
    )

    rot = carla.Rotation(
        pitch=data["pitch"],
        yaw=data["yaw"],
        roll=data["roll"]
    )

    transform = carla.Transform(loc, rot)

    # Primary way: query closest waypoint from map
    wp = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)

    # Optional sanity check (you can remove if not needed)
    # You could refine using road_id/lane_id if strict matching is required

    return wp

def _deserialize_trajectory(
    data: List[Dict],
    carla_map: carla.Map
) -> List[Tuple[carla.Waypoint, Any]]:
    """
    Convert serialized trajectory back into (waypoint, road_option) tuples.
    """
    trajectory = []
    from agents.navigation.local_planner import RoadOption
    for item in data:
        wp = _deserialize_waypoint(item["waypoint"], carla_map)
        ro = RoadOption(int(item["road_option"]))
        trajectory.append((wp, ro))
    return trajectory

def run_blender_compositor(sidecar_json_path: str, output_dir: str):
    """
    Placeholder for running the Blender compositor with the sidecar JSON. This function would invoke Blender in headless mode,
    passing the necessary data for rendering.
    """
    # Example command (you would replace this with your actual Blender invocation):
    # "$BLENDER_BIN" --background --python "$SCRIPT_DIR/blender_render_asset.py" -- \
    # --params     "$OUTPUT_DIR/scene_params.json" \
    # --output-dir "$OUTPUT_DIR" \
    # --samples    "$RENDER_SAMPLES" \
    # --engine     CYCLES

    os.system(f"{BLENDER_BIN} --background --python blender_render_asset.py -- "
              f"--params {sidecar_json_path} "
              f"--output-dir {output_dir} "
              f"--samples {RENDER_SAMPLES} "
              f"--engine CYCLES")
    
def compositor(output_dir: str):
    # python "$SCRIPT_DIR/composite.py" \
    # --output-dir "$OUTPUT_DIR" \
    # --epsilon    0.05 \
    # --alpha-thresh 10
    os.system(f"python composite.py "
              f"--output-dir {output_dir} "
              f"--epsilon 0.05 "
              f"--alpha-thresh 10 ")

# ─────────────────────────────────────────────────────────────────────────────
# ScenarioOrchestrator  — top-level entry point
# ─────────────────────────────────────────────────────────────────────────────

class ScenarioOrchestrator:
    """
    Orchestrates AssetPlacerAgent + parallel TrajectoryAgents.

    Usage:
        orch = ScenarioOrchestrator(world, wmap, grp)
        result = orch.run("a busy intersection with a police car blocking one lane")
        # result is a dict ready for json.dumps()
    """

    def __init__(self, world, wmap, grp,
                 model: str = "claude-sonnet-4-6",
                 thinking_budget: Optional[int] = None,
                 max_workers: int = 6):
        self.world = world
        self.wmap = wmap
        self.grp = grp
        self.model = model
        self.thinking_budget = thinking_budget
        self.max_workers = max_workers

    # ── public ────────────────────────────────────────────────────────────

    def run(self, scenario_prompt: str, output_path: Optional[str] = None) -> Dict:
        """
        Full pipeline:
          1. AssetPlacerAgent  → placement plan
          2. TrajectoryAgents  → trajectories  (parallel)
          3. Build agent_dict  → JSON output

        Returns the agent_dict as a Python dict.
        If output_path is given, writes JSON to that file.
        """
        print(f"\n{'='*60}")
        print(f"[ScenarioOrchestrator] Scenario: {scenario_prompt!r}")
        print(f"{'='*60}")

        # ── Step 1: placement ──────────────────────────────────────────────
        print("\n[Step 1] Running AssetPlacerAgent …")
        placer = AssetPlacerAgent(
            grp=self.grp,
            compressed_graph=self.grp.compressed_graph,
            model=self.model,
            thinking_budget=self.thinking_budget,
        )
        
        # Prompt-driven placement. The AssetPlacerAgent explores the road graph
        # (text tools; BEV images degrade to placeholders over a text-only
        # backend) and submits a multi-actor plan. Fall back to a minimal
        # ego+companion stub if it fails or under-produces.
        _STUB_PLAN = [
            {"type": "vehicle", "is_ego": True, "road_id": 4, "lane_id": -1,
             "section_id": 0, "waypoint_index": 70,
             "motion_description": "Drive straight through the intersection."},
            {"type": "two_wheeler", "is_ego": False, "road_id": 4, "lane_id": -1,
             "section_id": 0, "waypoint_index": 80,
             "motion_description": "Cyclist follows a zig zag path"},
        ]
        try:
            sites_text = ""
            try:
                import signals as SG
                signal_desc = SG.describe(self.world)
                signal_text = SG.render(signal_desc)
            except Exception as exc:
                signal_desc, signal_text = None, f"SIGNALS: unavailable ({exc})"
            try:
                import placement_sites as PS
                sites_text = PS.render(PS.sites(self.world, self.grp, signal_desc))
            except Exception as exc:
                print(f"  [placer] placement sites unavailable: {exc}")
            placement_plan = placer.place(scenario_prompt, extra_context=signal_text, sites_text=sites_text)
            if not placement_plan or len(placement_plan) < 2:
                print(f"  [placer] produced {len(placement_plan) if placement_plan else 0} "
                      f"actors; falling back to stub plan.")
                placement_plan = _STUB_PLAN
        except Exception as exc:
            print(f"  [placer] failed ({exc}); falling back to stub plan.")
            placement_plan = _STUB_PLAN
        # ensure exactly one ego
        if not any(p.get("is_ego") for p in placement_plan):
            placement_plan[0]["is_ego"] = True

        print(f"  → {len(placement_plan)} actors placed.")
        for i, p in enumerate(placement_plan):
            print(f"     [{i}] {p['type']:12s}  ego={p['is_ego']}  "
                  f"road={p['road_id']} lane={p['lane_id']}  "
                  f"wp_idx={p['waypoint_index']}  |  {p['motion_description'][:60]}…")

        # ── Step 2: build contexts ─────────────────────────────────────────
        print("\n[Step 2] Building TrajectoryContexts …")
        ego_actor = next(p for p in placement_plan if p["is_ego"])
        ego_wp = self._resolve_waypoint(ego_actor)
        contexts = []
        for actor in placement_plan:
            try:
                start_wp = self._resolve_waypoint(actor)
            except Exception as exc:
                if actor.get("is_ego"):
                    raise
                print(f"  [skip] {actor.get('type')} @ r{actor.get('road_id')}"
                      f"|l{actor.get('lane_id')} unresolvable ({exc}); dropping.")
                continue
            ctx = TrajectoryContext(
                world=self.world, wmap=self.wmap, grp=self.grp,
                road_id=actor["road_id"],
                lane_id=actor["lane_id"],
                section_id=actor.get("section_id", 0),
                waypoint_index=actor["waypoint_index"],
                start_waypoint=start_wp,
                ego_waypoint=ego_wp,
                compressed_graph=self.grp.compressed_graph,
            )
            contexts.append((actor, ctx))
        print(f"  → {len(contexts)}/{len(placement_plan)} actors resolved onto the map.")

        # ── Step 3: trajectory generation ──────────────────────────────────
        # Default: ONE SceneTrajectoryAgent plans every actor in a single
        # conversation, seeing all spawns and all accepted paths (so interactions
        # such as "the cyclist comes in front of the ego" can be timed).
        # FG_TRAJ_AGENT=per_actor restores one TrajectoryAgent per actor in parallel.
        results: Dict[int, Any] = {}
        motions: Dict[int, Any] = {}           # scene agent only: per-actor motion spec
        mode = os.environ.get("FG_TRAJ_AGENT", "single").strip().lower()
        if mode != "per_actor":
            from scene_traj_agent import SceneTrajectoryAgent
            print(f"\n[Step 3] Generating trajectories with one scene agent for {len(contexts)} actors …")
            labels = [f"{actor['type']}_{i}" for i, (actor, _ctx) in enumerate(contexts)]
            scene_agent = SceneTrajectoryAgent(
                [(labels[i], actor, ctx) for i, (actor, ctx) in enumerate(contexts)],
                scenario_prompt=scenario_prompt, model=self.model, thinking_budget=self.thinking_budget)
            planned = scene_agent.generate_all()
            for i, label in enumerate(labels):
                r = planned[label]
                print(f"  [{label}] {'✓' if not r['error'] else '•'}  {len(r['trajectory'])} waypoints"
                      + (f"  ({r['error']})" if r["error"] else ""))
                results[i] = (r["trajectory"], r["code"], r["error"])
                motions[i] = r.get("motion")
        else:
            print(f"\n[Step 3] Generating trajectories (parallel, workers={self.max_workers}) …")

            def _generate_one(idx_actor_ctx):
                idx, actor, ctx = idx_actor_ctx
                label = f"{actor['type']}_{idx}"
                try:
                    # asset_type decides which lanes the actor may use; it was never
                    # passed, so pedestrians and cyclists were planned as vehicles
                    agent = TrajectoryAgent(ctx, asset_label=label,
                                            asset_type=actor.get("type", "vehicle"),
                                            model=self.model,
                                            thinking_budget=self.thinking_budget)
                    traj = agent.generate(actor["motion_description"])
                    print(f"  [{label}] ✓  {len(traj)} waypoints")
                    return idx, traj, agent.get_code(), agent.fallback_reason
                except Exception as e:
                    print(f"  [{label}] ✗  {e}")
                    traceback.print_exc()
                    return idx, [], None, str(e)

            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(_generate_one, (i, actor, ctx)): i
                    for i, (actor, ctx) in enumerate(contexts)
                }
                for fut in concurrent.futures.as_completed(futures):
                    idx, traj, code, err = fut.result()
                    results[idx] = (traj, code, err)

        # ── Step 4: assemble agent_dict ────────────────────────────────────
        print("\n[Step 4] Assembling agent_dict …")
        agents_list = []
        agent_dict_return = []
        for i, (actor, ctx) in enumerate(contexts):
            traj, code, err = results[i]
            entry = {
                "type":                    actor["type"],
                "is_ego":                  bool(actor["is_ego"]),
                "start_road_id":           actor["road_id"],
                "start_lane_id":           actor["lane_id"],
                "start_section_id":        actor.get("section_id", 0),
                "start_distance_along_lane": actor["waypoint_index"],
                "motion_description":      actor["motion_description"],
                "trajectory":              _serialise_trajectory(traj),
            }
            if mode != "per_actor" and labels[i] in getattr(scene_agent, "blueprints", {}):
                # the exact CARLA model the plan was rolled out with; every consumer spawns this one
                entry["blueprint"] = scene_agent.blueprints[labels[i]]
            if motions.get(i):
                # how and when the actor moves: executed by CARLAManager/_attach_motion
                entry["motion"] = motions[i]
            if err:
                entry["generation_error"] = err
            # Final gate before anything is written: the output never contains an
            # off-road trajectory, whatever path produced it.
            if traj:
                from traj_checks import check_trajectory
                from traj_utils import TrajectoryUtils
                rep = check_trajectory(self.wmap, traj, actor["type"], ctx.start_waypoint)
                entry["on_road_check"] = {"ok": rep["ok"], "n_samples": rep["n_samples"],
                                          "start_offset_m": rep["start_offset_m"], "offroad": len(rep["offroad"]),
                                          "gaps": len(rep["gaps"]), "issues": rep["issues"]}
                if not rep["ok"]:
                    fb = TrajectoryUtils.follow_lane(ctx, ctx.start_waypoint, 30)
                    fb_ok = bool(fb) and check_trajectory(self.wmap, fb, actor["type"], ctx.start_waypoint)["ok"]
                    traj = fb if fb_ok else []
                    entry["trajectory"] = _serialise_trajectory(traj)
                    if "motion" in entry:        # its waypoint indices referred to the rejected path
                        import motion_control as MC
                        entry["motion"] = MC.normalize(None, actor["type"], bool(actor["is_ego"]))
                    note = ("off-road trajectory replaced by lane-follow fallback" if traj
                            else "off-road trajectory dropped (no on-road fallback)")
                    entry["generation_error"] = f"{err}; {note}" if err else note
            if code:
                entry["generated_code"] = code
            agents_list.append(entry)

            new_entry = {k: v for k, v in entry.items() if k not in ("trajectory", "generated_code")}
            new_entry['trajectory'] = traj
            agent_dict_return.append(new_entry)

        agent_dict = {"scenario": scenario_prompt, "agents": agents_list}
        if mode != "per_actor" and getattr(scene_agent, "last_rollout", None) is not None:
            # the closed-loop rollout the scene agent finished on (what the plan does with the real executors)
            agent_dict["rollout"] = {k: v for k, v in scene_agent.last_rollout.items() if k != "tracks"}
            agent_dict["rollouts_run"] = scene_agent.rollouts
        agent_dict_return = {"scenario": scenario_prompt, "agents": agent_dict_return}

        if output_path:
            with open(output_path, "w") as f:
                json.dump(agent_dict, f, indent=2)
            print(f"\n[ScenarioOrchestrator] Saved to {output_path}")

        print(f"\n[ScenarioOrchestrator] Done — {len(agents_list)} agents.")
        return agent_dict_return

    # ── helpers ───────────────────────────────────────────────────────────

    def _resolve_waypoint(self, actor: Dict):
        """
        Resolve a carla.Waypoint from (road_id, lane_id, section_id, waypoint_index).
        Walks the graph edge path to the requested index.
        """
        road_id    = actor["road_id"]
        lane_id    = actor["lane_id"]
        section_id = actor.get("section_id", 0)
        wp_index   = actor["waypoint_index"]

        try:
            n1, n2 = self.grp._road_id_to_edge[road_id][section_id][lane_id]
            edge = self.grp._graph.edges[n1, n2]
            path = edge["path"]
            idx = min(wp_index, len(path) - 1)
            return path[idx]
        except KeyError:
            # Fallback: get nearest waypoint by location of entry
            key = f"({road_id}, {lane_id})"
            node = self.grp.compressed_graph.get(key)
            if node:
                import carla
                loc = carla.Location(*node["entry"])
                return self.wmap.get_waypoint(loc)
            raise ValueError(f"Cannot resolve waypoint for {actor}")


# ─────────────────────────────────────────────────────────────────────────────
# Demo / usage example
# ─────────────────────────────────────────────────────────────────────────────

def demo():
    """
    Example usage — replace the commented block with a real CARLA connection.

    import carla
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    client = carla.Client("localhost", 2000)
    client.set_timeout(20.0)
    world  = client.get_world()
    wmap   = world.get_map()
    grp    = GlobalRoutePlanner(wmap, sampling_resolution=2.0)

    orch = ScenarioOrchestrator(world, wmap, grp)
    result = orch.run(
        "an ego vehicle at a busy intersection with a police car blocking "
        "one lane, a cyclist crossing the street, and oncoming traffic",
        output_path="scenario_output.json"
    )
    """
    import time

    carla_manager = CARLAManager(CARLAConfig(host="localhost", port=5068, tm_port=None))
    
    town_name = "Town01"
    output_dir = "carla_blender_output"
    os.makedirs(output_dir, exist_ok=True)
    # carla_manager.connect(town_name=town_name)
    carla_manager.connect(town_name=None)
    default_ttsg_map = os.path.abspath(os.path.join(
        os.path.dirname(__file__),
        "..",
        "baselines",
        "ttsg",
        "upstream",
        "maps",
        "town1.xodr",
    ))
    carla_manager.load_opendrive_map(
        os.environ.get("TTSG_MAP_PATH", default_ttsg_map)
    )
    carla_manager.spawn_ego_vehicle(road_id=12, lane_id=-1, section_id=0, distance_along_lane=0)

    # loops = carla_manager.global_route_planner.find_free_loops()
    # for i, loop in enumerate(loops):
    #     print(f"Loop {i}: {len(loop)} points, "
    #         f"centroid=({sum(x for x,_ in loop)/len(loop):.1f}, "
    #         f"{sum(y for _,y in loop)/len(loop):.1f})")

        # if(i == 1 or i == 2):
        #     print([[x, y] for x,y in loop])
        # else:
        #     continue


    # carla_manager.global_route_planner.plot_loops_in_single_image(loops)

    # exit(0)
    print(carla_manager.ego_vehicle.get_transform().location)

    W, H, FOV = 800, 600, 90

    carla_manager.setup_camera("front", width=W, height=H, fov=FOV)
    carla_manager.setup_camera("depth", width=W, height=H, fov=FOV)
    carla_manager.setup_bev_camera()
    
    rgb_cam = carla_manager.cameras["front"]
    dep_cam = carla_manager.cameras["depth"]
    cam_world_transform = rgb_cam.get_transform()
    
    import queue as Q
    rgb_queue   = Q.Queue()
    depth_queue = Q.Queue()
    rgb_cam.listen(rgb_queue.put)
    dep_cam.listen(depth_queue.put)

    print("[carla] Cameras attached. Waiting for frames …")
    carla_manager.tick()
    time.sleep(0.5)
    carla_manager.tick()

    # ── capture one frame ─────────────────────────────────────────────────────
    rgb_frame   = carla_manager.wait_for_image(rgb_queue)
    depth_frame = carla_manager.wait_for_image(depth_queue)

    # Get the world-space camera transform at capture time
    cam_world_transform = rgb_cam.get_transform()

    # ── save RGB ──────────────────────────────────────────────────────────────
    rgb_path = os.path.join(output_dir, "carla_rgb.png")
    rgb_frame.save_to_disk(rgb_path)
    print(f"[carla] RGB saved → {rgb_path}")

    # ── save depth (raw PNG + metric NPY) ────────────────────────────────────
    depth_raw_path = os.path.join(output_dir, "carla_depth_raw.png")
    depth_frame.save_to_disk(depth_raw_path)

    # Decode to metric and save as .npy for the compositor
    raw_arr = np.frombuffer(depth_frame.raw_data, dtype=np.uint8)
    raw_arr = raw_arr.reshape((H, W, 4))
    depth_m = carla_manager.depth_to_metric(raw_arr)

    depth_npy_path = os.path.join(output_dir, "carla_depth_m.npy")
    np.save(depth_npy_path, depth_m.astype(np.float32))
    print(f"[carla] Depth (metric) saved → {depth_npy_path}")

    # ── build sidecar JSON ────────────────────────────────────────────────────
    intrinsics = carla_manager.build_camera_intrinsics(FOV, W, H)

    ego_loc = carla_manager.ego_vehicle.get_transform().location
    print(ego_loc)
    asset_location = carla.Location(ego_loc.x - 0, ego_loc.y + 16, 0)
    asset_location = carla.Location(ego_loc.x - 20, 220, -1510.8690)
    # all_locs = [asset_location + carla.Location(x=0, y=dy, z=0) for dy in (-10, 0, 10, 20, 30)]
    # all_locs += [all_locs[i] + carla.Location(x=-27.5, y=0, z=0) for i in range(len(all_locs))]

    sidecar = {
        # CARLA / UE4 world frame:  X=forward, Y=right, Z=up  (left-handed)
        "camera_world_transform": carla_manager.transform_to_dict(cam_world_transform),
        "camera_intrinsics": intrinsics,
        "image_w": W,
        "image_h": H,
        "coord_frame": "UE4_left_handed_Z_up",
        "assets" : [{
            "asset_world_location": {
                "x": asset_location.x,
                "y": asset_location.y,
                "z": asset_location.z,
            },
            "glb_path": os.path.abspath("assets/pine_tree.glb"),
            "scale": 10,
                },
        ]
    }

    # sidecar["assets"] = [{
    #     "asset_world_location": {
    #         "x": loc.x,
    #         "y": loc.y,
    #         "z": loc.z,
    #     },
    #     "glb_path": os.path.abspath("carla_blender_render/apartment_mod_z_base.glb"),
    #     "scale": 1.0,
    # } for loc in all_locs]

    sidecar_path = os.path.join(output_dir, "scene_params.json")
    with open(sidecar_path, "w") as fh:
        json.dump(sidecar, fh, indent=2)
    print(f"[carla] Scene params saved → {sidecar_path}")

    run_blender_compositor(sidecar_json_path=sidecar_path, output_dir=output_dir)
    compositor(output_dir=output_dir)

    # ── cleanup ───────────────────────────────────────────────────────────────
    rgb_cam.stop()
    dep_cam.stop()
    rgb_cam.destroy()
    dep_cam.destroy()
    # ego_actor.destroy()
    print("[carla] Done. Assets cleaned up.")

    # carla_manager.capture_image("bev", "bev.png")

    exit(0)

    model = "claude-sonnet-4-6"  # or "gpt-4o" or your preferred model
    # model = "claude-haiku-4-5"

    # client = carla.Client("localhost", 5039)
    # world  = client.load_world('Town01')
    # wmap   = world.get_map()
    grp    = carla_manager.global_route_planner
    # print(grp.compressed_graph)  # sanity check that the graph is loaded
    # exit(0)
    orch = ScenarioOrchestrator(carla_manager.world, carla_manager.world.get_map(), grp, model=model)
    # result = orch.run(
    #     "an ego vehicle at a busy intersection with a police car blocking "
    #     "one lane, a cyclist crossing the street, and oncoming traffic",
    #     output_path="scenario_output.json"
    # )

    with open("scenario_output.json", "r") as f:
        result_json = json.load(f)
        for i in range(len(result_json["agents"])):
            result_json["agents"][i]['trajectory'] = _deserialize_trajectory(result_json["agents"][i]['trajectory'], carla_manager.world.get_map())
        
        result = result_json

    render_result = carla_manager.render_sequence_from_agents_json(
                    agents_json=result,
                    output_dir="carla_output_claude",
                    wait_time=0.5,
                    num_steps=100,
                )
        
    carla_manager.render_video(render_result, os.path.join("carla_output_claude", "render_output.mp4"))


if __name__ == "__main__":
    demo()
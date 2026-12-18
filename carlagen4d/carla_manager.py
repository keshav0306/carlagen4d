"""
CARLA simulator manager for scene rendering.
"""

from __future__ import annotations

import json
import math
import time
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import os
import numpy as np
import random
import queue as Q

import copy
import random
import secrets
import weakref
from collections import defaultdict
from queue import Queue

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from agents.navigation.behavior_agent import BehaviorAgent
from agents.navigation.walker_agent import PedestrianAgent
from agents.navigation.constant_velocity_agent import ConstantVelocityAgent
from agents.navigation.global_route_planner import GlobalRoutePlanner

try:
    import carla
except ImportError:
    carla = None

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class CARLAConfig:
    """
    Configuration for CARLA connection.
    
    Attributes:
        host: CARLA server hostname.
        port: CARLA server port.
        timeout: Connection timeout in seconds.
        synchronous_mode: Whether to use synchronous simulation.
        fixed_delta_seconds: Fixed time step for synchronous mode.
    """
    host: str = "localhost"
    port: int = 2000
    timeout: float = 120.0
    synchronous_mode: bool = True
    fixed_delta_seconds: float = 0.05
    tm_port: int = None


class CARLAManager:
    """
    Manages CARLA simulator connection and scene rendering.
    
    Handles map loading, agent spawning, camera setup, and image capture.
    Can be used as a context manager for automatic cleanup.
    
    Attributes:
        config: CARLAConfig instance with connection settings.
        client: CARLA client connection.
        world: Current CARLA world.
        blueprint_library: Available actor blueprints.
        actors: List of spawned actors.
        ego_vehicle: Reference to the ego vehicle.
        cameras: Dictionary of attached cameras.
    """

    def __init__(self, config: CARLAConfig = None):
        """
        Initialize CARLAManager.
        
        Args:
            config: Configuration for CARLA connection.
            
        Raises:
            ImportError: If CARLA Python API is not installed.
        """
        if carla is None:
            raise ImportError(
                "CARLA Python API is not installed. "
                "Please install it from the CARLA PythonAPI folder."
            )
        
        self.config = config or CARLAConfig()
        self.client = None
        self.world = None
        self.blueprint_library = None
        self.actors: List[Any] = []
        self.agents = []
        self.agent_metadata: List[Dict[str, Any]] = []
        self.ego_vehicle = None
        self.cameras: Dict[str, Any] = {}
        self._original_settings = None
        self.global_route_planner = None
        self.glb_assets = None

        # self.agent_model_manager = AgentModelManager(self.client)
        # self.vehicle_manager = VehicleManager(
        #     self.graph_manager, override_option=False
        # )
        # self.pedestrian_manager = PedestrianManager()
        # self.cyclist_manager = CyclistManager(self.graph_manager)
        # self.world_manager = WorldManager()

        # self.front_camera = None
        # self.front_image_queue = Queue()
        # self.bev_camera = None
        # self.bev_image_queue = Queue()

    def connect(self, town_name="Town04") -> bool:
        """
        Connect to CARLA server.
        
        Returns:
            True if connection successful, False otherwise.
        """
        try:
            self.client = carla.Client(self.config.host, self.config.port)
            self.client.set_timeout(self.config.timeout)
            self.world = self.client.load_world(town_name) if town_name is not None else self.client.get_world()
            self.blueprint_library = self.world.get_blueprint_library()
            self._setup_sync_mode()
            print(f"Connected to CARLA server at {self.config.host}:{self.config.port}")
            if(self.config.tm_port):
                tm = self.client.get_trafficmanager(8000)
                tm.set_global_distance_to_leading_vehicle(2.5)
                tm.set_synchronous_mode(True)
                self.tm = tm
            
            all_dyna_bp = self.get_all_dynamic_blueprints()
            self.vehicle_bp = all_dyna_bp['vehicles']
            self.walker_bp = [bp.id.lower() for bp in all_dyna_bp['walkers']]
            self.firetruck_bp = [bp.id.lower() for bp in self.vehicle_bp if "firetruck" in bp.id.lower()]
            self.ambulance_bp = [bp.id.lower() for bp in self.vehicle_bp if "ambulance" in bp.id.lower()]
            self.police_bp = [bp.id.lower() for bp in self.vehicle_bp if "police" in bp.id.lower()]
            self.two_wheeler_bp_ids = ["vehicle.kawasaki.ninja",
                                        "vehicle.yamaha.yzf",
                                        "vehicle.vespa.zx125",
                                        "vehicle.diamondback.century",
                                        "vehicle.gazelle.omafiets",
                                        "vehicle.bh.crossbike",]
            self.vehicle_bp = [bp.id.lower() for bp in self.vehicle_bp if bp.id.lower() not in self.two_wheeler_bp_ids and "firetruck" not in bp.id.lower() and "ambulance" not in bp.id.lower() and "police" not in bp.id.lower()]

            if(town_name is not None):
                self.global_route_planner = GlobalRoutePlanner(self.world.get_map(), sampling_resolution=2.0)
                self.set_center()

            return True
        except Exception as e:
            print(f"Failed to connect to CARLA: {e}")
            return False
    
    def _setup_sync_mode(self, sync=True, set_tm=False):
        settings = self.world.get_settings()
        settings.synchronous_mode = sync
        if sync:
            settings.fixed_delta_seconds = 0.1
        else:
            settings.fixed_delta_seconds = None
        self.world.apply_settings(settings)
        if set_tm:
            self.tm.set_synchronous_mode(sync)

    def load_opendrive_map(self, xodr_path: str) -> bool:
        """
        Load an OpenDRIVE map from file.
        
        Args:
            xodr_path: Path to the .xodr file.
            
        Returns:
            True if map loaded successfully.
        """
        try:
            with open(xodr_path, "r") as f:
                xodr_content = f.read()
            return self.load_opendrive_map_from_string(xodr_content)
        except Exception as e:
            print(f"Failed to load map from {xodr_path}: {e}")
            return False

    def load_opendrive_map_from_string(self, xodr_content: str) -> bool:
        """
        Load an OpenDRIVE map from string content.
        
        Args:
            xodr_content: OpenDRIVE XML content as string.
            
        Returns:
            True if map generated successfully.
        """
        try:
            self.world = self.client.generate_opendrive_world(
                xodr_content,
                carla.OpendriveGenerationParameters(
                    vertex_distance=2.0,
                    max_road_length=50.0,
                    wall_height=0.0,
                    smooth_junctions=True,
                ),
            )
            self.blueprint_library = self.world.get_blueprint_library()
            self._setup_sync_mode()
            print("OpenDRIVE map loaded successfully")

            self.global_route_planner = GlobalRoutePlanner(self.world.get_map(), sampling_resolution=2.0)
            self.set_center()

            return True
        except Exception as e:
            print(f"Failed to generate OpenDRIVE world: {e}")
            return False
        
    def set_center(self):

        carla_map = self.world.get_map()
        waypoints = carla_map.generate_waypoints(1.0)

        # Compute center from all waypoints
        xs = [wp.transform.location.x for wp in waypoints]
        ys = [wp.transform.location.y for wp in waypoints]
        print(f"Waypoint X range: {min(xs)} to {max(xs)}")
        print(f"Waypoint Y range: {min(ys)} to {max(ys)}")

        center_x = (min(xs) + max(xs)) / 2.0
        center_y = (min(ys) + max(ys)) / 2.0

        self.center = carla.Location(x=center_x, y=center_y, z=0)

    def run_blender_compositor(self, sidecar_json_path: str, output_dir: str, blender_bin=os.environ.get("BLENDER_BIN", "blender"), render_samples=128):
        """Invoke Blender headlessly to render GLB assets into the CARLA frame."""
        os.system(
            f"{blender_bin} --background --python blender_render_asset.py -- "
            f"--params {sidecar_json_path} "
            f"--output-dir {output_dir} "
            f"--samples {render_samples} "
            f"--engine CYCLES"
        )


    def compositor(self, output_dir: str):
        """Depth-aware composite the Blender render onto the CARLA RGB frame."""
        os.system(
            f"{sys.executable} {os.path.join(PROJECT_ROOT, 'composite.py')} "
            f"--output-dir {output_dir} "
            f"--epsilon 0.05 "
            f"--alpha-thresh 10"
        )

    def setup_blender_assets(self, sidecar_json_path: str, output_dir: str, blender_bin=os.environ.get("BLENDER_BIN", "blender"), render_samples=128):
        rc = os.system(
            f"{blender_bin} --background --python "
            f"{os.path.join(PROJECT_ROOT, 'blender_setup_scene.py')} -- "
            f"--params {sidecar_json_path} "
            f"--output-dir {output_dir} "
            f"--blend-out {os.path.join(output_dir, 'blender_scene_setup.blend')} "
            f"--samples {render_samples} "
            f"--engine CYCLES"
        )
        if rc != 0:
            raise RuntimeError(f"Blender scene setup failed with exit status {rc}")
        return os.path.join(output_dir, 'blender_scene_setup.blend')
    
    def run_blender_on_cached_file(self, blend_file_path, output_dir, cam_world_transform, blender_bin=os.environ.get("BLENDER_BIN", "blender")):
        x = cam_world_transform['x']
        y = cam_world_transform['y']
        z = cam_world_transform['z']
        yaw = cam_world_transform['yaw']
        rc = os.system(
            f"{blender_bin} --background --python "
            f"{os.path.join(PROJECT_ROOT, 'blender_render_camera.py')} -- "
            f"--blend {blend_file_path} "
            f"--output-dir {output_dir} "
            f"--x {x} --y {y} --z {z} --yaw {yaw} "
        )
        if rc != 0:
            raise RuntimeError(f"Blender camera render failed with exit status {rc}")
        # rendered_path = os.path.join(output_dir, "blender_asset0001.png")
        # final_path = os.path.join(output_dir, output_file_name)
        # os.rename(rendered_path, final_path)
        # print(f"Blender render saved to {final_path}")

    def build_sidecar_json(self, output_dir):
        rgb_cam = self.cameras["front"]
        attrs = rgb_cam.attributes
        FOV = float(attrs['fov'])
        W = int(attrs['image_size_x'])
        H = int(attrs['image_size_y'])
        cam_world_transform = rgb_cam.get_transform()

        if(self.glb_assets is not None):
            intrinsics = self.build_camera_intrinsics(FOV, W, H)
            print([a.get('angle_offset') for a in self.glb_assets])
            sidecar = {
                "camera_world_transform": self.transform_to_dict(
                    cam_world_transform
                ),
                "camera_intrinsics": intrinsics,
                "image_w": W,
                "image_h": H,
                "coord_frame": "UE4_left_handed_Z_up",
                "assets": [
                    {
                        "asset_world_location": a["asset_world_location"],
                        "glb_path": a["glb_path"],
                        "scale": a["scale"],
                        "roll_offset_deg": a['roll_offset_deg'],
                        "pitch_offset_deg": a['pitch_offset_deg'],
                        "yaw_offset_deg": a['yaw_offset_deg'],
                        # road-surface height under the asset: Blender rests the model on it
                        "ground_z": a.get("ground_z"),
                    }
                    for a in self.glb_assets
                ],
                # Grass ground fill + CARLA-matched sun (populated by
                # bg_asset_carla.run_subblock_pipeline). blender_setup_scene.py
                # renders these so the plate shows filled ground and consistent
                # asset shadows instead of bare CARLA terrain.
                "ground_polygons": getattr(self, "ground_polygons", None) or [],
                # Lane-marking paint (road_marks.build_road_marks): CARLA does not paint
                # marks on OpenDRIVE-generated roads, so Blender draws them.
                "road_marks": getattr(self, "road_marks", None) or {},
                "sun": getattr(self, "sun_params", None) or {},
            }
            sidecar_path = os.path.join(output_dir, "scene_params.json")
            with open(sidecar_path, "w") as fh:
                json.dump(sidecar, fh, indent=2)
            print(f"[pipeline] Scene params saved → {sidecar_path}")

            return sidecar_path
        
        return None

    def render_sequence(self, num_steps=10, output_dir="carla_blender_output"):
        os.makedirs(output_dir, exist_ok=True)
        rgb_cam = self.cameras["front"]
        dep_cam = self.cameras["depth"]
        attrs = rgb_cam.attributes
        FOV = float(attrs['fov'])
        W = int(attrs['image_size_x'])
        H = int(attrs['image_size_y'])

        rgb_queue = Q.Queue()
        depth_queue = Q.Queue()
        rgb_cam.listen(rgb_queue.put)
        dep_cam.listen(depth_queue.put)

        WARMUP_TICKS = 20
        for _ in range(WARMUP_TICKS):
            self.tick()
            time.sleep(0.5)

        render_results = []

        initial_sidecar_json_path = self.build_sidecar_json(output_dir)
        blender_file_path = self.setup_blender_assets(initial_sidecar_json_path, output_dir)

        for t in range(num_steps):
            for _, agent in enumerate(self.agents):
                control = agent.run_step(verbose=agent!=self.ego_agent)
                # print(agent._vehicle.id, control)
                if("pedestrian" in agent._vehicle.type_id):
                    continue
                agent._vehicle.apply_control(control)

            print("[pipeline] Cameras attached. Waiting for frames …")
            self.tick()
            time.sleep(1.0)
            self.tick()

            rgb_frame = self.wait_for_image(rgb_queue)
            cam_world_transform = rgb_frame.transform
            depth_frame = self.wait_for_image(depth_queue)
            # cam_world_transform = rgb_cam.get_transform()

            # print("TRANSFORM : ", rgb_transform, cam_world_transform)

            # ── 7. Save camera frames ─────────────────────────────────────────────
            rgb_path = os.path.join(output_dir, "carla_rgb.png")
            rgb_frame.save_to_disk(rgb_path)
            print(f"[pipeline] RGB saved → {rgb_path}")

            depth_raw_path = os.path.join(output_dir, "carla_depth_raw.png")
            depth_frame.save_to_disk(depth_raw_path)

            raw_arr = np.frombuffer(depth_frame.raw_data, dtype=np.uint8).reshape((H, W, 4))
            depth_m = self.depth_to_metric(raw_arr)
            depth_npy_path = os.path.join(output_dir, "carla_depth_m.npy")
            np.save(depth_npy_path, depth_m.astype(np.float32))
            print(f"[pipeline] Depth (metric) saved → {depth_npy_path}")

            # ── 8. Build Blender sidecar JSON and run compositor (GLB assets) ─────
            composite_output_path: Optional[str] = None

            if self.glb_assets is not None:
                # sidecar_path = self.build_sidecar_json(output_dir)
                # self.run_blender_compositor(sidecar_json_path=sidecar_path, output_dir=output_dir)
                self.run_blender_on_cached_file(blender_file_path, output_dir, self.transform_to_dict(cam_world_transform))
                self.compositor(output_dir=output_dir)
                composite_output_path = os.path.join(output_dir, "output_composite.png")
                os.rename(composite_output_path, os.path.join(output_dir, f"carla_rgb_{t:04d}.png"))
                print(f"[pipeline] Composite → {composite_output_path}")
            else:
                print("[pipeline] No GLB assets – skipping Blender compositor.")
                os.rename(rgb_path, os.path.join(output_dir, f"carla_rgb_{t:04d}.png"))

            render_results.append({"front": os.path.join(output_dir, f"carla_rgb_{t:04d}.png"), "timestep": t})
        
        self.render_video(render_results, os.path.join(output_dir, "carla_render.mp4"), fps=15)
    
    def render_sequence_from_agents_json(
        self,
        agents_json: str,
        output_dir: str = "output",
        prefix: str = "iter",
        num_steps: int = 10,
        wait_time: float = 0.1,
    ):
        """
        Load map, spawn agents, and render a sequence over multiple timesteps.

        Args:
            agents_json: JSON describing agents.
            output_dir: Directory to save images.
            prefix: Filename prefix.
            num_steps: Number of timesteps to simulate.
            wait_time: Sleep time between ticks.

        Returns:
            List of dicts with image paths per timestep.
        """

        os.makedirs(output_dir, exist_ok=True)
        # self.draw_lane_markings(self.world)

        self.spawn_agents_from_json(agents_json)
        # self.spawn_random_vehicles(num_vehicles=40)

        self.setup_camera("front")
        self.setup_bev_camera()

        WARMUP_TICKS = 10
        for _ in range(WARMUP_TICKS):
            self.tick()
            time.sleep(wait_time)

        results = []
        runtime_actors = [
            {
                "agent_id": f"{'ego' if meta.get('is_ego') else 'actor'}_{index}",
                "type": meta.get("type", "vehicle"),
                "type_id": getattr(agent._vehicle, "type_id", meta.get("type", "vehicle")),
                "is_ego": bool(meta.get("is_ego")),
                "motion_description": meta.get("motion_description", ""),
                "positions": [],
            }
            for index, (agent, meta) in enumerate(zip(self.agents, self.agent_metadata))
        ]

        # for agent in self.agents:
        #     print(f"Agent {agent._vehicle.id} waypoints:")
        #     for wp, road_option in agent._local_planner._waypoints_queue:
        #         print(wp.transform.location.x, wp.transform.location.y, road_option)

        # exit(0)

        # --- Simulation loop ---
        for t in range(num_steps):
            step_prefix = f"{prefix}_{t:04d}"

            # Tick simulator (important for CARLA sync mode)
            self.tick()
            time.sleep(wait_time)
            
            # ego_control = self.ego_agent.run_step(debug=True)
            # ego_control = self.ego_agent.run_step()
            # self.ego_agent._vehicle.apply_control(ego_control)

            for i, agent in enumerate(self.agents):
                control = agent.run_step(verbose=agent!=self.ego_agent)
                # if(agent == self.ego_agent):
                #     continue
                if("pedestrian" in agent._vehicle.type_id):
                    continue
                print(agent._vehicle.id, control)
                agent._vehicle.apply_control(control)

            for actor_row, agent in zip(runtime_actors, self.agents):
                transform = agent._vehicle.get_transform()
                actor_row["positions"].append({
                    "x": float(transform.location.x),
                    "y": float(transform.location.y),
                    "z": float(transform.location.z),
                    "yaw": float(transform.rotation.yaw),
                })
            
            # if(len(self.ego_agent._local_planner._waypoints_queue) == 0):
            #     print("Ego agent has reached its destination.")
            #     break
            
            # Paths
            front_path = os.path.join(output_dir, f"{step_prefix}_front.png")
            bev_path = os.path.join(output_dir, f"{step_prefix}_bev.png")

            # Capture
            self.capture_image("front", front_path)
            self.capture_image("bev", bev_path)

            results.append({
                "timestep": t,
                "front": front_path,
                "bev": bev_path
            })

        map_points = []
        for waypoint in self.world.get_map().generate_waypoints(2.0):
            location = waypoint.transform.location
            map_points.append({
                "x": float(location.x),
                "y": float(location.y),
                "z": float(location.z),
                "road_id": int(waypoint.road_id),
                "lane_id": int(waypoint.lane_id),
            })
        with open(os.path.join(output_dir, "runtime_trajectories.json"), "w") as handle:
            json.dump({
                "fixed_delta_seconds": self.world.get_settings().fixed_delta_seconds,
                "actors": runtime_actors,
                "map_points": map_points,
            }, handle, indent=2)
        return results

    def _frame_at(self, q, frame: int, timeout: float = 10.0):
        """The image of simulation ``frame`` from a sensor queue (older ones are dropped)."""
        img = self.wait_for_image(q, timeout=timeout)
        while img.frame < frame:
            img = self.wait_for_image(q, timeout=timeout)
        while True:                                   # a later frame already queued? keep the newest <= frame
            try:
                nxt = q.get_nowait()
            except Exception:
                break
            if nxt.frame > frame:
                q.put(nxt)
                break
            img = nxt
        return img

    def _drain_latest(self, q, timeout: float = 10.0):
        """Return the most recent frame in a sensor queue (draining stale ones)."""
        frame = self.wait_for_image(q, timeout=timeout)
        while True:
            try:
                frame = q.get_nowait()
            except Exception:
                break
        return frame

    def run_blender_batch(self, blend_file_path, poses_json_path, output_dir,
                          blender_bin=os.environ.get("BLENDER_BIN", "blender")):
        """Render ALL camera poses in a SINGLE Blender process.

        ``blender_render_camera.py`` loops over the poses in ``poses_json_path``;
        for multi-pose input it writes each pose into its own sub-directory
        ``<output_dir>/<pose_name>/`` (blender_asset0001.png + blender_depth0001.exr).
        This avoids launching Blender once per frame (the big speedup).
        """
        rc = os.system(
            f"{blender_bin} --background --python "
            f"{os.path.join(PROJECT_ROOT, 'blender_render_camera.py')} -- "
            f"--blend {blend_file_path} "
            f"--output-dir {output_dir} "
            f"--poses-json {poses_json_path} "
        )
        if rc != 0:
            raise RuntimeError(f"Blender batch render failed with exit status {rc}")
        return rc

    def render_composited_from_agents_json(
        self,
        agents_json,
        output_dir: str = "output",
        prefix: str = "iter",
        num_steps: int = 10,
        wait_time: float = 0.1,
        render_samples: int = 64,
    ):
        """Render a sequence like ``render_sequence_from_agents_json`` but composite
        the background GLB assets in ``self.glb_assets`` onto every front frame via
        Blender (depth-aware), and also capture a BEV frame per step.

        Requires the blender helper scripts (blender_setup_scene.py,
        blender_render_camera.py, composite.py) to be importable from CWD and
        ``BLENDER_BIN`` to point at a working Blender. If ``self.glb_assets`` is
        empty/None the front frame is the plain CARLA capture.
        """
        import shutil

        os.makedirs(output_dir, exist_ok=True)

        self.spawn_agents_from_json(agents_json)
        self.setup_camera("front")
        self.setup_camera("depth")
        self.setup_bev_camera()

        front_cam = self.cameras["front"]
        depth_cam = self.cameras["depth"]
        bev_cam = self.cameras["bev"]
        attrs = front_cam.attributes
        W = int(attrs["image_size_x"])
        H = int(attrs["image_size_y"])

        rgb_queue = Q.Queue()
        depth_queue = Q.Queue()
        bev_queue = Q.Queue()
        front_cam.listen(rgb_queue.put)
        depth_cam.listen(depth_queue.put)
        bev_cam.listen(bev_queue.put)

        WARMUP_TICKS = 10
        for _ in range(WARMUP_TICKS):
            self.tick()
            time.sleep(wait_time)

        # ── Build the Blender scene ONCE (import GLBs, save reusable .blend) ──
        blend_file = None
        have_glb = bool(getattr(self, "glb_assets", None))
        if have_glb:
            sidecar_path = self.build_sidecar_json(output_dir)
            if sidecar_path is not None:
                print(f"[render] Building Blender scene from {len(self.glb_assets)} GLB asset(s)…")
                blend_file = self.setup_blender_assets(
                    sidecar_path, output_dir, render_samples=render_samples)
        else:
            print("[render] No GLB background assets — front frames are plain CARLA capture.")

        frame_dir = os.path.join(output_dir, "_composite")
        os.makedirs(frame_dir, exist_ok=True)
        results = []

        for t in range(num_steps):
            step_prefix = f"{prefix}_{t:04d}"

            for agent in self.agents:
                control = agent.run_step(verbose=agent != self.ego_agent)
                if "pedestrian" in agent._vehicle.type_id:
                    continue
                agent._vehicle.apply_control(control)

            self.tick()
            time.sleep(wait_time)

            # same simulation frame for all three: draining each queue independently can pair
            # an RGB plate from the previous tick with this tick's depth (misaligned composite)
            tick_frame = self.world.get_snapshot().frame
            rgb_frame = self._frame_at(rgb_queue, tick_frame)
            depth_frame = self._frame_at(depth_queue, tick_frame)
            bev_frame = self._frame_at(bev_queue, tick_frame)
            cam_world_transform = rgb_frame.transform

            front_out = os.path.join(output_dir, f"{step_prefix}_front.png")
            bev_out = os.path.join(output_dir, f"{step_prefix}_bev.png")

            # Save BEV (plain CARLA capture).
            bev_frame.save_to_disk(bev_out)

            if blend_file is not None:
                # Save the CARLA RGB + metric depth the compositor consumes.
                rgb_path = os.path.join(frame_dir, "carla_rgb.png")
                rgb_frame.save_to_disk(rgb_path)
                raw = np.frombuffer(depth_frame.raw_data, dtype=np.uint8).reshape((H, W, 4))
                depth_m = self.depth_to_metric(raw)
                np.save(os.path.join(frame_dir, "carla_depth_m.npy"),
                        depth_m.astype(np.float32))

                # Render GLBs from this frame's camera pose, then depth-composite.
                self.run_blender_on_cached_file(
                    blend_file, frame_dir,
                    self.transform_to_dict(cam_world_transform))
                self.compositor(output_dir=frame_dir)

                comp = os.path.join(frame_dir, "output_composite.png")
                if os.path.isfile(comp):
                    shutil.copy(comp, front_out)
                    os.remove(comp)
                else:
                    print(f"[render] WARNING: composite missing at step {t}; using raw CARLA frame.")
                    shutil.copy(rgb_path, front_out)
            else:
                rgb_frame.save_to_disk(front_out)

            print(f"[render] step {t + 1}/{num_steps} → {front_out}")
            results.append({"timestep": t, "front": front_out, "bev": bev_out})

        front_cam.stop()
        depth_cam.stop()
        bev_cam.stop()
        return results

    # ── runtime trajectory recording (shared by both render paths) ──────────
    # The bundle exporter and the batch runner both key success on
    # render/runtime_trajectories.json. It used to be written only by the
    # non-composited renderer, so any scene WITH background assets — i.e. the
    # more complete ones — was recorded as a failed run.
    def _new_runtime_actors(self):
        return [
            {
                "agent_id": f"{'ego' if meta.get('is_ego') else 'actor'}_{index}",
                "type": meta.get("type", "vehicle"),
                "type_id": getattr(agent._vehicle, "type_id", meta.get("type", "vehicle")),
                "is_ego": bool(meta.get("is_ego")),
                "motion_description": meta.get("motion_description", ""),
                "positions": [],
            }
            for index, (agent, meta) in enumerate(zip(self.agents, self.agent_metadata))
        ]

    def _append_runtime_positions(self, runtime_actors):
        for actor_row, agent in zip(runtime_actors, self.agents):
            transform = agent._vehicle.get_transform()
            actor_row["positions"].append({
                "x": float(transform.location.x),
                "y": float(transform.location.y),
                "z": float(transform.location.z),
                "yaw": float(transform.rotation.yaw),
            })

    def _dump_runtime_trajectories(self, output_dir, runtime_actors):
        map_points = []
        for waypoint in self.world.get_map().generate_waypoints(2.0):
            location = waypoint.transform.location
            map_points.append({
                "x": float(location.x),
                "y": float(location.y),
                "z": float(location.z),
                "road_id": int(waypoint.road_id),
                "lane_id": int(waypoint.lane_id),
            })
        path = os.path.join(output_dir, "runtime_trajectories.json")
        with open(path, "w") as handle:
            json.dump({
                "fixed_delta_seconds": self.world.get_settings().fixed_delta_seconds,
                "actors": runtime_actors,
                "map_points": map_points,
            }, handle, indent=2)
        return path

    def render_composited_decoupled(
        self,
        agents_json,
        output_dir: str = "output",
        prefix: str = "iter",
        num_steps: int = 100,
        wait_time: float = 0.1,
        render_samples: int = 64,
    ):
        """Decoupled 3-phase renderer (big speedup over the per-frame version).

        Phase 1 — SIMULATION: step CARLA for ``num_steps`` ticks; for each tick
                  save front RGB + metric depth + BEV and record the camera pose.
                  No Blender in the loop → fast.
        Phase 2 — BATCH BLENDER: build the GLB scene ONCE, then render every
                  recorded pose in a SINGLE Blender process (one launch instead
                  of ``num_steps`` launches).
        Phase 3 — COMPOSITE: depth-composite every frame in-process (no per-frame
                  python subprocess) and assemble the front frames.

        Returns the same ``[{timestep, front, bev}]`` list as the per-frame
        renderer so downstream video assembly is unchanged.
        """
        import json as _json
        import shutil

        os.makedirs(output_dir, exist_ok=True)
        frames_root = os.path.join(output_dir, "_frames")
        os.makedirs(frames_root, exist_ok=True)

        self.spawn_agents_from_json(agents_json)
        self.setup_camera("front")
        self.setup_camera("depth")
        self.setup_bev_camera()

        front_cam = self.cameras["front"]
        depth_cam = self.cameras["depth"]
        bev_cam = self.cameras["bev"]
        attrs = front_cam.attributes
        W = int(attrs["image_size_x"])
        H = int(attrs["image_size_y"])

        rgb_queue = Q.Queue()
        depth_queue = Q.Queue()
        bev_queue = Q.Queue()
        front_cam.listen(rgb_queue.put)
        depth_cam.listen(depth_queue.put)
        bev_cam.listen(bev_queue.put)

        for _ in range(10):
            self.tick()
            time.sleep(wait_time)

        have_glb = bool(getattr(self, "glb_assets", None))

        # ── Phase 1: simulation + capture ────────────────────────────────────
        print(f"[render] Phase 1/3 — simulating {num_steps} steps (capture only)…")
        poses = []
        results = []
        runtime_actors = self._new_runtime_actors()
        for t in range(num_steps):
            step_prefix = f"{prefix}_{t:04d}"
            frame_dir = os.path.join(frames_root, step_prefix)
            os.makedirs(frame_dir, exist_ok=True)

            for agent in self.agents:
                control = agent.run_step(verbose=agent != self.ego_agent)
                if "pedestrian" in agent._vehicle.type_id:
                    continue
                agent._vehicle.apply_control(control)

            self.tick()
            time.sleep(wait_time)

            self._append_runtime_positions(runtime_actors)

            rgb_frame = self._drain_latest(rgb_queue)
            depth_frame = self._drain_latest(depth_queue)
            bev_frame = self._drain_latest(bev_queue)
            cam_world_transform = rgb_frame.transform

            bev_out = os.path.join(output_dir, f"{step_prefix}_bev.png")
            bev_frame.save_to_disk(bev_out)

            if have_glb:
                rgb_frame.save_to_disk(os.path.join(frame_dir, "carla_rgb.png"))
                raw = np.frombuffer(depth_frame.raw_data, dtype=np.uint8).reshape((H, W, 4))
                depth_m = self.depth_to_metric(raw)
                np.save(os.path.join(frame_dir, "carla_depth_m.npy"),
                        depth_m.astype(np.float32))
                pose = self.transform_to_dict(cam_world_transform)
                pose["name"] = step_prefix
                poses.append(pose)
            else:
                rgb_frame.save_to_disk(os.path.join(output_dir, f"{step_prefix}_front.png"))

            results.append({
                "timestep": t,
                "front": os.path.join(output_dir, f"{step_prefix}_front.png"),
                "bev": bev_out,
            })

        self._dump_runtime_trajectories(output_dir, runtime_actors)

        front_cam.stop()
        depth_cam.stop()
        bev_cam.stop()

        if not have_glb:
            print("[render] No GLB assets — plain CARLA front frames (no compositing).")
            return results

        # ── Phase 2: build scene once, batch-render all poses in ONE Blender ──
        print(f"[render] Phase 2/3 — building Blender scene + batch-rendering "
              f"{len(poses)} poses in ONE process…")
        sidecar_path = self.build_sidecar_json(output_dir)
        blend_file = self.setup_blender_assets(
            sidecar_path, output_dir, render_samples=render_samples)

        poses_json = os.path.join(frames_root, "poses.json")
        with open(poses_json, "w") as fh:
            _json.dump(poses, fh)
        self.run_blender_batch(blend_file, poses_json, frames_root)

        # ── Phase 3: composite every frame in-process ────────────────────────
        print(f"[render] Phase 3/3 — compositing {len(poses)} frames in-process…")
        try:
            from composite import composite_dir
        except Exception as e:
            raise RuntimeError(f"Could not import composite_dir: {e}") from e

        for t, pose in enumerate(poses):
            step_prefix = pose["name"]
            frame_dir = os.path.join(frames_root, step_prefix)
            front_out = os.path.join(output_dir, f"{step_prefix}_front.png")
            asset_png = os.path.join(frame_dir, "blender_asset0001.png")
            raw_rgb = os.path.join(frame_dir, "carla_rgb.png")

            if os.path.isfile(asset_png):
                try:
                    comp = composite_dir(frame_dir, save_debug=False, quiet=True)
                    shutil.copy(comp, front_out)
                except Exception as e:
                    raise RuntimeError(
                        f"Composite failed at {step_prefix}: {e}"
                    ) from e
            else:
                raise RuntimeError(
                    f"Missing Blender asset render for {step_prefix}: {asset_png}"
                )
            if (t + 1) % 10 == 0 or t == len(poses) - 1:
                print(f"[render]   composited {t + 1}/{len(poses)}")

        return results

    def render_video(self, render_results, output_path, fps=15):
        if cv2 is None:
            print("OpenCV is not installed. Cannot render video.")
            return False

        frame_size = None
        video_writer = None

        for result in render_results:
            front_path = result["front"]
            frame = cv2.imread(front_path)

            if frame is None:
                print(f"Failed to read frame from {front_path}")
                continue

            if frame_size is None:
                frame_size = (frame.shape[1], frame.shape[0])
                video_writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, frame_size)

            video_writer.write(frame)

        if video_writer:
            video_writer.release()
            print(f"Video saved to {output_path}")
            return True
        else:
            print("No frames were written to the video.")
            return False

    def load_town(self, town_name: str) -> bool:
        """
        Load a predefined CARLA town.
        
        Args:
            town_name: Name of the town (e.g., "Town01", "Town05").
            
        Returns:
            True if town loaded successfully.
        """
        try:
            self.world = self.client.load_world(town_name)
            self.blueprint_library = self.world.get_blueprint_library()
            self._setup_sync_mode()
            print(f"Loaded {town_name}")
            return True
        except Exception as e:
            print(f"Failed to load {town_name}: {e}")
            return False

    def visualize_waypoint_queue(self, world, waypoint_queue, life_time=10.0, color=None):
        """
        Visualize a queue of waypoints in CARLA world.

        Args:
            world: carla.World
            waypoint_queue: list of (carla.Waypoint, RoadOption)
            life_time: how long drawings persist
            color: carla.Color (optional)
        """
        debug = world.debug

        if color is None:
            color = carla.Color(r=0, g=255, b=0)

        prev_loc = None

        for wp, road_option in waypoint_queue:
            loc = wp.transform.location

            # Draw waypoint point
            debug.draw_point(
                loc,
                size=0.1,
                color=color,
                life_time=life_time
            )

            # Draw connection line
            if prev_loc is not None:
                debug.draw_line(
                    prev_loc,
                    loc,
                    thickness=0.05,
                    color=color,
                    life_time=life_time
                )

            prev_loc = loc

    def set_agent_destination(self, agent, dest, start):
        """
        Set control action for an agent.
        
        Args:
            agent: The agent to control.
            dest: Destination waypoint.
            start: Starting waypoint.
        """
        agent.set_destination(
            dest, start_location=start
        )

        # for wp, road_option in agent._local_planner._waypoints_queue:
            # print(wp.transform.location)
        # exit(0)
        # if(agent != self.ego_agent):
        # self.visualize_waypoint_queue(self.world, agent._local_planner._waypoints_queue, life_time=30.0)
    
    def get_waypoint(self, road_id, lane_id, distance_along_lane, section_id=0):
        start_edge = self.global_route_planner._road_id_to_edge[road_id][section_id][lane_id]
        path_start_edge = self.global_route_planner._graph.edges[start_edge]['path']
        if(distance_along_lane >= len(path_start_edge)):
            print(f"Distance along lane {distance_along_lane} exceeds lane length {len(path_start_edge)}. Adjusting to maximum.")
            distance_along_lane = len(path_start_edge) - 1
        start_waypoint = path_start_edge[distance_along_lane]
        return start_waypoint

    def spawn_agent(
        self,
        blueprint: str = "vehicle.tesla.model3",
        road_id=None,
        lane_id=None,
        distance_along_lane=None,
        section_id=0
    ) -> Optional[Any]:
        """
        Spawn the ego vehicle.
        
        Args:
            blueprint: Vehicle blueprint name.
            transform: Optional specific transform to spawn at.
            
        Returns:
            The spawned ego vehicle actor, or None on failure.
        """
        try:
            bp = self.blueprint_library.find(blueprint)
            bp.set_attribute("role_name", "vehicle")
            
            if road_id is None:
                spawn_points = self.world.get_map().get_spawn_points()
                if not spawn_points:
                    print("No spawn points available")
                    return None
                transform = spawn_points[0]
            else:
                start_edge = self.global_route_planner._road_id_to_edge[road_id][section_id][lane_id]
                path_start_edge = self.global_route_planner._graph.edges[start_edge]['path']
                if(distance_along_lane >= len(path_start_edge)):
                    print(f"Distance along lane {distance_along_lane} exceeds lane length {len(path_start_edge)}. Adjusting to maximum.")
                    distance_along_lane = len(path_start_edge) - 1
                start_waypoint = path_start_edge[distance_along_lane]
                transform = start_waypoint.transform

            transform.location.z += 0.3  # Lift vehicle slightly to avoid spawn collisions
            vehicle = self.world.spawn_actor(bp, transform)
            if("pedestrian" in blueprint):
                agent = PedestrianAgent(vehicle)
            else:
                agent = BehaviorAgent(vehicle, \
                                            opt_dict={'target_speed' : 50, 'max_throttle' : 0.75},\
                                            grp_inst=self.global_route_planner)
            self.actors.append(vehicle)
            self.agents.append(agent)

            print(f"Spawned vehicle at {transform.location}")
            return vehicle, agent, transform
        except Exception as e:
            print(f"Failed to spawn vehicle: {e}")
            return None

    def spawn_ego_vehicle(
        self,
        blueprint: str = "vehicle.tesla.model3",
        road_id=None,
        lane_id=None,
        distance_along_lane=None,
        section_id=0
    ) -> Optional[Any]:
        """
        Spawn the ego vehicle.
        
        Args:
            blueprint: Vehicle blueprint name.
            transform: Optional specific transform to spawn at.
            
        Returns:
            The spawned ego vehicle actor, or None on failure.
        """
        try:
            self.ego_vehicle, self.ego_agent, self.ego_transform = self.spawn_agent(blueprint, road_id, lane_id, distance_along_lane, section_id)
            print(f"Spawned ego vehicle at {self.ego_transform.location}")
            return self.ego_vehicle, self.ego_agent, self.ego_transform
        except Exception as e:
            print(f"Failed to spawn ego vehicle: {e}")
            return None
        
    @staticmethod
    def _item_location(item):
        """Return the carla.Location of a trajectory item.

        Items may be ``(waypoint, road_option)`` tuples, a ``carla.Waypoint``,
        or a ``carla.Location`` — normalise all of them to a Location.
        """
        if isinstance(item, (tuple, list)):
            item = item[0]
        if hasattr(item, "transform"):  # carla.Waypoint
            return item.transform.location
        return item  # carla.Location

    def set_agent_trajectory(self, agent, trajectory):
        """
        Set a trajectory for an agent to follow.

        Args:
            agent: The agent to control.
            trajectory: List of (waypoint, road_option) tuples defining the path
                (as produced by ``_deserialize_trajectory``). Legacy callers may
                also pass a bare list of ``carla.Location``.
        """
        if not trajectory:
            return
        if "pedestrian" in agent._vehicle.type_id:
            # Pedestrians walk a densified list of raw Locations.
            locs = [self._item_location(it) for it in trajectory]
            locs = self._interpolate_locations(locs, max_step=1.0)
            agent.set_trajectory(locs)
        else:
            # The location-based LocalPlanner follows a List[carla.Location].
            # Densify + re-project the planned waypoints onto driving lanes so
            # the route stays on-road, then hand over bare Locations.
            locs = self._interpolate_waypoint_plan(trajectory, max_step=1.0)
            locs = self._drop_points_behind(agent._vehicle, locs)
            agent._local_planner.set_global_plan(locs, clean_queue=True)
 
    def spawn_agents_from_json(self, json):
        self.agent_metadata = []
        controllers = {}                      # label -> MotionController (actors with a motion spec)
        vehicles_by_label = {}
        for index, agent_dict in enumerate(json['agents']):
            agent = None
            vehicle = None
            try:
                blueprint_type = agent_dict['type']
                is_ego = agent_dict.get('is_ego', False)
                if agent_dict.get('blueprint'):
                    bp_id = agent_dict['blueprint']
                elif is_ego and blueprint_type == "vehicle":
                    bp_id = "vehicle.tesla.model3"
                else:
                    bp_id = self.get_bp_from_type(blueprint_type)
                if(is_ego):
                    vehicle, agent, start_transform = self.spawn_ego_vehicle(blueprint=bp_id, road_id=int(agent_dict['start_road_id']), lane_id=int(agent_dict['start_lane_id']), distance_along_lane=int(agent_dict['start_distance_along_lane']))
                else:
                    vehicle, agent, start_transform = self.spawn_agent(blueprint=bp_id, road_id=int(agent_dict['start_road_id']), lane_id=int(agent_dict['start_lane_id']), distance_along_lane=int(agent_dict['start_distance_along_lane']))
                
                if agent is not None and vehicle is not None:
                    self.agent_metadata.append({
                        "type": agent_dict.get("type", "vehicle"),
                        "is_ego": bool(agent_dict.get("is_ego", False)),
                        "motion_description": agent_dict.get("motion_description", ""),
                    })
                if(agent_dict['trajectory'] is not None):
                    self.set_agent_trajectory(agent, agent_dict['trajectory'])
                if agent is not None and vehicle is not None:
                    label = f"{blueprint_type}_{index}"
                    vehicles_by_label[label] = vehicle
                    if agent_dict.get("motion"):
                        controllers[label] = self._attach_motion(agent, vehicle, agent_dict, label)
                
                # dest_edge = self.global_route_planner._road_id_to_edge[int(agent_dict['destination_road_id'])][0][int(agent_dict['destination_lane_id'])]
                # path_dest_edge = self.global_route_planner._graph.edges[dest_edge]['path']
                
                # if(agent_dict['destination_distance_along_lane'] >= len(path_dest_edge)):
                #     print(f"Destination distance along lane {agent_dict['destination_distance_along_lane']} exceeds lane length {len(path_dest_edge)}. Adjusting to maximum.")
                #     agent_dict['destination_distance_along_lane'] = len(path_dest_edge) - 1
                
                # if(len(path_dest_edge) == 0):
                #     dest_waypoint = self.global_route_planner._graph.edges[dest_edge]['entry_waypoint']
                # else:
                #     dest_waypoint = path_dest_edge[int(agent_dict['destination_distance_along_lane'])]
                # dest_loc = dest_waypoint.transform.location
                # self.set_agent_destination(agent, dest_loc, start_transform.location)

            except Exception as e:
                print(f"Failed to set destination for agent: {e}")
        # triggers refer to other actors by label: give every controller the actors
        for mc in controllers.values():
            mc.peers = vehicles_by_label
        self.motion_controllers = controllers

    def _attach_motion(self, agent, vehicle, agent_dict, label):
        """Make the agent execute the foreground agent's motion spec (speed profile,
        start delay/trigger, stops, end behaviour, reactivity, lights)."""
        import motion_control as MC
        spec = MC.normalize(agent_dict["motion"], agent_dict.get("type"), bool(agent_dict.get("is_ego")))
        plan_xy = [(w["x"], w["y"]) if "x" in w else (w["waypoint"]["x"], w["waypoint"]["y"])
                   for w in (agent_dict.get("trajectory_xy") or [])] or \
                  [(item[0].transform.location.x, item[0].transform.location.y)
                   if isinstance(item, (tuple, list)) else (item["waypoint"]["x"], item["waypoint"]["y"])
                   for item in agent_dict.get("trajectory") or []]
        mc = MC.MotionController(spec, plan_xy, label)
        agent.motion_controller = mc
        if spec.get("end_behavior") == "continue" and plan_xy and hasattr(agent, "_local_planner"):
            # keep driving along the lane after the scripted path ends
            try:
                last = self.world.get_map().get_waypoint(carla.Location(x=plan_xy[-1][0], y=plan_xy[-1][1]))
                ext, wp = [], last
                for _ in range(60):
                    nxt = wp.next(2.0)
                    if not nxt:
                        break
                    wp = nxt[0]
                    ext.append(wp.transform.location)
                agent._local_planner.set_global_plan(ext, clean_queue=False)
            except Exception as exc:
                print(f"[motion] {label}: could not extend the path ({exc})")
        if spec.get("lights") and "pedestrian" not in vehicle.type_id:
            state = carla.VehicleLightState.NONE
            names = {"position": "Position", "low_beam": "LowBeam", "high_beam": "HighBeam", "brake": "Brake",
                     "right_blinker": "RightBlinker", "left_blinker": "LeftBlinker", "reverse": "Reverse",
                     "fog": "Fog", "interior": "Interior", "special1": "Special1", "special2": "Special2"}
            for n in spec["lights"]:
                state |= getattr(carla.VehicleLightState, names.get(n, ""), carla.VehicleLightState.NONE)
            try:
                vehicle.set_light_state(carla.VehicleLightState(state))
            except Exception as exc:
                print(f"[motion] {label}: lights not applied ({exc})")
        print(f"[motion] {label}: speed {[(s['from_waypoint'], s['speed_mps']) for s in spec['speed_profile']]} m/s, "
              f"start {spec['start']}, stops {spec['stops']}, end {spec['end_behavior']}, reactive {spec['reactive']}")
        return mc


    def spawn_agents(self, agents_config: List[Dict[str, Any]]) -> List[Any]:
        """
        Spawn multiple agents based on configuration.
        
        Args:
            agents_config: List of agent configuration dictionaries.
            
        Returns:
            List of successfully spawned actors.
        """
        if self.ego_vehicle is None:
            print("Ego vehicle must be spawned before other agents")
            return []
        
        spawned_agents = []
        ego_transform = self.ego_transform
        
        for agent_config in agents_config:
            actor = self._spawn_single_agent(agent_config, ego_transform)
            if actor:
                spawned_agents.append(actor)
        
        return spawned_agents
    
    def get_bp_from_type(self, bp_type):
        if(bp_type == "vehicle"):
            return random.choice(self.vehicle_bp)
        elif(bp_type == "pedestrian"):
            return random.choice(self.walker_bp)
            # return random.choice(self.vehicle_bp)
        elif(bp_type == "firetruck"):
            return random.choice(self.firetruck_bp)
        elif(bp_type == "ambulance"):
            return random.choice(self.ambulance_bp)
        elif(bp_type == "police"):
            return random.choice(self.police_bp)
        elif(bp_type == "two_wheeler"):
            return random.choice(self.two_wheeler_bp_ids)
        else:
            raise "vehicle.tesla.model3"

    def _spawn_single_agent(
        self,
        agent_config: Dict[str, Any],
        ego_transform: Any,
    ) -> Optional[Any]:
        """
        Spawn a single agent relative to ego vehicle.
        
        Args:
            agent_config: Agent configuration with bp, position, orientation.
            ego_transform: Ego vehicle's transform for relative positioning.
            
        Returns:
            Spawned actor or None on failure.
        """
        try:
            bp = self.blueprint_library.find(agent_config["bp"])
            rel_pos = agent_config["relative_position"]
            rel_rot = agent_config.get("relative_orientation", [0, 0, 0])
            
            # world_tf = self._relative_to_world(ego_transform, rel_pos, rel_rot)
            world_tf = self.make_transform(rel_pos, rel_rot)
            
            actor = self.world.try_spawn_actor(bp, world_tf)
            if(self.config.tm_port and actor):
                actor.set_autopilot(True, self.tm.get_port())
            if actor:
                self.actors.append(actor)
                print(f"Spawned {agent_config['bp']} at {world_tf.location}")
            else:
                print(f"Failed to spawn {agent_config['bp']} (collision or invalid location)")
            return actor
        except Exception as e:
            print(f"Error spawning agent: {e}")
            return None
        
    def make_transform(
        self,
        position: List[float],
        rotation: List[float],
    ) -> Any:
        """
        Create a CARLA Transform from position and rotation lists.
        
        Args:
            position: [x, y, z] coordinates.
            rotation: [pitch, yaw, roll] angles in degrees.
        """
        return carla.Transform(
            carla.Location(x=position[0], y=position[1], z=position[2]),
            carla.Rotation(pitch=rotation[0], yaw=rotation[1], roll=rotation[2]),
        )

    @staticmethod
    def _relative_to_world(ego_transform, rel_pos, rel_rot):
        """
        Apply translation first, then rotation, w.r.t ego frame
        """
        # Convert relative position to CARLA Location
        rel_loc = carla.Location(x=rel_pos[0], y=rel_pos[1], z=rel_pos[2])

        world_loc = ego_transform.location + rel_loc

        world_rot = carla.Rotation(
            pitch=ego_transform.rotation.pitch + rel_rot[0],
            yaw=ego_transform.rotation.yaw + rel_rot[1],
            roll=ego_transform.rotation.roll + rel_rot[2],
        )

        return carla.Transform(world_loc, world_rot)


    def setup_bev_camera(self, width: int = 800, height: int = 600, fov: int = 90) -> Optional[Any]:
        ego_location = self.ego_transform.location
        # center_location = carla.Location(x=self.center.x, y=self.center.y, z=50)
        center_location = carla.Location(x=ego_location.x, y=ego_location.y, z=50)
        print(f"Setting up BEV camera at {center_location} with FOV {fov} and resolution {width}x{height}")
        # =========================
        # SPAWN CAMERA (TOP-DOWN)
        # =========================
        blueprint_library = self.world.get_blueprint_library()
        camera_bp = blueprint_library.find("sensor.camera.rgb")

        camera_bp.set_attribute("image_size_x", str(width))
        camera_bp.set_attribute("image_size_y", str(height))
        camera_bp.set_attribute("fov", str(fov))

        # Top-down rotation (pitch = -90)
        camera_transform = carla.Transform(
            center_location,
            carla.Rotation(pitch=-90, yaw=0, roll=0)
        )

        camera = self.world.spawn_actor(camera_bp, camera_transform)
        self.actors.append(camera)
        self.cameras["bev"] = camera

        return camera


    def setup_camera(
        self,
        camera_type: str = "front",
        width: int = 800,
        height: int = 600,
        fov: int = 90,
        position: List[float] = None,
        rotation: List[float] = None,
    ) -> Optional[Any]:
        """
        Set up a camera attached to the ego vehicle.
        
        Args:
            camera_type: Type identifier ("front", "bev", "rear", etc.).
            width: Image width in pixels.
            height: Image height in pixels.
            fov: Field of view in degrees.
            position: [x, y, z] position relative to ego.
            rotation: [pitch, yaw, roll] rotation.
            
        Returns:
            Camera actor or None on failure.
        """
        if self.ego_vehicle is None:
            print("Ego vehicle must be spawned before cameras")
            return None
        
        try:
            cam_bp = self.blueprint_library.find("sensor.camera.rgb") if camera_type != "depth" else self.blueprint_library.find("sensor.camera.depth")
            cam_bp.set_attribute("image_size_x", str(width))
            cam_bp.set_attribute("image_size_y", str(height))
            cam_bp.set_attribute("fov", str(fov))

            # Fix exposure
            # cam_bp.set_attribute("exposure_mode", "manual")
            # cam_bp.set_attribute("exposure_compensation", "0.0")
            # cam_bp.set_attribute("iso", "100.0")
            # cam_bp.set_attribute("shutter_speed", "200.0")
                        
            # Default positions for common camera types
            # choose the position of the camera based on the type of the ego vehicle 
            extent = self.ego_vehicle.bounding_box.extent


            if camera_type == "front" or camera_type == "depth":
                position = position or [
                    extent.x + 0.3,
                    0,
                    max(1.7, extent.z + 0.3),
                ]
                rotation = rotation or [0, 0, 0]
                # rotation = [0, -90, 0]
            elif camera_type == "bev":
                position = position or [10, 0, 50]
                rotation = rotation or [-90, 0, 0]
            elif camera_type == "rear":
                position = position or [-2.0, 0, 1.5]
                rotation = rotation or [0, 180, 0]
            elif camera_type == "left":
                position = position or [0, -1.5, 1.5]
                rotation = rotation or [0, -90, 0]
            elif camera_type == "right":
                position = position or [0, 1.5, 1.5]
                rotation = rotation or [0, 90, 0]
            else:
                position = position or [0, 0, 2]
                rotation = rotation or [0, 0, 0]
            
            cam_tf = carla.Transform(
                carla.Location(x=position[0], y=position[1], z=position[2]),
                carla.Rotation(pitch=rotation[0], yaw=rotation[1], roll=rotation[2]),
            )
            
            camera = self.world.spawn_actor(cam_bp, cam_tf, attach_to=self.ego_vehicle)
            self.actors.append(camera)
            self.cameras[camera_type] = camera
            print(f"Setup {camera_type} camera at position {position}")
            return camera
        except Exception as e:
            print(f"Failed to setup camera: {e}")
            return None

    def capture_image(
        self,
        camera_type: str = "front",
        output_path: str = "capture.png",
        wait_time: float = 0.5,
    ) -> Optional[str]:
        """
        Capture an image from a camera.
        
        Args:
            camera_type: Which camera to capture from.
            output_path: Path to save the image.
            wait_time: Time to wait for image capture.
            
        Returns:
            Path to saved image or None on failure.
        """
        if camera_type not in self.cameras:
            print(f"Camera '{camera_type}' not found")
            return None
        
        if cv2 is None:
            print("OpenCV not available for image saving")
            return None
        
        camera = self.cameras[camera_type]
        captured_image = [None]
        
        def save_image(image):
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((image.height, image.width, 4))
            array = array[:, :, :3]  # Remove alpha channel
            cv2.imwrite(output_path, array)
            captured_image[0] = output_path
            print(f"Captured image: {output_path}")
        
        camera.listen(save_image)
        self.world.tick()
        time.sleep(wait_time)
        camera.stop()
        
        return captured_image[0]


    def capture_all_cameras(
        self,
        output_dir: str = ".",
        prefix: str = "",
    ) -> Dict[str, str]:
        """
        Capture images from all registered cameras.
        
        Args:
            output_dir: Directory to save images.
            prefix: Prefix for image filenames.
            
        Returns:
            Dictionary mapping camera type to image path.
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        results = {}
        for camera_type in self.cameras:
            filename = f"{prefix}{camera_type}.png" if prefix else f"{camera_type}.png"
            path = os.path.join(output_dir, filename)
            result = self.capture_image(camera_type, path)
            if result:
                results[camera_type] = result
        
        return results

    def depth_to_metric(self, raw_img_array: np.ndarray) -> np.ndarray:
        """
        Convert CARLA's encoded depth (R,G,B uint8) to metric metres.
        CARLA encodes depth as:  d_metres = (R + G*256 + B*256²) / (256³ - 1) * 1000
        Returns float32 array of shape (H, W).
        """
        r = raw_img_array[:, :, 2].astype(np.float32)   # BGRA → R
        g = raw_img_array[:, :, 1].astype(np.float32)
        b = raw_img_array[:, :, 0].astype(np.float32)
        depth_m = (r + g * 256.0 + b * 65536.0) / (16777215.0) * 1000.0
        return depth_m
    
    def build_camera_intrinsics(self, fov_deg, w, h):
        """Pinhole intrinsic matrix K (3x3) matching CARLA's projection."""
        f = w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        return {
            "fx": f, "fy": f,
            "cx": w / 2.0,
            "cy": h / 2.0,
            "width": w,
            "height": h,
            "fov_deg": fov_deg,
        }
    
    def transform_to_dict(self, t: carla.Transform) -> dict:
        return {
            "x":   t.location.x,
            "y":   t.location.y,
            "z":   t.location.z,
            "roll":  t.rotation.roll,
            "pitch": t.rotation.pitch,
            "yaw":   t.rotation.yaw,
        }

    def wait_for_image(self, queue, timeout=10.0):
        """Block until a sensor image arrives."""
        import queue as Q
        try:
            return queue.get(timeout=timeout)
        except Q.Empty:
            raise RuntimeError("Timed out waiting for sensor image.")
        
    def tick(self, count: int = 1) -> None:
        """
        Advance the simulation.
        
        Args:
            count: Number of ticks to advance.
        """
        for _ in range(count):
            self.world.tick()

    def get_ego_transform(self) -> Optional[Any]:
        """Get the current transform of the ego vehicle."""
        if self.ego_vehicle:
            return self.ego_vehicle.get_transform()
        return None

    def cleanup(self) -> None:
        """Clean up all spawned actors and restore settings."""
        print("Cleaning up CARLA actors...")
        
        # Stop all cameras
        for camera in self.cameras.values():
            try:
                camera.stop()
            except Exception:
                pass
        
        # Destroy all actors
        for actor in self.actors:
            try:
                actor.destroy()
            except Exception:
                pass
        
        self.actors = []
        self.agents = []
        self.agent_metadata = []
        self.cameras = {}
        self.ego_vehicle = None
        
        # Restore original settings
        if self._original_settings and self.world:
            try:
                self.world.apply_settings(self._original_settings)
            except Exception:
                pass

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.cleanup()


    def get_lane_boundary(self, wp, side='left'):
        half_width = wp.lane_width / 2.0
        yaw_rad = math.radians(wp.transform.rotation.yaw)

        if side == 'left':
            dx = -math.sin(yaw_rad) * half_width
            dy =  math.cos(yaw_rad) * half_width
        else:
            dx =  math.sin(yaw_rad) * half_width
            dy = -math.cos(yaw_rad) * half_width

        loc = wp.transform.location
        return carla.Location(x=loc.x + dx, y=loc.y + dy, z=loc.z)


    def draw_lane_markings(self, world, life_time=30.0):
        carla_map = world.get_map()
        waypoints = carla_map.generate_waypoints(0.5)

        prev_left  = {}
        prev_right = {}

        # Sort by road_id first, then lane_id, then s — so we walk each lane
        # continuously without jumping between roads
        waypoints_sorted = sorted(
            waypoints,
            key=lambda w: (w.road_id, w.lane_id, w.s)
        )

        for wp in waypoints_sorted:
            # ── Key fix: include road_id and section_id so the same lane_id
            #    on different roads never shares state ──────────────────────
            key = (wp.road_id, wp.section_id, wp.lane_id)
            # print(key)
            # print(wp.transform)

            # Skip non-drivable lanes (medians, sidewalks, etc.)
            if wp.lane_type not in (
                carla.LaneType.Driving,
                carla.LaneType.Parking,
                carla.LaneType.Bidirectional,
            ):
                prev_left.pop(key, None)
                prev_right.pop(key, None)
                continue

            left_pt  = self.get_lane_boundary(wp, 'left')
            right_pt = self.get_lane_boundary(wp, 'right')
            left_pt.z  += 0.05
            right_pt.z += 0.05

            if key in prev_left:
                # Guard against large jumps caused by s wrapping at junctions
                gap = prev_left[key].distance(left_pt)
                if gap < 2.0:                          # tune threshold to step size
                    # Choose marking colour by lane marking type
                    marking = wp.left_lane_marking.type
                    color = self._marking_color(marking)

                    world.debug.draw_line(
                        prev_left[key], left_pt,
                        thickness=0.10,
                        color=color,
                        life_time=life_time,
                    )
                    world.debug.draw_line(
                        prev_right[key], right_pt,
                        thickness=0.10,
                        color=self._marking_color(wp.right_lane_marking.type),
                        life_time=life_time,
                    )

            prev_left[key]  = left_pt
            prev_right[key] = right_pt
        # exit(0)

    def _marking_color(self, marking_type):
        """Map OpenDRIVE lane marking types to CARLA debug colors."""
        yellow = carla.Color(255, 220, 0)
        white  = carla.Color(255, 255, 255)
        none   = carla.Color(80,  80,  80)   # draw faintly so gaps are visible

        return {
            carla.LaneMarkingType.Solid          : white,
            carla.LaneMarkingType.SolidSolid     : yellow,
            carla.LaneMarkingType.SolidBroken    : yellow,
            carla.LaneMarkingType.BrokenSolid    : yellow,
            carla.LaneMarkingType.Broken         : white,
            carla.LaneMarkingType.BrokenBroken   : white,
            carla.LaneMarkingType.BottsDots      : white,
            carla.LaneMarkingType.Grass          : carla.Color(0, 180, 0),
            carla.LaneMarkingType.Curb           : carla.Color(180, 100, 40),
            carla.LaneMarkingType.NONE           : none,
            carla.LaneMarkingType.Other          : none,
        }.get(marking_type, white)


    def spawn_random_vehicles(
        self,
        num_vehicles=20,
        min_distance=8.0,
        seed=None
    ):
        """
        Spawn vehicles randomly on valid driving lanes with proper orientation
        and no overlap.

        Args:
            world: carla.World
            num_vehicles: number of vehicles to spawn
            min_distance: minimum distance between vehicles
            seed: random seed
        """

        if seed is not None:
            random.seed(seed)

        blueprint_library = self.world.get_blueprint_library()
        vehicle_blueprints = blueprint_library.filter("vehicle.*")

        carla_map = self.world.get_map()

        # Generate dense waypoints (2m spacing)
        waypoints = carla_map.generate_waypoints(distance=2.0)

        # Keep only driving lanes
        waypoints = [wp for wp in waypoints if wp.lane_type == carla.LaneType.Driving]

        random.shuffle(waypoints)

        spawned_vehicles = []
        used_locations = []

        for wp in waypoints:
            if len(spawned_vehicles) >= num_vehicles:
                break

            spawn_transform = wp.transform

            # --- Distance check (extra safety) ---
            too_close = False
            for loc in used_locations:
                if spawn_transform.location.distance(loc) < min_distance:
                    too_close = True
                    break

            if too_close:
                continue

            # --- Random vehicle blueprint ---
            blueprint = random.choice(vehicle_blueprints)

            # Optional: random color
            if blueprint.has_attribute("color"):
                color = random.choice(blueprint.get_attribute("color").recommended_values)
                blueprint.set_attribute("color", color)

            # --- Try spawning (handles collision automatically) ---
            vehicle = self.world.try_spawn_actor(blueprint, spawn_transform)

            if vehicle is not None:
                vehicle.enable_constant_velocity(carla.Vector3D(10, 0, 0))
                spawned_vehicles.append(vehicle)
                used_locations.append(spawn_transform.location)

        print(f"Spawned {len(spawned_vehicles)} vehicles (requested {num_vehicles})")
        return spawned_vehicles
    

    def get_all_dynamic_blueprints(self):
        world = self.world
        blueprint_library = world.get_blueprint_library()

        vehicles = []
        walkers = []
        bicycles = []
        other_dynamics = []

        for bp in blueprint_library:
            bp_id = bp.id.lower()

            # VEHICLES
            if "vehicle.bicycle" in bp_id or "bike" in bp_id:
                bicycles.append(bp)
            
            elif "vehicle" in bp_id:
                vehicles.append(bp)

            # WALKERS / PEDESTRIANS
            elif "walker.pedestrian" in bp_id:
                walkers.append(bp)

            else:
                other_dynamics.append(bp)

        return {
            "vehicles": vehicles,
            "walkers": walkers,
            "bicycles": bicycles,
            "other": other_dynamics
        }

    def _interpolate_locations(self, locs, max_step: float = 1.0):
        """Densify a list of carla.Location so consecutive points are <= max_step apart."""
        if not locs:
            return []
        out = [locs[0]]
        for curr in locs[1:]:
            prev = out[-1]
            dist = ((curr.x - prev.x) ** 2 + (curr.y - prev.y) ** 2 +
                    (curr.z - prev.z) ** 2) ** 0.5
            if dist > max_step:
                steps = int(dist // max_step)
                for s in range(1, steps + 1):
                    ratio = s / (steps + 1)
                    out.append(carla.Location(
                        x=prev.x + ratio * (curr.x - prev.x),
                        y=prev.y + ratio * (curr.y - prev.y),
                        z=prev.z + ratio * (curr.z - prev.z),
                    ))
            out.append(curr)
        return out

    @staticmethod
    def _drop_points_behind(vehicle, locs, lookahead: int = 60):
        """Start the plan at the point closest to where the actor actually is.

        A plan whose first points lie behind the spawned vehicle makes the local
        planner steer back to reach them; in a generated map that U-turn leaves
        the road and the car falls through the world. Only the opening stretch
        is searched, so a looping path is not cut short.
        """
        if not locs or vehicle is None:
            return locs
        p = vehicle.get_transform().location
        # In synchronous mode an actor spawned this tick reports the world origin until world.tick()
        # runs, and set_agent_trajectory is called straight after spawn_agent. Measuring from (0,0,0)
        # picked an arbitrary plan point and cut ~55 m off the start of every freshly spawned vehicle's
        # plan, leaving it to U-turn toward a point it was never near. Actors are spawned on the first
        # point of their own plan, so for an un-ticked actor there is nothing to drop.
        if abs(p.x) < 1e-3 and abs(p.y) < 1e-3 and abs(p.z) < 1e-3:
            return locs
        window = locs[:lookahead]
        k = min(range(len(window)), key=lambda i: (window[i].x - p.x) ** 2 + (window[i].y - p.y) ** 2)
        if k > 0:
            print(f"[trajectory] dropped {k} plan point(s) behind the spawned actor")
        return locs[k:]

    def _interpolate_waypoint_plan(self, plan, max_step: float = 1.0):
        """Densify a ``(waypoint, road_option)`` plan into a list of
        ``carla.Location``, re-projecting interpolated points onto the nearest
        driving lane so the route stays on-road.

        Straight-line interpolation between two sparse waypoints can cut across
        a curve and leave the drivable surface; projecting each intermediate
        point back to a driving-lane waypoint keeps the vehicle on the road.
        The location-based ``LocalPlanner`` consumes bare Locations, so that is
        what we return.
        """
        carla_map = self.world.get_map()

        def wp_of(item):
            return item[0] if isinstance(item, (tuple, list)) else item

        out = []
        prev_wp = wp_of(plan[0])
        out.append(prev_wp.transform.location)
        for item in plan[1:]:
            cur_wp = wp_of(item)
            a = prev_wp.transform.location
            b = cur_wp.transform.location
            dist = ((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2) ** 0.5
            if dist > max_step:
                steps = int(dist // max_step)
                for s in range(1, steps + 1):
                    ratio = s / (steps + 1)
                    loc = carla.Location(
                        x=a.x + ratio * (b.x - a.x),
                        y=a.y + ratio * (b.y - a.y),
                        z=a.z + ratio * (b.z - a.z),
                    )
                    pwp = carla_map.get_waypoint(
                        loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                    if pwp is not None:
                        out.append(pwp.transform.location)
            out.append(cur_wp.transform.location)
            prev_wp = cur_wp
        print(f"Interpolated waypoint plan from {len(plan)} to {len(out)} points")
        return out

    def interpolate_traj(self, traj: List[carla.Location], max_step: float = 1.0):
        """Interpolate a trajectory to ensure no consecutive locations are more than max_step apart.

        Retained for backward compatibility with callers passing a bare list of
        ``carla.Location``. Trajectory plans of ``(waypoint, road_option)`` tuples
        should go through :meth:`set_agent_trajectory` instead.
        """
        if not traj:
            return
        interpolated = self._interpolate_locations(list(traj), max_step=max_step)
        print(f"Interpolated trajectory from {len(traj)} to {len(interpolated)} points")
        traj.clear()
        traj.extend(interpolated)
        return traj
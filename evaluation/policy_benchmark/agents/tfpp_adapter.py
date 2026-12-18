"""TransFuser++ (carla_garage `team_code/sensor_agent.py`, all_towns pretrained checkpoint) behind the
EvalAgent interface -- a pure sensor agent: camera + LiDAR + GNSS + IMU + speedometer all come from the
harness's sensor rig, so `--background` compositing is what the policy actually sees.

In-process: the harness env is the env TF++ runs in, and run_episode.py already puts
carla_garage's team_code / leaderboard / scenario_runner on PYTHONPATH (bench_env.harness_pythonpath).

Two things that need care on our generated maps:
  * GPS reference. TF++'s _init() *estimates* (lat_ref, lon_ref) with fsolve from the first route point.
    Our maps have geo reference (0, 0); we skip the guess and set the map's own reference from
    route['geo_reference'] before the route planner is built, so GPS -> metres is exact.
  * Sensor data. We never spawn our own sensors; run_step() forwards the
    harness's `data` dict, which is already in leaderboard `input_data` format and frame-synchronised.
"""
import os
import sys

from agent_base import EvalAgent

import bench_env as BE

CARLA_GARAGE = BE.CARLA_GARAGE
# carla_garage's released pretrained_models/all_towns: config.json + model_*.pth
MODEL_DIR = BE.TFPP_MODEL_DIR


def _no_pretrained_timm():
    """timm's `pretrained=True` would hit the network for the regnety backbones; the checkpoint is loaded
    strict=True and fully replaces them, so pretrained=False gives identical weights offline."""
    import timm
    if getattr(timm, "_tfpp_no_pretrained", False):
        return
    orig = timm.create_model

    def create(*a, **k):
        k["pretrained"] = False
        return orig(*a, **k)

    timm.create_model = create
    timm._tfpp_no_pretrained = True


class TfppAgent(EvalAgent):
    name = "tfpp"

    def setup(self, cfg):
        # consumed by SensorAgent.setup / config.py, must be set before the import
        os.environ.setdefault("IS_BENCH2DRIVE", "False")
        os.environ.setdefault("DIRECT", "1")            # direct controller, no privileged planner
        os.environ.setdefault("DEBUG_CHALLENGE", "0")
        os.environ.setdefault("SLOWER", "0")
        os.environ.setdefault("STOP_CONTROL", "1")
        os.environ.setdefault("COMPILE", "0")
        os.environ.setdefault("UNCERTAINTY_WEIGHT", "1")
        os.environ.setdefault("TUNED_AIM_DISTANCE", "0")
        os.environ.setdefault("STOP_AFTER_METER", "-1")
        os.environ.pop("SAVE_PATH", None)               # no privileged logging / map access
        for p in (os.path.join(CARLA_GARAGE, "team_code"), os.path.join(CARLA_GARAGE, "leaderboard")):
            if p not in sys.path:
                sys.path.append(p)
        _no_pretrained_timm()

        import torch
        from sensor_agent import SensorAgent
        self.agent = SensorAgent("127.0.0.1", 0, debug=False)
        orig_load = torch.load

        def safe_load(*a, **k):
            k.setdefault("weights_only", True)
            return orig_load(*a, **k)

        torch.load = safe_load
        try:
            self.agent.setup(cfg.get("tfpp_model_dir") or MODEL_DIR)
        finally:
            torch.load = orig_load
        self.model_dir = cfg.get("tfpp_model_dir") or MODEL_DIR
        self._rgb = None
        self._t0 = None

    def sensors(self):
        # straight from the agent, which reads camera_pos/camera_width/height/fov and lidar_pos/lidar_rot
        # out of the checkpoint's own config.json -> the rig can never drift from the weights
        return [dict(s) for s in self.agent.sensors()]

    def set_route(self, route):
        import carla
        from agents.navigation.local_planner import RoadOption
        from nav_planner import RoutePlanner

        world_plan, gps_plan = [], []
        for (x, y, z, yaw, cmd), (lat, lon, alt, _c) in zip(route["world"], route["gps"]):
            world_plan.append((carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw)),
                               RoadOption(int(cmd))))
            gps_plan.append(({"lat": lat, "lon": lon, "z": alt}, RoadOption(int(cmd))))
        # leaderboard-identical downsampling of the dense route happens inside set_global_plan
        self.agent.set_global_plan(gps_plan, world_plan)

        # TF++'s _init() runs on its first run_step (it also primes self.control and lidar_last, so we must
        # not skip it). It *estimates* (lat_ref, lon_ref) with fsolve; we overwrite that with the map's real
        # geo reference and rebuild the route planner, so GPS -> metres is exact on our (0, 0) maps.
        lat_ref, lon_ref = route.get("geo_reference", (0.0, 0.0))
        lat_ref, lon_ref = float(lat_ref), float(lon_ref)
        agent, orig_init = self.agent, self.agent._init

        def _init_with_true_georef():
            orig_init()
            agent.lat_ref, agent.lon_ref = lat_ref, lon_ref
            rp = RoutePlanner(agent.config.route_planner_min_distance, agent.config.route_planner_max_distance,
                              lat_ref, lon_ref)
            rp.set_route(agent._global_plan, True)
            agent._route_planner = rp

        self.agent._init = _init_with_true_georef

    def run_step(self, data, t):
        # the harness already delivers exactly the leaderboard input_data this agent expects, all from the
        # current frame (rig.collect drains each queue up to `frame`), and composited when --background
        if self._t0 is None:
            self._t0 = t
        input_data = {k: v for k, v in data.items() if not k.startswith("_")}
        img = input_data["rgb_front"][1]
        self._rgb = img[:, :, :3][:, :, ::-1].copy()
        c = self.agent.run_step(input_data, t)
        self.debug = {"steer": round(float(c.steer), 4), "throttle": round(float(c.throttle), 4),
                      "brake": round(float(c.brake), 4), "step": int(self.agent.step)}
        return {"steer": float(c.steer), "throttle": float(c.throttle), "brake": float(c.brake)}

    def render(self):
        return self._rgb

    def destroy(self):
        try:
            self.agent.destroy()
        except Exception:
            pass

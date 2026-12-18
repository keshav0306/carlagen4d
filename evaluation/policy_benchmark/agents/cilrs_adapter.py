"""CILRS (Roach's IL student, L_K+L_V+L_F(c), LeaderBoard, ckpt_24) behind the EvalAgent interface.
In-process: uses carla_gym's own camera/GNSS/route ObsManagers so the inputs are exactly what it was trained on."""
import os
import yaml
from agent_base import EvalAgent
from _roach_common import import_roach, ParentActorShim, torch_load_unsafe

import bench_env as BE

CKPT = BE.CILRS_CKPT          # L_K+L_V+L_F(c), LeaderBoard, W&B run iccv21-roach/trained-models/21trg553
CONFIG = BE.CILRS_CONFIG


class CilrsEvalAgent(EvalAgent):
    name = "cilrs"
    in_process_only = True

    def setup(self, cfg):
        c = cfg["carla"]
        self.world, self.ego, self.rep = c["world"], c["ego"], c["replay"]
        import_roach(cfg["roach_repo"])
        from agents.cilrs.cilrs_agent import CilrsAgent
        from agents.cilrs.models.cilrs_model import CoILICRA
        from carla_gym.core.obs_manager.birdview import chauffeurnet
        from carla_gym.core.obs_manager.actor_state import speed as om_speed
        from carla_gym.core.obs_manager.navigation import gnss as om_gnss, waypoint_plan as om_plan
        from carla_gym.core.task_actor.common.criteria.run_stop_sign import RunStopSign
        from carla_gym.utils.traffic_light import TrafficLightHandler
        TrafficLightHandler.reset(self.world)
        with open(CONFIG) as f:
            ccfg = yaml.safe_load(f)
        ccfg["wb_run_path"] = None; ccfg["rl_run_path"] = None; ccfg["ckpt"] = None
        ccfg["policy"]["kwargs"]["resnet_pretrain"] = False           # trained weights replace the backbone anyway
        local = os.path.join(cfg["out"], "config_cilrs_local.yaml")
        with open(local, "w") as f:
            yaml.safe_dump(ccfg, f)
        co = ccfg["obs_configs"]
        self.cam_cfg = co["central_rgb"]
        self.shim = ParentActorShim(self.ego, self.rep, self.world, RunStopSign)
        # the camera comes from the harness's sensor rig (so --background can composite it); everything else
        # stays on carla_gym's own managers, which read the world directly
        self.oms = {"gnss": om_gnss.ObsManager(co["gnss"]),
                    "speed": om_speed.ObsManager(co["speed"]), "birdview": chauffeurnet.ObsManager(co["birdview"]),
                    "route_plan": om_plan.ObsManager({"module": "navigation.waypoint_plan", "steps": 20})}
        for om in self.oms.values():
            om.attach_ego_vehicle(self.shim)
        with torch_load_unsafe():
            self.agent = CilrsAgent(path_to_conf_file=local)
            self.agent._policy = CoILICRA.load(CKPT).eval()
        self._step, self._rgb = 0, None

    def sensors(self):
        c = self.cam_cfg
        return [{"type": "sensor.camera.rgb", "id": "central_rgb", "x": c["location"][0], "y": c["location"][1],
                 "z": c["location"][2], "roll": c["rotation"][0], "pitch": c["rotation"][1], "yaw": c["rotation"][2],
                 "width": c["width"], "height": c["height"], "fov": c["fov"]}]

    def run_step(self, data, t):
        self._step += 1
        self.shim.criteria_stop.tick(self.ego, {"step": self._step, "relative_simulation_time": t})
        # carla_gym's camera/GNSS/IMU managers expect exactly one queued reading, from the current frame. Setup and
        # the harness tick the world before the first step, and readings arrive asynchronously, so for each queue
        # pull readings until the current frame's arrives, drop older ones, and leave just that one.
        frame = self.world.get_snapshot().frame
        for om in self.oms.values():
            for qn in ("_image_queue", "_gnss_queue", "_imu_queue"):
                q = getattr(om, qn, None)
                if q is None:
                    continue
                item = q.get(True, 10.0)
                while item[0] < frame:
                    item = q.get(True, 10.0)
                while not q.empty():
                    q.get_nowait()
                q.put(item)
        obs = {k: om.get_observation() for k, om in self.oms.items()}
        f_, bgra_ = data["central_rgb"]                        # rig camera (composited when --background)
        obs["central_rgb"] = {"frame": f_, "data": bgra_[:, :, :3][:, :, ::-1].copy()}   # BGRA -> RGB
        self._rgb = obs["central_rgb"]["data"]
        c = self.agent.run_step(obs, t)
        return {"steer": c.steer, "throttle": c.throttle, "brake": c.brake}

    def render(self):
        return self._rgb

    def destroy(self):
        for om in getattr(self, "oms", {}).values():
            try:
                om.clean()
            except Exception:
                pass

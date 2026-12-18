"""Roach (RL expert on a ground-truth BEV raster) behind the EvalAgent interface. In-process only: its BEV is
drawn from the live CARLA world by carla_gym's chauffeurnet ObsManager."""
import os
import yaml
from agent_base import EvalAgent
from _roach_common import import_roach, ParentActorShim, torch_load_unsafe

import bench_env as BE

CKPT = BE.ROACH_CKPT          # Roach RL expert, W&B run iccv21-roach/trained-models/1929isj0
CONFIG = BE.ROACH_CONFIG


class RoachAgent(EvalAgent):
    name = "roach"
    in_process_only = True

    def setup(self, cfg):
        c = cfg["carla"]
        self.world, self.ego, self.rep = c["world"], c["ego"], c["replay"]
        import_roach(cfg["roach_repo"])
        from agents.rl_birdview.rl_birdview_agent import RlBirdviewAgent
        from agents.rl_birdview.models.ppo_policy import PpoPolicy
        from carla_gym.core.obs_manager.birdview import chauffeurnet
        from carla_gym.core.obs_manager.actor_state import speed as om_speed, control as om_control, velocity as om_velocity
        from carla_gym.core.task_actor.common.criteria.run_stop_sign import RunStopSign
        from carla_gym.utils.traffic_light import TrafficLightHandler
        TrafficLightHandler.reset(self.world)
        with open(CONFIG) as f:
            acfg = yaml.safe_load(f)
        acfg["wb_run_path"] = None
        local = os.path.join(cfg["out"], "config_roach_local.yaml")
        with open(local, "w") as f:
            yaml.safe_dump(acfg, f)
        oc = acfg["obs_configs"]
        self.shim = ParentActorShim(self.ego, self.rep, self.world, RunStopSign)
        self.oms = {"birdview": chauffeurnet.ObsManager(oc["birdview"]), "speed": om_speed.ObsManager(oc["speed"]),
                    "control": om_control.ObsManager(oc["control"]), "velocity": om_velocity.ObsManager(oc["velocity"])}
        for om in self.oms.values():
            om.attach_ego_vehicle(self.shim)
        with torch_load_unsafe():
            self.agent = RlBirdviewAgent(path_to_conf_file=local)
            self.agent._policy, _ = PpoPolicy.load(CKPT)
        self.agent._policy = self.agent._policy.eval()
        self._step, self._last = 0, None

    def sensors(self):
        return []                                    # reads the world directly (privileged BEV)

    def run_step(self, data, t):
        self._step += 1
        self.shim.criteria_stop.tick(self.ego, {"step": self._step, "relative_simulation_time": t})
        obs = {k: om.get_observation() for k, om in self.oms.items()}
        self._last = obs["birdview"]["rendered"]
        c = self.agent.run_step(obs, t)
        return {"steer": c.steer, "throttle": c.throttle, "brake": c.brake}

    def render(self):
        return self._last

    def destroy(self):
        for om in getattr(self, "oms", {}).values():
            try:
                om.clean()
            except Exception:
                pass

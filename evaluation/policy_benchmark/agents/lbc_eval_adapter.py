"""LBC image agent (2020 CARLA challenge student, epoch=24) behind the EvalAgent interface -- a pure sensor agent:
its 3 cameras come from the harness's sensor rig; position/heading from data['_ego'] (see lbc_agent.py for why)."""
import numpy as np
from agent_base import EvalAgent


class LbcEvalAgent(EvalAgent):
    name = "lbc"

    def setup(self, cfg):
        import lbc_agent as L
        self.L = L
        self.agent = L.LbcAgent()
        self._rgb = None

    def sensors(self):
        out = []
        for sid, c in self.L.CAMERAS.items():
            x, y, z = c["location"]; roll, pitch, yaw = c["rotation"]
            out.append({"type": "sensor.camera.rgb", "id": sid, "x": x, "y": y, "z": z, "roll": roll, "pitch": pitch,
                        "yaw": yaw, "width": c["width"], "height": c["height"], "fov": c["fov"]})
        out.append({"type": "sensor.speedometer", "id": "speed"})
        return out

    def set_route(self, route):
        from team_code.planner import RoutePlanner

        class _Opt:                               # RoutePlanner reads .value of the command
            def __init__(self, v):
                self.value = v
        self.agent.planner = RoutePlanner(7.5, 25.0, 257)
        self.agent.planner.route.clear()
        for x, y, z, yaw, cmd in route["world_ds"]:
            self.agent.planner.route.append((self.L.world_to_ne(x, y), _Opt(cmd)))

    def run_step(self, data, t):
        rgb = {k: data[k][1][:, :, :3][:, :, ::-1].copy() for k in ("rgb", "rgb_left", "rgb_right")}   # BGRA -> RGB
        ego = data["_ego"][1]
        steer, throttle, brake = self.agent.run_step(rgb["rgb"], rgb["rgb_left"], rgb["rgb_right"],
                                                     float(data["speed"][1]["speed"]), ego["yaw"], ego["x"], ego["y"])
        self.debug = self.agent.debug
        self._rgb = np.hstack([rgb["rgb_left"], rgb["rgb"], rgb["rgb_right"]])
        return {"steer": steer, "throttle": throttle, "brake": brake}

    def render(self):
        return self._rgb

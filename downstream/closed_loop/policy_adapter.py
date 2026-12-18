"""Closed-loop wrapper for the data-mixing driving policy (downstream/policy/model.py PolicyNet, ResNet-34,
256x512 front RGB + speed + target point + command -> waypoints at 1/2/3 s in the ego frame), as an agent of
the policy benchmark harness (evaluation/policy_benchmark/harness, agent_base.EvalAgent).

Inputs reproduce the training data exactly (carla_garage autopilot data, downstream/policy/dataset.py):
  * camera: carla_garage config rig, x=-1.5 y=0 z=2.0, 1024x512, fov 110, resized to 512x256, ImageNet norm
  * speed: |velocity| m/s / 10
  * target point: garage RoutePlanner(7.5, 50) over the leaderboard-downsampled (200) world route, the
    route point command_route[1] expressed in the ego frame via inverse_conversion_2d(tp - pos, yaw)
    (carla_garage autopilot.py), / 50
  * command: RoadOption value of that route point, (cmd-1) clipped to 0..5 (as in dataset.py)
Control: waypoints -> PID, carla_garage/TF++ style (lateral PID on the aim-point angle, longitudinal PID
on the speed implied by the first waypoint).

Environment:
  MIXPOLICY_CKPT=<run>/final_model.pt   checkpoint to drive (or cfg["ckpt"])
  MIXPOLICY_UNSTICK=1                   optional uniform unstick rule (off by default): after 5 s at standstill,
                                        throttle 0.4 for 1 s while the policy keeps steering
"""
import math, os, sys
import numpy as np
from agent_base import EvalAgent
import bench_env as BE

GARAGE = BE.CARLA_GARAGE
POLICY_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "policy")


class PID:
    def __init__(self, kp, ki, kd, n=20):
        self.kp, self.ki, self.kd, self.n, self.w = kp, ki, kd, n, []

    def step(self, e):
        self.w.append(e); self.w = self.w[-self.n:]
        i = float(np.mean(self.w)); d = (self.w[-1] - self.w[-2]) if len(self.w) > 1 else 0.0
        return self.kp * e + self.ki * i + self.kd * d


class MixPolicyAgent(EvalAgent):
    name = "mixpolicy"

    def setup(self, cfg):
        for p in (os.path.join(GARAGE, "team_code"), os.path.join(GARAGE, "leaderboard")):
            if p not in sys.path:
                sys.path.append(p)
        import torch, importlib.util
        # load by file path: another 'model' module (carla_garage team_code) is already on sys.path
        spec = importlib.util.spec_from_file_location("mix_policy_model", os.path.join(POLICY_DIR, "model.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        PolicyNet = mod.PolicyNet
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        ck = cfg.get("ckpt") or os.environ["MIXPOLICY_CKPT"]
        self.net = PolicyNet(pretrained_backbone=False, backbone_name="resnet34")
        sd = torch.load(ck, map_location="cpu")
        sd = sd.get("model", sd.get("state_dict", sd)) if isinstance(sd, dict) else sd
        self.net.load_state_dict(sd, strict=True)
        self.net.eval().to(self.dev)
        self.ckpt = ck
        self.turn = PID(1.25, 0.75, 0.3, 20)     # TF++ (carla_garage) lateral gains
        self.speed = PID(5.0, 0.5, 1.0, 20)      # TF++ longitudinal gains
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        self._rgb = None
        self.debug = {}
        # Optional uniform unstick rule (off by default): stopped (< 0.1 m/s) for CREEP_AFTER s -> creep
        # throttle 0.4 for CREEP_FOR s, policy keeps steering. Same idea as TF++'s stuck detector, with timings
        # short enough to act before the 30 s blocked cutoff.
        self.creep = os.environ.get("MIXPOLICY_UNSTICK", "0") == "1"
        self.CREEP_AFTER, self.CREEP_FOR, self.DT = 5.0, 1.0, 0.05
        self._stopped_s, self._creep_left = 0.0, 0.0

    def sensors(self):
        return [
            {"type": "sensor.camera.rgb", "id": "rgb_front", "x": -1.5, "y": 0.0, "z": 2.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "width": 1024, "height": 512, "fov": 110},
            {"type": "sensor.speedometer", "id": "speed"},
        ]

    def set_route(self, route):
        from nav_planner import RoutePlanner
        from leaderboard.utils.route_manipulation import downsample_route
        import carla
        plan = [(carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw)), int(cmd))
                for (x, y, z, yaw, cmd) in route["world"]]
        ids = downsample_route(plan, 200)
        self.planner = RoutePlanner(7.5, 50.0)
        self.planner.set_route([plan[i] for i in ids])

    def run_step(self, data, t):
        import cv2
        torch = self.torch
        ego = data["_ego"][1]                       # position/heading only (GPS-reference safe), as allowed
        pos = np.array([ego["x"], ego["y"], ego.get("z", 0.0)])
        yaw = math.radians(ego["yaw"])
        spd = float(data["speed"][1]["speed"])
        route = self.planner.run_step(pos)
        tp_w, cmd = route[1] if len(route) > 1 else route[0]
        c, s = math.cos(yaw), math.sin(yaw)
        d = np.asarray(tp_w[:2]) - pos[:2]
        tp = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]], np.float32)   # R(yaw)^T (tp - pos)
        cmd_i = max(0, min(5, int(getattr(cmd, "value", cmd)) - 1))

        bgra = data["rgb_front"][1]
        rgb = bgra[:, :, :3][:, :, ::-1]
        self._rgb = rgb.copy()
        img = cv2.resize(rgb, (512, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        img = ((img - self.mean) / self.std).transpose(2, 0, 1)
        with torch.no_grad():
            wp = self.net(torch.from_numpy(img)[None].to(self.dev),
                          torch.tensor([spd / 10.0], dtype=torch.float32, device=self.dev),
                          torch.from_numpy(tp / 50.0)[None].to(self.dev),
                          torch.tensor([cmd_i], device=self.dev))[0].cpu().numpy()   # (3,2) at 1/2/3 s

        # longitudinal: speed the policy plans over the next second
        desired = float(np.linalg.norm(wp[0]))
        brake = desired < 0.4 or (spd / max(desired, 1e-3)) > 1.1
        delta = float(np.clip(desired - spd, 0.0, 0.25))
        throttle = float(np.clip(self.speed.step(delta), 0.0, 0.75))
        throttle = 0.0 if brake else throttle
        # lateral: aim at the first waypoint, or the 2 s one when the first is closer than 4 m
        aim = wp[0] if np.linalg.norm(wp[0]) >= 4.0 else wp[1]
        angle = math.degrees(math.atan2(aim[1], aim[0])) / 90.0
        steer = steer_raw = float(np.clip(self.turn.step(angle), -1.0, 1.0))
        if desired < 0.4:
            steer = 0.0
        creeping = False
        if self.creep:
            self._stopped_s = self._stopped_s + self.DT if spd < 0.1 else 0.0
            if self._creep_left <= 0.0 and self._stopped_s >= self.CREEP_AFTER:
                self._creep_left, self._stopped_s = self.CREEP_FOR, 0.0
            if self._creep_left > 0.0:
                self._creep_left -= self.DT
                creeping, brake, throttle = True, False, 0.4
                steer = steer_raw
        self.debug = dict(creep=creeping, wp=np.round(wp, 2).tolist(), tp=np.round(tp, 1).tolist(), cmd=cmd_i,
                          speed=round(spd, 2), desired=round(desired, 2), steer=round(steer, 3),
                          throttle=round(throttle, 3), brake=bool(brake))
        return {"steer": steer, "throttle": throttle, "brake": 1.0 if brake else 0.0}

    def render(self):
        return self._rgb

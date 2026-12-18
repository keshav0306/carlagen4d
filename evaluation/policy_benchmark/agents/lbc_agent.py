"""LBC image agent (bradyz/2020_CARLA_challenge, student checkpoint epoch=24) for the policy-benchmark harness.

Reproduces team_code/image_agent.py ImageAgent.run_step exactly, with two substitutions:
  * the model is rebuilt from plain nn.Modules (SegmentationModel, RawController, ToHeatmap, Converter) and
    the checkpoint's state_dict, because the pl-0.7-era ImageModel.load_from_checkpoint does not load under
    current pytorch_lightning (and training-only imports are not needed);
  * position/route use a local metric (north, east) frame built from WORLD coordinates, (north, east) =
    (-y, +x). RoutePlanner's gps=True path projects lat/lon with a hard-coded 49N/8E reference (stock towns);
    on our maps (geoReference 0/0) that distorts the east-west scale. On stock towns the two frames coincide,
    so the network sees the same target geometry it was trained with.
Cameras: rgb (x1.3,z1.3), rgb_left (x1.2,y-0.25,yaw-45), rgb_right (x1.2,y0.25,yaw45), 256x144, fov 90.
"""
import math, os, sys
import numpy as np
import torch
import torchvision

import bench_env as BE

LBC = BE.LBC_REPO
for p in (os.path.join(LBC, 'leaderboard'), LBC):
    if p not in sys.path:
        sys.path.insert(0, p)

from carla_project.src.models import SegmentationModel, RawController
from carla_project.src.utils.heatmap import ToHeatmap
from carla_project.src.converter import Converter
from team_code.planner import RoutePlanner
from team_code.pid_controller import PIDController

CKPT = BE.LBC_CKPT
CAMERAS = {
    'rgb':       {'module': 'camera.rgb', 'width': 256, 'height': 144, 'fov': 90, 'location': [1.3, 0.0, 1.3],   'rotation': [0.0, 0.0, 0.0]},
    'rgb_left':  {'module': 'camera.rgb', 'width': 256, 'height': 144, 'fov': 90, 'location': [1.2, -0.25, 1.3], 'rotation': [0.0, 0.0, -45.0]},
    'rgb_right': {'module': 'camera.rgb', 'width': 256, 'height': 144, 'fov': 90, 'location': [1.2, 0.25, 1.3],  'rotation': [0.0, 0.0, 45.0]},
}


def world_to_ne(x, y):
    return np.array([-y, x], dtype=np.float64)


class LbcAgent:
    def __init__(self, ckpt=CKPT, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        ck = torch.load(ckpt, map_location='cpu', weights_only=False)
        hp = ck['hparams']
        get = (lambda k, d=None: getattr(hp, k, d)) if not isinstance(hp, dict) else (lambda k, d=None: hp.get(k, d))
        self.net = SegmentationModel(10, 4, hack=get('hack'), temperature=get('temperature'))
        self.controller = RawController(4)
        self.to_heatmap = ToHeatmap(get('heatmap_radius'))
        self.converter = Converter()
        sd = ck['state_dict']
        mn, un = self.net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith('net.')}, strict=True)
        self.controller.load_state_dict({k[11:]: v for k, v in sd.items() if k.startswith('controller.')}, strict=True)
        for m in (self.net, self.controller, self.to_heatmap, self.converter):
            m.to(self.device).eval()
        self._turn = PIDController(K_P=1.25, K_I=0.75, K_D=0.3, n=40)
        self._speed = PIDController(K_P=5.0, K_I=0.5, K_D=1.0, n=40)
        self.planner = None

    def set_route(self, route):
        """route: list of (carla.Waypoint | carla.Transform, RoadOption), dense; downsampled like the leaderboard."""
        from carla_gym.core.task_actor.common.navigation.route_manipulation import downsample_route
        ids = downsample_route(route, 50)
        plan = []
        for i in ids:
            w, opt = route[i]
            loc = w.transform.location if hasattr(w, 'transform') else w.location
            plan.append((world_to_ne(loc.x, loc.y), opt))
        self.planner = RoutePlanner(7.5, 25.0, 257)
        self.planner.route.clear()
        for pos, cmd in plan:
            self.planner.route.append((pos, cmd))

    @torch.no_grad()
    def run_step(self, rgb, rgb_left, rgb_right, speed, yaw_deg, x, y):
        """rgb*: HxWx3 uint8 RGB. speed: forward m/s. yaw_deg: CARLA yaw. x, y: CARLA world position."""
        compass = math.radians(yaw_deg + 90.0)                 # IMU compass: 0 = north (-y), clockwise
        theta = compass + np.pi / 2
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        pos = world_to_ne(x, y)
        far_node, cmd = self.planner.run_step(pos)
        target = R.T.dot(far_node - pos)
        target *= 5.5
        target += [128, 256]
        target = np.clip(target, 0, 256)
        image = np.concatenate((rgb, rgb_left, rgb_right), -1)
        img = torchvision.transforms.functional.to_tensor(image)[None].to(self.device)
        tgt = torch.from_numpy(target)[None].to(self.device)
        heat = self.to_heatmap(tgt, img)[:, None]
        points = self.net(torch.cat((img, heat), 1))
        points_cam = points.clone().cpu()
        points_cam[..., 0] = (points_cam[..., 0] + 1) / 2 * img.shape[-1]
        points_cam[..., 1] = (points_cam[..., 1] + 1) / 2 * img.shape[-2]
        points_cam = points_cam.squeeze()
        points_world = self.converter.cam_to_world(points_cam.to(self.device)).cpu().numpy()
        aim = (points_world[1] + points_world[0]) / 2.0
        angle = np.degrees(np.pi / 2 - np.arctan2(aim[1], aim[0])) / 90
        steer = float(np.clip(self._turn.step(angle), -1.0, 1.0))
        desired_speed = float(np.linalg.norm(points_world[0] - points_world[1]) * 2.0)
        brake = desired_speed < 0.4 or (speed / max(desired_speed, 1e-6)) > 1.1
        delta = np.clip(desired_speed - speed, 0.0, 0.25)
        throttle = float(np.clip(self._speed.step(delta), 0.0, 0.75))
        throttle = throttle if not brake else 0.0
        self.debug = {'target_px': target.tolist(), 'desired_speed': desired_speed, 'angle': float(angle), 'cmd': int(cmd.value)}
        return steer, throttle, float(brake)

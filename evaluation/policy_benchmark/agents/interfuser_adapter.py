"""InterFuser adapter behind the common EvalAgent interface.

Ports opendilab/InterFuser's leaderboard agent (leaderboard/team_code/interfuser_agent.py) to our
interface (harness/agent_base.py). Runs out-of-process (agent_server.py) inside the InterFuser
conda env ($INTERFUSER_PY); only numpy/pickle-safe objects cross the socket back to the harness.

What is reproduced unchanged from the original agent:
  - sensor rig (3 RGB cameras + LiDAR + IMU + GNSS + speedometer, same extrinsics)
  - image preprocessing (Resize2FixedSize + CenterCrop + ImageNet normalize, same sizes)
  - LiDAR preprocessing (y-flip, transform_2d_points ego-centering, lidar_to_histogram_features)
  - model forward (timm fork's `interfuser_baseline`) and its exact output unpacking
  - the Tracker (temporal traffic-meta smoothing) and InterfuserController (PID + safety braking)
  - the step/2 frame-hold pattern for LiDAR, tracker and final control the original agent uses

What is changed (our maps' geo_reference is (0,0), and the goal is to avoid
depending on any assumption about CARLA's world->GPS conversion for a custom OpenDRIVE map):
  - RoutePlanner: the original team_code/planner.py already hard-codes mean=(0,0),
    scale=(111324.6, 111319.49) "for carla 9.10" (i.e. it already assumes a (0, 0) geo reference,
    which happens to match our maps). We do not rely on that coincidence or on the GNSS sensor's
    lat/lon at all: WorldRoutePlanner below runs the exact same nearest/farthest-in-range algorithm,
    fed positions in the same (north, east) = (-y, +x) pseudo-GPS frame the original agent's "pos"
    variable is actually in (map.transform_to_geolocation of a (0,0)-referenced map gives
    lat = -y/scale_lat, lon = x/scale_lon, and tick() uses pos = (lat*scale_lat, lon*scale_lon) =
    (-y, x)). We build that frame directly from route['world_ds'] and from the ego position in
    data['_ego'], instead of from a GNSS fix -- see world_to_gps_frame() below.
  - compass: instead of reading the IMU's `compass` field, we use compass = radians(yaw + 90) from
    data['_ego']['yaw'], by the convention (stock-town GPS frame (north, east) = (-y, +x) in
    CARLA world coords, world yaw 0 = +x/east). This is what the original agent's own compass anyway
    approximates once unwrapped; we just source it from the true pose instead of noisy IMU/GNSS,
    which also means we do not need the GNSS/IMU payloads for planning (they are still requested in
    sensors() for fidelity/other consumers, but only IMU's raw fields would matter if you wanted to
    reproduce sensor noise -- we intentionally bypass that here).

Known simplifications / risks for closed-loop use:
  - No pygame display / debug rendering is created (headless); render.py's `render`/`render_self_car`
    are still used internally by the controller for its safety-distance computation, unchanged.
  - The original agent writes debug frames to SAVE_PATH; we don't (self.debug can be populated by the
    harness's --save-debug mechanism instead if desired).
  - We load raw state_dict with strict=True; if the checkpoint's architecture assumptions
    (interfuser_baseline: r50 rgb backbone, r18 lidar backbone, embed_dim=256, gru waypoints head)
    do not match some other checkpoint you point this at, load will fail loudly.
"""
import math
import os
import sys
from collections import deque

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import bench_env as BE  # noqa: E402  (harness/ is put on sys.path by agent_server.py)

REPO = BE.INTERFUSER_REPO                              # clone of opendilab/InterFuser
TIMM_DIR = os.path.join(REPO, 'interfuser')          # provides `import timm` (the InterFuser fork)
LEADERBOARD_DIR = os.path.join(REPO, 'leaderboard')   # provides `import team_code.*`
for _p in (TIMM_DIR, LEADERBOARD_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from timm.models import create_model  # noqa: E402  (InterFuser's timm fork)
from team_code.utils import lidar_to_histogram_features, transform_2d_points  # noqa: E402
from team_code.interfuser_controller import InterfuserController  # noqa: E402
from team_code.interfuser_config import GlobalConfig  # noqa: E402
from team_code.tracker import Tracker  # noqa: E402

from agent_base import EvalAgent  # noqa: E402  (put on sys.path by agent_server.py)

DEFAULT_CHECKPOINT = BE.INTERFUSER_CKPT

IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


class Resize2FixedSize:
    def __init__(self, size):
        self.size = size

    def __call__(self, pil_img):
        return pil_img.resize(self.size)


def create_carla_rgb_transform(input_size, need_scale=True, mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD):
    """Verbatim port of interfuser_agent.create_carla_rgb_transform."""
    img_size = input_size[-2:] if isinstance(input_size, (tuple, list)) else input_size
    input_size_num = input_size[-1] if isinstance(input_size, (tuple, list)) else input_size

    tfl = []
    if need_scale:
        if input_size_num == 112:
            tfl.append(Resize2FixedSize((170, 128)))
        elif input_size_num == 128:
            tfl.append(Resize2FixedSize((195, 146)))
        elif input_size_num == 224:
            tfl.append(Resize2FixedSize((341, 256)))
        elif input_size_num == 256:
            tfl.append(Resize2FixedSize((288, 288)))
        else:
            raise ValueError("Can't find proper crop size")
    tfl.append(transforms.CenterCrop(img_size))
    tfl.append(transforms.ToTensor())
    tfl.append(transforms.Normalize(mean=torch.tensor(mean), std=torch.tensor(std)))
    return transforms.Compose(tfl)


def world_to_gps_frame(x, y):
    """CARLA world (x, y) metres -> the (north, east) = (-y, +x) pseudo-GPS frame that the original
    InterFuser agent's `pos` variable is actually in (see module docstring)."""
    return np.array([-y, x], dtype=np.float64)


class WorldRoutePlanner:
    """Same min/max-distance route-advance algorithm as team_code.planner.RoutePlanner, but run
    directly on CARLA WORLD (x, y) metres instead of GPS degrees -> no geo_reference assumption."""

    def __init__(self, min_distance, max_distance):
        self.route = deque()
        self.min_distance = min_distance
        self.max_distance = max_distance

    def set_route(self, world_points):
        """world_points: iterable of (x, y, command:int)."""
        self.route.clear()
        for x, y, cmd in world_points:
            self.route.append((np.array([x, y], dtype=np.float64), cmd))

    def run_step(self, pos):
        if len(self.route) == 1:
            return self.route[0]

        to_pop = 0
        farthest_in_range = -np.inf
        cumulative_distance = 0.0
        for i in range(1, len(self.route)):
            if cumulative_distance > self.max_distance:
                break
            cumulative_distance += np.linalg.norm(self.route[i][0] - self.route[i - 1][0])
            distance = np.linalg.norm(self.route[i][0] - pos)
            if distance <= self.min_distance and distance > farthest_in_range:
                farthest_in_range = distance
                to_pop = i

        for _ in range(to_pop):
            if len(self.route) > 2:
                self.route.popleft()

        return self.route[1]


class InterFuserAgent(EvalAgent):
    name = 'interfuser'

    def setup(self, cfg):
        cfg = cfg or {}
        device_str = cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device(device_str)

        self.config = GlobalConfig()
        checkpoint = cfg.get('checkpoint', DEFAULT_CHECKPOINT)
        self.config.model_path = checkpoint

        self.net = create_model(self.config.model)
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.net.load_state_dict(state['state_dict'])
        self.net.to(self.device)
        self.net.eval()

        self.rgb_front_transform = create_carla_rgb_transform(224)
        self.rgb_left_transform = create_carla_rgb_transform(128)
        self.rgb_right_transform = create_carla_rgb_transform(128)
        self.rgb_center_transform = create_carla_rgb_transform(128, need_scale=False)

        self.controller = InterfuserController(self.config)
        self.tracker = Tracker()
        self.softmax = torch.nn.Softmax(dim=1)
        self.momentum = self.config.momentum
        self.skip_frames = self.config.skip_frames

        self.traffic_meta_moving_avg = np.zeros((400, 7))
        self.step = -1
        self.prev_lidar = None
        self.prev_control = {'steer': 0.0, 'throttle': 0.0, 'brake': 0.0}
        self._route_planner = None
        self.debug = None

    def sensors(self):
        return [
            {'type': 'sensor.camera.rgb', 'id': 'rgb',
             'x': 1.3, 'y': 0.0, 'z': 2.3, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0,
             'width': 800, 'height': 600, 'fov': 100},
            {'type': 'sensor.camera.rgb', 'id': 'rgb_left',
             'x': 1.3, 'y': 0.0, 'z': 2.3, 'roll': 0.0, 'pitch': 0.0, 'yaw': -60.0,
             'width': 400, 'height': 300, 'fov': 100},
            {'type': 'sensor.camera.rgb', 'id': 'rgb_right',
             'x': 1.3, 'y': 0.0, 'z': 2.3, 'roll': 0.0, 'pitch': 0.0, 'yaw': 60.0,
             'width': 400, 'height': 300, 'fov': 100},
            {'type': 'sensor.lidar.ray_cast', 'id': 'lidar',
             'x': 1.3, 'y': 0.0, 'z': 2.5, 'roll': 0.0, 'pitch': 0.0, 'yaw': -90.0},
            {'type': 'sensor.other.imu', 'id': 'imu',
             'x': 0.0, 'y': 0.0, 'z': 0.0, 'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'sensor_tick': 0.05},
            {'type': 'sensor.other.gnss', 'id': 'gps',
             'x': 0.0, 'y': 0.0, 'z': 0.0, 'sensor_tick': 0.01},
            {'type': 'sensor.speedometer', 'id': 'speed', 'reading_frequency': 20},
        ]

    def set_route(self, route):
        world_ds = route.get('world_ds') or route['world']
        pts = []
        for p in world_ds:
            north, east = world_to_gps_frame(p[0], p[1])
            pts.append((north, east, int(p[4])))
        self._route_planner = WorldRoutePlanner(4.0, 50.0)
        self._route_planner.set_route(pts)

    def run_step(self, data, timestamp):
        self.step += 1
        if self.step % self.skip_frames != 0 and self.step > 4:
            return dict(self.prev_control)

        rgb = data['rgb'][1][:, :, [2, 1, 0]]        # BGRA -> RGB (drop alpha, reverse BGR)
        rgb_left = data['rgb_left'][1][:, :, [2, 1, 0]]
        rgb_right = data['rgb_right'][1][:, :, [2, 1, 0]]

        ego = data['_ego'][1]
        pos = world_to_gps_frame(ego['x'], ego['y'])
        compass = math.radians(ego['yaw'] + 90.0)
        speed = float(data['speed'][1]['speed'])

        lidar_data = data['lidar'][1]
        lidar_unprocessed = lidar_data[:, :3].astype(np.float64).copy()
        lidar_unprocessed[:, 1] *= -1
        full_lidar = transform_2d_points(
            lidar_unprocessed,
            np.pi / 2 - compass, -pos[0], -pos[1],
            np.pi / 2 - compass, -pos[0], -pos[1],
        )
        lidar_processed = lidar_to_histogram_features(full_lidar, crop=224)
        if self.step % 2 == 0 or self.step < 4:
            self.prev_lidar = lidar_processed
        lidar_feat = self.prev_lidar

        next_wp, next_cmd = self._route_planner.run_step(pos)
        theta = compass + np.pi / 2
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        local_command_point = np.array([next_wp[0] - pos[0], next_wp[1] - pos[1]])
        local_command_point = R.T.dot(local_command_point)

        rgb_t = self.rgb_front_transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device).float()
        rgb_left_t = self.rgb_left_transform(Image.fromarray(rgb_left)).unsqueeze(0).to(self.device).float()
        rgb_right_t = self.rgb_right_transform(Image.fromarray(rgb_right)).unsqueeze(0).to(self.device).float()
        rgb_center_t = self.rgb_center_transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device).float()

        cmd_one_hot = [0, 0, 0, 0, 0, 0]
        cmd_idx = int(next_cmd) - 1
        if cmd_idx < 0 or cmd_idx > 5:
            cmd_idx = 3  # LANEFOLLOW fallback if a VOID/unexpected command slips through
        cmd_one_hot[cmd_idx] = 1
        cmd_one_hot.append(speed)
        mes = torch.from_numpy(np.array(cmd_one_hot)).float().unsqueeze(0).to(self.device)

        net_input = {
            'rgb': rgb_t,
            'rgb_left': rgb_left_t,
            'rgb_right': rgb_right_t,
            'rgb_center': rgb_center_t,
            'measurements': mes,
            'target_point': torch.from_numpy(local_command_point).float().to(self.device).view(1, -1),
            'lidar': torch.from_numpy(lidar_feat).float().to(self.device).unsqueeze(0),
        }

        with torch.no_grad():
            (traffic_meta, pred_waypoints, is_junction,
             traffic_light_state, stop_sign, bev_feature) = self.net(net_input)

        traffic_meta = traffic_meta.detach().cpu().numpy()[0]
        pred_waypoints = pred_waypoints.detach().cpu().numpy()[0]
        is_junction = self.softmax(is_junction).detach().cpu().numpy().reshape(-1)[0]
        traffic_light_state = self.softmax(traffic_light_state).detach().cpu().numpy().reshape(-1)[0]
        stop_sign = self.softmax(stop_sign).detach().cpu().numpy().reshape(-1)[0]

        if self.step % 2 == 0 or self.step < 4:
            traffic_meta = self.tracker.update_and_predict(
                traffic_meta.reshape(20, 20, -1), pos, compass, self.step // 2
            )
            traffic_meta = traffic_meta.reshape(400, -1)
            self.traffic_meta_moving_avg = (
                self.momentum * self.traffic_meta_moving_avg + (1 - self.momentum) * traffic_meta
            )

        steer, throttle, brake, meta_infos = self.controller.run_step(
            speed, pred_waypoints, is_junction, traffic_light_state, stop_sign,
            self.traffic_meta_moving_avg,
        )

        if brake < 0.05:
            brake = 0.0
        if brake > 0.1:
            throttle = 0.0

        control = {'steer': float(steer), 'throttle': float(throttle), 'brake': float(brake)}

        if self.step % 2 != 0 and self.step > 4:
            control = dict(self.prev_control)
        else:
            self.prev_control = control

        self.debug = {
            'meta_infos': list(meta_infos),
            'is_junction': float(is_junction),
            'traffic_light_state': float(traffic_light_state),
            'stop_sign': float(stop_sign),
            'target_point': local_command_point.tolist(),
            'next_command': int(next_cmd),
        }

        return control

    def destroy(self):
        self.net = None

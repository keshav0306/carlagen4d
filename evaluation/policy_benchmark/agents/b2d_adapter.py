"""EvalAgent adapters for Bench2DriveZoo's UniAD and VAD closed-loop team agents.

These reproduce the logic of Bench2DriveZoo/team_code/{vad_b2d_agent.py,uniad_b2d_agent.py}
(Thinklab-SJTU/Bench2DriveZoo, https://github.com/Thinklab-SJTU/Bench2DriveZoo) against our
common EvalAgent interface (agent_base.EvalAgent), instead of the CARLA leaderboard
autonomous_agent.AutonomousAgent base class the original team agents use.

Key departures from the original team_code agents, and why:

1. No `carla` import, no `leaderboard.autoagents.autonomous_agent` base class -- this module
   only needs numpy/torch/mmcv, so it can be dropped into a bare env behind agent_server.py.

2. GPS handling. The original agents fit a local (lat_ref, lon_ref) via `scipy.optimize.fsolve`
   against the leaderboard's first GPS waypoint, then reconstruct an approximate CARLA-world
   position from every later GPS reading with `gps_to_location`. That fit assumes GPS noise is
   the only error source and silently degrades on non-stock geo references. Our harness's maps
   use geo_reference (0, 0), and agent_base.py explicitly recommends bypassing GPS for exactly
   this reason. So instead:
     - `pos` (tick_data['pos'] in the original) is taken directly from data['_ego']['x'],
       data['_ego']['y'] -- the true CARLA world position -- instead of inverting noisy GPS.
     - compass (tick_data['compass'] in the original, CARLA IMU convention: radians, 0 = north,
       clockwise) is computed as radians(yaw_deg + 90) from data['_ego']['yaw'], per
       agent_base.py's documented CARLA convention, instead of reading a simulated IMU compass.
     - the RoutePlanner is fed the WORLD route (route['world'], already in the same (x, y) CARLA
       world frame as data['_ego']) instead of the GPS route (route['gps']), using the
       RoutePlanner's existing gps=False code path (planner.py L57-81) which just consumes
       (x, y) world points directly -- no unit conversion needed since pos is now also world
       (x, y). This sidesteps GPS/fsolve entirely rather than "fixing" the geo reference.
   Everything downstream (ego_theta, can_bus, l2g transform, local_command_xy, the PID
   controller) is copied verbatim from the original agents -- it only consumes pos/compass/speed
   /acceleration/angular_velocity, so it is unaffected by how those four are obtained.

3. Sensor payloads: camera arrives as (H, W, 4) BGRA uint8 per agent_base.py, matching
   `input_data[cam][1][:, :, :3]` used by the original tick() (BGRA -> drop alpha -> BGR).  IMU
   payload is (7,) [accel_xyz, gyro_xyz, compass]; since we compute compass ourselves we only
   use the first 6 entries (acceleration, angular_velocity) from the IMU sensor, exactly as
   tick_data['acceleration']/['angular_velocity'] were used originally (imu[:3], imu[3:6]).
   Speed comes from data['SPEED'] (sensor.speedometer) or data['_ego']['speed'] as a fallback.

4. `carla.VehicleControl()` is replaced with a plain dict {'steer', 'throttle', 'brake'} per the
   EvalAgent contract; the PID controller and clipping logic (control_pid, brake/throttle
   overrides) are otherwise untouched (still Bench2DriveZoo/team_code/pid_controller.py,
   imported directly from the cloned zoo).

5. `get_metric_info()` (smoothness/efficiency bookkeeping) and disk saving (SAVE_PATH / self.save)
   are Bench2Drive-leaderboard-specific and are dropped; nothing else in run_step depends on them.

Model build / checkpoint loading / the mmcv inference_only_pipeline / camera extrinsics
(lidar2img, lidar2cam, lidar2ego) / can_bus and ego_lcf_feat construction / command handling are
all copied verbatim from the corresponding team_code agent.
"""
import math
import os
import sys

import numpy as np
import torch
from pyquaternion import Quaternion

import bench_env as BE  # noqa: E402  (harness/ is put on sys.path by agent_server.py)

ZOO = BE.B2D_ZOO                                       # clone of Thinklab-SJTU/Bench2DriveZoo
if ZOO not in sys.path:
    sys.path.insert(0, ZOO)

# Bench2DriveZoo's team_code imports its sibling modules as `Bench2DriveZoo.team_code.X`
# (see vad_b2d_agent.py / uniad_b2d_agent.py imports). Make that import path resolvable by
# exposing ZOO's parent under the name "Bench2DriveZoo".
if 'Bench2DriveZoo' not in sys.modules:
    import types
    import importlib

    pkg = types.ModuleType('Bench2DriveZoo')
    pkg.__path__ = [ZOO]
    sys.modules['Bench2DriveZoo'] = pkg
    team_code_pkg = types.ModuleType('Bench2DriveZoo.team_code')
    team_code_pkg.__path__ = [os.path.join(ZOO, 'team_code')]
    sys.modules['Bench2DriveZoo.team_code'] = team_code_pkg

from Bench2DriveZoo.team_code.pid_controller import PIDController  # noqa: E402
from Bench2DriveZoo.team_code.planner import RoutePlanner  # noqa: E402

from mmcv import Config  # noqa: E402
from mmcv.models import build_model  # noqa: E402
from mmcv.utils import load_checkpoint  # noqa: E402
from mmcv.datasets.pipelines import Compose  # noqa: E402
from mmcv.parallel.collate import collate as mm_collate_to_batch_form  # noqa: E402
from mmcv.core.bbox import get_box_type  # noqa: E402

from agent_base import EvalAgent  # noqa: E402 (agent_server.py puts harness/ on sys.path)

CAMS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']


class _RoadOptionInt(int):
    """planner.py's RoutePlanner.run_step() (Bench2DriveZoo/team_code/planner.py L104-107)
    unconditionally reads `.value` off the stored command when it builds its (unused unless
    HAS_DISPLAY=1) debug overlay -- it expects a CARLA RoadOption enum member there, not a bare
    int. route['world']/['world_ds'] command fields are already plain RoadOption values per
    agent_base.py's docstring, so we wrap them in this int subclass to keep `.value` working
    without depending on the `carla` package being importable in this env."""
    @property
    def value(self):
        return int(self)

# ---------------------------------------------------------------------------------------------
# Camera extrinsics/intrinsics baked into lidar2img/lidar2cam by the original team_code agents,
# for the exact 6-camera rig defined in sensors() below (copied verbatim from
# vad_b2d_agent.py / uniad_b2d_agent.py, identical in both files).
# ---------------------------------------------------------------------------------------------
LIDAR2IMG = {
    'CAM_FRONT': np.array([[1.14251841e+03, 8.00000000e+02, 0.00000000e+00, -9.52000000e+02],
                            [0.00000000e+00, 4.50000000e+02, -1.14251841e+03, -8.09704417e+02],
                            [0.00000000e+00, 1.00000000e+00, 0.00000000e+00, -1.19000000e+00],
                            [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
    'CAM_FRONT_LEFT': np.array([[6.03961325e-14, 1.39475744e+03, 0.00000000e+00, -9.20539908e+02],
                                 [-3.68618420e+02, 2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                                 [-8.19152044e-01, 5.73576436e-01, 0.00000000e+00, -8.29094072e-01],
                                 [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
    'CAM_FRONT_RIGHT': np.array([[1.31064327e+03, -4.77035138e+02, 0.00000000e+00, -4.06010608e+02],
                                  [3.68618420e+02, 2.58109396e+02, -1.14251841e+03, -6.47296750e+02],
                                  [8.19152044e-01, 5.73576436e-01, 0.00000000e+00, -8.29094072e-01],
                                  [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
    'CAM_BACK': np.array([[-5.60166031e+02, -8.00000000e+02, 0.00000000e+00, -1.28800000e+03],
                           [5.51091060e-14, -4.50000000e+02, -5.60166031e+02, -8.58939847e+02],
                           [1.22464680e-16, -1.00000000e+00, 0.00000000e+00, -1.61000000e+00],
                           [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
    'CAM_BACK_LEFT': np.array([[-1.14251841e+03, 8.00000000e+02, 0.00000000e+00, -6.84385123e+02],
                                [-4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                                [-9.39692621e-01, -3.42020143e-01, 0.00000000e+00, -4.92889531e-01],
                                [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
    'CAM_BACK_RIGHT': np.array([[3.60989788e+02, -1.34723223e+03, 0.00000000e+00, -1.04238127e+02],
                                 [4.22861679e+02, -1.53909064e+02, -1.14251841e+03, -4.96004706e+02],
                                 [9.39692621e-01, -3.42020143e-01, 0.00000000e+00, -4.92889531e-01],
                                 [0.00000000e+00, 0.00000000e+00, 0.00000000e+00, 1.00000000e+00]]),
}
LIDAR2CAM = {
    'CAM_FRONT': np.array([[1., 0., 0., 0.],
                            [0., 0., -1., -0.24],
                            [0., 1., 0., -1.19],
                            [0., 0., 0., 1.]]),
    'CAM_FRONT_LEFT': np.array([[0.57357644, 0.81915204, 0., -0.22517331],
                                 [0., 0., -1., -0.24],
                                 [-0.81915204, 0.57357644, 0., -0.82909407],
                                 [0., 0., 0., 1.]]),
    'CAM_FRONT_RIGHT': np.array([[0.57357644, -0.81915204, 0., 0.22517331],
                                  [0., 0., -1., -0.24],
                                  [0.81915204, 0.57357644, 0., -0.82909407],
                                  [0., 0., 0., 1.]]),
    'CAM_BACK': np.array([[-1., 0., 0., 0.],
                           [0., 0., -1., -0.24],
                           [0., -1., 0., -1.61],
                           [0., 0., 0., 1.]]),
    'CAM_BACK_LEFT': np.array([[-0.34202014, 0.93969262, 0., -0.25388956],
                                [0., 0., -1., -0.24],
                                [-0.93969262, -0.34202014, 0., -0.49288953],
                                [0., 0., 0., 1.]]),
    'CAM_BACK_RIGHT': np.array([[-0.34202014, -0.93969262, 0., 0.25388956],
                                 [0., 0., -1., -0.24],
                                 [0.93969262, -0.34202014, 0., -0.49288953],
                                 [0., 0., 0., 1.]]),
}
LIDAR2EGO = np.array([[0., 1., 0., -0.39],
                       [-1., 0., 0., 0.],
                       [0., 0., 1., 1.84],
                       [0., 0., 0., 1.]])


def _sensors_6cam():
    """The 6 surround cameras + IMU + GNSS + speedometer used by both team agents (BEV/topdown
    camera used for Bench2Drive's own metric bookkeeping is intentionally omitted: our harness
    doesn't need it and it isn't consumed by run_step)."""
    return [
        {'type': 'sensor.camera.rgb', 'x': 0.80, 'y': 0.0, 'z': 1.60,
         'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'width': 1600, 'height': 900, 'fov': 70, 'id': 'CAM_FRONT'},
        {'type': 'sensor.camera.rgb', 'x': 0.27, 'y': -0.55, 'z': 1.60,
         'roll': 0.0, 'pitch': 0.0, 'yaw': -55.0, 'width': 1600, 'height': 900, 'fov': 70, 'id': 'CAM_FRONT_LEFT'},
        {'type': 'sensor.camera.rgb', 'x': 0.27, 'y': 0.55, 'z': 1.60,
         'roll': 0.0, 'pitch': 0.0, 'yaw': 55.0, 'width': 1600, 'height': 900, 'fov': 70, 'id': 'CAM_FRONT_RIGHT'},
        {'type': 'sensor.camera.rgb', 'x': -2.0, 'y': 0.0, 'z': 1.60,
         'roll': 0.0, 'pitch': 0.0, 'yaw': 180.0, 'width': 1600, 'height': 900, 'fov': 110, 'id': 'CAM_BACK'},
        {'type': 'sensor.camera.rgb', 'x': -0.32, 'y': -0.55, 'z': 1.60,
         'roll': 0.0, 'pitch': 0.0, 'yaw': -110.0, 'width': 1600, 'height': 900, 'fov': 70, 'id': 'CAM_BACK_LEFT'},
        {'type': 'sensor.camera.rgb', 'x': -0.32, 'y': 0.55, 'z': 1.60,
         'roll': 0.0, 'pitch': 0.0, 'yaw': 110.0, 'width': 1600, 'height': 900, 'fov': 70, 'id': 'CAM_BACK_RIGHT'},
        {'type': 'sensor.other.imu', 'x': -1.4, 'y': 0.0, 'z': 0.0,
         'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'sensor_tick': 0.05, 'id': 'IMU'},
        {'type': 'sensor.other.gnss', 'x': -1.4, 'y': 0.0, 'z': 0.0,
         'roll': 0.0, 'pitch': 0.0, 'yaw': 0.0, 'sensor_tick': 0.01, 'id': 'GPS'},
        {'type': 'sensor.speedometer', 'reading_frequency': 20, 'id': 'SPEED'},
    ]


class _B2DAgentBase(EvalAgent):
    """Shared plumbing between VADAgent and UniADAgent."""

    config_path = None   # set by subclass
    ckpt_path = None     # set by subclass
    name = 'b2d_base'

    def setup(self, cfg):
        cfg = cfg or {}
        config_path = cfg.get('config_path', self.config_path)
        ckpt_path = cfg.get('ckpt_path', self.ckpt_path)
        device = cfg.get('device', 'cuda')

        self.step = -1
        self.initialized = False
        self.pidcontroller = PIDController()
        self.prev_control_cache = []
        self.device = device

        mm_cfg = Config.fromfile(config_path)
        self._patch_config(mm_cfg)

        self.model = build_model(mm_cfg.model, train_cfg=mm_cfg.get('train_cfg'), test_cfg=mm_cfg.get('test_cfg'))
        load_checkpoint(self.model, ckpt_path, map_location='cpu', strict=True)
        self.model.to(device)
        self.model.eval()

        skip_types = {'LoadMultiViewImageFromFilesInCeph', 'LoadMultiViewImageFromFiles'}
        pipeline_cfg = [p for p in mm_cfg.inference_only_pipeline if p['type'] not in skip_types]
        self.inference_only_pipeline = Compose(pipeline_cfg)

        self.lidar2img = LIDAR2IMG
        self.lidar2cam = LIDAR2CAM
        self.lidar2ego = LIDAR2EGO
        self._route = None

    def _patch_config(self, mm_cfg):
        """Hook for subclass-specific config tweaks (UniAD needs an absolute anchor_info_path)."""
        pass

    def sensors(self):
        return _sensors_6cam()

    def set_route(self, route):
        """Feed the WORLD route into RoutePlanner via its gps=False path (planner.py L71-81),
        which just stores (x, y) world points directly -- matching how we now obtain `pos` from
        data['_ego'] below, instead of the original agent's GPS + fsolve reconstruction."""
        self._route = route
        global_plan_world = [((x, y), _RoadOptionInt(cmd)) for (x, y, z, yaw, cmd) in route['world']]
        self._route_planner = RoutePlanner(4.0, 50.0, lat_ref=0.0, lon_ref=0.0)
        for pos, cmd in global_plan_world:
            self._route_planner.route.append((np.array(pos), cmd))
        self.initialized = True

    def _tick(self, data):
        self.step += 1
        imgs = {}
        for cam in CAMS:
            bgra = data[cam][1]
            imgs[cam] = bgra[:, :, [2, 1, 0]]  # BGRA -> RGB (drop alpha), same as
            # cv2.cvtColor(bgra[:,:,:3], COLOR_BGR2RGB) in the original tick(); we skip the
            # JPEG re-encode/decode round trip the original does purely for disk-save purposes.

        ego = data['_ego'][1]
        pos = np.array([ego['x'], ego['y']], dtype=np.float64)
        speed = None
        if 'SPEED' in data:
            speed = float(data['SPEED'][1]['speed'])
        else:
            speed = float(ego.get('speed', 0.0))

        # compass: CARLA IMU convention (rad, 0 = north, clockwise) == radians(yaw_deg + 90),
        # per agent_base.py's documented mapping; avoids depending on the simulated IMU's own
        # compass noise/nan handling since we have the true yaw already.
        compass = math.radians(ego['yaw'] + 90.0)

        if 'IMU' in data:
            imu = data['IMU'][1]
            acceleration = np.array(imu[0:3], dtype=np.float64)
            angular_velocity = np.array(imu[3:6], dtype=np.float64)
        else:
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)
        if np.isnan(compass):
            compass = 0.0
            acceleration = np.zeros(3)
            angular_velocity = np.zeros(3)

        near_node, near_command = self._route_planner.run_step(pos)

        return {
            'imgs': imgs, 'pos': pos, 'speed': speed, 'compass': compass,
            'acceleration': acceleration, 'angular_velocity': angular_velocity,
            'command_near': near_command, 'command_near_xy': near_node,
        }

    def _build_results(self, tick_data):
        results = {'lidar2img': [], 'lidar2cam': [], 'img': [], 'folder': ' ', 'scene_token': ' ',
                   'frame_idx': 0, 'timestamp': self.step / 20.0}
        results['box_type_3d'], _ = get_box_type('LiDAR')
        for cam in CAMS:
            results['lidar2img'].append(self.lidar2img[cam])
            results['lidar2cam'].append(self.lidar2cam[cam])
            results['img'].append(tick_data['imgs'][cam])
        results['lidar2img'] = np.stack(results['lidar2img'], axis=0)
        results['lidar2cam'] = np.stack(results['lidar2cam'], axis=0)

        raw_theta = tick_data['compass'] if not np.isnan(tick_data['compass']) else 0.0
        ego_theta = -raw_theta + np.pi / 2
        rotation = list(Quaternion(axis=[0, 0, 1], radians=ego_theta))

        can_bus = np.zeros(18)
        can_bus[0] = tick_data['pos'][0]
        can_bus[1] = -tick_data['pos'][1]
        can_bus[3:7] = rotation
        can_bus[7] = tick_data['speed']
        can_bus[10:13] = tick_data['acceleration']
        can_bus[11] *= -1
        can_bus[13:16] = -tick_data['angular_velocity']
        can_bus[16] = ego_theta
        can_bus[17] = ego_theta / np.pi * 180
        results['can_bus'] = can_bus

        command = tick_data['command_near']
        if command < 0:
            command = 4
        command -= 1
        results['command'] = command

        theta_to_lidar = raw_theta
        command_near_xy = np.array([tick_data['command_near_xy'][0] - can_bus[0],
                                     -tick_data['command_near_xy'][1] - can_bus[1]])
        rot = np.array([[np.cos(theta_to_lidar), -np.sin(theta_to_lidar)],
                         [np.sin(theta_to_lidar), np.cos(theta_to_lidar)]])
        local_command_xy = rot @ command_near_xy

        ego2world = np.eye(4)
        ego2world[0:3, 0:3] = Quaternion(axis=[0, 0, 1], radians=ego_theta).rotation_matrix
        ego2world[0:2, 3] = can_bus[0:2]
        lidar2global = ego2world @ self.lidar2ego
        results['l2g_r_mat'] = lidar2global[0:3, 0:3]
        results['l2g_t'] = lidar2global[0:3, 3]

        stacked_imgs = np.stack(results['img'], axis=-1)
        results['img_shape'] = stacked_imgs.shape
        results['ori_shape'] = stacked_imgs.shape
        results['pad_shape'] = stacked_imgs.shape
        return results, command, local_command_xy

    def _pid_control(self, traj, speed, local_command_xy):
        steer, throttle, brake, meta = self.pidcontroller.control_pid(traj, np.float64(speed), local_command_xy)
        if brake < 0.05:
            brake = 0.0
        if throttle > brake:
            brake = 0.0
        control = {
            'steer': float(np.clip(steer, -1, 1)),
            'throttle': float(np.clip(throttle, 0, 0.75)),
            'brake': float(np.clip(brake, 0, 1)),
        }
        meta['steer'] = control['steer']
        meta['throttle'] = control['throttle']
        meta['brake'] = control['brake']
        self.debug = meta
        return control

    def destroy(self):
        if hasattr(self, 'model'):
            del self.model
        torch.cuda.empty_cache()


class VADAgent(_B2DAgentBase):
    name = 'vad_b2d'
    config_path = os.path.join(ZOO, 'adzoo', 'vad', 'configs', 'VAD', 'VAD_base_e2e_b2d.py')
    ckpt_path = BE.VAD_CKPT

    @torch.no_grad()
    def run_step(self, data, timestamp):
        if not self.initialized:
            raise RuntimeError('set_route() must be called before run_step()')
        tick_data = self._tick(data)
        results, command, local_command_xy = self._build_results(tick_data)
        command_onehot = np.zeros(6)
        command_onehot[command] = 1
        results['ego_fut_cmd'] = command_onehot

        results = self.inference_only_pipeline(results)
        batch = mm_collate_to_batch_form([results], samples_per_gpu=1)
        for key, val in batch.items():
            if key != 'img_metas' and torch.is_tensor(val[0]):
                val[0] = val[0].to(self.device)

        out = self.model(batch, return_loss=False, rescale=True)
        ego_fut_preds = out[0]['pts_bbox']['ego_fut_preds'].cpu().numpy()
        all_traj = np.cumsum(ego_fut_preds, axis=1)
        traj = all_traj[command]

        control = self._pid_control(traj, tick_data['speed'], local_command_xy)
        if len(self.prev_control_cache) == 10:
            self.prev_control_cache.pop(0)
        self.prev_control_cache.append(control)
        return control


class UniADAgent(_B2DAgentBase):
    name = 'uniad_b2d'
    config_path = os.path.join(ZOO, 'adzoo', 'uniad', 'configs', 'stage2_e2e', 'base_e2e_b2d.py')
    ckpt_path = BE.UNIAD_CKPT

    def _patch_config(self, mm_cfg):
        # uniad_b2d_agent.py: cfg.model['motion_head']['anchor_info_path'] is relative to the
        # "Bench2DriveZoo" working directory in the original repo layout; make it absolute
        # against our clone instead of depending on cwd.
        rel = mm_cfg.model['motion_head']['anchor_info_path']
        mm_cfg.model['motion_head']['anchor_info_path'] = os.path.join(ZOO, rel)

    @torch.no_grad()
    def run_step(self, data, timestamp):
        if not self.initialized:
            raise RuntimeError('set_route() must be called before run_step()')
        tick_data = self._tick(data)
        results, command, local_command_xy = self._build_results(tick_data)

        results = self.inference_only_pipeline(results)
        batch = mm_collate_to_batch_form([results], samples_per_gpu=1)
        for key, val in batch.items():
            if key != 'img_metas' and torch.is_tensor(val[0]):
                val[0] = val[0].to(self.device)

        out = self.model(batch, return_loss=False, rescale=True)
        traj = out[0]['planning']['result_planning']['sdc_traj'][0].cpu().numpy()

        control = self._pid_control(traj, tick_data['speed'], local_command_xy)
        if tick_data['speed'] > 5:
            control['throttle'] = 0.0
        return control

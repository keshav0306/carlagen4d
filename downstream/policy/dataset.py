"""Dataset for the policy (RGB -> future waypoints) study.

Data layout (carla_garage/TF++ format): route_dir/{rgb,measurements,boxes,bev_semantics}/NNNN.*
Frame pairing is by matching zero-padded frame id across subdirs (rgb/NNNN.jpg <-> measurements/NNNN.json.gz).

Recording rate: dt = 0.25 s (4 Hz), verified, by comparing
frame-to-frame ego displacement (from ego_matrix translation) against the logged speed.
Horizons: 1s=4 frames, 2s=8 frames, 3s=12 frames ahead.

GT trajectory: future ego positions expressed in the CURRENT frame's ego coordinate system, by
composing ego_matrix (world pose of ego) across frames:
    p_future_in_ego_t = inv(ego_matrix_t) @ ego_matrix_{t+k} @ [0,0,0,1]
Samples whose route ends before t+HORIZON_FRAMES are dropped (no padding).
"""
import glob
import gzip
import json
import os

import sys

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from downstream.common import splits as S  # noqa: E402

DT = 0.25
HORIZON_S = 3.0
HORIZON_FRAMES = int(round(HORIZON_S / DT))  # 12
CHECK_FRAMES = [4, 8, 12]  # 1s, 2s, 3s
IMG_H, IMG_W = 256, 512  # 2x downscale of the 1024x512 camera, keeps the 2:1 aspect / 110 deg FOV framing


def list_route_frames(route_dir):
    """Return sorted list of frame ids (int) present in both rgb/ and measurements/."""
    rgb_ids = {int(os.path.splitext(os.path.basename(p))[0])
               for p in glob.glob(os.path.join(route_dir, 'rgb', '*.jpg'))}
    meas_ids = {int(os.path.splitext(os.path.splitext(os.path.basename(p))[0])[0])
                for p in glob.glob(os.path.join(route_dir, 'measurements', '*.json.gz'))}
    return sorted(rgb_ids & meas_ids)


def load_meas(route_dir, fid):
    with gzip.open(os.path.join(route_dir, 'measurements', f'{fid:04d}.json.gz')) as f:
        return json.load(f)


def load_boxes(route_dir, fid):
    p = os.path.join(route_dir, 'boxes', f'{fid:04d}.json.gz')
    if not os.path.exists(p):
        return []
    with gzip.open(p) as f:
        return json.load(f)


def ego_matrix_of(m):
    return np.array(m['ego_matrix'], dtype=np.float64)


def future_waypoints_ego_frame(route_dir, frame_ids, idx, meas_cache):
    """GT future xy (ego-frame of frame idx) at CHECK_FRAMES offsets. Returns None if route too short."""
    fid0 = frame_ids[idx]
    if idx + HORIZON_FRAMES >= len(frame_ids):
        return None
    m0 = meas_cache[idx]
    T0 = ego_matrix_of(m0)
    T0_inv = np.linalg.inv(T0)
    pts = []
    for k in CHECK_FRAMES:
        mk = meas_cache[idx + k]
        Tk = ego_matrix_of(mk)
        p_world = Tk[:3, 3]
        p_h = np.append(p_world, 1.0)
        p_ego = T0_inv @ p_h
        pts.append(p_ego[:2])  # x forward, y as in the CARLA ego frame
    return np.stack(pts, axis=0).astype(np.float32)  # (3,2) at 1s,2s,3s


CMD_NAMES = {1: 'left', 2: 'right', 3: 'straight', 4: 'lanefollow', 5: 'changelaneleft', 6: 'changelaneright'}


class RouteIndex:
    """Precomputes per-route frame ids + measurement cache (small JSON, cheap to keep in RAM)."""

    def __init__(self, route_dir):
        self.route_dir = route_dir
        self.frame_ids = list_route_frames(route_dir)
        self.meas = [load_meas(route_dir, fid) for fid in self.frame_ids]


def build_samples(route_dirs, domain_label, max_routes=None, verbose=False):
    """domain_label: 'hand' or 'generated'. Returns list of dict samples."""
    samples = []
    rds = sorted(route_dirs)
    if max_routes:
        rds = rds[:max_routes]
    for rd in rds:
        if not os.path.isdir(os.path.join(rd, 'rgb')):
            continue
        ridx = RouteIndex(rd)
        n = len(ridx.frame_ids)
        for i in range(n):
            wp = future_waypoints_ego_frame(rd, ridx.frame_ids, i, ridx.meas)
            if wp is None:
                continue
            m0 = ridx.meas[i]
            samples.append(dict(
                route_dir=rd, fid=ridx.frame_ids[i], domain=domain_label,
                waypoints=wp, command=int(m0.get('command', 4)),
                junction=bool(m0.get('junction', False)),
                target_point=np.array(m0.get('target_point', [0, 0]), dtype=np.float32),
                speed=float(m0.get('speed', 0.0)),
            ))
        if verbose:
            print(f'{rd}: {n} frames -> {n - len([s for s in samples if s["route_dir"]==rd])} dropped' , flush=True)
    return samples


class PolicyDataset(Dataset):
    def __init__(self, samples, augment=False, img_h=IMG_H, img_w=IMG_W):
        self.samples = samples
        self.augment = augment
        self.img_h = img_h
        self.img_w = img_w

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        img_path = os.path.join(s['route_dir'], 'rgb', f'{s["fid"]:04d}.jpg')
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        img = np.transpose(img, (2, 0, 1))
        cmd = s['command']
        cmd = 0 if cmd is None else max(0, min(5, cmd - 1))  # commands are 1..6 -> 0..5
        tp_norm = s['target_point'].astype(np.float32) / 50.0
        speed_norm = np.float32(s['speed'] / 10.0)
        return dict(
            img=torch.from_numpy(img.copy()),
            waypoints=torch.from_numpy(s['waypoints']),
            command=torch.tensor(cmd, dtype=torch.long),
            target_point=torch.from_numpy(tp_norm),
            speed=torch.tensor(speed_norm),
            junction=torch.tensor(bool(s['junction'])),
            domain=s['domain'],
            route_dir=s['route_dir'],
            fid=s['fid'],
        )


def split_routes(source, split, root=None):
    """Route directories of one source ('hand' / 'generated') and split, from splits/data_mixing.json."""
    return S.routes(source, split, root)

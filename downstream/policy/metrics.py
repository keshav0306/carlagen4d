"""Open-loop AD metrics: L2 displacement @1/2/3s, ADE/FDE, and open-loop collision rate @1/2/3s.

Collision rate: rasterise the ego footprint (extent from boxes/ ego_car entry, ~4.9m x 1.84m) at the
predicted waypoint pose against other-agent occupancy built from boxes/ (class 'car'/'walker' etc,
position+extent+yaw, all already in the ego frame of the CURRENT frame -- but the ego moves, so we
approximate: since boxes are given in the ego frame of frame t, and we don't have future boxes aligned
to frame t's frame without re-transforming, we instead check the predicted waypoint at time t+k against
the boxes/NNNN.json.gz of frame t+k transformed into frame t's ego frame via the same ego_matrix chain
used for GT waypoints (rigid transform of box centers). A collision is flagged if the ego footprint
(oriented rectangle, heading = local trajectory tangent) overlaps an agent's rectangle (simple
separating-axis test on 2D oriented boxes), IoU-free (just overlap test).
"""
import gzip
import json
import os

import numpy as np

EGO_LEN, EGO_WID = 4.9, 1.85  # approx from boxes ego_car extent*2 (extent is half-size in CARLA)


def load_boxes(route_dir, fid):
    p = os.path.join(route_dir, 'boxes', f'{fid:04d}.json.gz')
    if not os.path.exists(p):
        return []
    with gzip.open(p) as f:
        return json.load(f)


def ego_matrix_of(m):
    return np.array(m['ego_matrix'], dtype=np.float64)


def rect_corners(cx, cy, length, width, yaw):
    dx, dy = length / 2, width / 2
    local = np.array([[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    return (R @ local.T).T + np.array([cx, cy])


def sat_overlap(c1, c2):
    """Separating axis test for two convex quads (Nx2 corner arrays)."""
    for corners in (c1, c2):
        for i in range(4):
            p1, p2 = corners[i], corners[(i + 1) % 4]
            edge = p2 - p1
            axis = np.array([-edge[1], edge[0]])
            n = np.linalg.norm(axis)
            if n < 1e-9:
                continue
            axis /= n
            proj1 = c1 @ axis
            proj2 = c2 @ axis
            if proj1.max() < proj2.min() or proj2.max() < proj1.min():
                return False
    return True


def future_agent_boxes_in_ego0(route_dir, frame_ids, idx, meas_cache, k):
    """Boxes at frame idx+k, transformed into ego frame of frame idx. Returns list of (cx,cy,l,w,yaw)."""
    if idx + k >= len(frame_ids):
        return []
    fid_k = frame_ids[idx + k]
    boxes = load_boxes(route_dir, fid_k)
    T0_inv = np.linalg.inv(ego_matrix_of(meas_cache[idx]))
    Tk = ego_matrix_of(meas_cache[idx + k])
    out = []
    for b in boxes:
        if b.get('class') not in ('car', 'walker', 'bicycle', 'truck'):
            continue
        pos_k = np.array(b['position'][:2] + [0.0])  # box position already in ego_k frame (x,y,z)
        # box position is in frame-k ego coords; convert to world using Tk, then to frame-0 ego using T0_inv
        p_world = Tk @ np.append(pos_k, 1.0)
        p0 = T0_inv @ p_world
        yaw_k = b.get('yaw', 0.0)
        # rotate yaw from ego_k frame to ego_0 frame: compose rotation parts
        R0_inv = T0_inv[:2, :2]
        Rk = Tk[:2, :2]
        c, s = np.cos(yaw_k), np.sin(yaw_k)
        Rbox_k = np.array([[c, -s], [s, c]])
        Rbox_0 = R0_inv @ Rk @ Rbox_k
        yaw0 = np.arctan2(Rbox_0[1, 0], Rbox_0[0, 0])
        ext = b.get('extent', [2.0, 1.0, 1.0])
        out.append((p0[0], p0[1], 2 * ext[0], 2 * ext[1], yaw0))
    return out


def collision_at_horizon(pred_xy_seq, agent_boxes, k_idx):
    """pred_xy_seq: (3,2) predicted waypoints at 1/2/3s. agent_boxes: list of (cx,cy,l,w,yaw).
    Ego heading approximated as direction of travel between consecutive predicted points."""
    if k_idx == 0:
        prev = np.array([0.0, 0.0])
    else:
        prev = pred_xy_seq[k_idx - 1]
    cur = pred_xy_seq[k_idx]
    d = cur - prev
    yaw = np.arctan2(d[1], d[0]) if np.linalg.norm(d) > 1e-3 else 0.0
    ego_rect = rect_corners(cur[0], cur[1], EGO_LEN, EGO_WID, yaw)
    for (cx, cy, l, w, ayaw) in agent_boxes:
        agent_rect = rect_corners(cx, cy, l, w, ayaw)
        if sat_overlap(ego_rect, agent_rect):
            return True
    return False


def l2_errors(pred, gt):
    """pred, gt: (N,3,2) -> per-horizon L2 (N,3)"""
    return np.linalg.norm(pred - gt, axis=-1)

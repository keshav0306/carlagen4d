"""Visibility mask for the front-facing BEV target.

A camera-only RGB->BEV model cannot see through buildings or over a hill crest, so those cells must
not be supervised. Three sources of invisibility, all written as IGNORE (255):

  1. horizontal FOV   -- outside the camera's 110 deg cone           (already in make_front_bev)
  2. vertical FOV     -- the near strip under the 71.3 deg vertical cone of the 1024x512 camera
  3. occlusion        -- ray-cast from the camera position:
        static  : the episode's background mesh (bg/assets.npz: buildings, vegetation AND the
                  Ground_ terrain, exported in CARLA world coords) via an Open3D raycasting scene,
                  so a hill crest occludes what is behind it;
        dynamic : vehicles/walkers from boxes/<frame>.json.gz, as 2D footprints, shadowed radially
                  out to the range where the 2 m camera sees over the object's roof.

Camera: TF++ config camera_pos = [-1.5, 0, 2.0] in the ego frame, fov 110, 1024x512.
Limitation: a cell's target point is taken at the local road height (ego z), so on steep grades the
static test is approximate; the mesh hit itself is exact.
"""
import gzip, json, os
import numpy as np

IGNORE = 255
CAM_POS = np.array([-1.5, 0.0, 2.0])      # ego frame: x fwd, y right, z up
FOV_H, IMG_W, IMG_H = 110.0, 1024, 512
FOV_V = 2 * np.degrees(np.arctan(np.tan(np.radians(FOV_H / 2)) * IMG_H / IMG_W))
DYN = {'car', 'van', 'truck', 'bus', 'motorcycle', 'bicycle', 'walker', 'pedestrian'}

_scenes = {}


def scene_for(episode_dir):
    """Open3D raycasting scene for the episode's background mesh (cached)."""
    if episode_dir not in _scenes:
        import open3d as o3d
        d = np.load(f'{episode_dir}/bg/assets.npz')
        s = o3d.t.geometry.RaycastingScene()
        s.add_triangles(o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(d['v'].astype(np.float32)), o3d.core.Tensor(d['f'].astype(np.uint32))))
        _scenes[episode_dir] = s
    return _scenes[episode_dir]


def cell_grid(h, w, ppm):
    """Metres ahead / to the right of the ego for every cell of the forward-up label."""
    fwd = (np.arange(h)[::-1] + 0.5) / ppm
    lat = (np.arange(w) - w / 2 + 0.5) / ppm
    return np.broadcast_to(fwd[:, None], (h, w)), np.broadcast_to(lat[None, :], (h, w))


def fov_mask(h, w, ppm, fov_h=FOV_H, fov_v=FOV_V):
    """True where the cell is outside the camera's horizontal or vertical cone."""
    f, l = cell_grid(h, w, ppm)
    df, dl, dz = f - CAM_POS[0], l - CAM_POS[1], -CAM_POS[2]
    horiz = np.abs(np.degrees(np.arctan2(dl, np.maximum(df, 1e-6)))) > fov_h / 2
    vert = np.degrees(np.arctan2(-dz, np.hypot(df, dl))) > fov_v / 2      # too close -> below the image
    return horiz | (vert & (df > 0)) | (df <= 0)


def static_occluded(episode_dir, ego_matrix, h, w, ppm, margin=0.75):
    """Cells whose line of sight from the camera is blocked by the background mesh."""
    M = np.asarray(ego_matrix, np.float64)
    f, l = cell_grid(h, w, ppm)
    pts = np.stack([f.ravel(), l.ravel(), np.zeros(f.size)], 1)           # ego frame, road height
    tgt = (np.c_[pts, np.ones(len(pts))] @ M.T)[:, :3]
    cam = (M @ np.r_[CAM_POS, 1.0])[:3]
    d = tgt - cam
    rng = np.linalg.norm(d, axis=1)
    rays = np.c_[np.broadcast_to(cam, d.shape), d / rng[:, None]].astype(np.float32)
    import open3d as o3d
    hit = scene_for(episode_dir).cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
    return (hit < rng - margin).reshape(h, w)


def dynamic_occluded(boxes, h, w, ppm):
    """Cells radially behind a vehicle/walker footprint (the footprint itself stays visible)."""
    f, l = cell_grid(h, w, ppm)
    df, dl = f - CAM_POS[0], l - CAM_POS[1]
    rng = np.hypot(df, dl)
    ang = np.arctan2(dl, df)
    occ = np.zeros((h, w), bool)
    body = np.zeros((h, w), bool)
    for b in boxes:
        if b.get('class') not in DYN:
            continue
        x, y = b['position'][0], b['position'][1]
        ex, ey, yaw = b['extent'][0], b['extent'][1], b['yaw']
        c, s_ = np.cos(yaw), np.sin(yaw)
        cor = np.array([[ex, ey], [ex, -ey], [-ex, -ey], [-ex, ey]])
        pts = np.c_[x + cor[:, 0] * c - cor[:, 1] * s_, y + cor[:, 0] * s_ + cor[:, 1] * c]
        pa = np.arctan2(pts[:, 1] - CAM_POS[1], pts[:, 0] - CAM_POS[0])
        pr = np.hypot(pts[:, 0] - CAM_POS[0], pts[:, 1] - CAM_POS[1])
        if pa.max() - pa.min() > np.pi:                      # wraps behind the camera: skip
            continue
        wedge = (ang >= pa.min()) & (ang <= pa.max())
        # the camera sees over an object of height ht once the sight line clears its top:
        # a ray from height CAM_POS[2] grazing the top at range r_o meets the road at r_o*hc/(hc-ht).
        ht = 2 * b['extent'][2]
        far = np.inf if ht >= CAM_POS[2] - 0.1 else pr.max() * CAM_POS[2] / (CAM_POS[2] - ht)
        occ |= wedge & (rng > pr.max()) & (rng < far)         # shadow between the object and the sight line
        body |= wedge & (rng >= pr.min()) & (rng <= pr.max())
    return occ & ~body


def apply_mask(front, episode_dir, ego_matrix, boxes, ppm, fov_h=FOV_H, static=True, dynamic=True):
    """front: forward-up label from make_front_bev.front_view -> same with occluded cells = IGNORE."""
    h, w = front.shape
    m = fov_mask(h, w, ppm, fov_h)
    if static and episode_dir:
        m |= static_occluded(episode_dir, ego_matrix, h, w, ppm)
    if dynamic and boxes:
        m |= dynamic_occluded(boxes, h, w, ppm)
    out = front.copy()
    out[m] = IGNORE
    return out, m


def load_frame(route_dir, fid):
    with gzip.open(f'{route_dir}measurements/{fid}.json.gz') as fh:
        m = json.load(fh)
    try:
        with gzip.open(f'{route_dir}boxes/{fid}.json.gz') as fh:
            b = json.load(fh)
    except Exception:
        b = []
    return m, b


def episode_of(route_dir, episode_root=None):
    """Episode directory a generated route was collected from (absolute, or relative to episode_root)."""
    try:
        ep = json.load(open(route_dir + 'collect_summary.json')).get('episode_dir')
    except Exception:
        return None
    if ep and not os.path.isabs(ep) and episode_root:
        ep = os.path.join(episode_root, ep)
    return ep


# ── depth-based occlusion, for CARLA stock towns ────────────────────────────────────────
# Generated scenes keep their buildings in the Blender mesh, so CARLA's depth camera there sees
# only the bare road and the mesh raycast above is the right source. In a stock town the opposite
# holds: the buildings ARE in CARLA, so the stored depth map is an exact visibility oracle.
# carla_garage stores depth as uint8 = clip(metres/1000, 0, 0.05) * 20 * 255, i.e. metres/50 * 255
# saturating at 50 m (transfuser_utils.convert_depth) -- the same 50 m we crop to.
DEPTH_MAX_M = 50.0
IMG_W, IMG_H = 1024, 512


def depth_occluded(depth_u8, h, w, ppm, fov_h=FOV_H, margin=1.0, rel=0.12):
    """Cells whose road point is behind the first surface the depth camera sees along that ray."""
    if depth_u8 is None:
        return np.zeros((h, w), bool)
    if depth_u8.ndim == 3:
        depth_u8 = depth_u8[..., 0]
    dh, dw = depth_u8.shape
    metres = depth_u8.astype(np.float32) / 255.0 * DEPTH_MAX_M
    f, l = cell_grid(h, w, ppm)
    x = f - CAM_POS[0]                                  # along the optical axis (camera looks +x)
    y = l - CAM_POS[1]                                  # right
    z = -CAM_POS[2]                                     # road is below the camera
    fx = dw / (2.0 * np.tan(np.radians(fov_h) / 2.0))   # square pixels, principal point centred
    u = np.round(dw / 2.0 + fx * y / np.maximum(x, 1e-6)).astype(int)
    v = np.round(dh / 2.0 + fx * (-z) / np.maximum(x, 1e-6)).astype(int)
    inside = (u >= 0) & (u < dw) & (v >= 0) & (v < dh) & (x > 0)
    seen = np.full((h, w), np.inf, np.float32)
    seen[inside] = metres[v[inside], u[inside]]
    saturated = seen >= DEPTH_MAX_M - 0.2                # nothing within range along that ray
    # The stored depth reads a few percent short of the true ground range, and the error grows with
    # distance (8 m -> 7.84, 25 m -> 24.31, 45 m -> 41.37: uint8 quantisation over 50 m plus the flat
    # road assumption). A fixed margin therefore stripes the far road; scale the tolerance instead.
    return (~saturated) & (seen < x * (1.0 - rel) - margin)


def load_depth(route_dir, fid):
    import cv2
    return cv2.imread(f'{route_dir}depth/{fid}.png', cv2.IMREAD_UNCHANGED)


def apply_mask_depth(front, depth_u8, boxes, ppm, fov_h=FOV_H):
    """Stock-town variant of apply_mask: FOV cone + depth occlusion (buildings are in CARLA here)."""
    h, w = front.shape
    m = fov_mask(h, w, ppm, fov_h)
    m |= depth_occluded(depth_u8, h, w, ppm, fov_h)
    if boxes:
        m |= dynamic_occluded(boxes, h, w, ppm)          # keeps vehicle footprints labelled
    out = front.copy()
    out[m] = IGNORE
    return out, m

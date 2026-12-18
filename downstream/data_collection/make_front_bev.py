"""Derive the camera-visible BEV target (`bev_front/`) from the stored 128x128 m BEV label.

Why: bev_semantics is 256x256 at 2 px/m = 128x128 m centred on the ego, i.e. it includes everything
behind the car and outside the camera cone. A camera-only RGB->BEV model would have to hallucinate
most of it.

Stored-label geometry (verified against boxes/: a car at ego-frame x=+10 m appears at +20 px along
columns, y=+21 m at +42 px along rows):
    column = 128 + 2 * x_forward[m]      row = 128 + 2 * y_right[m]
Output (`bev_front/NNNN.png`), the convention used by mono-BEV work (PON, Translating Images into Maps):
    FWD_M x LAT_M region ahead of the ego, 2 px/m (0.5 m/px), forward = up, ego at bottom centre,
    class ids unchanged, IGNORE (255) wherever the camera cannot see (front_bev_mask.py):
    outside the horizontal/vertical FOV, behind the generated background mesh (generated maps) or
    behind the first surface of the depth camera (CARLA towns), and in the shadow of vehicles.

    python make_front_bev.py                                  # every route under the downstream data root
    python make_front_bev.py --roots <dir> [<dir> ...] --shard 0/4
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import front_bev_mask as FM  # noqa: E402
from downstream.common import splits as S  # noqa: E402
from downstream.common.bev_vis import col  # noqa: E402

PPM = 2.0                      # stored label resolution, unchanged
IGNORE = 255


def front_view(bev, fwd_m, lat_m, fov_deg, ppm=PPM):
    """256x256 ego-centred label -> (fwd_m*ppm) x (2*lat_m*ppm) forward-up crop, FOV-masked."""
    c0 = bev.shape[0] // 2
    nf, nl = int(fwd_m * ppm), int(lat_m * ppm)
    crop = bev[c0 - nl:c0 + nl, c0:c0 + nf]              # rows = lateral (right +), cols = forward
    out = np.rot90(crop, k=1).copy()                     # forward up, ego bottom centre, left on the left
    h, w = out.shape                                     # h = fwd_m*ppm, w = 2*lat_m*ppm
    fwd = (np.arange(h)[::-1] + 0.5) / ppm               # metres ahead per row
    lat = (np.arange(w) - w / 2 + 0.5) / ppm             # metres right per column
    ang = np.abs(np.degrees(np.arctan2(lat[None, :], np.maximum(fwd[:, None], 1e-6))))
    out[ang > fov_deg / 2.0] = IGNORE                    # outside the camera cone: ignore, not "unlabeled"
    return out


def process_route(rd, a, meta_base):
    rd = rd.rstrip('/') + '/'
    srcs = [('bev_semantics', 'bev_front')] + ([('bev_semantics_augmented', 'bev_front_augmented')] if a.augmented else [])
    # Occlusion needs the episode's background mesh (buildings + terrain). CARLA towns have no such
    # mesh, but their buildings are in CARLA, so the stored depth camera is the visibility oracle there.
    ep = FM.episode_of(rd, a.episode_root) if a.mask else None
    has_mesh = bool(ep and os.path.isfile(f'{ep}/bg/assets.npz'))
    has_depth = bool(not has_mesh and os.path.isdir(rd + 'depth'))
    wrote = 0
    for src, dst in srcs:
        if not os.path.isdir(rd + src):
            continue
        os.makedirs(rd + dst, exist_ok=True)
        for name in sorted(os.listdir(rd + src)):
            if not name.endswith('.png'):
                continue
            bev = cv2.imread(f'{rd}{src}/{name}', cv2.IMREAD_UNCHANGED)
            if bev is None:
                continue
            out = front_view(bev, a.fwd, a.lat, a.fov)
            if a.mask:
                fid = name.split('.')[0]
                try:
                    m, boxes = FM.load_frame(rd, fid)
                    if has_depth:
                        dsrc = 'depth_augmented' if src.endswith('_augmented') else 'depth'
                        d = cv2.imread(f'{rd}{dsrc}/{fid}.png', cv2.IMREAD_UNCHANGED)
                        out, _ = FM.apply_mask_depth(out, d, boxes, PPM, fov_h=a.fov)
                    else:
                        out, _ = FM.apply_mask(out, ep if has_mesh else None, m['ego_matrix'],
                                               boxes, PPM, fov_h=a.fov, static=has_mesh)
                except Exception as exc:                       # a frame without measurements: FOV only
                    print(f'  {rd}{fid}: mask skipped ({type(exc).__name__})', flush=True)
            cv2.imwrite(f'{rd}{dst}/{name}', out)
            wrote += 1
    meta = dict(meta_base, mask=(('fov+occlusion' if has_mesh else 'fov+depth' if has_depth else 'fov')
                                 if a.mask else 'fov_horizontal_only'))
    json.dump(meta, open(rd + 'bev_front_meta.json', 'w'), indent=1)
    return wrote


def write_sample(rd, a):
    rd = rd.rstrip('/') + '/'
    fids = sorted(n.split('.')[0] for n in os.listdir(rd + 'rgb') if n.endswith('.jpg'))
    if not fids:
        return
    fid = fids[len(fids) // 2]
    rgb = cv2.imread(f'{rd}rgb/{fid}.jpg')
    full = cv2.imread(f'{rd}bev_semantics/{fid}.png', cv2.IMREAD_UNCHANGED)
    fr = cv2.imread(f'{rd}bev_front/{fid}.png', cv2.IMREAD_UNCHANGED)
    if rgb is None or full is None or fr is None:
        return
    H = rgb.shape[0]
    fullc = cv2.resize(col(np.rot90(full, k=1)), (H, H), interpolation=cv2.INTER_NEAREST)
    frc = cv2.resize(col(fr), (H, H), interpolation=cv2.INTER_NEAREST)
    os.makedirs(a.samples, exist_ok=True)
    cv2.imwrite(os.path.join(a.samples, f'{os.path.basename(rd.rstrip("/"))}__{fid}.jpg'), np.hstack([rgb, fullc, frc]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--roots', nargs='*', default=[S.HAND_ROOT, S.GEN_ROOT], help='directories searched for route dirs')
    ap.add_argument('--episode-root', default=S.EPISODE_ROOT, help='resolves relative episode_dir entries')
    ap.add_argument('--routes', type=int, default=0, help='limit routes per root (0 = all)')
    ap.add_argument('--fwd', type=float, default=50.0)
    ap.add_argument('--lat', type=float, default=25.0)
    ap.add_argument('--fov', type=float, default=110.0, help='camera horizontal FOV')
    ap.add_argument('--no-mask', dest='mask', action='store_false', help='horizontal FOV cone only')
    ap.add_argument('--no-augmented', dest='augmented', action='store_false')
    ap.add_argument('--shard', default='0/1', help='i/n: process only routes i, i+n, i+2n ... (parallel passes)')
    ap.add_argument('--samples', default=None, help='write side-by-side RGB | BEV | bev_front images for the first routes here')
    a = ap.parse_args()

    meta_base = {'fwd_m': a.fwd, 'lat_m': a.lat, 'fov_deg': a.fov, 'pixels_per_meter': PPM, 'ignore_index': IGNORE,
                 'shape': [int(a.fwd * PPM), int(2 * a.lat * PPM)], 'layout': 'forward=up, ego at bottom centre'}
    si, sn = (int(x) for x in a.shard.split('/'))
    n_routes = n_frames = 0
    for root in a.roots:
        rds = S.find_route_dirs(root)
        if a.routes:
            rds = rds[:a.routes]
        for rd in rds[si::sn]:
            n_frames += process_route(rd, a, meta_base)
            n_routes += 1
            if a.samples and n_routes <= 6:
                write_sample(rd, a)
    print(f'bev_front written for {n_routes} routes, {n_frames} label images; geometry {meta_base}')


if __name__ == '__main__':
    main()

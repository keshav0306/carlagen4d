"""Self-verification checks for one LCTGen sample. LCTGen has no .xodr, so the checks are
geometric checks on the retrieved Waymo map + generated agents, plus the descriptor / prompt match.
"""
import math
import numpy as np
from shapely.geometry import Polygon

LANE_HALF_WIDTH = 2.0     # m, brief: "distance to nearest lane centreline <= half lane width, ~2 m"
DIST_INTERVAL = 5.0       # m per index in descriptor dim 4 (lctgen.inference.utils.map_dict_to_vec)
DESC_NAMES = ['same', 'opp', 'up', 'down', 'dist', 'ego']


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def nearest_center_dist(p, center_segs):
    return min(_seg_dist(np.asarray(p, float), s[:2], s[2:4]) for s in center_segs)


def agent_polygon(ag):
    L, W, h = ag['length'], ag['width'], ag['heading']
    c, s = math.cos(h), math.sin(h)
    R = np.array([[c, -s], [s, c]])
    corners = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]]) @ R.T
    return Polygon(corners + np.array([ag['x'], ag['y']]))


def count_legs(center_segs, dist_idx):
    """Heuristic leg count of the retrieved map around the descriptor's intersection centre.
    Centre = (5*dist_idx + 2.5, 0) in the ego frame (ego at origin, heading +x). For each of the four
    sectors E/N/W/S (+-45 deg) count lane-centre segments 12-40 m from the centre whose direction is within
    30 deg of the sector's radial axis (mod 180); a sector with >= 3 such segments is a leg.
    Returns (n_legs, per-sector counts) or (None, None) when the descriptor says 'no intersection'."""
    if dist_idx < 0:
        return None, None
    cx, cy = DIST_INTERVAL * dist_idx + DIST_INTERVAL / 2, 0.0
    sector_axes = [0.0, math.pi / 2, math.pi, -math.pi / 2]
    counts = [0, 0, 0, 0]
    for s in center_segs:
        mx, my = (s[0] + s[2]) / 2 - cx, (s[1] + s[3]) / 2 - cy
        r = math.hypot(mx, my)
        if not (12.0 <= r <= 40.0):
            continue
        ang = math.atan2(my, mx)
        d = math.atan2(s[3] - s[1], s[2] - s[0])
        for k, ax in enumerate(sector_axes):
            da = abs((ang - ax + math.pi) % (2 * math.pi) - math.pi)
            if da <= math.pi / 4:
                dd = abs((d - ax + math.pi / 2) % math.pi - math.pi / 2)
                if dd <= math.radians(30):
                    counts[k] += 1
    return sum(1 for c in counts if c >= 3), counts


def verify(sample, center_segs, polylines, expect):
    """sample: dict with requested/retrieved descriptors, structured rep, agents (with trajectory)."""
    req, got = np.asarray(sample['requested_descriptor']), np.asarray(sample['retrieved_descriptor'])
    checks = {}

    # (a) descriptor match per dim
    per_dim = {n: bool(r == g) for n, r, g in zip(DESC_NAMES, req, got)}
    w = np.ones(6); w[4] = 0 if req[2] + req[3] == 0 else 1     # same weighting as map_vec_distance
    l1 = int(np.abs(req - got).sum()); l1w = int((np.abs(req - got) * w).sum())
    checks['descriptor_match'] = {'pass': all(per_dim.values()), 'per_dim': per_dim, 'L1': l1, 'L1_weighted': l1w,
                                  'detail': f'req {req.tolist()} got {got.tolist()} L1={l1} (weighted {l1w})'}

    # (b) agent count = structured representation count
    n_req, n_out = len(sample['agent_vectors']), len(sample['agents'])
    checks['agent_count'] = {'pass': n_req == n_out, 'detail': f'structured rep {n_req} agents, generator output {n_out}'
                             + ('' if n_req == n_out else ' (PostProcess REMOVE_COLLISION drops overlapping proposals)')}

    # (c) every initial position on a lane
    dists = [nearest_center_dist((a['x'], a['y']), center_segs) for a in sample['agents']]
    checks['on_lane'] = {'pass': all(d <= LANE_HALF_WIDTH for d in dists),
                         'detail': f'max dist to nearest lane-centre segment {max(dists):.2f} m (limit {LANE_HALF_WIDTH} m)' if dists else 'no agents'}

    # (d) no overlapping boxes at t=0
    polys = [agent_polygon(a) for a in sample['agents']]
    overlaps = [(i, j) for i in range(len(polys)) for j in range(i + 1, len(polys)) if polys[i].intersects(polys[j])]
    checks['no_overlap_t0'] = {'pass': len(overlaps) == 0, 'detail': f'{len(overlaps)} overlapping pairs {overlaps[:5]}'}

    # (e) trajectories finite and inside the map extent
    pts = np.array([p for pl in polylines for p in pl['points']])
    x0, y0 = pts.min(0) - 5; x1, y1 = pts.max(0) + 5
    traj = np.array([a['trajectory'] for a in sample['agents']])           # (N, T, 2)
    finite = bool(np.isfinite(traj).all())
    inside = bool(((traj[..., 0] >= x0) & (traj[..., 0] <= x1) & (traj[..., 1] >= y0) & (traj[..., 1] <= y1)).all()) if finite else False
    n_out_pts = int((~((traj[..., 0] >= x0) & (traj[..., 0] <= x1) & (traj[..., 1] >= y0) & (traj[..., 1] <= y1))).sum()) if finite else -1
    checks['traj_finite_in_extent'] = {'pass': finite and inside,
                                       'detail': f'finite={finite}, {n_out_pts} of {traj.shape[0]*traj.shape[1]} points outside map extent (+5 m pad) x[{x0:.0f},{x1:.0f}] y[{y0:.0f},{y1:.0f}]'}

    # (f) prompt match: lanes per approach and legs of the retrieved map vs what the prompt asked for.
    # No ground-truth `expect` for a prompt file that wasn't hand-authored with one -> N/A, not a crash.
    if not expect:
        checks['prompt_match'] = {'pass': None, 'detail': 'N/A: no ground-truth "expect" for this prompt (structural checks above still apply)'}
        return checks
    n_legs, sector_counts = count_legs(center_segs, int(got[4]))
    lanes_ok = (got[0] == expect['same']) and (got[1] == expect['opp'])
    inter_ok = (got[4] >= 0) == bool(expect['intersection'])
    legs_ok = (n_legs == expect['legs']) if expect['intersection'] else (n_legs is None)
    special = expect.get('special')
    parts = [f"lanes same/opp asked {expect['same']}/{expect['opp']} got {int(got[0])}/{int(got[1])} -> {'ok' if lanes_ok else 'MISMATCH'}",
             f"intersection asked {expect['intersection']} got {bool(got[4] >= 0)} -> {'ok' if inter_ok else 'MISMATCH'}",
             f"legs asked {expect['legs']} got {n_legs} (sector counts {sector_counts}) -> {'ok' if legs_ok else 'MISMATCH'}"]
    if special:
        parts.append(f"'{special}' not expressible in the 6-D descriptor / Waymo-clip library -> MISMATCH")
    checks['prompt_match'] = {'pass': bool(lanes_ok and inter_ok and legs_ok and not special), 'legs': n_legs,
                              'sector_counts': sector_counts, 'detail': '; '.join(parts)}
    return checks

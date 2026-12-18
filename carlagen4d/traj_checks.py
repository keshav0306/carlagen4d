"""
traj_checks.py — is a planned trajectory drivable (walkable) where it is planned?

A generated OpenDRIVE map only has a surface where it has lanes: an actor sent
across empty space falls through the world (a pipeline render showed the ego at
z = -3200 m). The TrajectoryAgent's verify tool used to accept any trajectory that
merely executed, so these checks gate acceptance:

  surface   every waypoint, and the straight path between consecutive waypoints
            (sampled every SAMPLE_M, which is what the executor drives), lies on a
            lane type the actor may use — vehicles on driving lanes, cyclists also
            on bike lanes, shoulders and sidewalks, pedestrians also on sidewalks
  gaps      consecutive waypoints no further apart than MAX_GAP_M (larger jumps
            are driven as straight lines through whatever lies between)
  start     the first waypoint is at the actor's spawn point (a plan that begins
            behind the spawned actor makes the controller turn back to reach it)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

SAMPLE_M = 1.0
MAX_GAP_M = 5.0
START_TOLERANCE_M = 4.0
EDGE_MARGIN_M = 0.4

_PEDESTRIAN = ("pedestrian", "walker")
_CYCLIST = ("two_wheeler", "bicycle", "bike", "cyclist", "motorcycle")


def allowed_lane_types(asset_type: str):
    """carla.LaneType mask an actor of this type may occupy."""
    import carla
    t = (asset_type or "vehicle").lower()
    lt = carla.LaneType
    if any(k in t for k in _PEDESTRIAN):
        # sidewalks, and the road itself (crossing it is the usual scenario)
        return lt.Sidewalk | lt.Driving | lt.Shoulder | lt.Biking | lt.Parking | lt.Border
    if any(k in t for k in _CYCLIST):
        # sidewalks are real surface and the placer does start cyclists there;
        # excluding them rejected a cyclist's own spawn lane (5 rejections, 517 s)
        return lt.Driving | lt.Biking | lt.Shoulder | lt.Sidewalk
    return lt.Driving | lt.Bidirectional | lt.Entry | lt.Exit | lt.OnRamp | lt.OffRamp


def _loc(item):
    if isinstance(item, (tuple, list)):
        item = item[0]
    return item.transform.location if hasattr(item, "transform") else item


def _on_surface(wmap, loc, mask) -> Tuple[bool, Optional[Any], float]:
    """(inside an allowed lane?, nearest allowed-lane waypoint, distance to its centre)."""
    import carla
    wp = wmap.get_waypoint(carla.Location(x=loc.x, y=loc.y, z=loc.z), project_to_road=True, lane_type=mask)
    if wp is None:
        return False, None, float("inf")
    c = wp.transform.location
    d = math.hypot(c.x - loc.x, c.y - loc.y)
    return d <= wp.lane_width / 2.0 + EDGE_MARGIN_M, wp, d


def check_trajectory(wmap, trajectory: List, asset_type: str = "vehicle",
                     start_waypoint=None) -> Dict[str, Any]:
    """Return {ok, n_waypoints, n_samples, offroad, gaps, start_offset_m, issues[]}."""
    import carla
    mask = allowed_lane_types(asset_type)
    locs = [_loc(it) for it in trajectory or []]
    out: Dict[str, Any] = {"ok": True, "n_waypoints": len(locs), "offroad": [], "gaps": [],
                           "start_offset_m": None, "n_samples": 0, "issues": []}
    if not locs:
        out.update(ok=False, issues=["the trajectory is empty"])
        return out

    if start_waypoint is not None:
        s = start_waypoint.transform.location
        out["start_offset_m"] = round(math.hypot(locs[0].x - s.x, locs[0].y - s.y), 2)
        if out["start_offset_m"] > START_TOLERANCE_M:
            out["issues"].append(
                f"the trajectory starts {out['start_offset_m']} m from the actor's spawn point "
                f"({s.x:.1f}, {s.y:.1f}); it must begin at ctx.start_waypoint — a plan that starts "
                f"behind the spawned actor makes it turn back and leave the road")

    seen = set()
    for i, loc in enumerate(locs):
        samples = [(i, 0.0, loc)]
        if i + 1 < len(locs):
            nxt = locs[i + 1]
            d = math.hypot(nxt.x - loc.x, nxt.y - loc.y)
            if d > MAX_GAP_M:
                out["gaps"].append({"index": i, "gap_m": round(d, 2)})
            n = int(d // SAMPLE_M)
            for k in range(1, n + 1):
                r = k / (n + 1)
                samples.append((i, round(r * d, 1), carla.Location(x=loc.x + r * (nxt.x - loc.x),
                                                                   y=loc.y + r * (nxt.y - loc.y),
                                                                   z=loc.z + r * (nxt.z - loc.z))))
        for idx, along, p in samples:
            out["n_samples"] += 1
            ok, wp, dist = _on_surface(wmap, p, mask)
            if ok:
                continue
            key = (round(p.x, 1), round(p.y, 1))
            if key in seen:
                continue
            seen.add(key)
            anything = wmap.get_waypoint(p, project_to_road=False, lane_type=carla.LaneType.Any)
            out["offroad"].append({
                "waypoint_index": idx, "metres_after_waypoint": along, "x": round(p.x, 2), "y": round(p.y, 2),
                "here": (str(anything.lane_type) if anything is not None else "no lane (empty space)"),
                "nearest_allowed": (None if wp is None else
                                    {"road_id": wp.road_id, "lane_id": wp.lane_id, "lane_type": str(wp.lane_type),
                                     "distance_m": round(dist, 2)}),
            })

    if out["offroad"]:
        out["issues"].append(f"{len(out['offroad'])} point(s) of the path leave the surface a "
                             f"{asset_type or 'vehicle'} may use")
    if out["gaps"]:
        out["issues"].append(f"{len(out['gaps'])} jump(s) longer than {MAX_GAP_M} m between consecutive waypoints")
    out["ok"] = not out["issues"]
    return out


def format_rejection(report: Dict[str, Any], asset_type: str, limit: int = 8) -> str:
    """Actionable tool result for the agent."""
    lines = [f"REJECTED — the trajectory is not on the {'walkable' if any(k in (asset_type or '').lower() for k in _PEDESTRIAN) else 'drivable'} "
             f"surface ({report['n_waypoints']} waypoints, {report['n_samples']} points checked). Fix the code, "
             f"re-submit, and verify again:"]
    lines += [f"  • {m}" for m in report["issues"]]
    for o in report["offroad"][:limit]:
        near = o["nearest_allowed"]
        lines.append(f"    - after waypoint {o['waypoint_index']} (+{o['metres_after_waypoint']} m) at ({o['x']}, {o['y']}): "
                     f"{o['here']}" + (f"; nearest allowed lane road {near['road_id']} lane {near['lane_id']} "
                                       f"({near['lane_type']}) {near['distance_m']} m away" if near else ""))
    if len(report["offroad"]) > limit:
        lines.append(f"    - … {len(report['offroad']) - limit} more")
    for g in report["gaps"][:4]:
        lines.append(f"    - waypoint {g['index']} → {g['index'] + 1} jumps {g['gap_m']} m")
    lines.append("  Build paths from map waypoints (ctx.start_waypoint, waypoint.next(), get_left_lane()/"
                 "get_right_lane(), junction lane waypoints) rather than raw coordinate offsets, keep "
                 f"consecutive points ≤ {MAX_GAP_M} m apart, and start at ctx.start_waypoint.")
    return "\n".join(lines)

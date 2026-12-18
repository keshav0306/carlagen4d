"""ambient_traffic.py — a small deterministic traffic layer for generated maps.

The foreground planner is expensive and has five scenario prompts, so it supplies the rare
interaction and nothing else: a typical episode is the ego plus one or two scripted actors on an
otherwise empty town. That teaches an unrealistically permissive policy, and it wastes the long
driving tail the routes now carry.

Each ambient vehicle here is given a spawn lane and a route to a goal and follows it with the same
BehaviorAgent + MotionController executors the scripted actors already use, so nothing downstream
changes: they spawn, get labelled in the box files, and render like any other actor.

Why not carla.TrafficManager:
  * TM binds its own port per server, one more thing to leak across a parallel pool;
  * TM actors react to the ego, so two policies evaluated on one episode meet different traffic.
Fixed routes keep an episode byte-identical between runs, which is what a test set needs.

Determinism: everything is drawn from random.Random(seed), and the caller derives the seed from the
episode, so the same episode always gets the same cars in the same places at the same speeds.

    agents = ambient_traffic.plan(world, ego_route, busy_points, n=14, seed=117, speed_limits=...)
    agents_json.extend(agents)        # same schema as foreground.json "agents"
"""
from __future__ import annotations

import math
import os
import random
from typing import Any, Dict, List, Optional, Sequence

# spawn only this close to the ego's route - cars it will never see cost sim time. Overridable because
# 70 m admits parallel and cross streets well outside the camera's view.
CORRIDOR_M = float(os.environ.get("TFPP_AMBIENT_CORRIDOR_M", 70.0))
EXCLUSION_M = 30.0       # ... but never this close to the ego start or a scripted actor
MIN_SEP_M = 12.0         # between two ambient spawns, so they do not spawn inside one another
ROUTE_M = 600.0          # long enough that an ambient car does not run out of route mid-episode
STEP_M = 2.0             # route sampling, matching the ego route
LANE_SAMPLE_M = 8.0      # spacing of candidate spawn waypoints
SPEED_FRACTION = 0.72    # same convention as the TF++ expert: target = 0.72 x posted limit
SPEED_JITTER = (0.82, 1.04)
START_DELAY_S = (0.0, 8.0)
MIN_SPEED_MPS = 3.0
GRP_RESOLUTION_M = 2.0   # must equal carla_manager's GlobalRoutePlanner sampling_resolution


def _sample_points(route) -> List[Any]:
    """Locations along the ego route, used for the corridor test."""
    out = []
    for item in route:
        wp = item[0] if isinstance(item, (tuple, list)) else item
        out.append(wp.transform.location)
    return out


def _near(loc, points: Sequence[Any], limit: float) -> bool:
    lim2 = limit * limit
    for p in points:
        dx, dy = loc.x - p.x, loc.y - p.y
        if dx * dx + dy * dy <= lim2:
            return True
    return False


def _walk(wp, rng: random.Random, length_m: float):
    """Follow the road forward, choosing among the exits at a junction, as an ordinary trip would."""
    out, travelled, seen = [wp], 0.0, {id(wp)}
    cur = wp
    while travelled < length_m:
        nxt = cur.next(STEP_M)
        if not nxt:
            break
        cur = nxt[0] if len(nxt) == 1 else nxt[rng.randrange(len(nxt))]
        if id(cur) in seen:
            break
        seen.add(id(cur))
        out.append(cur)
        travelled += STEP_M
    return out


def _serialize(wp) -> Dict[str, Any]:
    t = wp.transform
    return {"road_id": int(wp.road_id), "lane_id": int(wp.lane_id), "section_id": int(wp.section_id),
            "x": float(t.location.x), "y": float(t.location.y), "z": float(t.location.z),
            "pitch": float(t.rotation.pitch), "yaw": float(t.rotation.yaw), "roll": float(t.rotation.roll),
            "is_junction": bool(wp.is_junction)}


def _blueprints(world, rng: random.Random) -> List[str]:
    """Four-wheeled vehicles from the whole catalogue — the scripted actors only ever use a handful."""
    out = []
    for bp in world.get_blueprint_library().filter("vehicle.*"):
        try:
            if int(bp.get_attribute("number_of_wheels")) != 4:
                continue
        except Exception:
            continue
        out.append(bp.id)
    out.sort()                      # blueprint library order is not stable between runs
    rng.shuffle(out)
    return out


def plan(world, ego_route, busy_points: Sequence[Any], n: int, seed: int,
         speed_limits: Optional[Dict[int, float]] = None,
         corridor_m: float = CORRIDOR_M, exclusion_m: float = EXCLUSION_M) -> List[Dict[str, Any]]:
    """Ambient vehicle agents in the foreground.json schema.

    ego_route     the ego's route, [(waypoint, road_option), ...] or [waypoint, ...]
    busy_points   locations to stay away from: the ego spawn and every scripted actor spawn
    speed_limits  road_id -> km/h (from xodr_markings.road_speed_limits); missing roads fall back
    """
    if n <= 0:
        return []
    rng = random.Random(seed)
    cmap = world.get_map()
    route_pts = _sample_points(ego_route)
    if not route_pts:
        return []
    # Optionally only populate the first stretch of the route. A short clip covers a fraction of a
    # route that carries a long driving tail, so cars spread along all of it are mostly never seen.
    horizon = os.environ.get("TFPP_AMBIENT_HORIZON_M")
    if horizon:
        limit, run, kept = float(horizon), 0.0, [route_pts[0]]
        for a, b in zip(route_pts, route_pts[1:]):
            run += math.hypot(b.x - a.x, b.y - a.y)
            if run > limit:
                break
            kept.append(b)
        route_pts = kept
    ego0 = route_pts[0]

    # Candidates come from the same GlobalRoutePlanner graph the spawner uses. carla_manager.spawn_agent
    # resolves start_distance_along_lane as an INDEX into that planner's 2 m lane path, ordered in the
    # lane's travel direction. Passing a waypoint's `s` instead (metres along the road reference line,
    # which ignores travel direction) spawned cars away from their route start and, on lanes driving
    # against increasing s, facing backwards - they then cut across traffic to reach the route.
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    grp = GlobalRoutePlanner(cmap, sampling_resolution=GRP_RESOLUTION_M)
    driving = __import__("carla").LaneType.Driving
    keep = []                                          # (waypoint, road, section, lane, index)
    stride = max(1, int(round(LANE_SAMPLE_M / GRP_RESOLUTION_M)))
    for road_id, sections in grp._road_id_to_edge.items():
        for section_id, lanes in sections.items():
            for lane_id, edge in lanes.items():
                path = grp._graph.edges[edge].get("path") or []
                for i in range(0, len(path), stride):
                    w = path[i]
                    if w.lane_type != driving or w.is_junction:
                        continue
                    loc = w.transform.location
                    if _near(loc, route_pts, corridor_m) and not _near(loc, busy_points, exclusion_m):
                        keep.append((w, int(road_id), int(section_id), int(lane_id), i))
    rng.shuffle(keep)

    bps = _blueprints(world, rng)
    if not bps:
        return []

    chosen, agents = [], []
    for wp, road_id, section_id, lane_id, path_index in keep:
        if len(agents) >= n:
            break
        loc = wp.transform.location
        if _near(loc, chosen, MIN_SEP_M):
            continue
        traj = _walk(wp, rng, ROUTE_M)
        if len(traj) < 20:                       # a stub route would strand the car almost immediately
            continue
        kmh = (speed_limits or {}).get(int(wp.road_id))
        base = (kmh / 3.6) if kmh else 8.33
        speed = max(MIN_SPEED_MPS, SPEED_FRACTION * base * rng.uniform(*SPEED_JITTER))
        agents.append({
            "type": "vehicle",
            "is_ego": False,
            "ambient": True,                     # excluded from the scenario-interaction gates
            "blueprint": bps[len(agents) % len(bps)],
            # the planner-graph key and path index, exactly as spawn_agent looks them up
            "start_road_id": road_id,
            "start_lane_id": lane_id,
            "start_section_id": section_id,
            "start_distance_along_lane": path_index,
            "motion_description": "ambient traffic: follows its own route at the posted speed",
            "trajectory": [{"waypoint": _serialize(w), "road_option": 4} for w in traj],
            "motion": {
                "speed_profile": [{"from_waypoint": 0, "speed_mps": round(speed, 2)}],
                "max_accel_mps2": 2.5,
                "max_decel_mps2": 5.0,
                "start": {"delay_s": round(rng.uniform(*START_DELAY_S), 1), "trigger": None},
                "stops": [],
                "end_behavior": "continue",
                # unlike a scripted actor, ambient traffic queues behind whatever is in front and
                # stops at red lights — that is what makes a populated town look populated
                "reactive": {"vehicles": True, "pedestrians": True, "traffic_lights": True},
                "lights": [],
            },
        })
        chosen.append(loc)
        print(f"[ambient]   car {len(agents)}: road {road_id} lane {lane_id} "
              f"{math.hypot(loc.x - ego0.x, loc.y - ego0.y):.0f} m from ego start, "
              f"{speed:.1f} m/s, route {len(traj) * STEP_M:.0f} m", flush=True)
    return agents

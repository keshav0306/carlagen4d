from __future__ import annotations

import base64
import concurrent.futures
import inspect
import io
import json
import math
import os
import textwrap
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

import carla
import sys
sys.path.append("carla_manager")
from carla_manager import CARLAManager, CARLAConfig
from agents.navigation.global_route_planner import GlobalRoutePlanner


# ─────────────────────────────────────────────────────────────────────────────
# Asset type literals
# ─────────────────────────────────────────────────────────────────────────────
ASSET_TYPES = {"vehicle", "ambulance", "police", "firetruck", "two_wheeler", "pedestrian"}


# ─────────────────────────────────────────────────────────────────────────────
# TrajectoryContext
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class TrajectoryContext:
    world: Any                   # carla.World
    wmap: Any                    # carla.Map
    grp: Any                     # GlobalRoutePlanner
    road_id: int
    lane_id: int
    section_id: int
    waypoint_index: int
    start_waypoint: Any          # carla.Waypoint
    ego_waypoint: Any            # carla.Waypoint
    compressed_graph: Dict

# ─────────────────────────────────────────────────────────────────────────────
# TrajectoryUtils  (injected into generated functions)
# ─────────────────────────────────────────────────────────────────────────────
 
# Canonical API reference injected verbatim into every prompt so the LLM
# cannot hallucinate parameter names.
TRAJECTORY_UTILS_API = """
TrajectoryUtils API — use EXACTLY these signatures:
 
  TrajectoryUtils.follow_lane(ctx, start_wp, n_waypoints, step=2.0)
      ctx        : TrajectoryContext
      start_wp   : carla.Waypoint
      n_waypoints: int   — number of steps to advance
      step       : float — metres between steps (default 2.0)
      returns    : List[Tuple[carla.Waypoint, RoadOption.LANEFOLLOW]]
 
  TrajectoryUtils.junction_turn(ctx, start_wp, turn, after_m=30.0, step=2.0)
      start_wp : carla.Waypoint on the approach lane (e.g. ctx.start_waypoint)
      turn     : "left" | "right" | "straight" | "u-turn"
      after_m  : metres to keep following the exit lane after the junction
      returns  : List[Tuple[carla.Waypoint, RoadOption]] — follows the lane to the next junction,
                 through the junction's own connecting lane for that manoeuvre (the lane geometry
                 CARLA drives, no corner cutting), then along the exit lane. Raises ValueError listing
                 the manoeuvres that junction offers if `turn` is not one of them.
      Use it for every junction turn instead of building turn geometry by hand; chain calls for
      several junctions (pass the last waypoint of the previous result as start_wp).

  TrajectoryUtils.route_between(ctx, origin_loc, dest_loc)
      origin_loc / dest_loc : carla.Location
      returns : List[Tuple[carla.Waypoint, RoadOption]]
 
  TrajectoryUtils.get_waypoints_on_lane(ctx, road_id, lane_id, section_id=0)
      returns : List[carla.Waypoint]
 
  TrajectoryUtils.loop(trajectory, n_repeats)
      returns : List[Tuple[carla.Waypoint, RoadOption]]
 
  TrajectoryUtils.interpolate_circle(ctx, center, radius, n_points, z=None)
      center  : carla.Location
      radius  : float (metres)
      n_points: int
      z       : float or None
      returns : List[Tuple[carla.Waypoint, RoadOption.LANEFOLLOW]]
 
IMPORTANT: parameter names are positional-friendly — always pass by position
or use the exact keyword names shown above.  Do not invent aliases like
'num_waypoints', 'distance', 'step_distance', 'num_steps', etc.
""".strip()
 
 
class TrajectoryUtils:
    """
    Utility helpers injected into generated trajectory functions.
    All methods accept **kwargs so that minor LLM parameter-name hallucinations
    are caught with a clear error rather than a cryptic TypeError.
    """
 
    @staticmethod
    def follow_lane(ctx, start_wp, n_waypoints=None, step=2.0, **kwargs):
        """
        Advance along the current lane from start_wp.
        Signature: follow_lane(ctx, start_wp, n_waypoints, step=2.0)
        """
        # Surface any bad kwargs immediately with an actionable message
        bad = set(kwargs.keys()) - set()
        if bad:
            raise TypeError(
                f"TrajectoryUtils.follow_lane() received unexpected keyword "
                f"argument(s): {bad}. "
                f"Valid signature: follow_lane(ctx, start_wp, n_waypoints, step=2.0)"
            )
        if n_waypoints is None:
            raise TypeError(
                "TrajectoryUtils.follow_lane() missing required argument: 'n_waypoints' (int)"
            )
        from agents.navigation.local_planner import RoadOption
        trajectory, current = [], start_wp
        for _ in range(int(n_waypoints)):
            nexts = current.next(float(step))
            if not nexts:
                break
            current = TrajectoryUtils._straightest(current, nexts)
            trajectory.append((current, RoadOption.LANEFOLLOW))
        return trajectory

    @staticmethod
    def _straightest(current, candidates):
        """At a branch, continue along the successor whose heading changes least.

        waypoint.next() lists branches in no meaningful order; taking [0] turned a
        "follow the lane" onto a junction's U-turn connector instead of straight on."""
        if len(candidates) == 1:
            return candidates[0]
        yaw = current.transform.rotation.yaw
        return min(candidates, key=lambda w: abs((w.transform.rotation.yaw - yaw + 180.0) % 360.0 - 180.0))
 
    @staticmethod
    def junction_turn(ctx, start_wp, turn, after_m=30.0, step=2.0, max_approach_m=300.0, **kwargs):
        """Signature: junction_turn(ctx, start_wp, turn, after_m=30.0, step=2.0)"""
        if kwargs:
            raise TypeError(f"TrajectoryUtils.junction_turn() unexpected kwargs: {set(kwargs)}. "
                            f"Signature: junction_turn(ctx, start_wp, turn, after_m=30.0, step=2.0)")
        from agents.navigation.local_planner import RoadOption
        turn = str(turn).lower().replace("_", "-")
        if turn not in ("left", "right", "straight", "u-turn"):
            raise ValueError('turn must be "left", "right", "straight" or "u-turn"')
        step = float(step)

        def wrap(a):
            return (a + 180.0) % 360.0 - 180.0

        def classify(delta):
            if abs(delta) < 30:
                return "straight"
            if abs(delta) > 150:
                return "u-turn"
            return "right" if delta > 0 else "left"   # CARLA yaw grows clockwise seen from above

        traj, cur, travelled = [(start_wp, RoadOption.LANEFOLLOW)], start_wp, 0.0
        if cur.is_junction:
            raise ValueError("start_wp is inside a junction; start on the approach lane before it")
        while True:
            nxts = cur.next(step)
            if not nxts:
                raise ValueError(f"the lane ends after {travelled:.0f} m without reaching a junction")
            if any(n.is_junction for n in nxts):
                break
            cur = TrajectoryUtils._straightest(cur, nxts)
            traj.append((cur, RoadOption.LANEFOLLOW))
            travelled += step
            if travelled > max_approach_m:
                raise ValueError(f"no junction within {max_approach_m:.0f} m along this lane")
        approach_yaw = cur.transform.rotation.yaw
        options = {}
        for first in [n for n in nxts if n.is_junction]:
            seg, w = [first], first
            for _ in range(int(120 / step)):
                nn = w.next(step)
                if not nn:
                    break
                w = TrajectoryUtils._straightest(w, nn)
                seg.append(w)
                if not w.is_junction:
                    break
            if seg[-1].is_junction:
                continue
            kind = classify(wrap(seg[-1].transform.rotation.yaw - approach_yaw))
            # several connectors of one kind (e.g. two exit lanes): keep the one ending closest to the ego lane side
            options.setdefault(kind, seg)
        if turn not in options:
            raise ValueError(f"junction {nxts[0].get_junction().id if nxts[0].is_junction else '?'} offers "
                             f"{sorted(options)} from this lane, not {turn!r}")
        opt = {"left": RoadOption.LEFT, "right": RoadOption.RIGHT, "straight": RoadOption.STRAIGHT,
               "u-turn": RoadOption.LEFT}[turn]
        seg = options[turn]
        traj += [(w, opt) for w in seg[:-1]]
        cur = seg[-1]
        traj.append((cur, RoadOption.LANEFOLLOW))
        for _ in range(int(float(after_m) / step)):
            nn = cur.next(step)
            if not nn:
                break
            cur = TrajectoryUtils._straightest(cur, nn)
            if cur.is_junction:
                break
            traj.append((cur, RoadOption.LANEFOLLOW))
        return traj

    @staticmethod
    def route_between(ctx, origin_loc, dest_loc, **kwargs):
        """Signature: route_between(ctx, origin_loc, dest_loc)"""
        if kwargs:
            raise TypeError(
                f"TrajectoryUtils.route_between() unexpected kwargs: {set(kwargs)}. "
                f"Signature: route_between(ctx, origin_loc, dest_loc)"
            )
        return ctx.grp.trace_route(origin_loc, dest_loc)
 
    @staticmethod
    def get_waypoints_on_lane(ctx, road_id, lane_id, section_id=0, **kwargs):
        """Signature: get_waypoints_on_lane(ctx, road_id, lane_id, section_id=0)"""
        if kwargs:
            raise TypeError(
                f"TrajectoryUtils.get_waypoints_on_lane() unexpected kwargs: {set(kwargs)}. "
                f"Signature: get_waypoints_on_lane(ctx, road_id, lane_id, section_id=0)"
            )
        try:
            n1, n2 = ctx.grp._road_id_to_edge[road_id][section_id][lane_id]
            edge = ctx.grp._graph.edges[n1, n2]
            return [edge["entry_waypoint"]] + edge["path"] + [edge["exit_waypoint"]]
        except KeyError:
            return []
 
    @staticmethod
    def loop(trajectory, n_repeats, **kwargs):
        """Signature: loop(trajectory, n_repeats)"""
        if kwargs:
            raise TypeError(
                f"TrajectoryUtils.loop() unexpected kwargs: {set(kwargs)}. "
                f"Signature: loop(trajectory, n_repeats)"
            )
        return list(trajectory) * int(n_repeats)
 
    @staticmethod
    def interpolate_circle(ctx, center, radius, n_points, z=None, **kwargs):
        """
        Signature: interpolate_circle(ctx, center, radius, n_points, z=None)
        center must be a carla.Location.
        """
        if kwargs:
            raise TypeError(
                f"TrajectoryUtils.interpolate_circle() unexpected kwargs: {set(kwargs)}. "
                f"Signature: interpolate_circle(ctx, center, radius, n_points, z=None)"
            )
        import carla
        from agents.navigation.local_planner import RoadOption
        trajectory, z_val = [], (z if z is not None else center.z)
        for i in range(int(n_points)):
            angle = 2 * math.pi * i / int(n_points)
            loc = carla.Location(
                x=center.x + float(radius) * math.cos(angle),
                y=center.y + float(radius) * math.sin(angle),
                z=z_val,
            )
            wp = ctx.wmap.get_waypoint(
                loc, project_to_road=True, lane_type=carla.LaneType.Any
            )
            if wp:
                trajectory.append((wp, RoadOption.LANEFOLLOW))
        return trajectory
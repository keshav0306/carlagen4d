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

from base_agent import BaseAgent
from traj_utils import ASSET_TYPES, TrajectoryUtils, TrajectoryContext
from render_utils import render_graph_snapshot, render_placement_bev


# ─────────────────────────────────────────────────────────────────────────────
# AssetPlacerAgent
# ─────────────────────────────────────────────────────────────────────────────
PLACER_SYSTEM = """
You are an expert CARLA autonomous-driving scenario designer.
 
Given a natural-language scenario description and a road graph, your job is to:
1. Explore the road graph using the provided tools.
2. Decide how many actors to spawn, their types, and precise spawn locations.
3. Write a brief high-level motion description for each actor (used by a
   downstream TrajectoryAgent to generate the actual waypoints).
4. Submit a draft plan via `_tool_submit_placement_plan`.
5. Immediately call `_tool_visualise_placement` to see the BEV of all actors.
6. Inspect the image carefully:
   - Are actors on the correct side of the road?
   - Are inter-actor distances realistic (not overlapping, not impossibly far)?
   - Do the spatial relationships match the scenario description?
7. If anything looks wrong, revise road_id / lane_id / waypoint_index values
   and re-submit, then re-visualise.  Repeat until the layout looks correct.
8. Only stop iterating once `_tool_visualise_placement` shows a plausible scene.
 
Actor types allowed: vehicle | ambulance | police | firetruck | two_wheeler | pedestrian
 
Spawn location fields:
  road_id, lane_id, section_id (default 0), waypoint_index (0-based index
  along the lane — 0 = entry, num_waypoints-1 = exit).
 
Rules:
- Always place exactly one ego vehicle (is_ego=true, type="vehicle").
- Ensure actors are spread realistically — different lanes, varied distances.
- When the message lists PLACEMENT SITES, choose from them and submit straight away — the
  topology (arms, relative sides, manoeuvres, spawn indices) is already worked out.
  Otherwise use `_tool_get_graph_snapshot_image` to inspect intersection topology
  BEFORE choosing spawn road_ids.
- Use `_tool_visualise_placement` AFTER submitting to verify the layout.
""".strip()
 
 
class AssetPlacerAgent(BaseAgent):
    """
    Explores the road graph and decides where / what to spawn.
    Returns a placement plan: list of asset descriptors with spawn info
    and a motion_description for the TrajectoryAgent.
    """
 
    def __init__(self, grp, compressed_graph: Dict,
                 model: str = "claude-sonnet-4-6",
                 thinking_budget: Optional[int] = None):
        super().__init__("AssetPlacerAgent", PLACER_SYSTEM, model, thinking_budget)
        self.grp = grp
        self.compressed_graph = compressed_graph
        self._plan: Optional[List[Dict]] = None
 
        self.tools = self.build_tools_from_functions([
            self._tool_get_intersections,
            self._tool_get_road_info,
            self._tool_find_nearby_nodes,
            self._tool_get_graph_snapshot_image,
            self._tool_get_lane_neighbors,
            self._tool_get_road_successors,
            self._tool_submit_placement_plan,
            self._tool_visualise_placement,
        ])
 
    # ── tools ─────────────────────────────────────────────────────────────
 
    def _tool_get_intersections(self, max_results: int = 15) -> str:
        """
        Returns a list of intersection nodes in the road graph (segments where
        is_junction=True), sorted by their x coordinate.  Each entry includes
        road_id, lane_id, entry/exit world coords, and number of waypoints.
        Use this to identify busy intersections for scenario placement.
        """
        intersections = []
        for key, val in self.compressed_graph.items():
            if val.get("intersection"):
                try:
                    parts = key.strip("()").split(",")
                    r_id, l_id = int(parts[0].strip()), int(parts[1].strip())
                    intersections.append({
                        "road_id": r_id, "lane_id": l_id,
                        "entry": val["entry"], "exit": val["exit"],
                        "num_waypoints": val["num_waypoints"],
                    })
                except (ValueError, IndexError):
                    pass
        intersections.sort(key=lambda x: x["entry"][0])
        # print(intersections[:max_results])  # debug print
        return json.dumps(intersections[:max_results])
 
    def _tool_get_road_info(self, road_id: int) -> str:
        """
        Returns all lane segments for a given road_id, including lane_ids,
        entry/exit coords, num_waypoints, and intersection flag.
        Useful for understanding the full cross-section of a road.
        """
        results = []
        for key, val in self.compressed_graph.items():
            try:
                parts = key.strip("()").split(",")
                r_id, l_id = int(parts[0].strip()), int(parts[1].strip())
                if r_id == road_id:
                    results.append({
                        "lane_id": l_id,
                        "entry": val["entry"], "exit": val["exit"],
                        "num_waypoints": val["num_waypoints"],
                        "intersection": val["intersection"],
                    })
            except (ValueError, IndexError):
                pass
        if not results:
            return json.dumps({"error": f"No segments found for road_id={road_id}"})
        return json.dumps(results)
 
    def _tool_find_nearby_nodes(self, road_id: int, lane_id: int,
                                 max_results: int = 12) -> str:
        """
        Returns up to max_results road graph nodes sorted by distance from
        the entry point of the given (road_id, lane_id).  Helps find adjacent
        roads, merges, diverges, and nearby intersection arms.
        """
        key = f"({road_id}, {lane_id})"
        origin_node = self.compressed_graph.get(key)
        if not origin_node:
            return json.dumps({"error": f"Node ({road_id}, {lane_id}) not found"})
        origin = np.array(origin_node["entry"])
        results = []
        for k, val in self.compressed_graph.items():
            if k == key:
                continue
            dist = float(np.linalg.norm(origin - np.array(val["entry"])))
            try:
                parts = k.strip("()").split(",")
                r_id, l_id = int(parts[0].strip()), int(parts[1].strip())
                results.append({"road_id": r_id, "lane_id": l_id,
                                 "distance_m": round(dist, 1),
                                 "intersection": val["intersection"],
                                 "entry": val["entry"]})
            except (ValueError, IndexError):
                pass
        results.sort(key=lambda x: x["distance_m"])
        
        # print(results[:max_results])  # debug print

        return json.dumps(results[:max_results])
 
    def _tool_get_graph_snapshot_image(self, road_id: int, lane_id: int,
                                        radius_m: float = 30.0) -> list:
        """
        Renders a top-down visual snapshot of the road graph centred on
        (road_id, lane_id) within radius_m metres.  Each lane is drawn with
        its (road_id, lane_id) label annotated.  Highlighted: the query node
        (red dot = entry, orange triangle = exit).  Returns an image so you
        can visually confirm intersection topology before placing actors.
        """
        radius_m = 30
        b64 = render_graph_snapshot(self.grp, road_id, lane_id, radius_m)
        # Anthropic tool result with image content block
        return [
            {"type": "text",
             "text": f"Graph snapshot centred on road_id={road_id} lane_id={lane_id} "
                     f"radius={radius_m}m. Red dot=entry, orange triangle=exit."},
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/png", "data": b64}},
        ]
 
    def _tool_get_lane_neighbors(self, road_id: int, lane_id: int) -> str:
        """
        Returns the immediate left and right drivable lane_ids for the given
        (road_id, lane_id) segment entry waypoint.  Use this to plan
        multi-lane placements or lane-change scenarios.
        """
        try:
            sec = 0
            n1, _ = self.grp._road_id_to_edge[road_id][sec][lane_id]
            entry_wp = self.grp._graph.edges[
                n1, list(self.grp._graph.successors(n1))[0]
            ]["entry_waypoint"]
        except (KeyError, IndexError):
            return json.dumps({"error": "Could not locate entry waypoint"})
 
        def _wp_info(wp):
            if wp is None:
                return None
            return {"road_id": wp.road_id, "lane_id": wp.lane_id,
                    "lane_type": str(wp.lane_type),
                    "location": [round(wp.transform.location.x, 2),
                                 round(wp.transform.location.y, 2),
                                 round(wp.transform.location.z, 2)]}
 
        return json.dumps({
            "left_lane":  _wp_info(entry_wp.get_left_lane()),
            "right_lane": _wp_info(entry_wp.get_right_lane()),
        })
 
    def _tool_get_road_successors(self, road_id: int, lane_id: int) -> str:
        """
        Returns the successor road segments reachable from the exit of
        (road_id, lane_id).  Each successor includes its road_id, lane_id,
        edge type (LANEFOLLOW / CHANGELANELEFT / etc.), and whether it's an
        intersection.  Use this to trace routes through an intersection.
        """
        try:
            sec = 0
            n1, n2 = self.grp._road_id_to_edge[road_id][sec][lane_id]
        except KeyError:
            return json.dumps({"error": f"({road_id},{lane_id}) not in graph"})
        successors = []
        for succ in self.grp._graph.successors(n2):
            e = self.grp._graph.edges[n2, succ]
            successors.append({
                "road_id":    e.get("road_id"),
                "lane_id":    e.get("lane_id"),
                "type":       str(e.get("type")),
                "intersection": e.get("intersection"),
            })
        return json.dumps(successors)
 
    def _tool_visualise_placement(self, radius_m: float = 100.0) -> list:
        """
        Renders a Bird's-Eye View of the CURRENT placement plan on the road
        graph and returns it as an image.  Call this after every
        _tool_submit_placement_plan to visually verify:
          • Each actor is on the correct road/lane
          • Actors are not overlapping (check dashed distance lines)
          • The spatial layout matches the scenario description
          • The ego (red star ★) is in a sensible starting position
        If the layout looks wrong, revise road_id/lane_id/waypoint_index
        values, re-submit, then call this again.
        Returns an error text block if no plan has been submitted yet.
        """
        if self._plan is None:
            return [{"type": "text",
                     "text": "ERROR: no placement plan submitted yet. "
                             "Call _tool_submit_placement_plan first."}]
        b64 = render_placement_bev(self.grp, self._plan, radius_m=radius_m)
        n = len(self._plan)
        ego = next((a for a in self._plan if a.get("is_ego")), self._plan[0])
        actor_summary = "\n".join(
            f"  [{i}] {'EGO ' if a.get('is_ego') else ''}{a['type']:12s} "
            f"r{a['road_id']}|l{a['lane_id']}  wp_idx={a.get('waypoint_index',0)}"
            for i, a in enumerate(self._plan)
        )
        return [
            {"type": "text",
             "text": (
                 f"Placement BEV — {n} actors, ego at "
                 f"r{ego['road_id']}|l{ego['lane_id']}.\n"
                 f"Actor list:\n{actor_summary}\n\n"
                 f"Inspect the image: are positions realistic? "
                 f"Are actors on the correct side of the road?,"
                 f"You will also see the direction of the different actors with an arrow indicating the direction of movement. Use this to verify that the ego and other vehicles are oriented correctly. "
                 f"Dashed lines show ego→actor distances. "
                 f"If anything is wrong, revise and re-submit."
             )},
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/png", "data": b64}},
        ]
 
    def _tool_submit_placement_plan(self, plan_json: str) -> str:
        """
        Submit the final placement plan as a JSON string.
        plan_json must be a JSON array of objects, each with fields:
          type          (str)  — one of vehicle/ambulance/police/firetruck/two_wheeler/pedestrian
          is_ego        (bool) — true for exactly one actor
          road_id       (int)
          lane_id       (int)
          section_id    (int, default 0)
          waypoint_index (int) — 0-based index along the lane
          motion_description (str) — plain-English motion brief for TrajectoryAgent
        Returns "OK" on valid JSON or an error string.
        """
        try:
            plan = json.loads(plan_json)
            assert isinstance(plan, list), "plan_json must be a JSON array"
            for item in plan:
                assert "type" in item and item["type"] in ASSET_TYPES, \
                    f"invalid type: {item.get('type')}"
                assert "is_ego" in item
                for f in ("road_id", "lane_id", "waypoint_index"):
                    assert f in item, f"missing field: {f}"
            ego_count = sum(1 for a in plan if a.get("is_ego"))
            assert ego_count == 1, f"expected exactly 1 ego, got {ego_count}"
            overlaps = self._spawn_overlaps(plan)
            if overlaps:
                return ("REJECTED — actors would spawn on top of each other (CARLA refuses the second spawn, so that "
                        "actor never appears):\n" + "\n".join(f"  • {o}" for o in overlaps) +
                        "\nMove one of each pair: a different waypoint_index (~2 m per index) or lane. A pedestrian 'behind "
                        "a parked car' should start a few metres before/after the car or on the curb-side lane, not at the car's spot.")
            self._plan = plan
            return f"OK: {len(plan)} actors accepted."
        except Exception as e:
            return f"ValidationError: {e}"

    # footprint radius (m) per actor type, measured from the spawn point
    _RADIUS = {"vehicle": 2.6, "police": 2.6, "ambulance": 3.4, "firetruck": 4.5, "two_wheeler": 1.3, "pedestrian": 0.5}

    def _spawn_overlaps(self, plan: List[Dict]) -> List[str]:
        """Pairs of actors whose spawn points (resolved exactly as spawn_agent does) are closer than their footprints."""
        pts = []
        for i, a in enumerate(plan):
            label = f"[{i}] {a['type']}{' (ego)' if a.get('is_ego') else ''} r{a['road_id']} l{a['lane_id']} idx {a['waypoint_index']}"
            try:
                edge = self.grp._road_id_to_edge[int(a["road_id"])][int(a.get("section_id", 0))][int(a["lane_id"])]
                path = self.grp._graph.edges[edge]["path"]
                wp = path[min(int(a["waypoint_index"]), len(path) - 1)]
            except (KeyError, IndexError, ValueError):
                continue            # an unknown lane is reported by spawning; nothing to compare here
            pts.append((label, a["type"], wp.transform.location))
        out = []
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                (la, ta, pa), (lb, tb, pb) = pts[i], pts[j]
                d = pa.distance(pb)
                need = self._RADIUS.get(ta, 2.6) + self._RADIUS.get(tb, 2.6)
                if d < need:
                    out.append(f"{la} and {lb} spawn {d:.1f} m apart (need ≥ {need:.1f} m)")
        return out

    # ── dispatch ──────────────────────────────────────────────────────────

 
    def execute_tool(self, tool_name: str, args: dict):
        args = self.cast_args(args)
        print(f"Executing tool: {tool_name} with args: {args}")

        dispatch = {
            "_tool_get_intersections":        lambda: self._tool_get_intersections(**args),
            "_tool_get_road_info":            lambda: self._tool_get_road_info(**args),
            "_tool_find_nearby_nodes":        lambda: self._tool_find_nearby_nodes(**args),
            "_tool_get_graph_snapshot_image": lambda: self._tool_get_graph_snapshot_image(**args),
            "_tool_get_lane_neighbors":       lambda: self._tool_get_lane_neighbors(**args),
            "_tool_get_road_successors":      lambda: self._tool_get_road_successors(**args),
            "_tool_submit_placement_plan":    lambda: self._tool_submit_placement_plan(**args),
            "_tool_visualise_placement":      lambda: self._tool_visualise_placement(**args),
        }
        h = dispatch.get(tool_name)
        if h is None:
            return f"Unknown tool: {tool_name}"
        return h()
 
    # ── public ────────────────────────────────────────────────────────────
 
    def place(self, scenario_prompt: str, extra_context: str = "", sites_text: str = "") -> List[Dict]:
        """Run the placement pipeline. Returns the validated plan list.

        extra_context: text appended to the first message (the map's traffic lights and signs, so
        signal scenarios are placed on the right approaches).
        sites_text: placement_sites.render() — precomputed junction approaches / straight corridors with
        ready spawn fields; when given, the agent picks from it instead of exploring the graph."""
        n_nodes = len(self.compressed_graph)
        sample = dict(list(self.compressed_graph.items())[:6])
        if sites_text:
            prompt = f"""Scenario: {scenario_prompt}

{sites_text}

FAST workflow (placement should take 2–4 tool calls):
  1. Pick the site from PLACEMENT SITES that fits the scenario (junction scenarios: the approach the ego
     uses and the arm the other actor comes from — "from the right" = an arm listed under right: for the
     ego's approach; straight-road scenarios: a corridor with the lanes the scenario needs, e.g. an
     opposite lane for a bypass, a same-direction lane for a lane change). Use the listed spawn fields
     (road_id, lane_id, section_id, waypoint_index) directly — do not re-derive them.
  2. _tool_submit_placement_plan with every actor at once.
  3. _tool_visualise_placement once to confirm; fix and re-submit only if something is clearly wrong.
  Use the exploration tools (_tool_get_road_info, _tool_get_road_successors, _tool_get_graph_snapshot_image …)
  only if the catalogue does not contain what the scenario needs. Parked cars and pedestrians can start
  on the driving lane next to the ego's path (a pedestrian's trajectory will lead it to the curb side).
"""
        else:
            prompt = textwrap.dedent(f"""
            Scenario: {scenario_prompt}
 
            Road graph: {n_nodes} segments.
            Sample entries (first 6):
            {json.dumps(sample, indent=2)}
 
            REQUIRED workflow:
            1. _tool_get_intersections  — find candidate locations.
            2. _tool_get_graph_snapshot_image  — visually inspect topology.
            3. _tool_get_road_info / _tool_get_lane_neighbors / _tool_get_road_successors
               — refine placement details as needed.
            4. _tool_submit_placement_plan  — submit a draft plan.
            5. _tool_visualise_placement  — inspect the BEV image.
               If positions look wrong, revise and loop back to step 4.
            6. Stop only when the BEV looks spatially correct.
        """).strip()
        if extra_context:
            prompt += ("\n\n" + extra_context + "\n\nPlace actors so the scenario's signal situation exists: a red-light "
                       "or right-of-way scenario needs a junction with traffic lights on the approaches involved; a "
                       "stop-sign scenario needs a stop-sign approach. Spawn actors on the controlled lanes listed above.")
        self.pipeline(prompt)
        if self._plan is None:
            raise RuntimeError("AssetPlacerAgent did not submit a placement plan.")
        return self._plan
    

def demo():

    carla_manager = CARLAManager(CARLAConfig(host="localhost", port=5035, tm_port=None))
    
    town_name = "Town01"
    carla_manager.connect(town_name=town_name)

    model = "claude-sonnet-4-6"
    model = "claude-haiku-4-5"

    grp    = GlobalRoutePlanner(carla_manager.world.get_map(), sampling_resolution=2.0)

    orch = AssetPlacerAgent(grp, grp.compressed_graph, model=model)
    prompt = "an ego vehicle at a busy intersection with a police car blocking " \
    "one lane, a cyclist crossing the street, and oncoming traffic"
    prompt = "ego vehicle on a straight road with a firetruck parked on the right shoulder and a pedestrian jaywalking from the left"
    prompt = "ego vehicle stopped at a red light at an intersection, with a police car parked on the right side of the road and a pedestrian crossing in front of the ego from left to right"
    result = orch.place(
        prompt
    )

if __name__ == "__main__":
    demo()
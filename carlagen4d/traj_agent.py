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
from traj_utils import TrajectoryContext, TRAJECTORY_UTILS_API, TrajectoryUtils
from render_utils import render_trajectory_bev
from traj_checks import check_trajectory, format_rejection, MAX_GAP_M

# ─────────────────────────────────────────────────────────────────────────────
# TrajectoryAgent  (per-asset)
# ─────────────────────────────────────────────────────────────────────────────
def _build_trajectory_system() -> str:
    """Build the system prompt, embedding the live API reference."""
    return f"""
You are an expert CARLA autonomous-driving simulation engineer.
Write a single Python function `generate_trajectory` that produces a realistic
trajectory for one simulated actor.
 
EXACT SIGNATURE (do not deviate):
  def generate_trajectory(ctx, RoadOption, carla, TrajectoryUtils, math):
      \"\"\"<short docstring>\"\"\"
      ...
      return trajectory   # List[Tuple[carla.Waypoint, RoadOption]]
 
All imports are injected — do NOT write import statements.
 
ctx fields: world, wmap, grp, road_id, lane_id, section_id, waypoint_index,
            start_waypoint, ego_waypoint, compressed_graph
 
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{TRAJECTORY_UTILS_API}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 
WORKFLOW — you MUST follow this order:
  1. Call _tool_get_spawn_info to confirm spawn location.
  2. Optionally call graph exploration tools as needed.
  3. Call _tool_submit_trajectory_code with your function.
     • The tool only syntax-checks the code; it does NOT run it.
  4. Call _tool_verify_and_run_code to actually execute it.
     • If it returns an error, READ the traceback, fix the code,
       re-submit with _tool_submit_trajectory_code, then verify again.
  5. Call _tool_visualise_trajectory to see a BEV plot of the trajectory.
     • Check: does the path match the intended motion description?
     • Check: does it stay on the road / cross lanes at the right place?
     • Check: are the road-option annotations (CHG←, LEFT, etc.) correct?
     • If the trajectory looks wrong, fix the code and repeat from step 3.
  6. Only stop after _tool_visualise_trajectory shows a plausible path.
 
STAY ON THE ROAD (enforced — _tool_verify_and_run_code REJECTS violations):
- The trajectory must start at ctx.start_waypoint (the actor spawns there).
- Every waypoint, and the straight line between consecutive waypoints, must lie
  on a lane the actor may use: vehicles on driving lanes; cyclists and
  pedestrians also on sidewalks/shoulders (crossing the road is fine).
  Anywhere else is empty space in a generated map: the actor falls through it.
- Consecutive waypoints at most {MAX_GAP_M:.0f} m apart.
- Derive points from map waypoints (next(), get_left_lane()/get_right_lane(),
  junction lane waypoints); never add raw metre offsets that leave the lane.

CODING RULES:
- Return List[Tuple[carla.Waypoint, RoadOption]], minimum 20 entries.
- No hardcoded (x,y,z) — derive from ctx.start_waypoint or graph lookups.
- Circles → TrajectoryUtils.interpolate_circle.
- Lane changes → get_left_lane()/get_right_lane() + CHANGELANELEFT/CHANGELANERIGHT.
- Turns → carla.Junction.get_waypoints() filtered by cross-product.
- Wrap the body in a try/except that falls back to
  TrajectoryUtils.follow_lane(ctx, ctx.start_waypoint, 30) on any error.
- Output ONLY the Python function — no markdown fences, no prose.
""".strip()
 
 
TRAJECTORY_SYSTEM = _build_trajectory_system()
 
 
class TrajectoryAgent(BaseAgent):
    """
    Per-asset trajectory agent with a built-in verify → refine feedback loop.
 
    Flow:
      pipeline() runs the LLM ↔ tool loop, which must end with:
        1. _tool_submit_trajectory_code  (syntax check)
        2. _tool_verify_and_run_code     (full execution check)
      If verification fails, the agent self-corrects and re-submits.
    """
 
    def __init__(self, ctx: TrajectoryContext, asset_label: str = "",
                 asset_type: str = "vehicle",
                 model: str = "claude-sonnet-4-6",
                 thinking_budget: Optional[int] = None):
        super().__init__(f"TrajectoryAgent[{asset_label}]", TRAJECTORY_SYSTEM,
                         model, thinking_budget)
        self.ctx = ctx
        self.asset_label = asset_label
        self.asset_type = asset_type
        self._submitted_code: Optional[str] = None
        self._last_check: Optional[Dict] = None
        self.fallback_reason: Optional[str] = None
        # Last verified-good trajectory (set by _tool_verify_and_run_code)
        self._verified_trajectory: Optional[List[Tuple]] = None
 
        self.tools = self.build_tools_from_functions([
            self._tool_get_spawn_info,
            self._tool_inspect_graph_node,
            self._tool_find_nearby_nodes,
            self._tool_get_lane_neighbors,
            self._tool_submit_trajectory_code,
            self._tool_verify_and_run_code,
            self._tool_visualise_trajectory,
        ])
 
    # ── tools ─────────────────────────────────────────────────────────────
 
    def _tool_get_spawn_info(self) -> str:
        """Returns the actor's spawn context: road_id, lane_id, section_id,
        waypoint_index, world-space start location, heading, and ego location."""
        sw, ew = self.ctx.start_waypoint, self.ctx.ego_waypoint
        return json.dumps({
            "road_id": self.ctx.road_id, "lane_id": self.ctx.lane_id,
            "section_id": self.ctx.section_id, "waypoint_index": self.ctx.waypoint_index,
            "start_location": {"x": round(sw.transform.location.x, 2),
                               "y": round(sw.transform.location.y, 2),
                               "z": round(sw.transform.location.z, 2)},
            "start_heading_deg": round(sw.transform.rotation.yaw, 1),
            "ego_location": {"x": round(ew.transform.location.x, 2),
                             "y": round(ew.transform.location.y, 2),
                             "z": round(ew.transform.location.z, 2)},
            "ego_road_id": ew.road_id, "ego_lane_id": ew.lane_id,
        })
 
    def _tool_inspect_graph_node(self, road_id: int, lane_id: int) -> str:
        """Returns topology details for a (road_id, lane_id) pair: entry/exit
        coords, num_waypoints, intersection flag, and successor edges."""
        key = f"({road_id}, {lane_id})"
        node = self.ctx.compressed_graph.get(key)
        if not node:
            return json.dumps({"error": f"No node for ({road_id}, {lane_id})"})
        successors = []
        try:
            n1, n2 = self.ctx.grp._road_id_to_edge[road_id][0][lane_id]
            for succ in self.ctx.grp._graph.successors(n2):
                e = self.ctx.grp._graph.edges[n2, succ]
                successors.append({"road_id": e.get("road_id"),
                                   "lane_id": e.get("lane_id"),
                                   "type": str(e.get("type"))})
        except KeyError:
            pass
        return json.dumps({**node, "road_id": road_id, "lane_id": lane_id,
                           "successors": successors})
 
    def _tool_find_nearby_nodes(self, max_results: int = 10) -> str:
        """Returns up to max_results graph nodes sorted by distance from the
        actor's spawn location."""
        sl = self.ctx.start_waypoint.transform.location
        origin = np.array([sl.x, sl.y, sl.z])
        dists = []
        for key, val in self.ctx.compressed_graph.items():
            dist = float(np.linalg.norm(origin - np.array(val["entry"])))
            try:
                parts = key.strip("()").split(",")
                r_id, l_id = int(parts[0].strip()), int(parts[1].strip())
                dists.append({"road_id": r_id, "lane_id": l_id,
                               "distance_m": round(dist, 1),
                               "intersection": val["intersection"],
                               "entry": val["entry"]})
            except (ValueError, IndexError):
                pass
        dists.sort(key=lambda x: x["distance_m"])
        return json.dumps(dists[:max_results])
 
    def _tool_get_lane_neighbors(self) -> str:
        """Returns the immediate left and right lane waypoints from the spawn
        waypoint, if they exist."""
        sw = self.ctx.start_waypoint
        def _info(wp):
            if not wp:
                return None
            return {"road_id": wp.road_id, "lane_id": wp.lane_id,
                    "lane_type": str(wp.lane_type),
                    "location": [round(wp.transform.location.x, 2),
                                 round(wp.transform.location.y, 2),
                                 round(wp.transform.location.z, 2)]}
        return json.dumps({"left_lane":  _info(sw.get_left_lane()),
                           "right_lane": _info(sw.get_right_lane())})
 
    def _tool_submit_trajectory_code(self, python_code: str) -> str:
        """
        Stage the generate_trajectory function for verification.
        Only performs a syntax check (compile).  You MUST call
        _tool_verify_and_run_code next to confirm it actually executes
        correctly.  Returns 'STAGED: OK' on clean syntax, or a SyntaxError.
        Do NOT stop after this tool — always follow up with verify.
        """
        try:
            compile(python_code, "<trajectory_agent>", "exec")
            self._submitted_code = python_code
            print(self._submitted_code)
            self._verified_trajectory = None   # reset any prior verified result
            return (
                "STAGED: syntax OK. "
                "Now call _tool_verify_and_run_code to confirm runtime correctness."
            )
        except SyntaxError as e:
            return f"SyntaxError (fix before staging): {e}"
 
    def _tool_verify_and_run_code(self) -> str:
        """
        Actually executes the most recently staged generate_trajectory function
        against the live TrajectoryContext, then checks the result stays on the
        road: it must start at ctx.start_waypoint, every waypoint and the line
        between consecutive waypoints must lie on a lane this actor may use
        (vehicles: driving lanes; pedestrians may also use sidewalks), and no two
        consecutive waypoints may be more than 5 m apart.  Returns:
          'OK: N waypoints generated.'   — success; the trajectory is accepted.
          'REJECTED — ...'               — ran, but leaves the road / starts in the
                                          wrong place; the listed points show where.
          'RuntimeError: <traceback>'    — execution failed; read the traceback,
                                          fix the code, re-submit, then call this again.
        You must see 'OK' from this tool before finishing.
        """
        if self._submitted_code is None:
            return (
                "ERROR: no code has been staged yet. "
                "Call _tool_submit_trajectory_code first."
            )
        try:
            trajectory = self._compile_and_run(self._submitted_code)
        except Exception:
            tb = traceback.format_exc()
            # Provide a concise, actionable summary at the top
            last_line = tb.strip().splitlines()[-1]
            return (
                f"RuntimeError — fix the code and re-submit:\n"
                f"  Summary : {last_line}\n"
                f"  Full traceback:\n"
                + "\n".join(f"    {l}" for l in tb.splitlines())
            )
 
        if not isinstance(trajectory, list) or len(trajectory) == 0:
            return (
                "RuntimeError: generate_trajectory returned an empty or non-list value. "
                "Ensure you return a non-empty List[Tuple[carla.Waypoint, RoadOption]]."
            )
 
        # Validate each element is a (Waypoint, RoadOption) tuple
        bad_indices = []
        for i, item in enumerate(trajectory[:5]):   # spot-check first 5
            if not (isinstance(item, tuple) and len(item) == 2):
                bad_indices.append(i)
        if bad_indices:
            return (
                f"RuntimeError: trajectory items at indices {bad_indices} are not "
                f"2-tuples. Each item must be (carla.Waypoint, RoadOption)."
            )
 
        # On-road gate: running is not enough — the path must stay on a surface
        # this actor can use and begin where it spawns (see traj_checks).
        report = check_trajectory(self.ctx.wmap, trajectory, self.asset_type, self.ctx.start_waypoint)
        self._last_check = report
        if not report["ok"]:
            return format_rejection(report, self.asset_type)

        self._verified_trajectory = trajectory
        return (f"OK: {len(trajectory)} waypoints generated and verified "
                f"(on-road: {report['n_samples']} points checked, start {report['start_offset_m']} m from spawn).")
 
    def _tool_visualise_trajectory(self) -> list:
        """
        Renders a Bird's-Eye View of the most recently VERIFIED trajectory
        overlaid on the road graph, and returns it as an image.
 
        The plot shows:
          • Colour-gradient polyline: green (wp 0, start) → red (last wp, end)
          • Waypoint dots coloured by RoadOption:
              white=LANEFOLLOW, orange=CHG<-, purple=CHG->, red=LEFT,
              blue=RIGHT, green=STRAIGHT, grey=VOID
          • Labelled annotations at every RoadOption transition
          • Direction arrows every ~N waypoints showing heading
          • Waypoint index labels at start, end, and regular intervals
          • Actor spawn marker and ego vehicle red star
          • Colourbar showing temporal progress (index 0 → N-1)
 
        Use this to verify:
          - Does the path stay on the road?
          - Does a lane change happen at the right location?
          - Does a turn follow the correct road arm out of the junction?
          - Is a circular path actually circular and centred correctly?
        If anything looks wrong, fix the code and repeat the
        submit → verify → visualise cycle.
 
        Returns an error block if no verified trajectory exists yet.
        """
        if self._verified_trajectory is None:
            return [{"type": "text",
                     "text": "ERROR: no verified trajectory yet. "
                             "Call _tool_verify_and_run_code successfully first, "
                             "then call this tool to inspect the result."}]
 
        b64 = render_trajectory_bev(
            self.ctx.grp,
            self.ctx,
            self._verified_trajectory,
            asset_type=self.asset_type,
            asset_label=self.asset_label,
        )
        n = len(self._verified_trajectory)
 
        from collections import Counter
        ro_names = {-1: "VOID", 1: "LEFT", 2: "RIGHT", 3: "STRAIGHT",
                    4: "LANEFOLLOW", 5: "CHG<-", 6: "CHG->"}
        ro_counts = Counter(int(ro) for _, ro in self._verified_trajectory)
        ro_summary = ", ".join(
            f"{ro_names.get(k, str(k))}×{v}"
            for k, v in sorted(ro_counts.items())
        )
 
        return [
            {"type": "text",
             "text": (
                 f"Trajectory BEV — {n} waypoints for [{self.asset_label}].\n"
                 f"RoadOption breakdown: {ro_summary}\n\n"
                 f"Green=start (wp 0), Red=end (wp {n-1}).\n"
                 f"Inspect the path carefully:\n"
                 f"  • Does it follow the intended motion description?\n"
                 f"  • Are lane changes / turns at the correct positions?\n"
                 f"  • Does the path stay on drivable road?\n"
                 f"  • Are direction arrows pointing the right way?\n"
                 f"If anything looks wrong, fix the code, re-submit, "
                 f"re-verify, then call this tool again."
             )},
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/png", "data": b64}},
        ]
 
    # ── dispatch ──────────────────────────────────────────────────────────
 
    def execute_tool(self, tool_name: str, args: dict):
        args = self.cast_args(args)
        print(f"Executing tool: {tool_name} with args: {args}")
        dispatch = {
            "_tool_get_spawn_info":          lambda: self._tool_get_spawn_info(),
            "_tool_inspect_graph_node":      lambda: self._tool_inspect_graph_node(**args),
            "_tool_find_nearby_nodes":       lambda: self._tool_find_nearby_nodes(**args),
            "_tool_get_lane_neighbors":      lambda: self._tool_get_lane_neighbors(),
            "_tool_submit_trajectory_code":  lambda: self._tool_submit_trajectory_code(**args),
            "_tool_verify_and_run_code":     lambda: self._tool_verify_and_run_code(),
            "_tool_visualise_trajectory":    lambda: self._tool_visualise_trajectory(),
        }
        h = dispatch.get(tool_name)
        return h() if h else f"Unknown tool: {tool_name}"
 
    # ── public ────────────────────────────────────────────────────────────
 
    def generate(self, motion_description: str) -> List[Tuple]:
        """
        Generate, verify, and visually validate a trajectory.
 
        Pipeline enforces: spawn info → code → verify → BEV visualise → done.
        Returns List[Tuple[carla.Waypoint, RoadOption]].
        """
        n_nodes = len(self.ctx.compressed_graph)
        sample = dict(list(self.ctx.compressed_graph.items())[:5])
        prompt = textwrap.dedent(f"""
            Actor motion: {motion_description}
            Actor type:   {self.asset_type}
 
            Road graph: {n_nodes} segments. Sample:
            {json.dumps(sample, indent=2)}
 
            REQUIRED workflow:
            1. _tool_get_spawn_info
            2. (optional graph exploration)
            3. _tool_submit_trajectory_code   ← syntax check only
            4. _tool_verify_and_run_code      ← must return OK
            5. _tool_visualise_trajectory     ← inspect BEV; if path looks
               wrong, fix code and repeat from step 3.
            6. Stop only when the BEV shows a correct, plausible path.
        """).strip()
 
        self.pipeline(prompt)
 
        # ── Priority 1: verified trajectory ───────────────────────────────
        if self._verified_trajectory is not None:
            print(f"  [{self.name}] ✓ trajectory accepted "
                  f"({len(self._verified_trajectory)} wps)")
            return self._verified_trajectory
 
        # ── Priority 2: staged but not verified — run directly, same gate ─
        if self._submitted_code is not None:
            print(f"  [{self.name}] WARNING: agent ended without an accepted "
                  "trajectory; checking its last code directly.")
            try:
                traj = self._compile_and_run(self._submitted_code)
            except Exception as e:
                traj, why = None, f"direct execution failed: {e}"
            else:
                rep = check_trajectory(self.ctx.wmap, traj or [], self.asset_type, self.ctx.start_waypoint)
                if traj and rep["ok"]:
                    return traj
                why = "; ".join(rep["issues"]) or "empty trajectory"
        else:
            why = "no code was submitted"

        # ── Priority 3: on-road fallback — never hand back an off-road path ─
        fallback = self.on_road_fallback()
        if fallback:
            self.fallback_reason = f"agent trajectory not accepted ({why}); used lane-follow fallback"
            print(f"  [{self.name}] {self.fallback_reason}")
            return fallback
        raise RuntimeError(f"{self.name}: pipeline ended without a valid trajectory ({why}).")

    def on_road_fallback(self) -> Optional[List[Tuple]]:
        """Lane-following from the spawn waypoint: on a lane by construction."""
        try:
            traj = TrajectoryUtils.follow_lane(self.ctx, self.ctx.start_waypoint, 30)
        except Exception:
            return None
        rep = check_trajectory(self.ctx.wmap, traj, self.asset_type, self.ctx.start_waypoint)
        return traj if traj and rep["ok"] else None
 
    def get_code(self) -> Optional[str]:
        return self._submitted_code
 
    def _compile_and_run(self, code: str) -> List[Tuple]:
        """Compile and execute the generated function, injecting all dependencies."""
        try:
            import carla as _carla
            from agents.navigation.local_planner import RoadOption as _RoadOption
        except ImportError as e:
            raise RuntimeError(f"CARLA not importable: {e}") from e
 
        ns: Dict = {}
        exec(compile(code, "<traj_generated>", "exec"), ns)  # noqa: S102
        fn = ns.get("generate_trajectory")
        if not callable(fn):
            raise RuntimeError("generate_trajectory not found in compiled code.")
 
        return fn(
            ctx=self.ctx,
            RoadOption=_RoadOption,
            carla=_carla,
            TrajectoryUtils=TrajectoryUtils,
            math=math,
        )
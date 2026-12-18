"""
scene_traj_agent.py — ONE agent that writes the trajectories of every dynamic actor.

The foreground stage used to start one TrajectoryAgent per actor, in parallel,
each in its own conversation. None of them could see the others: a cyclist that
"comes in front of the ego" was planned without the ego's path or speed, so any
coordination existed only in the placer's prose. This agent plans the whole scene
in a single conversation:

  * its first message already carries every actor (type, spawn lane and pose,
    motion description, lane neighbours, where the spawn lane leads, distance to
    the ego) — no per-actor exploration round-trips to find that out;
  * submit_trajectory(label, code, motion_json) runs the code against that actor's
    context, applies the on-road gate (traj_checks) and validates the actor's MOTION
    SPEC (motion_control: speed profile, accel/decel, start delay or trigger, stops,
    end behaviour, reactivity, lights) in the same call;
  * check_interactions() simulates all actors under their motion specs and reports
    starts, stops, closest approaches and who reaches each conflict point when, so
    the agent can make the scene's interactions actually happen;
  * simulate_rollout() runs the scene closed-loop in CARLA with rendering off, with the same
    executors data collection and evaluation use, and reports collisions, red-light / stop-sign
    runs, blocked and fallen actors and the ego interactions (rollout.py);
  * the first message also lists the map's traffic lights and signs near the actors, with each
    light's measured schedule from the scenario start (signals.py);
  * visualise_scene() draws all trajectories on one map;
  * finish() ends the run once every actor is accepted and the final plan has been rolled out.

Each actor still gets its own `generate_trajectory(ctx, RoadOption, carla,
TrajectoryUtils, math)` function (same helpers, same output format); the motion
spec is written next to the trajectory in foreground.json and executed by the
CARLA executor. An actor the agent leaves without an
accepted trajectory gets the on-road lane-follow fallback.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import textwrap
import traceback
from typing import Any, Dict, List, Optional, Tuple

from base_agent import BaseAgent
import lane_table as LT
import motion_control as MC
import signals as SG
from traj_checks import MAX_GAP_M, check_trajectory, format_rejection
from traj_utils import TRAJECTORY_UTILS_API, TrajectoryUtils

SCENE_SYSTEM = f"""
You are an expert CARLA simulation engineer. You write the trajectories of ALL
dynamic actors of one traffic scene, so that together they realise the scenario:
timing and interactions between actors matter, not just each path on its own.

For every actor write one function (signature exactly):
  def generate_trajectory(ctx, RoadOption, carla, TrajectoryUtils, math):
      \"\"\"<short docstring>\"\"\"
      ...
      return trajectory   # List[Tuple[carla.Waypoint, RoadOption]], >= 20 entries
All imports are injected — do NOT write import statements. `ctx` is that actor's
context: world, wmap, grp, road_id, lane_id, section_id, waypoint_index,
start_waypoint, ego_waypoint, compressed_graph.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{TRAJECTORY_UTILS_API}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

STAY ON THE ROAD (enforced — submit_trajectory REJECTS violations):
- The actor spawns at the FIRST waypoint of its accepted path (normally ctx.start_waypoint; start
  elsewhere on a driving lane to move the spawn — e.g. a few metres away from another actor — the
  result says where it moved). Two actors may not start on top of each other.
- Every waypoint, and the straight line between consecutive waypoints, lies on a
  lane the actor may use: vehicles on driving lanes; cyclists and pedestrians also
  on sidewalks/shoulders (crossing the road is fine). Anything else is empty space
  in a generated map: the actor falls through it.
- Consecutive waypoints at most {MAX_GAP_M:.0f} m apart. Build from map waypoints
  (next(), get_left_lane()/get_right_lane(), junction lane waypoints), never raw
  metre offsets that leave the lane.

MOTION SPEC (required for every actor — the path alone does not say HOW or WHEN):
motion_json is a JSON object; omitted keys take the defaults shown:
  {{"speed_profile": [{{"from_waypoint": 0, "speed_mps": 8.0}}, {{"from_waypoint": 25, "speed_mps": 3.0}}],
   "max_accel_mps2": 3.0, "max_decel_mps2": 6.0,
   "start": {{"delay_s": 0.0, "trigger": null}},
   "stops": [{{"at_waypoint": 30, "duration_s": 2.0}}],
   "end_behavior": "stop",
   "reactive": {{"vehicles": true, "pedestrians": true, "traffic_lights": false}},
   "lights": []}}
- speed_profile: target speed from each waypoint index on (first entry at waypoint 0).
  Typical: pedestrian walk 1.2–1.6 m/s (run ≤ 4), cyclist 3–6, urban car 5–8 (town roads
  are 30 km/h = 8.3 m/s, multi-lane roads 40 km/h = 11 m/s, junctions 20 km/h = 5.6 m/s),
  highway 20–25, emergency vehicle somewhat faster than the traffic it overtakes.
  Curves and junction turns are slowed AUTOMATICALLY (lateral accel ≤ 2.5 m/s², braking into the
  curve): give the cruise speed you want and do not hand-tune speeds around turns.
- Junction turns: build them with TrajectoryUtils.junction_turn(ctx, wp, "left"/"right"/"straight"),
  which follows CARLA's own connecting lane; hand-made turn geometry cuts corners onto curbs.
- start.trigger {{"type": "actor_within", "actor": "<label>", "distance_m": d}}: wait
  until that actor is within d m — use it for anything that must happen relative to
  another actor (step out in front of the ego, cut in, pull out), rather than
  guessing a delay. start.delay_s waits a fixed time first.
- stops: hold at a waypoint (yield, wait at a crossing, stop for traffic).
- end_behavior: "stop" at the end of the path, or "continue" along the lane.
- reactive: whether the executor makes this actor brake for vehicles/pedestrians.
  The ego is normally reactive; scripted actors whose manoeuvre IS the scenario
  (a cut-in, a pedestrian darting out, an ambulance) must be non-reactive to the
  ego or they will brake and the scenario will not happen.
- lights: e.g. ["special1", "low_beam"] (special1 = emergency lights).

ROAD GRAPH: the first message lists EVERY lane of the map (ids r<road>.s<section>.l<lane>,
road names, lengths, entry/exit points and headings, the lanes each one continues into,
same-direction neighbours, junction turns left/right/straight) and the lane each actor
spawns on. Plan every route from that table — do not explore the graph lane by lane.
inspect_graph_node / find_nearby_nodes are only for details the table does not show.
In code, follow a planned route by stepping waypoint.next() and taking the branch whose
(road_id, section_id, lane_id) is the next lane of your plan (TrajectoryUtils.route_between
also works between two locations).

SIGNALS (traffic lights, stop and yield signs are real CARLA actors on this map):
The first message lists every signalized junction near the actors — which lanes each light or sign
controls, its stop line, and each light's measured green / yellow / red schedule from the scenario
start (lights are reset at t=0 in the rollout AND in data collection / evaluation, so this schedule
is exactly what every run sees). Each actor also lists "signal_ahead": the next light or sign on its
spawn lane and when that light is green.
- reactive.traffic_lights = true: the actor stops at red lights and halts at stop signs, then goes.
  Normal traffic (and the ego) obeys signals. false = the actor runs them — use it only when the
  scenario says so (a red-light runner), and time it so it actually enters on red.
- A scenario that mentions a red light / green light / right of way must be timed against the
  schedule: e.g. a cross-traffic red-light runner reaches the junction while its own light is red
  and the ego's is green. The ego stopping behind a red light for 20 s is usually NOT the scenario.

CLOSED-LOOP ROLLOUT (the ground truth — use it):
simulate_rollout(horizon_s) spawns every actor, the ego included, and drives them with the same
executors data collection and evaluation use (BehaviorAgent / PedestrianAgent + your motion specs),
in CARLA with rendering off (40 s of simulation takes a few seconds). It reports, per actor, when it
started, how far it got along its path, collisions (with actors or road-side geometry), red-light
and stop-sign runs, actors standing still while they should move (and what is in front of them),
actors falling through the world (they left the road mesh), and for every actor its closest
approach and minimum time-to-collision with the ego, plus a top-down plot of the tracks.
check_interactions() is only a kinematic estimate (no physics, no signals, no reactivity): the
rollout is what the scenario will look like.

WORKFLOW (few calls — the first message already describes every actor):
  1. submit_trajectory(label, python_code, motion_json) for each actor. You may
     submit several actors in one turn. REJECTED → fix and resubmit that actor.
  2. check_interactions() for a quick kinematic timing estimate.
  3. simulate_rollout() once all are accepted. Read it against the scenario: did the
     interaction happen (closest approach / TTC with the ego at the intended moment)? Did
     anything unintended happen (a collision the scenario does not ask for, an actor stuck at a
     red light or behind another actor, an actor falling off the map, the ego running a light)?
     Fix trajectories / speeds / triggers / reactivity and roll out again.
     finish() REFUSES while the last rollout shows: a spawn failure, an actor falling through
     the world, the ego never moving, any collision (unless the scenario asks for one), the ego
     running a red light, a HARSH TURN of the ego (> 3.5 m/s² lateral: slow down before the turn,
     smooth kinks / make lane changes ≥ 20 m long), or an open curve warning on the ego's
     accepted trajectory. Resolve them — do not just re-run the same plan.
  4. visualise_scene() if you need to see the layout.
  5. finish() — only accepted after a rollout of the final plan (the rollout is saved with the scene).
Write plain Python source for python_code: no markdown fences, no prose.
""".strip()


class SceneTrajectoryAgent(BaseAgent):
    """Plans every actor's trajectory in one conversation (see module docstring)."""

    def __init__(self, actors: List[Tuple[str, Dict, Any]], scenario_prompt: str = "",
                 model: str = "claude-sonnet-5", thinking_budget: Optional[int] = None,
                 max_iterations: int = 40):
        super().__init__("SceneTrajectoryAgent", SCENE_SYSTEM, model, thinking_budget,
                         max_iterations=max_iterations)
        # actors: [(label, placement dict, TrajectoryContext)]
        self.actors = {label: {"actor": actor, "ctx": ctx} for label, actor, ctx in actors}
        self.order = [label for label, _, _ in actors]
        self.scenario_prompt = scenario_prompt
        self.accepted: Dict[str, List[Tuple]] = {}
        self.code: Dict[str, str] = {}
        self.motion: Dict[str, Dict[str, Any]] = {}
        self.rejections: Dict[str, int] = {}
        self.fallback_reason: Dict[str, str] = {}
        self._finished = False
        # the whole lane graph in the first message (SCENE_GRAPH_TABLE=0 turns it off): without
        # it the agent explored lane by lane and guessed ids the compressed graph lacked
        self.lane_table: Optional[Dict[str, Dict[str, Any]]] = None
        if os.environ.get("SCENE_GRAPH_TABLE", "1").strip() not in ("0", "false", "no", "off") and actors:
            try:
                self.lane_table = LT.build(actors[0][2].wmap)
            except Exception as exc:
                print(f"[SceneTrajectoryAgent] lane table unavailable: {exc}")
        self.signals: Optional[Dict[str, Any]] = None
        if actors:
            try:
                self.signals = SG.describe(actors[0][2].world)
            except Exception as exc:
                print(f"[SceneTrajectoryAgent] signal description unavailable: {exc}")
        self.last_rollout: Optional[Dict[str, Any]] = None
        self._rollout_signature: Optional[str] = None
        self.feasibility_warnings: Dict[str, List[str]] = {}
        self.rollouts = 0
        # each submission used to think for 5–20k tokens (single calls of 3–4 min); cap it
        self.effort = os.environ.get("SCENE_EFFORT", "medium")
        self.thinking_budget_tokens = int(os.environ.get("SCENE_THINKING_BUDGET", "8000")) or None
        self._spawn_index = None
        self.blueprints: Dict[str, str] = {}       # label -> CARLA blueprint, fixed at the first rollout
        self.tools = self.build_tools_from_functions([
            self.submit_trajectory, self.check_interactions, self.simulate_rollout, self.visualise_scene,
            self.inspect_graph_node, self.find_nearby_nodes, self.finish,
        ])

    # ── scene description (first message) ─────────────────────────────────
    def _wp_info(self, wp) -> Optional[Dict]:
        if wp is None:
            return None
        l = wp.transform.location
        return {"road_id": wp.road_id, "lane_id": wp.lane_id, "lane_type": str(wp.lane_type),
                "xy": [round(l.x, 1), round(l.y, 1)]}

    def _leads_to(self, wp, horizon_m: float = 60.0) -> List[str]:
        """Roads/junctions the spawn lane reaches going forward (first branches)."""
        out, frontier, seen, travelled = [], [wp], set(), 0.0
        while frontier and travelled < horizon_m:
            nxt = []
            for w in frontier:
                for n in w.next(5.0):
                    key = (n.road_id, n.lane_id, n.is_junction)
                    if key not in seen:
                        seen.add(key)
                        if (n.road_id, n.lane_id) != (w.road_id, w.lane_id):
                            out.append(f"{'junction ' if n.is_junction else ''}road {n.road_id} lane {n.lane_id} "
                                       f"at ({n.transform.location.x:.0f}, {n.transform.location.y:.0f})")
                    nxt.append(n)
            frontier = nxt[:6]
            travelled += 5.0
        return out[:8]

    def scene_description(self) -> str:
        ego_label = next((l for l in self.order if self.actors[l]["actor"].get("is_ego")), self.order[0])
        ego_loc = self.actors[ego_label]["ctx"].start_waypoint.transform.location
        blocks = []
        for label in self.order:
            a, ctx = self.actors[label]["actor"], self.actors[label]["ctx"]
            sw = ctx.start_waypoint
            loc = sw.transform.location
            blocks.append({
                "label": label, "type": a.get("type"), "is_ego": bool(a.get("is_ego")),
                "motion": a.get("motion_description"),
                "spawn": {"road_id": ctx.road_id, "lane_id": ctx.lane_id, "lane_type": str(sw.lane_type),
                          "xy": [round(loc.x, 1), round(loc.y, 1)], "heading_deg": round(sw.transform.rotation.yaw, 1),
                          "in_junction": sw.is_junction, "lane_width_m": round(sw.lane_width, 2)},
                "distance_to_ego_m": round(math.hypot(loc.x - ego_loc.x, loc.y - ego_loc.y), 1),
                "left_lane": self._wp_info(sw.get_left_lane()), "right_lane": self._wp_info(sw.get_right_lane()),
                "spawn_lane_leads_to": self._leads_to(sw),
                **({"spawn_lane": LT.locate(self.lane_table, sw)} if self.lane_table else {}),
                "typical_speed_mps": MC.default_spec(a.get("type"))["speed_profile"][0]["speed_mps"],
                "signal_ahead": self._signal_ahead(sw),
            })
        text = textwrap.dedent(f"""
            Scenario: {self.scenario_prompt}

            Actors ({len(blocks)}), all spawned by the placer — write a trajectory for EVERY label:
            {json.dumps(blocks, indent=1)}

            Headings: CARLA yaw in degrees (0 = +x, 90 = +y). Every submission needs a motion spec;
            check_interactions simulates all actors under their specs.
        """).strip()
        focus = [(b["spawn"]["xy"][0], b["spawn"]["xy"][1]) for b in blocks]
        if self.signals is not None:
            text += "\n\n" + SG.render(self._signals_near(focus))
        if self.lane_table:
            text += "\n\n" + LT.render(self.lane_table, focus=focus)
        return text

    def _signals_near(self, focus, radius_m: float = 300.0) -> Dict[str, Any]:
        def near(xy):
            return any(math.hypot(xy[0] - fx, xy[1] - fy) <= radius_m for fx, fy in focus)
        d = dict(self.signals)
        for key in ("traffic_lights", "stop_signs", "yield_signs"):
            d[key] = [r for r in self.signals[key] if near(r["stop_line_xy"])]
        return d

    def _signal_ahead(self, wp, horizon_m: float = 150.0) -> Optional[Dict[str, Any]]:
        """The first light / sign controlling this lane within horizon_m going forward (first branch)."""
        if not self.signals:
            return None
        controls = {}
        for key, kind in (("traffic_lights", "traffic light"), ("stop_signs", "stop sign"), ("yield_signs", "yield sign")):
            for r in self.signals[key]:
                for lane in r["controls_lanes"]:
                    controls.setdefault(lane, (kind, r))
        cur, travelled = wp, 0.0
        while cur is not None and travelled <= horizon_m:
            key = f"r{cur.road_id}.s{cur.section_id}.l{cur.lane_id}"
            if key in controls:
                kind, r = controls[key]
                sx, sy = r["stop_line_xy"]
                l = wp.transform.location
                out = {"kind": kind, "lane": key, "junction": r.get("junction"), "stop_line_xy": r["stop_line_xy"],
                       "approx_distance_m": round(travelled + math.hypot(cur.transform.location.x - sx, cur.transform.location.y - sy), 0)}
                if r.get("schedule"):
                    out["schedule"] = ", ".join(f"{x[0].lower()} {x[1]:.0f}–{x[2]:.0f}s" for x in r["schedule"][:5])
                return out
            nxt = cur.next(5.0)
            cur = nxt[0] if nxt else None
            travelled += 5.0
        return None

    # ── tools ─────────────────────────────────────────────────────────────
    def submit_trajectory(self, label: str, python_code: str, motion_json: str = "") -> str:
        """Run one actor's trajectory code, check it stays on the road, and validate its motion spec.

        Parameters
        ----------
        label : the actor label from the scene description, e.g. "vehicle_0"
        python_code : complete source of def generate_trajectory(ctx, RoadOption, carla, TrajectoryUtils, math)
        motion_json : JSON motion spec for this actor (speed_profile, max_accel_mps2, max_decel_mps2, start, stops, end_behavior, reactive, lights) — see the system prompt

        Returns 'ACCEPTED: …' (path length, end point, motion summary and any feasibility
        warnings), or an error / 'REJECTED — …' listing what to fix.
        """
        if label not in self.actors:
            return f"ERROR: unknown label {label!r}; labels are {self.order}"
        ctx, a = self.actors[label]["ctx"], self.actors[label]["actor"]
        try:
            import carla as _carla
            from agents.navigation.local_planner import RoadOption as _RO
            ns: Dict[str, Any] = {}
            exec(compile(python_code, f"<traj:{label}>", "exec"), ns)  # noqa: S102
            fn = ns.get("generate_trajectory")
            if not callable(fn):
                return "ERROR: the code does not define generate_trajectory(ctx, RoadOption, carla, TrajectoryUtils, math)"
            traj = fn(ctx=ctx, RoadOption=_RO, carla=_carla, TrajectoryUtils=TrajectoryUtils, math=math)
        except SyntaxError as exc:
            return f"SyntaxError: {exc}"
        except Exception:
            tb = traceback.format_exc()
            return "RuntimeError — fix and resubmit:\n" + "\n".join("  " + l for l in tb.splitlines()[-12:])
        if not isinstance(traj, list) or not traj or not all(isinstance(t, tuple) and len(t) == 2 for t in traj[:5]):
            return "ERROR: return a non-empty List[Tuple[carla.Waypoint, RoadOption]]"
        spawn = self._spawn_for(traj[0][0])
        if spawn is not None:
            clash = self._spawn_clash(label, a.get("type"), spawn["wp"].transform.location)
            if clash:
                self.rejections[label] = self.rejections.get(label, 0) + 1
                return f"[{label}] REJECTED — {clash}. Start the path a few metres further along or on another lane."
        rep = check_trajectory(ctx.wmap, traj, a.get("type"), spawn["wp"] if spawn is not None else ctx.start_waypoint)
        if not rep["ok"]:
            self.rejections[label] = self.rejections.get(label, 0) + 1
            self.accepted.pop(label, None)
            return f"[{label}] " + format_rejection(rep, a.get("type"))
        try:
            raw = json.loads(motion_json) if isinstance(motion_json, str) and motion_json.strip() else (motion_json or None)
        except json.JSONDecodeError as exc:
            self.rejections[label] = self.rejections.get(label, 0) + 1
            return f"[{label}] REJECTED — motion_json is not valid JSON: {exc}"
        if not raw:
            self.rejections[label] = self.rejections.get(label, 0) + 1
            return (f"[{label}] REJECTED — motion_json is required: give at least a speed_profile, and a start "
                    f"trigger/delay, stops and reactive flags where the scenario needs them.")
        spec = MC.normalize(raw, a.get("type"), bool(a.get("is_ego")))
        spec, capped = MC.cap_curve_speeds(spec, traj, a.get("type"))
        check = MC.validate(spec, traj, a.get("type"), label, self.order)
        if check["errors"]:
            self.rejections[label] = self.rejections.get(label, 0) + 1
            self.accepted.pop(label, None)
            return f"[{label}] REJECTED — the path is on the road but the motion spec is invalid:\n" + \
                "\n".join(f"  • {e}" for e in check["errors"])
        self.accepted[label], self.code[label], self.motion[label] = traj, python_code, spec
        self.feasibility_warnings[label] = [w for w in check["warnings"] if "through a curve" in w]
        moved = ""
        if spawn is not None and (spawn["road_id"], spawn["section_id"], spawn["lane_id"], spawn["index"]) != \
                (a["road_id"], a.get("section_id", 0), a["lane_id"], a["waypoint_index"]):
            old = ctx.start_waypoint.transform.location
            a.setdefault("placed_at", {k: a.get(k) for k in ("road_id", "lane_id", "section_id", "waypoint_index")})
            a.update(road_id=spawn["road_id"], lane_id=spawn["lane_id"], section_id=spawn["section_id"], waypoint_index=spawn["index"])
            ctx.road_id, ctx.lane_id, ctx.section_id, ctx.waypoint_index = spawn["road_id"], spawn["lane_id"], spawn["section_id"], spawn["index"]
            ctx.start_waypoint = spawn["wp"]
            new = spawn["wp"].transform.location
            moved = (f" Spawn moved to the path start: r{spawn['road_id']}.s{spawn['section_id']}.l{spawn['lane_id']} idx {spawn['index']} "
                     f"({math.hypot(new.x - old.x, new.y - old.y):.1f} m from the previous spawn).")
        pts = [(w.transform.location.x, w.transform.location.y) for w, _ in traj]
        length = sum(math.dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))
        missing = [l for l in self.order if l not in self.accepted]
        prof = ", ".join(f"wp{x['from_waypoint']}→{x['speed_mps']} m/s" for x in spec["speed_profile"])
        start = spec["start"]
        start_txt = (f"after {start['delay_s']} s" if start.get("delay_s") else "at t=0") + \
            (f" once {start['trigger']['actor']} is within {start['trigger']['distance_m']} m" if start.get("trigger") else "")
        warn = ("\n  Feasibility warnings:\n" + "\n".join(f"  • {w}" for w in check["warnings"])) if check["warnings"] else ""
        if capped:
            warn = "\n  Speeds lowered automatically for curves (no need to resubmit): " + "; ".join(capped) + warn
        return (f"ACCEPTED [{label}]: {len(traj)} waypoints, {length:.1f} m, ends at ({pts[-1][0]:.1f}, {pts[-1][1]:.1f}); "
                f"{rep['n_samples']} points on the road.{moved} Motion: {prof}; starts {start_txt}; "
                f"{len(spec['stops'])} stop(s); end {spec['end_behavior']}; reactive {spec['reactive']}.{warn} "
                + (f"Still to submit: {missing}." if missing else "All actors accepted — run check_interactions()."))

    # footprint radius (m) per actor type around the spawn point (same as the placer's overlap check)
    _RADIUS = {"vehicle": 2.6, "police": 2.6, "ambulance": 3.4, "firetruck": 4.5, "two_wheeler": 1.3, "pedestrian": 0.5}

    def _spawn_for(self, wp) -> Optional[Dict[str, Any]]:
        """Spawn fields (road, section, lane, index into the route-planner edge path — what spawn_agent
        resolves) of the edge point nearest the path's first waypoint, heading the same way; None if no
        spawnable point lies within 2.5 m (e.g. a pedestrian starting on a sidewalk)."""
        if self._spawn_index is None:
            ctx0 = next(iter(self.actors.values()))["ctx"]
            grp, pts = ctx0.grp, []
            for road, secs in grp._road_id_to_edge.items():
                for sec, lanes in secs.items():
                    for lane, (n1, n2) in lanes.items():
                        for k, w in enumerate(grp._graph.edges[n1, n2]["path"]):
                            l = w.transform.location
                            pts.append((l.x, l.y, w.transform.rotation.yaw, road, sec, lane, k, w))
            self._spawn_index = pts
        l, yaw = wp.transform.location, wp.transform.rotation.yaw
        best = None
        for x, y, wyaw, road, sec, lane, k, w in self._spawn_index:
            d = (x - l.x) ** 2 + (y - l.y) ** 2
            if d < 2.5 ** 2 and abs((wyaw - yaw + 180) % 360 - 180) < 60 and (best is None or d < best[0]):
                best = (d, road, sec, lane, k, w)
        if best is None:
            return None
        return {"road_id": best[1], "section_id": best[2], "lane_id": best[3], "index": best[4], "wp": best[5]}

    def _spawn_clash(self, label: str, asset_type: str, loc) -> Optional[str]:
        for other in self.order:
            if other == label:
                continue
            o = self.actors[other]["ctx"].start_waypoint.transform.location
            d = math.hypot(o.x - loc.x, o.y - loc.y)
            need = self._RADIUS.get(asset_type, 2.6) + self._RADIUS.get(self.actors[other]["actor"].get("type"), 2.6)
            if d < need:
                return f"it would spawn {d:.1f} m from {other}'s spawn point (need ≥ {need:.1f} m; CARLA refuses overlapping spawns)"
        return None

    def compact_history(self, msgs: List[Dict]) -> None:
        """Keep the conversation small: drop images older than the newest one, and once the history
        passes SCENE_COMPACT_CHARS, blank the code of superseded submissions and shorten old
        rollout / interaction reports. The first message (scene description) is never touched."""
        def is_img(b):
            return isinstance(b, dict) and b.get("type") == "image"
        last_img = max((i for i, m in enumerate(msgs) if m["role"] == "user" and isinstance(m["content"], list)
                        and any(is_img(b) or (isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), list)
                                              and any(is_img(x) for x in b["content"])) for b in m["content"])), default=-1)
        for i, m in enumerate(msgs[1:last_img], start=1):
            if m["role"] != "user" or not isinstance(m["content"], list):
                continue
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), list):
                    if any(is_img(x) for x in b["content"]):
                        b["content"] = [x for x in b["content"] if not is_img(x)] + [{"type": "text", "text": "(older image removed)"}]
        size = sum(len(json.dumps(m["content"], default=str)) for m in msgs[1:])
        if size < int(os.environ.get("SCENE_COMPACT_CHARS", "60000")):
            return
        tail = len(msgs) - 4                       # the last two exchanges stay verbatim
        latest_submit, latest_report = {}, {}
        names = {}
        for i, m in enumerate(msgs):
            if m["role"] == "assistant" and isinstance(m["content"], list):
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        names[b["id"]] = b["name"]
                        if b["name"] == "submit_trajectory":
                            latest_submit[(b.get("input") or {}).get("label")] = b["id"]
                        if b["name"] in ("simulate_rollout", "check_interactions"):
                            latest_report[b["name"]] = b["id"]
        for i, m in enumerate(msgs[1:tail], start=1):
            if not isinstance(m["content"], list):
                continue
            for b in m["content"]:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use" and b["name"] == "submit_trajectory":
                    inp = b.get("input") or {}
                    if latest_submit.get(inp.get("label")) != b["id"] and len(str(inp.get("python_code", ""))) > 80:
                        inp["python_code"] = "# (superseded by a later submission for this label)"
                if b.get("type") == "tool_result":
                    name = names.get(b.get("tool_use_id"))
                    c = b.get("content")
                    text = c if isinstance(c, str) else " ".join(x.get("text", "") for x in (c or []) if isinstance(x, dict))
                    if name in ("simulate_rollout", "check_interactions", "submit_trajectory", "inspect_graph_node",
                                "find_nearby_nodes", "visualise_scene") and latest_report.get(name) != b.get("tool_use_id") \
                            and len(text) > 700:
                        b["content"] = text[:500] + " …(older result shortened)"

    def check_interactions(self) -> str:
        """Simulate every accepted actor under its motion spec and report how the scene plays out.

        Returns when each actor starts (delay / trigger), stops and finishes; for every pair the
        closest approach with both actors' speeds and states; and where paths cross, with the time
        each actor reaches the crossing — so you can tell whether the scenario's interaction (a
        crossing in front of the ego, a cut-in, an overtake) actually happens, and tune speeds,
        triggers and stops if it does not.
        """
        labels = [l for l in self.order if l in self.accepted]
        if len(labels) < 2:
            return "Need at least two accepted trajectories; submit the remaining actors first."
        sim = MC.simulate({l: {"path": MC.path_xy(self.accepted[l]), "spec": self.motion[l]} for l in labels})
        ego = next((l for l in labels if self.actors[l]["actor"].get("is_ego")), None)
        ev = "\n".join(f"  t={e['t']:>5}s  {e['actor']}: {e['event']}" for e in sim["events"]) or "  (no events)"
        never = [l for l in labels if not any(e["actor"] == l and e["event"].startswith("starts") for e in sim["events"])]
        out = f"Simulated {sim['steps'] * sim['dt']:.1f} s at {sim['dt']} s steps.\nEvents:\n{ev}\nPairs:\n" + \
              "\n".join("  " + l for l in MC.interactions(sim, ego))
        if never:
            out += f"\nNEVER STARTED within the horizon (trigger not met): {never}"
        return out

    def _plan_signature(self) -> str:
        return json.dumps({l: [self.code.get(l), self.motion.get(l)] for l in sorted(self.accepted)}, sort_keys=True, default=str)

    def simulate_rollout(self, horizon_s: float = 40.0) -> list:
        """Run the whole scene closed-loop in CARLA (rendering off) with the real executors and report what happens.

        Parameters
        ----------
        horizon_s : simulated seconds (default 40; long enough for the scenario's interaction to play out)

        Every actor — the ego too — is spawned and driven by BehaviorAgent / PedestrianAgent with its
        motion spec, from the scenario-start signal state. Returns per-actor progress, collisions,
        red-light and stop-sign runs, blocked actors, falls through the world, closest approach and
        minimum TTC to the ego, and a top-down plot of the tracks (numbers = seconds).
        """
        missing = [l for l in self.order if l not in self.accepted]
        if missing:
            return [{"type": "text", "text": f"Submit the remaining actors first: {missing}."}]
        import rollout as RO
        agents = []
        for label in self.order:
            a = self.actors[label]["actor"]
            agents.append({"label": label, "type": a.get("type"), "is_ego": bool(a.get("is_ego")),
                           "start_road_id": a["road_id"], "start_lane_id": a["lane_id"],
                           "start_section_id": a.get("section_id", 0), "start_distance_along_lane": a["waypoint_index"],
                           "trajectory": self.accepted[label], "motion": self.motion.get(label),
                           **({"blueprint": self.blueprints[label]} if label in self.blueprints else {})})
        world = next(iter(self.actors.values()))["ctx"].world
        # A 40 s default fails a long ego path on the clock rather than on the scenario: the gate then
        # reads "ego reached only 47% of its path" for a route that simply needs 80 s. Give the rollout
        # at least the time the ego needs at a slow-but-plausible 2.5 m/s, plus a margin.
        ego_path = next((self.accepted[l] for l in self.order
                         if self.actors[l]["actor"].get("is_ego") and l in self.accepted), None)
        needed = 0.0
        if ego_path:
            try:
                pts = MC.path_xy(ego_path)
                dist = sum(math.dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))
                needed = dist / 2.5 + 20.0
            except Exception:
                needed = 0.0
        horizon = max(10.0, min(max(float(horizon_s), needed), 120.0))
        try:
            report, png = RO.simulate(world, agents, horizon_s=horizon)
        except Exception as exc:
            return [{"type": "text", "text": f"ROLLOUT FAILED: {type(exc).__name__}: {exc}"}]
        self.rollouts += 1
        self.last_rollout = report
        for x in report.get("actors", []):
            self.blueprints.setdefault(x["actor"], x["type"])
        self._rollout_signature = self._plan_signature()
        text = RO.format_report(report)
        issues = self._blocking_issues(report)
        text += ("\nBLOCKING (finish() will refuse): " + "; ".join(issues)) if issues else "\nNo blocking problems — check the interaction matches the scenario, then finish()."
        blocks = [{"type": "text", "text": text}]
        if png:
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                       "data": base64.b64encode(png).decode()}})
        return blocks

    def _blocking_issues(self, report: Dict[str, Any]) -> List[str]:
        import re
        import rollout as RO
        issues = [f"{f['actor']} could not be spawned" for f in report.get("spawn_failures", [])]
        issues += [f"{f['actor']} fell through the world at {f['t']} s (its path leaves the road mesh)" for f in report.get("fell_through_world", [])]
        ego = report.get("ego")
        for a in report.get("actors", []):
            if a["actor"] == ego and a["started_at_s"] is None:
                issues.append("the ego never moved")
        # a collision is only acceptable when the scenario asks for one ("avoid a collision" does not)
        txt = re.sub(r"(avoid|avoiding|prevent|preventing|without|near)[\w\s-]{0,12}?(collision|crash|collid\w*|impact)|collision[- ]avoidance",
                     "", self.scenario_prompt, flags=re.I)
        crash_scenario = re.search(r"\b(collides?|colliding|collision|crash(es|ing)?|rear-ends?|impacts?|hits|struck)\b", txt, re.I)
        for c in ([] if crash_scenario else report.get("collisions", [])):
            issues.append(f"collision {c['actors'][0]} × {c['actors'][1]} at {c['t']} s near {c['xy']}")
        for r in report.get("red_light_runs", []):
            if r["actor"] == ego:
                issues.append(f"the ego runs a red light at {r['t']} s")
        x = report.get("peak_lateral_accel", {}).get(ego)
        if x and x["mps2"] > RO.LATERAL_WARN_MPS2:
            issues.append(f"harsh ego turn: {x['mps2']} m/s² lateral at {x['t']} s near {x['xy']} ({x['speed_mps']} m/s)")
        return issues

    def visualise_scene(self) -> list:
        """Draw every accepted trajectory on the road map in one image (start dot, direction arrow, label)."""
        if not self.accepted:
            return [{"type": "text", "text": "No accepted trajectories yet."}]
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import carla
        ctx0 = next(iter(self.actors.values()))["ctx"]
        pts_all = [(w.transform.location.x, w.transform.location.y) for tr in self.accepted.values() for w, _ in tr]
        minx, maxx = min(p[0] for p in pts_all) - 30, max(p[0] for p in pts_all) + 30
        miny, maxy = min(p[1] for p in pts_all) - 30, max(p[1] for p in pts_all) + 30
        fig, ax = plt.subplots(figsize=(8, 8), dpi=90)
        for w in ctx0.wmap.generate_waypoints(2.0):
            l = w.transform.location
            if minx <= l.x <= maxx and miny <= l.y <= maxy:
                ax.plot(l.x, l.y, ".", ms=2, color="#9aa4af" if w.lane_type == carla.LaneType.Driving else "#d8dde2")
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
        for k, (label, tr) in enumerate(self.accepted.items()):
            xs = [w.transform.location.x for w, _ in tr]; ys = [w.transform.location.y for w, _ in tr]
            c = colors[k % len(colors)]
            ego = self.actors[label]["actor"].get("is_ego")
            ax.plot(xs, ys, "-", color=c, lw=3 if ego else 2, label=f"{label}{' (ego)' if ego else ''}")
            ax.plot(xs[0], ys[0], "o", color=c, ms=8)
            if len(xs) > 1:
                ax.annotate("", xy=(xs[-1], ys[-1]), xytext=(xs[-2], ys[-2]), arrowprops=dict(arrowstyle="->", color=c, lw=2))
            ax.text(xs[0], ys[0], f" {label}", color=c, fontsize=9)
        ax.set_aspect("equal"); ax.set_xlim(minx, maxx); ax.set_ylim(miny, maxy); ax.legend(loc="upper right", fontsize=8)
        ax.set_title("All accepted trajectories (dot = start, arrow = end)")
        buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight"); plt.close(fig)
        missing = [l for l in self.order if l not in self.accepted]
        return [{"type": "text", "text": f"{len(self.accepted)} of {len(self.order)} actors drawn."
                 + (f" Not yet accepted: {missing}." if missing else "")},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(buf.getvalue()).decode()}}]

    def inspect_graph_node(self, road_id: int, lane_id: int, section_id: int = -1) -> str:
        """Topology of one lane of the road graph: entry/exit coordinates, length, junction flag, successor lanes.

        Parameters
        ----------
        road_id : road id
        lane_id : lane id (sign gives direction)
        section_id : lane section (-1 = every section of that lane)
        """
        if self.lane_table:
            rows = {k: v for k, v in self.lane_table.items()
                    if v["road"] == int(road_id) and v["lane"] == int(lane_id) and (int(section_id) < 0 or v["section"] == int(section_id))}
            if rows:
                return json.dumps(rows)
            same_road = sorted(k for k, v in self.lane_table.items() if v["road"] == int(road_id))
            return json.dumps({"error": f"no lane r{road_id}.s{section_id if int(section_id) >= 0 else '*'}.l{lane_id}",
                               "lanes_on_this_road": same_road or "no such road — see the ROAD GRAPH table"})
        ctx = next(iter(self.actors.values()))["ctx"]
        node = ctx.compressed_graph.get(f"({road_id}, {lane_id})")
        if not node:
            return json.dumps({"error": f"no graph node for ({road_id}, {lane_id})"})
        succ = []
        try:
            n1, n2 = ctx.grp._road_id_to_edge[road_id][0][lane_id]
            for s in ctx.grp._graph.successors(n2):
                e = ctx.grp._graph.edges[n2, s]
                succ.append({"road_id": e.get("road_id"), "lane_id": e.get("lane_id"), "type": str(e.get("type"))})
        except KeyError:
            pass
        return json.dumps({**node, "road_id": road_id, "lane_id": lane_id, "successors": succ})

    def find_nearby_nodes(self, label: str, max_results: int = 10) -> str:
        """Graph lanes nearest to an actor's spawn point, sorted by distance.

        Parameters
        ----------
        label : actor label
        max_results : how many lanes to return
        """
        if label not in self.actors:
            return f"ERROR: unknown label {label!r}"
        ctx = self.actors[label]["ctx"]
        sl = ctx.start_waypoint.transform.location
        if self.lane_table:
            rows = []
            for k, v in self.lane_table.items():
                d = min(math.hypot(v["entry"][0] - sl.x, v["entry"][1] - sl.y), math.hypot(v["exit"][0] - sl.x, v["exit"][1] - sl.y))
                rows.append({"lane": k, "name": v["name"], "type": v["type"], "junction": v["junction"], "turn": v["turn"],
                             "entry": v["entry"], "exit": v["exit"], "next": v["next"], "distance_m": round(d, 1)})
            rows.sort(key=lambda r: r["distance_m"])
            return json.dumps(rows[:int(max_results)])
        rows = []
        for key, val in ctx.compressed_graph.items():
            try:
                r, l = (int(x) for x in key.strip("()").split(","))
            except ValueError:
                continue
            rows.append({"road_id": r, "lane_id": l, "intersection": val.get("intersection"),
                         "road_type": val.get("road_type"), "entry": [round(c, 1) for c in val["entry"][:2]],
                         "distance_m": round(math.hypot(val["entry"][0] - sl.x, val["entry"][1] - sl.y), 1)})
        rows.sort(key=lambda r: r["distance_m"])
        return json.dumps(rows[:int(max_results)])

    def finish(self) -> str:
        """End planning. Needs every actor accepted and a simulate_rollout() of exactly this plan without blocking problems."""
        missing = [l for l in self.order if l not in self.accepted]
        if missing:
            return f"NOT FINISHED: no accepted trajectory yet for {missing}. Submit them first."
        if self.last_rollout is None or self._rollout_signature != self._plan_signature():
            return "NOT FINISHED: run simulate_rollout() on the final plan first (the plan changed since the last rollout)."
        issues = self._blocking_issues(self.last_rollout)
        ego = next((l for l in self.order if self.actors[l]["actor"].get("is_ego")), None)
        issues += [f"ego feasibility warning still open: {w}" for w in self.feasibility_warnings.get(ego, [])]
        if issues and self.rollouts < 4:
            return "NOT FINISHED: the last rollout has blocking problems — " + "; ".join(issues) + ". Fix them and roll out again."
        self._finished = True
        return "FINISHED: all trajectories accepted and rolled out" + (f" (unresolved after {self.rollouts} rollouts: {'; '.join(issues)})" if issues else ".")

    # ── loop plumbing ─────────────────────────────────────────────────────
    def execute_tool(self, tool_name: str, args: dict):
        args = self.cast_args(args)
        # labels and code must stay strings even if they look numeric
        for k in ("label", "python_code"):
            if k in args and not isinstance(args[k], str):
                args[k] = str(args[k])
        print(f"[{self.name}] {tool_name} {({k: (v if k != 'python_code' else f'<{len(v)} chars>') for k, v in args.items()})}")
        fn = {"submit_trajectory": self.submit_trajectory, "check_interactions": self.check_interactions,
              "simulate_rollout": self.simulate_rollout,
              "visualise_scene": self.visualise_scene, "inspect_graph_node": self.inspect_graph_node,
              "find_nearby_nodes": self.find_nearby_nodes, "finish": self.finish}.get(tool_name)
        return fn(**args) if fn else f"Unknown tool: {tool_name}"

    def _early_stop_code(self, fn_name, result):
        # finish() succeeded: end the loop without another model round-trip
        if fn_name == "finish" and self._finished:
            return "All trajectories accepted."
        return None

    def generate_all(self) -> Dict[str, Dict[str, Any]]:
        """Run the planning conversation. Returns {label: {trajectory, code, error}}; every
        actor without an accepted trajectory gets the on-road lane-follow fallback."""
        try:
            self.pipeline(self.scene_description())
        except Exception as exc:
            print(f"[{self.name}] planning conversation failed: {exc}")
            traceback.print_exc()
        out = {}
        for label in self.order:
            if label in self.accepted:
                out[label] = {"trajectory": self.accepted[label], "code": self.code.get(label), "error": None,
                              "motion": self.motion.get(label)}
                continue
            ctx, a = self.actors[label]["ctx"], self.actors[label]["actor"]
            fb = TrajectoryUtils.follow_lane(ctx, ctx.start_waypoint, 30)
            ok = bool(fb) and check_trajectory(ctx.wmap, fb, a.get("type"), ctx.start_waypoint)["ok"]
            why = (f"scene agent left no accepted trajectory ({self.rejections.get(label, 0)} rejected submission(s)); "
                   + ("used lane-follow fallback" if ok else "no on-road fallback"))
            print(f"[{self.name}] {label}: {why}")
            out[label] = {"trajectory": fb if ok else [], "code": None, "error": why,
                          "motion": MC.normalize(None, a.get("type"), bool(a.get("is_ego")))}
        return out

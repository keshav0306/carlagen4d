"""
layout_agent.py — map agent that composes maps with layout_dsl
===============================================================

The agent writes a map the way layout_dsl models it: first a decomposition
(cross-sections, road primitives, and which ports meet at joints or junctions),
then the program. Its tools give named, structured feedback instead of an island
count:

  layout_reference()         API, modelling rules and worked examples
  run_layout(code)           execute + compile: errors / warnings addressed by joint,
                             junction or road, open ports, connecting roads, picture
  describe(name)             one road's ports (poses, lanes with lateral intervals)
                             and sections, or one junction's connecting roads
  check_routes(routes_json)  routes in the compiled lane graph AND in CARLA's
                             OpenDRIVE parser (offline), plus map-wide dead ends,
                             U-turns and route-graph pieces
  finish(summary)            accepted only when the last run compiled with no errors

Usage
-----
    python carlagen4d/layout_agent.py "a T-junction whose stem meets at 60 degrees ..." --out outputs/layout_runs/t1

"""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import math
import os
import sys
import textwrap
import time
import traceback
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_CARLA_API = os.path.join(os.environ.get("CARLA_ROOT", os.path.expanduser("~/carla")), "PythonAPI", "carla")

from base_agent import BaseAgent  # noqa: E402
import layout_dsl  # noqa: E402

_EXAMPLES_DIR = os.path.join(os.path.dirname(HERE), "webui", "debug_cases")
_EXAMPLE_CASES = ["layout_asym_t", "layout_onramp_merge", "layout_5way_mixed", "layout_asym_corridor", "layout_overpass"]

LAYOUT_API = textwrap.dedent('''
    layout_dsl API (everything below is already imported in run_layout programs)
    ==========================================================================
    Frame: x east, y north, headings in degrees counter-clockwise from +x (0 = east, 90 = north).

    CROSS-SECTIONS
      Profile(left="...", right="...", offset=0.0)
          lanes listed from the centre line OUTWARD: "driving 3.5 x2, shoulder 2.5 @tag"
          right lanes carry traffic along the road, left lanes against it (right-hand traffic)
          types: driving shoulder sidewalk biking parking median border restricted bidirectional
          offset shifts the whole cross-section left of the reference line (m)
      two_way(lanes=1, width=3.5, lanes_left=None, shoulder=0, sidewalk=0, median=0)
      one_way(lanes=1, width=3.5, shoulder_right=0, shoulder_left=0, sidewalk_right=0, sidewalk_left=0)
          one-way: the reference line is the carriageway's LEFT edge
      at(s, profile, taper=0)  profile change: `profile` holds from s on, reached over `taper` m before s;
                               negative s counts from the road end. Lanes pair by type (inner lanes first,
                               or by @tag); unpaired lanes widen from / narrow to 0 over the taper.

    GEOMETRY PIECES
      line(length)   arc(length, radius)   turn(radius, angle_deg)   spiral(length, start_radius, end_radius)
          radius > 0 bends left, < 0 right; None = straight (spiral(20, None, 60) eases into a 60 m curve)
      pose(x, y, heading)   offset_pose(pose_or_port, ahead=0, left=0, turn_deg=0)
      radial(cx, cy, bearing_deg, distance, facing="out"|"in")
          pose on a circle round (cx, cy); "out" = heading away (a road STARTING at a junction),
          "in" = heading toward the centre (a road ENDING at a junction)

    LAYOUT
      L = Layout("name")
      r = L.road(name, start, geometry=None, end=None, profile=None, road_type="town", speed=None, z=None, join=True)
          start: pose or Port. Starting at a port continues out of it, JOINS it and inherits its cross-section.
          geometry: list of pieces. Without geometry give end= (pose or Port): a smooth curve is fitted and,
          for a Port, joined. end pose heading = ARRIVING heading.
          road_type: town / rural / motorway (sets the speed limit)
          z: elevation (m). A number, (z_start, z_end), or knots [(s, z), ...] (negative s from the end,
             "end" = road end). Height eases between knots and is LEVEL at every knot, e.g.
             z=[(0, 0), (70, 6), (-70, 6), ("end", 0)] is a flat-topped bridge. Default: the height of
             the port the road starts at / runs into (so chained roads stay level with each other).
      r.start, r.end          Ports. port.pose = (x, y, heading pointing OUT of the road); port.profile; port.lanes()
      L.join(port_a, port_b, lanes=None)
          1:1 continuation. Positions must coincide (< 5 cm), headings continue straight, and every lane must
          meet a lane of the same type at the same lateral place — otherwise an error names the lane.
          lanes={a_lane_id: b_lane_id} forces a pairing.
      L.junction(name, ports, through="auto", movements="auto", forbid=(), turn_lanes=1, carry_edges="auto",
                 allow_uturns=False)
          ports that meet (2+). The compiler builds every connecting road:
            * through: a two-way road for each mutually opposite port pair (auto) carrying all lanes
            * one connecting road per remaining movement (from_port, to_port): left turns use the innermost
              lanes, right turns the outermost, near-straight merges/diverges land on the side they come from
          movements: "auto" = all except U-turns and forbid; or [(from_port, to_port), (from, to, n_lanes)]
          carry_edges: shoulders/sidewalks continue through the junction ("auto" = only if no movement
          turns more than 35°, i.e. merges and diverges)
      net = L.compile()        # ALWAYS end the program with this
          net.report()  net.errors  net.warnings  net.describe(name)  net.route(road, lane, road2, lane2)
          net.lane_point(road, s_frac, lane)  net.export_xodr(path)  net.render_to_file(path)
      Lane ids: right lanes -1, -2, ... (inner -> outer), left lanes 1, 2, ...

    MODELLING RULES
      1. Decompose first. Write, as a comment block at the top of the program:
         PROFILES  every distinct cross-section
         ROADS     each road: where it starts, its geometry, its profile at each end and where it changes
         CONNECTIONS  each joint (port~port) and each junction (its ports; restricted movements; one-way arms)
      2. A port meets at most ONE joint or junction. Unconnected ports are map edges.
      3. Junction arms: put arm ports on a circle round the junction centre with radial(); the radius must
         clear the arms' half-widths so arms do not overlap (roughly radius >= widest arm width + 4 m;
         10–25 m typical). Arms at shallow angles to each other need a larger radius.
      4. A joint needs identical cross-sections at the ports: change profiles INSIDE a road with at(...),
         or start the next road at the port (it inherits the profile).
      5. One-way roads: the lanes point in the road direction, so a one-way road ENDING at a junction
         is inbound and one STARTING there is outbound.
      6. Ramps: a merge/diverge is a junction of three ports (mainline in, mainline out, ramp). Give the
         downstream mainline an extra lane (acceleration lane) and drop it later with at(-s, profile, taper).
      7. Read every error and warning; fix the geometry or profiles instead of forcing lanes.
      8. Heights: roads that cross without a junction must be ≥ 4.5 m apart vertically where they overlap
         (errors: overlap at the same height, clearance < 4.5 m). Peak grade of an eased climb = 1.5 × rise ÷
         run: keep it ≤ 8% (warning above, error above 15%), so a 6.5 m rise needs ≥ ~125 m. Junctions are
         level: every port of a junction at the same height (ramps climb on their own road before the
         junction). The picture draws higher roads on top with a bold outline and labels "z start→end (max)".
''').strip()

LAYOUT_SYSTEM = textwrap.dedent('''
    You design drivable road maps for CARLA with layout_dsl. A map is primitives (roads with cross-sections
    and reference-line geometry) plus explicit connections (ports that meet at joints or junctions). Most
    of the work is the decomposition: which cross-sections exist, which roads carry them, where each
    road's ends are, and which ends meet.

    Workflow:
      1. Call layout_reference() once.
      2. Write the decomposition (profiles, roads, connections) as a comment block, then the program.
         The program must build a Layout and bind  net = L.compile().
      3. run_layout(code). Fix every error. Warnings describe visible defects (kinks, width steps,
         overlapping arms) — fix them unless the prompt asks for that feature.
      4. describe(name) when you need a port's exact pose or lane positions.
      5. check_routes() with the movements the prompt implies (and ones that must be impossible, e.g. against
         a one-way road). Both the compiled lane graph and CARLA's parser must agree.
      6. finish(summary) once the map compiles with no errors, the routes pass and the picture matches the prompt.


    Rules: use print() to inspect, never raise SystemExit. Do not import anything else. Keep road names
    short and unique (letters, digits, _ and -).
''').strip()


# Run-level cap on the model's total output tokens (all calls together). A run that
# reaches it stops before its next call and keeps the last successful map. The A/B
# runs used 17k-61k; a reply cut off at the per-call cap still counts in full.
OUTPUT_TOKEN_BUDGET = int(os.environ.get("LAYOUT_OUTPUT_TOKEN_BUDGET", "500000"))
# Per-call output cap: the models' maximum (128K; the backend streams every call). The base
# agents default to 24K, which cut long map programs off mid tool call; runs are bounded by
# OUTPUT_TOKEN_BUDGET instead.
MAX_TOKENS_PER_CALL = int(os.environ.get("LAYOUT_MAX_TOKENS", "128000"))
# Reasoning effort: the API default (high) unless LAYOUT_EFFORT / ANTHROPIC_EFFORT set one.
# Low effort was 2.5-4x faster, but on the paper's map prompts the maps were worse than the
# default-effort runs (e.g. the cloverleaf experiment), so the default is back to high.
DEFAULT_EFFORT = os.environ.get("LAYOUT_EFFORT") or os.environ.get("ANTHROPIC_EFFORT") or None
# Ending the run automatically once a clean compile's route checks pass made runs shorter but
# the maps worse (it stopped before the agent compared the picture with the prompt: blocks
# implied by "each arm contains a row of blocks" were never built). Off unless LAYOUT_AUTO_FINISH=1.
AUTO_FINISH = os.environ.get("LAYOUT_AUTO_FINISH", "0").strip() in ("1", "true", "yes", "on")


class OutputBudgetExceeded(RuntimeError):
    pass


class LayoutAgent(BaseAgent):
    def __init__(self, model: Optional[str] = None, out_dir: Optional[str] = None,
                 max_iterations: int = 30, thinking_budget: Optional[int] = None,
                 output_token_budget: int = OUTPUT_TOKEN_BUDGET, effort: Optional[str] = None,
                 max_tokens_per_call: int = MAX_TOKENS_PER_CALL):
        super().__init__("LayoutAgent", LAYOUT_SYSTEM, model, thinking_budget, max_iterations=max_iterations)
        self.output_token_budget = int(output_token_budget)
        self.effort = effort or DEFAULT_EFFORT
        self.max_tokens_per_call = int(max_tokens_per_call)
        self.output_tokens = 0
        self.llm_calls = 0
        self.stop_reason: Optional[str] = None
        self.out_dir = os.path.abspath(out_dir or os.path.join(os.getcwd(), "layout_agent_out"))
        os.makedirs(self.out_dir, exist_ok=True)
        self.net = None
        self.code: Optional[str] = None
        self.runs = 0
        self.finished = False
        self.summary = ""
        self.log: List[Dict[str, Any]] = []
        self.tools = self.build_tools_from_functions([
            self.layout_reference, self.run_layout, self.describe, self.check_routes, self.finish])

    # ── tools ─────────────────────────────────────────────────────────────
    def layout_reference(self) -> str:
        """The layout_dsl API, modelling rules and worked example programs."""
        parts = [LAYOUT_API, "\nWORKED EXAMPLES"]
        for slug in _EXAMPLE_CASES:
            p = os.path.join(_EXAMPLES_DIR, slug, "map_dsl.py")
            if os.path.isfile(p):
                parts.append(f"\n# ---- example: {slug} ----\n" + open(p).read())
        return "\n".join(parts)

    def run_layout(self, code: str) -> Any:
        """Execute a layout_dsl program and compile it.

        Parameters
        ----------
        code : complete program; layout_dsl names are pre-imported; it must bind net = L.compile()

        Returns a JSON report (errors and warnings addressed by joint / junction / road, open ports,
        roads with port poses, junction connecting roads, pieces of the traffic-lane graph, printed
        output) followed by a rendering of the map.
        """
        self.runs += 1
        ns: Dict[str, Any] = {"__name__": "__layout__"}
        exec("from layout_dsl import *", ns)
        buf = io.StringIO()
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, "<layout>", "exec"), ns)
        except SystemExit:
            return json.dumps({"success": False, "error": "do not raise SystemExit; print() what you need",
                               "stdout": buf.getvalue()[-4000:]})
        except Exception as exc:
            tb = traceback.format_exc()
            lines = [l for l in tb.splitlines() if '"<layout>"' in l or not l.startswith("  File")]
            return json.dumps({"success": False, "error": f"{type(exc).__name__}: {exc}",
                               "traceback": "\n".join(lines[-12:]), "stdout": buf.getvalue()[-4000:]})
        net = ns.get("net")
        if net is None or not isinstance(net, layout_dsl.CompiledLayout):
            L = next((v for v in ns.values() if isinstance(v, layout_dsl.Layout)), None)
            if L is None:
                return json.dumps({"success": False, "error": "the program must build a Layout and bind net = L.compile()",
                                   "stdout": buf.getvalue()[-4000:]})
            net = L.compile()
        self.net, self.code = net, code
        png = os.path.join(self.out_dir, f"run_{self.runs:02d}.png")
        try:
            net.render_to_file(png)
        except Exception as exc:
            png = None
            print(f"[{self.name}] render failed: {exc}")
        payload = self._summary(net)
        payload["stdout"] = buf.getvalue()[-4000:]
        payload["seconds"] = round(time.time() - t0, 2)
        self.log.append({"tool": "run_layout", "run": self.runs, "errors": len(net.errors), "warnings": len(net.warnings),
                         "diagnostics": payload["errors"] + payload["warnings"]})
        print(f"[{self.name}] run {self.runs}: {len(net.errors)} error(s), {len(net.warnings)} warning(s)"
              + "".join(f"\n    {d}" for d in payload["errors"] + payload["warnings"]))
        text = json.dumps(payload, indent=1)
        if png and os.path.isfile(png):
            return [{"type": "text", "text": text},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": base64.b64encode(open(png, "rb").read()).decode()}}]
        return text

    def _summary(self, net) -> Dict[str, Any]:
        L = net.layout

        def pose(p):
            x, y, h = p.pose
            return [round(x, 2), round(y, 2), round(h % 360, 1)]
        comps = net.components()
        return {
            "success": True,
            "errors": [f"{d['where']}: {d['message']}" for d in net.errors],
            "warnings": [f"{d['where']}: {d['message']}" for d in net.warnings],
            "open_ports": [f"{p.label} at {pose(p)}" for p in L.open_ports()],
            "roads": [{"name": r.name, "length": round(r.ref.length, 1), "start": pose(r.start), "end": pose(r.end),
                       "start_uses": L._port_use.get(r.start.label, "open"), "end_uses": L._port_use.get(r.end.label, "open")}
                      for r in L.roads.values()],
            "junctions": [{"name": j["name"], "ports": [p.label for p in j["ports"]],
                           "connecting_roads": net.jroads.get(j["name"], [])} for j in L.junctions],
            "traffic_lane_pieces": len(comps),
            "note": ("a two-way road with no junction has one piece per direction" if len(comps) > 1 else ""),
        }

    def describe(self, name: str) -> str:
        """Ports (pose, lanes with lateral intervals and flow), geometry and sections of one road,
        or the ports and connecting roads of one junction, from the last successful run.

        Parameters
        ----------
        name : a road or junction name
        """
        if self.net is None:
            return "run_layout first"
        try:
            return json.dumps(self.net.describe(name), indent=1)
        except KeyError as exc:
            return str(exc)

    def check_routes(self, routes_json: str = "[]") -> str:
        """Check routes and map-wide drivability on the last compiled map.

        Parameters
        ----------
        routes_json : JSON list of {"name": "...", "from": {"road": "a", "lane": -1, "at": 0.3}, "to": {"road": "b", "lane": -1, "at": 0.7}, "expect": true}; lane ids as in describe() (right lanes negative)

        Returns per-route results from the compiled lane graph and from CARLA's OpenDRIVE parser, plus dead-end
        lanes, U-turn connectors and pieces of CARLA's driving route graph.
        """
        if self.net is None:
            return "run_layout first"
        try:
            routes = json.loads(routes_json) if routes_json else []
        except json.JSONDecodeError as exc:
            return f"routes_json is not valid JSON: {exc}"
        res = carla_checks(self.net, routes)
        self.log.append({"tool": "check_routes", "passed": res.get("all_passed"), "routes": len(routes)})
        self.last_checks = res
        self._checked_code = self.code
        if AUTO_FINISH and self._auto_finish_ready():
            res["note"] = "The map compiles with no errors or warnings and every route passes: the design is accepted and the run ends now."
        return json.dumps(res, indent=1)

    def _auto_finish_ready(self) -> bool:
        """Latest compile has no errors or warnings, and a route check with at least one route,
        run on that same program, passed in both the lane graph and CARLA's parser."""
        chk = getattr(self, "last_checks", None) or {}
        return (self.net is not None and not self.net.errors and not self.net.warnings
                and getattr(self, "_checked_code", None) == self.code
                and bool(chk.get("all_passed")) and len(chk.get("routes") or []) >= 1
                and chk.get("carla_parse") == "ok")

    def finish(self, summary: str) -> str:
        """End the design once the last run compiled with no errors.

        Parameters
        ----------
        summary : two or three sentences on how the map was decomposed and what was verified
        """
        if self.net is None:
            return "NOT FINISHED: nothing has compiled yet"
        if self.net.errors:
            return f"NOT FINISHED: the last run has {len(self.net.errors)} error(s); fix them first"
        self.finished, self.summary = True, summary
        return "FINISHED"

    # ── loop plumbing ─────────────────────────────────────────────────────
    def _post(self, system_text, msgs):
        if self.output_tokens >= self.output_token_budget:
            raise OutputBudgetExceeded(
                f"output-token budget reached: {self.output_tokens:,} of {self.output_token_budget:,} tokens "
                f"used over {self.llm_calls} calls")
        # effort and the per-call cap apply to THIS agent's calls only: in the pipeline the
        # map stage shares a process with the background / foreground agents
        backend = sys.modules.get("anthropic_agent")
        saved_cap = getattr(backend, "MAX_OUTPUT_TOKENS", None)
        saved_effort = os.environ.get("ANTHROPIC_EFFORT")
        try:
            if backend is not None and saved_cap is not None:
                backend.MAX_OUTPUT_TOKENS = max(saved_cap, self.max_tokens_per_call)
            if self.effort:
                os.environ["ANTHROPIC_EFFORT"] = self.effort
            msg = super()._post(system_text, msgs)
        finally:
            if backend is not None and saved_cap is not None:
                backend.MAX_OUTPUT_TOKENS = saved_cap
            if saved_effort is None:
                os.environ.pop("ANTHROPIC_EFFORT", None)
            else:
                os.environ["ANTHROPIC_EFFORT"] = saved_effort
        self.llm_calls += 1
        self.output_tokens += int(((msg or {}).get("usage") or {}).get("output_tokens") or 0)
        return msg

    def execute_tool(self, tool_name: str, args: dict):
        for k in ("code", "routes_json", "name", "summary"):
            if k in args and not isinstance(args[k], str):
                args[k] = json.dumps(args[k]) if k == "routes_json" else str(args[k])
        print(f"[{self.name}] {tool_name} " + ", ".join(f"{k}=<{len(v)} chars>" if isinstance(v, str) and len(v) > 80 else f"{k}={v}"
                                                         for k, v in args.items()))
        fn = {"layout_reference": self.layout_reference, "run_layout": self.run_layout, "describe": self.describe,
              "check_routes": self.check_routes, "finish": self.finish}.get(tool_name)
        return fn(**args) if fn else f"Unknown tool: {tool_name}"

    def _early_stop_code(self, fn_name, result):
        if fn_name == "finish" and self.finished:
            return f"```python\n{self.code}\n```"
        if AUTO_FINISH and fn_name == "check_routes" and not self.finished and self._auto_finish_ready():
            # a clean map whose routes pass is done: without this the agent kept re-checking
            # (11 describe + 11 check_routes after a clean compile) until the 30-call limit
            n = len((self.last_checks or {}).get("routes") or [])
            self.finished = True
            self.finished_by = "auto"
            self.summary = self.summary or (f"Auto-finished: compile {self.runs} has 0 errors and 0 warnings, and all {n} "
                                            f"route check(s) pass in the lane graph and CARLA's parser.")
            self.log.append({"tool": "auto_finish", "run": self.runs, "routes": n})
            print(f"[{self.name}] auto-finish: clean compile and {n}/{n} routes pass")
            return f"```python\n{self.code}\n```"
        return None

    def design(self, prompt: str) -> Dict[str, Any]:
        """Run the conversation; write layout.py, map.xodr, map.png and result.json to out_dir."""
        t0 = time.time()
        try:
            if self.pipeline(prompt) is None and not self.finished:
                self.stop_reason = f"call limit reached ({self.max_iterations} turns)"
        except OutputBudgetExceeded as exc:
            self.stop_reason = str(exc)
            print(f"[{self.name}] stopped: {exc}")
        except Exception as exc:
            self.stop_reason = f"conversation failed: {type(exc).__name__}: {exc}"
            print(f"[{self.name}] conversation failed: {exc}")
            traceback.print_exc()
        out = {"prompt": prompt, "finished": self.finished, "summary": self.summary, "runs": self.runs,
               "seconds": round(time.time() - t0, 1), "stop_reason": None if self.finished else self.stop_reason,
               "output_tokens": self.output_tokens, "output_token_budget": self.output_token_budget,
               "effort": self.effort, "max_tokens_per_call": self.max_tokens_per_call, "model": self.model,
               "finished_by": getattr(self, "finished_by", "finish" if self.finished else None),
               "llm_calls": self.llm_calls, "log": self.log}
        if self.net is not None:
            open(os.path.join(self.out_dir, "layout.py"), "w").write(self.code)
            self.net.export_xodr(os.path.join(self.out_dir, "map.xodr"))
            self.net.render_to_file(os.path.join(self.out_dir, "map.png"))
            out.update(errors=len(self.net.errors), warnings=len(self.net.warnings), report=self.net.report())
        json.dump(out, open(os.path.join(self.out_dir, "result.json"), "w"), indent=1)
        return out


# ─────────────────────────────────────────────────────── CARLA checks ─────
def carla_checks(net, routes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Routes in the compiled lane graph and in CARLA's offline OpenDRIVE parse."""
    out: Dict[str, Any] = {"routes": []}
    cmap = grp = None
    try:
        for p in (_CARLA_API,):
            if p not in sys.path:
                sys.path.append(p)
        import carla
        import xml.etree.ElementTree as ET
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        xodr = net.to_xodr()
        cmap = carla.Map(net.name, xodr)
        grp = GlobalRoutePlanner(cmap, 2.0)
        names = {int(r.get("id")): r.get("name") for r in ET.fromstring(xodr).findall("road")}
        links = {int(r.get("id")): {e.tag for e in (r.find("link") if r.find("link") is not None else [])}
                 for r in ET.fromstring(xodr).findall("road")}
        out["carla_parse"] = "ok"
    except Exception as exc:
        out["carla_parse"] = f"unavailable or failed: {type(exc).__name__}: {exc}"

    ok_all = True
    for rt in routes:
        item: Dict[str, Any] = {"name": rt.get("name") or f"{rt['from']['road']} -> {rt['to']['road']}",
                                "expect": bool(rt.get("expect", True))}
        try:
            fr, to = rt["from"], rt["to"]
            lf, lt = int(fr.get("lane", -1)), int(to.get("lane", -1))
            path = net.route(fr["road"], lf, to["road"], lt)
            if path is None and fr["road"] == to["road"] and lf == lt:
                # same road and lane: reachable directly when the target lies ahead in the lane's direction
                r = net.croads[fr["road"]]
                sa, sb = float(fr.get("at", 0.5)) * r.length, float(to.get("at", 0.5)) * r.length
                ahead = (sb > sa) if lf < 0 else (sb < sa)
                if ahead:
                    path = [fr["road"]]
            item["lane_graph"] = {"found": path is not None, "via": path}
            if cmap is not None:
                import carla
                xa, ya, _ = net.lane_point(fr["road"], float(fr.get("at", 0.5)), int(fr.get("lane", -1)))
                xb, yb, _ = net.lane_point(to["road"], float(to.get("at", 0.5)), int(to.get("lane", -1)))
                za, zb = net.lane_z(fr["road"], float(fr.get("at", 0.5))), net.lane_z(to["road"], float(to.get("at", 0.5)))
                la, lb = carla.Location(x=xa, y=-ya, z=za), carla.Location(x=xb, y=-yb, z=zb)
                try:
                    r = grp.trace_route(la, lb)
                    found = bool(r) and r[-1][0].transform.location.distance(lb) < 8
                    via = []
                    for w, _o in r:
                        nm = names.get(w.road_id)
                        if not via or via[-1] != nm:
                            via.append(nm)
                except Exception as exc:
                    found, via = False, [f"no path: {exc}"]
                item["carla"] = {"found": found, "via": via[:14]}
            agree = [v["found"] for k, v in item.items() if k in ("lane_graph", "carla")]
            item["passed"] = all(f == item["expect"] for f in agree)
        except Exception as exc:
            item.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        ok_all &= bool(item.get("passed"))
        out["routes"].append(item)

    if cmap is not None:
        import carla
        import networkx as nx
        dead, uturn, seen = [], [], set()
        for a, _b in cmap.get_topology():
            if a.lane_type != carla.LaneType.Driving or (a.road_id, a.section_id, a.lane_id) in seen:
                continue
            seen.add((a.road_id, a.section_id, a.lane_id))
            wps, cur = [], a                     # not next_until_lane_end: it crashes near open ends of
            for _ in range(200000):              # multi-section roads (CARLA 0.9.15)
                nxt = cur.next(1.0)
                if len(nxt) != 1 or nxt[0].road_id != a.road_id:
                    break
                wps.append(nxt[0])
                cur = nxt[0]
            wps = wps or [a]
            if a.is_junction and len(wps) > 1:
                dh = abs((wps[-1].transform.rotation.yaw - a.transform.rotation.yaw + 180) % 360 - 180)
                if dh > 135:
                    uturn.append(f"{names.get(a.road_id)} lane {a.lane_id}")
            if wps[-1].road_id == a.road_id and ("successor" if a.lane_id < 0 else "predecessor") not in links.get(a.road_id, set()):
                continue                                          # map edge
            if not wps[-1].next(1.5):
                dead.append(f"{names.get(a.road_id)} lane {a.lane_id}")
        nodes = set()
        for u, v, dat in grp._graph.edges(data=True):
            if dat.get("entry_waypoint") is not None and dat["entry_waypoint"].lane_type == carla.LaneType.Driving:
                nodes.update((u, v))
        comps = list(nx.weakly_connected_components(grp._graph.subgraph(nodes)))
        out.update(dead_end_lanes=dead, uturn_connectors=uturn, carla_route_graph_pieces=len(comps))
        ok_all &= not dead and not uturn
    out["lane_graph_pieces"] = len(net.components())
    out["all_passed"] = ok_all
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--max-iterations", type=int, default=30)
    ap.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"],
                    help=f"reasoning effort (default {DEFAULT_EFFORT})")
    ap.add_argument("--output-token-budget", type=int, default=OUTPUT_TOKEN_BUDGET,
                    help="stop the run once the model has produced this many output tokens in total")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(HERE), "outputs", "layout_runs", time.strftime("%Y%m%d_%H%M%S"))
    agent = LayoutAgent(model=a.model, out_dir=out, max_iterations=a.max_iterations,
                        output_token_budget=a.output_token_budget, effort=a.effort)
    res = agent.design(a.prompt)
    print(json.dumps({k: v for k, v in res.items() if k != "log"}, indent=1))


if __name__ == "__main__":
    main()

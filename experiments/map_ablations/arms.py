"""Ablation arms for the map-generation agent.

Ours is DSL + compile loop (arm A: the unmodified LayoutAgent under a shared wall-clock
budget). Arms B and C each remove exactly one of those, holding everything else fixed -- same
model, same reasoning effort, same max_iterations, same per-call and per-run output-token
budgets, same prompts. Arm D (high_level_api/arm_d.py) replaces the DSL with the SUMO
node/edge API.

  arm B "no DSL"   : the agent writes raw OpenDRIVE XML. The loop is KEPT: every submission is
                     parsed by CARLA and the parse error, geometry stats, dead ends and route
                     results come back, so it can iterate exactly as the DSL agent does.
  arm C "no loop"  : the agent writes layout_dsl exactly as Ours does, but gets ONE compile and
                     no route checks. The run ends after that compile.

Arm C is a subclass of the real LayoutAgent rather than a copy, so the prompt, the reference
text and the compile path are literally the same code; only the iteration is removed. That
matters: a reimplementation would confound "no loop" with "different agent".
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import textwrap
import time
import traceback
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common import paths  # noqa: E402

paths.add_src_to_path()

from base_agent import BaseAgent          # noqa: E402
import layout_agent as LA                 # noqa: E402


# Per-run wall-clock budget. Checked BEFORE each LLM call, never mid-call, so a run can
# overshoot by at most one call; the sweep driver keeps a hard subprocess timeout as a backstop.
# It is deliberately a graceful stop rather than a kill: a killed process loses the map it had
# already produced, which would score a run that had a valid map and was merely polishing it as
# a total failure -- and that error would fall hardest on the slowest arm, biasing the very
# comparison the ablation exists to make. 1200 s leaves typical runs untouched and bites only
# the slowest tail.
TIME_BUDGET_S = float(os.environ.get("ABLATION_TIME_BUDGET", "1200"))


class TimeBudgetExceeded(RuntimeError):
    pass


def _check_deadline(agent):
    t0 = getattr(agent, "_t_start", None)
    budget = getattr(agent, "time_budget", 0) or 0
    if t0 and budget and (time.time() - t0) > budget:
        raise TimeBudgetExceeded(
            f"time budget reached: {time.time() - t0:.0f}s of {budget:.0f}s "
            f"over {agent.llm_calls} calls")


# ═════════════════════════════════════════ arm A — Ours, under the same budget ═══
class RefAgent(LA.LayoutAgent):
    """Ours: the unmodified LayoutAgent, given only the shared wall-clock budget.

    The reference row cannot be lifted from the main 250-prompt run: those runs had no budget,
    and for the base and novel sets the driver of the day wrote a result file carrying neither
    `finished` nor any token count, so two thirds of the subset is not scored on the same
    definition the arms use. Re-running here puts all three arms on one driver, one budget and
    one definition of success. Nothing about the agent itself is changed -- all five tools, the
    original termination rule and the original early-stop path are inherited untouched.
    """

    ARM = "A_ours"

    def __init__(self, *a, time_budget: float = TIME_BUDGET_S, **kw):
        super().__init__(*a, **kw)
        self.time_budget = float(time_budget)
        self._t_start = time.time()

    def _post(self, system_text, msgs):
        _check_deadline(self)
        return super()._post(system_text, msgs)

    def design(self, prompt):
        res = super().design(prompt)
        sr = res.get("stop_reason") or ""
        if "TimeBudgetExceeded" in sr:
            res["stop_reason"] = sr.split("TimeBudgetExceeded: ")[-1]
            res["stopped_on"] = "time_budget"
            json.dump(res, open(os.path.join(self.out_dir, "result.json"), "w"), indent=1)
        return res


# ══════════════════════════════════════════════════ arm C — DSL, no loop ═══
class NoLoopAgent(LA.LayoutAgent):
    """layout_dsl with a single compile and no route checks.

    Only `layout_reference` and `run_layout` are exposed. describe() and check_routes() are
    withheld because both are part of the inspect-and-repair loop this arm is meant to remove,
    and the run terminates as soon as the first program has compiled -- successfully or not.
    Whatever that compile produced is what gets exported, which is the point of the ablation.
    """

    ARM = "C_no_loop"

    def design(self, prompt):
        """Relabel a time-budget stop.

        LayoutAgent.design catches every exception and writes stop_reason="conversation
        failed: ...". The map is still exported (that happens after the try block), so nothing
        is lost, but a budget stop would be indistinguishable from a genuine crash when the
        results are tallied. Rewrite it to an explicit marker instead.
        """
        res = super().design(prompt)
        sr = res.get("stop_reason") or ""
        if "TimeBudgetExceeded" in sr:
            res["stop_reason"] = sr.split("TimeBudgetExceeded: ")[-1]
            res["stopped_on"] = "time_budget"
            json.dump(res, open(os.path.join(self.out_dir, "result.json"), "w"), indent=1)
        return res

    def __init__(self, *a, time_budget: float = TIME_BUDGET_S, **kw):
        super().__init__(*a, **kw)
        self.name = "NoLoopAgent"
        self.time_budget = float(time_budget)
        self._t_start = time.time()
        self.tools = self.build_tools_from_functions([self.layout_reference, self.run_layout])

    def _post(self, system_text, msgs):
        _check_deadline(self)
        return super()._post(system_text, msgs)

    def run_layout(self, code: str) -> Any:
        if self.runs >= 1:                      # belt and braces; _early_stop_code ends it first
            return json.dumps({"success": False,
                               "error": "single-shot arm: only one compile is allowed"})
        return super().run_layout(code)

    def _early_stop_code(self, fn_name, result):
        """Termination goes through here, not through self.finished.

        The pilot exposed this: setting self.finished inside run_layout did NOT end the
        conversation (BaseAgent's loop only stops when _early_stop_code returns a string), so
        the arm went on to compile 2 and 4 times and was still iterating on diagnostics -- i.e.
        it was not the ablation it claimed to be. Returning the program here ends the run on the
        first compile, which is the whole point of the arm.

        `finished` is set to whether that one compile was CLEAN, not to True unconditionally:
        this arm never gets to call finish(), so "finished" has to mean "produced a map with no
        compile errors in one shot" for it to be comparable with the other arms at all.
        """
        if fn_name == "run_layout" and self.runs >= 1:
            self.finished = self.net is not None and not self.net.errors
            self.finished_by = "single_shot"
            self.summary = ("single-shot arm: the run ends after the first compile "
                            f"({len(self.net.errors) if self.net else 0} error(s), "
                            f"{len(self.net.warnings) if self.net else 0} warning(s))")
            return f"```python\n{self.code}\n```"
        return None


# ═════════════════════════════════════════════ arm B — raw OpenDRIVE, loop ═══
XODR_SYSTEM = textwrap.dedent('''
    You write road maps for CARLA directly as OpenDRIVE (.xodr) XML. A map is <road> elements with
    reference-line geometry (line, arc, spiral, poly3, paramPoly3), laneSections with left/center/right
    lanes, <link> predecessor/successor relations, and <junction> elements with connections and
    laneLinks joining the incoming roads to the connecting roads.

    Workflow:
      1. Call xodr_reference() once.
      2. Write the decomposition (which roads exist, their geometry, which ends meet) as a comment,
         then the complete XML document.
      3. submit_xodr(xml). It is parsed by CARLA's own OpenDRIVE parser. Fix every parse error.
         The report also gives road/junction/lane counts, dead-end lanes and the map extent, and a
         picture of the parsed result. Fix defects you can see.
      4. check_routes() with the movements the prompt implies, given as world (x, y) start and end
         points. They are planned with CARLA's route planner on the parsed map.
      5. finish(summary) once it parses, the routes pass and the picture matches the prompt.

    Emit a complete document beginning with <?xml version="1.0"?> and <OpenDRIVE>. Lengths are metres,
    headings radians counter-clockwise from +x. Geometry s-offsets must be contiguous and each road's
    geometry lengths must sum to the road length.
''').strip()

XODR_REFERENCE = textwrap.dedent('''
    OpenDRIVE essentials
    ====================
    <OpenDRIVE>
      <header revMajor="1" revMinor="4" name="" version="1" north="" south="" east="" west=""/>
      <road name="R1" length="100.0" id="1" junction="-1">
        <link>
          <predecessor elementType="road" elementId="0" contactPoint="end"/>
          <successor   elementType="junction" elementId="9"/>
        </link>
        <planView>
          <geometry s="0.0" x="0.0" y="0.0" hdg="0.0" length="100.0"><line/></geometry>
          <!-- arc: <arc curvature="0.01"/>  (1/radius, positive = left turn)
               spiral: <spiral curvStart="0.0" curvEnd="0.02"/>
               paramPoly3: <paramPoly3 aU=".." bU=".." cU=".." dU=".." aV=".." .. pRange="normalized"/> -->
        </planView>
        <elevationProfile>
          <elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>   <!-- z(ds) = a + b ds + c ds^2 + d ds^3 -->
        </elevationProfile>
        <lanes>
          <laneSection s="0.0">
            <left>
              <lane id="1" type="driving" level="false">
                <link><predecessor id="1"/><successor id="1"/></link>
                <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
                <roadMark sOffset="0.0" type="broken" weight="standard" color="standard" width="0.15"/>
              </lane>
            </left>
            <center><lane id="0" type="none"><roadMark sOffset="0.0" type="solid" width="0.15"/></lane></center>
            <right><lane id="-1" type="driving" level="false"> ... </lane></right>
          </laneSection>
        </lanes>
      </road>
      <junction name="J1" id="9">
        <connection id="0" incomingRoad="1" connectingRoad="5" contactPoint="start">
          <laneLink from="-1" to="-1"/>
        </connection>
      </junction>
    </OpenDRIVE>

    Rules CARLA's parser enforces
    -----------------------------
    * Lane ids: left lanes positive ascending outward, right lanes negative descending outward,
      centre lane is id 0 and carries no width. Right lanes run along +s, left lanes against it.
    * Every road referenced by a junction connection must have junction="<that junction id>" if it is
      a connecting road, and junction="-1" otherwise.
    * A road's <link> may point at a road (with contactPoint) or a junction (no contactPoint).
    * Geometry must be continuous: each <geometry> s + length equals the next one's s, and the last
      one ends at the road length. Position/heading continuity across joined roads is your job;
      a gap or heading jump shows up as a visible break in the render.
    * Lane <width> is a cubic in the s-offset within the lane section, so a constant width is a=w, b=c=d=0.
''').strip()


def _render_xodr(xodr_text: str, out_png: str) -> Optional[str]:
    """Top-down picture of the parsed map, so this arm sees its result the way the DSL arm does."""
    try:
        import carla
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        m = carla.Map("arm_b", xodr_text)
        wps = m.generate_waypoints(2.0)
        if not wps:
            return None
        groups: Dict[Any, List[Any]] = {}
        for wp in wps:
            groups.setdefault((wp.road_id, wp.section_id, wp.lane_id), []).append(wp)
        fig, ax = plt.subplots(figsize=(6.0, 6.0), dpi=100)
        for key, pts in groups.items():
            pts.sort(key=lambda w: w.s)
            xs = [p.transform.location.x for p in pts]
            ys = [p.transform.location.y for p in pts]
            ax.plot(xs, ys, lw=1.4, color="#c06a1f" if pts[0].is_junction else "#5b5b60",
                    solid_capstyle="round")
        ax.set_aspect("equal"); ax.invert_yaxis()      # CARLA y is south-positive
        ax.set_facecolor("white"); ax.grid(alpha=0.2, lw=0.4)
        ax.tick_params(labelsize=7)
        fig.tight_layout(); fig.savefig(out_png); plt.close(fig)
        return out_png
    except Exception:
        return None


def _xodr_report(xodr_text: str) -> Dict[str, Any]:
    """Parse + the structural facts the DSL arm gets back from a compile."""
    import xml.etree.ElementTree as ET
    rep: Dict[str, Any] = {}
    try:
        root = ET.fromstring(xodr_text)
    except ET.ParseError as exc:
        return {"success": False, "error": f"XML is not well formed: {exc}"}
    rep["n_road_elements"] = len(root.findall("road"))
    rep["n_junction_elements"] = len(root.findall("junction"))

    try:
        import carla
        m = carla.Map("arm_b", xodr_text)
    except Exception as exc:
        return dict(rep, success=False,
                    error=f"CARLA's OpenDRIVE parser rejected the file: {type(exc).__name__}: {exc}")

    wps = m.generate_waypoints(2.0)
    if not wps:
        return dict(rep, success=False,
                    error="the file parsed but contains no drivable waypoints "
                          "(no lane of type 'driving', or zero-width lanes)")
    xs = [w.transform.location.x for w in wps]
    ys = [w.transform.location.y for w in wps]
    zs = [w.transform.location.z for w in wps]
    topo = m.get_topology()
    lanes = {(w.road_id, w.section_id, w.lane_id) for w in wps}
    dead = []
    for key in sorted(lanes):
        rid, sid, lid = key
        cand = [w for w in wps if (w.road_id, w.section_id, w.lane_id) == key]
        cand.sort(key=lambda w: w.s)
        if cand and not cand[-1].next(2.0):
            dead.append({"road": rid, "section": sid, "lane": lid})
    rep.update(success=True, n_driving_lanes=len(lanes), n_topology_edges=len(topo),
               n_waypoints_2m=len(wps),
               extent_m={"x": [round(min(xs), 1), round(max(xs), 1)],
                         "y": [round(min(ys), 1), round(max(ys), 1)],
                         "z": [round(min(zs), 1), round(max(zs), 1)]},
               n_dead_end_lanes=len(dead), dead_end_lanes=dead[:20])
    return rep


class RawXodrAgent(BaseAgent):
    """Writes OpenDRIVE directly. Same iterate-on-diagnostics loop as the DSL agent."""

    ARM = "B_no_dsl"

    def __init__(self, model: Optional[str] = None, out_dir: Optional[str] = None,
                 max_iterations: int = 30, thinking_budget: Optional[int] = None,
                 output_token_budget: int = LA.OUTPUT_TOKEN_BUDGET, effort: Optional[str] = None,
                 max_tokens_per_call: int = LA.MAX_TOKENS_PER_CALL,
                 time_budget: float = TIME_BUDGET_S):
        super().__init__("RawXodrAgent", XODR_SYSTEM, model, thinking_budget,
                         max_iterations=max_iterations)
        self.time_budget = float(time_budget)
        self._t_start = time.time()
        self.output_token_budget = int(output_token_budget)
        self.effort = effort or LA.DEFAULT_EFFORT
        self.max_tokens_per_call = int(max_tokens_per_call)
        self.output_tokens = 0
        self.llm_calls = 0
        self.stop_reason: Optional[str] = None
        self.out_dir = os.path.abspath(out_dir or os.path.join(os.getcwd(), "arm_b_out"))
        os.makedirs(self.out_dir, exist_ok=True)
        self.xodr: Optional[str] = None
        self.last_report: Dict[str, Any] = {}
        self.runs = 0
        self.finished = False
        self.summary = ""
        self.log: List[Dict[str, Any]] = []
        self.tools = self.build_tools_from_functions(
            [self.xodr_reference, self.submit_xodr, self.check_routes, self.finish])

    # ── tools ────────────────────────────────────────────────────────────
    def xodr_reference(self) -> str:
        """The OpenDRIVE elements CARLA's parser needs, and the rules it enforces."""
        return XODR_REFERENCE

    def submit_xodr(self, xml: str) -> Any:
        """Parse an OpenDRIVE document with CARLA and report what it contains.

        Parameters
        ----------
        xml : the complete .xodr document, starting with <?xml ...?> and <OpenDRIVE>
        """
        self.runs += 1
        t0 = time.time()
        rep = _xodr_report(xml)
        rep["seconds"] = round(time.time() - t0, 2)
        png = None
        if rep.get("success"):
            self.xodr = xml
            self.last_report = rep
            png = _render_xodr(xml, os.path.join(self.out_dir, f"run_{self.runs:02d}.png"))
        self.log.append({"tool": "submit_xodr", "run": self.runs, "success": bool(rep.get("success")),
                         "error": rep.get("error"), "dead_ends": rep.get("n_dead_end_lanes")})
        print(f"[{self.name}] run {self.runs}: "
              + ("ok" if rep.get("success") else f"FAILED: {str(rep.get('error'))[:200]}"))
        text = json.dumps(rep, indent=1)
        if png and os.path.isfile(png):
            import base64
            return [{"type": "text", "text": text},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": base64.b64encode(open(png, "rb").read()).decode()}}]
        return text

    def check_routes(self, routes_json: str = "[]") -> str:
        """Plan routes on the parsed map with CARLA's route planner.

        Parameters
        ----------
        routes_json : JSON list of {"name":..., "from":[x,y], "to":[x,y], "expect":true|false};
                      expect=false asserts the movement must NOT be possible.
        """
        if self.xodr is None:
            return "nothing has parsed yet; call submit_xodr first"
        try:
            routes = json.loads(routes_json or "[]")
        except Exception as exc:
            return f"routes_json is not valid JSON: {exc}"
        try:
            import carla
            from agents.navigation.global_route_planner import GlobalRoutePlanner
            m = carla.Map("arm_b", self.xodr)
            grp = GlobalRoutePlanner(m, 2.0)
        except Exception as exc:
            return f"route planner unavailable: {type(exc).__name__}: {exc}"
        out, ok_all = [], True
        for rt in routes:
            item = {"name": rt.get("name"), "expect": bool(rt.get("expect", True))}
            try:
                a = carla.Location(x=float(rt["from"][0]), y=float(rt["from"][1]), z=0.0)
                b = carla.Location(x=float(rt["to"][0]), y=float(rt["to"][1]), z=0.0)
                trace = grp.trace_route(a, b)
                item["found"] = bool(trace)
                item["n_waypoints"] = len(trace or [])
            except Exception as exc:
                item["found"] = False
                item["error"] = f"{type(exc).__name__}: {exc}"
            item["passed"] = (item["found"] == item["expect"])
            ok_all &= item["passed"]
            out.append(item)
        self.last_checks = {"routes": out, "all_passed": ok_all and bool(routes)}
        self.log.append({"tool": "check_routes", "n": len(out), "all_passed": self.last_checks["all_passed"]})
        return json.dumps(self.last_checks, indent=1)

    def finish(self, summary: str) -> str:
        """End the design once the map parses.

        Parameters
        ----------
        summary : two or three sentences on how the map was decomposed and what was verified
        """
        if self.xodr is None:
            return "NOT FINISHED: nothing has parsed yet"
        self.finished, self.summary = True, summary
        return "FINISHED"

    # ── loop plumbing ────────────────────────────────────────────────────
    # Reimplemented rather than delegated to LayoutAgent: LayoutAgent._post calls zero-arg
    # super(), which binds to LayoutAgent and demands a LayoutAgent instance, so delegating
    # raised "TypeError: super(type, obj): obj must be an instance" on the very first call and
    # every arm-B run died at 0 LLM calls. The budget/effort behaviour below is the same.
    def _post(self, system_text, msgs):
        _check_deadline(self)
        if self.output_tokens >= self.output_token_budget:
            raise LA.OutputBudgetExceeded(
                f"output-token budget reached: {self.output_tokens:,} of "
                f"{self.output_token_budget:,} tokens used over {self.llm_calls} calls")
        backend = sys.modules.get("anthropic_agent")
        saved_cap = getattr(backend, "MAX_OUTPUT_TOKENS", None)
        saved_effort = os.environ.get("ANTHROPIC_EFFORT")
        try:
            if backend is not None and saved_cap is not None:
                backend.MAX_OUTPUT_TOKENS = max(saved_cap, self.max_tokens_per_call)
            if self.effort:
                os.environ["ANTHROPIC_EFFORT"] = self.effort
            msg = BaseAgent._post(self, system_text, msgs)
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
        for k in ("xml", "routes_json", "summary"):
            if k in args and not isinstance(args[k], str):
                args[k] = json.dumps(args[k]) if k == "routes_json" else str(args[k])
        print(f"[{self.name}] {tool_name} " + ", ".join(
            f"{k}=<{len(v)} chars>" if isinstance(v, str) and len(v) > 80 else f"{k}={v}"
            for k, v in args.items()))
        fn = {"xodr_reference": self.xodr_reference, "submit_xodr": self.submit_xodr,
              "check_routes": self.check_routes, "finish": self.finish}.get(tool_name)
        return fn(**args) if fn else f"Unknown tool: {tool_name}"

    def _early_stop_code(self, fn_name, result):
        if fn_name == "finish" and self.finished:
            return self.xodr or ""
        return None

    def design(self, prompt: str) -> Dict[str, Any]:
        t0 = time.time()
        try:
            if self.pipeline(prompt) is None and not self.finished:
                self.stop_reason = f"call limit reached ({self.max_iterations} turns)"
        except (LA.OutputBudgetExceeded, TimeBudgetExceeded) as exc:
            self.stop_reason = str(exc)
        except Exception as exc:
            self.stop_reason = f"conversation failed: {type(exc).__name__}: {exc}"
            traceback.print_exc()
        out = {"prompt": prompt, "arm": self.ARM, "finished": self.finished, "summary": self.summary,
               "runs": self.runs, "seconds": round(time.time() - t0, 1),
               "stop_reason": None if self.finished else self.stop_reason,
               "stopped_on": ("time_budget" if "time budget" in (self.stop_reason or "")
                              else "output_budget" if "output-token budget" in (self.stop_reason or "")
                              else None),
               "output_tokens": self.output_tokens, "output_token_budget": self.output_token_budget,
               "effort": self.effort, "max_tokens_per_call": self.max_tokens_per_call,
               "model": self.model, "llm_calls": self.llm_calls, "log": self.log,
               "report": self.last_report}
        if self.xodr:
            open(os.path.join(self.out_dir, "map.xodr"), "w").write(self.xodr)
            _render_xodr(self.xodr, os.path.join(self.out_dir, "map.png"))
        json.dump(out, open(os.path.join(self.out_dir, "result.json"), "w"), indent=1)
        return out

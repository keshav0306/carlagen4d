"""Arm D — the DSL replaced by an EXISTING high-level road-generation API.

Raw OpenDRIVE XML is a different comparison (arm B). Arm D keeps our agent, our compile loop,
our diagnostics, our budget and our prompts IDENTICAL, and changes only the representation the
model writes:
the SUMO netconvert node/edge API (`.nod.xml` + `.edg.xml`), the same high-level API OmniTester
itself builds on.

Fairness, deliberately tilted toward the API:
  * the API gets OmniTester's own reference material (its NETGEN_SYS spec and worked example),
    so it is prompted at least as well as by its original authors;
  * `--no-turnarounds` and OmniTester's `fix_dangling_junction_links` post-pass are applied, so the
    API is not penalised for the known netconvert quirk of emitting dangling junction links;
  * netconvert's own stderr is fed back as loop diagnostics, the same role our compile errors play.
Everything after the .xodr exists is shared code: the SAME `_xodr_report`, the SAME renderer and
the SAME success criterion as arms A and B, so a difference in outcome is a difference in
representation, not in scoring.
"""
import base64, json, os, subprocess, sys, time
from typing import Any, Dict, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
sys.path.insert(0, os.path.dirname(_HERE))                                   # arms.py
sys.path.insert(0, os.path.join(_REPO, "baselines", "omnitester"))           # run_omnitester.py
sys.path.insert(0, os.path.join(_REPO, "baselines", "common"))               # render_common, validate_xodr

import arms                      # noqa: E402
import layout_agent as LA        # noqa: E402

# OmniTester's own API spec + worked example, so the API is prompted as its authors prompt it.
import run_omnitester as OT      # noqa: E402

SUMO_SYSTEM = OT.NETGEN_SYS.format(length_rule="", fig3_nodes=OT.FIG3_NODES, fig3_edges=OT.FIG3_EDGES) + """

## How your answer is used here
Your node and edge files are compiled with `netconvert` and exported to OpenDRIVE, then loaded by
CARLA. You will be shown the compiler's errors and, once it loads, a report on what the map
actually contains plus a rendered bird's-eye image. Iterate until the map parses and matches the
request, then call finish.

Emit the two files by calling `submit_sumo`. Do NOT write OpenDRIVE yourself.
"""


class SumoApiAgent(arms.RawXodrAgent):
    """Same loop as arm B; the model writes the SUMO high-level API instead of OpenDRIVE."""

    ARM = "D_high_level_api"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.name = "SumoApiAgent"
        # BaseAgent stores the system prompt as `instructions` (anthropic_agent.py:226) and passes
        # it at anthropic_agent.py:586. Setting a `system_text` attribute does NOTHING: the first
        # smoke run silently kept arm B's XODR_SYSTEM and the model wrote OpenDRIVE, not SUMO.
        self.instructions = SUMO_SYSTEM
        # replace arm B's submit_xodr with the high-level-API entry point
        self.tools = self.build_tools_from_functions(
            [self.sumo_reference, self.submit_sumo, self.check_routes, self.finish])

    def execute_tool(self, tool_name: str, args: dict):
        """Dispatch for THIS arm's tools.

        Required, and the single most important line of this file: `arms.RawXodrAgent.execute_tool`
        dispatches from a hardcoded dict containing `submit_xodr`, and it does so for ANY name in
        that dict regardless of which tools were advertised to the model. So before this override,
        `submit_sumo` returned "Unknown tool: submit_sumo", the model guessed `submit_xodr`, that
        call SUCCEEDED, and arm D silently degenerated into arm B -- writing raw OpenDRIVE under the
        arm-D label (observed in the first smoke run: 12 submit_xodr calls, 0 .nod.xml files).
        `submit_xodr` is therefore refused explicitly rather than merely left unadvertised.
        """
        for k in ("nodes_xml", "edges_xml", "routes_json", "summary"):
            if k in args and not isinstance(args[k], str):
                args[k] = json.dumps(args[k]) if k == "routes_json" else str(args[k])
        print(f"[{self.name}] {tool_name} " + ", ".join(
            f"{k}=<{len(v)} chars>" if isinstance(v, str) and len(v) > 80 else f"{k}={v}"
            for k, v in args.items()), flush=True)
        if tool_name in ("submit_xodr", "xodr_reference"):
            return ("ERROR: writing OpenDRIVE directly is not available in this configuration. "
                    "Build the network with the SUMO node/edge API and call submit_sumo("
                    "nodes_xml=..., edges_xml=...).")
        fn = {"sumo_reference": self.sumo_reference, "submit_sumo": self.submit_sumo,
              "check_routes": self.check_routes, "finish": self.finish}.get(tool_name)
        return fn(**args) if fn else f"Unknown tool: {tool_name}"

    def sumo_reference(self) -> str:
        """The SUMO node/edge attributes netconvert accepts, with a worked example."""
        return SUMO_SYSTEM

    def submit_sumo(self, nodes_xml: str, edges_xml: str) -> Any:
        """Compile a SUMO node/edge network with netconvert, export to OpenDRIVE and report it.

        Parameters
        ----------
        nodes_xml : complete .nod.xml document (<nodes> ... </nodes>)
        edges_xml : complete .edg.xml document (<edges> ... </edges>)
        """
        self.runs += 1
        k = self.runs
        d = self.out_dir
        t0 = time.time()
        open(os.path.join(d, f"nodes_{k:02d}.nod.xml"), "w").write(nodes_xml)
        open(os.path.join(d, f"edges_{k:02d}.edg.xml"), "w").write(edges_xml)

        def run(cmd):
            p = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=300)
            return p.returncode, (p.stdout + p.stderr).strip()

        net = f"net_{k:02d}.net.xml"
        rc, msg = run(["netconvert", "-n", f"nodes_{k:02d}.nod.xml", "-e", f"edges_{k:02d}.edg.xml",
                       "--no-turnarounds", "-o", net])
        if rc != 0 or not os.path.isfile(os.path.join(d, net)):
            self.log.append({"tool": "submit_sumo", "run": k, "success": False, "stage": "netconvert"})
            print(f"[{self.name}] run {k}: netconvert FAILED rc={rc}", flush=True)
            return json.dumps({"stage": "netconvert", "success": False, "rc": rc,
                               "errors": msg[-4000:],
                               "hint": "Fix the node and edge files and call submit_sumo again."}, indent=1)

        unfixed = f"map_{k:02d}_unfixed.xodr"
        rc2, msg2 = run(["netconvert", "-s", net, "--opendrive-output", unfixed])
        if rc2 != 0 or not os.path.isfile(os.path.join(d, unfixed)):
            self.log.append({"tool": "submit_sumo", "run": k, "success": False, "stage": "opendrive_export"})
            return json.dumps({"stage": "opendrive_export", "success": False, "rc": rc2,
                               "errors": msg2[-4000:]}, indent=1)

        # OmniTester's own fixup: netconvert keeps road links to dead-end nodes without emitting
        # <junction> for them. Applied so the API is not scored down for its toolchain's quirk.
        final = os.path.join(d, f"map_{k:02d}.xodr")
        try:
            n_fixed = OT.fix_dangling_junction_links(os.path.join(d, unfixed), final)
        except Exception as exc:
            n_fixed = f"fixup failed: {type(exc).__name__}: {exc}"
            final = os.path.join(d, unfixed)

        xml = open(final).read()
        # ── from here on this is byte-identical to arms A/B scoring ──
        rep = arms._xodr_report(xml)
        rep["seconds"] = round(time.time() - t0, 2)
        rep["netconvert_warnings"] = msg[-1500:]
        rep["dangling_links_removed"] = n_fixed
        png = None
        if rep.get("success"):
            self.xodr = xml
            self.last_report = rep
            open(os.path.join(self.out_dir, "map.xodr"), "w").write(xml)
            png = arms._render_xodr(xml, os.path.join(self.out_dir, f"run_{k:02d}.png"))
        self.log.append({"tool": "submit_sumo", "run": k, "success": bool(rep.get("success")),
                         "error": rep.get("error"), "dead_ends": rep.get("n_dead_end_lanes")})
        print(f"[{self.name}] run {k}: "
              + ("ok" if rep.get("success") else f"FAILED: {str(rep.get('error'))[:200]}"), flush=True)
        text = json.dumps(rep, indent=1)
        if png and os.path.isfile(png):
            return [{"type": "text", "text": text},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": base64.b64encode(open(png, "rb").read()).decode()}}]
        return text

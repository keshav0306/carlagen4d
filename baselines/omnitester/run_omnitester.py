#!/usr/bin/env python3
"""OmniTester (arXiv 2409.06450) minimal reimplementation: components 1 (Interpreter + Net Generator),
2 (SUMO netconvert), 4 (self-improvement loop, <=3 attempts, netconvert errors + LLM Evaluator tips),
5 (VLM Interpreter on a title-free BEV PNG + net.xml). RAG (3) is a static-file stub.

Usage: python run_omnitester.py --prompt P1_t_intersection --seed 0      (one sample)
       python run_omnitester.py --figs                                    (grid figure + verification.md)
Every LLM/VLM call goes through anthropic_agent.BaseAgent (claude-sonnet-5).
"""
import argparse, json, os, re, subprocess, sys, time, xml.etree.ElementTree as ET

RES = os.path.join(os.environ.get("CARLAGEN4D_OUT", "outputs"), "baselines", "omnitester")
COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common")
os.environ.setdefault("ANTHROPIC_MODEL", "claude-sonnet-5")
os.environ.setdefault("LLM_TRACE_PATH", f"{RES}/llm_trace.jsonl")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "carlagen4d")); sys.path.insert(0, COMMON)
from anthropic_agent import BaseAgent            # noqa: E402
MODEL = "claude-sonnet-5"
MAX_ATTEMPTS = 3
_DEMO = f"{RES}/prompts/own_prompts.json"   # optional demo prompt set used by --prompt/--figs
PROMPTS = json.load(open(_DEMO))["prompts"] if os.path.isfile(_DEMO) else []
KNOWLEDGE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge", "odd_examples.json")))["examples"]

# ---------------------------------------------------------------- prompts (paper artefacts verbatim where published)
FIG3_NODES = """<?xml version="1.0" encoding="UTF-8"?>
<nodes>
    <node id="R1" x="0.0" y="0.0" type="traffic_light"/>
    <node id="R2" x="0.0" y="100.0" type="priority"/>
    <node id="R3" x="0.0" y="-100.0" type="priority"/>
    <node id="M1" x="100.0" y="0.0" type="priority"/>
</nodes>"""
FIG3_EDGES = """<?xml version="1.0" encoding="UTF-8"?>
<edges>
    <!-- Riverside Drive northbound -->
    <edge id="R3R1" from="R3" to="R1" numLanes="2" priority="1"/>
    <!-- Riverside Drive southbound -->
    <edge id="R1R3" from="R1" to="R3" numLanes="2" priority="1"/>
    <!-- Riverside Drive northbound segment -->
    <edge id="R1R2" from="R1" to="R2" numLanes="2" priority="1"/>
    <!-- Riverside Drive southbound segment -->
    <edge id="R2R1" from="R2" to="R1" numLanes="2" priority="1"/>
    <!-- Market Street eastbound -->
    <edge id="R1M1" from="R1" to="M1" numLanes="1" priority="1"/>
    <!-- Market Street westbound -->
    <edge id="M1R1" from="M1" to="R1" numLanes="1" priority="1"/>
</edges>"""
FIG5_SHOTS = [  # Interpreter outputs published in the paper (Fig. 5), used as few-shot examples
    "The intersection is a Y-intersection where Pine Street forks into Oak Avenue and Cedar Lane. Pine Street, running north to south, has three lanes, with the central lane used for the left fork to Oak Avenue. Oak Avenue and Cedar Lane each have two lanes and split at an acute angle, creating tighter turn radii than a standard 90-degree intersection. Dedicated pedestrian facilities are present. The sight distance is partially limited by trees lining the roads.",
    "Featured is a four-way crossroad where Leonard Road, running east to west, intersects with Stafford Boulevard, running north to south. Both roads have a total of four lanes (two each direction). The intersection includes a tram line running eastward on Leonard Road, necessitating tram crossing signals. Each corner has pedestrian facilities, including wide crosswalks and curb ramps. The sight triangle is clear, providing an unobstructed view of the intersection.",
    "At the core is a tightly packed T-intersection where Riverside Drive connects with Market Street. Riverside Drive, a busy arterial road, runs north to south with four lanes (two each direction), splitting into dedicated left-turn and right-turn lanes at the intersection. Market Street crosses Riverside Drive from the east and ends at the intersection, forming the T. It has two lanes (one each direction) with clear crosswalks and pedestrian signals. Sight distance is clear, but the intersection angles cause potential visibility issues.",
]
INTERPRETER_SYS = ("You are the Interpreter of OmniTester, an LLM-driven scenario generator for autonomous-vehicle testing. "
    "Given a user's testing request, write ONE detailed, realistic description of the road network (not vehicles) in the style of the "
    "examples: road names, compass directions, number of lanes per direction on every segment, intersection type, angles, approximate "
    "segment lengths in metres, node letters for every junction and dead end. Be precise about lane counts: they must match the request exactly. "
    "Answer in the sections `## Description` (restate the request), `## Reasoning` (step by step), `## Scenario` (the final description).\n\n"
    "Example descriptions:\n- " + "\n- ".join(FIG5_SHOTS))
# Fig. 10 Net Generator system prompt, verbatim (LaTeX artefact removed); the last constraint sentence is dropped for P4 only.
NETGEN_SYS = """## System Info
Now you act as a professional scenario initializer, who can generate realistic vehicle positions and road structure in complex urban driving scenarios according to user's generation request. You'll receive a scenario description.
First, determine the number of lanes, the number of vehicles, and the type of road that the user wishes to generate. Then generate SUMO node and edge files starting with <?xml version>. Your answer should follow this format:
## Description
Your description of the user request.
## Reasoning
Reasoning based on the lane information and the user's request.
## Decision
Number of scenarios, number of lanes, number of vehicles.
## SUMO Files Specification
**Nodes (nodes.xml)**
**Edges (edges.xml)**
Make sure your answer follow this given format strictly.
## Road constraints
{length_rule}Avoid Overlapping Nodes. For bidirectional roads, define two separate edges, each with opposite directions.
Use only these attributes: node id/x/y/type (priority or traffic_light), edge id/from/to/numLanes/priority/speed and optionally shape="x1,y1 x2,y2 ..." for curved edges. Put each XML file in its own ```xml fenced block.

Example (T-intersection):
**Nodes (nodes.xml)**
```xml
{fig3_nodes}
```
**Edges (edges.xml)**
```xml
{fig3_edges}
```"""
VLM_SYS = ("You are the multimodal Interpreter of OmniTester. You receive a bird's-eye-view image of a generated SUMO road network "
    "(grey = driving lanes, darker grey = junction interior, dashed = lane centre lines, blue = road reference lines, north up, scale bar bottom-left) "
    "and the SUMO .net.xml text. Describe the road network: scene type, main segments with position and approximate length, directions, lanes per "
    "direction on each segment (use the XML lane counts as ground truth, the image for layout), junctions with their number of legs, curve shapes. "
    "Do not invent features. End with one line: COUNTS={\"scene_type\": str, \"n_junctions\": int, \"legs_per_junction\": [int,...], \"lanes_per_direction\": {segment: int}}")
EVAL_SYS = ("You are the LLM Evaluator of OmniTester. Judge whether the GENERATED road network aligns with the USER REQUEST (road structure only: "
    "scene type, number of legs, lanes per direction/approach, rough geometry). Use the machine-measured counts as ground truth and the descriptions "
    "as context. Answer exactly in the sections `## Verdict` (ALIGNED or NOT ALIGNED) and `## Tips` (concrete edits to the node/edge XML if not aligned, else 'none').")


def agent(name, sys_prompt):
    return BaseAgent(name, instructions=sys_prompt, model=MODEL)


def ask(ag, content, cont=False):
    r = ag.pipeline(content, continue_conversation=cont)
    return r.content[0].text if r is not None else ""


def rag_stub(request, seed):
    """Static-knowledge RAG stub: keyword overlap; seed rotates the candidate order (tie-break) — orchestrator decision 6."""
    req = request.lower()
    ranked = sorted(KNOWLEDGE[seed % len(KNOWLEDGE):] + KNOWLEDGE[:seed % len(KNOWLEDGE)],
                    key=lambda e: -sum(k in req for k in e["keywords"]))
    best = ranked[0]
    return best["id"], best["description"]


def extract_xml(text, root):
    m = re.search(r"(<\?xml[^>]*\?>\s*)?<%s\b.*?</%s>" % (root, root), text, re.S)
    if not m:
        raise ValueError(f"no <{root}> block in reply")
    xml = m.group(0)
    if not xml.lstrip().startswith("<?xml"):
        xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + xml
    ET.fromstring(xml.encode())  # raises ParseError on malformed XML
    return xml


def run(cmd, cwd):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=300)
    return p.returncode, (p.stdout + p.stderr).strip()


def net_counts(net_path):
    import sumolib
    net = sumolib.net.readNet(net_path)
    juncs, edges = {}, net.getEdges()
    for n in net.getNodes():
        inc, out = n.getIncoming(), n.getOutgoing()
        neigh = {e.getFromNode().getID() for e in inc} | {e.getToNode().getID() for e in out}
        juncs[n.getID()] = {"legs": len(neigh), "type": n.getType(),
                            "lanes_in": sorted([e.getLaneNumber() for e in inc], reverse=True),
                            "lanes_out": sorted([e.getLaneNumber() for e in out], reverse=True)}
    real = {k: v for k, v in juncs.items() if v["legs"] >= 3}
    return {"n_nodes": len(juncs), "n_edges": len(edges), "total_length_m": round(sum(e.getLength() for e in edges), 1),
            "n_junctions_3plus_legs": len(real), "junctions": juncs,
            "main_junction": max(juncs.items(), key=lambda kv: (kv[1]["legs"], sum(kv[1]["lanes_in"])))[0] if juncs else None}


def prompt_match(pid, counts):
    """Requested vs built (legs, lanes) -> (pass, detail). Rules per prompt from own_prompts.json expectations."""
    J = counts["junctions"]; mj = counts["main_junction"]; m = J[mj] if mj else {"legs": 0, "lanes_in": [], "lanes_out": []}
    if pid == "P1_t_intersection":
        ok = m["legs"] == 3 and m["lanes_in"] == [2, 2, 1]
        return ok, f"req legs=3 lanes_in=[2,2,1]; built legs={m['legs']} lanes_in={m['lanes_in']}"
    if pid == "P2_y_fork":
        ok = m["legs"] == 3 and m["lanes_in"] == [3] and m["lanes_out"] == [2, 1]
        return ok, f"req legs=3 in=[3] out=[2,1]; built legs={m['legs']} in={m['lanes_in']} out={m['lanes_out']}"
    if pid == "P3_freeway_offramp":
        split = [k for k, v in J.items() if v["legs"] == 3 and 3 in v["lanes_in"] and sorted(v["lanes_out"], reverse=True)[:2] == [3, 1]]
        ok = bool(split)
        return ok, f"req split legs=3 in=[3] out=[3,1]; built {'ok at ' + split[0] if split else 'no such split'}; main {mj}: legs={m['legs']} in={m['lanes_in']} out={m['lanes_out']}"
    if pid == "P4_city_district":
        lanes = {v for j in J.values() for v in j["lanes_in"]}
        ok = counts["n_junctions_3plus_legs"] >= 5 and counts["n_nodes"] >= 9 and any(v["legs"] >= 4 for v in J.values()) and {1, 2} <= lanes
        return ok, f"req >=9 nodes, >=5 junctions(3+ legs), a 4+-leg centre, lanes 1 and 2; built nodes={counts['n_nodes']} junctions3+={counts['n_junctions_3plus_legs']} max_legs={max((v['legs'] for v in J.values()), default=0)} lane_counts={sorted(lanes)}"
    return None, "no rule"


def fix_dangling_junction_links(src, dst):
    """netconvert (--no-turnarounds) omits <junction> for dead-end nodes but keeps road links to them (orchestrator decision 2)."""
    tree = ET.parse(src); root = tree.getroot()
    juncs = {j.get("id") for j in root.findall("junction")}; removed = []
    for r in root.findall("road"):
        link = r.find("link")
        for el in list(link) if link is not None else []:
            if el.get("elementType") == "junction" and el.get("elementId") not in juncs:
                removed.append(f"road {r.get('id')} {el.tag}->junction {el.get('elementId')}"); link.remove(el)
    tree.write(dst, xml_declaration=True, encoding="UTF-8")
    return removed


def bev_png(scene, png):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from render_common import draw_scene
    fig, ax = plt.subplots(figsize=(5, 5)); draw_scene(ax, scene)      # title-free (decision 6)
    fig.savefig(png, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)


def sample(pid, seed):
    P = next(p for p in PROMPTS if p["id"] == pid); request = P["prompt"]
    out = f"{RES}/outputs/{pid}/seed_{seed}"; os.makedirs(out, exist_ok=True)
    log = {"prompt_id": pid, "seed": seed, "request": request, "model": MODEL, "attempts": [], "converged_at": None}
    t0 = time.time()
    rag_id, rag_text = rag_stub(request, seed); log["rag_stub_example"] = rag_id
    # component 1a — Interpreter
    desc = ask(agent("b3_interpreter", INTERPRETER_SYS),
               f"User request: {request}\n\nReference road network retrieved from the road-network library (for style and structure hints):\n{rag_text}")
    scenario = desc.split("## Scenario")[-1].strip() if "## Scenario" in desc else desc
    open(f"{out}/interpreter_description.txt", "w").write(desc)
    # component 1b + 2 + 4 — Net Generator with self-improvement loop
    length_rule = "" if pid == "P4_city_district" else "The generated road network should be very detailed and shorter than 200m. "
    gen = agent("b3_net_generator", NETGEN_SYS.format(length_rule=length_rule, fig3_nodes=FIG3_NODES, fig3_edges=FIG3_EDGES))
    ev = agent("b3_evaluator", EVAL_SYS)
    user = (f"Scenario description:\n{scenario}\n\nOriginal user request: {request}\n"
            f"Design variant {seed + 1} of 3; make it structurally different from a canonical layout (node placement, segment lengths, angles) "
            f"while matching the requested lane counts and legs exactly.")
    best = None
    for k in range(1, MAX_ATTEMPTS + 1):
        rec = {"attempt": k, "t": round(time.time() - t0, 1)}
        reply = ask(gen, user, cont=(k > 1)); open(f"{out}/netgen_reply_attempt{k}.md", "w").write(reply)
        try:
            nodes, edges = extract_xml(reply, "nodes"), extract_xml(reply, "edges")
        except Exception as e:
            rec["error"] = f"parse: {e}"; rec["feedback"] = f"Your reply could not be parsed: {e}. Re-emit both XML files in ```xml blocks, same format."
            log["attempts"].append(rec); user = rec["feedback"]; continue
        open(f"{out}/nodes_attempt{k}.nod.xml", "w").write(nodes); open(f"{out}/edges_attempt{k}.edg.xml", "w").write(edges)
        rc, msg = run(["netconvert", "-n", f"nodes_attempt{k}.nod.xml", "-e", f"edges_attempt{k}.edg.xml", "--no-turnarounds",
                       "-o", f"net_attempt{k}.net.xml"], out)
        rec["netconvert_rc"] = rc; rec["netconvert_msg"] = msg[-1500:]
        if rc != 0 or not os.path.exists(f"{out}/net_attempt{k}.net.xml"):
            rec["error"] = "netconvert failed"; rec["feedback"] = f"netconvert failed:\n{msg[-1500:]}\nFix the node and edge files and answer again in the same format."
            log["attempts"].append(rec); user = rec["feedback"]; continue
        counts = net_counts(f"{out}/net_attempt{k}.net.xml"); rec["counts"] = {kk: v for kk, v in counts.items() if kk != "junctions"}
        rec["main_junction"] = counts["junctions"].get(counts["main_junction"])
        ok, detail = prompt_match(pid, counts); rec["prompt_match"] = {"pass": ok, "detail": detail}
        # component 5 — VLM Interpreter on title-free BEV of this attempt (via xodr export)
        rc2, msg2 = run(["netconvert", "-s", f"net_attempt{k}.net.xml", "--opendrive-output", f"map_attempt{k}_unfixed.xodr"], out)
        rec["xodr_export_rc"] = rc2
        vlm_text = ""
        if rc2 == 0:
            rec["dangling_links_removed"] = fix_dangling_junction_links(f"{out}/map_attempt{k}_unfixed.xodr", f"{out}/map_attempt{k}.xodr")
            try:
                from xodr_to_scene import xodr_to_scene
                scene = xodr_to_scene(f"{out}/map_attempt{k}.xodr", 1.0, f"{out}/.esmini_scene_attempt{k}.log")
                bev_png(scene, f"{out}/bev_attempt{k}.png")
                import base64
                b64 = base64.b64encode(open(f"{out}/bev_attempt{k}.png", "rb").read()).decode()
                netxml = open(f"{out}/net_attempt{k}.net.xml").read()[:20000]
                vlm_text = ask(agent("b3_vlm_interpreter", VLM_SYS), [
                    {"type": "text", "text": "Bird's-eye view of the generated network:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                    {"type": "text", "text": f"SUMO net.xml (truncated to 20k chars):\n{netxml}"}])
                open(f"{out}/vlm_description_attempt{k}.txt", "w").write(vlm_text)
            except Exception as e:
                rec["vlm_error"] = repr(e)
        # component 4 — LLM Evaluator
        verdict = ask(ev, f"USER REQUEST: {request}\n\nINTERPRETER DESCRIPTION:\n{scenario}\n\nVLM SUMMARY OF THE GENERATED NETWORK:\n{vlm_text or '(unavailable)'}\n\n"
                          f"MACHINE-MEASURED COUNTS (sumolib on the built net): {json.dumps({'summary': rec['counts'], 'junctions': counts['junctions']})}\n"
                          f"RULE-BASED PROMPT MATCH: {detail}")
        open(f"{out}/evaluator_attempt{k}.md", "w").write(verdict)
        aligned = "NOT ALIGNED" not in verdict.upper() and "ALIGNED" in verdict.upper()
        tips = verdict.split("## Tips")[-1].strip() if "## Tips" in verdict else verdict
        rec["evaluator_aligned"] = aligned; rec["evaluator_tips"] = tips[:1500]
        best = k  # last attempt that built
        log["attempts"].append(rec)
        if aligned and ok is not False:
            log["converged_at"] = k; break
        rec["feedback"] = f"Evaluator verdict: NOT ALIGNED.\nTips:\n{tips[:1500]}\nRule check: {detail}\nRevise the node and edge files and answer again in the same format."
        user = rec["feedback"]
    log["final_attempt_used"] = best; log["seconds"] = round(time.time() - t0, 1)
    # final artefacts (from the last attempt that built) + validation (no CARLA — orchestrator decision 5)
    if best:
        for src, dst in ((f"nodes_attempt{best}.nod.xml", "nodes.nod.xml"), (f"edges_attempt{best}.edg.xml", "edges.edg.xml"),
                         (f"net_attempt{best}.net.xml", "net.net.xml"), (f"map_attempt{best}_unfixed.xodr", "map_unfixed.xodr"),
                         (f"map_attempt{best}.xodr", "map.xodr"), (f"vlm_description_attempt{best}.txt", "vlm_description.txt"),
                         (f"bev_attempt{best}.png", "bev.png")):
            if os.path.exists(f"{out}/{src}"):
                subprocess.run(["cp", f"{out}/{src}", f"{out}/{dst}"])
        from validate_xodr import validate
        from xodr_to_scene import xodr_to_scene
        v = validate(f"{out}/map.xodr", None) if os.path.exists(f"{out}/map.xodr") else {"checks": {}, "junctions": {}}
        v["checks"]["carla_loads"] = {"pass": None, "detail": "N/A(run by orchestrator, see results/common/carla_crash_test.tsv)"}
        counts = net_counts(f"{out}/net.net.xml"); ok, detail = prompt_match(pid, counts)
        v["checks"]["prompt_match"] = {"pass": ok, "detail": detail}
        v["net_counts"] = {k: c for k, c in counts.items() if k != "junctions"}; v["junctions_sumolib"] = counts["junctions"]
        v["converged_at"] = log["converged_at"]; v["attempts_used"] = len(log["attempts"])
        json.dump(v, open(f"{out}/checks.json", "w"), indent=1)
        scene = xodr_to_scene(f"{out}/map.xodr", 1.0, f"{out}/.esmini_scene.log") if os.path.exists(f"{out}/map.xodr") else {"lanes": [], "reference_lines": [], "polylines": [], "agents": []}
        conv = f"conv@{log['converged_at']}" if log["converged_at"] else f"no conv/{len(log['attempts'])}"
        scene.update({"name": f"b3_{pid}_s{seed}", "baseline": "omnitester", "prompt": request, "seed": seed,
                      "checks": v["checks"], "annotation": f"{detail} | {conv}"[:180]})
        json.dump(scene, open(f"{out}/scene.json", "w"))
    json.dump(log, open(f"{out}/attempts.json", "w"), indent=1)
    print(f"[{pid} seed {seed}] attempts={len(log['attempts'])} converged_at={log['converged_at']} built={best} {log['seconds']}s")


def figs():
    from render_common import render_grid
    rows, lines = [], ["# OmniTester — self-verification (one row per sample)\n",
                       "| sample | attempts | conv@ | " + " | ".join(["xml", "links_res", "links_bidir", "no_dangling", "no_zero_len", "no_neg_width", "no_self_int", "junctions", "esmini", "carla", "prompt_match"]) + " |",
                       "|---|---|---|" + "---|" * 11]
    keys = ["xml_wellformed", "links_resolvable", "links_bidirectional", "no_dangling_successors", "no_zero_length", "no_negative_width",
            "no_self_intersection", "junctions_complete", "esmini_loads", "carla_loads", "prompt_match"]
    for P in PROMPTS:
        cells, anns = [], []
        for s in range(3):
            d = f"{RES}/outputs/{P['id']}/seed_{s}"
            sc = json.load(open(f"{d}/scene.json")) if os.path.exists(f"{d}/scene.json") else None
            if sc and os.path.exists(f"{d}/checks.json"):   # compact annotation: legs/lanes built, match, convergence
                ck0 = json.load(open(f"{d}/checks.json")); mj = ck0["junctions_sumolib"][ck0["net_counts"]["main_junction"]]
                sc["annotation"] = (f"main jct legs={mj['legs']} in={''.join(map(str, mj['lanes_in']))} out={''.join(map(str, mj['lanes_out']))}\n"
                                    f"n={ck0['net_counts']['n_nodes']} e={ck0['net_counts']['n_edges']} | match {'PASS' if ck0['checks']['prompt_match']['pass'] else 'FAIL'} | conv@{ck0['converged_at']}/{ck0['attempts_used']}")
            cells.append(sc); anns.append(sc["annotation"] if sc else None)
            ck = json.load(open(f"{d}/checks.json")) if os.path.exists(f"{d}/checks.json") else None
            at = json.load(open(f"{d}/attempts.json")) if os.path.exists(f"{d}/attempts.json") else {"attempts": [], "converged_at": None}
            def cell(k):
                if not ck or k not in ck["checks"]: return "N/A(no map built)"
                p = ck["checks"][k]["pass"]; return "PASS" if p else ("N/A" if p is None else "FAIL")
            lines.append(f"| {P['id']}/s{s} | {len(at['attempts'])} | {at['converged_at'] or 'no'} | " + " | ".join(cell(k) for k in keys) + " |")
        rows.append({"label": f"{P['id']}: {P['prompt']}", "cells": cells, "annotations": anns})
    os.makedirs(f"{RES}/figs", exist_ok=True)
    print(render_grid(rows, f"{RES}/figs/grid", col_labels=[f"seed {s}" for s in range(3)], suptitle="OmniTester (claude-sonnet-5): prompts x seeds"))
    lines.append("\ncarla_loads = N/A(run by orchestrator, see results/common/carla_crash_test.tsv). prompt_match = rule-based legs/lanes check on net.net.xml (detail in checks.json).")
    open(f"{RES}/verification.md", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prompt"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--figs", action="store_true")
    a = ap.parse_args()
    figs() if a.figs else sample(a.prompt, a.seed)

#!/usr/bin/env python3
"""OmniTester batch driver, parameterized (does not touch the 4-prompt demo run's outputs/own_prompts.json).
Reuses run_omnitester's helpers/prompts (imported as a module) but writes to --out and resolves prompts from
--prompts, so PROMPTS-by-id lookups and hardcoded output paths in run_omnitester.sample() are not used.
The 200m length constraint (meant only for the paper's single-junction demo cases) is dropped for every
prompt here, matching the orchestrator's existing P4-city-scale precedent, since this prompt set is grid/arc/
topology scale throughout.
Usage: run_manifest.py --prompts prompts/map_eval_250.jsonl --out map_eval_250 --seeds 0 [--limit N] [--shard i/n]
"""
import argparse, json, os, subprocess, sys, time, traceback
RES = os.path.join(os.environ.get("CARLAGEN4D_OUT", "outputs"), "baselines", "omnitester")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import run_omnitester as R

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--limit", type=int)
ap.add_argument("--sets", nargs="+", help="prompt sets to run (base ordinary novel complex); default all")
ap.add_argument("--shard", help="i/n : 0-indexed shard i of n, round-robin over prompts")
a = ap.parse_args()

pfile = a.prompts if a.prompts.startswith("/") else f"{RES}/{a.prompts}"
from prompt_io import load_prompts
prompts = load_prompts(pfile, a.sets)
if a.limit:
    prompts = prompts[:a.limit]
if a.shard:
    i, n = (int(x) for x in a.shard.split("/"))
    prompts = prompts[i::n]
OUT = a.out if a.out.startswith("/") else f"{RES}/{a.out}"
os.makedirs(OUT, exist_ok=True)
print(f"[b3] {len(prompts)} prompts x seeds {a.seeds} -> {OUT}", flush=True)


def sample_one(P, seed, out_root):
    pid, request = P["id"], P["prompt"]
    out = f"{out_root}/{pid}/seed_{seed}"; os.makedirs(out, exist_ok=True)
    log = {"prompt_id": pid, "seed": seed, "request": request, "model": R.MODEL, "attempts": [], "converged_at": None}
    t0 = time.time()
    rag_id, rag_text = R.rag_stub(request, seed); log["rag_stub_example"] = rag_id
    desc = R.ask(R.agent("b3_interpreter", R.INTERPRETER_SYS),
               f"User request: {request}\n\nReference road network retrieved from the road-network library (for style and structure hints):\n{rag_text}")
    scenario = desc.split("## Scenario")[-1].strip() if "## Scenario" in desc else desc
    open(f"{out}/interpreter_description.txt", "w").write(desc)
    gen = R.agent("b3_net_generator", R.NETGEN_SYS.format(length_rule="", fig3_nodes=R.FIG3_NODES, fig3_edges=R.FIG3_EDGES))
    ev = R.agent("b3_evaluator", R.EVAL_SYS)
    user = (f"Scenario description:\n{scenario}\n\nOriginal user request: {request}\n"
            f"Design variant {seed + 1} of 3; make it structurally different from a canonical layout (node placement, segment lengths, angles) "
            f"while matching the requested lane counts and legs exactly.")
    best = None
    for k in range(1, R.MAX_ATTEMPTS + 1):
        rec = {"attempt": k, "t": round(time.time() - t0, 1)}
        reply = R.ask(gen, user, cont=(k > 1)); open(f"{out}/netgen_reply_attempt{k}.md", "w").write(reply)
        try:
            nodes, edges = R.extract_xml(reply, "nodes"), R.extract_xml(reply, "edges")
        except Exception as e:
            rec["error"] = f"parse: {e}"; rec["feedback"] = f"Your reply could not be parsed: {e}. Re-emit both XML files in ```xml blocks, same format."
            log["attempts"].append(rec); user = rec["feedback"]; continue
        open(f"{out}/nodes_attempt{k}.nod.xml", "w").write(nodes); open(f"{out}/edges_attempt{k}.edg.xml", "w").write(edges)
        rc, msg = R.run(["netconvert", "-n", f"nodes_attempt{k}.nod.xml", "-e", f"edges_attempt{k}.edg.xml", "--no-turnarounds",
                       "-o", f"net_attempt{k}.net.xml"], out)
        rec["netconvert_rc"] = rc; rec["netconvert_msg"] = msg[-1500:]
        if rc != 0 or not os.path.exists(f"{out}/net_attempt{k}.net.xml"):
            rec["error"] = "netconvert failed"; rec["feedback"] = f"netconvert failed:\n{msg[-1500:]}\nFix the node and edge files and answer again in the same format."
            log["attempts"].append(rec); user = rec["feedback"]; continue
        counts = R.net_counts(f"{out}/net_attempt{k}.net.xml"); rec["counts"] = {kk: v for kk, v in counts.items() if kk != "junctions"}
        rec["main_junction"] = counts["junctions"].get(counts["main_junction"])
        ok, detail = R.prompt_match(pid, counts); rec["prompt_match"] = {"pass": ok, "detail": detail}
        rc2, msg2 = R.run(["netconvert", "-s", f"net_attempt{k}.net.xml", "--opendrive-output", f"map_attempt{k}_unfixed.xodr"], out)
        rec["xodr_export_rc"] = rc2
        vlm_text = ""
        if rc2 == 0:
            rec["dangling_links_removed"] = R.fix_dangling_junction_links(f"{out}/map_attempt{k}_unfixed.xodr", f"{out}/map_attempt{k}.xodr")
            try:
                from xodr_to_scene import xodr_to_scene
                scene = xodr_to_scene(f"{out}/map_attempt{k}.xodr", 1.0, f"{out}/.esmini_scene_attempt{k}.log")
                R.bev_png(scene, f"{out}/bev_attempt{k}.png")
                import base64
                b64 = base64.b64encode(open(f"{out}/bev_attempt{k}.png", "rb").read()).decode()
                netxml = open(f"{out}/net_attempt{k}.net.xml").read()[:20000]
                vlm_text = R.ask(R.agent("b3_vlm_interpreter", R.VLM_SYS), [
                    {"type": "text", "text": "Bird's-eye view of the generated network:"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                    {"type": "text", "text": f"SUMO net.xml (truncated to 20k chars):\n{netxml}"}])
                open(f"{out}/vlm_description_attempt{k}.txt", "w").write(vlm_text)
            except Exception as e:
                rec["vlm_error"] = repr(e)
        verdict = R.ask(ev, f"USER REQUEST: {request}\n\nINTERPRETER DESCRIPTION:\n{scenario}\n\nVLM SUMMARY OF THE GENERATED NETWORK:\n{vlm_text or '(unavailable)'}\n\n"
                          f"MACHINE-MEASURED COUNTS (sumolib on the built net): {json.dumps({'summary': rec['counts'], 'junctions': counts['junctions']})}\n"
                          f"RULE-BASED PROMPT MATCH: {detail}")
        open(f"{out}/evaluator_attempt{k}.md", "w").write(verdict)
        aligned = "NOT ALIGNED" not in verdict.upper() and "ALIGNED" in verdict.upper()
        tips = verdict.split("## Tips")[-1].strip() if "## Tips" in verdict else verdict
        rec["evaluator_aligned"] = aligned; rec["evaluator_tips"] = tips[:1500]
        best = k
        log["attempts"].append(rec)
        if aligned and ok is not False:
            log["converged_at"] = k; break
        rec["feedback"] = f"Evaluator verdict: NOT ALIGNED.\nTips:\n{tips[:1500]}\nRule check: {detail}\nRevise the node and edge files and answer again in the same format."
        user = rec["feedback"]
    log["final_attempt_used"] = best; log["seconds"] = round(time.time() - t0, 1)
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
        counts = R.net_counts(f"{out}/net.net.xml"); ok, detail = R.prompt_match(pid, counts)
        v["checks"]["prompt_match"] = {"pass": ok, "detail": detail}
        v["net_counts"] = {k: c for k, c in counts.items() if k != "junctions"}; v["junctions_sumolib"] = counts["junctions"]
        v["converged_at"] = log["converged_at"]; v["attempts_used"] = len(log["attempts"])
        json.dump(v, open(f"{out}/checks.json", "w"), indent=1)
        scene = xodr_to_scene(f"{out}/map.xodr", 1.0, f"{out}/.esmini_scene.log") if os.path.exists(f"{out}/map.xodr") else {"lanes": [], "reference_lines": [], "polylines": [], "agents": []}
        conv = f"conv@{log['converged_at']}" if log["converged_at"] else f"no conv/{len(log['attempts'])}"
        scene.update({"name": f"b3_{pid}_s{seed}", "baseline": "omnitester", "prompt": request, "category": P.get("category"), "seed": seed,
                      "checks": v["checks"], "annotation": f"{detail} | {conv}"[:180]})
        json.dump(scene, open(f"{out}/scene.json", "w"))
    json.dump(log, open(f"{out}/attempts.json", "w"), indent=1)
    return log


ok, failed = 0, 0
for i, P in enumerate(prompts):
    for s in a.seeds:
        out = f"{OUT}/{P['id']}/seed_{s}"
        t0 = time.time()
        if os.path.exists(f"{out}/attempts.json"):
            ok += 1; continue
        try:
            log = sample_one(P, s, OUT)
            print(f"[b3] {i+1}/{len(prompts)} {P['id']}/s{s}: attempts={len(log['attempts'])} converged_at={log['converged_at']} ({time.time()-t0:.0f}s)", flush=True)
            ok += 1
        except Exception as e:
            failed += 1
            os.makedirs(out, exist_ok=True)
            open(f"{out}/ERROR.txt", "w").write(traceback.format_exc())
            print(f"[b3] {i+1}/{len(prompts)} {P['id']}/s{s}: FAILED {e} ({time.time()-t0:.0f}s)", flush=True)
print(f"[b3] DONE ok={ok} failed={failed}", flush=True)

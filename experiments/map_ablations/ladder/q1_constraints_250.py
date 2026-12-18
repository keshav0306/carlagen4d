#!/usr/bin/env python3
"""How many of the 250 prompts satisfy all constraints and route checks?

Joins, per prompt (Ours rows of the 250-prompt set, success_recount.json per_map):
  * the VLM judge on all 250 (evaluation/vlm_judge/judge.py output, method 'Ours'):
      prompt_adherence 0-5 ('does the map realise counts of arms/lanes/streets, angles, spacing,
      stated distances'), elevation_correctness when the prompt makes a vertical claim
  * the agent's own recorded checks on the FINAL map (layout_agent/result.json or result.json):
      errors / warnings of the last compile, the last check_routes verdict in the tool log,
      and the number of connected pieces of traffic lanes in the final report
No new metrics, no re-generation.

    python q1_constraints_250.py [--judge results_250.json] [--dir <ladder out dir>]
"""
import argparse, json, os, re, sys, collections, glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "evaluation", "map_eval"))
import prompt_set as PS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--judge", default=os.path.join(PS.EVAL_ROOT, "vlm_judge", "results_250.json"))
ap.add_argument("--dir", default=os.path.join(PS.EVAL_ROOT, "ladder"),
                help="holds success_recount.json; q1_constraints_250.json is written here")
A = ap.parse_args()
OUTDIR = A.dir
rows = json.load(open(os.path.join(OUTDIR, "success_recount.json")))["per_map"]
judge = {e["prompt_id"]: e["scores"] for e in json.load(open(A.judge)) if e["method"] == "Ours"}

def agent_record(d):
    for p in (os.path.join(d, "layout_agent", "result.json"), os.path.join(d, "result.json")):
        if os.path.isfile(p):
            try:
                r = json.load(open(p))
            except Exception:
                continue
            if isinstance(r, dict) and ("log" in r or "report" in r):
                return r, p
    return None, None

out = []
for m in rows:
    pid, d = m["prompt_id"], m["dir"]
    r, src = agent_record(d) if d and os.path.isdir(d) else (None, None)
    log = (r or {}).get("log") or []
    cr = [x for x in log if isinstance(x, dict) and x.get("tool") == "check_routes"]
    rep = (r or {}).get("report") or ""
    pieces = re.search(r"(\d+) piece\(s\) of traffic lanes", rep)
    s = judge.get(pid) or {}
    out.append(dict(
        prompt_id=pid, prompt_set=m["prompt_set"], loadable=m["manifest_status"] == "ok",
        category=m["category"], record=src,
        errors=(r or {}).get("errors"), warnings=(r or {}).get("warnings"),
        route_checks_run=len(cr), last_route_check=(cr[-1].get("passed") if cr else None),
        last_route_check_n=(cr[-1].get("routes") if cr else None),
        lane_pieces=int(pieces.group(1)) if pieces else None,
        pa=s.get("prompt_adherence"), topo=s.get("topology_correctness"),
        vertical=s.get("prompt_has_vertical_claim"), elev=s.get("elevation_correctness"),
        verdict=s.get("verdict")))

N = len(out)
def cnt(f): return sum(1 for o in out if f(o))
clean = lambda o: o["loadable"] and o["errors"] == 0 and o["warnings"] == 0
routes = lambda o: o["last_route_check"] is True
conn = lambda o: o["lane_pieces"] == 1
elev_ok5 = lambda o: (not o["vertical"]) or (o["elev"] == 5)
elev_ok4 = lambda o: (not o["vertical"]) or ((o["elev"] or 0) >= 4)
pa5 = lambda o: o["pa"] == 5
pa4 = lambda o: (o["pa"] or 0) >= 4
S = collections.OrderedDict()
S["prompts"] = N
S["judged"] = cnt(lambda o: o["pa"] is not None)
S["loadable"] = cnt(lambda o: o["loadable"])
S["final compile 0 errors 0 warnings"] = cnt(clean)
S["route check run on final map and passed"] = cnt(lambda o: o["loadable"] and routes(o))
S["no route check recorded"] = cnt(lambda o: o["loadable"] and o["route_checks_run"] == 0)
S["last route check FAILED"] = cnt(lambda o: o["loadable"] and o["last_route_check"] is False)
S["single connected lane network"] = cnt(lambda o: o["loadable"] and conn(o))
S["STRUCTURAL all (clean + routes passed + connected)"] = cnt(lambda o: clean(o) and routes(o) and conn(o))
S["judge: prompt_adherence = 5 (all stated constraints realised)"] = cnt(lambda o: o["loadable"] and pa5(o))
S["judge: prompt_adherence >= 4 (minor deviation)"] = cnt(lambda o: o["loadable"] and pa4(o))
S["judge: vertical prompts"] = cnt(lambda o: o["vertical"])
S["judge: vertical prompts with elevation = 5"] = cnt(lambda o: o["vertical"] and o["elev"] == 5)
S["STRICT ALL: structural all + PA=5 + elevation=5 if vertical"] = cnt(lambda o: clean(o) and routes(o) and conn(o) and pa5(o) and elev_ok5(o))
S["LENIENT ALL: structural all + PA>=4 + elevation>=4 if vertical"] = cnt(lambda o: clean(o) and routes(o) and conn(o) and pa4(o) and elev_ok4(o))
by = collections.defaultdict(lambda: collections.Counter())
for o in out:
    k = o["prompt_set"]; by[k]["n"] += 1
    by[k]["strict"] += clean(o) and routes(o) and conn(o) and pa5(o) and elev_ok5(o)
    by[k]["lenient"] += clean(o) and routes(o) and conn(o) and pa4(o) and elev_ok4(o)
    by[k]["loadable"] += o["loadable"]
pa_hist = collections.Counter(o["pa"] for o in out if o["loadable"])
json.dump(dict(summary=S, by_set={k: dict(v) for k, v in by.items()}, pa_hist=dict(pa_hist), rows=out),
          open(os.path.join(OUTDIR, "q1_constraints_250.json"), "w"), indent=1)
for k, v in S.items(): print(f"{v:4d}  {100*v/N:5.1f}%  {k}")
print("by set:", {k: dict(v) for k, v in by.items()})
print("PA histogram (loadable):", dict(sorted(pa_hist.items(), key=lambda x: (x[0] is None, x[0]))))

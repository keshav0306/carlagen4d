#!/usr/bin/env python3
"""Uniform, agent-independent route check for every loadable map of the 250:
load map.xodr offline (carla.Map, no server), build CARLA's GlobalRoutePlanner graph (sampling 2 m),
and measure strong connectivity of the driving network:
  scc_frac   = share of route-graph nodes in the largest strongly connected component
               (1.0 = from every lane you can drive to every other lane)
  pair_ok    = share of 200 random (start, goal) driving waypoint pairs with a route (seeded)
Writes q1_route_scc.json next to success_recount.json (resumable: maps already in the file
are skipped). Needs the CARLA Python API; no server.

    python q1_route_scc.py [--dir <ladder out dir>]"""
import argparse, json, os, sys, random

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "evaluation", "map_eval"))
import prompt_set as PS  # noqa: E402
PS.paths.add_src_to_path()
import carla, networkx as nx  # noqa: E402
from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.join(PS.EVAL_ROOT, "ladder"))
A = ap.parse_args()
OUT = os.path.join(A.dir, "q1_route_scc.json")
rows = json.load(open(os.path.join(A.dir, "success_recount.json")))["per_map"]
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for m in rows:
    pid = m["prompt_id"]
    if pid in res or m["manifest_status"] != "ok":
        continue
    x = os.path.join(m["dir"], "signed", "map.xodr")
    x = x if os.path.isfile(x) else os.path.join(m["dir"], "map.xodr")
    try:
        cm = carla.Map(pid, open(x).read())
        g = GlobalRoutePlanner(cm, 2.0)
        G = g._graph
        scc = max(nx.strongly_connected_components(G), key=len)
        rng = random.Random(0)
        wps = [w for w in cm.generate_waypoints(5.0) if w.lane_type == carla.LaneType.Driving]
        ok = 0; n = 0
        for _ in range(200):
            a, b = rng.sample(wps, 2)
            try:
                r = g.trace_route(a.transform.location, b.transform.location)
                n += 1
                ok += bool(r) and r[-1][0].transform.location.distance(b.transform.location) < 10.0
            except Exception:
                n += 1
        res[pid] = dict(scc_frac=len(scc) / max(G.number_of_nodes(), 1), nodes=G.number_of_nodes(),
                        n_scc=nx.number_strongly_connected_components(G), pair_ok=ok / max(n, 1), xodr=x)
    except Exception as e:
        res[pid] = dict(error=str(e)[:200], xodr=x)
    json.dump(res, open(OUT, "w"), indent=1)
    print(pid, res[pid].get("scc_frac"), res[pid].get("pair_ok"), res[pid].get("error", ""), flush=True)

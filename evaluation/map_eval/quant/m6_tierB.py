#!/usr/bin/env python3
"""Tier B metrics 6-8 -- OpenDRIVE-only methods (Ours, ML-SceGen, OmniTester).

Never computed for ScenarioControl / LCTGen -- they emit no OpenDRIVE, so
these are reported as "n/a -- does not emit OpenDRIVE" for those two, never
as 0, anywhere this script's output is consumed.

6. OpenDRIVE loadability: does carla.Map(name, xodr_content) parse the file
   client-side without raising? (already gated by graph_extract.extract's
   ok flag, which itself calls carla.Map + generate_waypoints). We also
   report topology edge count (len(get_topology())) and waypoint count at
   1 m sampling (generate_waypoints(1.0)) as loadability-adjacent size
   stats.

7. Drivability / route traceability -- a mechanical connectivity measure,
   computed WITHOUT a VLM judge,
   purely via topology-graph reachability, so it is fully reproducible.
   Definition: build a DIRECTED graph over driving-lane nodes using the
   xodr's own get_topology() edges (already produced by graph_extract).
   Sample up to N_PAIRS=200 random ordered pairs (origin, destination) of
   distinct nodes (seed=0, reproducible). A pair is "traceable" iff
   networkx.has_path(G, origin, destination). Report the fraction of
   sampled pairs that are traceable. No CARLA server or route planner is
   used -- this is pure graph reachability on the topology already
   extracted client-side.

8. Elevation support -- do H-family (base) / elevation-family (novel)
   prompts actually produce non-zero grade? Definition: z_range span
   (max world-Z - min world-Z) over all sampled waypoints (graph_extract's
   z_range, from generate_waypoints(2.0)). "Non-flat" iff span > 0.2 m
   (small tolerance for floating-point/sampling noise). Reported per method
   per elevation-flagged sample id, plus an aggregate fraction non-flat.
   A map that flattens a requested grade shows up as a zero z-span.
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
import graph_extract as ge

TIER_B_METHODS = ["Ours", "ML-SceGen", "OmniTester"]
N_PAIRS = 200


def _directed_graph_from_edges(graph):
    import networkx as nx
    G = nx.DiGraph()
    G.add_nodes_from(nd["nid"] for nd in graph["nodes"])
    G.add_edges_from(tuple(e) for e in graph["edges"])
    return G


def route_traceability(graph, seed=0):
    import networkx as nx
    G = _directed_graph_from_edges(graph)
    nodes = list(G.nodes())
    n = len(nodes)
    if n < 2:
        return None
    rng = random.Random(seed)
    pairs = set()
    attempts = 0
    while len(pairs) < min(N_PAIRS, n * (n - 1)) and attempts < N_PAIRS * 20:
        a, b = rng.sample(nodes, 2)
        pairs.add((a, b))
        attempts += 1
    ok = 0
    for a, b in pairs:
        if nx.has_path(G, a, b):
            ok += 1
    return {"n_pairs": len(pairs), "n_traceable": ok, "traceable_rate": ok / len(pairs) if pairs else None}


def run():
    out = {"loadability": {}, "route_traceability": {}, "elevation": {}}

    for method in lib.METHODS:
        if method not in TIER_B_METHODS:
            out["loadability"][method] = "n/a -- does not emit OpenDRIVE"
            out["route_traceability"][method] = "n/a -- does not emit OpenDRIVE"
            out["elevation"][method] = "n/a -- does not emit OpenDRIVE"
            continue

        for scope, ids in lib.SCOPE_PAIRS:
            key = f"{method}|{scope}"
            n_attempt = n_load = 0
            edge_counts, wp_counts = [], []
            traceable_rates = []
            for map_id in ids:
                ok_gen, _ = lib.generation_ok(method, map_id, scope)
                if not ok_gen:
                    continue
                n_attempt += 1
                g = ge.extract(method, map_id, scope)
                if not g.get("ok"):
                    continue
                n_load += 1
                edge_counts.append(len(g["edges"]))
                art, _ = lib.artifact_path(method, map_id, scope)
                try:
                    m = lib.load_xodr_map(art)
                    wp_counts.append(len(m.generate_waypoints(1.0)))
                except Exception:
                    pass
                rt = route_traceability(g, seed=0)
                if rt:
                    traceable_rates.append(rt["traceable_rate"])
            out["loadability"][key] = {
                "n_attempted": n_attempt, "n_loadable": n_load,
                "loadable_rate": n_load / n_attempt if n_attempt else None,
                "median_topology_edges": float(np.median(edge_counts)) if edge_counts else None,
                "median_waypoints_1m": float(np.median(wp_counts)) if wp_counts else None,
            }
            out["route_traceability"][key] = {
                "n_samples": len(traceable_rates),
                "mean_traceable_rate": float(np.mean(traceable_rates)) if traceable_rates else None,
                "median_traceable_rate": float(np.median(traceable_rates)) if traceable_rates else None,
            }

        # elevation: only over samples whose family is elevation-flagged
        elev_rows = []
        for map_id, scope in lib.ALL_SAMPLES:
            fam = lib.family_of(map_id, scope)
            is_elev_family = (fam == "elevation") or (fam == "composite")
            if not is_elev_family:
                continue
            g = ge.extract(method, map_id, scope)
            if not g.get("ok"):
                elev_rows.append({"id": map_id, "scope": scope, "family": fam, "status": "no output"})
                continue
            zr = g.get("z_range")
            span = (zr[1] - zr[0]) if zr else 0.0
            elev_rows.append({"id": map_id, "scope": scope, "family": fam, "z_span_m": span, "non_flat": span > 0.2})
        n_ok = [r for r in elev_rows if "non_flat" in r]
        out["elevation"][method] = {
            "n_elevation_family_samples": len(elev_rows),
            "n_with_output": len(n_ok),
            "n_non_flat": sum(1 for r in n_ok if r["non_flat"]),
            "fraction_non_flat_of_generated": (sum(1 for r in n_ok if r["non_flat"]) / len(n_ok)) if n_ok else None,
            "rows": elev_rows,
        }
    return out


if __name__ == "__main__":
    r = run()
    lib.save_json(r, os.path.join(lib.PARTIALS, "m6_tierB.json"))
    for method in TIER_B_METHODS:
        for scope in lib.SCOPES:
            k = f"{method}|{scope}"
            ld = r["loadability"][k]; rt = r["route_traceability"][k]
            print(f"{k:20s} loadable={ld['n_loadable']}/{ld['n_attempted']} "
                  f"traceable_rate={rt['mean_traceable_rate']}")
        el = r["elevation"][method]
        print(f"  {method} elevation: non_flat {el['n_non_flat']}/{el['n_with_output']} "
              f"(of {el['n_elevation_family_samples']} elevation-family samples)")

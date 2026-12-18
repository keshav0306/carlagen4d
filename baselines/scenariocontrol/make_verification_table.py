import json, sys, os
scenes_dir, manual_path, out_md = sys.argv[1], sys.argv[2], sys.argv[3]
V = json.load(open(os.path.join(scenes_dir, "verification.json")))
M = json.load(open(manual_path)) if os.path.exists(manual_path) else {}
cols = ["bidirectional", "no_dangling", "no_degenerate", "no_stacked_agents"]
hdr = "| sample | N_l | N_a | links | bidirectional (asym) | no dangling (n, max gap m) | no degenerate (interior <1 m, self-x; border frags) | agents not stacked (pairs; veh-veh) | structural | prompt match (manual) | note |"
lines = [hdr, "|" + "---|" * 11]
tot = {c: 0 for c in cols}; n = 0; pm = {"match": 0, "partial": 0, "mismatch": 0}
for sid, ck in V.items():
    man = M.get(sid, ["n/a", ""])
    n += 1
    for c in cols: tot[c] += int(bool(ck[c]))
    if man[0] in pm: pm[man[0]] += 1
    nl = ck.get("lane_type_counts", {}); NL = sum(int(v) for v in nl.values())
    NA = ck["n_vehicles"] + ck["n_pedestrians"] + ck["n_static"]
    yn = lambda b: "PASS" if b else "FAIL"
    lines.append(f"| {sid} | {NL} | {NA} | {ck['n_links']} | {yn(ck['bidirectional'])} ({ck['asymmetric_links']}) | {yn(ck['no_dangling'])} ({ck['dangling_links']}, {ck['max_link_gap_m']:.1f}) | "
                 f"{yn(ck['no_degenerate'])} ({ck['zero_length_lanes']}, {ck['self_intersecting_lanes']}; {ck['border_fragments']}) | {yn(ck['no_stacked_agents'])} ({ck['overlapping_agent_pairs']}; {ck['overlapping_vehicle_pairs']}) | "
                 f"{yn(ck['structural_pass'])} | {man[0]} | {man[1]} |")
summary = f"\n**Totals over {n} samples**: " + ", ".join(f"{c} {tot[c]}/{n}" for c in cols) + f"; all four structural checks {sum(int(bool(V[s]['structural_pass'])) for s in V)}/{n}. Prompt match (manual): {pm}.\n"
open(out_md, "w").write("\n".join(lines) + summary)
print(summary)

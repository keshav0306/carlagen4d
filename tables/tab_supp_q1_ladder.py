"""tab:supp-q1-ladder -- from loadable maps to satisfied prompts, over the 250 prompts.

Each row adds its requirement to every row above it:
  1. loadable map (manifest status ok)
  2. + the agent finished with a clean compile (success_recount category clean_finish)
  3. + one connected lane network (the agent's final report has exactly 1 piece of traffic lanes)
  4. + judge: prompt satisfied (prompt_adherence >= 4 and, for prompts with a vertical claim,
       elevation_correctness >= 4)
  5. + the agent's last route check passed (reported as a separate total)

Reads q1_constraints_250.json written by experiments/map_ablations/ladder/q1_constraints_250.py.

usage:
  python tables/tab_supp_q1_ladder.py $CARLAGEN4D_OUT/map_eval/ladder/q1_constraints_250.json
"""
import argparse
import json

from _table_fmt import print_md

SETS = ["base", "ordinary", "novel", "complex"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("constraints")
    a = ap.parse_args()
    rows = json.load(open(a.constraints))["rows"]
    for r in rows:
        if r["prompt_set"] == "r":
            r["prompt_set"] = "ordinary"
    load = lambda o: o["loadable"]
    clean = lambda o: load(o) and o["category"] == "clean_finish"
    conn = lambda o: clean(o) and o["lane_pieces"] == 1
    sat = lambda o: conn(o) and (o["pa"] or 0) >= 4 and \
        ((not o["vertical"]) or (o["elev"] or 0) >= 4)
    route = lambda o: sat(o) and o["last_route_check"] is True
    ladder = [("Loadable map", load), ("+ agent finished with a clean compile", clean),
              ("+ one connected lane network", conn), ("+ judge: prompt satisfied", sat),
              ("Prompt satisfied, and the agent's last route check passed", route)]
    n = len(rows)
    size = {s: sum(1 for o in rows if o["prompt_set"] == s) for s in SETS}
    out = []
    for name, f in ladder:
        k = sum(1 for o in rows if f(o))
        out.append([name, k, f"{100 * k / n:.1f}"] +
                   [sum(1 for o in rows if o["prompt_set"] == s and f(o)) for s in SETS])
    print_md(["Requirement (cumulative)", f"All ({n})", "%"] + [f"{s} ({size[s]})" for s in SETS], out)


if __name__ == "__main__":
    main()

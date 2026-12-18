"""tab:supp-cost-model -- map generation on the 30-prompt subset: finished, maps, structural
validity and VLM-judge scores for every system.

Inputs, all under the subset root (default $CARLAGEN4D_OUT/map_ablations/subset30) and produced
by experiments/map_ablations/run_subset30.sh and the scripts in experiments/map_ablations/cost/:
  runs/<system>/...            per-prompt outputs
  validity_all_arms.json       cost/validate_all_arms.py
  judge_results*.json          evaluation/vlm_judge/judge.py on cost/build_judge_manifest.py's manifest
Columns: Finished = the system's loop completed within its budget (our agent: result.json
`finished`; OmniTester: its evaluator converged; ML-SceGen has no loop); Maps = a map file was
produced; Valid = the map passes every shared structural check; judge axes are 0-5 means over
all subset prompts with a missing map scored 0; Elevation is the mean over prompts the judge
scored for elevation (n given).

usage:
  python tables/tab_supp_cost_model.py --root $CARLAGEN4D_OUT/map_ablations/subset30 \
      --judge $CARLAGEN4D_OUT/map_ablations/subset30/judge_results.json
"""
import argparse
import glob
import json
import os

from _table_fmt import fmt, print_md

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# judge label -> (runs subdir, validity key, output kind)
SYSTEMS = [
    ("Ours", "ours", "loop"),
    ("Ours, matched budget", "ours_matched", "loop"),
    ("High-level road API", "high_level_api", "loop"),
    ("Ours, open-weight", "open_weight", "loop"),
    ("OmniTester", "omnitester", "omnitester"),
    ("ML-SceGen", "mlscegen", "mlscegen"),
]
AXES = ["prompt_adherence", "topology_correctness", "geometric_plausibility",
        "image_file_consistency"]


def finished_and_maps(root, sub, kind, ids):
    fin = maps = 0
    for pid in ids:
        if kind == "loop":
            r = os.path.join(root, "runs", sub, pid, "result.json")
            fin += bool(os.path.isfile(r) and json.load(open(r)).get("finished"))
            maps += os.path.isfile(os.path.join(root, "runs", sub, pid, "map.xodr"))
        elif kind == "omnitester":
            a = os.path.join(root, "runs", sub, pid, "seed_0", "attempts.json")
            fin += bool(os.path.isfile(a) and json.load(open(a)).get("converged_at") is not None)
            maps += os.path.isfile(os.path.join(root, "runs", sub, pid, "seed_0", "map.xodr"))
        else:
            maps += os.path.isfile(os.path.join(root, "runs", sub, pid, "seed_0", "scenario.xodr"))
    return (fin if kind != "mlscegen" else None), maps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.environ.get("CARLAGEN4D_OUT", os.path.join(REPO, "outputs")),
                                                   "map_ablations", "subset30"))
    ap.add_argument("--subset", default=os.path.join(REPO, "prompts", "subset30.json"))
    ap.add_argument("--judge", nargs="+", required=True, help="judge results file(s)")
    a = ap.parse_args()
    ids = [p["id"] for p in json.load(open(a.subset))]
    validity = json.load(open(os.path.join(a.root, "validity_all_arms.json")))
    J = {}
    for f in a.judge:
        for r in json.load(open(f)):
            J[(r["method"], r["prompt_id"])] = r.get("scores") or {}
    rows = []
    for label, sub, kind in SYSTEMS:
        if not os.path.isdir(os.path.join(a.root, "runs", sub)):
            continue
        fin, maps = finished_and_maps(a.root, sub, kind, ids)
        valid = sum(1 for v in validity.get(sub, {}).values() if v.get("all_pass"))
        cells = []
        for ax in AXES:
            vals = []
            for pid in ids:
                v = J.get((label, pid), {}).get(ax)
                vals.append(v if isinstance(v, (int, float)) else 0)
            cells.append(fmt(sum(vals) / len(vals)))
        ev = [J[(label, pid)].get("elevation_correctness") for pid in ids if (label, pid) in J]
        ev = [v for v in ev if isinstance(v, (int, float))]
        cells.append(f"{sum(ev) / len(ev):.2f} (n={len(ev)})" if ev else "--")
        rows.append([label, "--" if fin is None else fin, maps, valid] + cells)
    print_md(["Method", "Finished", "Maps", "Valid", "Adherence", "Topology", "Geometry",
              "Img/file", "Elevation"], rows)


if __name__ == "__main__":
    main()

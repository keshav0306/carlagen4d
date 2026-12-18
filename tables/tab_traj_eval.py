"""tab:traj_eval -- trajectory generation, ours vs TTSG, on the trajectory prompt set.

Reads results.json written by evaluation/trajectory_eval/tally.py. Execution success counts
prompts whose scenario executed and produced a trajectory bundle (failures stay in the
denominator). Collision and heading-discontinuity rates are micro-aggregates over successful
executions; motion fidelity is the VLM judge's mean over successful executions; brackets are
95% bootstrap confidence intervals (10,000 resamples).

usage:
  python tables/tab_traj_eval.py $CARLAGEN4D_OUT/trajectory_eval/results.json
"""
import argparse
import json

from _table_fmt import ci, print_md

ROWS = [("Overall collision (lower)", "overall_collision", 3),
        ("Ego-actor collision (lower)", "ego_actor_collision", 3),
        ("Actor-actor collision (lower)", "actor_actor_collision", 3),
        ("Heading discontinuity (lower)", "heading_discontinuity_rate", 3),
        ("Motion fidelity (higher)", "motion_fidelity", 2)]
LABEL = {"ours": "CARLAGen4D (ours)", "ttsg": "TTSG"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--methods", nargs="+", default=["ours", "ttsg"])
    a = ap.parse_args()
    d = json.load(open(a.results))
    M = {m: d["methods"][m] for m in a.methods if m in d["methods"]}
    n = d["protocol"]["prompt_count"]
    rows = [["Execution success"] + [f"{M[m]['success_count']}/{n} ({M[m]['success_count'] / n:.2f})"
                                     for m in M]]
    for lab, key, nd in ROWS:
        cells = []
        for m in M:
            v = M[m].get(key)
            cells.append("--" if not v else ci(v["mean"], v.get("bootstrap_95_ci"), nd))
        rows.append([lab] + cells)
    print_md([""] + [LABEL.get(m, m) for m in M], rows)


if __name__ == "__main__":
    main()

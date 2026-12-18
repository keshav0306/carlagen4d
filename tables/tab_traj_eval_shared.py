"""tab:traj_eval_shared -- trajectory quality on the prompts that both methods execute.

Reads shared_scenes.json written by evaluation/trajectory_eval/shared_scenes.py. Collision and
heading-discontinuity rates are aggregated as in tab:traj_eval (pooled numerator/denominator
over the shared prompts); judge scores are means over the shared prompts. Brackets are 95%
percentile bootstrap CIs over prompts (10,000 resamples). Prints the shared prompt ids first.

usage:
  python tables/tab_traj_eval_shared.py $CARLAGEN4D_OUT/trajectory_eval/shared_scenes.json
"""
import argparse
import json

from _table_fmt import ci, print_md

ROWS = [("Overall collision (lower)", "overall_collision", 3),
        ("Ego-actor collision (lower)", "ego_actor_collision", 3),
        ("Actor-actor collision (lower)", "actor_actor_collision", 3),
        ("Heading discontinuity (lower)", "heading_discontinuity_rate", 2),
        ("Motion fidelity (higher)", "motion_fidelity", 2),
        ("Scene-geometry alignment (higher)", "scene_geometry_alignment", 2),
        ("Holistic score (higher)", "holistic_score", 2)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shared")
    a = ap.parse_args()
    d = json.load(open(a.shared))
    print(f"shared prompts ({d['n_shared']}): {', '.join(d['shared_ids'])}\n")
    micro = d.get("pooled_micro_on_shared", {})
    micro_key = {"overall_collision": "overall_collision", "ego_actor_collision": "ego_actor_collision",
                 "heading_discontinuity_rate": "heading_discontinuity_rate_pct"}
    yn = {True: "yes", False: "no", None: "--"}
    rows = []
    for lab, key, nd in ROWS:
        if key in micro_key and micro_key[key] in micro:
            e = micro[micro_key[key]]
            cells = [ci(e[m]["rate"], e[m]["ci95"], nd) for m in ("ours", "ttsg")]
            rows.append([lab] + cells + [yn[e.get("ci_overlap")]])
            continue
        e = d["metrics"][key]
        cells = []
        for m in ("ours", "ttsg"):
            s = e[m]["shared"]
            cells.append("--" if not s["n"] else ci(s["mean"], s["ci95"], nd))
        rows.append([lab] + cells + [yn[e["shared_ci_overlap"]]])
    print_md(["", "CARLAGen4D (ours)", "TTSG", "CIs overlap"], rows)


if __name__ == "__main__":
    main()

"""tab:dsl_ablation -- removing the DSL or the compile loop, 50 prompts per arm.

Reads results.json written by experiments/map_ablations/dsl_ablation/tally.py. Columns:
Clean (declared, error-free completion), Produced (runs that returned any map), Stopped
(graceful budget stops, which keep the last map), mean output tokens and seconds per run,
and clean runs per prompt set.

usage:
  python tables/tab_dsl_ablation.py $CARLAGEN4D_OUT/map_ablations/dsl_ablation/results.json
"""
import argparse
import json

from _table_fmt import print_md

SETS = ["base", "ordinary", "novel", "complex"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    a = ap.parse_args()
    d = json.load(open(a.results))
    rows = []
    for x in d["summary"]:
        pp = {("ordinary" if k == "r" else k): v for k, v in x["per"].items()}
        per = [f"{pp[s][0]}/{pp[s][1]}" if s in pp else "--" for s in SETS]
        rows.append([x["name"], f"{x['fin']}/{x['n']}", x["mp"], x["tb"],
                     f"{x['tok']:.0f}", f"{x['sec']:.0f}"] + per)
    print_md(["Arm", "Clean", "Produced", "Stopped", "Tokens", "Sec."] + SETS, rows)


if __name__ == "__main__":
    main()

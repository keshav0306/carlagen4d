"""tab:cross_judge -- the same judgements scored by two judges from different providers.

Takes the main judge's results (evaluation/vlm_judge/judge.py) and the second provider's
results (evaluation/vlm_judge/judge_openai.py, run with --prompts-n on a stratified subset),
restricts both to the cells scored by both, and prints per-method means of each axis side by
side. evaluation/vlm_judge/compare_judges.py prints rank orders and per-cell agreement.

usage:
  python tables/tab_cross_judge.py $CARLAGEN4D_OUT/map_eval/vlm_judge/results_250.json \
      $CARLAGEN4D_OUT/map_eval/vlm_judge/results_openai.json
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "evaluation", "vlm_judge"))
import compare_judges as CJ  # noqa: E402
from _table_fmt import fmt, print_md  # noqa: E402

ORDER = ["Ours", "OmniTester", "ML-SceGen", "ScenarioControl", "LCTGen"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("judge_a", help="main judge results")
    ap.add_argument("judge_b", help="second-provider judge results")
    a = ap.parse_args()
    A, B = CJ.load(a.judge_a), CJ.load(a.judge_b)
    shared = sorted(set(A) & set(B))
    print(f"cells scored by both judges: {len(shared)} "
          f"({len({p for p, _ in shared})} prompts)\n")
    means = {key: (CJ.mean_by_method(A, key, shared), CJ.mean_by_method(B, key, shared))
             for key, _ in CJ.AXES}
    methods = [m for m in ORDER if any(m == mm for _, mm in shared)] + \
              sorted({m for _, m in shared} - set(ORDER))
    header = ["Method"] + [f"{lab} ({j})" for _, lab in CJ.AXES for j in ("A", "B")]
    rows = []
    for m in methods:
        r = [m]
        for key, _ in CJ.AXES:
            ma, mb = means[key]
            r += [fmt(ma.get(m)), fmt(mb.get(m))]
        rows.append(r)
    print_md(header, rows)


if __name__ == "__main__":
    main()

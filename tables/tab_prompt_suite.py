"""tab:prompt-suite -- composition of the 250-prompt map-generation evaluation suite.

Prints, per prompt set, the number of prompts and the median prompt length in words, from
prompts/map_eval_250.jsonl.

usage:
  python tables/tab_prompt_suite.py [prompts/map_eval_250.jsonl]
"""
import argparse
import json
import os
import statistics

from _table_fmt import print_md

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PURPOSE = {"base": "Layouts expressible in the shipped towns",
           "novel": "Topologies absent from any shipped town",
           "ordinary": "Plain networks of the kind that dominate real roads",
           "complex": "Several constraints composed in one map"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", nargs="?", default=os.path.join(REPO, "prompts", "map_eval_250.jsonl"))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.prompts) if l.strip()]
    out = []
    for s in ["base", "novel", "ordinary", "complex"]:
        w = [len(r["prompt"].split()) for r in rows if r["set"] == s]
        out.append([s, PURPOSE[s], len(w), f"{statistics.median(w):g}" if w else "--"])
    print_md(["Set", "Purpose", "N", "Median words"], out)


if __name__ == "__main__":
    main()

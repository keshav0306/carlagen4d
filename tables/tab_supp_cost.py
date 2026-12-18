"""tab:supp-cost -- cost per prompt on the 30-prompt subset.

Reads <root>/cost.json (experiments/map_ablations/cost/build_cost_table.py, from the usage
traces) and <root>/runtime_repairs.json (cost/build_runtime_table.py). Output and input tokens
are means per completed prompt; cache reads are the share of input tokens served from the
prompt cache; cost is the API cost per prompt at the given per-million-token prices; LLM calls
(API calls in the trace per completed prompt),
repairs (compile-loop runs after the first, mean and max) and runtime (mean / median seconds)
are per prompt.

usage:
  python tables/tab_supp_cost.py --root $CARLAGEN4D_OUT/map_ablations/subset30 \
      --price-input 2 --price-cache-write 2.5 --price-cache-read 0.2 --price-output 10
"""
import argparse
import json
import os

from _table_fmt import print_md

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL = {"ours": "Ours", "ours_matched": "Ours, matched budget",
         "high_level_api": "High-level road API (SUMO)", "open_weight": "Ours, open-weight",
         "omnitester": "OmniTester", "mlscegen": "ML-SceGen"}


def k(x):
    return "--" if x is None else f"{x / 1000:.0f}k"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.join(os.environ.get("CARLAGEN4D_OUT", os.path.join(REPO, "outputs")),
                                                   "map_ablations", "subset30"))
    ap.add_argument("--price-input", type=float, required=True, help="$ per M uncached input tokens")
    ap.add_argument("--price-cache-write", type=float, required=True, help="$ per M cache-write tokens")
    ap.add_argument("--price-cache-read", type=float, required=True, help="$ per M cache-read tokens")
    ap.add_argument("--price-output", type=float, required=True, help="$ per M output tokens")
    ap.add_argument("--systems", nargs="+", default=list(LABEL))
    a = ap.parse_args()
    cost = json.load(open(os.path.join(a.root, "cost.json")))
    rt = json.load(open(os.path.join(a.root, "runtime_repairs.json")))["summary"]
    rows = []
    for s in a.systems:
        if s not in cost:
            continue
        p = cost[s]["per_prompt"]
        inp = p.get("input") or 0
        dollars = (p.get("uncached", 0) * a.price_input + p.get("cache_write", 0) * a.price_cache_write
                   + p.get("cache_read", 0) * a.price_cache_read + p.get("output", 0) * a.price_output) / 1e6
        r = rt.get(s) or {}
        sec, rep = r.get("seconds"), r.get("repairs")
        rows.append([LABEL.get(s, s), k(p.get("output")), k(inp) if inp else "--",
                     f"{100 * p.get('cache_read', 0) / inp:.0f}%" if inp else "--",
                     f"{dollars:.2f}",
                     f"{p.get('calls', 0):.1f}",
                     f"{rep['mean']:.1f} ({rep['max']})" if rep else "--",
                     f"{sec['mean']:.0f} / {sec['median']:.0f}" if sec else "--"])
    print_md(["Method", "Output tok.", "Input tok.", "Cache reads", "Cost ($)", "LLM calls",
              "Repairs mean (max)", "Runtime (s) mean / median"], rows)


if __name__ == "__main__":
    main()

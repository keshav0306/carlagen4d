#!/usr/bin/env python3
"""Token cost per system on the 30-prompt subset, from the LLM usage traces.

Every system is run with LLM_TRACE_PATH=<root>/traces/<arm>.jsonl, which appends one record
per API call carrying the provider's `usage` block. This script sums, per arm: API calls,
output tokens, and input tokens split by cache status (uncached input, cache writes, cache
reads), and divides by the number of prompts the arm completed. It writes <root>/cost.json,
which tables/tab_supp_cost.py turns into the cost table.

Optional <root>/trace_segments.json lists timestamp windows to drop per arm (calls spent by a
harness misconfiguration rather than by the system), as {"<arm>": [{"from": iso, "to": iso,
"why": str}, ...]}.

    python build_cost_table.py --root $CARLAGEN4D_OUT/map_ablations/subset30
"""
import argparse, glob, json, os, sys
from collections import defaultdict
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from common import paths  # noqa: E402

DEFAULT_ROOT = os.path.join(paths.OUT, "map_ablations", "subset30")
# arm -> glob (relative to <root>/runs) whose matches count the prompts the arm completed
DONE = {"ours": "ours/*/result.json",
        "ours_matched": "ours_matched/*/result.json",
        "high_level_api": "high_level_api/*/result.json",
        "open_weight": "open_weight/*/result.json",
        "omnitester": "omnitester/*/seed_0/attempts.json",
        "mlscegen": "mlscegen/**/checks.json"}


def excluded(root, arm):
    p = os.path.join(root, "trace_segments.json")
    if not os.path.exists(p):
        return []
    return [(datetime.fromisoformat(w["from"]), datetime.fromisoformat(w["to"]))
            for w in (json.load(open(p)).get(arm) or [])]


def trace_totals(root, arm):
    p = os.path.join(root, "traces", arm + ".jsonl")
    t = defaultdict(int)
    if not os.path.exists(p):
        return None
    ex = excluded(root, arm)
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except Exception:
            continue
        ts = e.get("timestamp")
        if ts and ex:
            try:
                tsd = datetime.fromisoformat(ts)
                if any(a <= tsd <= b for a, b in ex):
                    t["excluded_calls"] += 1
                    continue
            except Exception:
                pass
        u = e.get("usage") or {}
        if isinstance(u, str):
            continue
        t["calls"] += 1
        t["output"] += u.get("output_tokens", 0) or u.get("completion_tokens", 0) or 0
        t["uncached"] += u.get("input_tokens", 0) or u.get("prompt_tokens", 0) or 0
        t["cache_write"] += u.get("cache_creation_input_tokens", 0) or 0
        t["cache_read"] += u.get("cache_read_input_tokens", 0) or 0
    t["input"] = t["uncached"] + t["cache_write"] + t["cache_read"]
    return dict(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--arms", nargs="+", default=list(DONE))
    a = ap.parse_args()
    out = {}
    for arm in a.arms:
        t = trace_totals(a.root, arm)
        n = len(glob.glob(os.path.join(a.root, "runs", DONE.get(arm, arm + "/*/result.json")),
                          recursive=True))
        if t is None:
            print(f"{arm:15s} no trace file"); continue
        per = {k: (v / n if n else None) for k, v in t.items()}
        out[arm] = {"n_prompts_done": n, "totals": t, "per_prompt": per}
        print(f"{arm:15s} n={n:3d} calls={t['calls']:5d} out/prompt={per['output'] or 0:9.0f} "
              f"in/prompt={per['input'] or 0:9.0f}")
    json.dump(out, open(os.path.join(a.root, "cost.json"), "w"), indent=1)
    print("wrote", os.path.join(a.root, "cost.json"))


if __name__ == "__main__":
    main()

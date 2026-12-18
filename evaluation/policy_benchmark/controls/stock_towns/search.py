"""Step 1: enumerate every junction x approach arm of the stock towns, transplant each easy scenario there
(transplant.py), and keep the best placements per scenario in matches.json (resumable). Ranking: lane-feature
agreement first, then equal junction arm count, then path shape, then path length.
    python search.py [scenario names]"""
import json, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_common import *
import transplant as TP

def main(only=None):
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "matches.json")
    res = json.load(open(p)) if os.path.exists(p) else {}
    for name, ep in EASY:
        if only and name not in only: continue
        if name in res: print("skip", name); continue
        gm = gen_map(ep)
        cands = []
        for town in TOWNS:
            sm = stock_map(town)
            for J in TP._junctions(sm):
                arms = TP.junction_arms(J)
                for ak in arms:
                    try:
                        rep, _ = TP.transplant(ep, town, J.id, ak)
                    except Exception as e:
                        continue
                    if rep.get("score", 0) > 0:
                        cands.append(rep)
            pass
        for r in cands:
            r["shape_dev"] = max((a.get("hdg_dev_max", 0) for a in r["agents"]), default=0)
            r["len_dev"] = round(sum(abs(a.get("len_stock", 0) - a.get("len_gen", 0)) for a in r["agents"]), 1)
        # topology first (feature agreement, junction arm count), then shape, then length
        cands.sort(key=lambda r: (-round(r["score"], 2), abs(r["stock_arms"] - r["gen_arms"]), r["shape_dev"] > 10,
                                  r["shape_dev"], r["len_dev"]))
        res[name] = cands[:30]
        json.dump(res, open(p, "w"), indent=1)
        print(name)
        for r in cands[:8]:
            print("   %-8s J%-5s score=%.3f arms=%d/%d shape_dev_max=%5.1f deg len_dev=%5.1f m dyaw=%s" % (r["town"], r["junction"], r["score"],
                  r["gen_arms"], r["stock_arms"], r["shape_dev"], r["len_dev"], r["dyaw_deg"]))

if __name__ == "__main__":
    main(sys.argv[1:] or None)

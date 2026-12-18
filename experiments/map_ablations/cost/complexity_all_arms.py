#!/usr/bin/env python3
"""Validity alone rewards a trivially simple but well-formed map. This measures what each arm
actually BUILT: roads, junctions, and junctions with >=3 legs, from the same shared summariser.

    python complexity_all_arms.py --root $CARLAGEN4D_OUT/map_ablations/subset30"""
import argparse, json, os, sys, glob, statistics as st
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "baselines", "common"))
from common import paths  # noqa: E402
import validate_xodr as V  # noqa: E402
_ap = argparse.ArgumentParser()
_ap.add_argument("--root", default=os.path.join(paths.OUT, "map_ablations", "subset30"))
HERE = _ap.parse_args().root
PATS = {"ours": "runs/ours/*/map.xodr",
        "ours_matched": "runs/ours_matched/*/map.xodr",
        "high_level_api": "runs/high_level_api/*/map.xodr",
        "open_weight": "runs/open_weight/*/map.xodr",
        "omnitester": "runs/omnitester/*/seed_0/map.xodr",
        "mlscegen": "runs/mlscegen/*/seed_0/scenario.xodr"}
out = {}
for arm, pat in PATS.items():
    rows = {}
    for p in sorted(glob.glob(os.path.join(HERE, pat))):
        pid = os.path.relpath(p, os.path.join(HERE, "runs")).split(os.sep)[1]
        try:
            js = V.junction_summary(p)          # {jid: {n_legs, legs, n_connections}}
            root, _why = V._parse(p)
        except Exception as e:
            rows[pid] = {"error": str(e)[:80]}; continue
        if root is None:
            rows[pid] = {"error": "unparseable"}; continue
        roads = root.findall("road")
        tot = 0.0
        for r in roads:
            try:
                tot += float(r.get("length") or 0)
            except Exception:
                pass
        rows[pid] = {"n_roads": len(roads), "n_junctions": len(js),
                     "n_3plus": sum(1 for v in js.values() if v.get("n_legs", 0) >= 3),
                     "max_legs": max([v.get("n_legs", 0) for v in js.values()] or [0]),
                     "total_len_m": round(tot, 1)}
    out[arm] = rows
json.dump(out, open(os.path.join(HERE, "complexity_all_arms.json"), "w"), indent=1)
print("%-15s %4s %9s %11s %9s %9s %13s" % ("arm", "n", "roads", "junctions", "3+legs", "maxlegs", "total_len_m"))
for arm, rows in out.items():
    v = [r for r in rows.values() if "error" not in r]
    def m(k):
        x = [r[k] for r in v if r.get(k) is not None]
        return st.mean(x) if x else float("nan")
    print("%-15s %4d %9.1f %11.1f %9.1f %9.1f %13.0f" % (
        arm, len(v), m("n_roads"), m("n_junctions"), m("n_3plus"), m("max_legs"), m("total_len_m")))

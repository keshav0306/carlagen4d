#!/usr/bin/env python3
"""Apples-to-apples validity: run the ONE shared checker (baselines/common/validate_xodr.py) on
the map.xodr of every system. Each arm's own notion of "success" differs (our compile loop converging,
OmniTester's evaluator accepting, ML-SceGen's checks), so those are NOT comparable; this is.
Writes <root>/validity_all_arms.json. Re-runnable; no CARLA (carla_loads stays N/A for every
arm alike). Needs esmini (ESMINI_ROOT) for the sampling-based checks.

    python validate_all_arms.py --root $CARLAGEN4D_OUT/map_ablations/subset30"""
import argparse, json, os, sys, glob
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
            r = V.validate(p)
        except Exception as e:
            rows[pid] = {"error": "%s: %s" % (type(e).__name__, e)}
            continue
        checks = r.get("checks", r)
        meas = {k: v for k, v in checks.items()
                if isinstance(v, dict) and v.get("pass") is not None}
        rows[pid] = {"all_pass": all(v["pass"] for v in meas.values()),
                     "failed": sorted(k for k, v in meas.items() if not v["pass"]),
                     "n_measurable": len(meas)}
    out[arm] = rows
    n = len(rows)
    ok = sum(1 for v in rows.values() if v.get("all_pass"))
    err = sum(1 for v in rows.values() if "error" in v)
    print("%-15s maps=%2d  pass-all=%2d  validator-error=%d" % (arm, n, ok, err))
    from collections import Counter
    c = Counter(f for v in rows.values() for f in v.get("failed", []))
    if c:
        print("            failures:", dict(c))
json.dump(out, open(os.path.join(HERE, "validity_all_arms.json"), "w"), indent=1)

#!/usr/bin/env python3
"""Run all six metric groups over every manifest row and merge their partials into
`<MAP_EVAL_QUANT_OUT>/results.json` (default `$CARLAGEN4D_OUT/map_eval/quant/results.json`).

Each mN_*.py script is independently rerunnable (python mN_foo.py) and writes
`partials/mN_foo.json`; this script drives them in sequence and merges.

    python run_all.py
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib  # noqa: E402

PY = sys.executable
SCRIPTS = ["m1_success.py", "m2_structural.py", "m3_fidelity.py", "m4_diversity.py",
           "m5_extent.py", "m6_tierB.py"]


def main():
    t0 = time.time()
    for s in SCRIPTS:
        print(f"\n=== running {s} ===", flush=True)
        t1 = time.time()
        subprocess.run([PY, os.path.join(HERE, s)], check=True, cwd=HERE)
        print(f"=== {s} done in {time.time()-t1:.1f}s ===", flush=True)

    merged = {}
    for s in SCRIPTS:
        key = s.replace(".py", "")
        with open(os.path.join(lib.PARTIALS, key + ".json")) as f:
            merged[key] = json.load(f)

    out = os.path.join(lib.QUANT_OUT, "results.json")
    with open(out, "w") as f:
        json.dump(merged, f, indent=1, default=str)
    print(f"\nWrote {out}")
    print(f"Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

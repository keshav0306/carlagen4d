#!/usr/bin/env python3
"""Map-only render (no agents, no burned-in annotation) of LCTGen and ML-SceGen outputs, so the
VLM judge sees road geometry only for every method.

Both pipelines write a scene.json whose "agents" field is populated, and LCTGen's also carries
a free-text "annotation" (requested vs retrieved descriptor); baselines/common/render_common.py
draws both by default. This script re-renders each <maps_root>/<Method>/<set>/<id>/[seed_0/]
scene.json with agents and annotation suppressed and writes render.png/.pdf next to it, which
build_manifest.py then picks up. Ours (map.png) and OmniTester (bev.png) are road-only already;
ScenarioControl map-only renders are produced by baselines/scenariocontrol/scene_tools.py.

    python render_maponly.py --method LCTGen ML-SceGen [--sets base ordinary novel complex]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompt_set as PS  # noqa: E402

sys.path.insert(0, os.path.join(PS.paths.REPO, "baselines", "common"))
import render_common as rc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", nargs="+", default=["LCTGen", "ML-SceGen"])
    ap.add_argument("--sets", nargs="+", default=PS.SETS)
    ap.add_argument("--maps-root", default=PS.MAPS_ROOT)
    a = ap.parse_args()
    for method in a.method:
        n_ok, missing = 0, []
        for p in PS.load_prompts():
            if p["set"] not in a.sets:
                continue
            d = os.path.join(a.maps_root, method, p["set"], p["id"])
            sj = next((x for x in (os.path.join(d, "scene.json"), os.path.join(d, "seed_0", "scene.json"))
                       if os.path.isfile(x)), None)
            if not sj:
                missing.append(p["id"])
                continue
            try:
                rc.render_scene(json.load(open(sj)), os.path.join(os.path.dirname(sj), "render"),
                                title=p["id"], show_agents=False, show_annotation=False)
                n_ok += 1
            except Exception as e:
                missing.append(f"{p['id']} ({type(e).__name__}: {e})")
        print(f"[{method}] map-only renders: {n_ok} ok, {len(missing)} missing/failed")
        if missing:
            print("  missing/failed:", missing)


if __name__ == "__main__":
    main()

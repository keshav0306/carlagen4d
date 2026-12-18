#!/usr/bin/env python3
"""Judge manifest + style-matched renders so the map VLM judge (evaluation/vlm_judge/judge.py)
can score every system on the 30-prompt subset. No new metrics: the judge's axes
(prompt_adherence, topology_correctness, geometric_plausibility, image_file_consistency,
elevation_correctness) are used as-is.

Every system is rendered with the SAME renderer (baselines/common/render_common.py via
xodr_to_scene), so a render-style difference cannot favour any system. A prompt with no map
gets a row with status "missing"; the judge then sees no artifact and scores it accordingly.

    python build_judge_manifest.py --root $CARLAGEN4D_OUT/map_ablations/subset30
    python ../../evaluation/vlm_judge/judge.py --manifest <root>/judge_manifest.json --all \
        --methods "Ours" "Ours, matched budget" "High-level road API" "Ours, open-weight" \
                  "OmniTester" "ML-SceGen" --out <root>/judge_results.json
"""
import argparse, json, os, sys
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "baselines", "common"))
from common import paths  # noqa: E402

ARMS = {                       # judge method label -> xodr path pattern under <root>/runs
    "Ours":                 "ours/%s/map.xodr",
    "Ours, matched budget": "ours_matched/%s/map.xodr",
    "High-level road API":  "high_level_api/%s/map.xodr",
    "Ours, open-weight":    "open_weight/%s/map.xodr",
    "OmniTester":           "omnitester/%s/seed_0/map.xodr",
    "ML-SceGen":            "mlscegen/%s/seed_0/scenario.xodr",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(paths.OUT, "map_ablations", "subset30"))
    ap.add_argument("--subset", default=os.path.join(paths.PROMPTS, "subset30.json"))
    a = ap.parse_args()
    from xodr_to_scene import xodr_to_scene
    import render_common as RC
    render = os.path.join(a.root, "judge_renders")
    os.makedirs(render, exist_ok=True)
    rows, missing = [], 0
    for item in json.load(open(a.subset)):
        pid, scope = item["id"], item.get("set", item.get("scope"))
        for method, pat in ARMS.items():
            p = os.path.join(a.root, "runs", pat % pid)
            ok = os.path.isfile(p)
            png = None
            if ok:
                tag = method.replace(",", "").replace(" ", "_")
                base = os.path.join(render, "%s__%s" % (pid, tag))
                png = base + ".png"
                if not os.path.isfile(png):
                    try:
                        scene = xodr_to_scene(p, 1.0, base + ".esmini.log")
                        RC.render_scene(scene, base, title=None, show_agents=False)
                    except Exception as e:
                        print("  render failed %s %s: %s" % (pid, method, str(e)[:70]))
                        png = None
                if png and not os.path.isfile(png):
                    png = None
            else:
                missing += 1
            rows.append({"method": method, "prompt_set": scope, "prompt_id": pid,
                         "status": "ok" if ok else "missing",
                         "reason": None if ok else "no map.xodr produced",
                         "native_path": p if ok else None,
                         "lane_graph_path": None, "render_png": png, "render_pdf": None})
    json.dump({"rows": rows}, open(os.path.join(a.root, "judge_manifest.json"), "w"), indent=1)
    have = sum(1 for r in rows if r["status"] == "ok")
    pngs = sum(1 for r in rows if r["render_png"])
    print("rows=%d  with map=%d  with render=%d  missing=%d" % (len(rows), have, pngs, missing))


if __name__ == "__main__":
    main()

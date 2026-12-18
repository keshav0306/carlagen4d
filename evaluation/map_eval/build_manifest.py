#!/usr/bin/env python3
"""Build the map-evaluation manifest: one row per (method, prompt_set, prompt_id) over the
250 prompts of `prompts/map_eval_250.jsonl` and the five methods.

Expected input layout (see prompt_set.py; root = $MAP_EVAL_MAPS, default
$CARLAGEN4D_OUT/map_eval/maps):

    <root>/<Method>/<set>/<id>/            (a `seed_0/` subdirectory is also accepted)
        Ours             map.xodr          map_result.json or result.json   map.png
        ScenarioControl  lane_graph.json   (also <id>__seed0.json)           render.png
        LCTGen           scene.json        ERROR.txt                         render.png
        ML-SceGen        scenario.xodr     ERROR.txt                         render.png | scene.png
        OmniTester       map.xodr          ERROR.txt                         bev.png | render.png

Ours is produced by `carlagen4d/layout_agent.py` (one run per prompt, out dir = the prompt
dir). Baselines are produced by the runners in `baselines/<name>/`; copy or symlink their
per-prompt output dirs into this tree. Map-only renders for the judge can be produced with
`baselines/common/render_common.py` (see README).

For every row this script:
  1. resolves the native artifact and decides status: "ok" (artifact exists and its lane
     graph extracts), "failed" (attempted, no usable artifact) or "not_attempted";
  2. for Ours, trusts a run record (map_result.json `ok` / result.json `finished`, `errors`)
     only when it is at least as new as map.xodr, so a stale record from an earlier attempt
     at the same id cannot overrule a fresh successful map;
  3. extracts the common lane graph (quant/graph_extract.py) into a cache dir;
  4. locates the render used by the VLM judge.

Needs the CARLA Python API for .xodr parsing (client side only, no server).

    python build_manifest.py [--maps-root DIR] [--out manifest.json]
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompt_set as PS  # noqa: E402

PS.paths.add_src_to_path()
sys.path.insert(0, os.path.join(HERE, "quant"))

SPEC = {
    # method: (native candidates, kind, error markers, render candidates)
    "Ours": (["map.xodr"], "xodr", [], ["map.png", "render.png"]),
    "ScenarioControl": (["lane_graph.json", "{id}__seed0.json"], "sc_json", ["ERROR.txt"],
                        ["render.png", "{id}__seed0.png"]),
    "LCTGen": (["scene.json"], "lctgen_json", ["ERROR.txt"], ["render.png"]),
    "ML-SceGen": (["scenario.xodr"], "xodr", ["ERROR.txt"], ["render.png", "scene.png"]),
    "OmniTester": (["map.xodr"], "xodr", ["ERROR.txt"], ["render.png", "bev.png"]),
}


def exists(p):
    return bool(p) and os.path.isfile(p) and os.path.getsize(p) > 0


def _find(d, names, pid):
    for sub in ("", "seed_0"):
        for n in names:
            p = os.path.join(d, sub, n.format(id=pid))
            if exists(p):
                return p
    return None


def build_row(root, method, pset, pid, cache_root):
    import graph_extract
    natives, kind, errs, renders = SPEC[method]
    d = os.path.join(root, method, pset, pid)
    row = {"method": method, "prompt_set": pset, "prompt_id": pid, "status": None,
           "reason": None, "native_path": None, "lane_graph_path": None,
           "render_png": None, "render_pdf": None}
    if not os.path.isdir(d):
        row.update(status="not_attempted", reason="no output directory")
        return row
    art = _find(d, natives, pid)
    if not art:
        row["status"] = "failed"
        err = _find(d, errs, pid)
        row["reason"] = ("ERROR.txt: " + open(err).read().strip()[:300]) if err else \
            "no output artifact, no error marker found"
        if method == "Ours":
            mr = _find(d, ["map_result.json"], pid)
            if mr:
                try:
                    r = json.load(open(mr))
                    row["reason"] = f"map_result.json ok={r.get('ok')}: {str(r.get('error', ''))[:300]}"
                except Exception:
                    pass
        return row
    row["native_path"] = art

    if method == "Ours":
        t_art = os.path.getmtime(art)
        mr = os.path.join(os.path.dirname(art), "map_result.json")
        rj = os.path.join(os.path.dirname(art), "result.json")
        if os.path.isfile(mr) and os.path.getmtime(mr) >= t_art - 1.0:
            try:
                r = json.load(open(mr))
                if r.get("ok") is False:
                    row.update(status="failed",
                               reason=f"map_result.json ok=false: {str(r.get('error', ''))[:300]}")
                    return row
            except Exception:
                pass
        elif os.path.isfile(rj) and os.path.getmtime(rj) >= t_art - 1.0:
            try:
                r = json.load(open(rj))
                errs_ = r.get("errors")
                n_err = errs_ if isinstance(errs_, int) else (len(errs_) if isinstance(errs_, list) else 0)
                if r.get("finished") is False or n_err > 0:
                    row.update(status="failed",
                               reason=f"result.json finished={r.get('finished')} errors={errs_}")
                    return row
            except Exception:
                pass

    if kind == "sc_json":
        lg = art
    else:
        lg = os.path.join(cache_root, method.lower().replace("-", "_"), pset, f"{pid}.json")
        if exists(lg):
            g = json.load(open(lg))
        else:
            try:
                g = graph_extract._lctgen_extract(art) if kind == "lctgen_json" \
                    else graph_extract._xodr_extract(art)
            except Exception as e:
                g = {"ok": False, "reason": f"parse exception: {type(e).__name__}: {e}"}
            os.makedirs(os.path.dirname(lg), exist_ok=True)
            json.dump(g, open(lg, "w"), indent=1, default=float)
        if kind == "xodr" and not g.get("ok"):
            row.update(status="failed", reason=f"lane-graph extraction failed: {g.get('reason')}")
            return row
    row["lane_graph_path"] = lg
    row["render_png"] = _find(d, renders, pid)
    pdf = _find(d, [r.replace(".png", ".pdf") for r in renders], pid)
    row["render_pdf"] = pdf
    row["status"] = "ok"
    if not row["render_png"]:
        row["reason"] = "artifact and lane graph present, no render found"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps-root", default=PS.MAPS_ROOT)
    ap.add_argument("--out", default=PS.MANIFEST)
    ap.add_argument("--methods", nargs="+", default=PS.METHODS)
    a = ap.parse_args()

    rows = []
    for method in a.methods:
        for p in PS.load_prompts():
            rows.append(build_row(a.maps_root, method, p["set"], p["id"], PS.LANE_GRAPH_CACHE))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1, default=float)
    with open(os.path.splitext(a.out)[0] + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {a.out}")
    for method in a.methods:
        for pset in PS.SETS:
            c = Counter(r["status"] for r in rows if r["method"] == method and r["prompt_set"] == pset)
            print(f"  {method:16s} {pset:9s} " + " ".join(f"{k}={v}" for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()

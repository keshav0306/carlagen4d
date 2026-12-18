#!/usr/bin/env python3
"""
verify_background_agent.py — Stage 3 (background agent) verification + aerial video.

Runs the REAL background stage of the pipeline (``pipeline._run_background_online``
→ ``bg_asset_carla.run_subblock_pipeline`` → one ``DesignerAgent`` per free loop)
on several stock CARLA towns with different road topologies, then checks the
generated layouts geometrically and renders an aerial fly-over video of each one
through the pipeline's own Blender batch-render + depth-composite path.

Nothing in ``src/`` is modified. The only instrumentation is a timing wrapper
around ``bg_asset_carla._plan_single_loop`` (installed at runtime) that records
when each loop's designer started/finished, so the report can state whether the
per-loop agents ran in parallel or sequentially.

Two sub-commands
----------------
  run     (launcher, default) — one worker per town, all towns in PARALLEL, each
          on its own CARLA 0.9.15 server (own RPC port + GPU). Starts servers that
          are not already up, stops the ones it started, then writes
          summary.json / SUMMARY.md and a 2x2 grid video.
  worker  — one town: load map → background stage → checks → BEV plot → video.

Per-town outputs (<out>/<Town>/):
  background/                 the stage's own output (loop_XX/final_scene.json …)
  gen_record.json             loops, asset placements, ground polys, loop timeline
  verification_report.json    every check, per loop and per asset
  bev_layout.png              2-D top-down map: roads, loops, footprints, violations
  aerial_topdown.png          rendered top-down still (CARLA + Blender composite)
  aerial_<Town>.mp4           rendered aerial fly-over (top-down → high orbit → low orbit)
  worker.log, generation_trace.jsonl

Usage (from the repository root)
------------------------
  PY=python   # a Python 3.8 env with the CARLA 0.9.15 client
  $PY verification/verify_background_agent.py run                     # 4 towns
  $PY verification/verify_background_agent.py run --render-only       # reuse LLM output
  $PY verification/verify_background_agent.py run --towns Town02 --gpus 5

Environment: LLM_BACKEND (default anthropic), ANTHROPIC_MODEL (default
claude-sonnet-5, the paper setting), BLENDER_BIN, CARLA_ROOT.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue as Q
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # carla4dgen/
SRC = os.path.join(ROOT, "carlagen4d")

DEFAULT_CARLA_ROOT = os.path.expanduser("~/carla")
DEFAULT_BLENDER = os.environ.get("BLENDER_BIN", "blender")

# Four light stock towns with deliberately different topologies, each with a
# background brief that suits it (so we can also eyeball prompt adherence).
TOWNS: Dict[str, Dict[str, str]] = {
    "Town01": {
        "topology": "2-lane grid of T-junctions, rectangular blocks",
        "prompt": ("a quiet suburban residential neighbourhood: detached family "
                   "houses along the street edges of every block, with street "
                   "trees filling the gaps"),
    },
    "Town02": {
        "topology": "compact small grid, short blocks",
        "prompt": ("a small-town main-street area mixing shops, small commercial "
                   "buildings and houses packed densely along the block edges"),
    },
    "Town07": {
        "topology": "rural, winding roads, irregular non-convex blocks",
        "prompt": ("open countryside: scattered farmhouses and warehouses with "
                   "dense clusters of trees, bushes and grass fields"),
    },
    "Town10HD": {
        "topology": "dense downtown, multi-lane avenues, irregular blocks",
        "prompt": ("a dense downtown business district: tall commercial and office "
                   "buildings packed wall-to-wall along the street-facing edges, "
                   "a few street trees"),
    },
}

CATEGORY_COLORS = {
    "building": "#c0504d", "residential": "#d98c5f", "commercial": "#4f81bd",
    "industrial": "#8064a2", "tree": "#2e7d32", "vegetation": "#43a047",
    "bush": "#66bb6a", "grass": "#9ccc65", "furniture": "#795548",
}


# ═════════════════════════════════════════════════════════════════════════════
# Launcher
# ═════════════════════════════════════════════════════════════════════════════
def _carla_alive(port: int, py: str) -> bool:
    code = ("import carla;c=carla.Client('127.0.0.1',%d);c.set_timeout(10);"
            "c.get_world()" % port)
    try:
        return subprocess.run([py, "-c", code], timeout=20,
                              capture_output=True).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _start_carla(port: int, gpu: int, carla_root: str, log_path: str):
    cmd = ["./CarlaUE4.sh", "-RenderOffScreen", "-vulkan", "-nosound",
           f"-carla-rpc-port={port}", "-quality-level=Low",
           f"-graphicsadapter={gpu}"]
    log = open(log_path, "w")
    return subprocess.Popen(cmd, cwd=carla_root, stdout=log, stderr=log,
                            stdin=subprocess.DEVNULL, start_new_session=True)


def cmd_run(args) -> int:
    py = sys.executable
    towns = args.towns
    gpus = (args.gpus * len(towns))[:len(towns)]
    out_root = os.path.abspath(args.out)
    os.makedirs(out_root, exist_ok=True)

    started = []
    procs = []
    try:
        # ── CARLA servers: one per town, reuse if already listening ──────────
        ports = []
        for i, town in enumerate(towns):
            port = args.base_port + 10 * i
            ports.append(port)
            if _carla_alive(port, py):
                print(f"[run] {town}: reusing CARLA already on :{port}")
                continue
            print(f"[run] {town}: starting CARLA on :{port} (GPU {gpus[i]})")
            started.append(_start_carla(port, gpus[i], args.carla_root,
                                        os.path.join(out_root, f"carla_{port}.log")))
        for town, port in zip(towns, ports):
            for _ in range(60):
                if _carla_alive(port, py):
                    break
                time.sleep(5)
            else:
                raise RuntimeError(f"CARLA on :{port} never came up for {town}")

        # ── workers: all towns in parallel ───────────────────────────────────
        t0 = time.time()
        for town, port, gpu in zip(towns, ports, gpus):
            tdir = os.path.join(out_root, town)
            os.makedirs(tdir, exist_ok=True)
            env = dict(os.environ)
            env.setdefault("LLM_BACKEND", "anthropic")
            env.setdefault("ANTHROPIC_MODEL", "claude-sonnet-5")
            env.setdefault("BLENDER_BIN", DEFAULT_BLENDER)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)       # Blender Cycles → one GPU
            env["LLM_TRACE_PATH"] = os.path.join(tdir, "generation_trace.jsonl")
            env["PYTHONUNBUFFERED"] = "1"
            env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
            cmd = [py, os.path.abspath(__file__), "worker", "--town", town,
                   "--port", str(port), "--out", tdir,
                   "--carla-root", args.carla_root,
                   "--orbit-frames", str(args.orbit_frames),
                   "--samples", str(args.samples),
                   "--width", str(args.width), "--height", str(args.height)]
            if args.render_only:
                cmd.append("--render-only")
            if args.skip_render:
                cmd.append("--skip-render")
            log = open(os.path.join(tdir, "worker.log"), "a")
            print(f"[run] {town}: worker → {tdir}/worker.log")
            procs.append((town, subprocess.Popen(cmd, cwd=ROOT, env=env,
                                                 stdout=log, stderr=log)))

        rcs = {}
        for town, p in procs:
            rcs[town] = p.wait()
            print(f"[run] {town}: worker exit={rcs[town]} "
                  f"({(time.time() - t0) / 60:.1f} min elapsed)")
    finally:
        for p in started:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                pass

    _write_summary(out_root, towns, rcs)
    if not args.skip_render:
        _grid_video(out_root, towns)
    return 0 if all(rc == 0 for rc in rcs.values()) else 1


def _write_summary(out_root: str, towns: List[str], rcs: Dict[str, int]) -> None:
    rows, summary = [], {}
    for town in towns:
        rp = os.path.join(out_root, town, "verification_report.json")
        rep = json.load(open(rp)) if os.path.isfile(rp) else {"status": "NO_REPORT"}
        rep["worker_exit"] = rcs.get(town)
        summary[town] = rep
        g = rep.get("totals", {})
        rows.append(
            f"| {town} | {rep.get('status')} | {g.get('loops_detected', '-')} / "
            f"{g.get('loops_buildable', '-')} | {g.get('designer_assets', '-')} | "
            f"{g.get('empty_loops', '-')} | {g.get('assets_center_on_road', '-')} | "
            f"{g.get('assets_footprint_on_road', '-')} | {g.get('assets_outside_loop', '-')} | "
            f"{g.get('asset_asset_overlaps', '-')} / {g.get('cross_loop_asset_overlaps', '-')} | "
            f"{rep.get('parallelism', {}).get('max_concurrent_loops', '-')} | "
            f"{rep.get('video', '-')} |")
    json.dump(summary, open(os.path.join(out_root, "summary.json"), "w"), indent=2)
    md = ["# Background-agent verification", "",
          "| town | status | loops det/build | assets | empty loops | centre on road "
          "| footprint on road | outside loop | overlaps (in-loop / cross-loop) | max concurrent loops | video |",
          "|---|---|---|---|---|---|---|---|---|---|---|", *rows, ""]
    open(os.path.join(out_root, "SUMMARY.md"), "w").write("\n".join(md))
    print("\n".join(md))


def _grid_video(out_root: str, towns: List[str]) -> None:
    vids = [os.path.join(out_root, t, f"aerial_{t}.mp4") for t in towns]
    vids = [v for v in vids if os.path.isfile(v)]
    if len(vids) != 4:
        return
    out = os.path.join(out_root, "aerial_grid_2x2.mp4")
    inputs = sum((["-i", v] for v in vids), [])
    filt = ("[0:v]scale=960:540[a];[1:v]scale=960:540[b];[2:v]scale=960:540[c];"
            "[3:v]scale=960:540[d];[a][b][c][d]xstack=inputs=4:"
            "layout=0_0|w0_0|0_h0|w0_h0:shortest=1[v]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs,
                    "-filter_complex", filt, "-map", "[v]", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", out])
    print(f"[run] grid video → {out}")


# ═════════════════════════════════════════════════════════════════════════════
# Worker
# ═════════════════════════════════════════════════════════════════════════════
def cmd_worker(args) -> int:
    sys.path.insert(0, SRC)
    sys.path.insert(0, ROOT)                      # composite.py lives at ROOT
    import carla  # noqa: F401
    from carla_manager import CARLAManager, CARLAConfig
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    town = args.town
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    # run_subblock_pipeline drops debug_scene_state_loop*.png into the CWD; give
    # each worker its own CWD so parallel towns cannot overwrite each other.
    os.chdir(out)
    xodr = args.xodr or os.path.join(args.carla_root, "CarlaUE4/Content/Carla/Maps/OpenDrive",
                                     f"{town}.xodr")
    prompt = args.prompt or TOWNS.get(town, {}).get("prompt", "a mixed city block")
    rec_path = os.path.join(out, "gen_record.json")
    print(f"[worker:{town}] xodr={xodr}\n[worker:{town}] prompt={prompt!r}")

    mgr = CARLAManager(CARLAConfig(host="127.0.0.1", port=args.port, timeout=600))
    if not mgr.connect(town_name=None):
        raise RuntimeError(f"cannot connect to CARLA :{args.port}")
    try:
        _load_map_exclusive(mgr, xodr, args.carla_root)
        cmap = mgr.world.get_map()

        if args.render_only and os.path.isfile(rec_path):
            print(f"[worker:{town}] --render-only: reusing {rec_path}")
            rec = json.load(open(rec_path))
            mgr.glb_assets = rec["glb_assets"]
            from bg_scene_dressing import set_render_weather, carla_sun_params, rebuild_ground_polygons
            # rebuild the ground from the planned loop boundaries with the current rules (paved
            # lanes cut out, junctions covered, grass just under the road surface)
            n0 = len(rec["ground_polygons"])
            if rec.get("timeline") and all("loop_world" in t for t in rec["timeline"]):
                rec["ground_polygons"] = rebuild_ground_polygons(rec["timeline"], cmap)
            print(f"[worker:{town}] ground rebuilt: {n0} -> {len(rec['ground_polygons'])} polygon(s)")
            mgr.ground_polygons = rec["ground_polygons"]
            json.dump(rec, open(rec_path, "w"), indent=2, default=str)   # keep the record in step with the render
            set_render_weather(mgr.world)
            mgr.sun_params = carla_sun_params(mgr.world)
        else:
            rec = _generate(mgr, GlobalRoutePlanner, town, prompt, out)
            json.dump(rec, open(rec_path, "w"), indent=2, default=str)

        report = _verify(rec, cmap, town, out)
        report["map_check"] = _map_matches(mgr, xodr)
        if not report["map_check"]:
            report["status"] = "FAIL"
            report["fails"].append("server map no longer matches the requested xodr")
        _plot_bev(rec, report, cmap, town, os.path.join(out, "bev_layout.png"))

        prev_video = os.path.join(out, f"aerial_{town}.mp4")
        if args.skip_render and os.path.isfile(prev_video):
            report["video"] = prev_video
            report["topdown_png"] = os.path.join(out, "aerial_topdown.png")
        if not args.skip_render and rec.get("glb_assets"):
            video = _render_aerial(mgr, rec, cmap, town, out, args)
            report["video"] = video
            report["topdown_png"] = os.path.join(out, "aerial_topdown.png")
        json.dump(report, open(os.path.join(out, "verification_report.json"), "w"),
                  indent=2, default=str)
        print(f"[worker:{town}] STATUS={report['status']}  "
              f"report → {out}/verification_report.json")
        return 0 if report["status"] != "FAIL" else 3
    finally:
        # Never leave the server in synchronous mode with nobody ticking it.
        try:
            s = mgr.world.get_settings()
            s.synchronous_mode, s.fixed_delta_seconds = False, None
            mgr.world.apply_settings(s)
        except Exception:
            pass
        mgr.cleanup()


# ── map loading: serialised across servers that share one CARLA install ─────
def _map_matches(mgr, xodr: str) -> bool:
    return mgr.world.get_map().to_opendrive() == open(xodr).read()


def _load_map_exclusive(mgr, xodr: str, carla_root: str) -> None:
    """generate_opendrive_world makes the SERVER write the map to the shared file
    <carla_root>/CarlaUE4/Content/Carla/Maps/OpenDrive/OpenDriveMap.xodr and
    load it from there, so servers started from the same install race on that
    file and can all end up with whichever map was written last. Hold an
    exclusive lock across generation, then confirm the server really has our map."""
    import fcntl
    if _map_matches(mgr, xodr):        # already loaded (e.g. by the web UI): keep it
        # ...but give the manager the same state a load would (spawning needs its
        # route planner; stepping needs sync mode)
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        mgr.blueprint_library = mgr.world.get_blueprint_library()
        mgr._setup_sync_mode()
        mgr.global_route_planner = GlobalRoutePlanner(mgr.world.get_map(), sampling_resolution=2.0)
        mgr.set_center()
        print(f"[worker] map already loaded: {os.path.basename(xodr)}")
        return
    with open(os.path.join(carla_root, ".opendrive_generate.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        # Cap how long a single load may hold the machine-wide lock: a map that
        # wedges the server (raw generated maps do) would otherwise block every
        # other CARLA user of this install — including the web UI — for the full
        # client timeout. Healthy maps load in seconds.
        prev_timeout = getattr(mgr.config, "timeout", 600)
        try:
            mgr.client.set_timeout(float(os.environ.get("OPENDRIVE_LOAD_TIMEOUT", "120")))
        except Exception:
            pass
        try:
            if not mgr.load_opendrive_map(xodr):
                raise RuntimeError(f"CARLA failed to load {xodr}")
            for _ in range(5):
                mgr.tick()
        finally:
            try:
                mgr.client.set_timeout(float(prev_timeout))
            except Exception:
                pass
            fcntl.flock(lk, fcntl.LOCK_UN)
    if not _map_matches(mgr, xodr):
        raise RuntimeError(f"server map != {xodr} (OpenDriveMap.xodr race?)")
    print(f"[worker] map verified: server holds {os.path.basename(xodr)}")


# ── generation: the real stage-3 entry point, with a per-loop timer ──────────
def _generate(mgr, GlobalRoutePlanner, town: str, prompt: str, out: str) -> Dict:
    import bg_asset_carla as B
    import pipeline

    grp = GlobalRoutePlanner(mgr.world.get_map(), sampling_resolution=2.0)
    raw_loops = grp.find_free_loops()          # exactly what the pipeline passes
    print(f"[worker:{town}] free loops detected: {len(raw_loops)}")

    timeline: List[Dict] = []
    orig = B._plan_single_loop

    def timed_plan_single_loop(**kw):
        t0 = time.time()
        print(f"[timer:{town}] loop {kw['loop_index']} START")
        res = orig(**kw)
        t1 = time.time()
        _normalised, min_x, min_y = B._normalise_loop_for_planner(kw["loop"])
        timeline.append({
            "loop_index": kw["loop_index"], "start": t0, "end": t1,
            "seconds": round(t1 - t0, 1), "thread": threading.get_ident(),
            "loop_world": [list(p) for p in kw["loop"]],
            "min_x": min_x, "min_y": min_y, "n_assets": len(res[2].assets),
            "n_carla_actors": len(res[1]),
        })
        print(f"[timer:{town}] loop {kw['loop_index']} END  {t1 - t0:.0f}s "
              f"assets={len(res[2].assets)}")
        return res

    B._plan_single_loop = timed_plan_single_loop
    t0 = time.time()
    try:
        bg = pipeline._run_background_online(mgr, grp, prompt, out)
    finally:
        B._plan_single_loop = orig
    print(f"[worker:{town}] background stage → {bg}")

    # In parallel mode _plan_single_loop only does the CARLA post-step; the
    # real per-loop designer timings come from the pipeline's own summary.
    sp = os.path.join(out, "background", "pipeline_summary.json")
    summ = json.load(open(sp)) if os.path.isfile(sp) else {}
    design_t = {d["loop_index"]: d for d in summ.get("loop_design_timings", [])}
    for row in timeline:
        d = design_t.get(row["loop_index"])
        if d:
            row.update(start=d["start"], end=d["end"], seconds=d["seconds"], pid=d["pid"])
        else:
            row["pid"] = os.getpid()

    return {
        "town": town, "prompt": prompt, "topology": TOWNS.get(town, {}).get("topology"),
        "model": os.environ.get("ANTHROPIC_MODEL"), "llm_backend": os.environ.get("LLM_BACKEND"),
        "stage_result": bg, "stage_seconds": round(time.time() - t0, 1),
        "loop_workers": summ.get("loop_workers", 1),
        "raw_loops": [[list(p) for p in lp] for lp in raw_loops],
        "timeline": sorted(timeline, key=lambda r: r["loop_index"]),
        "glb_assets": getattr(mgr, "glb_assets", None) or [],
        "ground_polygons": getattr(mgr, "ground_polygons", None) or [],
        "sun_params": getattr(mgr, "sun_params", None) or {},
    }


# ── verification ─────────────────────────────────────────────────────────────
def _max_concurrency(timeline: List[Dict]) -> int:
    ev = sorted([(r["start"], 1) for r in timeline] + [(r["end"], -1) for r in timeline],
                key=lambda e: (e[0], e[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def _verify(rec: Dict, cmap, town: str, out: str) -> Dict:
    import carla
    from shapely.geometry import Point, Polygon
    from bg_scene_dressing import build_road_polygon
    from bg_asset_carla import resolve_glb_path
    from scene_state import SceneState, load_asset_catalogue

    catalogue = load_asset_catalogue()
    # Driving-lane corridor with NO curb margin: overlap with this is an asset
    # physically standing on a lane.
    road = build_road_polygon(cmap, curb_margin=0.0)
    bg_dir = os.path.join(out, "background")
    stage_ok = (rec.get("stage_result") or {}).get("status") == "ok"

    loops, all_violations = [], []
    tot = dict(loops_detected=len(rec["raw_loops"]), loops_buildable=len(rec["timeline"]),
               designer_assets=0, empty_loops=0, assets_center_on_road=0,
               assets_footprint_on_road=0, assets_outside_loop=0,
               assets_footprint_outside_loop=0, asset_asset_overlaps=0,
               missing_glb=0)
    for t in rec["timeline"]:
        i = t["loop_index"]
        sp = os.path.join(bg_dir, f"loop_{i:02d}", "final_scene.json")
        if not os.path.isfile(sp):
            loops.append({"loop_index": i, "error": "final_scene.json missing"})
            tot["empty_loops"] += 1
            continue
        scene = SceneState.from_dict(json.load(open(sp)))
        mx, my = t["min_x"], t["min_y"]
        loop_poly = Polygon([(x + mx, y + my) for x, y in scene.boundary]).buffer(0)
        per_asset, cats = [], {}
        for iid, a in scene.assets.items():
            fp = Polygon([(x + mx, y + my) for x, y in a.corners()]).buffer(0)
            cx, cy = a.x + mx, a.y + my
            wp = cmap.get_waypoint(carla.Location(x=cx, y=cy, z=0.5),
                                   project_to_road=False,
                                   lane_type=carla.LaneType.Driving)
            road_m2 = fp.intersection(road).area if road is not None else 0.0
            inside_frac = fp.intersection(loop_poly).area / fp.area if fp.area else 1.0
            info = catalogue.get(a.asset_id, {})
            glb = info.get("glb_path")
            glb_ok = bool(glb) and os.path.isfile(resolve_glb_path(glb))
            flags = []
            if wp is not None:
                flags.append("center_on_driving_lane")
            if road_m2 > 0.5:
                flags.append(f"footprint_on_road_{road_m2:.1f}m2")
            if not loop_poly.buffer(0.5).contains(Point(cx, cy)):
                flags.append("center_outside_loop")
            elif inside_frac < 0.9:
                flags.append(f"footprint_{100 * (1 - inside_frac):.0f}pct_outside_loop")
            if not glb_ok and not info.get("carla_bp_id"):
                flags.append("no_renderable_model")
            cats[a.category or "?"] = cats.get(a.category or "?", 0) + 1
            row = {"instance_id": iid, "asset_id": a.asset_id, "category": a.category,
                   "world_xy": [round(cx, 2), round(cy, 2)],
                   "footprint_world": [[round(x, 2), round(y, 2)]
                                       for x, y in fp.exterior.coords][:-1],
                   "road_overlap_m2": round(road_m2, 2),
                   "inside_loop_frac": round(inside_frac, 3), "flags": flags}
            per_asset.append(row)
            if flags:
                all_violations.append({"loop_index": i, **row})
        overlaps = scene.check_all_overlaps()
        n = len(scene.assets)
        tot["designer_assets"] += n
        tot["empty_loops"] += int(n == 0)
        tot["assets_center_on_road"] += sum("center_on_driving_lane" in r["flags"] for r in per_asset)
        tot["assets_footprint_on_road"] += sum(any(f.startswith("footprint_on_road") for f in r["flags"]) for r in per_asset)
        tot["assets_outside_loop"] += sum("center_outside_loop" in r["flags"] for r in per_asset)
        tot["assets_footprint_outside_loop"] += sum(any("pct_outside_loop" in f for f in r["flags"]) for r in per_asset)
        tot["missing_glb"] += sum("no_renderable_model" in r["flags"] for r in per_asset)
        tot["asset_asset_overlaps"] += len(overlaps)
        loops.append({"loop_index": i, "n_assets": n, "categories": cats,
                      "area_m2": round(scene.area, 1),
                      "coverage_ratio": round(scene.coverage_ratio(), 3),
                      "designer_seconds": t["seconds"], "overlapping_pairs": overlaps,
                      "assets": per_asset})

    # Cross-loop checks: two detected loops covering the same ground means two
    # designers fill the same space independently (within-loop checks miss it).
    loop_polys = {}
    for t in rec["timeline"]:
        try:
            loop_polys[t["loop_index"]] = Polygon(t["loop_world"]).buffer(0)
        except Exception:
            pass
    loop_overlaps = []
    idx = sorted(loop_polys)
    for a_i, a in enumerate(idx):
        for b in idx[a_i + 1:]:
            inter = loop_polys[a].intersection(loop_polys[b]).area
            if inter > 5.0:
                loop_overlaps.append({"loops": [a, b], "overlap_m2": round(inter, 1),
                                      "frac_of_smaller": round(inter / min(loop_polys[a].area, loop_polys[b].area), 3)})
    fps = [(lr["loop_index"], a["instance_id"], Polygon(a["footprint_world"]).buffer(0))
           for lr in loops for a in lr.get("assets", [])]
    cross_pairs = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            if fps[i][0] != fps[j][0]:
                ar = fps[i][2].intersection(fps[j][2]).area
                if ar > 0.5:
                    cross_pairs.append({"a": f"L{fps[i][0]}:{fps[i][1]}", "b": f"L{fps[j][0]}:{fps[j][1]}",
                                        "overlap_m2": round(ar, 1)})
    tot["overlapping_loop_pairs"] = len(loop_overlaps)
    tot["cross_loop_asset_overlaps"] = len(cross_pairs)

    # Periphery trees + grass ground polygons against the lanes.
    # Designer placements carry an instance_id; periphery trees do not.
    periph = [a for a in rec["glb_assets"] if not a.get("instance_id")]
    periph_on_road = sum(
        1 for a in periph if road is not None and road.contains(
            Point(a["asset_world_location"]["x"], a["asset_world_location"]["y"])))
    ground_on_road_m2 = 0.0
    for gp in rec["ground_polygons"]:
        try:
            poly = Polygon([(p["x"], p["y"]) for p in gp["outer_loop"]],
                           [[(p["x"], p["y"]) for p in h] for h in gp.get("holes", [])]).buffer(0)
            # ground laid under the road surface on purpose (bg_scene_dressing.GROUND_BELOW_ROAD)
            # is hidden by the road in the composite: it only counts when at or above the road
            c = poly.representative_point()
            wp = cmap.get_waypoint(carla.Location(x=c.x, y=c.y, z=0.0), project_to_road=True)
            if wp is not None and float(gp.get("z", 0.0)) < wp.transform.location.z - 0.1:
                continue
            ground_on_road_m2 += poly.intersection(road).area if road is not None else 0.0
        except Exception:
            pass

    par = {"max_concurrent_loops": _max_concurrency(rec["timeline"]),
           "n_loops": len(rec["timeline"]),
           "sum_loop_seconds": round(sum(t["seconds"] for t in rec["timeline"]), 1),
           "stage_wall_seconds": rec.get("stage_seconds"),
           "loop_workers": rec.get("loop_workers", 1),
           "distinct_processes": len({t.get("pid", t["thread"]) for t in rec["timeline"]})}
    if par["stage_wall_seconds"]:
        par["speedup_vs_sequential"] = round(par["sum_loop_seconds"] / par["stage_wall_seconds"], 2)
    par["verdict"] = ("SEQUENTIAL — loops never overlapped in time"
                      if par["max_concurrent_loops"] <= 1 else
                      f"PARALLEL — up to {par['max_concurrent_loops']} loops at once")

    fails, warns = [], []
    if not stage_ok:
        fails.append(f"background stage status={rec.get('stage_result')}")
    if tot["empty_loops"]:
        fails.append(f"{tot['empty_loops']} loop(s) with zero assets")
    if tot["assets_center_on_road"]:
        fails.append(f"{tot['assets_center_on_road']} asset(s) centred on a driving lane")
    if tot["assets_outside_loop"]:
        fails.append(f"{tot['assets_outside_loop']} asset(s) centred outside their loop")
    if cross_pairs:
        fails.append(f"{len(cross_pairs)} asset pair(s) from DIFFERENT loops intersect "
                     f"({len(loop_overlaps)} overlapping loop pair(s))")
    elif loop_overlaps:
        warns.append(f"{len(loop_overlaps)} overlapping loop pair(s)")
    if tot["assets_footprint_on_road"]:
        warns.append(f"{tot['assets_footprint_on_road']} footprint(s) clip a lane by >0.5 m²")
    if tot["assets_footprint_outside_loop"]:
        warns.append(f"{tot['assets_footprint_outside_loop']} footprint(s) >10% outside loop")
    if tot["asset_asset_overlaps"]:
        warns.append(f"{tot['asset_asset_overlaps']} overlapping asset pair(s)")
    if tot["missing_glb"]:
        warns.append(f"{tot['missing_glb']} asset(s) with no renderable model")
    if periph_on_road:
        warns.append(f"{periph_on_road} periphery tree(s) on a lane")
    if ground_on_road_m2 > 5.0:
        warns.append(f"grass ground covers {ground_on_road_m2:.0f} m² of lanes")

    tot.update(periphery_trees=len(periph), periphery_trees_on_road=periph_on_road,
               glb_assets_total=len(rec["glb_assets"]),
               ground_polygons=len(rec["ground_polygons"]),
               ground_on_road_m2=round(ground_on_road_m2, 1))
    return {"town": town, "topology": rec.get("topology"), "prompt": rec.get("prompt"),
            "model": rec.get("model"),
            "status": "FAIL" if fails else ("WARN" if warns else "PASS"),
            "fails": fails, "warnings": warns, "totals": tot, "parallelism": par,
            "loop_overlaps": loop_overlaps, "cross_loop_asset_overlaps": cross_pairs,
            "loops": loops, "violations": all_violations}


# ── 2-D BEV plot ─────────────────────────────────────────────────────────────
def _plot_bev(rec: Dict, report: Dict, cmap, town: str, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly
    from bg_scene_dressing import build_road_polygon

    fig, ax = plt.subplots(figsize=(13, 13), dpi=110)
    ax.set_facecolor("#f4f1ea")
    road = build_road_polygon(cmap, curb_margin=0.0)
    for g in (getattr(road, "geoms", None) or [road]) if road is not None else []:
        ax.add_patch(MPoly(list(g.exterior.coords), closed=True, fc="#9e9e9e", ec="none", zorder=1))
        for h in g.interiors:
            ax.add_patch(MPoly(list(h.coords), closed=True, fc="#f4f1ea", ec="none", zorder=1))
    for gp in rec["ground_polygons"]:
        ax.add_patch(MPoly([(p["x"], p["y"]) for p in gp["outer_loop"]], closed=True,
                           fc="#cfe8c0", ec="none", alpha=0.7, zorder=2))
    for lp in rec["raw_loops"]:
        ax.add_patch(MPoly(lp, closed=True, fill=False, ec="#555", ls=":", lw=0.8, zorder=3))
    for t in rec["timeline"]:
        lp = t["loop_world"]
        ax.add_patch(MPoly(lp, closed=True, fill=False, ec="#1565c0", lw=1.4, zorder=4))
        cx = sum(p[0] for p in lp) / len(lp)
        cy = sum(p[1] for p in lp) / len(lp)
        ax.text(cx, cy, f"L{t['loop_index']}\n{t['n_assets']}", ha="center", va="center",
                fontsize=8, color="#0d47a1", zorder=7,
                bbox=dict(fc="white", ec="none", alpha=0.6, pad=1))
    cross_bad = {x for pr in report.get("cross_loop_asset_overlaps", []) for x in (pr["a"], pr["b"])}
    for lr in report["loops"]:
        for a in lr.get("assets", []):
            bad = (any(not f.startswith("footprint_") or "on_road" in f for f in a["flags"])
                   or f"L{lr['loop_index']}:{a['instance_id']}" in cross_bad)
            col = CATEGORY_COLORS.get(a["category"], "#607d8b")
            ax.add_patch(MPoly(a["footprint_world"], closed=True, fc=col, alpha=0.85,
                               ec="red" if bad else "black", lw=2.0 if bad else 0.3, zorder=5))
    pts = [(a["asset_world_location"]["x"], a["asset_world_location"]["y"])
           for a in rec["glb_assets"] if not a.get("instance_id")]
    if pts:
        ax.scatter(*zip(*pts), s=14, c="#1b5e20", marker="^", zorder=6, label="periphery trees")
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.invert_yaxis()                       # CARLA is left-handed: +y points "down"
    tot = report["totals"]
    ax.set_title(f"{town} — {report['status']}   loops {tot['loops_buildable']}/"
                 f"{tot['loops_detected']}   assets {tot['designer_assets']}   "
                 f"on-road {tot['assets_center_on_road']}/{tot['assets_footprint_on_road']}   "
                 f"overlaps {tot['asset_asset_overlaps']}+{tot.get('cross_loop_asset_overlaps', 0)} cross-loop\n"
                 f"{report['parallelism']['verdict']}", fontsize=11)
    handles = [MPoly([[0, 0]], fc=c, label=k) for k, c in CATEGORY_COLORS.items()]
    ax.legend(handles=handles + ax.get_legend_handles_labels()[0][:1],
              loc="upper right", fontsize=8, framealpha=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[worker:{town}] BEV layout → {path}")


# ── aerial fly-over render (pipeline's own Blender batch + composite) ────────
def _street_poses(cmap, n: int, eye: float = 2.2) -> List[Tuple[str, Any]]:
    """``n`` driver-eye views looking along driving lanes, spread over the map by farthest-point
    sampling, so the renders show what the sides of the roads look like from the street."""
    import carla
    wps = [w for w in cmap.generate_waypoints(6.0) if not w.is_junction]
    if not wps or n <= 0:
        return []
    cx = sum(w.transform.location.x for w in wps) / len(wps)
    cy = sum(w.transform.location.y for w in wps) / len(wps)
    chosen = [min(wps, key=lambda w: (w.transform.location.x - cx) ** 2 + (w.transform.location.y - cy) ** 2)]
    while len(chosen) < min(n, len(wps)):
        chosen.append(max(wps, key=lambda w: min(w.transform.location.distance(c.transform.location) for c in chosen)))
    poses = []
    for i, w in enumerate(chosen):
        t = w.transform
        poses.append((f"p9{i:03d}_street", carla.Transform(
            carla.Location(x=t.location.x, y=t.location.y, z=t.location.z + eye),
            carla.Rotation(pitch=-4.0, yaw=t.rotation.yaw, roll=0.0))))
    return poses


def _aerial_poses(cmap, n_orbit: int) -> Tuple[List[Tuple[str, Any]], float]:
    import carla
    wps = cmap.generate_waypoints(5.0)
    xs = [w.transform.location.x for w in wps]
    ys = [w.transform.location.y for w in wps]
    zs = [w.transform.location.z for w in wps]
    cx, cy, gz = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, sorted(zs)[len(zs) // 2]
    E = max(max(xs) - min(xs), max(ys) - min(ys))
    poses = [("p0000_topdown", carla.Transform(
        carla.Location(x=cx, y=cy, z=gz + 0.95 * E),
        carla.Rotation(pitch=-89.9, yaw=-90.0, roll=0.0)))]
    for k, (slant, pitch, start) in enumerate([(0.85 * E, -58.0, 0.0),
                                               (0.50 * E, -38.0, 180.0)]):
        for j in range(n_orbit):
            az = math.radians(start + 360.0 * j / n_orbit)
            r, h = slant * math.cos(math.radians(-pitch)), slant * math.sin(math.radians(-pitch))
            loc = carla.Location(x=cx - r * math.cos(az), y=cy - r * math.sin(az), z=gz + h)
            yaw = math.degrees(math.atan2(cy - loc.y, cx - loc.x))
            poses.append((f"p{1 + k * n_orbit + j:04d}_orbit{k}",
                          carla.Transform(loc, carla.Rotation(pitch=pitch, yaw=yaw))))
    return poses, E


def _grab_frame(qs, frame: int, tf, timeout: float = 60.0, tick=None):
    """RGB and depth images of the same simulation frame, taken at the requested pose.

    The RGB sensor can deliver a tick later than the depth sensor, so "latest in each queue"
    pairs an RGB plate from the previous pose with the depth of this one (orbit frames were off
    by exactly one pose). Drop everything older than ``frame`` and anything not yet at ``tf``."""
    def at_pose(img):
        t = img.transform
        # location only: near pitch -90 (top-down) CARLA reports an equivalent yaw/roll pair,
        # so comparing angles rejects a correct image forever
        return (abs(t.location.x - tf.location.x) < 0.05 and abs(t.location.y - tf.location.y) < 0.05
                and abs(t.location.z - tf.location.z) < 0.05)
    got, deadline, last_tick = {}, time.time() + timeout, time.time()
    while len(got) < len(qs):
        for k, q in qs.items():
            if k in got:
                continue
            try:
                img = q.get(timeout=0.2)
            except Q.Empty:
                continue
            if img.frame >= frame and at_pose(img):
                got[k] = img
        if tick is not None and len(got) < len(qs) and time.time() - last_tick > 1.0:
            tick()                               # a sensor a tick behind only delivers on the next tick
            last_tick = time.time()
        if time.time() > deadline:
            raise RuntimeError(f"sensor frames for frame {frame} never arrived (got {sorted(got)})")
    return got["rgb"], got["depth"]


def _render_aerial(mgr, rec: Dict, cmap, town: str, out: str, args) -> str:
    import numpy as np
    import cv2
    from composite import composite_dir

    W, H, FOV = args.width, args.height, 90
    render_dir = os.path.join(out, "aerial_render")
    frames_root = os.path.join(render_dir, "_frames")
    if os.path.isdir(render_dir):
        shutil.rmtree(render_dir)
    os.makedirs(frames_root)
    poses, E = _aerial_poses(cmap, args.orbit_frames)
    poses += _street_poses(cmap, getattr(args, "street_views", 0))
    print(f"[worker:{town}] aerial: {len(poses)} poses, map extent {E:.0f} m")

    world = mgr.world
    bpl = world.get_blueprint_library()
    cams = {}
    for kind in ("rgb", "depth"):
        bp = bpl.find(f"sensor.camera.{kind}")
        bp.set_attribute("image_size_x", str(W))
        bp.set_attribute("image_size_y", str(H))
        bp.set_attribute("fov", str(FOV))
        cams[kind] = world.spawn_actor(bp, poses[0][1])
    qs = {k: Q.Queue() for k in cams}
    for k, c in cams.items():
        c.listen(qs[k].put)
    mgr.cameras["front"] = cams["rgb"]           # build_sidecar_json reads intrinsics here
    mgr.cameras["depth"] = cams["depth"]

    # Phase 1 — CARLA plate + metric depth for every pose.
    blender_poses = []
    for name, tf in poses:
        for c in cams.values():
            c.set_transform(tf)
        for _ in range(3):
            mgr.tick()
        rgb, dep = _grab_frame(qs, world.get_snapshot().frame, tf, tick=mgr.tick)
        fd = os.path.join(frames_root, name)
        os.makedirs(fd, exist_ok=True)
        rgb.save_to_disk(os.path.join(fd, "carla_rgb.png"))
        raw = np.frombuffer(dep.raw_data, dtype=np.uint8).reshape((H, W, 4))
        np.save(os.path.join(fd, "carla_depth_m.npy"),
                mgr.depth_to_metric(raw).astype(np.float32))
        pose = mgr.transform_to_dict(rgb.transform)
        pose["name"] = name
        blender_poses.append(pose)
    for c in cams.values():
        c.stop()

    # Phase 2 — build the Blender scene once, render all poses in ONE process.
    import carla
    for a in mgr.glb_assets or []:             # records made before assets carried ground_z
        if a.get("ground_z") is None:
            loc = a["asset_world_location"]
            wp = cmap.get_waypoint(carla.Location(x=loc["x"], y=loc["y"], z=0.0), project_to_road=True)
            a["ground_z"] = wp.transform.location.z if wp else 0.0
    try:
        from road_marks import build_road_marks
        mgr.road_marks = build_road_marks(cmap)
        print(f"[worker:{town}] road marks: " + ", ".join(f"{len(v)} {k}" for k, v in mgr.road_marks.items()))
    except Exception as exc:
        print(f"[worker:{town}] road marks skipped: {exc}")
    sidecar = mgr.build_sidecar_json(render_dir)
    blend = mgr.setup_blender_assets(sidecar, render_dir, render_samples=args.samples)
    poses_json = os.path.join(frames_root, "poses.json")
    json.dump(blender_poses, open(poses_json, "w"))
    t0 = time.time()
    mgr.run_blender_batch(blend, poses_json, frames_root)
    print(f"[worker:{town}] blender batch: {time.time() - t0:.0f}s")

    # Phase 3 — depth composite + label, then encode.
    enc_dir = os.path.join(render_dir, "video_frames")
    os.makedirs(enc_dir)
    label = (f"{town} | {TOWNS.get(town, {}).get('topology', '')} | "
             f"{len(rec['timeline'])} loops, {len(rec['glb_assets'])} GLB assets")
    n = 0
    for bp_ in blender_poses:
        fd = os.path.join(frames_root, bp_["name"])
        comp = composite_dir(fd, epsilon=args.epsilon, save_debug=False, quiet=True)
        img = cv2.imread(comp)
        if bp_["name"].endswith("topdown"):
            cv2.imwrite(os.path.join(out, "aerial_topdown.png"), img)
        if bp_["name"].endswith("street"):
            cv2.imwrite(os.path.join(out, f"street_{bp_['name'][2:5]}.png"), img)
        cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 0), -1)
        cv2.putText(img, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 1, cv2.LINE_AA)
        reps = 22 if bp_["name"].endswith("topdown") else (15 if bp_["name"].endswith("street") else 1)
        for _ in range(reps):
            cv2.imwrite(os.path.join(enc_dir, f"{n:05d}.png"), img)
            n += 1
    video = os.path.join(out, f"aerial_{town}.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15",
                    "-i", os.path.join(enc_dir, "%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", video], check=True)
    shutil.rmtree(enc_dir)
    for c in cams.values():
        c.destroy()
    mgr.cameras.clear()
    print(f"[worker:{town}] aerial video → {video}")
    return video


# ═════════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("--carla-root", default=os.environ.get("CARLA_ROOT", DEFAULT_CARLA_ROOT))
        p.add_argument("--orbit-frames", type=int, default=120,
                       help="frames per orbit (two orbits per video)")
        p.add_argument("--samples", type=int, default=64, help="Cycles samples")
        p.add_argument("--width", type=int, default=1280)
        p.add_argument("--height", type=int, default=720)
        p.add_argument("--render-only", action="store_true",
                       help="reuse gen_record.json; skip the LLM designer")
        p.add_argument("--skip-render", action="store_true")
        p.add_argument("--street-views", type=int, default=0,
                       help="also render this many composited driver-eye views along the roads")

    r = sub.add_parser("run")
    common(r)
    r.add_argument("--towns", nargs="+", default=list(TOWNS))
    r.add_argument("--gpus", nargs="+", type=int, default=[4, 5, 6, 7])
    r.add_argument("--base-port", type=int, default=2400,
                   help="town i uses RPC port base+10*i")
    r.add_argument("--out", default=os.path.join(ROOT, "outputs", "verify_background"))

    w = sub.add_parser("worker")
    common(w)
    w.add_argument("--town", required=True)
    w.add_argument("--port", type=int, required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--prompt")
    w.add_argument("--xodr", help="map to load instead of the stock <town>.xodr "
                                 "(e.g. a stage-1 generated map; --town is then just a label)")
    w.add_argument("--epsilon", type=float, default=0.05)

    args = ap.parse_args(sys.argv[1:] if len(sys.argv) > 1 and sys.argv[1] in ("run", "worker")
                         else ["run", *sys.argv[1:]])
    return cmd_worker(args) if args.cmd == "worker" else cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
verify_foreground_agent.py — Stage 4 (foreground agent) verification.

Runs the REAL stage-4 entry point (``pipeline._run_foreground_online`` →
``scenario_pipeline.ScenarioOrchestrator``: AssetPlacerAgent places actors on the
road graph, then one TrajectoryAgent per actor writes its motion) on several
scenario prompts, checks the trajectories geometrically, and renders a bird's-eye
video of the actors actually driving them in CARLA.

Nothing in ``src/`` is modified.

Two silent-failure modes this exists to catch
---------------------------------------------
* ``ScenarioOrchestrator.run`` falls back to a HARDCODED two-actor ``_STUB_PLAN``
  whenever the placer raises or returns fewer than two actors — the stage then
  reports success while ignoring the prompt entirely. Detected by matching the
  stub's exact signature and by the placer's own log line.
* A TrajectoryAgent that fails leaves ``trajectory: []`` and a
  ``generation_error`` on its actor, but the stage still returns status ok.

Per-scenario checks
  stage        status ok, agent count, exactly one ego, stub-plan fallback
  trajectories every actor has one; length, total distance, no teleport jumps
  on-road      vehicle waypoints on driving lanes; walkers on sidewalk/crossing
  starts       distinct spawn points, spawnable, no two actors within 2 m
  prompt       actor types the prompt asked for are present
  execution    actors spawn and are stepped for N ticks; ego moves; per-pair
                 minimum distance over the simulation (collision proxy)

Outputs (<out>/<scenario>/):
  foreground.json           the stage's own output (actors + trajectories)
  gen_record.json           timings, agent summary, execution trace
  verification_report.json  every check, per actor
  trajectories_bev.png      planned paths over the road network
  sim_<scenario>.mp4        bird's-eye video of the executed simulation
  worker.log, generation_trace.jsonl

Usage (from the repository root)
------------------------
  PY=python   # a Python 3.8 env with the CARLA 0.9.15 client
  $PY verification/verify_foreground_agent.py run
  $PY verification/verify_foreground_agent.py run --scenarios ped_crossing
  $PY verification/verify_foreground_agent.py run --reuse      # re-check saved json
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
import time
from typing import Any, Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "carlagen4d")

DEFAULT_CARLA_ROOT = os.path.expanduser("~/carla")

# Scenario prompts, the town each runs on, and the actor types the prompt implies.
SCENARIOS: Dict[str, Dict[str, Any]] = {
    "ped_crossing": {
        "town": "Town01",
        "prompt": ("a pedestrian suddenly crosses the road in front of the ego "
                   "vehicle, which is driving straight down the street"),
        "expect_types": ["pedestrian", "vehicle"],
    },
    "junction_cutin": {
        "town": "Town02",
        "prompt": ("the ego vehicle approaches a four-way junction while another "
                   "car cuts in front of it from the right"),
        "expect_types": ["vehicle"],
    },
    "cyclist_overtake": {
        "town": "Town10HD",
        "prompt": ("the ego vehicle overtakes a cyclist riding along the right "
                   "side of a multi-lane downtown avenue while traffic flows"),
        "expect_types": ["two_wheeler", "vehicle"],
    },
    "emergency_vehicle": {
        "town": "Town07",
        "prompt": ("an ambulance rushes down a rural road from behind and the "
                   "ego vehicle pulls aside to let it pass"),
        "expect_types": ["vehicle"],
    },
}
WALKER_LANES = ("Sidewalk", "Crosswalk", "Shoulder", "Driving")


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
    names = args.scenarios
    gpus = (args.gpus * len(names))[:len(names)]
    out_root = os.path.abspath(args.out)
    os.makedirs(out_root, exist_ok=True)

    started, procs, rcs = [], [], {}
    try:
        ports = []
        for i, name in enumerate(names):
            port = args.base_port + 10 * i
            ports.append(port)
            if _carla_alive(port, py):
                print(f"[run] {name}: reusing CARLA on :{port}")
                continue
            print(f"[run] {name}: starting CARLA on :{port} (GPU {gpus[i]})")
            started.append(_start_carla(port, gpus[i], args.carla_root,
                                        os.path.join(out_root, f"carla_{port}.log")))
        for name, port in zip(names, ports):
            for _ in range(60):
                if _carla_alive(port, py):
                    break
                time.sleep(5)
            else:
                raise RuntimeError(f"CARLA on :{port} never came up for {name}")

        for name, port, gpu in zip(names, ports, gpus):
            d = os.path.join(out_root, name)
            os.makedirs(d, exist_ok=True)
            env = dict(os.environ)
            env.setdefault("LLM_BACKEND", "anthropic")
            env.setdefault("ANTHROPIC_MODEL", "claude-sonnet-5")
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["LLM_TRACE_PATH"] = os.path.join(d, "generation_trace.jsonl")
            env["PYTHONUNBUFFERED"] = "1"
            cmd = [py, os.path.abspath(__file__), "worker", "--scenario", name,
                   "--port", str(port), "--out", d,
                   "--carla-root", args.carla_root,
                   "--sim-steps", str(args.sim_steps)]
            if args.reuse:
                cmd.append("--reuse")
            if args.skip_render:
                cmd.append("--skip-render")
            log = open(os.path.join(d, "worker.log"), "a")
            print(f"[run] {name}: worker → {d}/worker.log")
            procs.append((name, subprocess.Popen(cmd, cwd=ROOT, env=env,
                                                 stdout=log, stderr=log)))
        for name, p in procs:
            rcs[name] = p.wait()
            print(f"[run] {name}: exit={rcs[name]}")
    finally:
        for p in started:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except Exception:
                pass

    rows, summary = [], {}
    for name in names:
        rp = os.path.join(out_root, name, "verification_report.json")
        rep = json.load(open(rp)) if os.path.isfile(rp) else {"status": "NO_REPORT"}
        rep["worker_exit"] = rcs.get(name)
        summary[name] = rep
        t = rep.get("totals", {})
        rows.append(f"| {name} | {rep.get('status')} | {t.get('n_agents', '-')} | "
                    f"{t.get('empty_trajectories', '-')} | {t.get('generation_errors', '-')} | "
                    f"{'YES' if t.get('stub_plan') else 'no'} | "
                    f"{t.get('offroad_waypoints', '-')} | {t.get('teleport_jumps', '-')} | "
                    f"{t.get('min_pair_distance_m', '-')} | {rep.get('video', '-')} |")
    json.dump(summary, open(os.path.join(out_root, "summary.json"), "w"),
              indent=2, default=str)
    md = ["# Foreground-agent (stage 4) verification", "",
          "| scenario | status | actors | empty traj | traj errors | stub plan "
          "| off-road wps | teleports | min pair dist m | video |",
          "|---|---|---|---|---|---|---|---|---|---|", *rows, ""]
    open(os.path.join(out_root, "SUMMARY.md"), "w").write("\n".join(md))
    print("\n".join(md))
    return 0 if all(v == 0 for v in rcs.values()) else 1


# ═════════════════════════════════════════════════════════════════════════════
# Worker
# ═════════════════════════════════════════════════════════════════════════════
def cmd_worker(args) -> int:
    sys.path.insert(0, SRC)
    sys.path.insert(0, ROOT)
    import carla  # noqa: F401
    from carla_manager import CARLAManager, CARLAConfig
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    from verify_background_agent import _load_map_exclusive

    name = args.scenario
    spec = SCENARIOS.get(name, {})
    prompt = args.prompt or spec.get("prompt")
    town = args.town or spec.get("town", "Town01")
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    os.chdir(out)                     # traj agent writes debug_trajectory_bev_*.png here
    xodr = args.xodr or os.path.join(args.carla_root,
                                     "CarlaUE4/Content/Carla/Maps/OpenDrive", f"{town}.xodr")
    fg_json = os.path.join(out, "foreground.json")
    print(f"[worker:{name}] town={town} prompt={prompt!r}")

    mgr = CARLAManager(CARLAConfig(host="127.0.0.1", port=args.port, timeout=600))
    if not mgr.connect(town_name=None):
        raise RuntimeError(f"cannot connect to CARLA :{args.port}")
    try:
        _load_map_exclusive(mgr, xodr, args.carla_root)
        cmap = mgr.world.get_map()
        grp = GlobalRoutePlanner(cmap, sampling_resolution=2.0)

        rec: Dict[str, Any] = {"scenario": name, "town": town, "prompt": prompt,
                               "model": os.environ.get("ANTHROPIC_MODEL")}
        if args.reuse and os.path.isfile(fg_json):
            print(f"[worker:{name}] --reuse: keeping {fg_json}")
            rec["stage_result"] = {"status": "ok", "foreground_json": fg_json,
                                   "reused": True}
        else:
            import pipeline
            t0 = time.time()
            rec["stage_result"] = pipeline._run_foreground_online(mgr, grp, prompt, out)
            rec["stage_seconds"] = round(time.time() - t0, 1)
            print(f"[worker:{name}] foreground stage → {rec['stage_result']}")

        report = _verify(rec, cmap, out, name, spec)

        if not args.skip_render and report["totals"]["n_agents"]:
            try:
                sim = _simulate_and_render(mgr, fg_json, name, out, args)
                report["execution"] = sim["checks"]
                report["video"] = sim.get("video")
                _apply_execution_rules(report)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                report["warnings"].append(f"simulation/render failed: {exc}")
        _plot_trajectories(fg_json, cmap, name, out, report)

        json.dump(rec, open(os.path.join(out, "gen_record.json"), "w"),
                  indent=2, default=str)
        json.dump(report, open(os.path.join(out, "verification_report.json"), "w"),
                  indent=2, default=str)
        print(f"[worker:{name}] STATUS={report['status']} fails={report['fails']}")
        return 0 if report["status"] != "FAIL" else 3
    finally:
        try:
            s = mgr.world.get_settings()
            s.synchronous_mode, s.fixed_delta_seconds = False, None
            mgr.world.apply_settings(s)
        except Exception:
            pass
        mgr.cleanup()


# ── checks ───────────────────────────────────────────────────────────────────
def _is_stub_plan(agents: List[Dict]) -> bool:
    """ScenarioOrchestrator._STUB_PLAN, verbatim: a silent prompt-ignoring fallback."""
    if len(agents) != 2:
        return False
    a, b = agents
    return (a.get("type") == "vehicle" and a.get("is_ego")
            and int(a.get("start_road_id", -1)) == 4
            and int(a.get("start_distance_along_lane", -1)) == 70
            and b.get("type") == "two_wheeler"
            and int(b.get("start_distance_along_lane", -1)) == 80)


def _verify(rec: Dict, cmap, out: str, name: str, spec: Dict) -> Dict[str, Any]:
    import carla

    stage = rec.get("stage_result") or {}
    fg_path = stage.get("foreground_json") or os.path.join(out, "foreground.json")
    data = json.load(open(fg_path)) if os.path.isfile(fg_path) else {"agents": []}
    agents = data.get("agents", [])

    per_actor, tot = [], dict(
        n_agents=len(agents), n_ego=sum(1 for a in agents if a.get("is_ego")),
        empty_trajectories=0, generation_errors=0, offroad_waypoints=0,
        teleport_jumps=0, short_trajectories=0,
        stub_plan=_is_stub_plan(agents) or _stub_in_log(out))

    for a in agents:
        traj = a.get("trajectory") or []
        pts = [(w["waypoint"]["x"], w["waypoint"]["y"]) for w in traj]
        gaps = [math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
        dist = sum(gaps)
        teleports = sum(1 for g in gaps if g > 10.0)
        offroad = 0
        is_walker = a.get("type") in ("walker", "pedestrian")
        for x, y in pts:
            wp = cmap.get_waypoint(carla.Location(x=x, y=y, z=0.5),
                                   project_to_road=False,
                                   lane_type=carla.LaneType.Any)
            if wp is None:
                offroad += 1
            elif not is_walker and wp.lane_type != carla.LaneType.Driving:
                offroad += 1
            elif is_walker and str(wp.lane_type).split(".")[-1] not in WALKER_LANES:
                offroad += 1
        flags = []
        if not traj:
            flags.append("empty_trajectory")
        elif len(traj) < 5:
            flags.append(f"only_{len(traj)}_waypoints")
        if a.get("generation_error"):
            flags.append(f"generation_error:{str(a['generation_error'])[:60]}")
        if teleports:
            flags.append(f"{teleports}_jumps_over_10m")
        if offroad:
            flags.append(f"{offroad}_waypoints_off_lane")
        tot["empty_trajectories"] += int(not traj)
        tot["generation_errors"] += int(bool(a.get("generation_error")))
        tot["offroad_waypoints"] += offroad
        tot["teleport_jumps"] += teleports
        tot["short_trajectories"] += int(0 < len(traj) < 5)
        per_actor.append({
            "type": a.get("type"), "is_ego": bool(a.get("is_ego")),
            "start": [a.get("start_road_id"), a.get("start_lane_id"),
                      a.get("start_distance_along_lane")],
            "motion": (a.get("motion_description") or "")[:120],
            "n_waypoints": len(traj), "path_length_m": round(dist, 1),
            "max_gap_m": round(max(gaps), 1) if gaps else 0.0,
            "offroad_waypoints": offroad, "flags": flags,
            "xy": [[round(x, 1), round(y, 1)] for x, y in pts],
        })

    # distinct spawn points
    starts = [(a["start"][0], a["start"][1], a["start"][2]) for a in per_actor]
    tot["duplicate_starts"] = len(starts) - len(set(starts))

    # prompt adherence: did the requested actor kinds show up?
    want = spec.get("expect_types", [])
    have = {a["type"] for a in per_actor}
    missing = [w for w in want if w not in have]
    tot["missing_actor_types"] = missing

    fails, warns = [], []
    if stage.get("status") != "ok":
        fails.append(f"foreground stage status={stage}")
    if not agents:
        fails.append("no actors produced")
    if tot["stub_plan"]:
        fails.append("placer fell back to the hardcoded stub plan — prompt ignored")
    if tot["n_ego"] != 1:
        fails.append(f"{tot['n_ego']} ego actors (expected exactly 1)")
    if tot["empty_trajectories"]:
        fails.append(f"{tot['empty_trajectories']} actor(s) with an empty trajectory")
    if tot["generation_errors"]:
        fails.append(f"{tot['generation_errors']} trajectory generation error(s)")
    if tot["offroad_waypoints"]:
        warns.append(f"{tot['offroad_waypoints']} trajectory waypoint(s) off a valid lane")
    if tot["teleport_jumps"]:
        warns.append(f"{tot['teleport_jumps']} jump(s) over 10 m between waypoints")
    if tot["short_trajectories"]:
        warns.append(f"{tot['short_trajectories']} trajectory shorter than 5 waypoints")
    if tot["duplicate_starts"]:
        warns.append(f"{tot['duplicate_starts']} actor(s) share a spawn point")
    if missing:
        warns.append(f"prompt asked for {missing} but none were placed")

    return {"scenario": name, "town": rec.get("town"), "prompt": rec.get("prompt"),
            "model": rec.get("model"), "stage_seconds": rec.get("stage_seconds"),
            "status": "FAIL" if fails else ("WARN" if warns else "PASS"),
            "fails": fails, "warnings": warns, "totals": tot, "actors": per_actor}


def _stub_in_log(out: str) -> bool:
    log = os.path.join(out, "worker.log")
    if not os.path.isfile(log):
        return False
    try:
        return "falling back to stub plan" in open(log, errors="ignore").read()
    except Exception:
        return False


def _apply_execution_rules(report: Dict) -> None:
    ex = report.get("execution") or {}
    if ex.get("spawned", 0) < report["totals"]["n_agents"]:
        report["warnings"].append(
            f"only {ex.get('spawned')}/{report['totals']['n_agents']} actors spawned")
    if ex.get("ego_distance_m") is not None and ex["ego_distance_m"] < 1.0:
        report["fails"].append(f"ego moved {ex['ego_distance_m']} m during the sim")
    stalled = [i for i, r in (ex.get("progress_ratio") or {}).items() if r < 0.2]
    if stalled:
        report["fails"].append(
            f"{len(stalled)} actor(s) covered <20% of their planned path in "
            f"{ex.get('steps')} ticks (trajectories planned but not executed): "
            f"{ex.get('progress_ratio')}")
    report["totals"]["progress_ratio"] = ex.get("progress_ratio")
    if ex.get("min_pair_distance_m") is not None and ex["min_pair_distance_m"] < 0.5:
        report["warnings"].append(
            f"actors came within {ex['min_pair_distance_m']} m (possible collision)")
    report["totals"]["min_pair_distance_m"] = ex.get("min_pair_distance_m")
    if report["fails"]:
        report["status"] = "FAIL"
    elif report["warnings"]:
        report["status"] = "WARN" if report["status"] != "FAIL" else "FAIL"


# ── execution + bird's-eye video ─────────────────────────────────────────────
def _simulate_and_render(mgr, fg_json: str, name: str, out: str, args) -> Dict:
    """Spawn the actors, step them, and film the run from a fixed aerial camera.

    Uses the pipeline's own spawning/stepping (spawn_agents_from_json +
    agent.run_step), so what is filmed is what the pipeline would execute; only
    the camera is ours (a bird's-eye view framing all the action, which shows
    the trajectories far better than the ego chase camera).
    """
    import carla
    import numpy as np
    import cv2
    from scenario_pipeline import _deserialize_trajectory

    with open(fg_json) as fh:
        agents_json = json.load(fh)
    cmap = mgr.world.get_map()
    for a in agents_json.get("agents", []):
        if a.get("trajectory"):
            a["trajectory"] = _deserialize_trajectory(a["trajectory"], cmap)

    mgr.spawn_agents_from_json(agents_json)
    spawned = len(mgr.agents)
    print(f"[worker:{name}] spawned {spawned} actors")
    if not spawned:
        return {"checks": {"spawned": 0}, "video": None}

    # Frame every actor's start plus its planned path.
    xs, ys = [], []
    for a in json.load(open(fg_json)).get("agents", []):
        for w in a.get("trajectory") or []:
            xs.append(w["waypoint"]["x"])
            ys.append(w["waypoint"]["y"])
    for ag in mgr.agents:
        loc = ag._vehicle.get_transform().location
        xs.append(loc.x)
        ys.append(loc.y)
    # Frame the ACTION, not the whole map: a top-down shot of a 130 m path puts
    # the camera ~170 m up, where a 4 m car is a few pixels. Sit close to the
    # ego at an oblique angle so the actors are actually visible, and cap how
    # far out long trajectories can push the camera.
    ego_loc = (mgr.ego_agent._vehicle.get_transform().location
               if mgr.ego_agent is not None else None)
    cx = ego_loc.x if ego_loc else (min(xs) + max(xs)) / 2
    cy = ego_loc.y if ego_loc else (min(ys) + max(ys)) / 2
    span = min(max(max(xs) - min(xs), max(ys) - min(ys), 30.0), 70.0)

    W, H = 1280, 720
    bp = mgr.world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(W))
    bp.set_attribute("image_size_y", str(H))
    bp.set_attribute("fov", "70")
    def _follow_pose():
        """Overhead pose that keeps every actor in frame as they drive.

        A fixed camera is useless here: the ego covers ~80 m in 150 ticks and
        drives straight out of a static shot. Re-aim each tick at the actors'
        centroid, with altitude set by how far apart they have spread.
        """
        pts = [(a._vehicle.get_transform().location.x,
                a._vehicle.get_transform().location.y) for a in mgr.agents]
        if not pts:
            return carla.Transform(carla.Location(x=cx, y=cy, z=60.0),
                                   carla.Rotation(pitch=-89.9, yaw=-90.0))
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        spread = max([math.dist(p, (mx, my)) for p in pts] or [0.0])
        alt = max(35.0, spread * 2.2 + 25.0)
        return carla.Transform(carla.Location(x=mx, y=my, z=alt),
                               carla.Rotation(pitch=-80.0, yaw=-90.0))

    tf = _follow_pose()
    cam = mgr.world.spawn_actor(bp, tf)
    q: "Q.Queue" = Q.Queue()
    cam.listen(q.put)

    frames_dir = os.path.join(out, "_sim_frames")
    if os.path.isdir(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir)

    tracks: Dict[int, List[Tuple[float, float]]] = {}
    poses: Dict[int, List[List[float]]] = {}        # x, y, yaw, speed per tick (saved for the web UI)
    ego_start = ego_end = None
    try:
        for _ in range(5):
            mgr.tick()
        for t in range(args.sim_steps):
            for ag in mgr.agents:
                try:
                    control = ag.run_step(verbose=False)
                    if "pedestrian" not in ag._vehicle.type_id:
                        ag._vehicle.apply_control(control)
                except Exception:
                    pass
            mgr.tick()
            cam.set_transform(_follow_pose())
            for i, ag in enumerate(mgr.agents):
                tr = ag._vehicle.get_transform()
                loc = tr.location
                tracks.setdefault(i, []).append((loc.x, loc.y))
                v = ag._vehicle.get_velocity()
                poses.setdefault(i, []).append([round(loc.x, 2), round(loc.y, 2), round(tr.rotation.yaw, 1),
                                                round(math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z), 2)])
                if ag is mgr.ego_agent:
                    ego_end = (loc.x, loc.y)
                    if ego_start is None:
                        ego_start = (loc.x, loc.y)
            frame = mgr._drain_latest(q)
            arr = np.frombuffer(frame.raw_data, dtype=np.uint8).reshape((H, W, 4))
            img = arr[:, :, :3].copy()
            # Annotate each actor at its projected pixel. From 40-110 m up a car
            # is a handful of dark pixels on dark asphalt; the marker makes who
            # is where unambiguous, and doubles as a projection cross-check.
            _annotate_actors(img, mgr, frame.transform, W, H, 70.0)
            cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 0), -1)
            cv2.putText(img, f"{name} | {spawned} actors | step {t + 1}/{args.sim_steps}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1,
                        cv2.LINE_AA)
            cv2.imwrite(os.path.join(frames_dir, f"{t:05d}.png"), img)
    finally:
        cam.stop()
        cam.destroy()

    try:
        dt = mgr.world.get_settings().fixed_delta_seconds
    except Exception:
        dt = None
    json.dump({"steps": args.sim_steps, "dt": dt,
               "actors": [{"index": i, "type_id": ag._vehicle.type_id, "is_ego": ag is mgr.ego_agent,
                           "track": poses.get(i, [])} for i, ag in enumerate(mgr.agents)]},
              open(os.path.join(out, "sim_tracks.json"), "w"))
    video = os.path.join(out, f"sim_{name}.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15",
                    "-i", os.path.join(frames_dir, "%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "18", video], check=True)
    shutil.rmtree(frames_dir)
    print(f"[worker:{name}] simulation video → {video}")

    # closest approach between any two actors over the run (collision proxy)
    min_pair = None
    ids = sorted(tracks)
    steps = min((len(tracks[i]) for i in ids), default=0)
    for i_a in range(len(ids)):
        for i_b in range(i_a + 1, len(ids)):
            for k in range(steps):
                d = math.dist(tracks[ids[i_a]][k], tracks[ids[i_b]][k])
                min_pair = d if min_pair is None else min(min_pair, d)
    planned = {}
    for i, a in enumerate(json.load(open(fg_json)).get("agents", [])):
        pts = [(w["waypoint"]["x"], w["waypoint"]["y"]) for w in a.get("trajectory") or []]
        planned[i] = sum(math.dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))
    moved = {i: sum(math.dist(p[k], p[k + 1]) for k in range(len(p) - 1))
             for i, p in tracks.items()}
    progress = {str(i): round(moved[i] / planned[i], 2)
                for i in moved if planned.get(i, 0) > 5.0}
    checks = {
        "spawned": spawned, "steps": args.sim_steps,
        "planned_distance_m": {str(i): round(v, 1) for i, v in planned.items()},
        "progress_ratio": progress,
        "ego_distance_m": round(math.dist(ego_start, ego_end), 1)
        if ego_start and ego_end else None,
        "actor_distance_m": {str(i): round(
            sum(math.dist(p[k], p[k + 1]) for k in range(len(p) - 1)), 1)
            for i, p in tracks.items()},
        "min_pair_distance_m": round(min_pair, 2) if min_pair is not None else None,
    }
    return {"checks": checks, "video": video}



def _annotate_actors(img, mgr, cam_transform, W: int, H: int, fov_deg: float) -> None:
    """Draw a labelled marker at every actor's projected image position.

    Standard CARLA pinhole projection: world → camera via the inverse camera
    matrix, UE4 axes (x fwd, y right, z up) → vision axes (y, -z, x), then K.
    """
    import numpy as np
    import cv2

    f = W / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    K = np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]])
    w2c = np.array(cam_transform.get_inverse_matrix())
    colors = [(255, 160, 0), (0, 0, 255), (0, 200, 0), (0, 220, 220),
              (200, 0, 200), (255, 255, 255)]
    for i, ag in enumerate(mgr.agents):
        try:
            loc = ag._vehicle.get_transform().location
        except Exception:
            continue
        pw = np.array([loc.x, loc.y, loc.z, 1.0])
        pc = np.dot(w2c, pw)
        pc = np.array([pc[1], -pc[2], pc[0]])
        if pc[2] <= 0.1:
            continue                      # behind the camera
        uv = np.dot(K, pc)
        u, v = int(uv[0] / uv[2]), int(uv[1] / uv[2])
        if not (0 <= u < W and 0 <= v < H):
            continue
        c = colors[i % len(colors)]
        is_ego = ag is mgr.ego_agent
        cv2.circle(img, (u, v), 16 if is_ego else 12, c, 2)
        cv2.drawMarker(img, (u, v), c, cv2.MARKER_CROSS, 10, 1)
        meta = mgr.agent_metadata[i] if i < len(mgr.agent_metadata) else {}
        label = f"{meta.get('type', 'actor')}{' EGO' if is_ego else ''}"
        cv2.putText(img, label, (u + 18, v - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    c, 1, cv2.LINE_AA)


def _plot_trajectories(fg_json: str, cmap, name: str, out: str, report: Dict) -> None:
    import carla
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.isfile(fg_json):
        return
    data = json.load(open(fg_json))
    fig, ax = plt.subplots(figsize=(12, 12), dpi=110)
    for wp in cmap.generate_waypoints(4.0):
        if wp.lane_type != carla.LaneType.Driving:
            continue
        loc = wp.transform.location
        ax.plot(loc.x, loc.y, ".", color="#cfd8dc", markersize=1.0, zorder=0)
    colors = ["#1565c0", "#c62828", "#2e7d32", "#f9a825", "#6a1b9a", "#00838f"]
    for i, a in enumerate(data.get("agents", [])):
        pts = [(w["waypoint"]["x"], w["waypoint"]["y"]) for w in a.get("trajectory") or []]
        if not pts:
            continue
        c = colors[i % len(colors)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=c, lw=2.0,
                label=f"{a.get('type')}{' (ego)' if a.get('is_ego') else ''} "
                      f"{len(pts)} wp")
        ax.plot(pts[0][0], pts[0][1], "o", color=c, markersize=9, zorder=5)
        ax.plot(pts[-1][0], pts[-1][1], "s", color=c, markersize=7, zorder=5)
    # zoom to the action
    allx = [p[0] for a in data.get("agents", []) for p in
            [(w["waypoint"]["x"], w["waypoint"]["y"]) for w in a.get("trajectory") or []]]
    ally = [p[1] for a in data.get("agents", []) for p in
            [(w["waypoint"]["x"], w["waypoint"]["y"]) for w in a.get("trajectory") or []]]
    if allx:
        pad = 40
        ax.set_xlim(min(allx) - pad, max(allx) + pad)
        ax.set_ylim(min(ally) - pad, max(ally) + pad)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    t = report["totals"]
    ax.set_title(f"{name} — {report['status']}   actors {t['n_agents']}   "
                 f"empty {t['empty_trajectories']}   off-lane wps {t['offroad_waypoints']}   "
                 f"stub_plan={t['stub_plan']}\n○ start  □ end")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    path = os.path.join(out, "trajectories_bev.png")
    fig.savefig(path)
    plt.close(fig)
    report["trajectories_png"] = path
    print(f"[worker:{name}] trajectory plot → {path}")


# ═════════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-4 foreground agent verification")
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("--carla-root", default=os.environ.get("CARLA_ROOT", DEFAULT_CARLA_ROOT))
        p.add_argument("--sim-steps", type=int, default=150,
                       help="simulation ticks to execute and film")
        p.add_argument("--reuse", action="store_true",
                       help="re-check an existing foreground.json (no LLM)")
        p.add_argument("--skip-render", action="store_true")

    r = sub.add_parser("run")
    common(r)
    r.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    r.add_argument("--gpus", nargs="+", type=int, default=[4, 5, 6, 7])
    r.add_argument("--base-port", type=int, default=2600)
    r.add_argument("--out", default=os.path.join(ROOT, "outputs", "verify_foreground"))

    w = sub.add_parser("worker")
    common(w)
    w.add_argument("--scenario", required=True)
    w.add_argument("--port", type=int, required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--prompt")
    w.add_argument("--town")
    w.add_argument("--xodr", help="map to load instead of the stock <town>.xodr "
                                 "(e.g. a stage-1 generated map; --town is then just a label)")

    args = ap.parse_args(sys.argv[1:] if len(sys.argv) > 1 and sys.argv[1] in ("run", "worker")
                         else ["run", *sys.argv[1:]])
    return cmd_worker(args) if args.cmd == "worker" else cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())

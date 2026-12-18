#!/usr/bin/env python3
"""Run CARLAGen4D (ours) over the trajectory benchmark.

Stock-town code path
--------------------
The published pipeline always generated its own OpenDRIVE. For the matched
comparison we instead export a stock CARLA town's OpenDRIVE once (see
export_towns.py, which writes <out>/maps/<Town>.xodr) and hand it to the pipeline through REUSE_XODR, which makes
stage 1 reuse that map rather than invoke the map agent. Stages 2-4 (CARLA load,
background dressing, foreground trajectory generation) are unchanged, so the
trajectory agent under test is exactly the published one.

Resumable: a prompt whose bundle.json already reports status "ok" is skipped.
Every attempt appends one row to runlog.jsonl.
"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from common import paths  # noqa: E402

ROOT = Path(paths.REPO)                                   # contains run.py
SRC = Path(paths.SRC)
TRAJ_OUT = Path(os.environ.get("TRAJ_EVAL_OUT", os.path.join(paths.OUT, "trajectory_eval")))
PY = sys.executable


def carla_running(port, rpc_timeout=15.0):
    """True only if CARLA answers an actual RPC call.

    A plain TCP connect is NOT sufficient: when the server exits, the
    CarlaUE4.sh wrapper can linger and keep accepting connections, so a socket
    probe reports a dead server as healthy. The runner then never restarts it
    and every subsequent prompt burns the full CARLA_TIMEOUT before failing --
    which shows up as clusters of failures at exactly the timeout value.
    """
    import socket
    s = socket.socket(); s.settimeout(2)
    try:
        s.connect(("127.0.0.1", port))
    except Exception:
        return False
    finally:
        s.close()
    try:
        import carla
        client = carla.Client("127.0.0.1", port)
        client.set_timeout(rpc_timeout)
        client.get_server_version()
        return True
    except Exception:
        return False


def restart_carla(port, gpu, logdir):
    """Kill whatever holds this port (including a zombie wrapper) and relaunch."""
    subprocess.run(["pkill", "-f", f"carla-rpc-port={port}"], check=False)
    time.sleep(10)
    subprocess.run(["pkill", "-9", "-f", f"carla-rpc-port={port}"], check=False)
    time.sleep(5)
    return start_carla(port, gpu, logdir, force=True)


def start_carla(port, gpu, logdir, force=False):
    if not force and carla_running(port):
        return None
    log = open(logdir / f"carla{port}.log", "a")
    env = os.environ.copy()
    # Do NOT set CUDA_VISIBLE_DEVICES: it remaps the process view so the chosen GPU becomes
    # index 0, while -graphicsadapter={gpu} below still asks for the ORIGINAL index. CARLA
    # then addresses a device that no longer exists and dies with Signal=11 before the RPC
    # port opens -- surfacing as "time-out of 180000ms while waiting for the simulator".
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.pop("DISPLAY", None)
    p = subprocess.Popen(
        ["./CarlaUE4.sh", "-RenderOffScreen", "-vulkan", "-nosound",
         f"-carla-rpc-port={port}", "-quality-level=Low",
         f"-graphicsadapter={gpu}"],
        cwd=paths.CARLA_ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(60):
        time.sleep(5)
        if carla_running(port):
            time.sleep(10); return p
    raise RuntimeError(f"CARLA failed to come up on {port}")



def normalize_blender_only_render_failure(run_dir: Path) -> None:
    """Treat a Blender-only render failure as a successful render.

    Blender is an OPTIONAL photoreal compositing step; when it is not installed `scripts/blender_setup_scene` exits 127 and the pipeline marks the
    whole render stage "skipped". The CARLA simulation itself has already run:
    render/runtime_trajectories.json holds the full 300-step ego/actor
    positions and yaws, which is the only render output any G.3 metric reads
    (collision, HDR and the BEV the judge sees are all derived from it).

    Counting those scenes as failures would understate our success rate for a
    reason that has nothing to do with trajectory generation, so we repair the
    manifest and record that we did. Any other render failure is left alone.
    """
    manifest_path = run_dir / "manifest.json"
    traj = run_dir / "render/runtime_trajectories.json"
    if not manifest_path.exists() or not traj.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    render = manifest.get("render", {})
    if render.get("status") == "ok":
        return
    reason = str(render.get("reason", ""))
    if "lender" not in reason:
        return
    manifest["render"] = {
        "status": "ok",
        "runtime_trajectories": str(traj),
        "note": (
            "Blender compositing unavailable; trajectories were "
            "simulated and recorded normally. Original reason: " + reason),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=HERE / "prompts/trajectory_prompts_town01.json")
    ap.add_argument("--output", type=Path, default=TRAJ_OUT / "ours")
    ap.add_argument("--maps", type=Path, default=TRAJ_OUT / "maps",
                    help="directory holding <Town>.xodr (export_towns.py)")
    ap.add_argument("--towns", default="Town01",
                    help="comma list; prompt pNNN gets towns[(NNN-1) %% len(towns)]")
    ap.add_argument("--port", type=int, default=3901)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--render-steps", type=int, default=300)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=100)
    ap.add_argument("--timeout", type=int, default=2400)  # must exceed CARLA_TIMEOUT
    ap.add_argument("--restart-carla-every", type=int, default=10)
    ap.add_argument("--retry-failures", action="store_true")
    args = ap.parse_args()

    towns = args.towns.split(",")
    rows = json.loads(args.manifest.read_text())["prompts"]
    rows = [r for r in rows if args.start <= int(r["prompt_id"][1:]) <= args.end]

    carla_logdir = args.output / "logs"; carla_logdir.mkdir(parents=True, exist_ok=True)
    logdir = args.output / "logs" / "attempts"; logdir.mkdir(parents=True, exist_ok=True)
    runlog = args.output / "runlog.jsonl"
    args.output.mkdir(parents=True, exist_ok=True)

    # A zombie wrapper can hold the port while the server is dead, so a plain
    # start would hit "Address already in use". Clear the port first unless the
    # server genuinely answers RPC.
    if carla_running(args.port):
        proc = None
    else:
        proc = restart_carla(args.port, args.gpu, carla_logdir)
    done = 0
    for row in rows:
        pid = row["prompt_id"]
        idx = int(pid[1:]) - 1
        town = towns[idx % len(towns)]
        run_dir = args.output / "runs" / pid
        bundle_dir = args.output / "bundles" / pid
        bundle_dir.mkdir(parents=True, exist_ok=True)
        bj = bundle_dir / "bundle.json"
        if bj.exists():
            prior = json.loads(bj.read_text()).get("status")
            if prior == "ok":
                print(f"[{pid}] cached", flush=True)
                continue
            if not args.retry_failures:
                print(f"[{pid}] prior failure retained", flush=True)
                continue

        if not carla_running(args.port):
            print(f"[carla] server on {args.port} is not answering RPC; "
                  f"restarting before {pid}", flush=True)
            proc = restart_carla(args.port, args.gpu, carla_logdir)
        elif done and args.restart_carla_every and done % args.restart_carla_every == 0:
            print("[carla] recycling server", flush=True)
            proc = restart_carla(args.port, args.gpu, carla_logdir)

        run_dir.mkdir(parents=True, exist_ok=True)
        prompt_row = bundle_dir / "prompt.json"
        prompt_row.write_text(json.dumps(row, indent=2) + "\n")
        # clean previous partial stages so a retry is honest
        for rel in ("background", "render"):
            if (run_dir / rel).exists():
                shutil.rmtree(run_dir / rel)
        for rel in ("background_summary.json", "compressed_graph.json",
                    "foreground.json", "manifest.json"):
            if (run_dir / rel).exists():
                (run_dir / rel).unlink()

        town_xodr = args.maps / f"{town}.xodr"
        env = os.environ.copy()
        env.update({
            "ANTHROPIC_MODEL": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5"),
            "CARLA_HOST": "127.0.0.1",
            "CARLA_PORT": str(args.port),
            "CARLA_TIMEOUT": "1200",   # successful runs reach 823 s; 600 was truncating them
            "REUSE_XODR": str(town_xodr),
            "LLM_TRACE_PATH": str(run_dir / "generation_trace.jsonl"),
            "PYTHONPATH": str(SRC),
        })
        t0 = time.time()
        status, note = "failed", ""
        try:
            r = subprocess.run(
                [PY, str(ROOT / "run.py"), "--prompt", row["prompt"],
                 "--render",
                 "--render-steps", str(args.render_steps),
                 "--out", str(run_dir)],
                env=env, capture_output=True, text=True,
                timeout=args.timeout, check=False, cwd=str(ROOT))
            (logdir / (pid + "_execute.log")).write_text(r.stdout + r.stderr)
            note = f"rc={r.returncode}"
        except subprocess.TimeoutExpired:
            note = "timeout"
            (logdir / (pid + "_execute.log")).write_text("TIMEOUT\n")

        normalize_blender_only_render_failure(run_dir)
        subprocess.run(
            [PY, str(HERE / "export_carla4dgen_bundle.py"),
             "--prompt-row", str(prompt_row), "--run-dir", str(run_dir),
             "--output", str(bj)],
            env=env, check=False, capture_output=True, cwd=str(ROOT))
        if bj.exists():
            b = json.loads(bj.read_text())
            status = b.get("status", "failed")
            note += " " + str(b.get("failure_reason", ""))
        else:
            bj.write_text(json.dumps({"method": "carla4dgen", **row,
                                      "status": "failed",
                                      "failure_reason": "no bundle exported"}, indent=2))
        # Keep the run lean: the exported bundle is self-contained (it carries
        # actors, map_points and fixed_delta_seconds), and evaluate_bundles.py
        # regenerates the judge's BEV from it, so the per-iteration debug frames
        # are pure intermediates and are large (tens of MB per prompt).
        render_dir = run_dir / "render"
        if (run_dir / "render/runtime_trajectories.json").exists():
            frames = render_dir / "_frames"
            if frames.exists():
                shutil.rmtree(frames, ignore_errors=True)
            for png in render_dir.glob("iter_*_bev.png"):
                try:
                    png.unlink()
                except OSError:
                    pass

        with runlog.open("a") as fh:
            fh.write(json.dumps({"prompt_id": pid, "town": town, "status": status,
                                 "seconds": round(time.time() - t0, 1),
                                 "note": note.strip()}) + "\n")
        print(f"[{pid}] {town} {status} ({time.time()-t0:.0f}s) {note.strip()[:80]}")
        done += 1


if __name__ == "__main__":
    main()

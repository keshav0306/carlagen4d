#!/usr/bin/env python3
"""Health-checked driver for TTSG execution.

TTSG's executor runs every prompt in one process against one CARLA server. If
CARLA segfaults, once it dies the server's wrapper can
linger holding the port, so every remaining prompt fails with the upstream
180 s "waiting for the simulator" timeout. Those are environmental failures and
would otherwise be silently charged to TTSG.

This driver runs the prompts in small chunks, verifying with a real RPC call
that the server is alive before each chunk and hard-restarting it if not --
the same fix applied to run_ours.py. Both methods run on the same town.

    python run_ttsg_driver.py --plans <out>/ttsg --map-folder <dir with town1.xodr> \
        --cache-dir <TTSG graph cache for that town>
Plans come from baselines/ttsg/evaluation/generate_plans.py; the graph cache from
`python ttsg_cli.py build_graph_cache build --map-file <town.xodr> --cache-dir <dir> --port P`.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
sys.path.insert(0, str(HERE.parent))
from run_ours import carla_running, restart_carla, TRAJ_OUT  # noqa: E402


def already_ok(root: Path, pid: str) -> bool:
    f = root / pid / "execution_status.json"
    if not f.exists():
        return False
    try:
        return bool(json.loads(f.read_text()).get("success"))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=3922)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--plans", type=Path, default=TRAJ_OUT / "ttsg")
    ap.add_argument("--manifest", type=Path,
                    default=HERE.parent / "prompts/trajectory_prompts_town01.json")
    ap.add_argument("--map-folder", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--always-restart", action="store_true", default=True)
    args = ap.parse_args()

    logdir = args.plans / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    ids_all = [p["prompt_id"] for p in json.loads(args.manifest.read_text())["prompts"]]
    passes = [("town1", args.map_folder, args.cache_dir, None)]
    for town, mapdir, cache, _ in passes:
        ids = ids_all
        todo = [p for p in ids if not already_ok(args.plans, p)]
        print(f"[{town}] {len(todo)} of {len(ids)} prompts to run", flush=True)
        for i in range(0, len(todo), args.chunk):
            chunk = todo[i:i + args.chunk]
            # TTSG calls load_world for every prompt and CARLA 0.9.15 can segfault
            # on repeated loads in one server lifetime, so each prompt gets a fresh
            # server instead of only restarting after a death is detected.
            if args.always_restart or not carla_running(args.port):
                print(f"[{town}] fresh server for {chunk[0]}", flush=True)
                restart_carla(args.port, args.gpu, logdir)
                if not carla_running(args.port):
                    print(f"[{town}] server would not start; skipping {chunk[0]}",
                          flush=True)
                    continue
            sel = []
            for p in chunk:
                sel += ["--prompt-id", p]
            cmd = [PY, str(HERE / "ttsg_cli.py"), "execute_plans",
                   "--manifest", str(args.manifest),
                   "--plans", str(args.plans), "--output", str(args.plans),
                   "--host", "127.0.0.1", "--port", str(args.port),
                   "--map-folder", str(mapdir),
                   "--cache-dir", str(cache), "--use-cache",
                   "--max-frames", "300", "--max-retry", "1",
                   "--retry-failures"] + sel
            r = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
            (logdir / f"ttsg_{town}_{chunk[0]}.log").write_text(r.stdout + r.stderr)
            got = sum(already_ok(args.plans, p) for p in chunk)
            print(f"[{town}] {chunk[0]}..{chunk[-1]}: {got}/{len(chunk)} ok",
                  flush=True)
    subprocess.run(["pkill", "-f", f"carla-rpc-port={args.port}"], check=False)


if __name__ == "__main__":
    main()

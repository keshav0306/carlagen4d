"""Start a CARLA 0.9.15 server (rendering only if the agent needs it), run one eval_harness episode, stop the server.

usage:
  python run_episode.py --agent lbc --port 3500 --gpu 0 [--roach-repo <lane repo copy>] --log <prefix> \
      -- --episode-dir <dir> --out <dir> --ambient 0 --max-seconds 60 --blocked-seconds 30
Everything after `--` is passed to eval_harness.py (--agent/--port/--roach-repo are added here).
"""
import argparse, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_env as BE  # noqa: E402
import carla_server  # noqa: E402
from agent_registry import REGISTRY  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=sorted(REGISTRY))
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--roach-repo", default=BE.ROACH_REPO)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    spec = REGISTRY[a.agent]
    render = bool(spec.get("render"))
    e = dict(os.environ)
    e.update({"PYTHONPATH": ":".join(BE.harness_pythonpath(a.roach_repo) + [e.get("PYTHONPATH", "")]),
              "CUDA_VISIBLE_DEVICES": str(a.gpu),          # the agent's network runs on the same GPU as the server
              "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4", "CARLA_ROOT": BE.paths.CARLA_ROOT,
              "TFPP_BLENDER_GPU": str(a.gpu)})
    print(f"[run_episode] {a.agent}: CARLA :{a.port} gpu {a.gpu} render={render}", flush=True)
    proc = carla_server.start(a.port, a.gpu, a.log + ".carla", render=render)
    t0 = time.time()
    try:
        cmd = [BE.HARNESS_PY, os.path.join(HERE, "eval_harness.py"), "--agent", a.agent, "--port", str(a.port),
               "--roach-repo", a.roach_repo] + rest
        r = subprocess.run(cmd, env=e)
        print(f"[run_episode] harness exit {r.returncode}, wall {time.time() - t0:.1f}s", flush=True)
    finally:
        carla_server.kill_server(proc)
        time.sleep(2)


if __name__ == "__main__":
    main()

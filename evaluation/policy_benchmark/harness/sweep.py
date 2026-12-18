"""Run a list of episodes for one registered agent across parallel lanes (one CARLA server per lane).

usage:
  python sweep.py --agent lbc --jobs ../jobs/policies_15maps_3seeds.json --out <dir> \
      --lanes 3500:0:<roach lane copy 1> 3520:1:<roach lane copy 2> \
      [-- extra eval_harness args, e.g. --ambient 0 --max-seconds 60 --blocked-seconds 30 --background]
jobs.json: list of {"name", "dir" (episode dir: map.xodr [+ foreground.json]), optional "seed", "target_m", "town"}.
A relative "dir" is resolved against evaluation/policy_benchmark/.
Each lane = port:gpu:roach_repo (a separate Roach repo copy per lane: episodes bake the BEV raster into it;
see make_roach_lanes.sh). A lane without ":roach_repo" uses $ROACH_REPO.
Results: <out>/<name>/ (metrics.json, states.jsonl, route.json, ...), logs in <out>/_logs/, progress in <out>/sweep.log.
Finished episodes (metrics.json present) are skipped, so an interrupted sweep resumes.
"""
import argparse, json, os, queue, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_env as BE  # noqa: E402
from agent_registry import REGISTRY  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=sorted(REGISTRY))
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", nargs="+", required=True)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("extra", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    extra = a.extra[1:] if a.extra[:1] == ["--"] else a.extra
    os.makedirs(os.path.join(a.out, "_logs"), exist_ok=True)
    jobs = json.load(open(a.jobs))
    q = queue.Queue()
    for j in jobs:
        if not os.path.isfile(os.path.join(a.out, j["name"], "metrics.json")):
            q.put(j)
    total, lock = q.qsize(), threading.Lock()

    def log(msg):
        with lock:
            with open(os.path.join(a.out, "sweep.log"), "a") as f:
                f.write(time.strftime("%H:%M:%S ") + msg + "\n")

    def lane(spec):
        port, gpu, repo = (spec.split(":", 2) + [BE.ROACH_REPO])[:3]
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            out = os.path.join(a.out, j["name"])
            ep_dir = j["dir"] if os.path.isabs(j["dir"]) else os.path.join(BE.BENCH, j["dir"])
            lg = os.path.join(a.out, "_logs", j["name"])
            cmd = ["timeout", "-k", "30", str(a.timeout), BE.HARNESS_PY, os.path.join(HERE, "run_episode.py"), "--agent", a.agent,
                   "--port", port, "--gpu", gpu, "--roach-repo", repo, "--log", lg, "--",
                   "--episode-dir", ep_dir, "--out", out, "--seed", str(j.get("seed", 0))] + \
                  (["--target-m", str(j["target_m"])] if j.get("target_m") else []) + \
                  (["--town", j["town"]] if j.get("town") else []) + extra
            t0 = time.time()
            with open(lg + ".log", "w") as fh:
                rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
            ok = os.path.isfile(os.path.join(out, "metrics.json"))
            log(f"{a.agent} :{port} {j['name']} rc={rc} metrics={'yes' if ok else 'NO'} {time.time() - t0:.0f}s remaining~{q.qsize()}")

    log(f"START {a.agent}: {total} episodes on {len(a.lanes)} lane(s)")
    ts = [threading.Thread(target=lane, args=(s,)) for s in a.lanes]
    [t.start() for t in ts]; [t.join() for t in ts]
    log("SWEEP_DONE")


if __name__ == "__main__":
    main()

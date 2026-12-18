"""Run one map-agent arm over a prompt subset.

  python run_arm.py --arm A --subset ../../prompts/subset30.json --out-root <dir> --jobs 5
  python run_arm.py --arm B --subset dsl_ablation/subset50.json --out-root <dir>

Arms: A = ours (unmodified LayoutAgent, graceful wall-clock budget), B = no DSL (raw OpenDRIVE,
loop kept), C = no loop (DSL, single compile), D = high-level road API (SUMO node/edge files,
see high_level_api/). The matched-budget run is arm A with LAYOUT_OUTPUT_TOKEN_BUDGET set; the
open-weight run is arm A with an OpenAI-compatible endpoint (see README).

Resumable: a prompt whose out dir already holds a result.json is skipped, so an interrupted
sweep can be restarted without re-spending on finished prompts. Each prompt runs in its own
process because the agents keep per-run state (compiled net, submitted xodr) on the instance.
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from common import paths  # noqa: E402

PY = sys.executable
ARMS = {"A": "A_ours", "B": "B_no_dsl", "C": "C_no_loop", "D": "D_high_level_api"}
# Arm D (DSL -> existing high-level road API) lives in high_level_api/ and has its own entry
# point, since it needs netconvert on PATH and a different agent class.
RUNNERS = {"D": os.path.join(HERE, "high_level_api", "run_one_d.py")}
# Slack between the graceful budget and the hard kill. The budget is only checked BEFORE each
# LLM call, so a run overshoots by however long its call in flight takes. Measured: a single
# arm-B call ran 299 s (that arm emits ~27k output tokens per call), so the 300 s I first used
# would have SIGKILLed runs that were still inside their allowed overshoot -- destroying the
# exported map and scoring them as driver failures. 900 s leaves room for the longest calls.
SLACK_S = 900


def one(arm, item, out_root, timeout, budget):
    pid = item["id"]
    out = os.path.join(out_root, pid)
    res = os.path.join(out, "result.json")
    if os.path.isfile(res):
        return pid, "skip", 0.0
    os.makedirs(out, exist_ok=True)
    prompt = item["prompt"]
    t0 = time.time()
    log = os.path.join(out, "run.log")
    with open(log, "w") as fh:
        # stdbuf -oL: without it Python block-buffers stdout into the log file, so a run in
        # flight shows nothing at all until it exits -- useless for watching a 50-prompt sweep.
        p = subprocess.run(["stdbuf", "-oL", "-eL", PY, RUNNERS.get(arm, os.path.join(HERE, "run_one.py")),
                            "--arm", arm, "--out", out, "--prompt", prompt,
                            "--time-budget", str(budget)],
                           stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
    dt = time.time() - t0
    if not os.path.isfile(res):
        # record the failure rather than leaving a silent hole in the sweep
        json.dump({"prompt": prompt, "arm": ARMS[arm], "finished": False, "runs": 0,
                   "stop_reason": f"driver exited rc={p.returncode} with no result.json; see run.log",
                   "seconds": round(dt, 1)}, open(res, "w"), indent=1)
        return pid, f"FAIL rc={p.returncode}", dt
    d = json.load(open(res))
    return pid, ("ok" if d.get("finished") else f"unfinished: {str(d.get('stop_reason'))[:60]}"), dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--time-budget", type=float, default=1200.0,
                    help="graceful per-run wall-clock budget (agent stops before its next call)")
    ap.add_argument("--timeout", type=int, default=0,
                    help="hard subprocess backstop; default is time-budget + 900s")
    ap.add_argument("--subset", default=os.path.join(paths.PROMPTS, "subset30.json"),
                    help="JSON list of {id, set, prompt}")
    ap.add_argument("--out-root", default=None,
                    help="per-prompt output dirs go here; default $CARLAGEN4D_OUT/map_ablations/<arm>")
    ap.add_argument("--only", nargs="*", help="run just these prompt ids (pilot)")
    a = ap.parse_args()

    items = json.load(open(a.subset))
    if a.only:
        items = [i for i in items if i["id"] in set(a.only)]
    out_root = a.out_root or os.path.join(paths.OUT, "map_ablations", ARMS[a.arm])
    os.makedirs(out_root, exist_ok=True)
    print(f"arm {a.arm} ({ARMS[a.arm]}): {len(items)} prompts, {a.jobs} parallel, "
          f"budget {a.time_budget:.0f}s -> {out_root}")

    done = 0
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(one, a.arm, it, out_root, a.timeout or int(a.time_budget + SLACK_S), a.time_budget): it for it in items}
        for f in as_completed(futs):
            it = futs[f]
            try:
                pid, status, dt = f.result()
            except Exception as exc:
                pid, status, dt = it["id"], f"driver exception: {type(exc).__name__}: {exc}", 0.0
            done += 1
            print(f"[{done}/{len(items)}] {pid:6s} {it.get('set', it.get('scope', '')):8s} {status}  {dt:.0f}s", flush=True)
    print("SWEEP_DONE", ARMS[a.arm])


if __name__ == "__main__":
    main()

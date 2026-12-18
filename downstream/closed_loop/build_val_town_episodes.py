"""Build the stock-town versions of the benchmark scenarios on the hand-authored validation towns.

Each of the 15 benchmark scenario prompts (source_scenarios.json) is re-run through the foreground
(trajectory) agent on Town02 and Town05, so these episodes differ from the generated-map episodes in the map
only. The route length of each source scenario (goal_m) is carried over.

  # the released episodes ship without map.xodr; copy the stock maps in before running:
  python build_val_town_episodes.py --link-maps
  # rebuild the episodes from scratch (needs one CARLA server and ANTHROPIC_API_KEY):
  python build_val_town_episodes.py --build --port 2000 --out <dir>

Resumable: an episode whose episode.json exists is skipped.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from common import paths  # noqa: E402

TOWNS = ["Town02", "Town05"]
EPISODES = os.path.join(HERE, "episodes_val_towns")


def link_maps(episodes):
    n = 0
    for name in sorted(os.listdir(episodes)):
        d = os.path.join(episodes, name)
        ep = os.path.join(d, "episode.json")
        if not os.path.isfile(ep):
            continue
        town = json.load(open(ep))["town"]
        shutil.copy(os.path.join(paths.OPENDRIVE_DIR, town + ".xodr"), os.path.join(d, "map.xodr"))
        n += 1
    print("copied the stock map into %d episode(s)" % n)


def build(town, sc, port, outdir, python):
    name = "%s_%s" % (town, sc["name"])
    d = os.path.join(outdir, name)
    done = os.path.join(d, "episode.json")
    if os.path.exists(done):
        print("  skip (exists):", name)
        return name
    os.makedirs(os.path.join(d), exist_ok=True)
    xodr = os.path.join(paths.OPENDRIVE_DIR, town + ".xodr")
    shutil.copy(xodr, os.path.join(d, "map.xodr"))
    env = dict(os.environ, PYTHONPATH=paths.SRC, ANTHROPIC_MODEL=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5"),
               LLM_TRACE_PATH=os.path.join(d, "generation_trace.jsonl"))
    cmd = [python, "-u", os.path.join(REPO, "verification", "verify_foreground_agent.py"), "worker",
           "--scenario", name, "--port", str(port), "--out", d,
           "--town", town, "--xodr", xodr, "--prompt", sc["prompt"],
           "--sim-steps", "150", "--skip-render"]
    with open(os.path.join(d, "worker.log"), "w") as fh:
        rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not os.path.exists(os.path.join(d, "foreground.json")):
        print("  FAILED:", name, "rc=%s" % rc)
        return None
    json.dump({"id": name, "category": sc["category"], "prompt": sc["prompt"], "map_id": town, "town": town,
               "source_episode": sc["name"], "source_group": sc["group"], "kind": "stock-town replica"},
              open(done, "w"), indent=1)
    print("  built:", name)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--link-maps", action="store_true", help="copy the stock town maps into the released episodes")
    ap.add_argument("--build", action="store_true", help="rebuild the episodes with the foreground agent")
    ap.add_argument("--out", default=EPISODES)
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--limit", type=int, help="first N scenarios per town")
    a = ap.parse_args()
    if a.build:
        scen = json.load(open(os.path.join(HERE, "source_scenarios.json")))[: a.limit]
        for town in TOWNS:
            print("[%s] %d scenarios" % (town, len(scen)))
            for sc in scen:
                build(town, sc, a.port, a.out, a.python)
    if a.link_maps or not a.build:
        link_maps(a.out)


if __name__ == "__main__":
    main()

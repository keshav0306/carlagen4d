"""Build the no-actor control episodes: each benchmark episode with every non-ego actor removed.

For every episode in the benchmark jobs file, writes <out>/episodes/<name>/ with
  foreground.json  the original with only the ego agent kept (and only the ego in the stored rollout summary)
  map.xodr, episode.json, bg/   symlinks to the original episode (bg/ only if it exists there; otherwise the
                                harness finds the bundle in $CARLAGEN4D_BG_DIR/<name>/, same name as the original)
and <out>/jobs_no_actors.json (seed 0, run names <name>_s0). The ego route is unchanged: the harness builds it
from the ego's planned path, which is kept verbatim.

  python make_episodes.py [--jobs ../../jobs/policies_15maps.json] [--out $CARLAGEN4D_OUT/policy_benchmark/no_actors]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.abspath(os.path.join(BENCH, "..", "..")))
from common import paths  # noqa: E402


def strip_actors(fg):
    fg = dict(fg)
    fg["agents"] = [a for a in fg["agents"] if a.get("is_ego")]
    if isinstance(fg.get("rollout"), dict):
        ro = dict(fg["rollout"])
        ego = ro.get("ego")
        if isinstance(ro.get("actors"), list):
            ro["actors"] = [x for x in ro["actors"] if x.get("actor") == ego]
        fg["rollout"] = ro
    fg["scenario"] = (fg.get("scenario") or "") + " [control: all non-ego actors removed]"
    return fg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=os.path.join(BENCH, "jobs", "policies_15maps.json"))
    ap.add_argument("--out", default=os.path.join(paths.OUT, "policy_benchmark", "no_actors"))
    a = ap.parse_args()
    jobs, out_jobs = json.load(open(a.jobs)), []
    for j in jobs:
        src = j["dir"] if os.path.isabs(j["dir"]) else os.path.join(BENCH, j["dir"])
        dst = os.path.join(a.out, "episodes", j["name"])
        os.makedirs(dst, exist_ok=True)
        for f in ("map.xodr", "episode.json", "bg"):
            s, d = os.path.join(src, f), os.path.join(dst, f)
            if os.path.exists(s) and not os.path.lexists(d):
                os.symlink(os.path.abspath(s), d)
        fg = json.load(open(os.path.join(src, "foreground.json")))
        new = strip_actors(fg)
        json.dump(new, open(os.path.join(dst, "foreground.json"), "w"), indent=1)
        out_jobs.append(dict(j, name=f"{j['name']}_s0", dir=dst, seed=0))
        print(f"{j['name']}: kept {len(new['agents'])}/{len(fg['agents'])} agents")
    p = os.path.join(a.out, "jobs_no_actors.json")
    json.dump(out_jobs, open(p, "w"), indent=1)
    print("wrote", p)


if __name__ == "__main__":
    main()

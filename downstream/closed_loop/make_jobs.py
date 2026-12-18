"""Episode lists for closed-loop evaluation of the data-mixing policies, on held-out maps only.

  generated : the policy benchmark's episodes (evaluation/policy_benchmark/jobs/policies_15maps.json) whose map
              is a generated validation map of splits/data_mixing.json
  hand      : stock-town versions of the benchmark scenarios (the same scenario prompts re-hosted on a CARLA town,
              built with the benchmark's stock-town control) whose town is a hand-authored validation town;
              --hand-episodes points at their directory (<Town>_<scenario>/{map.xodr, foreground.json, episode.json});
              each is driven for the goal distance of its generated source scenario (stock_town_route_lengths.json),
              so route length matches the generated set

    python make_jobs.py --hand-episodes <dir> --out <dir>      -> <out>/jobs_generated_val.json, jobs_hand_val.json
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from downstream.common import splits as S  # noqa: E402

BENCH = os.path.join(REPO, "evaluation", "policy_benchmark")


def generated_jobs(bench_jobs, split):
    want = set(S.generated_maps(split))
    out = []
    for j in json.load(open(bench_jobs)):
        if j.get("map") in want:
            d = j["dir"] if os.path.isabs(j["dir"]) else os.path.join(BENCH, j["dir"])
            out.append({k: v for k, v in dict(j, dir=d).items() if k != "seed"})
    return out


def hand_jobs(episode_dir, split, lengths=None):
    want = set(S.towns(split))
    lengths = lengths or {}
    out = []
    for ej in sorted(glob.glob(os.path.join(episode_dir, "*", "episode.json"))):
        e = json.load(open(ej))
        town = e.get("town") or e.get("map_id")
        if town not in want:
            continue
        job = {"name": os.path.basename(os.path.dirname(ej)), "dir": os.path.dirname(ej), "town": town,
               "group": e.get("source_group"), "source_episode": e.get("source_episode")}
        tm = e.get("target_m") or e.get("goal_m") or lengths.get(e.get("source_episode"))
        if tm:
            job["target_m"] = tm             # route length matched to the generated source scenario
        out.append(job)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=S.SPLITS)
    ap.add_argument("--bench-jobs", default=os.path.join(BENCH, "jobs", "policies_15maps.json"))
    ap.add_argument("--hand-episodes", default=os.path.join(HERE, "episodes_val_towns"))
    ap.add_argument("--route-lengths", default=os.path.join(HERE, "stock_town_route_lengths.json"),
                    help="source scenario -> goal distance (m) for the stock-town episodes")
    ap.add_argument("--out", default=os.path.join(S.DOWNSTREAM_OUT, "closed_loop"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, jobs in (("generated", generated_jobs(a.bench_jobs, a.split)), ("hand", hand_jobs(a.hand_episodes, a.split, json.load(open(a.route_lengths))))):
        path = os.path.join(a.out, f"jobs_{name}_{a.split}.json")
        json.dump(jobs, open(path, "w"), indent=1)
        print(f"{name}: {len(jobs)} episode(s) -> {path}")


if __name__ == "__main__":
    main()

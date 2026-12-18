"""
make_novel_episode.py — synthesize a minimal foreground.json (ego-only, no scripted scenario) for a map
that has only map.xodr on disk, or for a stock town run without a transplanted scenario.

No LLM planner is invoked. It picks a start waypoint and walks forward along the lane graph (the same
"which exit to take at a junction" logic as episode_replay.py's route-extension tail) to build a
>= target-length ego trajectory of exactly 2 points (start, end); episode_replay.EpisodeReplay traces the
full lane-accurate path between them with the GlobalRoutePlanner, so 2 points are sufficient input.

Requires a live CARLA connection; eval_harness.py calls build() when an episode dir has no
foreground.json, or with --town and without --keep-scenario.
"""
from __future__ import annotations
import argparse
import json
import os
import random


def build(client, world, seed=0, target_m=250.0):
    import carla
    cmap = world.get_map()
    rng = random.Random(seed)
    wps = cmap.generate_waypoints(5.0)
    driving = [w for w in wps if w.lane_type == carla.LaneType.Driving]
    if not driving:
        raise RuntimeError("no driving waypoints on this map")
    start = rng.choice(driving)
    wp, dist = start, 0.0
    seen = 0
    while dist < target_m and seen < 2000:
        nxt = wp.next(2.0)
        if not nxt:
            break
        wp = nxt[0] if len(nxt) == 1 else nxt[rng.randrange(len(nxt))]
        dist += 2.0
        seen += 1
    end = wp

    def _wpdict(w):
        loc, rot = w.transform.location, w.transform.rotation
        return {"waypoint": {"road_id": w.road_id, "lane_id": w.lane_id, "section_id": w.section_id,
                             "x": round(loc.x, 4), "y": round(loc.y, 4), "z": round(loc.z, 4),
                             "pitch": round(rot.pitch, 3), "yaw": round(rot.yaw, 3), "roll": round(rot.roll, 3),
                             "is_junction": w.is_junction},
                "road_option": 4}

    return {"agents": [{"type": "vehicle", "is_ego": True,
                        "trajectory": [_wpdict(start), _wpdict(end)],
                        "motion": None, "blueprint": "vehicle.lincoln.mkz_2020"}],
           "scenario": "synthetic_novel_map_route", "rollout": None, "rollouts_run": None,
           "_synthetic": True, "_target_m": target_m, "_actual_m": dist, "_seed": seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xodr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-m", type=float, default=250.0)
    args = ap.parse_args()

    import carla
    import bake_map_assets as bake
    client = carla.Client("127.0.0.1", args.port)
    client.set_timeout(180.0)
    world = bake.load_our_map(client, args.xodr)
    fg = build(client, world, seed=args.seed, target_m=args.target_m)
    json.dump(fg, open(args.out, "w"), indent=1)
    print("[make_novel_episode]", json.dumps({"actual_m": round(fg["_actual_m"], 1), "out": args.out}))


if __name__ == "__main__":
    main()

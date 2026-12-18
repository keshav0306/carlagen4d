#!/usr/bin/env python3
"""Compute common trajectory metrics and road-aware BEV images."""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HALF_EXTENTS = {
    "vehicle": (2.2, 1.0), "ambulance": (2.8, 1.1),
    "police": (2.2, 1.0), "firetruck": (4.0, 1.4),
    "two_wheeler": (1.0, 0.4), "pedestrian": (0.3, 0.3),
}
EPSILON = 1e-4


def normalized_type(value: str) -> str:
    value = value.lower()
    if "walker" in value or "pedestrian" in value:
        return "pedestrian"
    if any(token in value for token in ("bike", "bicycle", "motorcycle", "cyclist")):
        return "two_wheeler"
    for special in ("ambulance", "police", "firetruck"):
        if special in value:
            return special
    return "vehicle"


def collides(left: dict, right: dict) -> bool:
    lx, ly = HALF_EXTENTS[left["type"]]
    rx, ry = HALF_EXTENTS[right["type"]]
    for a, b in zip(left["positions"], right["positions"]):
        if abs(a["x"] - b["x"]) < lx + rx and abs(a["y"] - b["y"]) < ly + ry:
            return True
    return False


def metrics(actors: list[dict]) -> dict:
    pairs = list(combinations(actors, 2))
    values = [(a, b, collides(a, b)) for a, b in pairs]
    ego = [hit for a, b, hit in values if a["is_ego"] or b["is_ego"]]
    non_ego = [hit for a, b, hit in values if not a["is_ego"] and not b["is_ego"]]
    discontinuities = transitions = 0
    for actor in actors:
        xy = np.asarray([[p["x"], p["y"]] for p in actor["positions"]], dtype=float)
        if len(xy) < 3:
            continue
        delta = np.diff(xy, axis=0)
        magnitude = np.linalg.norm(delta, axis=1)
        headings = np.arctan2(delta[:, 1], delta[:, 0])
        jumps = np.abs(np.diff(headings))
        jumps = np.minimum(jumps, 2 * np.pi - jumps)
        moving = (magnitude[:-1] >= EPSILON) & (magnitude[1:] >= EPSILON)
        discontinuities += int(np.sum((jumps > math.radians(45)) & moving))
        transitions += len(jumps)
    return {
        "colliding_pairs": sum(hit for _, _, hit in values),
        "pair_count": len(values),
        "colliding_ego_pairs": sum(ego),
        "ego_pair_count": len(ego),
        "colliding_actor_pairs": sum(non_ego),
        "actor_pair_count": len(non_ego),
        "overall_collision": sum(hit for _, _, hit in values) / len(values) if values else None,
        "ego_actor_collision": sum(ego) / len(ego) if ego else None,
        "actor_actor_collision": sum(non_ego) / len(non_ego) if non_ego else None,
        "heading_discontinuities": discontinuities,
        "heading_transitions": transitions,
        "heading_discontinuity_rate": 100 * discontinuities / transitions if transitions else 0.0,
    }


def render(path: Path, actors: list[dict], points: list[dict], title: str) -> None:
    xy = np.concatenate([
        np.asarray([[p["x"], p["y"]] for p in actor["positions"]], dtype=float)
        for actor in actors if actor["positions"]
    ])
    low = np.min(xy, axis=0) - 25
    high = np.max(xy, axis=0) + 25
    fig, axis = plt.subplots(figsize=(9, 9), facecolor="#f6f6f3")
    selected = [p for p in points if low[0] <= p["x"] <= high[0] and low[1] <= p["y"] <= high[1]]
    if selected:
        axis.scatter([p["x"] for p in selected], [p["y"] for p in selected],
                     s=4, c="#b9b9b4", alpha=.8, linewidths=0)
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]
    for index, actor in enumerate(actors):
        values = np.asarray([[p["x"], p["y"]] for p in actor["positions"]], dtype=float)
        axis.plot(values[:, 0], values[:, 1], color=colors[index % len(colors)],
                  linewidth=2.5, label=f"{actor['agent_id']} ({actor['type']})")
        axis.scatter(values[0, 0], values[0, 1], color=colors[index % len(colors)], s=45)
        axis.scatter(values[-1, 0], values[-1, 1], color=colors[index % len(colors)], marker="X", s=55)
    axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xlabel="CARLA x (m)",
             ylabel="CARLA y (m)", title=title)
    axis.set_aspect("equal")
    axis.legend(fontsize=7)
    axis.grid(alpha=.15)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def aggregate(rows: list[dict], total_prompts: int) -> dict:
    successful = [row for row in rows if row["status"] == "ok"]
    sums = {key: sum(row.get(key, 0) or 0 for row in successful) for key in (
        "colliding_pairs", "pair_count", "colliding_ego_pairs", "ego_pair_count",
        "colliding_actor_pairs", "actor_pair_count", "heading_discontinuities",
        "heading_transitions",
    )}
    return {
        "prompt_count": total_prompts,
        "success_count": len(successful),
        "failure_count": total_prompts - len(successful),
        "success_rate": len(successful) / total_prompts,
        "micro": {
            "overall_collision": sums["colliding_pairs"] / sums["pair_count"] if sums["pair_count"] else None,
            "ego_actor_collision": sums["colliding_ego_pairs"] / sums["ego_pair_count"] if sums["ego_pair_count"] else None,
            "actor_actor_collision": sums["colliding_actor_pairs"] / sums["actor_pair_count"] if sums["actor_pair_count"] else None,
            "heading_discontinuity_rate": 100 * sums["heading_discontinuities"] / sums["heading_transitions"] if sums["heading_transitions"] else 0.0,
        },
        "counts": sums,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = []
    for prompt in manifest["prompts"]:
        bundle_path = args.bundles / prompt["prompt_id"] / "bundle.json"
        if not bundle_path.exists():
            rows.append({**prompt, "method": args.method, "status": "failed",
                         "failure_reason": "bundle missing"})
            continue
        bundle = json.loads(bundle_path.read_text())
        if bundle.get("status") != "ok":
            rows.append({**prompt, "method": args.method, "status": "failed",
                         "failure_reason": bundle.get("failure_reason", "generation failed")})
            continue
        actors = []
        for actor in bundle["actors"]:
            if not actor.get("include_in_metrics", True) or not actor.get("positions"):
                continue
            actors.append({**actor, "type": normalized_type(actor.get("type_id") or actor.get("type", ""))})
        if not any(actor["is_ego"] for actor in actors) or len(actors) < 2:
            rows.append({**prompt, "method": args.method, "status": "failed",
                         "failure_reason": "fewer than ego plus one evaluated actor"})
            continue
        bev = args.output_dir / "bev" / f"{prompt['prompt_id']}.png"
        render(bev, actors, bundle.get("map_points", []), prompt["prompt"])
        row = {**prompt, "method": args.method, "status": "ok",
               "match_type": "native", "program_description": prompt["prompt"],
               "map_name": bundle.get("map_name", "generated"),
               "bev_image": str(bev),
               "actors_runtime": {
                   actor["agent_id"]: {"type": actor["type"], "type_id": actor.get("type_id", actor["type"]),
                                       "steps": len(actor["positions"])}
                   for actor in actors
               },
               "actors_evaluated": [
                   {
                       "agent_id": actor["agent_id"],
                       "type": actor["type"],
                       "motion_description": actor.get(
                           "motion_description",
                           f"Participate coherently in: {prompt['prompt']}",
                       ),
                   }
                   for actor in actors
               ],
               **metrics(actors)}
        rows.append(row)
    output = {"protocol": manifest["protocol"], "method": args.method,
              "aggregates": {"all_100": aggregate(rows, len(manifest["prompts"]))},
              "per_prompt": rows}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "trajectory_metrics.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output["aggregates"], indent=2))


if __name__ == "__main__":
    main()

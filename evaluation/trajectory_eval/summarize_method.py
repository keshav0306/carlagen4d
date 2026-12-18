#!/usr/bin/env python3
"""Combine deterministic and VLM metrics for one evaluated method."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


def bootstrap_mean(values: list[float]) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = np.random.default_rng(0)
    values_array = np.asarray(values, dtype=float)
    samples = rng.choice(values_array, size=(10000, len(values_array)), replace=True).mean(axis=1)
    return [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]


def bootstrap_ratio(rows: list[dict], numerator: str, denominator: str, scale: float) -> list[float]:
    rng = np.random.default_rng(0)
    indices = rng.integers(0, len(rows), size=(10000, len(rows)))
    nums = np.asarray([row[numerator] for row in rows], dtype=float)[indices].sum(axis=1)
    dens = np.asarray([row[denominator] for row in rows], dtype=float)[indices].sum(axis=1)
    ratios = scale * np.divide(nums, dens, out=np.zeros_like(nums), where=dens > 0)
    return [float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text())
    successes = []
    failures = []
    for row in metrics["per_prompt"]:
        if row["status"] != "ok":
            failures.append(row)
            continue
        judgment = json.loads((args.judgments / f"{row['prompt_id']}.json").read_text())
        motion = float(judgment["motion"]["parsed"]["average_score"])
        geometry = float(judgment["geometry"]["parsed"]["score"])
        successes.append({
            **row,
            "motion_fidelity": motion,
            "scene_geometry_alignment": geometry,
            "holistic_score": (motion + geometry) / 2,
        })
    aggregate = {
        "prompt_count": len(metrics["per_prompt"]),
        "success_count": len(successes),
        "failure_count": len(failures),
        "success_rate": len(successes) / len(metrics["per_prompt"]),
    }
    specs = {
        "overall_collision": ("colliding_pairs", "pair_count", 1.0),
        "ego_actor_collision": ("colliding_ego_pairs", "ego_pair_count", 1.0),
        "actor_actor_collision": ("colliding_actor_pairs", "actor_pair_count", 1.0),
        "heading_discontinuity_rate": ("heading_discontinuities", "heading_transitions", 100.0),
    }
    for name, (num, den, scale) in specs.items():
        numerator = sum(row[num] for row in successes)
        denominator = sum(row[den] for row in successes)
        aggregate[name] = None if not denominator else {
            "mean": scale * numerator / denominator,
            "bootstrap_95_ci": bootstrap_ratio(successes, num, den, scale),
        }
    for name in ("motion_fidelity", "scene_geometry_alignment", "holistic_score"):
        values = [row[name] for row in successes]
        aggregate[name] = None if not values else {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "bootstrap_95_ci": bootstrap_mean(values),
        }
    summary = {
        "method": metrics["method"],
        "protocol": metrics["protocol"],
        "vlm": {"endpoint": os.environ.get("JUDGE_ENDPOINT", "anthropic-messages"),
                "model": os.environ.get("JUDGE_MODEL", "claude-sonnet-5"),
                "temperature": 0},
        "aggregates": {"all_100": aggregate},
        "per_prompt": successes,
        "failures": failures,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if successes:
        with (args.output_dir / "per_prompt.csv").open("w", newline="") as handle:
            flat = [{key: value for key, value in row.items()
                     if not isinstance(value, (dict, list))} for row in successes]
            writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()

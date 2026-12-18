#!/usr/bin/env python3
"""Execute generated TTSG plans in CARLA and export neutral bundles."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
TTSG_ROOT = HERE.parent
UPSTREAM = TTSG_ROOT / "upstream"
REPO_ROOT = TTSG_ROOT.parents[1]
DEFAULT_MANIFEST = (
    REPO_ROOT
    / "baselines/ttsg/evaluation/prompt_manifest.json"
)
SEED = 0

sys.path.insert(0, str(UPSTREAM))
from misc.create_scene_from_json import scene_generation  # noqa: E402


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def motion_description(agent: dict, prompt: str) -> str:
    details = [
        agent.get("behavior"),
        agent.get("action"),
        agent.get("relative_to_ego"),
        agent.get("road_type"),
    ]
    compact = ", ".join(str(value) for value in details if value)
    return f"{compact}. Scenario requirement: {prompt}" if compact else prompt


def common_bundle(row: dict, plan: dict, trajectory: dict) -> dict:
    if not trajectory.get("success"):
        return {
            "method": "ttsg",
            "prompt_id": row["prompt_id"],
            "prompt": row["prompt"],
            "category": row["category"],
            "status": "failed",
            "failure_reason": trajectory.get("failure", "execution failed"),
        }

    planned = plan["planning"]["agents"]
    ego_plan = next((agent for agent in planned if agent.get("is_ego")), None)
    groups = {
        "vehicle": [
            agent for agent in planned
            if not agent.get("is_ego") and agent.get("type") not in {"pedestrian", "cyclist"}
        ],
        "pedestrian": [
            agent for agent in planned
            if not agent.get("is_ego") and agent.get("type") == "pedestrian"
        ],
        "cyclist": [
            agent for agent in planned
            if not agent.get("is_ego") and agent.get("type") == "cyclist"
        ],
    }
    by_role = {}
    for step in trajectory.get("steps", []):
        for actor in step.get("actors", []):
            by_role.setdefault(actor["role"], []).append({
                "x": actor["x"], "y": actor["y"], "z": actor["z"],
                "yaw": actor["yaw"],
            })

    actors = []
    for role, positions in sorted(
        by_role.items(), key=lambda item: (item[0] != "ego", item[0])
    ):
        first_state = next(
            actor for step in trajectory["steps"] for actor in step["actors"]
            if actor["role"] == role
        )
        if role == "ego":
            source = ego_plan or {}
            is_ego = True
        else:
            kind, raw_index = role.rsplit("_", 1)
            source_index = max(0, int(raw_index) - 1) if kind == "vehicle" else int(raw_index)
            source = groups.get(kind, [])[source_index] if source_index < len(groups.get(kind, [])) else {}
            is_ego = False
        actors.append({
            "agent_id": role,
            "type": source.get("type", first_state["type_id"]),
            "type_id": first_state["type_id"],
            "is_ego": is_ego,
            "motion_description": motion_description(source, row["prompt"]),
            "positions": positions,
        })
    return {
        "method": "ttsg",
        "prompt_id": row["prompt_id"],
        "prompt": row["prompt"],
        "category": row["category"],
        "status": "ok",
        "map_name": trajectory["map"]["town"],
        "map_points": trajectory["map"]["lane_centerline_points"],
        "actors": actors,
        "fixed_delta_seconds": 0.1,
        "generation": {
            "provider": os.environ.get("LLM_CHAT_ENDPOINT", "openai-compatible"),
            "model": "claude-sonnet-5",
            "temperature": 0.9,
            "seed": SEED,
        },
    }


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map-folder", type=Path, default=UPSTREAM / "maps")
    parser.add_argument("--cache-dir", type=Path, default=UPSTREAM / "graph_cache")
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--image-every", type=int, default=30)
    parser.add_argument("--capture-images", action="store_true")
    parser.add_argument("--max-retry", type=int, default=2)
    parser.add_argument("--prompt-id", action="append")
    parser.add_argument("--retry-failures", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = arguments()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    mappings = manifest.get("mappings") or manifest["prompts"]
    if len(mappings) != 100:
        raise ValueError(f"Expected 100 manifest mappings, found {len(mappings)}")
    if args.max_retry < 1:
        raise ValueError("--max-retry must be at least 1")
    if args.max_frames < 1:
        raise ValueError("--max-frames must be at least 1")
    if args.image_every < 1:
        raise ValueError("--image-every must be at least 1")
    selected = set(args.prompt_id or [])
    rows = [row for row in mappings if not selected or row["prompt_id"] in selected]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []

    def record(status: dict) -> None:
        summary.append(status)
        atomic_json(
            args.output / "execution_summary.json",
            {
                "denominator": len(mappings),
                "selected": len(rows),
                "processed": len(summary),
                "rows": summary,
            },
        )

    for row in rows:
        prompt_id = row["prompt_id"]
        plan_path = args.plans / prompt_id / "agent_output.json"
        output_dir = args.output / prompt_id
        status_path = output_dir / "execution_status.json"
        bundle_path = output_dir / "trajectory_bundle.json"
        output_dir.mkdir(parents=True, exist_ok=True)

        if status_path.exists() and not args.retry_failures:
            existing_status = json.loads(status_path.read_text(encoding="utf-8"))
            record(
                {
                    "prompt_id": prompt_id,
                    "success": bool(existing_status.get("success")),
                    "status": "resumed",
                    "previous_status": existing_status.get("status"),
                }
            )
            continue
        if bundle_path.exists():
            existing = json.loads(bundle_path.read_text(encoding="utf-8"))
            if existing.get("success") or not args.retry_failures:
                record(
                    {
                        "prompt_id": prompt_id,
                        "success": bool(existing.get("success")),
                        "status": "resumed",
                    }
                )
                continue
        if not plan_path.exists():
            status = {
                "prompt_id": prompt_id,
                "success": False,
                "status": "missing_plan",
            }
            atomic_json(status_path, status)
            record(status)
            continue

        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if not plan.get("success"):
            status = {
                "prompt_id": prompt_id,
                "success": False,
                "status": "plan_generation_failed",
            }
            atomic_json(status_path, status)
            record(status)
            continue

        metadata_path = args.plans / prompt_id / "prompt_metadata.json"
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {**row, "seed": SEED}
        )
        last_error = None
        started = time.monotonic()
        for attempt in range(1, args.max_retry + 1):
            try:
                bundle = scene_generation(
                    plan["retreival"],
                    plan["planning"],
                    save_dir=str(output_dir),
                    use_cache=args.use_cache,
                    cache_dir=str(args.cache_dir),
                    ip_address=args.host,
                    port=args.port,
                    map_folder=str(args.map_folder),
                    return_ego=True,
                    max_frames=args.max_frames,
                    prompt_metadata=metadata,
                    seed=SEED,
                    image_every=args.image_every,
                    capture_images=args.capture_images,
                )
                if bundle.get("success"):
                    atomic_json(
                        output_dir / "bundle.json",
                        common_bundle(row, plan, bundle),
                    )
                    status = {
                        "prompt_id": prompt_id,
                        "success": True,
                        "status": "completed",
                        "attempts": attempt,
                        "latency_seconds": time.monotonic() - started,
                        "frame_count": bundle["frame_count"],
                    }
                    break
                last_error = bundle.get("failure", "unknown execution failure")
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
            time.sleep(min(2 ** (attempt - 1), 10))
        else:
            status = {
                "prompt_id": prompt_id,
                "success": False,
                "status": "execution_failed",
                "attempts": args.max_retry,
                "latency_seconds": time.monotonic() - started,
                "error": last_error,
            }
            atomic_json(
                output_dir / "bundle.json",
                {
                    "method": "ttsg",
                    "prompt_id": prompt_id,
                    "prompt": row["prompt"],
                    "category": row["category"],
                    "status": "failed",
                    "failure_reason": last_error,
                },
            )
        atomic_json(status_path, status)
        record(status)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

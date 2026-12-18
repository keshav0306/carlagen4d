#!/usr/bin/env python3
"""Convert one CARLA4DGen output directory to the common bundle schema.

Beyond the trajectory arrays the metric scripts consume, this captures the
*evidence* an evaluation needs to stay auditable and re-judgeable:

  * the rendered video and sampled front/BEV keyframes,
  * background asset placements (world position, scale, rotation, source GLB),
  * camera intrinsics and the per-frame camera pose track,
  * the road network CARLA actually loaded, and
  * measured LLM provenance read from the generation trace.

Artifacts are copied into the bundle directory by default. The batch runner
deletes ``run_dir/render`` and ``run_dir/background`` at the start of every
execute attempt, so anything living only in ``run_dir`` is one rerun away from
being gone; a bundle has to stand on its own.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _generation_provenance(run_dir: Path) -> dict:
    """Read what actually ran from the JSONL trace (LLM_TRACE_PATH of the run).

    Anything the trace does not evidence is reported as null.
    """
    trace = run_dir / "generation_trace.jsonl"
    provenance = {
        "model_requested": None,
        "model_returned": None,
        "backend": None,
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "trace": str(trace) if trace.exists() else None,
    }
    if not trace.exists():
        return provenance
    requested, returned, backends = set(), set(), set()
    for line in trace.read_text().splitlines():
        try:
            row = json.loads(line)
        except Exception:
            continue
        provenance["llm_calls"] += 1
        if row.get("model_requested"):
            requested.add(row["model_requested"])
        if row.get("model_returned"):
            returned.add(row["model_returned"])
        if row.get("backend"):
            backends.add(row["backend"])
        usage = row.get("usage") or {}
        provenance["input_tokens"] += int(usage.get("input_tokens") or 0)
        provenance["output_tokens"] += int(usage.get("output_tokens") or 0)

    def collapse(values):
        # A run spanning more than one model keeps the full set so it cannot be
        # silently reported as a single-model run.
        if not values:
            return None
        return values.pop() if len(values) == 1 else sorted(values)

    provenance["model_requested"] = collapse(requested)
    provenance["model_returned"] = collapse(returned)
    provenance["backend"] = collapse(backends)
    return provenance


def _background(run_dir: Path) -> dict:
    """Asset placements, ground polygons and lighting for the dressed scene."""
    scene_params = _load(run_dir / "render" / "scene_params.json") or {}
    assets = scene_params.get("assets") or []
    summary = _load(run_dir / "background_summary.json") or {}
    pipeline_summary = _load(run_dir / "background" / "pipeline_summary.json") or {}
    loops = []
    background_dir = run_dir / "background"
    if background_dir.is_dir():
        for loop_dir in sorted(p for p in background_dir.iterdir() if p.is_dir()):
            scene = _load(loop_dir / "final_scene.json")
            if scene is not None:
                loops.append({"loop": loop_dir.name, "scene": scene})
    return {
        "num_loops": summary.get("num_loops", pipeline_summary.get("num_loops")),
        "pipeline_summary": pipeline_summary,
        "placed_asset_count": len(assets),
        # world-space placement of every GLB actually composited
        "assets": assets,
        "ground_polygons": scene_params.get("ground_polygons") or [],
        "sun": scene_params.get("sun"),
        "loop_scenes": loops,
    }


def _camera(run_dir: Path) -> dict:
    scene_params = _load(run_dir / "render" / "scene_params.json") or {}
    poses = _load(run_dir / "render" / "_frames" / "poses.json") or []
    return {
        "intrinsics": scene_params.get("camera_intrinsics"),
        "image_w": scene_params.get("image_w"),
        "image_h": scene_params.get("image_h"),
        "coord_frame": scene_params.get("coord_frame"),
        "pose_count": len(poses),
        "poses": poses,
    }


def _copy(src: Path, dest_dir: Path):
    if not src.exists():
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    shutil.copy2(src, dest)
    return str(dest)


def _sample(paths, count):
    if not paths or count <= 0:
        return []
    if len(paths) <= count:
        return list(paths)
    if count == 1:
        return [paths[0]]
    step = (len(paths) - 1) / (count - 1)
    return [paths[round(i * step)] for i in range(count)]


def _artifacts(run_dir: Path, bundle_dir: Path, keyframes: int, copy: bool) -> dict:
    render_dir = run_dir / "render"
    fronts = sorted(render_dir.glob("iter_*_front.png"))
    bevs = sorted(render_dir.glob("iter_*_bev.png"))
    picked_front = _sample(fronts, keyframes)
    picked_bev = _sample(bevs, keyframes)

    artifacts = {
        "video_source": str(render_dir / "render_output.mp4"),
        "front_frame_count": len(fronts),
        "bev_frame_count": len(bevs),
        "front_frames_source": [str(p) for p in fronts],
        "bev_frames_source": [str(p) for p in bevs],
        "keyframes_front": [str(p) for p in picked_front],
        "keyframes_bev": [str(p) for p in picked_bev],
    }
    if not copy:
        return artifacts
    media = bundle_dir / "media"
    artifacts["video"] = _copy(render_dir / "render_output.mp4", media)
    artifacts["keyframes_front"] = [
        p for p in (_copy(f, media / "front") for f in picked_front) if p
    ]
    artifacts["keyframes_bev"] = [
        p for p in (_copy(f, media / "bev") for f in picked_bev) if p
    ]
    artifacts["scene_params"] = _copy(render_dir / "scene_params.json", media)
    artifacts["camera_poses"] = _copy(
        render_dir / "_frames" / "poses.json", media)
    for name in ("map.xodr", "map.generated.xodr", "map_dsl.py",
                 "foreground.json", "compressed_graph.json"):
        artifacts[name] = _copy(run_dir / name, media)
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-row", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keyframes", type=int, default=8,
                        help="front/BEV frames copied into the bundle (0 = none)")
    parser.add_argument("--no-copy-artifacts", action="store_true",
                        help="reference artifacts in run_dir instead of copying "
                             "them (a later rerun may delete them)")
    args = parser.parse_args()

    prompt = json.loads(args.prompt_row.read_text())
    runtime_path = args.run_dir / "render" / "runtime_trajectories.json"
    manifest_path = args.run_dir / "manifest.json"
    compatibility_path = args.run_dir / "map_compatibility.json"
    bundle_dir = args.output.parent

    bundle = {
        "method": "carla4dgen",
        "prompt_id": prompt["prompt_id"],
        "prompt": prompt["prompt"],
        "category": prompt["category"],
        "status": "failed",
    }
    if runtime_path.exists() and manifest_path.exists():
        runtime = json.loads(runtime_path.read_text())
        manifest = json.loads(manifest_path.read_text())
        render = manifest.get("render", {})
        foreground = manifest.get("foreground", {})
        if render.get("status") == "ok" and foreground.get("status") == "ok":
            bundle.update({
                "status": "ok",
                "map_name": "generated_opendrive",
                "actors": runtime["actors"],
                "map_points": runtime["map_points"],
                "fixed_delta_seconds": runtime.get("fixed_delta_seconds"),
                "generation": _generation_provenance(args.run_dir),
                "manifest": manifest,
                "background": _background(args.run_dir),
                "camera": _camera(args.run_dir),
                "artifacts": _artifacts(
                    args.run_dir, bundle_dir, args.keyframes,
                    copy=not args.no_copy_artifacts),
            })
            if compatibility_path.exists():
                bundle["map_compatibility"] = json.loads(
                    compatibility_path.read_text()
                )
        else:
            bundle["failure_reason"] = json.dumps({
                "foreground": foreground, "render": render
            })
    else:
        missing = [
            name for name, path in (
                ("render/runtime_trajectories.json", runtime_path),
                ("manifest.json", manifest_path),
            ) if not path.exists()
        ]
        bundle["failure_reason"] = f"missing required output(s): {', '.join(missing)}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2) + "\n")


if __name__ == "__main__":
    main()

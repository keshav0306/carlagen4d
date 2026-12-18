"""Clip construction over the generated-map routes of the data-mixing split (splits/data_mixing.json,
generated train / val maps); no CARLA-town data.

Clip = 32 consecutive frames (8 s @ 4 Hz). Train clips use stride 16 (50% overlap, more training signal);
val clips use stride 32 (non-overlapping, so validation metrics aren't inflated by near-duplicate clips).
Clips that would run past the last frame of a route are dropped, not padded.
"""
from __future__ import annotations

import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from downstream.common import splits as S  # noqa: E402

CLIP_LEN = 32
STRIDE = {"train": 16, "val": 32}


def load_split(root=None):
    """Generated route directories per split, one directory per route name."""
    return {split: S.generated_routes(split, root) for split in STRIDE}


def route_frame_ids(route_dir: str) -> list[str]:
    rgb_dir = os.path.join(route_dir, "rgb")
    ids = sorted(
        os.path.splitext(fn)[0]
        for fn in os.listdir(rgb_dir)
        if fn.endswith(".jpg")
    )
    return ids


def enumerate_clips(split: str, root=None) -> list[dict]:
    """Returns a list of {route, frame_ids: [32 ids], clip_key} dicts."""
    routes = load_split(root)[split]
    stride = STRIDE[split]
    clips = []
    for route in routes:
        ids = route_frame_ids(route)
        n = len(ids)
        if n < CLIP_LEN:
            continue
        route_name = os.path.basename(route.rstrip("/"))
        start = 0
        while start + CLIP_LEN <= n:
            frame_ids = ids[start : start + CLIP_LEN]
            clip_key = f"{route_name}__{frame_ids[0]}"
            clips.append({"route": route, "frame_ids": frame_ids, "clip_key": clip_key})
            start += stride
    return clips


def load_measurements(route: str, frame_ids: list[str]) -> list[dict]:
    out = []
    for fid in frame_ids:
        p = os.path.join(route, "measurements", f"{fid}.json.gz")
        with gzip.open(p) as f:
            out.append(json.load(f))
    return out


def frame_image_path(route: str, frame_id: str) -> str:
    return os.path.join(route, "rgb", f"{frame_id}.jpg")


if __name__ == "__main__":
    for split in ("train", "val"):
        clips = enumerate_clips(split)
        n_routes = len({c["route"] for c in clips})
        print(f"{split}: {len(clips)} clips from {n_routes} routes (stride={STRIDE[split]})")

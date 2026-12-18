#!/usr/bin/env python3
"""Shared library for the quantitative text-to-map evaluation.

Anything touching .xodr needs the CARLA Python API (client-side `carla.Map` parsing only;
no CARLA server and no GPU are ever started by this code).

The sample set, artifact paths and success verdicts come from the manifest written by
`../build_manifest.py` (default `$CARLAGEN4D_OUT/map_eval/manifest.json`, override with
`MAP_EVAL_MANIFEST`). Set QUANT_SCOPES to restrict the prompt sets, e.g.
QUANT_SCOPES=base,novel. Partial results go to `$CARLAGEN4D_OUT/map_eval/quant/partials/`
(override with MAP_EVAL_QUANT_OUT).
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
import prompt_set as PS  # noqa: E402

PS.paths.add_src_to_path()

QUANT_OUT = os.environ.get("MAP_EVAL_QUANT_OUT", os.path.join(PS.EVAL_ROOT, "quant"))
PARTIALS = os.path.join(QUANT_OUT, "partials")

# ---------------------------------------------------------------- sample IDs

MANIFEST_ROWS = PS.load_manifest()
_WANT = set(x.strip() for x in os.environ.get("QUANT_SCOPES", "").split(",") if x.strip())
MANIFEST = {}
for _r in MANIFEST_ROWS:
    if _WANT and _r["prompt_set"] not in _WANT:
        continue
    MANIFEST[(_r["method"], _r["prompt_id"], _r["prompt_set"])] = _r

_SEEN = []
for _r in MANIFEST_ROWS:
    if _WANT and _r["prompt_set"] not in _WANT:
        continue
    _k = (_r["prompt_id"], _r["prompt_set"])
    if _k not in _SEEN:
        _SEEN.append(_k)
ALL_SAMPLES = sorted(_SEEN, key=lambda t: (t[1], t[0]))
SCOPES = sorted({s for _, s in ALL_SAMPLES})
SCOPE_IDS = {sc: [i for i, s2 in ALL_SAMPLES if s2 == sc] for sc in SCOPES}
SCOPE_PAIRS = [(sc, SCOPE_IDS[sc]) for sc in SCOPES]

METHODS = PS.METHODS
XODR_METHODS = PS.XODR_METHODS  # Tier B
BASE_FAMILY_BY_PREFIX = PS.BASE_FAMILY_BY_PREFIX


def family_of(map_id, source):
    return PS.family_of(map_id, source)


_PROMPT_TEXTS = PS.prompt_texts()


def get_prompt_json(map_id, source):
    return {"prompt": _PROMPT_TEXTS.get(map_id, "")}


def get_prompt(map_id, source):
    return _PROMPT_TEXTS.get(map_id, "")


# ------------------------------------------------------- per-method artifact paths

def artifact_path(method, map_id, source):
    """Return (path_to_primary_artifact, path_to_error_marker_or_None) from the manifest."""
    row = MANIFEST.get((method, map_id, source))
    if row is not None and row.get("native_path"):
        return row["native_path"], None
    return os.path.join("/nonexistent", method, source, map_id), None


def generation_ok(method, map_id, source):
    """Success = the manifest adjudicated a parseable primary artifact. Returns
    (ok: bool, reason: str)."""
    row = MANIFEST.get((method, map_id, source))
    if row is None:
        return False, "no manifest row"
    st = row.get("status")
    return (st == "ok"), (st if st != "ok" else "ok")


# ------------------------------------------------------------- carla xodr parse

_carla = None

def _get_carla():
    global _carla
    if _carla is None:
        import carla
        _carla = carla
    return _carla


def load_xodr_map(xodr_path, name="m"):
    carla = _get_carla()
    xodr = open(xodr_path).read()
    return carla.Map(name, xodr)


# ------------------------------------------------------------------- fingerprint

def rasterize(points_list, grid=40):
    """points_list: list of Nx2 arrays (one per lane/polyline). Returns a
    flattened grid x grid binary occupancy vector, normalized so the shape's
    own bounding box (with 5% pad) maps to [0,1]^2 -- i.e. scale- and
    translation-normalized, NOT rotation-normalized (orientation is a real
    generative difference we want the fingerprint to see)."""
    allpts = np.concatenate(points_list, axis=0) if points_list else np.zeros((0, 2))
    if len(allpts) == 0:
        return np.zeros(grid * grid, dtype=np.float32)
    xmin, ymin = allpts.min(axis=0)
    xmax, ymax = allpts.max(axis=0)
    span = max(xmax - xmin, ymax - ymin, 1e-6) * 1.05
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    occ = np.zeros((grid, grid), dtype=np.float32)
    for pts in points_list:
        pts = np.asarray(pts, dtype=np.float64)
        u = (pts[:, 0] - cx) / span + 0.5
        v = (pts[:, 1] - cy) / span + 0.5
        # densify each polyline segment so long segments still hit intermediate cells
        for i in range(len(pts) - 1):
            n = max(int(np.hypot(*(pts[i + 1] - pts[i])) / (span / grid) * 1.5), 1)
            for t in np.linspace(0, 1, n + 1):
                px = u[i] * (1 - t) + u[i + 1] * t
                py = v[i] * (1 - t) + v[i + 1] * t
                gx, gy = int(px * grid), int(py * grid)
                if 0 <= gx < grid and 0 <= gy < grid:
                    occ[gy, gx] = 1.0
        if len(pts) == 1:
            gx, gy = int(u[0] * grid), int(v[0] * grid)
            if 0 <= gx < grid and 0 <= gy < grid:
                occ[gy, gx] = 1.0
    return occ.flatten()


def cosine_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ------------------------------------------------------------------ text utils

def extract_numbers_with_unit(prompt, unit_pat=r"m(?:eters?)?\b"):
    """Return list of floats immediately followed by a metre unit token."""
    out = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*" + unit_pat, prompt):
        out.append(float(m.group(1)))
    return out


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)

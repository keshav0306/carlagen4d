"""
bg_procedural_placer.py — deterministic, LLM-free background placement.

A standalone alternative to ``designer_qwen.DesignerAgent`` for stage 3. Nothing
imports this module yet: the production path is untouched. It exists so the
background stage can later fall back to a procedural layout when the designer
fails (empty sub-block, output-cap truncation, network error) or when a run must
be reproducible without an LLM.

Contract — identical to the designer's, so it can drop in:

    place(scene, seed=0) -> dict     # mutates scene.assets, same SceneState API

Determinism: the only randomness is a ``random.Random(seed)`` seeded per call,
and asset choice cycles through a sorted catalogue slice. The same
(boundary, brief, block_type, seed) therefore always yields byte-identical
placements — ``verification/test_procedural_placement.py`` asserts this.

Layout strategy (what the designer is prompted to do, done arithmetically):

  1. STREET WALL — walk the block boundary edge by edge and pack buildings
     along each edge, facade parallel to the street, inset by half the asset
     depth plus a clearance so nothing overhangs the kerb. Corners are kept
     clear so perpendicular edges do not collide.
  2. INTERIOR — scatter vegetation on a jittered grid inside the remaining
     free area, skipping anything that would overlap a building.
  3. Every placement goes through ``SceneState.place_asset``, so the boundary
     and overlap rules are enforced by the same code the designer uses.

Style: the brief/block_type keywords pick which catalogue categories form the
street wall (residential / commercial / industrial / rural), mirroring
``designer_qwen.style_asset_plan``.
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scene_state import SceneState, load_asset_catalogue

# Clearance (m) kept between a building's near face and the block boundary. The
# boundary traces the road-free area, so a small setback keeps facades off the
# kerb without pushing the whole street wall into the block interior.
EDGE_CLEARANCE = 2.0
# Gap (m) left between consecutive buildings along an edge.
BUILDING_GAP = 1.5
# Keep-clear distance (m) at each end of an edge so perpendicular street walls
# do not intersect at the corners.
CORNER_CLEARANCE = 6.0
# Interior vegetation grid pitch (m) and how far a tree may jitter off-grid.
INTERIOR_PITCH = 14.0
INTERIOR_JITTER = 3.0
# Minimum clear distance (m) from a building footprint to interior vegetation.
VEG_BUILDING_CLEARANCE = 2.0

STYLE_KEYWORDS: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = [
    (("industrial", "warehouse", "factory", "depot"), ("industrial",)),
    (("downtown", "commercial", "shop", "office", "business", "main-street",
      "main street", "city"), ("commercial",)),
    (("rural", "countryside", "farm", "village"), ("residential",)),
    (("residential", "suburban", "house", "housing", "neighbourhood",
      "neighborhood"), ("residential",)),
]
VEGETATION_CATEGORIES = ("tree", "bush", "grass")


def _pick_style(brief: str, block_type: str) -> Tuple[str, ...]:
    """Which building categories form the street wall, from the brief text."""
    text = f"{brief} {block_type}".lower()
    for words, cats in STYLE_KEYWORDS:
        if any(w in text for w in words):
            return cats
    return ("residential", "commercial")


def _catalogue_by_category(catalogue: Dict[str, Dict],
                           categories: Sequence[str]) -> List[str]:
    """Sorted asset ids in the given categories — sorted so runs are stable."""
    out = [aid for aid, info in sorted(catalogue.items())
           if info.get("category") in categories
           and float(info.get("width", 0)) > 0
           and float(info.get("length", 0)) > 0]
    return out


def _polygon_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    return abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
                   for i in range(n))) / 2.0


def _inward_normal(ax: float, ay: float, bx: float, by: float,
                   cx: float, cy: float) -> Tuple[float, float]:
    """Unit normal of edge a→b pointing towards the polygon centroid (cx, cy)."""
    ex, ey = bx - ax, by - ay
    n = math.hypot(ex, ey) or 1.0
    nx, ny = -ey / n, ex / n
    mx, my = (ax + bx) / 2.0, (ay + by) / 2.0
    if (cx - mx) * nx + (cy - my) * ny < 0:
        nx, ny = -nx, -ny
    return nx, ny


def place(scene: SceneState, seed: int = 0,
          catalogue: Optional[Dict[str, Dict]] = None,
          interior_vegetation: bool = True) -> Dict[str, Any]:
    """Fill ``scene`` with a deterministic procedural layout.

    Mutates ``scene`` in place (like ``DesignerAgent.design``) and returns a
    summary dict. Safe to call on any SceneState; never raises on a degenerate
    block, it just places fewer assets.
    """
    catalogue = catalogue or load_asset_catalogue()
    rng = random.Random(seed)
    brief = (scene.metadata or {}).get("design_brief", "")
    block_type = (scene.metadata or {}).get("block_type", "")

    building_ids = _catalogue_by_category(catalogue, _pick_style(brief, block_type))
    if not building_ids:
        building_ids = _catalogue_by_category(catalogue, ("residential", "commercial"))
    veg_ids = _catalogue_by_category(catalogue, VEGETATION_CATEGORIES)

    boundary = list(scene.boundary)
    cx, cy = scene.centroid
    placed_buildings = 0
    rejected = 0
    cursor = 0                     # cycles the catalogue for facade variety

    # ── 1. street wall ───────────────────────────────────────────────────────
    for i in range(len(boundary)):
        ax, ay = boundary[i]
        bx, by = boundary[(i + 1) % len(boundary)]
        edge_len = math.hypot(bx - ax, by - ay)
        if edge_len < 2 * CORNER_CLEARANCE:
            continue
        ux, uy = (bx - ax) / edge_len, (by - ay) / edge_len
        nx, ny = _inward_normal(ax, ay, bx, by, cx, cy)
        orientation = math.degrees(math.atan2(uy, ux))

        t = CORNER_CLEARANCE
        limit = edge_len - CORNER_CLEARANCE
        guard = 0
        while t < limit and guard < 500:
            guard += 1
            aid = building_ids[cursor % len(building_ids)]
            info = catalogue[aid]
            w = float(info["width"])       # along the edge
            depth = float(info["length"])  # into the block
            if t + w > limit:
                # Try progressively narrower assets before giving up on the edge.
                narrower = [a for a in building_ids
                            if float(catalogue[a]["width"]) <= (limit - t)]
                if not narrower:
                    break
                aid = narrower[cursor % len(narrower)]
                info = catalogue[aid]
                w = float(info["width"])
                depth = float(info["length"])
            px = ax + (t + w / 2.0) * ux + (depth / 2.0 + EDGE_CLEARANCE) * nx
            py = ay + (t + w / 2.0) * uy + (depth / 2.0 + EDGE_CLEARANCE) * ny
            ok, _msg = scene.place_asset(aid, px, py, orientation)
            if ok:
                placed_buildings += 1
                t += w + BUILDING_GAP
            else:
                rejected += 1
                t += max(w * 0.5, 4.0)     # step past the blocked slot
            cursor += 1

    # ── 2. interior vegetation ───────────────────────────────────────────────
    placed_veg = 0
    if interior_vegetation and veg_ids:
        minx, miny, maxx, maxy = scene.bbox
        gx = minx + INTERIOR_PITCH / 2.0
        vcursor = 0
        while gx < maxx:
            gy = miny + INTERIOR_PITCH / 2.0
            while gy < maxy:
                jx = gx + rng.uniform(-INTERIOR_JITTER, INTERIOR_JITTER)
                jy = gy + rng.uniform(-INTERIOR_JITTER, INTERIOR_JITTER)
                gy += INTERIOR_PITCH
                if not scene.point_inside(jx, jy):
                    continue
                if scene.distance_to_boundary(jx, jy) < EDGE_CLEARANCE:
                    continue
                aid = veg_ids[vcursor % len(veg_ids)]
                vcursor += 1
                if _too_close_to_building(scene, jx, jy):
                    continue
                ok, _msg = scene.place_asset(aid, jx, jy,
                                             rng.choice((0.0, 45.0, 90.0, 135.0)))
                if ok:
                    placed_veg += 1
                else:
                    rejected += 1
            gx += INTERIOR_PITCH

    return {
        "scene": scene,
        "placer": "procedural",
        "seed": seed,
        "style_categories": _pick_style(brief, block_type),
        "buildings": placed_buildings,
        "vegetation": placed_veg,
        "assets": len(scene.assets),
        "rejected": rejected,
        "coverage_ratio": round(scene.coverage_ratio(), 4),
        "area_m2": round(scene.area, 1),
    }


def _too_close_to_building(scene: SceneState, x: float, y: float) -> bool:
    """Cheap radius test against already-placed buildings."""
    for a in scene.assets.values():
        if a.category in VEGETATION_CATEGORIES:
            continue
        half = max(a.width, a.length) / 2.0 + VEG_BUILDING_CLEARANCE
        if abs(a.x - x) < half and abs(a.y - y) < half:
            return True
    return False


def design_loop_procedural(normalised_loop, loop_index: int, desc: str,
                           loop_output_dir: str, log_path: Optional[str] = None,
                           seed: Optional[int] = None) -> Dict[str, Any]:
    """Drop-in replacement for ``bg_asset_carla._design_loop`` (same signature).

    Writes ``planner_output/final_scene.json`` exactly where the pipeline's
    sequential phase expects it, so wiring this in later is a one-line change.
    """
    import contextlib
    import json
    import os
    import time

    t0 = time.time()
    out_dir = os.path.join(loop_output_dir, "planner_output")
    os.makedirs(out_dir, exist_ok=True)
    with contextlib.ExitStack() as stack:
        if log_path:
            fh = stack.enter_context(open(log_path, "w", buffering=1))
            stack.enter_context(contextlib.redirect_stdout(fh))
        scene = SceneState(boundary=list(normalised_loop),
                           metadata={"design_brief": desc, "block_type": "mixed"})
        result = place(scene, seed=loop_index if seed is None else seed)
        print(f"[procedural] loop {loop_index}: {result['buildings']} buildings + "
              f"{result['vegetation']} vegetation ({result['rejected']} rejected)")
        with open(os.path.join(out_dir, "final_scene.json"), "w") as fh:
            fh.write(scene.to_json())
    return {"loop_index": loop_index, "start": t0, "end": time.time(),
            "seconds": round(time.time() - t0, 3), "pid": os.getpid(),
            "placer": "procedural", "assets": result["assets"]}

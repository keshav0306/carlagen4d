from __future__ import annotations

import json
import math
import os
import queue as Q
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import carla
import sys

sys.path.append("../carla_manager")
from carla_manager import CARLAManager, CARLAConfig
from agents.navigation.global_route_planner import GlobalRoutePlanner

from designer_qwen import DesignerAgent
from scene_state import SceneState, load_asset_catalogue
from visualizer import render_scene
from bg_scene_dressing import (
    build_ground_polygon,
    build_ground_polygons,
    build_road_polygon,
    build_surface_polygon,
    GROUND_BELOW_ROAD,
    build_outer_tree_line,
    carla_sun_params,
    set_render_weather,
)

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

BLENDER_BIN = os.environ.get("BLENDER_BIN", "blender")
RENDER_SAMPLES = 128

# Tolerance (m) used to smooth the sawtooth left by subtracting the road
# corridor from a graph face, and the overlap fraction above which two detected
# loops are treated as the same physical block.
BOUNDARY_SIMPLIFY_M = float(os.environ.get("BG_BOUNDARY_SIMPLIFY_M", "1.0"))
LOOP_DUPLICATE_FRACTION = float(os.environ.get("BG_LOOP_DUPLICATE_FRACTION", "0.5"))

# Pipeline root = parent of this file's directory (…/pipeline/src → …/pipeline).
# GLB paths in assets.json are written as "../assets/<file>.glb", i.e. relative
# to the pipeline root, NOT to the process CWD. Resolving them against the CWD
# (the previous behaviour) produced spurious "GLB not found" skips whenever the
# pipeline was launched from anywhere other than the pipeline root.
_PIPELINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_glb_path(glb_path_raw: str) -> str:
    """Resolve a catalogue glb_path to an absolute path robustly.

    Absolute paths are returned as-is; relative paths are resolved against the
    pipeline root so the location no longer depends on the current directory.
    """
    if os.path.isabs(glb_path_raw):
        return glb_path_raw
    return os.path.normpath(os.path.join(_PIPELINE_ROOT, glb_path_raw))


# ─────────────────────────────────────────────────────────────────────────────
# Blender / compositor wrappers
# ─────────────────────────────────────────────────────────────────────────────

def run_blender_compositor(sidecar_json_path: str, output_dir: str):
    os.system(
        f"{BLENDER_BIN} --background --python blender_render_asset.py -- "
        f"--params {sidecar_json_path} "
        f"--output-dir {output_dir} "
        f"--samples {RENDER_SAMPLES} "
        f"--engine CYCLES"
    )


def compositor(output_dir: str):
    os.system(
        f"python composite.py "
        f"--output-dir {output_dir} "
        f"--epsilon 0.05 "
        f"--alpha-thresh 10"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Coordinate helpers
# ─────────────────────────────────────────────────────────────────────────────

def _loop_reference_frame(loop: List[Tuple[float, float]]) -> Tuple[float, float]:
    ox = sum(p[0] for p in loop) / len(loop)
    oy = sum(p[1] for p in loop) / len(loop)
    return ox, oy


def _scene_to_carla(
    scene_x: float,
    scene_y: float,
    loop: List[Tuple[float, float]],
    loop_min_x: float,
    loop_min_y: float,
    ground_z: float = 0.0,
) -> carla.Location:
    world_x = scene_x + loop_min_x
    world_y = scene_y + loop_min_y
    return carla.Location(x=world_x, y=world_y, z=ground_z)


def _order_simple_polygon(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Order vertices into a simple (non-self-intersecting) polygon.

    Loop boundaries returned by the map extractor are not guaranteed to be in
    winding order; connecting them as-is can yield a self-intersecting bowtie
    whose ``point_inside`` test is wrong, causing the designer's placements to be
    rejected almost everywhere. For the convex-ish intersection blocks we deal
    with, sorting the vertices by angle about the centroid recovers the correct
    simple polygon.
    """
    if len(pts) < 4:
        return pts
    # Angle-sorting only recovers a simple polygon for star-shaped (roughly
    # convex) rings. On a non-convex block — an L-shaped or bowed rural block —
    # it REORDERS a perfectly good ring into a different shape that can cover
    # road the real block excludes, and the designer then fills that phantom
    # area (Town07 had a block distorted by 51% of its area this way).
    # ``_buildable_loop`` already returns a correctly wound shapely exterior, so
    # only fall back to the angle sort when the ring is genuinely invalid.
    try:
        from shapely.geometry import Polygon
        if Polygon(pts).is_valid:
            return list(pts)
    except Exception:
        pass
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def _normalise_loop_for_planner(
    loop: List[Tuple[float, float]]
) -> Tuple[List[Tuple[float, float]], float, float]:
    min_x = min(p[0] for p in loop)
    min_y = min(p[1] for p in loop)
    normalised = [(p[0] - min_x, p[1] - min_y) for p in loop]
    normalised = _order_simple_polygon(normalised)
    return normalised, min_x, min_y


def _buildable_loop(
    loop: List[Tuple[float, float]],
    road_polygon,
    min_area: float = 150.0,
) -> Optional[List[Tuple[float, float]]]:
    """Return the largest road-free polygon inside a detected graph face."""
    if road_polygon is None:
        return loop
    try:
        from shapely.geometry import Polygon

        poly = Polygon(_order_simple_polygon(loop))
        if not poly.is_valid:
            poly = poly.buffer(0)
        free = poly.difference(road_polygon)
        candidates = list(free.geoms) if free.geom_type == "MultiPolygon" else [free]
        candidates = [candidate for candidate in candidates
                      if not candidate.is_empty and candidate.area >= min_area]
        if not candidates:
            return None
        largest = max(candidates, key=lambda candidate: candidate.area)
        # The road corridor is a union of per-waypoint discs, so subtracting it
        # leaves a sawtooth boundary of hundreds of ~0.3-0.6 m edges. The
        # designer's ring-fill tool skips any edge shorter than one asset, so an
        # unsimplified boundary makes it place NOTHING. Simplify to ~1 m (well
        # under the tool's 3.5 m road clearance) to recover usable edges; shrink
        # first so simplification can never push the boundary onto the road.
        simplified = largest.buffer(-BOUNDARY_SIMPLIFY_M).simplify(
            BOUNDARY_SIMPLIFY_M, preserve_topology=True)
        if simplified.geom_type == "MultiPolygon":
            simplified = max(simplified.geoms, key=lambda g: g.area)
        if (simplified.is_empty or not simplified.is_valid
                or simplified.area < min_area):
            simplified = largest       # too small to simplify safely
        return [(float(x), float(y)) for x, y in list(simplified.exterior.coords)[:-1]]
    except Exception as exc:
        print(f"[pipeline] buildable-loop extraction failed ({exc})")
        return None


def _drop_duplicate_loops(
    loops: List[List[Tuple[float, float]]],
) -> List[List[Tuple[float, float]]]:
    """Drop loops that cover ground another loop already covers.

    ``find_free_loops`` traces a planar graph and de-duplicates faces only by
    centroid proximity, so one physical block can survive twice (a tight and a
    loose tracing whose centroids differ by more than the tolerance). Both then
    get their own DesignerAgent, and the two independent layouts collide in the
    same block. Keep the LARGER of any overlapping pair — it is the full block.
    """
    try:
        from shapely.geometry import Polygon
    except Exception:
        return loops
    polys = []
    for loop in loops:
        try:
            p = Polygon(_order_simple_polygon(loop)).buffer(0)
        except Exception:
            p = None
        polys.append(p)
    order = sorted(range(len(loops)),
                   key=lambda i: (polys[i].area if polys[i] else 0.0), reverse=True)
    kept: List[int] = []
    for i in order:
        pi = polys[i]
        if pi is None or pi.is_empty:
            kept.append(i)
            continue
        dup_of = None
        for j in kept:
            pj = polys[j]
            if pj is None or pj.is_empty:
                continue
            inter = pi.intersection(pj).area
            if inter / min(pi.area, pj.area) > LOOP_DUPLICATE_FRACTION:
                dup_of = j
                break
        if dup_of is None:
            kept.append(i)
        else:
            print(f"[pipeline] Loop {i}: dropped as a duplicate tracing of loop "
                  f"{dup_of} (same block)")
    return [loops[i] for i in sorted(kept)]


def _loop_world_boundary_and_gz(
    carla_manager: "CARLAManager",
    loop: List[Tuple[float, float]],
) -> Tuple[List[Tuple[float, float]], float]:
    """Ordered world-space boundary + ground Z for a loop.

    The boundary is the *same* ordered polygon the DesignerAgent planned inside
    (``_normalise_loop_for_planner`` then re-anchored at the loop min-corner), so
    the grass ground fill lines up exactly with where assets were placed. Ground
    Z is sampled from the road surface at the loop centroid.
    """
    normalised, min_x, min_y = _normalise_loop_for_planner(loop)
    world_boundary = [(px + min_x, py + min_y) for (px, py) in normalised]
    cx = sum(p[0] for p in loop) / len(loop)
    cy = sum(p[1] for p in loop) / len(loop)
    try:
        wp = carla_manager.world.get_map().get_waypoint(
            carla.Location(x=cx, y=cy, z=0.0), project_to_road=True)
        gz = wp.transform.location.z if wp else 0.0
    except Exception:
        gz = 0.0
    return world_boundary, gz


# ─────────────────────────────────────────────────────────────────────────────
# CARLA native-actor spawning
# ─────────────────────────────────────────────────────────────────────────────

def spawn_carla_asset(
    world: carla.World,
    bp_id: str,
    location: carla.Location,
    orientation_deg: float = 0.0,
) -> Optional[carla.Actor]:
    bplib = world.get_blueprint_library()
    bp = bplib.find(bp_id)
    if bp is None:
        print(f"[carla] WARNING: blueprint '{bp_id}' not found – skipping.")
        return None

    transform = carla.Transform(
        location,
        carla.Rotation(yaw=orientation_deg),
    )
    try:
        actor = world.try_spawn_actor(bp, transform)
        if actor is None:
            print(f"[carla] WARNING: spawn failed for '{bp_id}' at {location} "
                  f"(collision / out-of-map).")
        return actor
    except RuntimeError as exc:
        print(f"[carla] WARNING: exception while spawning '{bp_id}': {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Per-loop design: the LLM-only half of a loop (no CARLA), process-safe
# ─────────────────────────────────────────────────────────────────────────────

def _design_loop(
    normalised_loop: List[Tuple[float, float]],
    loop_index: int,
    desc: str,
    loop_output_dir: str,
    log_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the DesignerAgent for one loop and write planner_output/final_scene.json.

    Touches no CARLA state, so loops can be designed concurrently in separate
    processes (processes, not threads: the designer renders with pyplot, which
    is not thread-safe). ``log_path`` redirects this loop's stdout to its own
    file so concurrent designers do not interleave in the main log.
    """
    import contextlib
    import sys as _sys

    t0 = time.time()
    with contextlib.ExitStack() as stack:
        if log_path:
            fh = stack.enter_context(open(log_path, "w", buffering=1))
            stack.enter_context(contextlib.redirect_stdout(fh))
            stack.enter_context(contextlib.redirect_stderr(fh))
        print(f"[pipeline] Loop {loop_index}: running DesignerAgent …")
        print(normalised_loop)
        designer = DesignerAgent(
            scene=SceneState(
                boundary=normalised_loop,
                metadata={"design_brief": desc, "block_type": "mixed"},
            ),
            output_dir=os.path.join(loop_output_dir, "planner_output"),
            model=os.environ.get("BG_DESIGNER_MODEL", "claude-opus-4.8"),
        )
        designer.design()
        _sys.stdout.flush()
    return {"loop_index": loop_index, "start": t0, "end": time.time(),
            "seconds": round(time.time() - t0, 1), "pid": os.getpid()}


def _design_fn(placer: str):
    """Designer for a plot: the LLM DesignerAgent, or the deterministic procedural placer
    (same signature, writes the same planner_output/final_scene.json)."""
    if placer == "procedural":
        from bg_procedural_placer import design_loop_procedural
        return design_loop_procedural
    return _design_loop


def _design_loops_parallel(
    loops: List[List[Tuple[float, float]]],
    desc: str,
    output_dir: str,
    workers: int,
    briefs: Optional[List[str]] = None,
    placers: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Design every loop concurrently (``workers`` processes). Returns timings."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    ctx = multiprocessing.get_context("spawn")   # never fork a live CARLA client
    timings = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futures = {}
        for idx, loop in enumerate(loops):
            loop_dir = os.path.join(output_dir, f"loop_{idx:02d}")
            os.makedirs(loop_dir, exist_ok=True)
            # Resume: a loop already designed into this output dir is reused
            # rather than paid for again, so one transient failure late in a
            # long run does not discard every finished loop.
            if os.path.isfile(os.path.join(loop_dir, "planner_output",
                                           "final_scene.json")):
                print(f"[pipeline] Loop {idx}: reusing existing design")
                timings.append({"loop_index": idx, "start": 0.0, "end": 0.0,
                                "seconds": 0.0, "pid": 0, "reused": True})
                continue
            normalised, _, _ = _normalise_loop_for_planner(loop)
            design_fn = _design_fn((placers or [])[idx] if placers and idx < len(placers) else "designer")
            futures[ex.submit(design_fn, normalised, idx, (briefs[idx] if briefs else desc), loop_dir,
                              os.path.join(loop_dir, "designer.log"))] = idx
        print(f"[pipeline] Designing {len(loops)} loops with {workers} parallel "
              f"workers (per-loop logs: {output_dir}/loop_XX/designer.log)")
        for fut in as_completed(futures):
            t = fut.result()          # a failed loop fails the stage, as before
            timings.append(t)
            print(f"[pipeline] Loop {t['loop_index']}: design done in {t['seconds']:.0f}s "
                  f"({len(timings)}/{len(loops)})")
    return sorted(timings, key=lambda t: t["loop_index"])


# ─────────────────────────────────────────────────────────────────────────────
# Per-loop planning: returns glb_assets and carla_actors for ONE loop
# ─────────────────────────────────────────────────────────────────────────────

def _plan_single_loop(
    carla_manager: CARLAManager,
    loop: List[Tuple[float, float]],
    loop_index: int,
    desc: str,
    output_dir: str,
    catalogue: Dict[str, Any],
    already_designed: bool = False,
    placer: str = "designer",
) -> Tuple[List[Dict], List[carla.Actor], SceneState, Any]:
    """
    Run DesignerAgent on one loop, classify its assets into GLB entries and
    native CARLA actors, and return both lists plus the final SceneState.

    With ``already_designed`` the designer is skipped and the loop's existing
    planner_output/final_scene.json (from ``_design_loops_parallel``) is used.

    Does NOT touch cameras or trigger any rendering.
    """
    loop_output_dir = os.path.join(output_dir, f"loop_{loop_index:02d}")
    os.makedirs(loop_output_dir, exist_ok=True)

    # ── Normalise loop for the planner ────────────────────────────────────
    normalised_loop, loop_min_x, loop_min_y = _normalise_loop_for_planner(loop)
    print(f"\n[pipeline] Loop {loop_index} bbox min=({loop_min_x:.1f}, {loop_min_y:.1f}), "
          f"size={max(p[0] for p in normalised_loop):.1f}"
          f"×{max(p[1] for p in normalised_loop):.1f} m")

    # ── Run the DesignerAgent ─────────────────────────────────────────────
    if not already_designed:
        _design_fn(placer)(normalised_loop, loop_index, desc, loop_output_dir)

    with open(
        os.path.join(loop_output_dir, "planner_output", "final_scene.json"), "r"
    ) as fh:
        scene_dict = json.load(fh)
        scene_for_debug = SceneState.from_dict(scene_dict)
        scene = scene_for_debug
        plan_result = {"scene": scene}
        render_scene(scene_for_debug, save_path=f"debug_scene_state_loop{loop_index}.png")

    scene: SceneState = plan_result["scene"]
    print(f"[pipeline] Loop {loop_index}: planning done. Assets={len(scene.assets)}")

    # ── Ground Z at the loop centroid ─────────────────────────────────────
    cx_world = sum(p[0] for p in loop) / len(loop)
    cy_world = sum(p[1] for p in loop) / len(loop)
    try:
        wp = carla_manager.world.get_map().get_waypoint(
            carla.Location(x=cx_world, y=cy_world, z=0.0),
            project_to_road=False,
        )
        ground_z = wp.transform.location.z if wp else 0.0
    except Exception:
        ground_z = 0.0
    print(f"[pipeline] Loop {loop_index}: ground Z = {ground_z:.2f} m")

    # ── Classify assets ───────────────────────────────────────────────────
    glb_assets: List[Dict] = []
    carla_actors: List[carla.Actor] = []

    for iid, placed in scene.assets.items():
        cat_info = catalogue.get(placed.asset_id, {})
        glb_path_raw: Optional[str] = cat_info.get("glb_path")
        carla_bp_id: Optional[str] = cat_info.get("carla_bp_id")
        scale: float = float(cat_info.get("scale", 1.0))
        angle_offset = cat_info.get("angle_offset", [0.0, 0.0, 0.0])

        world_loc = _scene_to_carla(
            placed.x, placed.y,
            loop, loop_min_x, loop_min_y,
            ground_z=ground_z,
        )
        world_loc.z += cat_info.get("z_offset", 0.0)

        if glb_path_raw:
            glb_abs = resolve_glb_path(glb_path_raw)
            if not os.path.isfile(glb_abs):
                print(f"[pipeline] WARNING: GLB not found at '{glb_abs}' "
                      f"for asset '{placed.asset_id}' (loop {loop_index}) – skipping.")
            else:
                # Blender turns a model by -yaw in CARLA's frame while the planner's footprint
                # turns by +orientation (outputs/asset_audit): subtract so the two line up
                yaw = angle_offset[2] - placed.orientation
                glb_assets.append({
                    "asset_id": placed.asset_id,
                    # Make instance IDs globally unique by embedding loop index
                    "instance_id": f"l{loop_index}_{iid}",
                    "asset_world_location": {
                        "x": world_loc.x,
                        "y": world_loc.y,
                        "z": world_loc.z,
                    },
                    "glb_path": glb_abs,
                    "scale": scale,
                    "roll_offset_deg": angle_offset[0],
                    "pitch_offset_deg": angle_offset[1],
                    "yaw_offset_deg": yaw,
                    "angle_offset": angle_offset,
                    # Metadata for debugging / per-loop bookkeeping
                    "_loop_index": loop_index,
                    "ground_z": ground_z,
                })
                print(f"[pipeline]   [loop {loop_index}] GLB  '{placed.asset_id}' @ "
                      f"({world_loc.x:.1f}, {world_loc.y:.1f}, {world_loc.z:.1f})")

        elif carla_bp_id:
            actor = spawn_carla_asset(
                carla_manager.world,
                carla_bp_id,
                world_loc,
                orientation_deg=placed.orientation,
            )
            if actor is not None:
                carla_actors.append(actor)
                print(f"[pipeline]   [loop {loop_index}] CARLA bp '{carla_bp_id}' spawned "
                      f"for '{placed.asset_id}' @ "
                      f"({world_loc.x:.1f}, {world_loc.y:.1f}, {world_loc.z:.1f})")
        else:
            print(f"[pipeline]   [loop {loop_index}] SKIP '{placed.asset_id}' "
                  f"(no glb_path and no carla_bp_id)")

    return glb_assets, carla_actors, scene, plan_result


# ─────────────────────────────────────────────────────────────────────────────
# Core pipeline: plan ALL loops → combine GLBs → single render
# ─────────────────────────────────────────────────────────────────────────────

def run_subblock_pipeline(
    carla_manager: CARLAManager,
    loops: List[List[Tuple[float, float]]],   # <-- now a list of loops
    desc: str,
    output_dir: str = "carla_blender_output",
    max_iterations: int = 3,
    score_threshold: float = 7.5,
    W: int = 800,
    H: int = 600,
    FOV: int = 90,
    extra_plots: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Full pipeline for multiple subblock loops.

    ``extra_plots`` (bg_periphery.periphery_plots) are roadside plots outside the blocks,
    each {"polygon", "brief", "placer", "kind"}; they are clipped, designed and dressed
    exactly like loops (as loop_XX after the blocks), with their own brief and placer.

    For every loop:
      1. Run DesignerAgent to place assets.
      2. Classify each asset as GLB (Blender composite) or native CARLA actor.
         Native actors are spawned immediately; GLB entries are accumulated.

    After all loops are processed:
      3. Merge all per-loop GLB entries into one combined sidecar list.
      4. Set up cameras and do a single render_sequence that captures all
         composited assets in one pass.
      5. Save per-loop scene JSONs and an overall summary.
    """
    os.makedirs(output_dir, exist_ok=True)

    catalogue = load_asset_catalogue()

    # ── Phase 1: plan every loop and accumulate assets ────────────────────
    all_glb_assets: List[Dict] = []         # combined across all loops
    all_carla_actors: List[carla.Actor] = []
    all_scenes: List[SceneState] = []
    all_plan_results: List[Any] = []
    all_ground: List[Dict] = []             # grass ground-fill n-gons per loop

    # Precompute the road-network corridor once so each loop's grass fill can
    # subtract it (grass reaches the curb; driving lanes stay as holes).
    try:
        _road_polygon = build_road_polygon(carla_manager.world.get_map())
        print(f"[pipeline] road corridor polygon built "
              f"({'ok' if _road_polygon is not None else 'none'})")
    except Exception as exc:
        _road_polygon = None
        print(f"[pipeline] road corridor polygon skipped ({exc})")
    # Ground fill needs every paved lane cut out, not only the driving lanes: grass left on a
    # sidewalk/shoulder is coplanar with it and z-fights in the composite.
    try:
        _surface_polygon = build_surface_polygon(carla_manager.world.get_map()) or _road_polygon
    except Exception as exc:
        _surface_polygon = _road_polygon
        print(f"[pipeline] paved surface polygon skipped ({exc})")

    buildable_loops = []
    for raw_idx, loop in enumerate(loops):
        buildable = _buildable_loop(loop, _road_polygon)
        if buildable is None:
            print(f"[pipeline] Loop {raw_idx}: skipped because no road-free "
                  "buildable polygon remains")
            continue
        buildable_loops.append(buildable)

    buildable_loops = _drop_duplicate_loops(buildable_loops)
    num_block_loops = len(buildable_loops)
    briefs = [desc] * num_block_loops
    placers = ["designer"] * num_block_loops
    kinds = ["block"] * num_block_loops
    for plot in extra_plots or []:
        buildable = _buildable_loop(plot["polygon"], _road_polygon)
        if buildable is None:
            continue
        buildable_loops.append(buildable)
        briefs.append(plot.get("brief") or desc)
        placers.append(plot.get("placer") or "designer")
        kinds.append(plot.get("kind") or "periphery")
    num_periphery = len(buildable_loops) - num_block_loops

    if not buildable_loops:
        raise RuntimeError("No road-free buildable loops remain after road clipping")

    # Loops are independent LLM design problems, so design them concurrently
    # (BG_LOOP_WORKERS processes; 1 restores the original one-at-a-time loop).
    # The CARLA-side work below stays sequential and in loop order.
    workers = min(max(1, int(os.environ.get("BG_LOOP_WORKERS", "4"))),
                  len(buildable_loops))
    design_timings: List[Dict[str, Any]] = []
    if workers > 1:
        design_timings = _design_loops_parallel(buildable_loops, desc, output_dir, workers,
                                                briefs=briefs, placers=placers)

    for loop_idx, loop in enumerate(buildable_loops):
        glb_assets, carla_actors, scene, plan_result = _plan_single_loop(
            carla_manager=carla_manager,
            loop=loop,
            loop_index=loop_idx,
            desc=briefs[loop_idx],
            output_dir=output_dir,
            catalogue=catalogue,
            already_designed=workers > 1,
            placer=placers[loop_idx],
        )
        all_glb_assets.extend(glb_assets)
        all_carla_actors.extend(carla_actors)
        all_scenes.append(scene)
        all_plan_results.append(plan_result)

        # Grass ground filling this block interior (world coords). Expanded out
        # to the curb with the road network subtracted (holes), so it covers
        # CARLA's bare terrain right up to the lane edge without spilling onto
        # any driving surface.
        world_boundary, gz = _loop_world_boundary_and_gz(carla_manager, loop)
        all_ground.extend(build_ground_polygons(
            world_boundary, gz, road_polygon=_surface_polygon, lift=-GROUND_BELOW_ROAD))

        # Persist per-loop scene JSON
        loop_scene_path = os.path.join(output_dir, f"loop_{loop_idx:02d}", "final_scene.json")
        with open(loop_scene_path, "w") as fh:
            fh.write(scene.to_json())
        print(f"[pipeline] Loop {loop_idx} scene JSON → {loop_scene_path}")

    # ── Periphery-road tree line ──────────────────────────────────────────
    # Line the OUTER side of the map's perimeter road with trees. The inner side
    # is already filled by the block loops, so an ego on the periphery sees
    # assets on both sides.
    # Periphery plots already dress that land (and the tree line would collide with them).
    outer_glb = []
    if num_periphery:
        print(f"[pipeline] Periphery: {num_periphery} roadside plots designed; tree line not needed")
    else:
        try:
            cmap = carla_manager.world.get_map()
            outer_glb, _placed, _bbox = build_outer_tree_line(cmap, catalogue)
            all_glb_assets.extend(outer_glb)
            print(f"[pipeline] Periphery road: placed {len(outer_glb)} roadside trees")
        except Exception as exc:
            outer_glb = []
            print(f"[pipeline] periphery tree line skipped ({exc})")

    print(f"\n[pipeline] ── All {len(buildable_loops)} buildable loops planned "
          f"({len(loops)} detected) ──────────────────")
    print(f"[pipeline] Total GLB assets for Blender : {len(all_glb_assets)}")
    print(f"[pipeline] Total CARLA native actors     : {len(all_carla_actors)}")

    # ── Phase 2: single combined render ───────────────────────────────────
    carla_manager.glb_assets = all_glb_assets   # hand ALL GLBs to the manager
    # CARLA-matched sun + grass grounds so the render shows filled ground and
    # asset shadows consistent with the CARLA plate (consumed by
    # carla_manager.build_sidecar_json → blender_setup_scene.py).
    try:
        set_render_weather(carla_manager.world)
        carla_manager.sun_params = carla_sun_params(carla_manager.world)
    except Exception as exc:
        carla_manager.sun_params = {}
        print(f"[pipeline] sun params skipped ({exc})")
    carla_manager.ground_polygons = all_ground

    # ── Phase 3: overall summary ──────────────────────────────────────────
    summary = {
        "num_detected_loops": len(loops),
        "num_loops": len(buildable_loops),
        "num_block_loops": num_block_loops,
        "num_periphery_plots": num_periphery,
        "plot_kinds": kinds,
        "plot_placers": placers,
        "num_assets_planned_per_loop": [len(s.assets) for s in all_scenes],
        "glb_assets_total": len(all_glb_assets),
        "ground_polygons": len(all_ground),
        "periphery_trees": len(outer_glb),
        "carla_actors_total": len(all_carla_actors),
        "loop_workers": workers,
        "loop_design_timings": design_timings,
        "output_dir": output_dir,
    }
    summary_path = os.path.join(output_dir, "pipeline_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[pipeline] Summary saved → {summary_path}")

    return {
        "scenes": all_scenes,
        "plan_results": all_plan_results,
        "glb_assets": all_glb_assets,
        "carla_actors": all_carla_actors,
        "summary": summary,
        "summary_path": summary_path,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Demo / entry point
# ─────────────────────────────────────────────────────────────────────────────
import argparse
import os
from typing import List, Tuple

def demo(output_dir: str, desc: str):
    carla_manager = CARLAManager(CARLAConfig(host="localhost", port=5032, tm_port=None))

    os.makedirs(output_dir, exist_ok=True)

    carla_manager.connect(town_name=None)
    # For the official TTSG map fixture, use:
    # baselines/ttsg/upstream/maps/town1.xodr
    carla_manager.load_opendrive_map("output_xodr.xodr")
    carla_manager.spawn_ego_vehicle(
        road_id=12, lane_id=-1, section_id=0,
        distance_along_lane=0
    )

    print(f"[demo] Ego vehicle at: {carla_manager.ego_vehicle.get_transform().location}")

    # ── Discover free loops ────────────────────────────────────────────────
    loops = carla_manager.global_route_planner.find_free_loops(shrink_margin=10.0)
    print(f"[demo] Found {len(loops)} free loops in the map.")
    carla_manager.global_route_planner.plot_loops_in_single_image(loops)

    if not loops:
        print("[demo] No free loops found – aborting.")
        return

    # ── Select loops ───────────────────────────────────────────────────────
    # selected_loop_indices = [0, 3]
    selected_loop_indices = list(range(len(loops)))  # <-- override to select all loops
    input_plans: List[List[Tuple[float, float]]] = [loops[i] for i in selected_loop_indices]

    for i, (idx, plan) in enumerate(zip(selected_loop_indices, input_plans)):
        cx = sum(x for x, _ in plan) / len(plan)
        cy = sum(y for _, y in plan) / len(plan)
        print(f"[demo] Loop slot {i} (loops[{idx}]): {len(plan)} vertices, "
              f"centroid=({cx:.1f}, {cy:.1f})")

    FOV, W, H = 90, 800, 600

    # ── Run pipeline ───────────────────────────────────────────────────────
    result = run_subblock_pipeline(
        carla_manager=carla_manager,
        loops=input_plans,
        desc=desc,
        output_dir=output_dir,
        max_iterations=1,
        score_threshold=7.5,
        W=W,
        H=H,
        FOV=FOV,
    )

    carla_manager.set_agent_destination(
        carla_manager.ego_agent,
        carla_manager.get_waypoint(road_id=20, lane_id=-1, distance_along_lane=0).transform.location,
        carla_manager.get_waypoint(road_id=20, lane_id=-1, distance_along_lane=10).transform.location
    )
    carla_manager.setup_camera("front", fov=FOV, width=W, height=H)
    carla_manager.setup_camera("depth", fov=FOV, width=W, height=H)
    carla_manager.render_sequence(num_steps=50, output_dir=output_dir)

    # ── Cleanup ────────────────────────────────────────────────────────────
    print(f"[demo] Destroying {len(result['carla_actors'])} CARLA actor(s) …")
    for actor in result["carla_actors"]:
        try:
            actor.destroy()
        except Exception as exc:
            print(f"[demo] WARNING: could not destroy actor {actor.id}: {exc}")

    print("[demo] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CARLA subblock pipeline demo")

    parser.add_argument(
        "--output_dir",
        type=str,
        default="carla_blender_output_demo",
        help="Directory to save outputs"
    )

    parser.add_argument(
        "--description",
        type=str,
        default="a residential block with a mix of different houses and trees on the periphery, the outermost layer of the periphery has trees. the periphery is dense with no spaces between assets",
        # default="an industrial commercial block with a mix of different buildings and trees on the periphery, the interior is empty, only the periphery has assets. the periphery is dense with no spaces between assets",
        help="Text description for scene generation"
    )

    args = parser.parse_args()

    demo(output_dir=args.output_dir, desc=args.description)
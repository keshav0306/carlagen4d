"""
bg_periphery.py — background plots along the roads, whether or not they enclose blocks.

The loop planner only dresses closed road loops (city blocks). A map without loops (a
T-junction, a corridor, an interchange) got no background at all, and even on grid maps
the land outside the outermost road stayed bare, so perspective views looked empty to the
sides. This module turns the land within ``depth`` metres of the road surface into plots
that the stage-3 pipeline designs exactly like loops:

    road surface  = union of every lane (driving, sidewalk, shoulder, parking, ...) as
                    discs of half the lane width + ``clearance`` at 2 m waypoints
    band          = road surface grown by ``depth``  minus  road surface
                    minus  the detected block loops (they are designed as blocks)
    plots         = band ∩ square cells of ``cell`` metres; pieces with holes are split,
                    slivers under ``min_area`` dropped, boundaries simplified

Each plot carries a brief telling the designer which side its nearest road is on, so
buildings front the road and vegetation thickens toward the outer edge.

Knobs (environment): BG_PERIPHERY=0 disables it; BG_PERIPHERY_DEPTH (60),
BG_PERIPHERY_CLEARANCE (3), BG_PERIPHERY_CELL (90), BG_PERIPHERY_MIN_AREA (400), BG_PERIPHERY_MIN_WIDTH (10),
BG_PERIPHERY_DESIGNER_PLOTS (8: the largest plots get the LLM designer, the rest the
procedural placer), BG_PERIPHERY_MAX_PLOTS (40).
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

SURFACE_TYPES = ("Driving", "Sidewalk", "Shoulder", "Parking", "Biking", "Border", "Bidirectional",
                 "Restricted", "Median", "Stop")


def enabled() -> bool:
    return os.environ.get("BG_PERIPHERY", "1").strip() not in ("0", "false", "no", "off")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def road_surface_polygon(cmap, spacing: float = 2.0, clearance: float = 3.0):
    """Union of every lane of the map (not only driving lanes) grown by ``clearance``."""
    import carla
    from shapely.geometry import Point
    from shapely.ops import unary_union
    wanted = {getattr(carla.LaneType, t) for t in SURFACE_TYPES if hasattr(carla.LaneType, t)}
    discs = []
    for wp in cmap.generate_waypoints(spacing):
        if wp.lane_type not in wanted:
            continue
        loc = wp.transform.location
        discs.append(Point(loc.x, loc.y).buffer(wp.lane_width / 2.0 + clearance, resolution=6))
        # sidewalks / shoulders of a road are separate lanes but generate_waypoints may skip
        # them on some maps: add the neighbours of driving waypoints explicitly
        if wp.lane_type == carla.LaneType.Driving:
            for side in (wp.get_left_lane(), wp.get_right_lane()):
                if side is not None and side.lane_type in wanted and side.lane_type != carla.LaneType.Driving:
                    sl = side.transform.location
                    discs.append(Point(sl.x, sl.y).buffer(side.lane_width / 2.0 + clearance, resolution=6))
    return unary_union(discs) if discs else None


def _split_until_simple(poly, depth: int = 0, max_depth: int = 4) -> List[Any]:
    """Pieces without holes: split a holed polygon across its longer bbox axis."""
    from shapely.geometry import box
    if poly.is_empty:
        return []
    if poly.geom_type == "MultiPolygon":
        out = []
        for g in poly.geoms:
            out.extend(_split_until_simple(g, depth, max_depth))
        return out
    if poly.geom_type != "Polygon":
        return []
    if not poly.interiors:
        return [poly]
    if depth >= max_depth:
        return []
    minx, miny, maxx, maxy = poly.bounds
    if maxx - minx >= maxy - miny:
        mid = (minx + maxx) / 2.0
        halves = (box(minx, miny, mid, maxy), box(mid, miny, maxx, maxy))
    else:
        mid = (miny + maxy) / 2.0
        halves = (box(minx, miny, maxx, mid), box(minx, mid, maxx, maxy))
    out = []
    for h in halves:
        out.extend(_split_until_simple(poly.intersection(h), depth + 1, max_depth))
    return out


def _compass(dx: float, dy: float) -> str:
    """Direction word for a CARLA-frame vector (+x east, +y south)."""
    ang = math.degrees(math.atan2(-dy, dx)) % 360.0         # CCW from east, north = 90
    names = ["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"]
    return names[int((ang + 22.5) // 45) % 8]


def periphery_plots(cmap, loops: Sequence[Sequence[Tuple[float, float]]] = (), prompt: str = "",
                    depth: Optional[float] = None, clearance: Optional[float] = None,
                    cell: Optional[float] = None, min_area: Optional[float] = None,
                    designer_plots: Optional[int] = None, max_plots: Optional[int] = None,
                    min_width: Optional[float] = None) -> List[Dict[str, Any]]:
    """Plots of roadside land around the network (world XY, CARLA frame).

    Returns [{"polygon": [(x, y), ...], "area": m², "brief": str, "placer": "designer"|"procedural",
    "kind": "periphery", "road_side": "north"|...}], largest first.
    """
    from shapely.geometry import Polygon, box
    from shapely.ops import nearest_points, unary_union

    depth = _env_float("BG_PERIPHERY_DEPTH", 60.0) if depth is None else depth
    clearance = _env_float("BG_PERIPHERY_CLEARANCE", 3.0) if clearance is None else clearance
    cell = _env_float("BG_PERIPHERY_CELL", 90.0) if cell is None else cell
    min_area = _env_float("BG_PERIPHERY_MIN_AREA", 400.0) if min_area is None else min_area
    designer_plots = int(_env_float("BG_PERIPHERY_DESIGNER_PLOTS", 8)) if designer_plots is None else designer_plots
    max_plots = int(_env_float("BG_PERIPHERY_MAX_PLOTS", 40)) if max_plots is None else max_plots
    min_width = _env_float("BG_PERIPHERY_MIN_WIDTH", 10.0) if min_width is None else min_width

    surface = road_surface_polygon(cmap, clearance=clearance)
    if surface is None or surface.is_empty:
        return []
    band = surface.buffer(depth - clearance, resolution=8).difference(surface)
    block_polys = []
    for loop in loops or ():
        try:
            p = Polygon(loop).buffer(0)
            if not p.is_empty:
                block_polys.append(p)
        except Exception:
            continue
    if block_polys:
        band = band.difference(unary_union(block_polys).buffer(1.0))
    if band.is_empty:
        return []

    minx, miny, maxx, maxy = band.bounds
    x0, y0 = math.floor(minx / cell) * cell, math.floor(miny / cell) * cell
    pieces = []
    y = y0
    while y < maxy:
        x = x0
        while x < maxx:
            part = band.intersection(box(x, y, x + cell, y + cell))
            for piece in _split_until_simple(part):
                piece = piece.buffer(-0.5).simplify(1.0, preserve_topology=True).buffer(0)
                for g in (piece.geoms if piece.geom_type == "MultiPolygon" else [piece]):
                    # slivers left by the cell grid are too narrow to hold anything
                    if (g.geom_type == "Polygon" and not g.interiors and g.area >= min_area
                            and not g.buffer(-min_width / 2.0).is_empty):
                        pieces.append(g)
            x += cell
        y += cell
    pieces.sort(key=lambda g: g.area, reverse=True)
    pieces = pieces[:max_plots]

    plots = []
    for i, g in enumerate(pieces):
        c = g.centroid
        p_road, _ = nearest_points(surface, c)
        side = _compass(p_road.x - c.x, p_road.y - c.y)
        brief = ((prompt.strip() + "\n\n") if prompt else "") + (
            f"This plot is roadside land at the edge of the scene, outside the road network's blocks. "
            f"The nearest road runs along its {side} side: face buildings toward that road with their "
            f"fronts set back from it, keep the road edge clear, and put denser trees and vegetation toward "
            f"the far side so views out of the map do not look empty.")
        plots.append({"polygon": [(float(px), float(py)) for px, py in list(g.exterior.coords)[:-1]],
                      "area": round(g.area, 1), "brief": brief, "kind": "periphery", "road_side": side,
                      "placer": "designer" if i < designer_plots else "procedural"})
    return plots


def debug_png(cmap, plots: List[Dict[str, Any]], loops=(), path: str = "periphery_plots.png") -> str:
    """Top view of lanes, block loops and periphery plots (CARLA frame, y flipped for display)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 10))
    for wp in cmap.generate_waypoints(3.0):
        loc = wp.transform.location
        ax.plot(loc.x, -loc.y, ".", ms=1, color="#555" if str(wp.lane_type) == "Driving" else "#bbb")
    for loop in loops or ():
        xs = [p[0] for p in loop] + [loop[0][0]]
        ys = [-p[1] for p in loop] + [-loop[0][1]]
        ax.fill(xs, ys, color="#8fbc8f", alpha=0.35)
    for p in plots:
        xs = [q[0] for q in p["polygon"]] + [p["polygon"][0][0]]
        ys = [-q[1] for q in p["polygon"]] + [-p["polygon"][0][1]]
        ax.fill(xs, ys, color="#e0a060" if p["placer"] == "designer" else "#d8d0a0", alpha=0.55, ec="#8a5a20", lw=0.6)
    ax.set_aspect("equal")
    ax.set_title(f"{len(plots)} periphery plots (orange: designer, beige: procedural), green: block loops")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path

"""
bg_scene_dressing.py
====================
Shared background scene-dressing helpers used by BOTH the production bg stage
(``bg_asset_carla.run_subblock_pipeline`` → ``carla_manager.render_sequence``)
and the standalone verification harness (``bg_refine/run_town01_experiment.py``).

These build the *data* that ``blender_setup_scene.py`` consumes via the render
sidecar:

  * ``build_ground_polygon``    → an opaque grass n-gon filling a block interior
                                  so CARLA's bare brown terrain is covered.
  * ``build_outer_tree_line``   → a line of trees along the OUTER side of the
                                  map's periphery road (so an ego on the
                                  periphery sees assets on both sides).
  * ``carla_sun_params`` / ``set_render_weather`` → a CARLA-matched directional
                                  sun so the Blender assets cast shadows that are
                                  consistent with the CARLA plate.

Keeping these in ``src/`` (rather than only in the ``bg_refine`` harness) is what
makes the ground fill / periphery trees / matched shadows actually render in the
real ``run_online`` pipeline instead of only in the experiment harness.
"""
import math
import os

import carla

# Grass-ish base ground colour (linear-ish sRGB) for block interiors.
GROUND_COLOR = [0.14, 0.22, 0.10]


# ─────────────────────────────────────────────────────────────────────────────
# Lighting: match the Blender sun to CARLA's weather sun
# ─────────────────────────────────────────────────────────────────────────────
def set_render_weather(world, altitude_deg=60.0, azimuth_deg=150.0,
                       cloudiness=15.0):
    """Set a consistent clear-day weather so the CARLA RGB and the Blender sun
    share the same key light. Returns the applied WeatherParameters."""
    try:
        w = world.get_weather()
        w.sun_altitude_angle = float(altitude_deg)
        w.sun_azimuth_angle = float(azimuth_deg)
        w.cloudiness = float(cloudiness)
        w.precipitation = 0.0
        w.wetness = 0.0
        world.set_weather(w)
        for _ in range(2):
            try:
                world.tick()
            except Exception:
                break
        return w
    except Exception as exc:
        print(f"[dressing] set_render_weather failed: {exc}")
        return world.get_weather()


def carla_sun_params(world, energy=4.5):
    """Read CARLA's sun direction so Blender can match it (direction + shadows)."""
    w = world.get_weather()
    alt = float(w.sun_altitude_angle)
    # Below the horizon → treat as a dim low sun so the scene stays readable.
    energy_eff = energy if alt > 3.0 else max(1.2, energy * 0.4)
    return {
        "azimuth_deg": float(w.sun_azimuth_angle),
        "altitude_deg": alt,
        "energy": energy_eff,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Ground fill
# ─────────────────────────────────────────────────────────────────────────────
def _polygon_centroid(pts):
    n = len(pts)
    return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)


def offset_polygon_outward(pts, dist):
    """Offset a polygon boundary outward by ``dist`` metres.

    Uses a proper edge-normal (mitred) buffer so every edge is pushed out by the
    same perpendicular distance — unlike a naive radial push from the centroid,
    which overshoots at the corners of elongated blocks and spills the ground
    onto the surrounding road. Falls back to the radial method if shapely is
    unavailable or the buffer degenerates."""
    if dist == 0:
        return list(pts)
    try:
        from shapely.geometry import Polygon
        from shapely import set_precision  # noqa: F401  (availability probe)
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        buffered = poly.buffer(dist, join_style=2, mitre_limit=2.0)  # 2 = mitre
        if buffered.is_empty:
            raise ValueError("empty buffer")
        if buffered.geom_type == "MultiPolygon":
            buffered = max(buffered.geoms, key=lambda g: g.area)
        coords = list(buffered.exterior.coords)[:-1]  # drop closing dup
        if len(coords) >= 3:
            return [(float(x), float(y)) for (x, y) in coords]
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"[dressing] shapely offset failed ({exc}); using radial fallback")
    if dist < 0:
        return list(pts)
    cx, cy = _polygon_centroid(pts)
    out = []
    for (x, y) in pts:
        vx, vy = x - cx, y - cy
        n = math.hypot(vx, vy) or 1.0
        out.append((x + vx / n * dist, y + vy / n * dist))
    return out


def build_ground_polygon(world_pts, gz, expand_m=0.0, lift=0.05,
                         color=None):
    """Sidecar entry describing a filled ground polygon covering a block.

    ``world_pts`` are (x,y) CARLA-world boundary coordinates (the block boundary,
    already inset from the road by the planner's shrink margin). We deliberately
    do NOT expand it outward: measurements show the planner's free-loop boundary
    already hugs some lanes to within ~1 m, so *any* outward push (mitre or round)
    drives the grass onto the driving surface — expanding by 3 m put 25% of all
    lane centres inside the grass. Because the ground renders as a single
    hole-less n-gon we cannot punch road holes, so the safe, spill-free choice is
    to keep the polygon exactly at the planner boundary (0% lane spill, no
    overlap between adjacent block grounds). It is only lifted a few cm above the
    road so it wins the depth-composite over CARLA's bare terrain."""
    poly = offset_polygon_outward(world_pts, expand_m) if expand_m else list(world_pts)
    return {
        "outer_loop": [{"x": float(x), "y": float(y)} for (x, y) in poly],
        "holes": [],
        "z": float(gz) + float(lift),
        "color": list(color) if color else GROUND_COLOR,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Road-clipped ground fill (grass reaches the curb; roads punched out as holes)
# ─────────────────────────────────────────────────────────────────────────────
def build_road_polygon(cmap, bbox=None, spacing=2.0, curb_margin=1.0):
    """Union of the driving-lane corridors as a single (multi)polygon in world
    XY, so it can be *subtracted* from an expanded ground fill.

    Each driving waypoint contributes a disc of radius ``lane_width/2 +
    curb_margin``; consecutive discs (``spacing`` < 2·radius) overlap into a
    continuous corridor whose union traces the whole road network. ``curb_margin``
    is the setback grass keeps from the lane edge (a visible curb strip, and a
    safety buffer against any waypoint jitter). Pass ``bbox`` =
    (minx, miny, maxx, maxy) to only include lanes near a region (much faster
    than the whole map). Returns a shapely geometry or ``None``."""
    try:
        from shapely.geometry import Point
        from shapely.ops import unary_union
    except Exception as exc:
        print(f"[dressing] shapely unavailable for road polygon ({exc})")
        return None
    discs = []
    for wp in cmap.generate_waypoints(spacing):
        if wp.lane_type != carla.LaneType.Driving:
            continue
        loc = wp.transform.location
        if bbox is not None and (loc.x < bbox[0] or loc.x > bbox[2] or
                                 loc.y < bbox[1] or loc.y > bbox[3]):
            continue
        hw = wp.lane_width / 2.0 + curb_margin
        discs.append(Point(loc.x, loc.y).buffer(hw, resolution=6))
    if not discs:
        return None
    road = unary_union(discs)
    return road


SURFACE_LANE_TYPES = ("Driving", "Sidewalk", "Shoulder", "Parking", "Biking", "Border", "Restricted",
                      "Median", "Bidirectional", "Stop", "Entry", "Exit", "OnRamp", "OffRamp")


GROUND_BELOW_ROAD = 0.2   # m: grass sits under the road surface, so CARLA's road always wins the depth test


def build_surface_polygon(cmap, spacing=2.0, curb_margin=-1.0, include_junctions=False):
    """Union of every paved lane CARLA meshes (driving lanes plus sidewalks, shoulders,
    parking, bike lanes, ...), offset by ``curb_margin`` (negative = shrink, so ground laid
    around it tucks slightly under the pavement edge and no sky gap is left along the curb).

    ``build_road_polygon`` only covers driving lanes, so ground built from it lies on top of
    sidewalks and shoulders at the same height, and the depth composite flickers between
    grass and pavement along the curb (a scalloped edge in street-level views). Lanes are
    traced as quads between consecutive waypoints' edge points (a union of discs leaves a
    scalloped outline). Generated OpenDRIVE maps only return driving waypoints from
    ``generate_waypoints``, so the other lanes are reached by walking sideways.

    Junction lanes are left out by default: CARLA meshes a junction as one smoothed surface
    that does not follow its turning lanes, so a hole cut along them shows sky at the corners.
    Ground laid ``GROUND_BELOW_ROAD`` under the road covers junctions instead."""
    try:
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
    except Exception as exc:
        print(f"[dressing] shapely unavailable for surface polygon ({exc})")
        return None
    wanted = {getattr(carla.LaneType, t) for t in SURFACE_LANE_TYPES if hasattr(carla.LaneType, t)}

    def edges(wp):
        loc, r = wp.transform.location, wp.transform.get_right_vector()
        h = wp.lane_width / 2.0
        return (loc.x - r.x * h, loc.y - r.y * h), (loc.x + r.x * h, loc.y + r.y * h)

    quads, seen = [], set()

    def add_strip(wp):
        key = (wp.road_id, wp.section_id, wp.lane_id, round(wp.s, 1))
        if key in seen:
            return
        seen.add(key)
        for nxt in wp.next(spacing) or []:
            if (nxt.lane_id * wp.lane_id < 0 and nxt.road_id == wp.road_id) or (nxt.is_junction and not include_junctions):
                continue
            (al, ar), (bl, br) = edges(wp), edges(nxt)
            q = Polygon([al, ar, br, bl])
            if not q.is_valid:
                q = q.buffer(0)
            if q.area > 0:
                quads.append(q)

    for wp in cmap.generate_waypoints(spacing):
        if wp.lane_type not in wanted or (wp.is_junction and not include_junctions):
            continue
        add_strip(wp)
        if wp.lane_type != carla.LaneType.Driving:
            continue
        for step in ("get_left_lane", "get_right_lane"):
            cur = wp
            for _ in range(8):                       # walk outward past shoulders to the sidewalk
                cur = getattr(cur, step)()
                if cur is None or cur.lane_type not in wanted:
                    break
                if cur.lane_type != carla.LaneType.Driving:
                    add_strip(cur)
    if not quads:
        return None
    # tiny positive buffer first welds neighbouring quads (float gaps along shared edges)
    surf = unary_union([q.buffer(0.05, join_style=2) for q in quads])
    return surf.buffer(curb_margin, join_style=2) if curb_margin else surf


def rebuild_ground_polygons(timeline, cmap, color=None):
    """Ground fill for a recorded background, rebuilt from each planned loop's boundary
    (``timeline[i]["loop_world"]``, as recorded by the background worker) with the current
    rules: paved non-junction lanes cut out, grass ``GROUND_BELOW_ROAD`` under the road."""
    import bg_asset_carla as B
    surface = build_surface_polygon(cmap)
    out = []
    for t in sorted(timeline, key=lambda x: x["loop_index"]):
        loop = [tuple(p) for p in t["loop_world"]]
        normalised, min_x, min_y = B._normalise_loop_for_planner(loop)
        boundary = [(px + min_x, py + min_y) for (px, py) in normalised]
        cx, cy = sum(p[0] for p in loop) / len(loop), sum(p[1] for p in loop) / len(loop)
        wp = cmap.get_waypoint(carla.Location(x=cx, y=cy, z=0.0), project_to_road=True)
        gz = wp.transform.location.z if wp else 0.0
        out.extend(build_ground_polygons(boundary, gz, road_polygon=surface, lift=-GROUND_BELOW_ROAD, color=color))
    return out


def cut_ground_polygons(ground_polys, surface, min_area=3.0):
    """Remove the paved surface from already-built sidecar ground polygons (used to re-render
    a recorded background whose ground was cut with the driving lanes only)."""
    if surface is None:
        return ground_polys
    from shapely.geometry import Polygon
    out = []
    for g in ground_polys:
        poly = Polygon([(p["x"], p["y"]) for p in g["outer_loop"]],
                       [[(p["x"], p["y"]) for p in h] for h in g.get("holes", []) if len(h) >= 3])
        rest = (poly if poly.is_valid else poly.buffer(0)).difference(surface)
        pieces = [rest] if rest.geom_type == "Polygon" else [x for x in getattr(rest, "geoms", []) if x.geom_type == "Polygon"]
        out.extend(_shapely_poly_to_sidecar(x, g.get("z", 0.0), 0.0, g.get("color")) for x in pieces if x.area >= min_area)
    return out


def _shapely_poly_to_sidecar(poly, gz, lift, color):
    """shapely Polygon → sidecar dict with an outer_loop + hole loops."""
    outer = list(poly.exterior.coords)[:-1]  # drop closing dup
    holes = []
    for ring in poly.interiors:
        h = list(ring.coords)[:-1]
        if len(h) >= 3:
            holes.append([{"x": float(x), "y": float(y)} for (x, y) in h])
    return {
        "outer_loop": [{"x": float(x), "y": float(y)} for (x, y) in outer],
        "holes": holes,
        "z": float(gz) + float(lift),
        "color": list(color) if color else GROUND_COLOR,
    }


def build_ground_polygons(world_pts, gz, cmap=None, road_polygon=None,
                          expand_m=8.0, curb_margin=1.0, lift=0.05,
                          color=None, min_area=3.0):
    """Grass ground fill that reaches the curb, with the road network punched
    out as polygon *holes* (so no grass ever covers a driving lane).

    Strategy: take the planner boundary, expand it outward by ``expand_m`` (now
    SAFE to over-expand, because roads are subtracted), then subtract the road
    corridor (``build_road_polygon``) so the grass stops ``curb_margin`` metres
    from every lane edge. The result can be a polygon with holes, or split into
    several polygons — hence this returns a *list* of sidecar dicts.

    Falls back to the single hole-less planner-boundary polygon (the previously
    verified spill-free behaviour) when shapely or a road polygon is
    unavailable. Returns ``list[dict]``."""
    try:
        from shapely.geometry import Polygon
    except Exception as exc:
        print(f"[dressing] shapely unavailable ({exc}); hole-less ground")
        return [build_ground_polygon(world_pts, gz, expand_m=0.0,
                                     lift=lift, color=color)]

    base = Polygon(world_pts)
    if not base.is_valid:
        base = base.buffer(0)
    region = (base.buffer(expand_m, join_style=2, mitre_limit=2.0)
              if expand_m else base)

    road = road_polygon
    if road is None and cmap is not None:
        b = region.bounds
        pad = expand_m + 5.0
        road = build_road_polygon(
            cmap, bbox=(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad),
            curb_margin=curb_margin)

    if road is None:
        # No road info → cannot safely expand; keep the spill-free boundary.
        return [build_ground_polygon(world_pts, gz, expand_m=0.0,
                                     lift=lift, color=color)]

    ground = region.difference(road)
    if ground.is_empty:
        ground = base

    if ground.geom_type == "Polygon":
        geoms = [ground]
    else:  # MultiPolygon / GeometryCollection
        geoms = [g for g in getattr(ground, "geoms", [])
                 if getattr(g, "geom_type", "") == "Polygon"]
    out = [_shapely_poly_to_sidecar(g, gz, lift, color)
           for g in geoms if g.area >= min_area]
    if not out:  # everything got clipped away → fall back to safe boundary
        out = [build_ground_polygon(world_pts, gz, expand_m=0.0,
                                    lift=lift, color=color)]
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Periphery-road tree line
# ─────────────────────────────────────────────────────────────────────────────
def find_outer_road_waypoints(cmap, spacing=4.0, edge_margin=14.0):
    """Identify the map's outer/periphery road.

    Samples every driving lane at ``spacing`` m, computes the map bounding box,
    and returns the waypoints whose distance to the nearest bbox edge is within
    ``edge_margin`` m — i.e. the outermost ring of road that bounds the map.
    Returns (outer_waypoints, (minx, miny, maxx, maxy))."""
    wps = cmap.generate_waypoints(spacing)
    drive = [w for w in wps if w.lane_type == carla.LaneType.Driving]
    if not drive:
        drive = wps
    xs = [w.transform.location.x for w in drive]
    ys = [w.transform.location.y for w in drive]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    outer = []
    for w in drive:
        x, y = w.transform.location.x, w.transform.location.y
        d_edge = min(x - minx, maxx - x, y - miny, maxy - y)
        if d_edge <= edge_margin:
            outer.append(w)
    return outer, (minx, miny, maxx, maxy)


def build_outer_tree_line(cmap, catalogue, spacing=11.0, offset=8.0,
                          edge_margin=14.0, sample=4.0):
    """Place a line of trees along the OUTER side of the periphery road.

    For every outer-road waypoint we step outward (away from the map centre,
    i.e. toward the map edge) past the road shoulder and drop a tree, cycling
    tree asset types for variety. Trees are spaced ~``spacing`` m apart and any
    candidate that still lands on a driving lane is skipped. Because the inner
    side of the periphery road is already filled by the block loops, an ego
    driving the periphery then sees assets on BOTH sides.

    Returns (glb_assets, placed_xy, bbox)."""
    from bg_asset_carla import resolve_glb_path  # lazy: avoid import cycle

    outer, bbox = find_outer_road_waypoints(cmap, sample, edge_margin)
    minx, miny, maxx, maxy = bbox
    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    # Only trees whose GLB actually exists: the catalogue lists procedural
    # assets that are not shipped, and placing one puts an unloadable path
    # into the Blender scene.
    tree_ids = [aid for aid, info in catalogue.items()
                if info.get("category") == "tree" and info.get("glb_path")
                and os.path.isfile(resolve_glb_path(info["glb_path"]))]
    if not tree_ids or not outer:
        return [], [], bbox

    placed = []
    glb = []
    i = 0
    sp2 = spacing * spacing
    for w in outer:
        loc = w.transform.location
        ox, oy = loc.x - cx, loc.y - cy
        n = math.hypot(ox, oy) or 1.0
        ox, oy = ox / n, oy / n
        lane_w = getattr(w, "lane_width", 3.5) or 3.5
        d = lane_w / 2.0 + offset
        tx, ty = loc.x + ox * d, loc.y + oy * d
        if any((tx - px) ** 2 + (ty - py) ** 2 < sp2 for px, py in placed):
            continue
        # Never sit on a driving lane.
        onroad = cmap.get_waypoint(carla.Location(x=tx, y=ty, z=loc.z),
                                   project_to_road=False,
                                   lane_type=carla.LaneType.Driving)
        if onroad is not None:
            continue
        aid = tree_ids[i % len(tree_ids)]
        info = catalogue[aid]
        ao = info.get("angle_offset", [0.0, 0.0, 0.0])
        glb.append({
            "asset_world_location": {
                "x": tx, "y": ty,
                "z": loc.z + float(info.get("z_offset", 0.0)),
            },
            "glb_path": resolve_glb_path(info["glb_path"]),
            "scale": float(info.get("scale", 1.0)),
            "roll_offset_deg": ao[0],
            "pitch_offset_deg": ao[1],
            "yaw_offset_deg": ao[2] + (i * 47 % 360),
        })
        placed.append((tx, ty))
        i += 1
    return glb, placed, bbox

"""
lane_table.py — the whole lane graph of a CARLA map as a compact text table for agents.

Planning agents used to discover the road network one tool call at a time (successors of a
lane, info on a road, ...), each call costing a full reasoning step, and they guessed lane ids
that did not exist: the GlobalRoutePlanner's compressed graph is keyed by (road, lane), merges
lane sections and leaves out lanes that run to a map edge. This builds the table from the map
itself, so every usable lane is listed with an id the tools accept.

    r<road>.s<section>.l<lane> "name" <type> <len>m (x,y)h<yaw> -> (x,y)h<yaw> [J<junction> <turn>]
        | next <ids> | left <id> | right <id>

  * coordinates are CARLA world metres, headings CARLA yaw in degrees (0 = +x, 90 = +y)
  * <turn> (junction lanes): straight / left / right / u-turn from the heading change
  * next: lanes this lane continues into; left/right: neighbour lane in the same direction
  * type: driving, sidewalk, shoulder, biking, parking

Maps whose table would exceed ``max_tokens`` are cropped to lanes within ``crop_radius`` m of
the given points (actor spawns), and the table says how many lanes were left out.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

LANE_TYPES = {"Driving": "driving", "Sidewalk": "sidewalk", "Shoulder": "shoulder", "Biking": "biking",
              "Parking": "parking", "Bidirectional": "driving"}


def lane_id(wp) -> str:
    return f"r{wp.road_id}.s{wp.section_id}.l{wp.lane_id}"


def _type(wp) -> Optional[str]:
    return LANE_TYPES.get(str(wp.lane_type))


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _road_names(wmap) -> Dict[int, str]:
    try:
        root = ET.fromstring(wmap.to_opendrive())
        return {int(r.get("id")): (r.get("name") or "") for r in root.findall("road")}
    except Exception:
        return {}


def build(wmap, step: float = 2.0) -> Dict[str, Dict[str, Any]]:
    """{lane id: {road, section, lane, name, type, length, entry, exit, junction, turn,
    next, left, right}} for every usable lane of the map."""
    import carla
    names = _road_names(wmap)
    groups: Dict[Tuple[int, int, int], List[Any]] = {}
    seen_s: Dict[Tuple[int, int, int], set] = {}

    def add(w):
        key = (w.road_id, w.section_id, w.lane_id)
        bucket = seen_s.setdefault(key, set())
        sk = round(w.s / step)
        if sk in bucket:
            return
        bucket.add(sk)
        groups.setdefault(key, []).append(w)

    for wp in wmap.generate_waypoints(step):
        if _type(wp) is None:
            continue
        add(wp)
        # generate_waypoints only yields driving lanes on generated maps: walk sideways to
        # pick up the sidewalks / shoulders / bike lanes pedestrians and cyclists use
        if wp.lane_type == carla.LaneType.Driving:
            for getter in ("get_left_lane", "get_right_lane"):
                cur = wp
                for _ in range(6):
                    try:
                        cur = getattr(cur, getter)()
                    except Exception:
                        cur = None
                    if cur is None or cur.lane_type == carla.LaneType.NONE:
                        break
                    if cur.lane_type != carla.LaneType.Driving and _type(cur) is not None:
                        add(cur)
    table: Dict[str, Dict[str, Any]] = {}
    for (road, section, lane), wps in groups.items():
        wps.sort(key=lambda w: w.s)
        if lane > 0:                      # positive lanes run against the reference line
            wps = wps[::-1]
        first, last = wps[0], wps[-1]
        nxt = set()
        for w in last.next(step) or []:
            if _type(w) is not None and (w.road_id, w.section_id, w.lane_id) != (road, section, lane):
                nxt.add(lane_id(w))
        if not nxt:
            # still inside this lane: step on until it changes (bounded)
            cur = last
            for _ in range(20):
                cand = cur.next(step) or []
                if not cand:
                    break
                others = [w for w in cand if (w.road_id, w.section_id, w.lane_id) != (road, section, lane)]
                if others:
                    nxt.update(lane_id(w) for w in others if _type(w) is not None)
                    break
                cur = cand[0]
        e0, e1 = first.transform, last.transform
        length = sum(a.transform.location.distance(b.transform.location) for a, b in zip(wps, wps[1:])) + step
        junction = first.get_junction().id if first.is_junction else None
        turn = None
        if junction is not None:
            d = _wrap(e1.rotation.yaw - e0.rotation.yaw)
            turn = "straight" if abs(d) < 30 else ("u-turn" if abs(d) > 150 else ("right" if d > 0 else "left"))

        def neighbour(fn):
            try:
                n = fn()
            except Exception:
                return None
            if n is None or _type(n) != _type(first) or (n.lane_id > 0) != (lane > 0) or n.road_id != road:
                return None
            return lane_id(n)
        table[f"r{road}.s{section}.l{lane}"] = {
            "road": road, "section": section, "lane": lane, "name": names.get(road, ""), "type": _type(first),
            "length": round(length, 1), "junction": junction, "turn": turn,
            "entry": (round(e0.location.x, 1), round(e0.location.y, 1), round(e0.rotation.yaw) % 360),
            "exit": (round(e1.location.x, 1), round(e1.location.y, 1), round(e1.rotation.yaw) % 360),
            "next": sorted(nxt),
            "left": neighbour(first.get_left_lane), "right": neighbour(first.get_right_lane),
        }
    return table


def _line(k: str, v: Dict[str, Any]) -> str:
    name = f' "{v["name"]}"' if v.get("name") else ""
    j = f" J{v['junction']} {v['turn']}" if v.get("junction") is not None else ""
    ex, ey, eh = v["entry"]
    xx, xy, xh = v["exit"]
    s = f"{k}{name} {v['type']} {v['length']:.0f}m ({ex:.0f},{ey:.0f})h{eh} -> ({xx:.0f},{xy:.0f})h{xh}{j}"
    extra = []
    if v["next"]:
        extra.append("next " + ", ".join(v["next"]))
    elif v["type"] == "driving":
        extra.append("next none (map edge)")
    if v.get("left"):
        extra.append("left " + v["left"])
    if v.get("right"):
        extra.append("right " + v["right"])
    return s + (" | " + " | ".join(extra) if extra else "")


def render(table: Dict[str, Dict[str, Any]], focus: Sequence[Tuple[float, float]] = (),
           max_tokens: int = 24000, crop_radius: float = 350.0) -> str:
    """The table as text, driving lanes first (road order), then the other lane types;
    cropped around ``focus`` points when it would exceed ``max_tokens`` (≈ chars / 3.5)."""
    def order(item):
        k, v = item
        return (v["type"] != "driving", v["junction"] is not None, v["road"], v["section"], v["lane"])
    items = sorted(table.items(), key=order)
    lines = [_line(k, v) for k, v in items]
    note = ""
    if sum(len(l) + 1 for l in lines) / 3.5 > max_tokens and focus:
        def near(v):
            return min(min(math.hypot(v["entry"][0] - fx, v["entry"][1] - fy),
                           math.hypot(v["exit"][0] - fx, v["exit"][1] - fy)) for fx, fy in focus) <= crop_radius
        kept = [(k, v) for k, v in items if near(v)]
        note = (f"(cropped: {len(kept)} of {len(items)} lanes within {crop_radius:.0f} m of the actors are listed; "
                f"use inspect_graph_node / find_nearby_nodes for others)\n")
        lines = [_line(k, v) for k, v in kept]
    junctions = sorted({v["junction"] for v in table.values() if v["junction"] is not None})
    head = (f"ROAD GRAPH — {len(table)} lanes ({sum(v['type'] == 'driving' for v in table.values())} driving), "
            f"{len(junctions)} junction(s). Format: id \"road name\" type length (entry x,y)h<yaw> -> (exit x,y)h<yaw> "
            f"[J<junction> turn] | next lanes | same-direction neighbour lanes. Ids are r<road>.s<section>.l<lane>; "
            f"CARLA metres and yaw degrees.\n")
    return head + note + "\n".join(lines)


def locate(table: Dict[str, Dict[str, Any]], wp) -> Dict[str, Any]:
    """Where a waypoint sits in the table: lane id and distance along the lane."""
    k = lane_id(wp)
    v = table.get(k)
    if v is None:
        return {"lane": k, "in_table": False}
    ex, ey, _ = v["entry"]
    loc = wp.transform.location
    return {"lane": k, "in_table": True, "from_entry_m": round(math.hypot(loc.x - ex, loc.y - ey), 1),
            "lane_length_m": v["length"]}

"""
placement_sites.py — a ready-made catalogue of where scenarios can happen on a loaded map, so the
AssetPlacerAgent picks a site instead of exploring the road graph tool call by tool call.

  sites(world, grp, signals_desc=None) → {"junctions": [...], "straight_roads": [...]}
  render(cat)                           → compact text for the placer prompt

Every location is given in the placer's own spawn fields (road_id, lane_id, section_id,
waypoint_index = index into the GlobalRoutePlanner edge path, one point per ~2 m).

Junctions list each approach lane: which way it travels, how its signal control looks, where the
other approaches are relative to it (left / right / opposite), the manoeuvres it can make and
where each leads, and spawn indices 15 / 30 / 50 m before the stop line. Straight roads list long,
nearly straight lanes with their same-direction and opposite-direction neighbours.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

try:
    import carla
except ImportError:            # offline tooling
    carla = None


def _yaw(wp) -> float:
    return wp.transform.rotation.yaw


def _wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _compass(yaw: float) -> str:
    # CARLA: +x east, +y south (map drawn north-up), yaw measured from +x towards +y
    return ["east", "south-east", "south", "south-west", "west", "north-west", "north", "north-east"][int(((yaw % 360) + 22.5) // 45) % 8]


def _turn(delta: float) -> str:
    if abs(delta) < 30:
        return "straight"
    if abs(delta) > 150:
        return "u-turn"
    return "right" if delta > 0 else "left"


def _edges(grp):
    for road_id, secs in grp._road_id_to_edge.items():
        for sec, lanes in secs.items():
            for lane_id, (n1, n2) in lanes.items():
                yield road_id, sec, lane_id, n1, n2, grp._graph.edges[n1, n2]


def _key(road, sec, lane) -> str:
    return f"r{road}.s{sec}.l{lane}"


def _xy(wp) -> List[float]:
    return [round(wp.transform.location.x, 1), round(wp.transform.location.y, 1)]


def sites(world, grp, signals_desc: Optional[Dict[str, Any]] = None, max_junctions: int = 8,
          max_roads: int = 10) -> Dict[str, Any]:
    controls = {}
    if signals_desc:
        for tl in signals_desc.get("traffic_lights", []):
            for k in tl.get("controls_lanes", []):
                controls[k] = f"traffic light (first green at {tl.get('first_green_s')} s)" if tl.get("first_green_s") is not None else "traffic light"
        for kind, label in (("stop_signs", "stop sign"), ("yield_signs", "yield sign")):
            for s in signals_desc.get(kind, []):
                for k in s.get("controls_lanes", []):
                    controls.setdefault(k, label)

    edges = list(_edges(grp))
    by_start, by_end = {}, {}
    for e in edges:
        by_start.setdefault(e[3], []).append(e)
        by_end.setdefault(e[4], []).append(e)

    def _len(e):
        path = e[5]["path"] or [e[5]["entry_waypoint"], e[5]["exit_waypoint"]]
        return sum(path[i].transform.location.distance(path[i + 1].transform.location) for i in range(len(path) - 1)), len(path)

    def back(edge, metres):
        """Spawn fields `metres` before the end of `edge`, walking back over straight-on predecessor lanes."""
        e, need = edge, metres
        for _ in range(8):
            length, n = _len(e)
            if need <= length:
                return f"{_key(e[0], e[1], e[2])} idx {max(0, n - 1 - int(round(need / 2.0)))}"
            preds = [q for q in by_end.get(e[3], []) if not q[5]["entry_waypoint"].is_junction
                     and abs(_wrap(_yaw(q[5]["exit_waypoint"]) - _yaw(e[5]["entry_waypoint"]))) < 30]
            if not preds:
                return None
            need -= length
            e = preds[0]
        return None

    junctions: Dict[int, Dict[str, Any]] = {}
    roads = []
    for road, sec, lane, n1, n2, data in edges:
        entry, exit_ = data["entry_waypoint"], data["exit_waypoint"]
        path = data["path"] or [entry, exit_]
        if entry.is_junction:
            continue
        length = sum(path[i].transform.location.distance(path[i + 1].transform.location) for i in range(len(path) - 1))
        # approach: its successors are junction connectors
        conns = [c for c in by_start.get(n2, []) if c[5]["entry_waypoint"].is_junction or (c[5]["path"] and c[5]["path"][0].is_junction)]
        if conns:
            j = (conns[0][5]["path"][0] if conns[0][5]["path"] else conns[0][5]["entry_waypoint"]).get_junction()
            if j is not None:
                J = junctions.setdefault(j.id, {"id": j.id, "center": [round(j.bounding_box.location.x, 1), round(j.bounding_box.location.y, 1)], "approaches": []})
                moves = []
                for c in conns:
                    cd = c[5]
                    d = _wrap(_yaw(cd["exit_waypoint"]) - _yaw(cd["entry_waypoint"]))
                    out = [o for o in by_start.get(c[4], []) if not o[5]["entry_waypoint"].is_junction]
                    moves.append({"turn": _turn(d), "via": _key(c[0], c[1], c[2]),
                                  "to": _key(out[0][0], out[0][1], out[0][2]) if out else None,
                                  "to_heading": _compass(_yaw(cd["exit_waypoint"]))})
                n = len(path)
                idx = {f"{m}m": b for m in (15, 30, 50) for b in [back((road, sec, lane, n1, n2, data), m)] if b}
                J["approaches"].append({"lane": _key(road, sec, lane), "road_id": road, "section_id": sec, "lane_id": lane,
                                        "travels": _compass(_yaw(exit_)), "yaw": _yaw(exit_), "stop_xy": _xy(exit_),
                                        "length_m": round(length), "n_points": n, "spawn_idx_before_stop": idx,
                                        "control": controls.get(_key(road, sec, lane), "none"),
                                        "moves": sorted(moves, key=lambda m: m["turn"])})

    # straight corridors: chains of non-junction lanes continuing straight on (grid maps split roads into short pieces)
    def straight_next(e):
        return [q for q in by_start.get(e[4], []) if not q[5]["entry_waypoint"].is_junction
                and abs(_wrap(_yaw(q[5]["entry_waypoint"]) - _yaw(e[5]["exit_waypoint"]))) < 10]

    def is_straight(e):
        path = e[5]["path"] or [e[5]["entry_waypoint"], e[5]["exit_waypoint"]]
        return max(abs(_wrap(_yaw(p) - _yaw(path[0]))) for p in path) < 10

    heads = [e for e in edges if not e[5]["entry_waypoint"].is_junction and is_straight(e)
             and not any(e in straight_next(q) for q in by_end.get(e[3], []) if not q[5]["entry_waypoint"].is_junction and is_straight(q))]
    seen = set()
    for e in heads:
        chain, total = [], 0.0
        while e is not None and (e[0], e[1], e[2]) not in seen and is_straight(e):
            seen.add((e[0], e[1], e[2]))
            length, n = _len(e)
            chain.append((e, round(total), n))
            total += length
            nxt = straight_next(e)
            e = nxt[0] if nxt else None
        if total < 50:
            continue
        first = chain[0][0]
        path = first[5]["path"] or [first[5]["entry_waypoint"]]
        mid = path[len(path) // 2]
        lane = first[2]
        same, opp, side = set(), set(), set()
        for getter in ("get_left_lane", "get_right_lane"):
            w, g = getattr(mid, getter)(), getter
            for _ in range(4):
                if w is None:
                    break
                t = str(w.lane_type)
                if t == "Driving":
                    (same if w.lane_id * lane > 0 else opp).add(w.lane_id)
                elif g == "get_right_lane" and w.lane_id * lane > 0:
                    side.add(t.lower())
                if w.lane_id * lane < 0:          # crossed the centre line: "left" flips
                    g = "get_right_lane" if getter == "get_left_lane" else "get_left_lane"
                w = getattr(w, g)()
        last = chain[-1][0]
        ends_junction = any(c[5]["entry_waypoint"].is_junction for c in by_start.get(last[4], []))
        roads.append({"lane": _key(first[0], first[1], first[2]), "road_id": first[0], "section_id": first[1], "lane_id": lane,
                      "travels": _compass(_yaw(mid)), "length_m": round(total),
                      "pieces": [f"{_key(c[0][0], c[0][1], c[0][2])} from {c[1]} m (idx 0..{c[2] - 1})" for c in chain],
                      "same_direction_lanes": sorted(same), "opposite_lanes": sorted(opp), "right_edge": sorted(side),
                      "start_xy": _xy(first[5]["entry_waypoint"]), "end_xy": _xy(last[5]["exit_waypoint"]),
                      "leads_to_junction": ends_junction})

    # relative position of the other approaches, from each approach's point of view
    for J in junctions.values():
        cx, cy = J["center"]
        for a in J["approaches"]:
            f = math.radians(a["yaw"])
            rel = {}
            for b in J["approaches"]:
                if b["road_id"] == a["road_id"]:
                    continue
                dx, dy = b["stop_xy"][0] - cx, b["stop_xy"][1] - cy
                ahead, right = dx * math.cos(f) + dy * math.sin(f), -dx * math.sin(f) + dy * math.cos(f)
                side = "opposite" if ahead > abs(right) else "right" if right > 0 and abs(right) >= ahead else "left" if abs(right) >= ahead else "behind"
                rel.setdefault(side, set()).add(b["road_id"])
            a["others"] = {k: sorted(v) for k, v in rel.items()}
        J["control"] = sorted({a["control"].split(" (")[0] for a in J["approaches"]})
        J["n_arms"] = len({a["road_id"] for a in J["approaches"]})

    js = sorted(junctions.values(), key=lambda J: ("traffic light" not in J["control"], -J["n_arms"], J["id"]))[:max_junctions]
    # prefer lanes with neighbours, long, two-way
    roads.sort(key=lambda r: (-(len(r["opposite_lanes"]) > 0), -len(r["same_direction_lanes"]), -r["length_m"]))
    return {"junctions": js, "straight_roads": roads[:max_roads]}


def render(cat: Dict[str, Any]) -> str:
    L = ["PLACEMENT SITES (precomputed from the map — pick one; spawn fields are ready to use; "
         "waypoint_index counts ~2 m per point from the lane start; lane key r<road>.s<section>.l<lane>; "
         "directions are map compass directions, relative sides are as seen by a driver on that approach):"]
    for J in cat["junctions"]:
        L.append(f"  JUNCTION {J['id']} at {J['center']}: {J['n_arms']} arms, control {', '.join(J['control'])}")
        for a in J["approaches"]:
            idx = ", ".join(f"{k} before stop = {v}" for k, v in a["spawn_idx_before_stop"].items())
            moves = "; ".join(f"{m['turn']} via {m['via']} → {m['to']} (heading {m['to_heading']})" for m in a["moves"])
            others = ", ".join(f"{k}: roads {v}" for k, v in a["others"].items())
            L.append(f"    approach {a['lane']} travelling {a['travels']}, {a['length_m']} m, control {a['control']}; {idx}; "
                     f"moves: {moves}; other arms {others}")
    if cat["straight_roads"]:
        L.append("  STRAIGHT CORRIDORS (≥50 m straight, possibly over several consecutive lanes; spawn on any piece):")
        for r in cat["straight_roads"]:
            L.append(f"    {r['lane']} travelling {r['travels']}, {r['length_m']} m [{'; '.join(r['pieces'][:6])}], "
                     f"same-direction lanes {r['same_direction_lanes'] or 'none'}, opposite lanes {r['opposite_lanes'] or 'none'}, "
                     f"right edge {', '.join(r['right_edge']) or 'none'}, {r['start_xy']}→{r['end_xy']}"
                     + (", ends at a junction" if r["leads_to_junction"] else ""))
    return "\n".join(L)

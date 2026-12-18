"""
xodr_markings.py — deterministic lane markings (OpenDRIVE <roadMark>) for a map.

A post-process on the final map.xodr, like xodr_signals. Every lane boundary of every
non-junction road gets a mark from these rules (US convention); junction connecting roads get
none. Lanes are listed inner→outer on each side; a lane's roadMark is its OUTER edge, the
center lane's is the line between the two directions.

  center line (two-way road)   ≥ 2 driving lanes in either direction → double solid yellow
                               1 + 1                                 → broken yellow
  center line (one-way road)   left edge of traffic                  → solid yellow
  driving | driving (same dir) broken white; solid white over the last APPROACH_M metres
                               before a junction the lanes drive into (no lane changes there)
  driving | anything else      solid white edge line (shoulder, parking, bike lane, curb)
  bike lane | outer            solid white
  sidewalk / shoulder / other  none

CARLA exposes the result per waypoint (``left_lane_marking`` / ``right_lane_marking``);
``road_marks.build_road_marks`` turns it into paint geometry for the Blender composite.

    python src/xodr_markings.py map.xodr [-o out.xodr]
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

APPROACH_M = 20.0
TRAFFIC = {"driving", "bidirectional", "entry", "exit", "onRamp", "offRamp"}
EDGE_NEIGHBOURS_WITH_LINE = {"shoulder", "parking", "biking", "border", "restricted", "stop", "median"}


def _lanes(sec, side) -> List[ET.Element]:
    return sorted(sec.findall(f"{side}/lane"), key=lambda l: abs(int(l.get("id"))))


def _set_marks(lane, marks: List[Tuple[float, str, str, float, str]]):
    """Replace a lane's roadMark children with ``marks`` [(sOffset, type, color, width, laneChange)]."""
    for rm in list(lane.findall("roadMark")):
        lane.remove(rm)
    kids = list(lane)
    pos = 0
    for i, k in enumerate(kids):
        if k.tag in ("link", "width", "border"):
            pos = i + 1
    for j, (so, typ, color, width, lc) in enumerate(marks):
        el = ET.Element("roadMark", {"sOffset": f"{so:.4f}", "type": typ, "weight": "standard", "color": color,
                                     "width": f"{width:.2f}", "laneChange": lc})
        lane.insert(pos + j, el)


def apply_markings(xodr_text: str) -> Tuple[str, Dict]:
    root = ET.fromstring(xodr_text)
    stats: Dict[str, int] = {}

    def count(key):
        stats[key] = stats.get(key, 0) + 1

    for road in root.findall("road"):
        in_junction = road.get("junction", "-1") != "-1"
        length = float(road.get("length"))
        link = road.find("link")
        junction_at = {"start": False, "end": False}
        for end, tag in (("start", "predecessor"), ("end", "successor")):
            el = link.find(tag) if link is not None else None
            junction_at[end] = el is not None and el.get("elementType") == "junction"
        secs = road.findall("lanes/laneSection")
        for si, sec in enumerate(secs):
            s0 = float(sec.get("s"))
            s1 = float(secs[si + 1].get("s")) if si + 1 < len(secs) else length
            left, right = _lanes(sec, "left"), _lanes(sec, "right")
            center = sec.find("center/lane")
            if in_junction:
                for lane in left + right + ([center] if center is not None else []):
                    _set_marks(lane, [(0.0, "none", "standard", 0.0, "none")])
                continue
            n_left = sum(1 for l in left if l.get("type") in TRAFFIC)
            n_right = sum(1 for l in right if l.get("type") in TRAFFIC)
            if center is not None:
                if n_left and n_right:
                    mark = ("solid solid", "yellow") if max(n_left, n_right) >= 2 else ("broken", "yellow")
                elif n_left or n_right:
                    mark = ("solid", "yellow")
                else:
                    mark = ("none", "standard")
                _set_marks(center, [(0.0, mark[0], mark[1], 0.12 if mark[0] != "none" else 0.0,
                                     "both" if mark[0] == "broken" else "none")])
                count(f"center:{mark[0]} {mark[1]}")
            for side, lanes in (("left", left), ("right", right)):
                # right lanes drive along +s (towards the road end), left lanes towards the start
                toward_end = side == "right"
                for i, lane in enumerate(lanes):
                    typ = lane.get("type")
                    outer = lanes[i + 1].get("type") if i + 1 < len(lanes) else None
                    if typ in TRAFFIC and outer in TRAFFIC:
                        marks = [(0.0, "broken", "white", 0.15, "both")]
                        # solid over the approach to a junction this lane drives into
                        if toward_end and junction_at["end"] and s1 > length - APPROACH_M:
                            cut = max(s0, length - APPROACH_M) - s0
                            marks = ([(0.0, "broken", "white", 0.15, "both")] if cut > 0.5 else []) + \
                                    [(cut if cut > 0.5 else 0.0, "solid", "white", 0.15, "none")]
                        elif not toward_end and junction_at["start"] and s0 < APPROACH_M:
                            cut = min(s1, APPROACH_M) - s0
                            marks = [(0.0, "solid", "white", 0.15, "none")] + \
                                    ([(cut, "broken", "white", 0.15, "both")] if cut < s1 - s0 - 0.5 else [])
                        count("lane divider")
                    elif typ in TRAFFIC:
                        marks = [(0.0, "solid", "white", 0.15, "none")]
                        count("edge line")
                    elif typ == "biking":
                        marks = [(0.0, "solid", "white", 0.15, "none")]
                    else:
                        marks = [(0.0, "none", "standard", 0.0, "none")]
                    _set_marks(lane, marks)
    return ET.tostring(root, encoding="unicode"), stats


def apply_markings_file(src: str, dst: Optional[str] = None) -> Dict:
    text, stats = apply_markings(open(src).read())
    with open(dst or src, "w") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n' + text)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("xodr")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    print(json.dumps(apply_markings_file(a.xodr, a.out or a.xodr.replace(".xodr", "_marked.xodr")), indent=1))


# ── speed limits ─────────────────────────────────────────────────────────────
# Chosen so the expert's target (0.72 x limit) lands on TF++'s target-speed classes
# [0, 4, 8, 10, 13.89, 16, 17.78, 20] m/s: 50 -> 10.0 (class 3), 70 -> 14.0 (class 4),
# 100 -> 20.0 (class 7). At 30/40/20/80 every label fell into the lowest three classes and
# fine-tuning unlearned the high-speed ones. Cornering is handled by cap_curve_speeds(), not here.
TOWN_KMH, MULTILANE_KMH, JUNCTION_KMH, HIGHWAY_KMH = 50.0, 70.0, 30.0, 100.0


def apply_speed_limits(xodr_text: str) -> Tuple[str, Dict]:
    """Deterministic per-road speed limits: two-lane town roads 50 km/h, roads with two or more
    lanes in a direction 70 km/h, junction connecting roads 30 km/h, motorway-typed roads 100 km/h.
    Written to every <road><type><speed> and every driving lane's <speed>; the data-collection
    expert and the executors read these (the generated maps used to carry 50 km/h everywhere,
    and the expert took junction turns at ~10 m/s)."""
    root = ET.fromstring(xodr_text)
    stats: Dict[str, int] = {}
    for road in root.findall("road"):
        typ = road.find("type")
        rtype = typ.get("type") if typ is not None else "town"
        if road.get("junction", "-1") != "-1":
            kmh = JUNCTION_KMH
        elif rtype == "motorway":
            kmh = HIGHWAY_KMH
        else:
            most = 0
            for sec in road.findall("lanes/laneSection"):
                for side in ("left", "right"):
                    most = max(most, sum(1 for l in sec.findall(f"{side}/lane") if l.get("type") in TRAFFIC))
            kmh = MULTILANE_KMH if most >= 2 else TOWN_KMH
        for t in road.findall("type"):
            sp = t.find("speed")
            if sp is None:
                sp = ET.SubElement(t, "speed")
            sp.set("max", f"{kmh:g}")
            sp.set("unit", "km/h")
        for lane in road.iter("lane"):
            for sp in lane.findall("speed"):
                sp.set("max", f"{kmh:.1f}")
                sp.set("unit", "km/h")
        stats[f"{kmh:g} km/h"] = stats.get(f"{kmh:g} km/h", 0) + 1
    return ET.tostring(root, encoding="unicode"), stats


def road_speed_limits(xodr_text: str) -> Dict[int, float]:
    """road id -> speed limit (km/h) from <road><type><speed>."""
    out = {}
    for road in ET.fromstring(xodr_text).findall("road"):
        sp = road.find("type/speed")
        if sp is not None:
            v, unit = float(sp.get("max")), sp.get("unit", "km/h")
            out[int(road.get("id"))] = v * 1.609 if unit == "mph" else v * 3.6 if unit == "m/s" else v
    return out

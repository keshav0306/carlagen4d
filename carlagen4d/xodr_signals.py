"""
xodr_signals.py — deterministic traffic lights, stop signs and yield signs for an OpenDRIVE map.

A post-process on the final map.xodr (works for maps from either map agent). CARLA reads the
same records its own towns use: ``<signal>`` inside a road's ``<signals>`` (type 1000001 =
traffic light, 206 = stop, 205 = yield), plus top-level ``<controller>`` groups referenced from
the ``<junction>`` so lights of one junction cycle together.

Rules, per junction (an "arm" is a non-junction road touching the junction; it is *inbound*
when it has driving lanes travelling into the junction):

  * ≤ 2 arms, or no two-way arm (ramp merges/diverges, interchange connectors) → nothing
  * 3 arms with a one-way arm (roundabout entry, one-way street crossing)     → yield on
    the inbound two-way arms
  * ≥ 4 arms, or 3 arms where an arm carries ≥ 2 inbound lanes (arterial)       → traffic
    lights on every inbound arm; nearly opposite arms share a controller phase
  * other 3-arm junctions                                                        → the two
    arms that line up are the through road; the remaining arm gets a stop sign (all three
    when none line up)

Signals sit ``SETBACK`` m before the junction on the inbound side, ``POLE_OFFSET`` m outside
the outermost lane of that side.

    python src/xodr_signals.py map.xodr [-o out.xodr]
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

SETBACK = 3.0          # m before the junction edge
POLE_OFFSET = 0.6      # m outside the last lane
OPPOSITE_DEG = 35.0    # arms whose inbound headings differ from 180° by less than this line up
TRAFFIC_LIGHT, STOP, YIELD = "1000001", "206", "205"


def _poly(el, ds):
    a, b, c, d = (float(el.get(k, 0)) for k in "abcd")
    return a + b * ds + c * ds * ds + d * ds ** 3


def _section_at(road, s):
    secs = road.findall("lanes/laneSection")
    cur = secs[0]
    for sec in secs:
        if float(sec.get("s")) <= s + 1e-6:
            cur = sec
    return cur


def _side_width(sec, side, s, only_types=None):
    """Summed width of one side's lanes at road coordinate ``s`` (lanes listed inner→outer)."""
    s0 = float(sec.get("s"))
    total = 0.0
    for lane in sec.findall(f"{side}/lane"):
        if only_types and lane.get("type") not in only_types:
            continue
        ws = lane.findall("width")
        if not ws:
            continue
        w = ws[0]
        for cand in ws:
            if float(cand.get("sOffset")) <= s - s0 + 1e-6:
                w = cand
        total += max(0.0, _poly(w, s - s0 - float(w.get("sOffset"))))
    return total


def _driving_ids(sec, side):
    return [int(l.get("id")) for l in sec.findall(f"{side}/lane") if l.get("type") == "driving"]


def _heading_at(road, s):
    geoms = road.findall("planView/geometry")
    g = geoms[0]
    for cand in geoms:
        if float(cand.get("s")) <= s + 1e-6:
            g = cand
    hdg, ds = float(g.get("hdg")), s - float(g.get("s"))
    arc, spiral = g.find("arc"), g.find("spiral")
    if arc is not None:
        hdg += float(arc.get("curvature")) * ds
    elif spiral is not None:
        k0, k1 = float(spiral.get("curvStart")), float(spiral.get("curvEnd"))
        length = float(g.get("length")) or 1.0
        hdg += k0 * ds + (k1 - k0) * ds * ds / (2 * length)
    return hdg


def plan_signals(root) -> List[Dict]:
    roads = {r.get("id"): r for r in root.findall("road")}
    plans = []
    for j in root.findall("junction"):
        jid = j.get("id")
        arms = []
        for rid, road in roads.items():
            if road.get("junction", "-1") != "-1":
                continue
            for end, tag in (("start", "predecessor"), ("end", "successor")):
                link = road.find(f"link/{tag}")
                if link is None or link.get("elementType") != "junction" or link.get("elementId") != jid:
                    continue
                length = float(road.get("length"))
                s = max(0.0, min(length, length - SETBACK if end == "end" else SETBACK))
                sec = _section_at(road, s)
                # right lanes (negative ids) run along +s; they enter at the road's end
                in_side, out_side = ("right", "left") if end == "end" else ("left", "right")
                inbound = _driving_ids(sec, in_side)
                outbound = _driving_ids(sec, out_side)
                h = _heading_at(road, s) + (0.0 if end == "end" else math.pi)   # direction of travel into the junction
                arms.append({"road": rid, "end": end, "s": s, "side": in_side, "inbound": inbound,
                             "outbound": outbound, "heading": h, "two_way": bool(inbound and outbound)})
        n = len(arms)
        if n <= 2 or not any(a["two_way"] for a in arms):
            continue
        inbound_arms = [a for a in arms if a["inbound"]]
        if not inbound_arms:
            continue
        one_way = any(not a["two_way"] for a in arms)
        arterial = any(len(a["inbound"]) >= 2 for a in arms)
        if n >= 4 or (n == 3 and arterial and not one_way):
            kind = TRAFFIC_LIGHT
            targets = inbound_arms
        elif n == 3 and one_way:
            kind = YIELD
            targets = [a for a in inbound_arms if a["two_way"]]
        else:
            kind = STOP
            through = _through_pair(arms)
            targets = [a for a in inbound_arms if through is None or a["road"] not in through]
        # phases: nearly opposite inbound arms share one controller
        groups: List[List[Dict]] = []
        for a in sorted(targets, key=lambda x: x["heading"] % (2 * math.pi)):
            for g in groups:
                if kind == TRAFFIC_LIGHT and len(g) == 1 and _opposite(g[0]["heading"], a["heading"]):
                    g.append(a)
                    break
            else:
                groups.append([a])
        plans.append({"junction": jid, "name": j.get("name"), "arms": n, "kind": kind,
                      "groups": [[{k: a[k] for k in ("road", "end", "s", "side", "inbound")} for a in g] for g in groups]})
    return plans


def _opposite(h1, h2):
    d = abs((h1 - h2 + math.pi) % (2 * math.pi) - math.pi)
    return abs(math.degrees(d) - 180.0) < OPPOSITE_DEG


def _through_pair(arms) -> Optional[Tuple[str, str]]:
    best, pair = None, None
    for i in range(len(arms)):
        for k in range(i + 1, len(arms)):
            d = abs((arms[i]["heading"] - arms[k]["heading"] + math.pi) % (2 * math.pi) - math.pi)
            dev = abs(math.degrees(d) - 180.0)
            if dev < OPPOSITE_DEG and (best is None or dev < best):
                best, pair = dev, (arms[i]["road"], arms[k]["road"])
    return pair


def add_signals(xodr_text: str) -> Tuple[str, Dict]:
    root = ET.fromstring(xodr_text)
    # idempotent: drop signals/controllers a previous pass added
    for road in root.findall("road"):
        sigs = road.find("signals")
        if sigs is not None:
            for sg in list(sigs):
                if sg.get("name", "").startswith("auto_"):
                    sigs.remove(sg)
    auto_ctrl = set()
    for c in list(root.findall("controller")):
        if c.get("name", "").startswith("auto_"):
            auto_ctrl.add(c.get("id"))
            root.remove(c)
    for j in root.findall("junction"):
        for c in list(j.findall("controller")):
            if c.get("id") in auto_ctrl:
                j.remove(c)

    roads = {r.get("id"): r for r in root.findall("road")}
    plans = plan_signals(root)
    used = set()
    for el in root.iter():
        if el.get("id", "").lstrip("-").isdigit():
            used.add(int(el.get("id")))
    next_id = [max(used | {0}) + 1000]

    def new_id():
        next_id[0] += 1
        return str(next_id[0])

    counts = {"traffic_lights": 0, "stop_signs": 0, "yield_signs": 0}
    controllers = []
    for plan in plans:
        jel = next(j for j in root.findall("junction") if j.get("id") == plan["junction"])
        for seq, group in enumerate(plan["groups"]):
            ctrl_signals = []
            for arm in group:
                road = roads[arm["road"]]
                sec = _section_at(road, arm["s"])
                width = _side_width(sec, arm["side"], arm["s"])
                t = -(width + POLE_OFFSET) if arm["side"] == "right" else (width + POLE_OFFSET)
                ids = arm["inbound"]
                sigs = road.find("signals")
                if sigs is None:
                    sigs = ET.SubElement(road, "signals")
                sid = new_id()
                light = plan["kind"] == TRAFFIC_LIGHT
                name = {TRAFFIC_LIGHT: "auto_Signal_3Light_Post01", STOP: "auto_Sign_Stop", YIELD: "auto_Sign_Yield"}[plan["kind"]]
                sig = ET.SubElement(sigs, "signal", {
                    "name": name, "id": sid, "s": f"{arm['s']:.4f}", "t": f"{t:.4f}", "zOffset": "0.0",
                    # CARLA's stop/yield meshes face along +heading of the signal: turn them to
                    # face the approaching traffic (the traffic-light actor already does)
                    "hOffset": "0.0" if light else f"{math.pi:.6f}", "roll": "0.0", "pitch": "0.0",
                    "orientation": "+" if arm["side"] == "right" else "-",
                    "dynamic": "yes" if light else "no", "country": "OpenDRIVE", "type": plan["kind"],
                    "subtype": "-1", "value": "-1", "text": "", "height": "1.16" if light else "1.0",
                    "width": "0.52" if light else "0.97"})
                ET.SubElement(sig, "validity", {"fromLane": str(min(ids, key=abs)), "toLane": str(max(ids, key=abs))})
                ctrl_signals.append(sid)
                counts[{TRAFFIC_LIGHT: "traffic_lights", STOP: "stop_signs", YIELD: "yield_signs"}[plan["kind"]]] += 1
            if plan["kind"] == TRAFFIC_LIGHT:
                cid = new_id()
                controllers.append((cid, seq, ctrl_signals))
                ET.SubElement(jel, "controller", {"id": cid, "type": "0", "sequence": str(seq)})
    # top-level controllers go after the roads, before the junctions (as in CARLA's towns)
    first_junction = next((i for i, el in enumerate(list(root)) if el.tag == "junction"), len(root))
    for k, (cid, seq, sids) in enumerate(controllers):
        c = ET.Element("controller", {"name": f"auto_ctrl{cid}", "id": cid, "sequence": str(seq)})
        for sid in sids:
            ET.SubElement(c, "control", {"signalId": sid, "type": "0"})
        root.insert(first_junction + k, c)
    summary = dict(counts, junctions=[dict({k: p[k] for k in ("junction", "name", "arms", "kind")}, phases=len(p["groups"]))
                                      for p in plans])
    return ET.tostring(root, encoding="unicode"), summary


def add_signals_file(src: str, dst: Optional[str] = None) -> Dict:
    text, summary = add_signals(open(src).read())
    with open(dst or src, "w") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n' + text)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("xodr")
    ap.add_argument("-o", "--out")
    a = ap.parse_args()
    s = add_signals_file(a.xodr, a.out or a.xodr.replace(".xodr", "_signals.xodr"))
    print(json.dumps({k: v for k, v in s.items() if k != "junctions"}), f"{len(s['junctions'])} junction(s) signed")

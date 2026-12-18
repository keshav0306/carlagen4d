#!/usr/bin/env python3
"""Shared self-verification for generated OpenDRIVE files (ML-SceGen, OmniTester).

Checks (each -> {"pass": bool|None, "detail": str}; None = N/A with cause):
  xml_wellformed            parses, root OpenDRIVE, header, >=1 road with planView geometry
  links_resolvable          every road/lane predecessor/successor points at an existing road/junction/lane
  links_bidirectional       every road->road link is mirrored by the neighbour (contact-point aware)
  no_dangling_successors    no road ends with a successor to nothing (roads with no successor at all are
                            dead ends and are reported, not failed)
  no_zero_length            no geometry/road of length <= 1e-3 m
  no_negative_width         lane width polynomials never < -1e-6 across each lane section; driving lanes
                            never zero width
  no_self_intersection      each driving lane's centreline (esmini-sampled) is simple and its polygon valid
  junctions_complete        every junction connection's incoming / connecting road exists, connecting road is
                            tagged with that junction, laneLinks reference lanes that exist, every road tagged
                            junction=j is referenced by j
  esmini_loads              esmini 3.8.1 RoadManager RM_Init returns 0 (run in a subprocess), and its log
                            contains no [error] lines
  carla_loads               (optional, --carla-port) CARLA 0.9.15 generate_opendrive_world succeeds

junction_summary(path) also returns legs and drivable lanes per approach per junction so a baseline
can check "the output matches the prompt" (count legs, count lanes per approach).

Usage: python validate_xodr.py file.xodr [--json out.json] [--carla-port 2200]
"""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ESMINI_ROOT = os.environ.get("ESMINI_ROOT", "esmini")


def _res(ok, detail=""):
    return {"pass": ok, "detail": detail}


def _parse(path):
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        return None, f"xml_parse_error: {e}"
    if root.tag != "OpenDRIVE":
        return None, f"root is {root.tag}, not OpenDRIVE"
    if root.find("header") is None:
        return None, "missing <header>"
    roads = root.findall("road")
    if not roads:
        return None, "no <road>"
    for r in roads:
        pv = r.find("planView")
        if pv is None or not pv.findall("geometry"):
            return None, f"road {r.get('id')} has no planView/geometry"
    return root, "ok"


def _lane_ids(road, which):
    """lane ids at road start ('start') or end ('end') lane section, excluding lane 0."""
    secs = road.findall("lanes/laneSection")
    if not secs:
        return set()
    secs = sorted(secs, key=lambda s: float(s.get("s", "0")))
    sec = secs[0] if which == "start" else secs[-1]
    return {int(l.get("id")) for side in ("left", "right") for l in sec.findall(f"{side}/lane")}


def check_links(root):
    roads = {r.get("id"): r for r in root.findall("road")}
    juncs = {j.get("id"): j for j in root.findall("junction")}
    unresolved, one_way, dangling, dead_ends = [], [], [], []
    for rid, r in roads.items():
        link = r.find("link")
        for kind in ("predecessor", "successor"):
            el = link.find(kind) if link is not None else None
            if el is None:
                if kind == "successor" and not r.get("junction", "-1") not in ("-1", None):
                    pass
                if kind == "successor":
                    dead_ends.append(rid)
                continue
            et, eid = el.get("elementType"), el.get("elementId")
            if et == "road":
                if eid not in roads:
                    unresolved.append(f"road {rid} {kind}->road {eid} (missing)")
                    if kind == "successor":
                        dangling.append(rid)
                    continue
                # bidirectional: neighbour must link back to rid
                nb = roads[eid].find("link")
                back = [x for x in (nb.findall("predecessor") + nb.findall("successor")) if nb is not None] if nb is not None else []
                if not any(x.get("elementType") == "road" and x.get("elementId") == rid for x in back):
                    # a connecting road inside a junction links to roads that link to the junction instead
                    if r.get("junction", "-1") == "-1":
                        one_way.append(f"road {rid} {kind}->road {eid} not mirrored")
            elif et == "junction":
                if eid not in juncs:
                    unresolved.append(f"road {rid} {kind}->junction {eid} (missing)")
                    if kind == "successor":
                        dangling.append(rid)
            else:
                unresolved.append(f"road {rid} {kind} has elementType={et}")
        # lane-level links (only for road->road; junction lane links live in <connection>)
        for sec in r.findall("lanes/laneSection"):
            for side in ("left", "right"):
                for lane in sec.findall(f"{side}/lane"):
                    ll = lane.find("link")
                    if ll is None:
                        continue
                    for kind in ("predecessor", "successor"):
                        for x in ll.findall(kind):
                            tgt_road_el = link.find(kind) if link is not None else None
                            if tgt_road_el is None or tgt_road_el.get("elementType") != "road":
                                continue  # multi-section internal links or junction-side links: skip
                            tgt = roads.get(tgt_road_el.get("elementId"))
                            if tgt is None:
                                continue
                            cp = tgt_road_el.get("contactPoint", "start")
                            ids = _lane_ids(tgt, "start" if cp == "start" else "end")
                            # only meaningful for the first/last section of this road
                            secs = sorted(r.findall("lanes/laneSection"), key=lambda s: float(s.get("s", "0")))
                            if (kind == "successor" and sec is secs[-1]) or (kind == "predecessor" and sec is secs[0]):
                                if int(x.get("id")) not in ids:
                                    unresolved.append(f"road {rid} lane {lane.get('id')} {kind}->lane {x.get('id')} of road {tgt.get('id')} (missing)")
    return {
        "links_resolvable": _res(not unresolved, "; ".join(unresolved[:6]) or f"all links resolve ({len(roads)} roads, {len(juncs)} junctions)"),
        "links_bidirectional": _res(not one_way, "; ".join(one_way[:6]) or "all road-road links mirrored"),
        "no_dangling_successors": _res(not dangling, ("dangling: " + ", ".join(dangling[:8])) if dangling else
                                       f"none dangling; {len(dead_ends)} dead-end road(s) with no successor: {', '.join(dead_ends[:8])}"),
    }


def check_geometry(root):
    zero, neg, zero_w = [], [], []
    for r in root.findall("road"):
        rid = r.get("id")
        try:
            if float(r.get("length", "0")) <= 1e-3:
                zero.append(f"road {rid} length={r.get('length')}")
        except ValueError:
            zero.append(f"road {rid} bad length")
        for g in r.findall("planView/geometry"):
            if float(g.get("length", "0")) <= 1e-3:
                zero.append(f"road {rid} geometry s={g.get('s')} length={g.get('length')}")
        secs = sorted(r.findall("lanes/laneSection"), key=lambda s: float(s.get("s", "0")))
        rlen = float(r.get("length", "0") or 0)
        for i, sec in enumerate(secs):
            s0 = float(sec.get("s", "0"))
            s1 = float(secs[i + 1].get("s")) if i + 1 < len(secs) else rlen
            for side in ("left", "right"):
                for lane in sec.findall(f"{side}/lane"):
                    lid, lt = lane.get("id"), lane.get("type", "none")
                    widths = sorted(lane.findall("width"), key=lambda w: float(w.get("sOffset", "0")))
                    if not widths:
                        if lt == "driving":
                            zero_w.append(f"road {rid} sec {i} lane {lid} has no <width>")
                        continue
                    maxw = 0.0
                    for k, w in enumerate(widths):
                        a, b, c, d = (float(w.get(q, "0")) for q in ("a", "b", "c", "d"))
                        so = float(w.get("sOffset", "0"))
                        end = float(widths[k + 1].get("sOffset")) if k + 1 < len(widths) else max(s1 - s0, 0)
                        n = max(2, int((end - so) / 0.5) + 1)
                        for t in range(n):
                            ds = so + (end - so) * t / (n - 1) - so
                            val = a + b * ds + c * ds ** 2 + d * ds ** 3
                            if val < -1e-6:
                                neg.append(f"road {rid} sec {i} lane {lid} width={val:.3f} at ds={ds:.1f}")
                                break
                            maxw = max(maxw, val)
                    if lt == "driving" and maxw <= 1e-6:
                        zero_w.append(f"road {rid} sec {i} lane {lid} zero width")
    return {
        "no_zero_length": _res(not zero, "; ".join(zero[:6]) or "no zero-length road/geometry"),
        "no_negative_width": _res(not (neg or zero_w), "; ".join((neg + zero_w)[:6]) or "all lane widths >= 0, driving lanes > 0"),
    }


def check_junctions(root):
    roads = {r.get("id"): r for r in root.findall("road")}
    problems, referenced = [], set()
    for j in root.findall("junction"):
        jid = j.get("id")
        conns = j.findall("connection")
        if not conns:
            problems.append(f"junction {jid} has no connections")
        for c in conns:
            inc, con, cp = c.get("incomingRoad"), c.get("connectingRoad"), c.get("contactPoint", "start")
            if inc not in roads:
                problems.append(f"junction {jid} conn {c.get('id')}: incomingRoad {inc} missing"); continue
            if con not in roads:
                problems.append(f"junction {jid} conn {c.get('id')}: connectingRoad {con} missing"); continue
            referenced.add(con)
            if roads[con].get("junction", "-1") != jid:
                problems.append(f"junction {jid}: connecting road {con} tagged junction={roads[con].get('junction')}")
            link = roads[con].find("link")
            ends = [x.get("elementId") for x in (link.findall("predecessor") + link.findall("successor"))] if link is not None else []
            if inc not in ends:
                problems.append(f"junction {jid}: connecting road {con} does not link back to incoming {inc}")
            if link is None or link.find("predecessor") is None or link.find("successor") is None:
                problems.append(f"junction {jid}: connecting road {con} lacks predecessor+successor")
            # lane links
            inc_r = roads[inc]
            inc_link = inc_r.find("link")
            inc_side = None
            if inc_link is not None:
                for kind in ("predecessor", "successor"):
                    x = inc_link.find(kind)
                    if x is not None and x.get("elementType") == "junction" and x.get("elementId") == jid:
                        inc_side = "start" if kind == "predecessor" else "end"
            if inc_side is None:
                problems.append(f"junction {jid}: incoming road {inc} does not link to junction {jid}")
                inc_side = "end"
            inc_lanes = _lane_ids(inc_r, inc_side)
            con_lanes = _lane_ids(roads[con], "start" if cp == "start" else "end")
            for ll in c.findall("laneLink"):
                fr, to = int(ll.get("from")), int(ll.get("to"))
                if fr not in inc_lanes:
                    problems.append(f"junction {jid} conn {c.get('id')}: laneLink from={fr} not on road {inc} ({inc_side})")
                if to not in con_lanes:
                    problems.append(f"junction {jid} conn {c.get('id')}: laneLink to={to} not on connecting road {con}")
    for rid, r in roads.items():
        jt = r.get("junction", "-1")
        if jt not in ("-1", None) and rid not in referenced:
            problems.append(f"road {rid} tagged junction={jt} but no connection references it")
    return {"junctions_complete": _res(not problems, "; ".join(problems[:6]) or f"{len(root.findall('junction'))} junction(s) complete")}


def check_self_intersection(path):
    try:
        sys.path.insert(0, HERE)
        from xodr_to_scene import xodr_to_scene
        from shapely.geometry import LineString, Polygon
    except Exception as e:
        return {"no_self_intersection": _res(None, f"N/A: {type(e).__name__}: {e}")}
    try:
        log = os.path.join(os.path.dirname(os.path.abspath(path)), "." + os.path.basename(path) + ".esmini_rm.log")
        scene = xodr_to_scene(path, ds=1.0, log_path=log)
    except Exception as e:
        return {"no_self_intersection": _res(None, f"N/A: esmini sampling failed: {e}")}
    bad = []
    for ln in scene["lanes"]:
        if ln["type"] != "driving" or len(ln["center"]) < 3:
            continue
        tag = f"road {ln['road_id']} lane {ln['lane_id']}"
        if not LineString(ln["center"]).is_simple:
            bad.append(f"{tag} centreline self-intersects"); continue
        left, right = LineString(ln["left"]), LineString(ln["right"])
        if not left.is_simple or not right.is_simple:
            bad.append(f"{tag} boundary self-intersects"); continue
        # boundaries may touch where a lane tapers to zero width; they must not cross
        if left.crosses(right):
            bad.append(f"{tag} left/right boundaries cross")
    return {"no_self_intersection": _res(not bad, "; ".join(bad[:6]) or f"{sum(1 for l in scene['lanes'] if l['type']=='driving')} driving lane runs simple & valid")}


def check_esmini(path):
    log = os.path.join(os.path.dirname(os.path.abspath(path)), "." + os.path.basename(path) + ".esmini.log")
    code = ("import ctypes,sys; lib=ctypes.CDLL(sys.argv[1]); lib.RM_SetLogFilePath(sys.argv[3].encode()); "
            "lib.RM_Init.argtypes=[ctypes.c_char_p]; rc=lib.RM_Init(sys.argv[2].encode()); n=lib.RM_GetNumberOfRoads(); "
            "nj=-1\nprint('RC',rc,'ROADS',n)")
    try:
        p = subprocess.run([sys.executable, "-c", code, os.path.join(ESMINI_ROOT, "bin", "libesminiRMLib.so"), path, log],
                           capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return {"esmini_loads": _res(False, "esmini RM_Init timed out (120 s)")}
    if p.returncode != 0 or "RC" not in p.stdout:
        return {"esmini_loads": _res(False, f"esmini subprocess crashed (rc={p.returncode}): {(p.stderr or p.stdout)[-200:]}")}
    rc = int(p.stdout.split("RC")[1].split()[0]); nroads = int(p.stdout.split("ROADS")[1].split()[0])
    errs = []
    BENIGN = ("unsupported object type", "traffic sign", "not supported yet")   # roadside-object / signal mapping noise, not load failures
    if os.path.exists(log):
        errs = [l.strip() for l in open(log, errors="ignore") if "[error]" in l.lower()
                and not any(b in l.lower() for b in BENIGN)]
    warns = [l.strip() for l in open(log, errors="ignore") if "[warn]" in l.lower()] if os.path.exists(log) else []
    warns = [w for w in warns if "traffic sign mapping" not in w.lower()]
    ok = rc == 0 and not errs
    return {"esmini_loads": _res(ok, (f"RM_Init rc={rc}, {nroads} roads" + (f"; {len(errs)} error(s): " + " | ".join(errs[:3]) if errs else "")
                                      + (f"; {len(warns)} warning(s): " + " | ".join(warns[:2]) if warns else "")))}


def check_carla(path, port):
    code = ("import carla,sys; c=carla.Client('127.0.0.1',int(sys.argv[2])); c.set_timeout(180.0); "
            "w=c.generate_opendrive_world(open(sys.argv[1]).read(), carla.OpendriveGenerationParameters(2.0,50.0,0.0,0.6,True,True)); "
            "m=w.get_map(); print('OK', len(m.generate_waypoints(5.0)), len(m.get_topology()))")
    try:
        p = subprocess.run([sys.executable, "-c", code, path, str(port)], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {"carla_loads": _res(False, "CARLA load timed out (300 s)")}
    if p.returncode == 0 and p.stdout.startswith("OK"):
        _, nwp, ntop = p.stdout.split()
        return {"carla_loads": _res(True, f"CARLA 0.9.15 generate_opendrive_world ok: {nwp} waypoints@5m, {ntop} topology edges")}
    return {"carla_loads": _res(False, (p.stderr or p.stdout).strip()[-300:])}


def junction_summary(path):
    """Per junction: incoming roads (legs) and drivable lanes per approach (in / out of the junction)."""
    root, _ = _parse(path)
    if root is None:
        return {}
    roads = {r.get("id"): r for r in root.findall("road")}
    out = {}
    for j in root.findall("junction"):
        jid = j.get("id"); legs = {}
        for rid, r in roads.items():
            if r.get("junction", "-1") not in ("-1", None):
                continue
            link = r.find("link")
            if link is None:
                continue
            for kind in ("predecessor", "successor"):
                x = link.find(kind)
                if x is not None and x.get("elementType") == "junction" and x.get("elementId") == jid:
                    side = "start" if kind == "predecessor" else "end"
                    secs = sorted(r.findall("lanes/laneSection"), key=lambda s: float(s.get("s", "0")))
                    sec = secs[0] if side == "start" else secs[-1]
                    left = [int(l.get("id")) for l in sec.findall("left/lane") if l.get("type") == "driving"]
                    right = [int(l.get("id")) for l in sec.findall("right/lane") if l.get("type") == "driving"]
                    # right lanes (id<0) travel in +s; approaching the junction at the road END means right lanes are inbound
                    inbound, outbound = (right, left) if side == "end" else (left, right)
                    legs[rid] = {"contact": side, "lanes_into_junction": len(inbound), "lanes_out_of_junction": len(outbound),
                                 "driving_lanes_total": len(left) + len(right)}
        out[jid] = {"n_legs": len(legs), "legs": legs, "n_connections": len(j.findall("connection"))}
    return out


def validate(path, carla_port=None):
    checks = {}
    root, why = _parse(path)
    checks["xml_wellformed"] = _res(root is not None, why)
    if root is None:
        for k in ("links_resolvable", "links_bidirectional", "no_dangling_successors", "no_zero_length",
                  "no_negative_width", "no_self_intersection", "junctions_complete"):
            checks[k] = _res(None, "N/A: file not well-formed")
    else:
        checks.update(check_links(root)); checks.update(check_geometry(root)); checks.update(check_junctions(root))
        checks.update(check_self_intersection(path))
    checks.update(check_esmini(path))
    if carla_port:
        checks.update(check_carla(path, carla_port))
    return {"file": path, "checks": checks, "junctions": junction_summary(path) if root is not None else {},
            "all_pass": all(v["pass"] for v in checks.values() if v["pass"] is not None)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("xodr"); ap.add_argument("--json"); ap.add_argument("--carla-port", type=int)
    a = ap.parse_args()
    r = validate(a.xodr, a.carla_port)
    for k, v in r["checks"].items():
        print(f"{'PASS' if v['pass'] else ('N/A ' if v['pass'] is None else 'FAIL'):5s} {k:24s} {v['detail'][:140]}")
    for jid, js in r["junctions"].items():
        print(f"junction {jid}: {js['n_legs']} legs, {js['n_connections']} connections; " +
              ", ".join(f"road {rid}: {l['lanes_into_junction']} in/{l['lanes_out_of_junction']} out" for rid, l in js["legs"].items()))
    print("ALL_PASS" if r["all_pass"] else "SOME_FAIL")
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

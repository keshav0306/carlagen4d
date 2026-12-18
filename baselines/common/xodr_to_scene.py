#!/usr/bin/env python3
"""OpenDRIVE (.xodr) -> shared scene JSON, using esmini's RoadManager library as
the geometry engine (the same parser that validates the file), so a lane that
renders is a lane esmini actually resolved.

Usage: python xodr_to_scene.py in.xodr out.json [--ds 1.0]
"""
from __future__ import annotations
import argparse, ctypes, json, math, os, sys
import xml.etree.ElementTree as ET

ESMINI_ROOT = os.environ.get("ESMINI_ROOT", "esmini")
RMLIB = os.path.join(ESMINI_ROOT, "bin", "libesminiRMLib.so")
ID_UNDEFINED = 0xFFFFFFFF


class RM_PositionData(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("z", ctypes.c_double),
                ("h", ctypes.c_double), ("p", ctypes.c_double), ("r", ctypes.c_double),
                ("hRelative", ctypes.c_double), ("roadId", ctypes.c_uint32),
                ("junctionId", ctypes.c_uint32), ("laneId", ctypes.c_int),
                ("laneOffset", ctypes.c_double), ("s", ctypes.c_double)]


def load_rm(log_path: str | None = None):
    lib = ctypes.CDLL(RMLIB)
    lib.RM_SetLogFilePath.argtypes = [ctypes.c_char_p]
    lib.RM_Init.argtypes = [ctypes.c_char_p]; lib.RM_Init.restype = ctypes.c_int
    lib.RM_Close.restype = ctypes.c_int
    lib.RM_GetNumberOfRoads.restype = ctypes.c_int
    lib.RM_GetIdOfRoadFromIndex.argtypes = [ctypes.c_uint]; lib.RM_GetIdOfRoadFromIndex.restype = ctypes.c_uint32
    lib.RM_GetRoadIdString.argtypes = [ctypes.c_uint32]; lib.RM_GetRoadIdString.restype = ctypes.c_char_p
    lib.RM_GetRoadLength.argtypes = [ctypes.c_uint32]; lib.RM_GetRoadLength.restype = ctypes.c_double
    lib.RM_GetRoadNumberOfLanes.argtypes = [ctypes.c_uint32, ctypes.c_double, ctypes.c_int]; lib.RM_GetRoadNumberOfLanes.restype = ctypes.c_int
    lib.RM_GetLaneIdByIndex.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]; lib.RM_GetLaneIdByIndex.restype = ctypes.c_int
    lib.RM_CreatePosition.restype = ctypes.c_int
    lib.RM_SetLanePosition.argtypes = [ctypes.c_int, ctypes.c_uint32, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_bool]; lib.RM_SetLanePosition.restype = ctypes.c_int
    lib.RM_GetPositionData.argtypes = [ctypes.c_int, ctypes.POINTER(RM_PositionData)]; lib.RM_GetPositionData.restype = ctypes.c_int
    lib.RM_GetLaneWidthByRoadId.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double)]; lib.RM_GetLaneWidthByRoadId.restype = ctypes.c_int
    if log_path:
        lib.RM_SetLogFilePath(log_path.encode())
    return lib


def _lane_types_from_xml(xodr_path):
    """(road_id_str) -> list of (s0, {lane_id: type}) per laneSection, so lane types
    come from the file itself rather than from esmini's enum."""
    out = {}
    root = ET.parse(xodr_path).getroot()
    for road in root.findall("road"):
        secs = []
        for sec in road.findall("lanes/laneSection"):
            s0 = float(sec.get("s", "0"))
            types = {}
            for side in ("left", "center", "right"):
                for lane in sec.findall(f"{side}/lane"):
                    types[int(lane.get("id"))] = lane.get("type", "none")
            secs.append((s0, types))
        secs.sort()
        out[road.get("id")] = secs
    return out


def _lane_type(secs, s, lane_id):
    cur = None
    for s0, types in secs:
        if s0 <= s + 1e-9:
            cur = types
        else:
            break
    return (cur or {}).get(lane_id, "none")


def xodr_to_scene(xodr_path: str, ds: float = 1.0, log_path: str | None = None) -> dict:
    lib = load_rm(log_path)
    rc = lib.RM_Init(xodr_path.encode())
    if rc != 0:
        raise RuntimeError(f"esmini RM_Init failed (rc={rc}) for {xodr_path}")
    types_by_road = _lane_types_from_xml(xodr_path)
    lanes, ref_lines = [], []
    handle = lib.RM_CreatePosition()
    pd = RM_PositionData()
    width = ctypes.c_double()
    lane_id_out = ctypes.c_int()
    n_roads = lib.RM_GetNumberOfRoads()
    for i in range(n_roads):
        rid = lib.RM_GetIdOfRoadFromIndex(i)
        rid_str = (lib.RM_GetRoadIdString(rid) or b"").decode() or str(rid)
        L = lib.RM_GetRoadLength(rid)
        if L <= 0:
            continue
        n = max(2, int(math.ceil(L / ds)) + 1)
        svals = [min(L - 1e-6, max(0.0, k * L / (n - 1))) for k in range(n)]
        # collect per (lane_id) runs; a run breaks when the lane vanishes (new laneSection)
        runs = {}          # lane_id -> current run dict
        finished = []
        ref = []
        secs = types_by_road.get(rid_str, [])
        for s in svals:
            nl = lib.RM_GetRoadNumberOfLanes(rid, s, -1)
            present = set()
            for li in range(max(0, nl)):
                if lib.RM_GetLaneIdByIndex(rid, li, s, -1, ctypes.byref(lane_id_out)) < 0:
                    continue
                lid = lane_id_out.value
                present.add(lid)
                if lib.RM_SetLanePosition(handle, rid, lid, 0.0, s, False) < 0:
                    continue
                if lib.RM_GetPositionData(handle, ctypes.byref(pd)) < 0:
                    continue
                x, y, h = pd.x, pd.y, pd.h
                in_j = pd.junctionId != ID_UNDEFINED
                if lid == 0:
                    ref.append([round(x, 3), round(y, 3)])
                    continue
                w = 0.0
                if lib.RM_GetLaneWidthByRoadId(rid, lid, s, ctypes.byref(width)) >= 0:
                    w = width.value
                nx, ny = -math.sin(h), math.cos(h)          # left normal of road heading
                ltype = _lane_type(secs, s, lid)
                run = runs.get(lid)
                if run is None or run["type"] != ltype:
                    if run is not None:
                        finished.append(run)
                    run = {"road_id": rid_str, "lane_id": lid, "type": ltype, "in_junction": in_j,
                           "center": [], "left": [], "right": [], "s": []}
                    runs[lid] = run
                run["center"].append([round(x, 3), round(y, 3)])
                run["left"].append([round(x + nx * w / 2, 3), round(y + ny * w / 2, 3)])
                run["right"].append([round(x - nx * w / 2, 3), round(y - ny * w / 2, 3)])
                run["s"].append(round(s, 3))
                run["in_junction"] = run["in_junction"] or in_j
            for lid in list(runs):
                if lid not in present:
                    finished.append(runs.pop(lid))
        finished.extend(runs.values())
        for run in finished:
            if len(run["center"]) >= 2:
                lanes.append(run)
        if len(ref) >= 2:
            ref_lines.append({"road_id": rid_str, "points": ref})
    lib.RM_Close()
    return {"name": os.path.splitext(os.path.basename(xodr_path))[0], "lanes": lanes,
            "reference_lines": ref_lines, "polylines": [], "agents": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xodr"); ap.add_argument("out"); ap.add_argument("--ds", type=float, default=1.0)
    a = ap.parse_args()
    scene = xodr_to_scene(a.xodr, a.ds)
    with open(a.out, "w") as f:
        json.dump(scene, f)
    print(f"{a.xodr}: {len(scene['lanes'])} lane runs, {len(scene['reference_lines'])} roads -> {a.out}")


if __name__ == "__main__":
    main()

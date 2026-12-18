"""
signals.py — the traffic control of a loaded CARLA map, described for the foreground agents.

  describe(world)  → {"traffic_lights": [...], "stop_signs": [...], "yield_signs": [...], "junctions": {...}}
  render(desc)     → compact text for an agent prompt
  reset(world)     → deterministic signal state at scenario start (every light group back to its
                     first phase); the rollout, data collection and evaluation all call this at t=0 so
                     the light a plan was timed against is the light the policy meets.

Each traffic light lists the lanes it controls (lane-table ids r<road>.s<section>.l<lane>), where its
stop line is, its junction, its green / yellow / red durations and its measured schedule from the
scenario start (measure_schedule steps the world through two cycles with rendering off — CARLA's
phase order is not exposed by the pole index).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

try:
    import carla
except ImportError:            # offline tooling
    carla = None


def _lane_key(wp) -> str:
    return f"r{wp.road_id}.s{wp.section_id}.l{wp.lane_id}"


def _xy(loc) -> List[float]:
    return [round(loc.x, 1), round(loc.y, 1)]


def reset(world) -> None:
    """Every light group back to its first phase (deterministic scenario start)."""
    try:
        world.reset_all_traffic_lights()
    except Exception:
        pass


def measure_schedule(world, lights, horizon_s: float = None, dt: float = 0.1) -> Dict[int, List[Tuple[str, float, float]]]:
    """Step the world (rendering off) from reset() through one full cycle and record, per light,
    the [state, from_s, to_s] intervals — the actual phase order CARLA runs, which the pole index
    does not tell. Restores the world's settings and resets the lights again afterwards."""
    if not lights:
        return {}
    original = world.get_settings()
    st = world.get_settings()
    st.synchronous_mode, st.fixed_delta_seconds, st.no_rendering_mode = True, dt, True
    world.apply_settings(st)
    try:
        reset(world)
        world.tick()
        groups = {}
        for tl in lights:
            g = tuple(sorted(t.id for t in tl.get_group_traffic_lights()))
            groups[g] = sum(t.get_green_time() + t.get_yellow_time() + t.get_red_time() for t in tl.get_group_traffic_lights())
        horizon = horizon_s or 2 * max(groups.values()) + 1.0      # two cycles, so the repeat is visible
        runs = {tl.id: [] for tl in lights}
        for k in range(int(horizon / dt) + 1):
            t = k * dt
            for tl in lights:
                state = str(tl.get_state()).split(".")[-1]
                r = runs[tl.id]
                if r and r[-1][0] == state:
                    r[-1][2] = round(t, 1)
                else:
                    r.append([state, round(t, 1), round(t, 1)])
            world.tick()
        return runs
    finally:
        world.apply_settings(original)
        reset(world)


def describe(world, measure: bool = True) -> Dict[str, Any]:
    lights = list(world.get_actors().filter("traffic.traffic_light*"))
    out: Dict[str, Any] = {"traffic_lights": [], "stop_signs": [], "yield_signs": [], "junctions": {}}
    seen_groups = {}
    for tl in lights:
        try:
            stops = tl.get_stop_waypoints()
        except Exception:
            stops = []
        group = sorted(tl.get_group_traffic_lights(), key=lambda t: t.get_pole_index())
        gkey = tuple(sorted(t.id for t in group))
        seen_groups.setdefault(gkey, len(seen_groups))
        junction = None
        for w in stops:
            for dist in (4.0, 8.0, 12.0, 16.0):
                for n in w.next(dist):
                    if n.is_junction:
                        junction = n.get_junction().id
                        break
                if junction is not None:
                    break
            if junction is not None:
                break
        rec = {
            "id": tl.id, "junction": junction, "group": seen_groups[gkey],
            "phase": tl.get_pole_index(), "phases_in_group": len(group),
            "controls_lanes": sorted({_lane_key(w) for w in stops}),
            "stop_line_xy": _xy(stops[0].transform.location) if stops else _xy(tl.get_location()),
            "approach_heading_deg": round(stops[0].transform.rotation.yaw, 1) if stops else None,
            "green_s": round(tl.get_green_time(), 1), "yellow_s": round(tl.get_yellow_time(), 1),
            "red_s": round(tl.get_red_time(), 1), "state_now": str(tl.get_state()).split(".")[-1],
        }
        out["traffic_lights"].append(rec)
        if junction is not None:
            out["junctions"].setdefault(str(junction), {"control": "traffic_lights", "phases": len(group)})
    if measure and lights:
        sched = measure_schedule(world, lights)
        for rec in out["traffic_lights"]:
            rec["schedule"] = sched.get(rec["id"], [])
            greens = [r for r in rec["schedule"] if r[0] == "Green"]
            rec["first_green_s"] = greens[0][1] if greens else None
        cycle = {}
        for rec in out["traffic_lights"]:
            cycle.setdefault(rec["group"], 0.0)
    for kind, key in (("traffic.stop", "stop_signs"), ("traffic.yield", "yield_signs")):
        for s in world.get_actors().filter(kind):
            tv = s.get_transform().transform(s.trigger_volume.location)
            wp = world.get_map().get_waypoint(tv, project_to_road=True, lane_type=carla.LaneType.Driving) if carla else None
            junction = None
            if wp is not None:
                for n in wp.next(6.0):
                    if n.is_junction:
                        junction = n.get_junction().id
            out[key].append({"id": s.id, "junction": junction, "controls_lanes": [_lane_key(wp)] if wp else [],
                             "stop_line_xy": _xy(tv)})
            if junction is not None:
                out["junctions"].setdefault(str(junction), {"control": key[:-1]})
    return out


def render(desc: Dict[str, Any], max_lines: int = 160) -> str:
    tl, st, yl = desc["traffic_lights"], desc["stop_signs"], desc["yield_signs"]
    if not (tl or st or yl):
        return "SIGNALS: none on this map (no traffic lights, stop or yield signs)."
    lines = [f"SIGNALS: {len(tl)} traffic light(s), {len(st)} stop sign(s), {len(yl)} yield sign(s). "
             "Light timings below are measured from the scenario start (lights are reset at t=0 in the rollout, "
             "data collection and evaluation) and repeat every cycle. Vehicles with reactive.traffic_lights=true stop "
             "at red lights and at stop signs (halt, then go); false = they run them."]
    by_j: Dict[Any, List[Dict]] = {}
    for r in tl:
        by_j.setdefault(r["junction"], []).append(r)
    for j, rs in sorted(by_j.items(), key=lambda kv: (kv[0] is None, kv[0] if kv[0] is not None else 0)):
        rs = sorted(rs, key=lambda r: (r.get("first_green_s") if r.get("first_green_s") is not None else 1e9))
        cyc = next((g[1][1] - g[0][1] for r in rs for g in [[x for x in (r.get("schedule") or []) if x[0] == "Green"]] if len(g) >= 2), None)
        if cyc is None:
            cyc = sum(r["green_s"] + r["yellow_s"] + r["red_s"] for r in rs) if rs else 0
        lines.append(f"  junction {j}: traffic lights, {len(rs)} approach(es), cycle {cyc:.0f} s")
        for r in rs:
            sched = r.get("schedule") or []
            txt = ", ".join(f"{x[0].lower()} {x[1]:.0f}–{x[2]:.0f}s" for x in sched[:5]) if sched else \
                f"green {r['green_s']:.0f} s, yellow {r['yellow_s']:.0f} s, red otherwise"
            lines.append(f"    lanes {', '.join(r['controls_lanes'])} (stop line {r['stop_line_xy']}, heading {r['approach_heading_deg']}): {txt}")
    for key, label in (("stop_signs", "STOP"), ("yield_signs", "YIELD")):
        for r in desc[key]:
            lines.append(f"  junction {r['junction']}: {label} sign for lanes {', '.join(r['controls_lanes'])} at {r['stop_line_xy']}")
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"  … {len(lines) - max_lines} more lines omitted"]
    return "\n".join(lines)

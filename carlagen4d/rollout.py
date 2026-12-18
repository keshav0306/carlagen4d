"""
rollout.py — closed-loop check of a foreground plan in CARLA, without rendering.

  simulate(world, agents, horizon_s=40, dt=0.05) → report dict (+ optional BEV png bytes)

``agents`` are foreground entries: {"label", "type", "is_ego", "start_road_id", "start_lane_id",
"start_section_id", "start_distance_along_lane", "trajectory": [(carla.Waypoint, RoadOption)], "motion": spec}.
Every actor — the ego too — is spawned and driven by the same executors data collection and
evaluation replay use (BehaviorAgent / PedestrianAgent with motion_control.MotionController), in
synchronous mode with rendering switched off, starting from signals.reset(). What it measures:

  per actor   start time, distance travelled, share of its path reached, final state, blocked
              episodes (standing still while it should move, and what is in front), fall-through
  collisions  every contact (actor pair, time, speeds) — merged per pair within 1 s
  signals     red-light runs (a vehicle entering a junction while its light is red), stop-sign
              runs (passing a stop line without coming to a halt), with the light / sign
  interaction for every actor: closest approach to the ego (distance, time, both speeds, whether
              it was ahead of the ego) and the minimum time-to-collision along the ego's heading

The world's settings and signal state are restored and every spawned actor destroyed afterwards.
"""
from __future__ import annotations

import io
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import carla

import signals as SG


def _bind_manager(world):
    from carla_manager import CARLAManager, CARLAConfig
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    mgr = CARLAManager(CARLAConfig())
    mgr.world = world
    mgr.blueprint_library = world.get_blueprint_library()
    dyn = mgr.get_all_dynamic_blueprints()
    mgr.walker_bp = [bp.id.lower() for bp in dyn["walkers"]]
    vehicles = dyn["vehicles"]
    mgr.firetruck_bp = [bp.id.lower() for bp in vehicles if "firetruck" in bp.id.lower()]
    mgr.ambulance_bp = [bp.id.lower() for bp in vehicles if "ambulance" in bp.id.lower()]
    mgr.police_bp = [bp.id.lower() for bp in vehicles if "police" in bp.id.lower()]
    mgr.two_wheeler_bp_ids = ["vehicle.kawasaki.ninja", "vehicle.yamaha.yzf", "vehicle.vespa.zx125",
                              "vehicle.diamondback.century", "vehicle.gazelle.omafiets", "vehicle.bh.crossbike"]
    mgr.vehicle_bp = [bp.id.lower() for bp in vehicles if bp.id.lower() not in mgr.two_wheeler_bp_ids
                      and not any(k in bp.id.lower() for k in ("firetruck", "ambulance", "police"))]
    mgr.global_route_planner = GlobalRoutePlanner(world.get_map(), sampling_resolution=2.0)
    return mgr


def _below_surface(wmap, loc, is_vehicle: bool, margin: float = 3.0) -> bool:
    """True when the actor is more than `margin` below every road surface near its x, y."""
    lane = carla.LaneType.Driving if is_vehicle else carla.LaneType.Any
    wp = wmap.get_waypoint(loc, project_to_road=True, lane_type=lane)
    if wp is None:
        return True
    w = wp.transform.location
    if math.hypot(w.x - loc.x, w.y - loc.y) > 6.0:             # nowhere near a road: off the map
        return True
    return loc.z < w.z - margin


def _speed(a) -> float:
    v = a.get_velocity()
    return math.hypot(v.x, v.y)


def simulate(world, agents: List[Dict[str, Any]], horizon_s: float = 40.0, dt: float = 0.05,
             seed: int = 0, draw: bool = True) -> Tuple[Dict[str, Any], Optional[bytes]]:
    import random
    random.seed(seed)
    wmap = world.get_map()
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = dt
    settings.no_rendering_mode = True
    world.apply_settings(settings)
    mgr = _bind_manager(world)
    spawned: List[Tuple[str, Any, Any, Any]] = []            # (label, vehicle, agent, motion controller)
    sensors, contacts = [], []
    t_wall = time.time()
    report: Dict[str, Any] = {"horizon_s": horizon_s, "dt": dt}
    try:
        SG.reset(world)
        world.tick()
        frame0 = world.get_snapshot().frame
        peers = {}
        for a in agents:
            label = a["label"]
            # the plan's own blueprint when it has one: a different car model (size, handling) changes the
            # timing of every interaction, and get_bp_from_type picks at random
            bp_id = a.get("blueprint") or ("vehicle.tesla.model3" if a["is_ego"] and a["type"] == "vehicle" else mgr.get_bp_from_type(a["type"]))
            try:
                res = mgr.spawn_agent(blueprint=bp_id, road_id=int(a["start_road_id"]), lane_id=int(a["start_lane_id"]),
                                      distance_along_lane=int(float(a["start_distance_along_lane"])),
                                      section_id=int(a.get("start_section_id", 0)))
            except Exception as exc:
                res = None
                report.setdefault("spawn_failures", []).append({"actor": label, "error": str(exc)[:200]})
            if not res:
                report.setdefault("spawn_failures", []).append({"actor": label, "error": "spawn collided or lane not found"})
                continue
            vehicle, agent, _ = res
            if a.get("trajectory"):
                mgr.set_agent_trajectory(agent, a["trajectory"])
            mc = mgr._attach_motion(agent, vehicle, a, label) if a.get("motion") else None
            spawned.append((label, vehicle, agent, mc))
            peers[label] = vehicle
            col = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"), carla.Transform(), attach_to=vehicle)
            col.listen(lambda e, _l=label, _v=vehicle: contacts.append(((e.frame - frame0 - 1) * dt, _l, e.other_actor.id, e.other_actor.type_id,
                                                                       _v.get_location())))
            sensors.append(col)
        for _, _, _, mc in spawned:
            if mc is not None:
                mc.peers = peers
        id_to_label = {v.id: l for l, v, _, _ in spawned}
        ego_label = next((a["label"] for a in agents if a["is_ego"]), None)
        ego_actor = peers.get(ego_label)
        plan_xy = {a["label"]: [(w.transform.location.x, w.transform.location.y) for w, _ in a["trajectory"]]
                   for a in agents if a.get("trajectory")}

        tracks = {l: [] for l, *_ in spawned}
        start_t, moved, prev_junction, red_runs, stop_runs = {}, {}, {}, [], []
        last_light = {}
        slow_since, blocked = {}, []
        closest = {}
        min_ttc = {}
        stop_signs = SG.describe(world, measure=False)["stop_signs"]   # measure=True would step the world with the actors spawned
        stop_state = {}
        start_loc = {l: v.get_location() for l, v, _, _ in spawned}
        lat_hist = {l: [] for l, *_ in spawned}
        lat_peak = {}
        path_end_t = {}
        AFTER_PATH_S = 2.0          # ego events this long after it reached the end of its planned path are not the plan's
        steps = int(horizon_s / dt)
        if world.get_snapshot().frame != frame0:
            report.setdefault("executor_errors", []).append({"actor": "-", "t": 0.0, "error": f"world advanced {world.get_snapshot().frame - frame0} frames during setup"})
        for k in range(steps):
            world.tick()
            t = k * dt
            for label, v, agent, mc in spawned:
                if not v.is_alive:
                    continue
                try:
                    if "walker" in v.type_id:
                        agent.run_step()
                    else:
                        v.apply_control(agent.run_step())
                except Exception as exc:
                    report.setdefault("executor_errors", []).append({"actor": label, "t": round(t, 2), "error": str(exc)[:160]})
            ego_loc = ego_actor.get_location() if ego_actor is not None and ego_actor.is_alive else None
            ego_v = ego_actor.get_velocity() if ego_loc is not None else None
            for label, v, agent, mc in spawned:
                if not v.is_alive:
                    continue
                loc, sp = v.get_location(), _speed(v)
                if "vehicle" in v.type_id:
                    h = lat_hist[label]
                    h.append(abs(math.radians(v.get_angular_velocity().z)) * sp)
                    del h[:-max(1, int(0.5 / dt))]
                    lat = sum(h) / len(h)
                    if lat > lat_peak.get(label, {"mps2": 0.0})["mps2"] and not (label in path_end_t and t > path_end_t[label] + AFTER_PATH_S):
                        lat_peak[label] = {"mps2": round(lat, 2), "t": round(t, 2), "speed_mps": round(sp, 1),
                                           "xy": [round(loc.x, 1), round(loc.y, 1)]}
                if label not in start_t and sp > 0.3:
                    start_t[label] = round(t, 2)
                if k % 10 == 0:
                    tracks[label].append((round(t, 1), round(loc.x, 2), round(loc.y, 2), round(sp, 2), getattr(mc, "state", None)))
                    plan = plan_xy.get(label)
                    if plan and label not in path_end_t:
                        tail = plan[-3:]
                        if min((px - loc.x) ** 2 + (py - loc.y) ** 2 for px, py in tail) < 4.0 ** 2:
                            path_end_t[label] = round(t, 1)
                is_vehicle = "vehicle" in v.type_id
                if is_vehicle:
                    wp = wmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                    in_j = bool(wp and wp.is_junction)
                    tl = v.get_traffic_light() if not in_j else None
                    if tl is not None:
                        last_light[label] = (tl.id, tl.get_state())
                    if in_j and prev_junction.get(label) is False and label in last_light:
                        lid, state = last_light[label]
                        if state == carla.TrafficLightState.Red and sp > 1.0:
                            red_runs.append({"actor": label, "t": round(t, 2), "light": lid, "speed_mps": round(sp, 1)})
                        last_light.pop(label, None)
                    prev_junction[label] = in_j
                    for s in stop_signs:
                        sx, sy = s["stop_line_xy"]
                        d = math.hypot(loc.x - sx, loc.y - sy)
                        st = stop_state.setdefault((label, s["id"]), {"min_speed": 99.0, "near": False, "done": False})
                        if d < 8.0:
                            st["near"] = True
                            st["min_speed"] = min(st["min_speed"], sp)
                        elif st["near"] and not st["done"] and d > 10.0:
                            st["done"] = True
                            if st["min_speed"] > 0.5:
                                stop_runs.append({"actor": label, "t": round(t, 2), "sign": s["id"], "min_speed_mps": round(st["min_speed"], 1)})
                # standing still while its motion spec says it should be moving
                should_move = mc is None or mc.state in ("moving",)
                if sp < 0.1 and should_move and t > 2.0 and label in start_t:
                    slow_since.setdefault(label, t)
                    if t - slow_since[label] >= 5.0 and not any(b["actor"] == label and b["until"] is None for b in blocked):
                        ahead = None
                        yaw = math.radians(v.get_transform().rotation.yaw)
                        best = 25.0
                        for ol, ov, _, _ in spawned:
                            if ol == label or not ov.is_alive:
                                continue
                            ol_loc = ov.get_location()
                            dx, dy = ol_loc.x - loc.x, ol_loc.y - loc.y
                            fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
                            if 0 < fwd < best and abs(-dx * math.sin(yaw) + dy * math.cos(yaw)) < 3.0:
                                best, ahead = fwd, ol
                        light = v.get_traffic_light() if is_vehicle else None
                        blocked.append({"actor": label, "from": round(slow_since[label], 1), "until": None, "in_front": ahead,
                                        "red_light": bool(light and light.get_state() == carla.TrafficLightState.Red)})
                else:
                    if label in slow_since:
                        for b in blocked:
                            if b["actor"] == label and b["until"] is None:
                                b["until"] = round(t, 1)
                    slow_since.pop(label, None)
                # below the road surface under it (not below its start height: on a slope an actor
                # legitimately ends up metres lower than where it spawned)
                if k % 10 == 0 and loc.z < start_loc[label].z - 3.0 and \
                        _below_surface(wmap, loc, is_vehicle):
                    report.setdefault("fell_through_world", [])
                    if label not in {f["actor"] for f in report["fell_through_world"]}:
                        report["fell_through_world"].append({"actor": label, "t": round(t, 2), "xy": [round(loc.x, 1), round(loc.y, 1)]})
                # interaction with the ego
                if ego_loc is not None and label != ego_label:
                    d = loc.distance(ego_loc)
                    if d < closest.get(label, {"distance_m": 1e9})["distance_m"]:
                        eyaw = math.radians(ego_actor.get_transform().rotation.yaw)
                        fwd = (loc.x - ego_loc.x) * math.cos(eyaw) + (loc.y - ego_loc.y) * math.sin(eyaw)
                        closest[label] = {"distance_m": round(d, 2), "t": round(t, 2), "actor_speed_mps": round(sp, 1),
                                          "ego_speed_mps": round(_speed(ego_actor), 1), "ahead_of_ego": fwd > 0}
                    eyaw = math.radians(ego_actor.get_transform().rotation.yaw)
                    fx, fy = math.cos(eyaw), math.sin(eyaw)
                    dx, dy = loc.x - ego_loc.x, loc.y - ego_loc.y
                    ahead, lateral = dx * fx + dy * fy, abs(-dx * fy + dy * fx)
                    av = v.get_velocity()
                    closing = (ego_v.x - av.x) * fx + (ego_v.y - av.y) * fy
                    if 0 < ahead < 50 and lateral < 2.5 and closing > 0.1:
                        ttc = max(0.0, (ahead - 4.0) / closing)
                        if ttc < min_ttc.get(label, {"ttc_s": 1e9})["ttc_s"]:
                            min_ttc[label] = {"ttc_s": round(ttc, 2), "t": round(t, 2)}
        # summaries
        coll, seen = [], {}
        for ts, label, oid, otype, cloc in contacts:
            other = id_to_label.get(oid, "road-side geometry (curb, sidewalk edge or map border)" if otype.startswith("static") else otype)
            pair = tuple(sorted((label, other)))
            if pair in seen and ts - seen[pair] < 1.0:
                seen[pair] = ts
                continue
            seen[pair] = ts
            coll.append({"actors": list(pair), "t": round(max(ts, 0.0), 2), "other_type": otype, "xy": [round(cloc.x, 1), round(cloc.y, 1)]})
        # de-duplicate the symmetric reports (both actors' sensors fire)
        uniq, keys = [], set()
        for c in coll:
            key = (tuple(c["actors"]), round(c["t"]))
            if key not in keys:
                keys.add(key)
                uniq.append(c)
        actors = []
        for label, v, agent, mc in spawned:
            tr = tracks[label]
            dist = sum(math.dist(tr[i][1:3], tr[i + 1][1:3]) for i in range(len(tr) - 1)) if len(tr) > 1 else 0.0
            plan = plan_xy.get(label) or []
            reached = 0.0
            if plan and tr:
                lx, ly = tr[-1][1], tr[-1][2]
                idx = min(range(len(plan)), key=lambda i: (plan[i][0] - lx) ** 2 + (plan[i][1] - ly) ** 2)
                reached = round((idx + 1) / len(plan), 2)
            actors.append({"actor": label, "type": v.type_id, "started_at_s": start_t.get(label), "travelled_m": round(dist, 1),
                           "path_reached": reached, "final_speed_mps": tr[-1][3] if tr else None,
                           "final_state": tr[-1][4] if tr else None,
                           "motion_events": (mc.events if mc is not None else [])[:8]})
        report.update({"ego": ego_label, "actors": actors, "collisions": uniq,
                       "red_light_runs": [x for x in red_runs if not (x["actor"] in path_end_t and x["t"] > path_end_t[x["actor"]] + AFTER_PATH_S)],
                       "stop_sign_runs": [x for x in stop_runs if not (x["actor"] in path_end_t and x["t"] > path_end_t[x["actor"]] + AFTER_PATH_S)], "blocked": blocked,
                       "closest_to_ego": closest, "min_ttc_to_ego": min_ttc, "peak_lateral_accel": lat_peak, "path_end_t": path_end_t,
                       "after_path_events": [x for x in red_runs + stop_runs if x["actor"] in path_end_t and x["t"] > path_end_t[x["actor"]] + AFTER_PATH_S],
                       "sim_seconds": horizon_s, "wall_seconds": round(time.time() - t_wall, 1)})
        png = _draw(wmap, tracks, report, agents) if draw else None
        return report, png
    finally:
        for s in sensors:
            try:
                s.stop()
                s.destroy()
            except Exception:
                pass
        for _, v, agent, _ in spawned:
            try:
                if hasattr(agent, "destroy"):
                    pass
                if v.is_alive:
                    v.destroy()
            except Exception:
                pass
        world.apply_settings(original)
        try:
            world.tick() if original.synchronous_mode else world.wait_for_tick(5.0)
        except Exception:
            pass
        SG.reset(world)


def _draw(wmap, tracks, report, agents) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [(x, y) for tr in tracks.values() for _, x, y, _, _ in tr] or [(0, 0)]
    minx, maxx = min(p[0] for p in pts) - 25, max(p[0] for p in pts) + 25
    miny, maxy = min(p[1] for p in pts) - 25, max(p[1] for p in pts) + 25
    fig, ax = plt.subplots(figsize=(8, 8), dpi=90)
    for w in wmap.generate_waypoints(2.0):
        l = w.transform.location
        if minx <= l.x <= maxx and miny <= l.y <= maxy:
            ax.plot(l.x, l.y, ".", ms=2, color="#b8c0c8")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    for k, (label, tr) in enumerate(tracks.items()):
        if not tr:
            continue
        c = colors[k % len(colors)]
        xs, ys = [p[1] for p in tr], [p[2] for p in tr]
        ax.plot(xs, ys, "-", color=c, lw=3 if label == report.get("ego") else 1.8, label=label + (" (ego)" if label == report.get("ego") else ""))
        ax.plot(xs[0], ys[0], "o", color=c, ms=7)
        for t, x, y, _, _ in tr[::10]:
            ax.text(x, y, f"{t:.0f}", fontsize=6, color=c)
    for c in report["collisions"]:
        tr = tracks.get(c["actors"][0]) or []
        near = min(tr, key=lambda p: abs(p[0] - c["t"])) if tr else None
        if near:
            ax.plot(near[1], near[2], "X", color="red", ms=14)
    for r in report["red_light_runs"]:
        tr = tracks.get(r["actor"]) or []
        near = min(tr, key=lambda p: abs(p[0] - r["t"])) if tr else None
        if near:
            ax.plot(near[1], near[2], "s", color="#c00", ms=9, mfc="none", mew=2)
    ax.set_aspect("equal")
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.invert_yaxis()
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("closed-loop rollout (numbers = seconds; X = collision, □ = red-light run)")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


LATERAL_WARN_MPS2 = 3.5   # sustained over 0.5 s; comfortable urban driving stays under ~3


def format_report(r: Dict[str, Any]) -> str:
    """Compact text for the agent."""
    lines = [f"CLOSED-LOOP ROLLOUT ({r['sim_seconds']:.0f} s simulated in {r['wall_seconds']} s, executors as in data collection/evaluation):"]
    for f in r.get("spawn_failures", []):
        lines.append(f"  SPAWN FAILED {f['actor']}: {f['error']}")
    for a in r["actors"]:
        lines.append(f"  {a['actor']}{' (ego)' if a['actor'] == r['ego'] else ''}: started {a['started_at_s'] if a['started_at_s'] is not None else 'NEVER'} s, "
                     f"travelled {a['travelled_m']} m, reached {int(100 * a['path_reached'])}% of its path, "
                     f"final speed {a['final_speed_mps']} m/s" + (f" ({a['final_state']})" if a['final_state'] and not (a['final_state'] == "moving" and (a['final_speed_mps'] or 0) < 0.3) else "")
                     + (f"; events {a['motion_events']}" if a["motion_events"] else ""))
    lines.append("  collisions: " + ("; ".join(f"{c['actors'][0]} × {c['actors'][1]} at {c['t']} s near {c['xy']}" for c in r["collisions"]) or "none"))
    lines.append("  red-light runs: " + ("; ".join(f"{x['actor']} at {x['t']} s ({x['speed_mps']} m/s)" for x in r["red_light_runs"]) or "none"))
    lines.append("  stop-sign runs: " + ("; ".join(f"{x['actor']} at {x['t']} s (never below {x['min_speed_mps']} m/s)" for x in r["stop_sign_runs"]) or "none"))
    lines.append("  blocked (standing still while supposed to move ≥5 s): " + ("; ".join(
        f"{b['actor']} {b['from']}–{b['until'] if b['until'] is not None else 'end'} s"
        + (f" behind {b['in_front']}" if b["in_front"] else "") + (" at a red light" if b["red_light"] else "")
        for b in r["blocked"]) or "none"))
    for f in r.get("fell_through_world", []):
        lines.append(f"  FELL THROUGH THE WORLD: {f['actor']} at {f['t']} s near {f['xy']} (left the road mesh)")
    for label, c in r["closest_to_ego"].items():
        ttc = r["min_ttc_to_ego"].get(label)
        lines.append(f"  {label} ↔ ego: closest {c['distance_m']} m at {c['t']} s ({'ahead of' if c['ahead_of_ego'] else 'beside/behind'} the ego; "
                     f"speeds {c['actor_speed_mps']} / ego {c['ego_speed_mps']} m/s)"
                     + (f"; min TTC {ttc['ttc_s']} s at {ttc['t']} s" if ttc else "; never on a closing course ahead of the ego"))
    for label, x in r.get("peak_lateral_accel", {}).items():
        if x["mps2"] > LATERAL_WARN_MPS2:
            lines.append(f"  HARSH TURN {label}: {x['mps2']} m/s² lateral at {x['t']} s near {x['xy']} ({x['speed_mps']} m/s) — "
                         "slow down before that point or smooth the path (a kink or a too-short lane change)")
    if r.get("path_end_t"):
        lines.append("  reached the end of the planned path at: " + ", ".join(f"{k} {v} s" for k, v in r["path_end_t"].items())
                     + (f" (after that, ignored: {len(r['after_path_events'])} signal event(s))" if r.get("after_path_events") else ""))
    for e in r.get("executor_errors", [])[:5]:
        lines.append(f"  executor error {e['actor']} at {e['t']} s: {e['error']}")
    return "\n".join(lines)

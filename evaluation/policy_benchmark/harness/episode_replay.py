"""
episode_replay.py — replay a CARLA4DGen foreground episode (foreground.json) around an ego
that is driven by someone else (the privileged expert during data collection, TF++ during
evaluation).

What is replayed, per non-ego actor: its planned path and its full motion spec (speed profile,
accel/decel limits, start delay/trigger, stops, end behaviour, reactivity, lights) through the
same BehaviorAgent / PedestrianAgent + motion_control.MotionController executors the pipeline
renders with (carla_manager.spawn_agents_from_json).

Ego-relative timing. A foreground plan times its actors against the ego's *planned* speed
("the pedestrian starts after 12.5 s"). A different driver reaches the conflict point at a
different time, so the interaction would silently not happen. We simulate the plan
(motion_control.simulate), read where the planned ego is when each delayed actor starts, and
hold that actor until the real ego has driven that far along its route. Actors whose start
is a trigger on another actor keep their trigger; actors with no delay start immediately.

The ego route is the planned ego path, traced lane-accurately between its waypoints with the
GlobalRoutePlanner (so RoadOptions — TF++'s route commands — are correct at junctions), then
extended EXTEND_M metres along the lane so the policy does not stop at the planned end.
"""
from __future__ import annotations

import ast
import json
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_env as _BE  # noqa: E402
SRC = _BE.paths.SRC                       # the CARLAGen4D modules (carla_manager, motion_control, ...)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import carla  # noqa: E402

EXTEND_M = 40.0             # lookahead route kept BEYOND the goal so the planner always has route ahead
DRIVE_TAIL_M = float(os.environ.get('TFPP_DRIVE_TAIL_M', 350.0))
# Ordinary driving appended AFTER the scenario, inside the goal. TF++ records the nav command as
# commands[-2], which only advances when the sparse route planner pops a node; on a 60 m episode no
# node was ever popped, so every turn label stayed at the deque's initial LANEFOLLOW. A few hundred
# metres through further junctions gives the planner nodes to pop and the turns reach the labels.

# Retiring actors that deadlock the ego. 40 of 61 scripted actors end with end_behavior "stop" and park
# in the lane once their manoeuvre is done; that was harmless when the episode ended at the interaction,
# but the driving tail now carries the ego on and it stops behind the parked car for the rest of the
# episode (E02, E05: stuck 36-42 s, 8 m behind the scripted actor). An actor is removed only when it is
# the thing blocking a stuck ego, and a scripted one only after the ego has reached its interaction.
RETIRE_EGO_STUCK_S = 4.0     # the ego has not moved for this long
RETIRE_ACTOR_STILL_S = 3.0   # ... and the candidate blocker has not moved for this long
RETIRE_AHEAD_M = 25.0        # ... and sits within this far ahead on the ego's route
RETIRE_AMBIENT_STILL_S = 20.0  # ambient traffic waits longer, so cars at an ordinary red light stay put
LANE_CHANGE_M = 20.0        # a planned lane change is spread over this much route
RELEASE_NEAR_M = 8.0        # a held actor is also released when the ego waits this close to its anchor ...
RELEASE_STOPPED_S = 2.0     # ... for this long (the ego may be yielding to someone else)
RELEASE_TIMEOUT_S = 20.0    # or this long after its planned start time
ROUTE_STEP = 1.0


def load_episode(path: str) -> Dict[str, Any]:
    fg = json.load(open(path))
    for a in fg.get("agents", []):
        tr = a.get("trajectory")
        if isinstance(tr, str):                       # older episodes stored a Python repr
            try:
                a["trajectory"] = ast.literal_eval(tr)
            except Exception:
                a["trajectory"] = None
        a["is_ego"] = str(a.get("is_ego")).lower() in ("true", "1")
    return fg


def _label(a: Dict[str, Any], i: int) -> str:
    return f"{a.get('type', 'vehicle')}_{i}"


def _manager(client, world, host, port):
    """A CARLAManager bound to an existing world, without connect()'s side effects
    (connect() switches the world to 10 Hz)."""
    from carla_manager import CARLAManager, CARLAConfig
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    mgr = CARLAManager(CARLAConfig(host=host, port=port))
    mgr.client, mgr.world = client, world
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


class _RoutePoint:
    """A route point moved off its lane centre (mid lane change): the transform the planners use,
    plus the underlying waypoint's ids."""
    def __init__(self, transform, wp):
        self.transform = transform
        self.road_id, self.section_id, self.lane_id, self.is_junction = wp.road_id, getattr(wp, "section_id", 0), wp.lane_id, wp.is_junction


class EpisodeReplay:
    def __init__(self, client, world, fg: Dict[str, Any], host="127.0.0.1", port=2000, seed=0):
        import random
        import motion_control as MC
        from scenario_pipeline import _deserialize_trajectory
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        random.seed(seed)                              # blueprint choice for "vehicle"/"pedestrian"
        self.world, self.map = world, world.get_map()
        self.fg = fg
        self.mgr = _manager(client, world, host, port)
        agents = fg["agents"]
        egos = [i for i, a in enumerate(agents) if a["is_ego"]]
        if not egos:
            raise ValueError("episode has no ego")
        self.ego_index = egos[0]
        self.ego_label = _label(agents[self.ego_index], self.ego_index)
        ego = agents[self.ego_index]
        if not ego.get("trajectory"):
            raise ValueError("ego has no trajectory")

        # ── ego route ────────────────────────────────────────────────────
        plan = _deserialize_trajectory(ego["trajectory"], self.map)
        grp = GlobalRoutePlanner(self.map, ROUTE_STEP)
        route: List[Tuple[Any, Any]] = []
        pts = [wp for wp, _ in plan if wp is not None]
        from agents.navigation.local_planner import RoadOption
        self.detours_replaced = 0
        for a, b in zip(pts, pts[1:]):
            gap = a.transform.location.distance(b.transform.location)
            if gap < 0.5:
                continue
            if a.road_id == b.road_id and a.lane_id != b.lane_id:
                # a planned lane change on the same road: join directly (smoothed below); tracing
                # between the two lanes makes the planner overshoot and come back
                route.append((b, RoadOption.LANEFOLLOW))
                continue
            seg = grp.trace_route(a.transform.location, b.transform.location)
            if len(seg) < 2:
                # consecutive plan points a couple of metres apart on one lane: the planner returns a single
                # point, which the de-duplication below dropped, so a densely sampled plan traced to nothing
                seg = [(a, RoadOption.LANEFOLLOW), (b, RoadOption.LANEFOLLOW)]
            seg_len = sum(w0.transform.location.distance(w1.transform.location) for (w0, _), (w1, _) in zip(seg, seg[1:]))
            if not seg or seg_len > max(3.0 * gap, gap + 15.0):
                # the planned path crosses lanes (a lane change, often inside a junction): tracing
                # between lanes makes the planner detour around the block, so follow the plan directly
                seg = self._direct_segment(a, b, gap)
                self.detours_replaced += 1
            if route and seg:
                seg = seg[1:]
            route.extend(seg)
        if len(route) < 5:
            raise ValueError("could not trace the ego route")
        wp, ext = route[-1][0], 0.0
        ext_rng = random.Random(seed + 7919)      # same tail every run for a given episode
        while ext < EXTEND_M + DRIVE_TAIL_M:
            nxt = wp.next(ROUTE_STEP)
            if not nxt:
                break
            # At a junction next() offers one waypoint per exit. Taking [0] every time makes the tail
            # hug one arm; choosing among them gives the mix of left/right/straight traversals that the
            # command channel needs, and is what an ordinary route through a town looks like.
            wp = nxt[0] if len(nxt) == 1 else nxt[ext_rng.randrange(len(nxt))]
            route.append((wp, RoadOption.LANEFOLLOW))
            ext += ROUTE_STEP
        self.lane_changes_smoothed = 0
        route = self._drop_backtracking(route)
        route = self._smooth_lane_changes(route)
        route, self.junction_turns = self._widen_junction_turns(route)
        self.route = route
        self.route_s = [0.0]
        for (w0, _), (w1, _) in zip(route, route[1:]):
            self.route_s.append(self.route_s[-1] + w0.transform.location.distance(w1.transform.location))
        self.route_length = self.route_s[-1]
        # the goal covers the scenario plus the driving tail; only the lookahead stays beyond it
        self.planned_end_s = max(self.route_length - EXTEND_M, self.route_length - ext)
        self._prog_i = 0

        # ── ego-relative start anchors from the planned timing ──────────
        sim_actors = {}
        for i, a in enumerate(agents):
            if a.get("trajectory"):
                sim_actors[_label(a, i)] = {"path": [(w["waypoint"]["x"], w["waypoint"]["y"]) if isinstance(w, dict) else MC._xy(w)
                                                     for w in a["trajectory"]],
                                            "spec": MC.normalize(a.get("motion"), a.get("type"), a["is_ego"])}
        sim = MC.simulate(sim_actors, horizon_s=90.0, dt=0.1)
        ego_track = sim["tracks"].get(self.ego_label, [])
        self.anchors: Dict[str, float] = {}
        self.anchor_time: Dict[str, float] = {}
        for i, a in enumerate(agents):
            if a["is_ego"] or not a.get("trajectory"):
                continue
            spec = sim_actors[_label(a, i)]["spec"]
            start = spec.get("start") or {}
            if start.get("trigger") or not float(start.get("delay_s") or 0.0):
                continue
            track = sim["tracks"][_label(a, i)]
            k = next((j for j, st in enumerate(track) if st[3] != "waiting"), None)
            if k is None or not ego_track:
                continue
            ex, ey = ego_track[min(k, len(ego_track) - 1)][:2]
            self.anchors[_label(a, i)] = self._project(ex, ey)
            self.anchor_time[_label(a, i)] = k * sim["dt"]

        self.start_transform = route[0][0].transform
        self.actors: Dict[str, Dict[str, Any]] = {}
        self.events: List[Dict[str, Any]] = []

        # Ambient traffic: the planner only ever places the one or two actors the scenario needs, so
        # without this the ego drives an empty town. Generated here rather than stored in the plan so
        # no re-planning is needed, and seeded off the episode so a route gets the same cars every run.
        self.ambient: List[Dict[str, Any]] = []
        n_amb = int(os.environ.get("TFPP_AMBIENT", 0))
        if n_amb > 0:
            import ambient_traffic
            busy = [route[0][0].transform.location]
            for a in agents:
                if a.get("is_ego") or not a.get("trajectory"):
                    continue
                w = a["trajectory"][0]["waypoint"]
                busy.append(carla.Location(x=w["x"], y=w["y"], z=w["z"]))
            limits = {}
            xodr_path = os.environ.get("TFPP_AMBIENT_XODR", "")
            if xodr_path and os.path.isfile(xodr_path):
                try:
                    import xodr_markings as _XM
                    limits = {int(k): v for k, v in _XM.road_speed_limits(open(xodr_path).read()).items()}
                except Exception as exc:
                    print(f"[ambient] speed limits unavailable ({exc}); falling back to 30 km/h", flush=True)
            self.ambient = ambient_traffic.plan(world, route, busy, n_amb,
                                                seed=seed * 1000003 + len(route), speed_limits=limits)
            print(f"[ambient] {len(self.ambient)}/{n_amb} vehicles placed", flush=True)
            agents = list(agents) + self.ambient
        self._ambient_labels: set = set()           # filled in spawn(); used by _retire_blockers
        self._agents_json = agents
        self._ego_stopped_since: Optional[float] = None

    @staticmethod
    def _travel_yaw(route, k):
        """Direction the ego actually travels at route[k] (radians): from the previous route point when
        they are apart, else the waypoint's lane heading. On an opposite-direction lane (an overtake or a
        bypass through oncoming traffic) the lane heading points backwards, so it cannot be used."""
        if k > 0:
            a, b = route[k - 1][0].transform.location, route[k][0].transform.location
            if math.hypot(b.x - a.x, b.y - a.y) > 0.3:
                return math.atan2(b.y - a.y, b.x - a.x)
        return math.radians(route[k][0].transform.rotation.yaw)

    @staticmethod
    def _widen_junction_turns(route, straight_deg=30.0):
        """Give every waypoint of a junction traversal the same turn option.

        GlobalRoutePlanner labels only the one or two waypoints where its own topology edge changes, so a
        90-degree turn arrived as a single RIGHT among 90 LANEFOLLOWs. TF++ samples measurements at 4 Hz and
        the leaderboard's downsample_route resets its 200 m counter on a command change, so a one-waypoint
        turn is invisible to both: no turn command reaches training, and the target point drifts to ~200 m.
        Here the heading change across each junction decides one option and every waypoint in it carries it.
        """
        from agents.navigation.local_planner import RoadOption
        n = len(route)
        runs, i = [], 0
        while i < n:
            if route[i][0].is_junction:
                j = i
                while j + 1 < n and route[j + 1][0].is_junction:
                    j += 1
                runs.append((i, j))
                i = j + 1
            else:
                i += 1
        turned = 0
        for a, b in runs:
            before = EpisodeReplay._travel_yaw(route, max(a - 1, 1)) if a > 0 else EpisodeReplay._travel_yaw(route, a)
            after = EpisodeReplay._travel_yaw(route, min(b + 1, n - 1))
            d = math.degrees((after - before + math.pi) % (2 * math.pi) - math.pi)
            if abs(d) < straight_deg:
                opt = RoadOption.STRAIGHT
            else:
                # CARLA yaw grows clockwise seen from above, so a positive change is a right turn
                opt = RoadOption.RIGHT if d > 0 else RoadOption.LEFT
            for k in range(a, b + 1):
                if route[k][1] not in (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT):
                    route[k] = (route[k][0], opt)
            turned += 1
        return route, turned

    @staticmethod
    def _drop_backtracking(route):
        """Remove points that lie behind the previous point along the direction of travel (planner overshoot)."""
        out = [route[0]]
        for item in route[1:]:
            a, b = out[-1][0].transform, item[0].transform
            yaw = EpisodeReplay._travel_yaw(out, len(out) - 1)
            along = math.cos(yaw) * (b.location.x - a.location.x) + math.sin(yaw) * (b.location.y - a.location.y)
            if along < -0.2:
                continue
            out.append(item)
        return out

    def _smooth_lane_changes(self, route, span_m=LANE_CHANGE_M, jump_m=1.5):
        """Foreground plans switch lanes as a sideways step (e.g. 3.5 m right at the same s). A
        driver told to hit that point steers off the road, so spread each lateral jump over the
        next span_m metres of the route (as benchmark routes encode lane changes)."""
        from agents.navigation.local_planner import RoadOption
        locs = [w.transform.location for w, _ in route]
        out = list(route)
        k = 1
        while k < len(out):
            a, b = out[k - 1][0].transform, out[k][0].transform
            yaw = EpisodeReplay._travel_yaw(out, k - 1)
            dx, dy = b.location.x - a.location.x, b.location.y - a.location.y
            lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy                 # + = right in CARLA's frame
            along = math.cos(yaw) * dx + math.sin(yaw) * dy
            if abs(lateral) < jump_m or abs(along) > abs(lateral):
                k += 1
                continue
            opt = RoadOption.CHANGELANERIGHT if lateral > 0 else RoadOption.CHANGELANELEFT
            lx, ly = -math.sin(yaw) * lateral, math.cos(yaw) * lateral
            s_acc, j = 0.0, k
            new_items = []
            while j < len(out) and s_acc < span_m:
                if j > k:
                    s_acc += out[j - 1][0].transform.location.distance(out[j][0].transform.location)
                f = 1.0 - min(1.0, s_acc / span_m)                               # remaining lateral share
                t = out[j][0].transform
                loc = carla.Location(t.location.x - lx * f, t.location.y - ly * f, t.location.z)
                new_items.append((_RoutePoint(carla.Transform(loc, t.rotation), out[j][0]), opt))
                j += 1
            out[k:j] = new_items
            self.lane_changes_smoothed += 1
            k = j
        return out

    def _direct_segment(self, a, b, gap):
        """Straight interpolation between two planned waypoints, snapped to the nearest driving lane
        every ROUTE_STEP metres; lateral moves are labelled as lane changes for TF++'s commands."""
        from agents.navigation.local_planner import RoadOption
        n = max(2, int(gap / ROUTE_STEP) + 1)
        la, lb = a.transform.location, b.transform.location
        out = []
        for k in range(n):
            f = k / (n - 1)
            loc = carla.Location(la.x + (lb.x - la.x) * f, la.y + (lb.y - la.y) * f, la.z + (lb.z - la.z) * f)
            wp = self.map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
            if wp is None:
                continue
            opt = RoadOption.LANEFOLLOW
            if out and (wp.road_id, wp.lane_id) != (out[-1][0].road_id, out[-1][0].lane_id) and wp.road_id == out[-1][0].road_id:
                yaw = math.radians(out[-1][0].transform.rotation.yaw)
                dx, dy = wp.transform.location.x - out[-1][0].transform.location.x, wp.transform.location.y - out[-1][0].transform.location.y
                opt = RoadOption.CHANGELANERIGHT if (-math.sin(yaw) * dx + math.cos(yaw) * dy) > 0 else RoadOption.CHANGELANELEFT
            out.append((wp, opt))
        return out

    def _project(self, x, y) -> float:
        best, bi = float("inf"), 0
        for i, (w, _) in enumerate(self.route):
            l = w.transform.location
            d = (l.x - x) ** 2 + (l.y - y) ** 2
            if d < best:
                best, bi = d, i
        return self.route_s[bi]

    def ego_progress(self, loc) -> float:
        """Arc length along the route, searched forward from the last match (monotone)."""
        lo, hi = max(0, self._prog_i - 5), min(len(self.route), self._prog_i + 60)
        best, bi = float("inf"), self._prog_i
        for i in range(lo, hi):
            l = self.route[i][0].transform.location
            d = (l.x - loc.x) ** 2 + (l.y - loc.y) ** 2
            if d < best:
                best, bi = d, i
        if best > 25.0:                                 # lost (e.g. after a collision): full search
            for i in range(len(self.route)):
                l = self.route[i][0].transform.location
                d = (l.x - loc.x) ** 2 + (l.y - loc.y) ** 2
                if d < best:
                    best, bi = d, i
        self._prog_i = bi
        return self.route_s[bi]

    def spawn(self, ego_actor) -> int:
        """Spawn the non-ego actors (call after the ego exists). Returns the number spawned."""
        from scenario_pipeline import _deserialize_trajectory
        import signals as SG
        SG.reset(self.world)              # the same light state the foreground rollout planned against
        mgr = self.mgr
        peers = {self.ego_label: ego_actor}
        for i, a in enumerate(self._agents_json):
            if a["is_ego"]:
                continue
            label = _label(a, i)
            if a.get("ambient"):
                self._ambient_labels.add(label)
            try:
                bp_id = a.get("blueprint") or mgr.get_bp_from_type(a.get("type", "vehicle"))
                vehicle, agent, _ = mgr.spawn_agent(blueprint=bp_id, road_id=int(a["start_road_id"]),
                                                    lane_id=int(a["start_lane_id"]),
                                                    distance_along_lane=int(float(a["start_distance_along_lane"])),
                                                    section_id=int(a.get("start_section_id", 0)))
            except Exception as exc:
                self.events.append({"actor": label, "event": "spawn_failed", "error": str(exc)})
                continue
            if vehicle is None or agent is None:
                self.events.append({"actor": label, "event": "spawn_failed"})
                continue
            if a.get("trajectory"):
                traj = _deserialize_trajectory(a["trajectory"], self.map)
                mgr.set_agent_trajectory(agent, traj)
            mc = mgr._attach_motion(agent, vehicle, a, label) if a.get("motion") else None
            peers[label] = vehicle
            self.actors[label] = {"actor": vehicle, "agent": agent, "mc": mc,
                                  "pedestrian": "walker" in vehicle.type_id or "pedestrian" in vehicle.type_id,
                                  "gated": label in self.anchors and mc is not None, "released_at": None}
        for rec in self.actors.values():
            if rec["mc"] is not None:
                rec["mc"].peers = peers
        return len(self.actors)

    def tick(self, ego_actor, sim_time: float):
        """Advance every replayed actor by one simulation step (call once per world.tick())."""
        prog = self.ego_progress(ego_actor.get_location())
        v = ego_actor.get_velocity()
        if math.hypot(v.x, v.y) < 0.5:
            self._ego_stopped_since = sim_time if self._ego_stopped_since is None else self._ego_stopped_since
        else:
            self._ego_stopped_since = None
        stopped_for = 0.0 if self._ego_stopped_since is None else sim_time - self._ego_stopped_since
        self._retire_blockers(prog, stopped_for, sim_time)
        for label, rec in self.actors.items():
            actor = rec["actor"]
            if not actor.is_alive:
                continue
            if rec["gated"]:
                why = ("ego_progress" if prog + 1e-6 >= self.anchors[label] else
                       "ego_stopped_near" if prog >= self.anchors[label] - RELEASE_NEAR_M and stopped_for >= RELEASE_STOPPED_S else
                       "timeout" if sim_time >= self.anchor_time[label] + RELEASE_TIMEOUT_S else None)
                if why is None:
                    if rec["pedestrian"]:
                        actor.apply_control(carla.WalkerControl(speed=0.0))
                    else:
                        actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
                    continue
                rec["gated"] = False
                rec["released_at"] = sim_time
                rec["mc"].t0 = None                      # delays count from release
                rec["mc"].spec["start"] = dict(rec["mc"].spec.get("start") or {}, delay_s=0.0)
                self.events.append({"actor": label, "event": "released", "why": why, "t": round(sim_time, 2),
                                    "ego_progress_m": round(prog, 1), "anchor_m": round(self.anchors[label], 1)})
            try:
                if rec["pedestrian"]:
                    rec["agent"].run_step()
                else:
                    actor.apply_control(rec["agent"].run_step())
            except Exception as exc:
                self.events.append({"actor": label, "event": "step_error", "error": str(exc)[:200]})

    def _retire_blockers(self, prog: float, ego_stopped_for: float, sim_time: float):
        """Remove a stationary actor that is deadlocking a stuck ego, once its part in the scenario is over."""
        for label, rec in self.actors.items():
            actor = rec["actor"]
            if not actor.is_alive:
                continue
            v = actor.get_velocity()
            if math.hypot(v.x, v.y) < 0.3:
                rec["still_since"] = rec.get("still_since") if rec.get("still_since") is not None else sim_time
            else:
                rec["still_since"] = None
        if ego_stopped_for < RETIRE_EGO_STUCK_S:
            return
        for label, rec in list(self.actors.items()):
            actor = rec["actor"]
            if not actor.is_alive or rec["gated"] or rec.get("still_since") is None or rec["pedestrian"]:
                continue
            still = sim_time - rec["still_since"]
            loc = actor.get_location()
            a_s = self._project(loc.x, loc.y)
            if not (prog - 2.0 <= a_s <= prog + RETIRE_AHEAD_M):
                continue                                  # not the thing in front of the ego
            ambient = label in self._ambient_labels
            if ambient:
                if still < RETIRE_AMBIENT_STILL_S:
                    continue
            else:
                if still < RETIRE_ACTOR_STILL_S:
                    continue
                anchor = self.anchors.get(label)
                if anchor is not None and prog + 1e-6 < anchor:
                    continue                              # its interaction has not happened yet
            try:
                actor.destroy()
            except Exception:
                pass
            self.events.append({"actor": label, "event": "retired", "why": "ambient_gridlock" if ambient else "scenario_done",
                                "t": round(sim_time, 2), "still_s": round(still, 1), "ahead_m": round(a_s - prog, 1),
                                "ego_stopped_s": round(ego_stopped_for, 1)})

    def destroy(self):
        for rec in self.actors.values():
            try:
                if rec["actor"].is_alive:
                    rec["actor"].destroy()
            except Exception:
                pass
        self.actors = {}


def make_replay(client, world, fg, port, seed=0, attempts=3):
    """EpisodeReplay with retries: right after generate_opendrive_world on a fresh server the map
    can come back before its topology is ready, and route tracing fails once."""
    last = None
    for k in range(attempts):
        try:
            return EpisodeReplay(client, world, fg, port=port, seed=seed)
        except ValueError as exc:
            last = exc
            for _ in range(10):
                world.tick()
            world = client.get_world()
    raise last

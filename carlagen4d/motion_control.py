"""
motion_control.py — how (not just where) each dynamic actor moves.

A trajectory is only a route. To realise a scenario the foreground agent must also
decide, per actor, a MOTION SPEC:

  speed_profile   [{"from_waypoint": i, "speed_mps": v}, ...]  piecewise-constant target
                  speed from waypoint i on (first entry must start at waypoint 0)
  max_accel_mps2  how fast speed may rise   (default by actor type)
  max_decel_mps2  how hard it may brake     (default by actor type)
  start           {"delay_s": t, "trigger": null | {"type": "actor_within",
                   "actor": "<label>", "distance_m": d}}  — wait t seconds and/or until
                  the named actor is within d metres of this actor
  stops           [{"at_waypoint": i, "duration_s": t}, ...]  hold at waypoint i
  end_behavior    "stop" (brake at the end of the path) | "continue" (keep following
                  the lane at the last speed)
  reactive        {"vehicles": bool, "pedestrians": bool, "traffic_lights": bool} —
                  whether the executor brakes for them (a scripted cut-in or an
                  ambulance must NOT brake for the ego, or the scenario never happens)
  lights          ["special1", "low_beam", ...] carla.VehicleLightState names

This module holds the pieces every stage shares:
  normalize()/validate()  schema, defaults and feasibility checks (speed ranges per
                          actor type, indices, triggers, curve speed, stopping distance)
  simulate()              kinematic timing of all actors under their specs (triggers,
                          delays, stops, accel/decel ramps) — used by the agent's
                          check_interactions and by the web UI's planned timeline
  MotionController        runtime state machine the CARLA executor queries each tick
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PED = ("pedestrian", "walker")
_BIKE = ("two_wheeler", "bicycle", "bike", "cyclist")
_MOTO = ("motorcycle",)

# (min, max) target speed m/s, default speed, accel, decel, lateral accel limit
_TYPE = {
    "pedestrian": {"speed": (0.0, 5.0), "default": 1.4, "accel": 1.5, "decel": 3.0, "lat": 3.0},
    "bike":       {"speed": (0.0, 12.0), "default": 4.5, "accel": 1.5, "decel": 4.0, "lat": 3.0},
    "moto":       {"speed": (0.0, 40.0), "default": 8.0, "accel": 3.0, "decel": 6.0, "lat": 3.0},
    "vehicle":    {"speed": (0.0, 40.0), "default": 6.0, "accel": 2.5, "decel": 5.0, "lat": 2.5},
}
LIGHT_NAMES = ("position", "low_beam", "high_beam", "brake", "right_blinker", "left_blinker",
               "reverse", "fog", "interior", "special1", "special2")


def actor_class(asset_type: str) -> str:
    t = (asset_type or "vehicle").lower()
    if any(k in t for k in _PED):
        return "pedestrian"
    if any(k in t for k in _BIKE):
        return "bike"
    if any(k in t for k in _MOTO):
        return "moto"
    return "vehicle"


def default_spec(asset_type: str, is_ego: bool = False) -> Dict[str, Any]:
    c = _TYPE[actor_class(asset_type)]
    return {
        "speed_profile": [{"from_waypoint": 0, "speed_mps": c["default"]}],
        "max_accel_mps2": c["accel"], "max_decel_mps2": c["decel"],
        "start": {"delay_s": 0.0, "trigger": None},
        "stops": [],
        "end_behavior": "stop",
        # the ego reacts to traffic; scripted actors follow their script
        "reactive": {"vehicles": bool(is_ego), "pedestrians": bool(is_ego), "traffic_lights": False},
        "lights": [],
    }


def normalize(spec: Optional[Dict], asset_type: str, is_ego: bool = False) -> Dict[str, Any]:
    """Fill defaults so every consumer sees the full schema."""
    out = default_spec(asset_type, is_ego)
    if not spec:
        return out
    spec = copy.deepcopy(spec)
    for k in ("speed_profile", "max_accel_mps2", "max_decel_mps2", "stops", "end_behavior", "lights"):
        if spec.get(k) is not None:
            out[k] = spec[k]
    if isinstance(spec.get("start"), dict):
        out["start"].update({k: v for k, v in spec["start"].items() if k in ("delay_s", "trigger")})
    if isinstance(spec.get("reactive"), dict):
        out["reactive"].update({k: bool(v) for k, v in spec["reactive"].items() if k in out["reactive"]})
    out["speed_profile"] = sorted(out["speed_profile"], key=lambda s: int(s.get("from_waypoint", 0)))
    out["stops"] = sorted(out["stops"] or [], key=lambda s: int(s.get("at_waypoint", 0)))
    return out


def _xy(p) -> Tuple[float, float]:
    if isinstance(p, (tuple, list)) and len(p) == 2 and hasattr(p[0], "transform"):
        p = p[0]
    if hasattr(p, "transform"):
        l = p.transform.location
        return (l.x, l.y)
    if hasattr(p, "x"):
        return (p.x, p.y)
    return (float(p[0]), float(p[1]))


def path_xy(trajectory: Sequence) -> List[Tuple[float, float]]:
    return [_xy(p) for p in trajectory]


def _cum(pts):
    s = [0.0]
    for a, b in zip(pts, pts[1:]):
        s.append(s[-1] + math.dist(a, b))
    return s


def _curvature(pts) -> List[float]:
    """Discrete curvature (1/m) at each waypoint from the heading change over neighbours."""
    k = [0.0] * len(pts)
    for i in range(1, len(pts) - 1):
        (ax, ay), (bx, by), (cx, cy) = pts[i - 1], pts[i], pts[i + 1]
        h1, h2 = math.atan2(by - ay, bx - ax), math.atan2(cy - by, cx - bx)
        dh = abs((h2 - h1 + math.pi) % (2 * math.pi) - math.pi)
        ds = (math.dist(pts[i - 1], pts[i]) + math.dist(pts[i], pts[i + 1])) / 2
        k[i] = dh / ds if ds > 1e-3 else 0.0
    return k


def _curvature_smooth(pts, half_window_m: float = 3.0) -> List[float]:
    """Curvature (1/m) from the heading change across ±half_window_m of path — what a car actually
    has to turn through. Point-to-point curvature of a 2 m-spaced path turns every small kink (a lane
    change joined sideways) into a 3 m radius and flooded the agent with curve warnings."""
    n, s = len(pts), _cum(pts)
    k = [0.0] * n
    for i in range(1, n - 1):
        a = i
        while a > 0 and s[i] - s[a] < half_window_m:
            a -= 1
        b = i
        while b < n - 1 and s[b] - s[i] < half_window_m:
            b += 1
        if a == i or b == i:
            continue
        (ax, ay), (bx, by), (cx, cy) = pts[a], pts[i], pts[b]
        if math.dist(pts[a], pts[i]) < 1e-3 or math.dist(pts[i], pts[b]) < 1e-3:
            continue
        h1, h2 = math.atan2(by - ay, bx - ax), math.atan2(cy - by, cx - bx)
        dh = abs((h2 - h1 + math.pi) % (2 * math.pi) - math.pi)
        ds = (s[b] - s[a]) / 2.0
        k[i] = dh / ds if ds > 1e-3 else 0.0
    return k


CURVE_MIN_MPS = 2.0        # automatic curve caps never go below this (a tighter "curve" is a path kink)
CURVE_BRAKE_MPS2 = 2.5     # comfortable braking used to start slowing before a curve


def cap_curve_speeds(spec: Dict, trajectory: Sequence, asset_type: str) -> Tuple[Dict, List[str]]:
    """Lower the speed profile wherever the path curves faster than the actor's lateral-acceleration
    limit allows, and start slowing early enough to get there at comfortable braking. Returns the new
    spec and human-readable notes of what changed. Pedestrians are left alone. Waypoint indices
    (stops, triggers) are unchanged."""
    cls = actor_class(asset_type)
    if cls == "pedestrian" or len(trajectory) < 3:
        return spec, []
    c = _TYPE[cls]
    pts = path_xy(trajectory)
    n, s, kap = len(pts), _cum(pts), _curvature_smooth(pts)
    want = [speed_at(spec, i) for i in range(n)]
    cap = [math.sqrt(c["lat"] / k) if k > 1e-4 else float("inf") for k in kap]
    cap = [max(CURVE_MIN_MPS, v) for v in cap]
    brake = min(CURVE_BRAKE_MPS2, float(spec.get("max_decel_mps2") or CURVE_BRAKE_MPS2))
    for i in range(n - 2, -1, -1):          # arrive at each curve already slow
        cap[i] = min(cap[i], math.sqrt(cap[i + 1] ** 2 + 2 * brake * (s[i + 1] - s[i])))
    new = []
    for i in range(n):
        if cap[i] + 1e-6 >= want[i]:
            new.append(want[i])
        else:
            new.append(max(math.floor(cap[i] * 2) / 2.0, min(want[i], CURVE_MIN_MPS)))
    if all(abs(a - b) < 1e-6 for a, b in zip(new, want)):
        return spec, []
    prof = []
    for i, v in enumerate(new):
        if not prof or abs(prof[-1]["speed_mps"] - v) > 1e-6:
            prof.append({"from_waypoint": i, "speed_mps": round(v, 2)})
    out = copy.deepcopy(spec)
    out["speed_profile"] = prof
    notes, i = [], 0
    while i < n:
        if new[i] < want[i] - 1e-6:
            j = i
            while j + 1 < n and new[j + 1] < want[j + 1] - 1e-6:
                j += 1
            lo = min(new[i:j + 1])
            kmax = max(kap[i:j + 1])
            notes.append(f"wp {i}–{j}: {max(want[i:j + 1]):.1f} → as low as {lo:.1f} m/s"
                         + (f" (curve radius ~{1 / kmax:.0f} m)" if kmax > 1e-4 else " (braking into the curve)"))
            i = j + 1
        else:
            i += 1
    return out, notes


def speed_at(spec: Dict, index: int) -> float:
    v = spec["speed_profile"][0]["speed_mps"]
    for seg in spec["speed_profile"]:
        if index >= int(seg["from_waypoint"]):
            v = float(seg["speed_mps"])
    return v


def validate(spec: Dict, trajectory: Sequence, asset_type: str, label: str,
             labels: Sequence[str]) -> Dict[str, List[str]]:
    """Return {"errors": [...], "warnings": [...]} for a normalized spec."""
    errors, warnings = [], []
    c = _TYPE[actor_class(asset_type)]
    n = len(trajectory)
    lo, hi = c["speed"]
    prof = spec.get("speed_profile") or []
    if not prof:
        errors.append("speed_profile is empty")
    elif int(prof[0].get("from_waypoint", -1)) != 0:
        errors.append("speed_profile must start with an entry at from_waypoint 0")
    for seg in prof:
        i, v = seg.get("from_waypoint"), seg.get("speed_mps")
        if not isinstance(i, (int, float)) or not 0 <= int(i) < n:
            errors.append(f"speed_profile from_waypoint {i} is outside the path (0..{n - 1})")
        if not isinstance(v, (int, float)) or not lo <= float(v) <= hi:
            errors.append(f"speed {v} m/s is outside the plausible range for a {actor_class(asset_type)} ({lo}–{hi} m/s)")
    for key, default in (("max_accel_mps2", c["accel"]), ("max_decel_mps2", c["decel"])):
        v = spec.get(key)
        if not isinstance(v, (int, float)) or not 0.2 <= float(v) <= 12.0:
            errors.append(f"{key} must be between 0.2 and 12 m/s² (got {v}; typical {default})")
    st = spec.get("start") or {}
    if not isinstance(st.get("delay_s", 0.0), (int, float)) or float(st.get("delay_s", 0.0)) < 0:
        errors.append("start.delay_s must be a non-negative number")
    trig = st.get("trigger")
    if trig:
        if trig.get("type") != "actor_within":
            errors.append('start.trigger.type must be "actor_within"')
        if trig.get("actor") not in labels or trig.get("actor") == label:
            errors.append(f"start.trigger.actor must be another actor's label, one of {[l for l in labels if l != label]}")
        if not isinstance(trig.get("distance_m"), (int, float)) or not 1.0 <= float(trig["distance_m"]) <= 150.0:
            errors.append("start.trigger.distance_m must be 1–150 m")
    for s in spec.get("stops") or []:
        i, t = s.get("at_waypoint"), s.get("duration_s")
        if not isinstance(i, (int, float)) or not 0 <= int(i) < n:
            errors.append(f"stop at_waypoint {i} is outside the path (0..{n - 1})")
        if not isinstance(t, (int, float)) or not 0 < float(t) <= 120:
            errors.append(f"stop duration_s must be 0–120 s (got {t})")
    if spec.get("end_behavior") not in ("stop", "continue"):
        errors.append('end_behavior must be "stop" or "continue"')
    for name in spec.get("lights") or []:
        if name not in LIGHT_NAMES:
            errors.append(f"unknown light {name!r}; use {list(LIGHT_NAMES)}")
    if errors or n < 2:
        return {"errors": errors, "warnings": warnings}

    # feasibility: curve speed and stopping distance
    pts = path_xy(trajectory)
    kap, s = _curvature_smooth(pts), _cum(pts)
    worst = None
    for i in range(n):
        v = speed_at(spec, i)
        lat = v * v * kap[i]
        if lat > c["lat"] and v > CURVE_MIN_MPS + 1e-6 and (worst is None or lat > worst[1]):
            worst = (i, lat, v, math.sqrt(c["lat"] / kap[i]) if kap[i] > 0 else v)
    if worst:
        warnings.append(f"waypoint {worst[0]}: {worst[2]:.1f} m/s through a curve needs {worst[1]:.1f} m/s² lateral "
                        f"acceleration (> {c['lat']}); the executor will slow to about {worst[3]:.1f} m/s there — "
                        f"lower the speed_profile before the curve")
    decel = float(spec["max_decel_mps2"])
    brake_points = [(int(x["at_waypoint"]), 0.0) for x in spec.get("stops") or []]
    if spec.get("end_behavior") == "stop":
        brake_points.append((n - 1, 0.0))
    prev = [(int(seg["from_waypoint"]), float(seg["speed_mps"])) for seg in prof]
    for j in range(1, len(prev)):
        if prev[j][1] < prev[j - 1][1]:
            brake_points.append(prev[j])
    for idx, target in brake_points:
        v_before = speed_at(spec, max(0, idx - 1))
        need = max(0.0, (v_before ** 2 - target ** 2) / (2 * decel))
        # distance available since the last speed change or stop before idx
        starts = [int(seg["from_waypoint"]) for seg in prof if int(seg["from_waypoint"]) < idx] + \
                 [int(x["at_waypoint"]) for x in spec.get("stops") or [] if int(x["at_waypoint"]) < idx] + [0]
        avail = s[idx] - s[max(starts)]
        if need > avail + 0.5:
            warnings.append(f"slowing from {v_before:.1f} to {target:.1f} m/s by waypoint {idx} needs {need:.0f} m at "
                            f"{decel} m/s² but only {avail:.0f} m is available — the actor will be late")
    return {"errors": errors, "warnings": warnings}


# ─────────────────────────────────────────────────────────────────────────────
# Timing: what the specs imply when all actors run together
# ─────────────────────────────────────────────────────────────────────────────
def simulate(actors: Dict[str, Dict[str, Any]], horizon_s: float = 40.0, dt: float = 0.1) -> Dict[str, Any]:
    """actors: {label: {"path": [(x, y), ...], "spec": normalized spec}}.
    Returns {"dt", "times", "tracks": {label: [(x, y, speed, state)]}, "events": [...]}."""
    st = {}
    for label, a in actors.items():
        pts = a["path"]
        st[label] = {"pts": pts, "s": _cum(pts), "spec": a["spec"], "pos": 0.0, "v": 0.0, "state": "waiting",
                     "wait_t": float((a["spec"].get("start") or {}).get("delay_s") or 0.0),
                     "hold_left": 0.0, "stops_done": set(), "xy": pts[0] if pts else (0.0, 0.0),
                     "total": _cum(pts)[-1] if len(pts) > 1 else 0.0}
    tracks = {l: [] for l in actors}
    events = []
    t = 0.0
    while t <= horizon_s + 1e-9:
        for label, a in st.items():
            spec = a["spec"]
            if a["state"] == "waiting":
                trig = (spec.get("start") or {}).get("trigger")
                a["wait_t"] -= dt if a["wait_t"] > 0 else 0.0
                fired = True
                if trig:
                    other = st.get(trig.get("actor"))
                    fired = bool(other) and math.dist(a["xy"], other["xy"]) <= float(trig["distance_m"])
                if a["wait_t"] <= 1e-9 and fired:
                    a["state"] = "moving"
                    events.append({"t": round(t, 1), "actor": label, "event": "starts" + (
                        f" (trigger: {trig['actor']} within {trig['distance_m']} m)" if trig else
                        (f" (after {spec['start'].get('delay_s')} s)" if spec["start"].get("delay_s") else ""))})
            elif a["state"] == "holding":
                a["hold_left"] -= dt
                if a["hold_left"] <= 0:
                    a["state"] = "moving"
                    events.append({"t": round(t, 1), "actor": label, "event": "resumes after stop"})
            elif a["state"] == "moving" and a["total"] > 0:
                idx = max(0, next((i for i in range(len(a["s"]) - 1, -1, -1) if a["s"][i] <= a["pos"] + 1e-6), 0))
                target = speed_at(spec, idx)
                # upcoming stop / path end: brake so as to arrive at zero speed
                nxt = [(int(x["at_waypoint"]), x) for x in spec.get("stops") or [] if int(x["at_waypoint"]) not in a["stops_done"]
                       and a["s"][int(x["at_waypoint"])] >= a["pos"] - 0.3]
                stop_s = min([a["s"][i] for i, _ in nxt] + ([a["total"]] if spec.get("end_behavior") == "stop" else []), default=None)
                if stop_s is not None:
                    d = max(0.0, stop_s - a["pos"])
                    target = min(target, math.sqrt(max(0.0, 2 * float(spec["max_decel_mps2"]) * d)))
                if a["v"] < target:
                    a["v"] = min(target, a["v"] + float(spec["max_accel_mps2"]) * dt)
                else:
                    a["v"] = max(target, a["v"] - float(spec["max_decel_mps2"]) * dt)
                a["pos"] = min(a["total"], a["pos"] + a["v"] * dt)
                for i, x in nxt:
                    if a["pos"] >= a["s"][i] - 0.3 and a["v"] < 0.3:
                        a["stops_done"].add(i)
                        a["state"], a["hold_left"], a["v"] = "holding", float(x["duration_s"]), 0.0
                        events.append({"t": round(t, 1), "actor": label, "event": f"stops at waypoint {i} for {x['duration_s']} s"})
                        break
                if a["pos"] >= a["total"] - 1e-6:
                    if spec.get("end_behavior") == "continue":
                        a["state"] = "continuing"
                    else:
                        a["state"], a["v"] = "done", 0.0
                    events.append({"t": round(t, 1), "actor": label, "event": "reaches the end of its path"})
            elif a["state"] == "continuing":
                # keep going straight along the last segment direction (timing only)
                pts = a["pts"]
                (x1, y1), (x2, y2) = pts[-2], pts[-1]
                h = math.atan2(y2 - y1, x2 - x1)
                a["xy"] = (a["xy"][0] + a["v"] * dt * math.cos(h), a["xy"][1] + a["v"] * dt * math.sin(h))
            if a["state"] in ("moving", "holding", "done") and a["total"] > 0:
                a["xy"] = _point_at(a["pts"], a["s"], a["pos"])
            tracks[label].append((round(a["xy"][0], 2), round(a["xy"][1], 2), round(a["v"], 2), a["state"]))
        if all(a["state"] == "done" for a in st.values()):
            break
        t += dt
    return {"dt": dt, "steps": len(next(iter(tracks.values()))) if tracks else 0, "tracks": tracks, "events": events}


def _point_at(pts, s, pos):
    if len(pts) < 2:
        return pts[0]
    for i in range(len(s) - 1):
        if pos <= s[i + 1] or i == len(s) - 2:
            seg = s[i + 1] - s[i]
            r = 0.0 if seg <= 1e-9 else min(1.0, max(0.0, (pos - s[i]) / seg))
            return (pts[i][0] + r * (pts[i + 1][0] - pts[i][0]), pts[i][1] + r * (pts[i + 1][1] - pts[i][1]))
    return pts[-1]


def interactions(sim: Dict[str, Any], ego: Optional[str] = None) -> List[str]:
    """Closest approach per pair and path conflict points, from simulate()."""
    tr, dt = sim["tracks"], sim["dt"]
    labels = list(tr)
    lines = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            n = min(len(tr[a]), len(tr[b]))
            if not n:
                continue
            d, k = min((math.dist(tr[a][j][:2], tr[b][j][:2]), j) for j in range(n))
            line = f"{a} × {b}: closest approach {d:.1f} m at t={k * dt:.1f}s ({a} {tr[a][k][2]:.1f} m/s {tr[a][k][3]}, {b} {tr[b][k][2]:.1f} m/s {tr[b][k][3]})"
            best = None
            step = max(1, n // 400)
            for p in range(0, len(tr[a]), step):
                for q in range(0, len(tr[b]), step):
                    dd = math.dist(tr[a][p][:2], tr[b][q][:2])
                    if dd < 2.5 and (best is None or dd < best[0]):
                        best = (dd, p, q)
            if best:
                line += (f"; paths meet near ({tr[a][best[1]][0]:.0f}, {tr[a][best[1]][1]:.0f}) — {a} there at "
                         f"t={best[1] * dt:.1f}s, {b} at t={best[2] * dt:.1f}s (gap {abs(best[1] - best[2]) * dt:.1f}s)")
            lines.append(line)
    return lines


# ─────────────────────────────────────────────────────────────────────────────
# Runtime: the executor's per-tick state machine
# ─────────────────────────────────────────────────────────────────────────────
class MotionController:
    """Decides, each tick, whether an actor waits, holds or moves and at what speed.

    The executor keeps steering with its own controller; this supplies the target
    speed (m/s), a hold flag, and whether to react to other traffic.
    """

    def __init__(self, spec: Dict, plan_xy: Sequence[Tuple[float, float]], label: str):
        self.spec, self.label = spec, label
        self.pts = list(plan_xy)
        self.s = _cum(self.pts) if self.pts else [0.0]
        self.state = "waiting"
        self.t0: Optional[float] = None
        self.hold_until: Optional[float] = None
        self.stops_done: set = set()
        self.v_cmd = 0.0
        self.last_t: Optional[float] = None
        self.peers: Dict[str, Any] = {}        # label -> carla.Actor
        self.events: List[Dict[str, Any]] = []

    def _progress_index(self, loc) -> int:
        best, bi = float("inf"), 0
        for i, p in enumerate(self.pts):
            d = (p[0] - loc.x) ** 2 + (p[1] - loc.y) ** 2
            if d < best:
                best, bi = d, i
        return bi

    def step(self, t: float, actor) -> Dict[str, Any]:
        """-> {"hold": bool, "speed_mps": float, "reactive": {...}}"""
        if self.t0 is None:
            self.t0 = t
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        loc = actor.get_location()
        spec = self.spec
        if self.state == "waiting":
            start = spec.get("start") or {}
            ok = (t - self.t0) >= float(start.get("delay_s") or 0.0)
            trig = start.get("trigger")
            if ok and trig:
                peer = self.peers.get(trig.get("actor"))
                ok = peer is not None and peer.is_alive and peer.get_location().distance(loc) <= float(trig["distance_m"])
            if not ok:
                return {"hold": True, "speed_mps": 0.0, "reactive": spec["reactive"]}
            self.state = "moving"
            self.events.append({"t": round(t - self.t0, 2), "event": "start"})
        if self.state == "holding":
            if t < self.hold_until:
                return {"hold": True, "speed_mps": 0.0, "reactive": spec["reactive"]}
            self.state = "moving"
            self.events.append({"t": round(t - self.t0, 2), "event": "resume"})
        idx = self._progress_index(loc)
        target = speed_at(spec, idx)
        here = self.s[idx] if self.pts else 0.0
        pending = [int(x["at_waypoint"]) for x in spec.get("stops") or [] if int(x["at_waypoint"]) not in self.stops_done]
        brake_to = [self.s[i] for i in pending if self.s[i] >= here - 1.0]
        if spec.get("end_behavior") == "stop" and self.pts:
            brake_to.append(self.s[-1])
        if brake_to:
            d = max(0.0, min(brake_to) - here)
            target = min(target, math.sqrt(2 * float(spec["max_decel_mps2"]) * d))
        # ramp the command within the accel / decel limits
        if self.v_cmd < target:
            self.v_cmd = min(target, self.v_cmd + float(spec["max_accel_mps2"]) * dt) if dt else min(target, self.v_cmd + 0.5)
        else:
            self.v_cmd = max(target, self.v_cmd - float(spec["max_decel_mps2"]) * dt) if dt else target
        for x in spec.get("stops") or []:
            i = int(x["at_waypoint"])
            if i in self.stops_done:
                continue
            if abs(self.s[i] - here) < 1.5 and self._speed(actor) < 0.6:
                self.stops_done.add(i)
                self.state, self.hold_until, self.v_cmd = "holding", t + float(x["duration_s"]), 0.0
                self.events.append({"t": round(t - self.t0, 2), "event": f"stop@{i}"})
                return {"hold": True, "speed_mps": 0.0, "reactive": spec["reactive"]}
        return {"hold": False, "speed_mps": max(0.0, self.v_cmd), "reactive": spec["reactive"]}

    @staticmethod
    def _speed(actor) -> float:
        v = actor.get_velocity()
        return math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

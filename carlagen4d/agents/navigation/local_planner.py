# Copyright (c) 2018-2020 CVC.
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.
#
# Modified: location-based trajectory follower with look-ahead curvature
# detection.  The planner scans upcoming locations for sharp heading changes
# and progressively reduces speed before turns, then restores it afterwards.

"""
LocalPlanner — location-based trajectory follower with curvature-aware
speed control.

  • Plan queue holds  carla.Location  objects (no RoadOption).
  • Steering is derived from the tangent between the current vehicle position
    and the next target location — no road-graph orientation is imposed.
  • A look-ahead curvature scan runs every step.  When a sharp turn is
    detected ahead the target speed is temporarily clamped to a turn-speed
    budget proportional to the severity of the curve.  Speed is restored
    gradually once the apex is cleared.

Curvature bands
───────────────
  GENTLE   |delta| >= 20°  → cap 22 km/h
  MODERATE |delta| >= 45°  → cap 14 km/h
  SHARP    |delta| >= 90°  → cap  8 km/h
  U-TURN   |delta| >= 150° → cap  4 km/h

  "delta" is the heading change between two consecutive tangent vectors
  anywhere within the adaptive look-ahead window.

Look-ahead window
──────────────────
  lookahead_m = max(MIN_LOOKAHEAD_M, speed_m_s × LOOKAHEAD_TIME_S)

  At 30 km/h (~8.3 m/s) with LOOKAHEAD_TIME_S=2.5 → 20.8 m of preview.
  At 60 km/h (~16.7 m/s) → 41.7 m of preview.
  This ensures there is always enough distance to brake before the apex.

Cap release
────────────
  Once the apex leaves the look-ahead window the cap is held for
  APEX_CLEARANCE_LOCS more consumed locations before being lifted,
  preventing speed oscillation right at the apex.
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

from enum import IntEnum
import carla

from agents.navigation.controller import VehiclePIDController
from agents.tools.misc import get_speed


class RoadOption(IntEnum):
    VOID = -1
    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    LANEFOLLOW = 4
    CHANGELANELEFT = 5
    CHANGELANERIGHT = 6



# ─────────────────────────────────────────────────────────────────────────────
# Curvature bands  (ordered most-severe → least-severe)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _CurvatureBand:
    min_delta_deg: float   # absolute heading-change threshold
    max_speed_kmh: float   # speed cap while apex is in look-ahead window
    label: str


_CURVATURE_BANDS = [
    _CurvatureBand(150.0,  4.0, "U-TURN"),
    _CurvatureBand( 90.0,  8.0, "SHARP"),
    _CurvatureBand( 45.0, 14.0, "MODERATE"),
    _CurvatureBand( 20.0, 22.0, "GENTLE"),
]

# Adaptive look-ahead parameters
_MIN_LOOKAHEAD_M  = 15.0   # metres — minimum preview distance
_LOOKAHEAD_TIME_S =  2.5   # seconds — look-ahead = speed × this

# How many consumed locations to wait after the apex exits the window
# before lifting the cap (prevents oscillation).
_APEX_CLEARANCE_LOCS = 3


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────

def _yaw_from_vector(dx: float, dy: float) -> float:
    """Yaw in degrees for displacement (dx, dy) in CARLA coordinates."""
    return math.degrees(math.atan2(dy, dx))


def _heading_delta(yaw_a: float, yaw_b: float) -> float:
    """Signed angular difference yaw_b − yaw_a, normalised to (−180, 180]."""
    return (yaw_b - yaw_a + 180.0) % 360.0 - 180.0


def _make_phantom_waypoint(location: carla.Location, yaw_deg: float):
    """Duck-typed waypoint substitute accepted by VehiclePIDController."""
    class _Phantom:
        def __init__(self, loc, yaw):
            self.transform = carla.Transform(
                loc, carla.Rotation(pitch=0.0, yaw=yaw, roll=0.0)
            )
    return _Phantom(location, yaw_deg)


# ─────────────────────────────────────────────────────────────────────────────
# LocalPlanner
# ─────────────────────────────────────────────────────────────────────────────

class LocalPlanner:
    """
    Follow a  List[carla.Location]  trajectory with curvature-aware speed
    control.

    Every step the planner:
      1. Purges locations already passed.
      2. Scans the upcoming window for the worst heading change.
      3. Clamps the effective speed to the matching band cap if needed.
      4. Builds a phantom waypoint at the target location with the tangent
         yaw and calls the PID controller.
    """

    def __init__(self, vehicle, opt_dict: dict = None, map_inst=None):
        """
        :param vehicle:   carla.Actor to control.
        :param opt_dict:  optional overrides.  Standard keys:
                            dt, target_speed, lateral_control_dict,
                            longitudinal_control_dict, max_throttle,
                            max_brake, max_steering, base_min_distance,
                            distance_ratio, follow_speed_limits.
                          Curvature-tuning keys (all optional):
                            lookahead_time_s  float  (default 2.5 s)
                            min_lookahead_m   float  (default 15.0 m)
        :param map_inst:  carla.Map instance (avoids an RPC call).
        """
        self._vehicle = vehicle
        self._world   = vehicle.get_world()
        self._map     = (
            map_inst if isinstance(map_inst, carla.Map)
            else self._world.get_map()
        )

        # ── PID defaults ──────────────────────────────────────────────────
        self._dt = 1.0 / 20.0
        self._target_speed = 20.0
        self._args_lateral_dict      = {"K_P": 0.75, "K_I": 0.05, "K_D": 0.0,   "dt": self._dt}
        self._args_longitudinal_dict = {"K_P": 0.50, "K_I": 0.025,"K_D": 0.1,   "dt": self._dt}
        self._max_throt          = 0.75
        self._max_brake          = 0.3
        self._max_steer          = 0.8
        self._base_min_distance  = 3.0
        self._distance_ratio     = 0.5
        self._follow_speed_limits = False

        # ── curvature tuning ──────────────────────────────────────────────
        self._lookahead_time_s = _LOOKAHEAD_TIME_S
        self._min_lookahead_m  = _MIN_LOOKAHEAD_M

        if opt_dict:
            _key_map = {
                "dt":                        "_dt",
                "target_speed":              "_target_speed",
                "lateral_control_dict":      "_args_lateral_dict",
                "longitudinal_control_dict": "_args_longitudinal_dict",
                "max_throttle":              "_max_throt",
                "max_brake":                 "_max_brake",
                "max_steering":              "_max_steer",
                "base_min_distance":         "_base_min_distance",
                "distance_ratio":            "_distance_ratio",
                "follow_speed_limits":       "_follow_speed_limits",
                "lookahead_time_s":          "_lookahead_time_s",
                "min_lookahead_m":           "_min_lookahead_m",
            }
            for k, v in opt_dict.items():
                attr = _key_map.get(k)
                if attr:
                    setattr(self, attr, v)

        # ── location queue ────────────────────────────────────────────────
        self._locations_queue: deque = deque(maxlen=10000)

        # ── curvature state ───────────────────────────────────────────────
        self._curvature_speed_cap: Optional[float] = None
        self._apex_clearance_counter: int = 0
        self._active_band_label: str = ""

        # ── PID controller ────────────────────────────────────────────────
        self._vehicle_controller = VehiclePIDController(
            self._vehicle,
            args_lateral=self._args_lateral_dict,
            args_longitudinal=self._args_longitudinal_dict,
            max_throttle=self._max_throt,
            max_brake=self._max_brake,
            max_steering=self._max_steer,
        )

        # Seed the queue so the controller always has a valid initial target
        seed_loc = self._map.get_waypoint(
            self._vehicle.get_location()
        ).transform.location
        self._locations_queue.append(seed_loc)

    # ── plan management ───────────────────────────────────────────────────

    def set_global_plan(self, locations: list, clean_queue: bool = True) -> None:
        """
        Load a new trajectory.

        :param locations:   List[carla.Location]
        :param clean_queue: if True, discard any remaining plan first and
                            reset curvature state.
        """
        if clean_queue:
            self._locations_queue.clear()
            self._curvature_speed_cap    = None
            self._apex_clearance_counter = 0
            self._active_band_label      = ""

        needed = len(locations) + len(self._locations_queue)
        if needed > self._locations_queue.maxlen:
            new_q: deque = deque(maxlen=needed)
            new_q.extend(self._locations_queue)
            self._locations_queue = new_q

        for loc in locations:
            self._locations_queue.append(loc)

    def set_speed(self, speed: float) -> None:
        """Set the cruise target speed in km/h."""
        self._target_speed = speed

    def follow_speed_limits(self, value: bool = True) -> None:
        self._follow_speed_limits = value

    def reset_vehicle(self) -> None:
        self._vehicle = None

    # ── curvature scan ────────────────────────────────────────────────────

    def _scan_curvature(self, vehicle_speed_ms: float):
        """
        Scan upcoming locations for the worst heading change within the
        adaptive look-ahead window.

        Algorithm
        ─────────
          • Convert each consecutive pair of upcoming locations to a tangent
            heading (atan2).
          • Compute the absolute heading delta between successive tangents.
          • Track the maximum delta within the look-ahead distance.
          • Match it against the curvature bands (most-severe first).

        Returns (cap_kmh, label) or (None, "") if the path is smooth.
        """
        lookahead_m = max(
            self._min_lookahead_m,
            vehicle_speed_ms * self._lookahead_time_s,
        )

        locs = list(self._locations_queue)
        if len(locs) < 3:
            return None, ""

        cumulative_dist = 0.0
        worst_delta     = 0.0

        # Seed the initial heading from the first segment
        prev_yaw = _yaw_from_vector(
            locs[1].x - locs[0].x,
            locs[1].y - locs[0].y,
        )

        for i in range(1, len(locs) - 1):
            seg_len = math.hypot(
                locs[i].x - locs[i - 1].x,
                locs[i].y - locs[i - 1].y,
            )
            cumulative_dist += seg_len

            if cumulative_dist > lookahead_m:
                break   # outside the preview window

            curr_yaw = _yaw_from_vector(
                locs[i + 1].x - locs[i].x,
                locs[i + 1].y - locs[i].y,
            )
            delta = abs(_heading_delta(prev_yaw, curr_yaw))
            if delta > worst_delta:
                worst_delta = delta
            prev_yaw = curr_yaw

        for band in _CURVATURE_BANDS:   # most-severe first
            if worst_delta >= band.min_delta_deg:
                return band.max_speed_kmh, band.label

        return None, ""

    # ── main step ─────────────────────────────────────────────────────────

    def run_step(self, debug: bool = False,
                 verbose: bool = False) -> carla.VehicleControl:
        """
        Compute and return vehicle control for one simulation step.

        Effective speed priority:
          1. Speed-limit override (if follow_speed_limits is active).
          2. Curvature cap derived from look-ahead scan.
          3. Operator cruise speed (self._target_speed).

        Effective = min(cruise, curvature_cap).
        """
        if self._follow_speed_limits:
            self._target_speed = self._vehicle.get_speed_limit()

        veh_loc   = self._vehicle.get_location()
        veh_speed = get_speed(self._vehicle) / 3.6   # m/s
        min_dist  = self._base_min_distance + self._distance_ratio * veh_speed

        # ── 1. purge passed locations ─────────────────────────────────────
        n_removed = 0
        for loc in self._locations_queue:
            threshold = 1.0 if len(self._locations_queue) - n_removed == 1 \
                        else min_dist
            if veh_loc.distance(loc) < threshold:
                n_removed += 1
            else:
                break

        for _ in range(n_removed):
            self._locations_queue.popleft()

        # Tick down clearance counter as locations are consumed
        if n_removed > 0 and self._apex_clearance_counter > 0:
            self._apex_clearance_counter = max(
                0, self._apex_clearance_counter - n_removed
            )
            if self._apex_clearance_counter == 0:
                self._curvature_speed_cap = None
                self._active_band_label   = ""

        # ── 2. full stop when plan is exhausted ───────────────────────────
        if not self._locations_queue:
            ctrl = carla.VehicleControl()
            ctrl.steer           = 0.0
            ctrl.throttle        = 0.0
            ctrl.brake           = 1.0
            ctrl.hand_brake      = False
            ctrl.manual_gear_shift = False
            return ctrl

        # ── 3. curvature look-ahead scan ──────────────────────────────────
        new_cap, new_label = self._scan_curvature(veh_speed)

        if new_cap is not None:
            # Tighten the cap if the new reading is more restrictive
            if (self._curvature_speed_cap is None
                    or new_cap < self._curvature_speed_cap):
                self._curvature_speed_cap    = new_cap
                self._active_band_label      = new_label
            # Reset clearance so it counts from the last apex sighting
            self._apex_clearance_counter = _APEX_CLEARANCE_LOCS
        else:
            # No curve in window — begin clearance countdown if not already
            if (self._curvature_speed_cap is not None
                    and self._apex_clearance_counter == 0):
                self._apex_clearance_counter = _APEX_CLEARANCE_LOCS

        # ── 4. effective speed ────────────────────────────────────────────
        effective_speed = self._target_speed
        if self._curvature_speed_cap is not None:
            effective_speed = min(effective_speed, self._curvature_speed_cap)

        if verbose:
            print(
                f"[LocalPlanner] "
                f"speed={veh_speed * 3.6:.1f} km/h  "
                f"cruise={self._target_speed:.1f}  "
                f"effective={effective_speed:.1f}  "
                f"cap={self._curvature_speed_cap}  "
                f"band={self._active_band_label or 'none'}  "
                f"clearance={self._apex_clearance_counter}  "
                # f"queue={len(self._locations_queue)}"
            )

        # ── 5. compute steering target yaw from tangent ───────────────────
        target_loc = self._locations_queue[0]

        # Use look-ahead point for smoother steering
        if len(self._locations_queue) > 1:
            ahead_loc = self._locations_queue[1]
            dx = ahead_loc.x - target_loc.x
            dy = ahead_loc.y - target_loc.y
        else:
            dx = target_loc.x - veh_loc.x
            dy = target_loc.y - veh_loc.y

        dist_2d = math.sqrt(dx * dx + dy * dy)
        if dist_2d < 1e-4:
            target_yaw = self._vehicle.get_transform().rotation.yaw
        else:
            target_yaw = _yaw_from_vector(dx, dy)

        phantom_wp = _make_phantom_waypoint(target_loc, target_yaw)

        if debug:
            color = (
                carla.Color(255, 0, 0) if self._curvature_speed_cap is not None
                else carla.Color(0, 255, 0)
            )
            self._world.debug.draw_point(target_loc, size=0.1,
                                         color=color, life_time=1.0)

        return self._vehicle_controller.run_step(effective_speed, phantom_wp)

    # ── introspection ─────────────────────────────────────────────────────

    def get_plan(self) -> deque:
        """Return the current location queue."""
        return self._locations_queue

    def done(self) -> bool:
        """True when the location queue is empty."""
        return len(self._locations_queue) == 0

    def get_incoming_location(self, steps: int = 3) -> Optional[carla.Location]:
        """
        Return the location *steps* ahead in the queue (or the last one).
        Returns None if the queue is empty.
        """
        if not self._locations_queue:
            return None
        locs = list(self._locations_queue)
        return locs[min(steps, len(locs) - 1)]

    def get_curvature_info(self) -> dict:
        """
        Snapshot of the current curvature state for external consumers
        (BehaviorAgent, HUD, logging).

        Returns:
            {
              "active":     bool         — True if a cap is in effect
              "cap_kmh":    float | None
              "band_label": str          — e.g. "SHARP", "U-TURN"
              "clearance":  int          — steps before cap is lifted
            }
        """
        return {
            "active":     self._curvature_speed_cap is not None,
            "cap_kmh":    self._curvature_speed_cap,
            "band_label": self._active_band_label,
            "clearance":  self._apex_clearance_counter,
        }
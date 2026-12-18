# Copyright (c) 2018-2020 CVC.
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.
#
# Modified: trajectories are now  List[carla.Location]  rather than
# List[Tuple[carla.Waypoint, RoadOption]].  Heading (yaw) is computed from
# the tangent between consecutive locations, so zig-zag and other off-axis
# paths work correctly without causing the actor to snap to road orientation
# or spin 180°.

"""
LocalPlanner — location-based trajectory follower.

Key differences from the waypoint-based version:
  • The plan queue holds  carla.Location  objects only.
  • Steering target yaw is computed from the tangent between the current
    vehicle position and the next target location (or between two consecutive
    locations for look-ahead).
  • No RoadOption is stored; this planner is purely geometric.
  • The longitudinal PID controller still regulates speed.
"""

import math
from collections import deque

import carla

from agents.navigation.controller import VehiclePIDController
from agents.tools.misc import get_speed


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _yaw_from_vector(dx: float, dy: float) -> float:
    """Return yaw in degrees for a displacement (dx, dy) in CARLA coordinates."""
    return math.degrees(math.atan2(dy, dx))


def _angle_diff(target_yaw: float, current_yaw: float) -> float:
    """Signed angular difference in [-180, 180] degrees."""
    diff = (target_yaw - current_yaw + 180.0) % 360.0 - 180.0
    return diff


def _make_phantom_waypoint(location: carla.Location, yaw_deg: float) -> object:
    """
    Build a minimal duck-typed waypoint substitute that the PID lateral
    controller can accept.  The PID only uses  .transform  for the target
    position and orientation.
    """
    class _PhantomWaypoint:
        def __init__(self, loc, yaw):
            self.transform = carla.Transform(
                loc,
                carla.Rotation(pitch=0.0, yaw=yaw, roll=0.0),
            )
    return _PhantomWaypoint(location, yaw_deg)


# ─────────────────────────────────────────────────────────────────────────────
# LocalPlanner
# ─────────────────────────────────────────────────────────────────────────────

class LocalPlanner:
    """
    Follow a trajectory expressed as  List[carla.Location].

    Steering is derived from the tangent between consecutive locations, so the
    actor always faces the direction it is actually travelling — no road-graph
    orientation is imposed.  This allows zigzag, off-road, and lane-crossing
    paths to execute correctly.

    The longitudinal axis is still regulated by a PID speed controller.
    """

    def __init__(self, vehicle, opt_dict: dict = None, map_inst=None):
        """
        :param vehicle: carla.Actor to control.
        :param opt_dict: optional overrides (same keys as original LocalPlanner):
            dt, target_speed, lateral_control_dict, longitudinal_control_dict,
            max_throttle, max_brake, max_steering, base_min_distance,
            distance_ratio, follow_speed_limits.
        :param map_inst: carla.Map instance (optional; avoids extra RPC call).
        """
        self._vehicle = vehicle
        self._world = vehicle.get_world()
        if map_inst and isinstance(map_inst, carla.Map):
            self._map = map_inst
        else:
            self._map = self._world.get_map()

        # ── PID defaults ──────────────────────────────────────────────────
        self._dt = 1.0 / 20.0
        self._target_speed = 20.0          # km/h
        self._args_lateral_dict = {
            "K_P": 0.75, "K_I": 0.05, "K_D": 0.0, "dt": self._dt
        }
        self._args_longitudinal_dict = {
            "K_P": 0.5, "K_I": 0.025, "K_D": 0.1, "dt": self._dt
        }
        self._max_throt = 0.75
        self._max_brake = 0.3
        self._max_steer = 0.8
        self._base_min_distance = 3.0
        self._distance_ratio = 0.5
        self._follow_speed_limits = False

        if opt_dict:
            for k, v in opt_dict.items():
                mapping = {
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
                }
                attr = mapping.get(k)
                if attr:
                    setattr(self, attr, v)

        # ── location queue ────────────────────────────────────────────────
        # Each entry is a carla.Location.
        self._locations_queue: deque = deque(maxlen=10000)

        # ── PID controller ────────────────────────────────────────────────
        self._vehicle_controller = VehiclePIDController(
            self._vehicle,
            args_lateral=self._args_lateral_dict,
            args_longitudinal=self._args_longitudinal_dict,
            max_throttle=self._max_throt,
            max_brake=self._max_brake,
            max_steering=self._max_steer,
        )

        # Seed the queue with the current vehicle location so the controller
        # has a valid initial target.
        seed_loc = self._map.get_waypoint(
            self._vehicle.get_location()
        ).transform.location
        self._locations_queue.append(seed_loc)

    # ── plan management ───────────────────────────────────────────────────

    def set_global_plan(self,
                        locations: list,
                        clean_queue: bool = True) -> None:
        """
        Load a new trajectory.

        :param locations: List[carla.Location] — the path to follow.
        :param clean_queue: if True, discard any remaining plan first.
        """
        if clean_queue:
            self._locations_queue.clear()

        needed = len(locations) + len(self._locations_queue)
        if needed > self._locations_queue.maxlen:
            new_q: deque = deque(maxlen=needed)
            new_q.extend(self._locations_queue)
            self._locations_queue = new_q

        for loc in locations:
            self._locations_queue.append(loc)

    def set_speed(self, speed: float) -> None:
        """Set target cruise speed in km/h."""
        self._target_speed = speed

    def follow_speed_limits(self, value: bool = True) -> None:
        self._follow_speed_limits = value

    def reset_vehicle(self) -> None:
        self._vehicle = None

    # ── main step ─────────────────────────────────────────────────────────

    def run_step(self, debug: bool = False, verbose: bool = False) -> carla.VehicleControl:
        """
        Compute and return vehicle control for one simulation step.

        Steering is based on the tangent from the vehicle's current position
        toward the next target location.  The PID lateral controller receives
        a phantom waypoint constructed at that target with the correct yaw,
        so the underlying PID maths are unchanged.
        """
        if self._follow_speed_limits:
            self._target_speed = self._vehicle.get_speed_limit()

        veh_loc = self._vehicle.get_location()
        veh_speed = get_speed(self._vehicle) / 3.6      # m/s
        min_dist = self._base_min_distance + self._distance_ratio * veh_speed

        # ── purge passed locations ────────────────────────────────────────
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

        if verbose:
            print(
                f"[LocalPlanner] speed={veh_speed:.2f} m/s  "
                f"removed={n_removed}  queue={len(self._locations_queue)}"
            )

        # ── full stop if plan exhausted ───────────────────────────────────
        if not self._locations_queue:
            ctrl = carla.VehicleControl()
            ctrl.steer = 0.0
            ctrl.throttle = 0.0
            ctrl.brake = 1.0
            ctrl.hand_brake = False
            ctrl.manual_gear_shift = False
            return ctrl

        # ── compute steering target yaw from tangent ──────────────────────
        target_loc = self._locations_queue[0]

        # Use a look-ahead point for smoother steering when available.
        if len(self._locations_queue) > 1:
            ahead_loc = self._locations_queue[1]
            dx = ahead_loc.x - target_loc.x
            dy = ahead_loc.y - target_loc.y
        else:
            dx = target_loc.x - veh_loc.x
            dy = target_loc.y - veh_loc.y

        dist_2d = math.sqrt(dx * dx + dy * dy)
        if dist_2d < 1e-4:
            # Locations are coincident — use vehicle heading as fallback
            target_yaw = self._vehicle.get_transform().rotation.yaw
        else:
            target_yaw = _yaw_from_vector(dx, dy)

        # Build a phantom waypoint at the target location with the correct yaw
        phantom_wp = _make_phantom_waypoint(target_loc, target_yaw)

        if debug:
            self._world.debug.draw_point(
                target_loc, size=0.1, color=carla.Color(0, 255, 0), life_time=1.0
            )

        return self._vehicle_controller.run_step(self._target_speed, phantom_wp)

    # ── introspection ─────────────────────────────────────────────────────

    def get_plan(self) -> deque:
        """Return the current location queue."""
        return self._locations_queue

    def done(self) -> bool:
        """True when the location queue is empty."""
        return len(self._locations_queue) == 0

    def get_incoming_location(self, steps: int = 3) -> carla.Location:
        """
        Return the location *steps* ahead in the queue (or the last one).
        Replacement for get_incoming_waypoint_and_direction().
        """
        if len(self._locations_queue) > steps:
            return list(self._locations_queue)[steps]
        try:
            return self._locations_queue[-1]
        except IndexError:
            return None
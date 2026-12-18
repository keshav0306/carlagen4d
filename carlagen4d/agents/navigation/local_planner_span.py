# Copyright (c) 2018-2020 CVC.
# Modified with lookahead curvature-aware control.
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
Local planner with lookahead curvature estimation for smoother trajectory following.

Key improvements over the vanilla planner:
  - Curvature estimator: fits a circle to a window of future waypoints to compute
    signed curvature κ. High |κ| signals a tight curve or U-turn ahead.
  - Blended heading error: mixes the immediate-next-waypoint heading error with a
    mid-lookahead heading error, so the lateral PID starts correcting early.
  - Speed advisor: reduces target speed proportionally to |κ|, avoiding entry into
    tight corners at excessive speed.
"""

import math
import random
from collections import deque
from enum import IntEnum

import carla
import numpy as np

from agents.navigation.controller import VehiclePIDController
from agents.tools.misc import draw_waypoints, get_speed


class RoadOption(IntEnum):
    VOID = -1
    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    LANEFOLLOW = 4
    CHANGELANELEFT = 5
    CHANGELANERIGHT = 6


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _fit_circle_curvature(points: list) -> float:
    """
    Estimate signed curvature of the path defined by a list of (x, y) points
    by fitting the best circle through them via a linear least-squares method
    (Pratt / Taubin style, simplified).

    Returns κ = 1/R with sign:
      positive  → left-curving path (counter-clockwise)
      negative  → right-curving path (clockwise)
      ~0        → straight path

    If fewer than 3 points are provided, returns 0.
    """
    if len(points) < 3:
        return 0.0

    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)

    # Centre data for numerical stability
    cx, cy = xs.mean(), ys.mean()
    xs -= cx
    ys -= cy

    # Least-squares: fit (x-a)^2 + (y-b)^2 = r^2
    # Rewrite as: 2ax + 2by + (r^2 - a^2 - b^2) = x^2 + y^2
    A = np.column_stack([2 * xs, 2 * ys, np.ones(len(xs))])
    b = xs ** 2 + ys ** 2
    result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    a_fit, b_fit = result[0], result[1]

    r = math.sqrt(a_fit ** 2 + b_fit ** 2 + result[2])
    if r < 1e-3:
        return 0.0

    # Determine sign from the cross product of the first two path segments
    # Positive cross → CCW → left turn → positive curvature
    sign = 0.0
    for i in range(1, len(points) - 1):
        dx1 = points[i][0] - points[i - 1][0]
        dy1 = points[i][1] - points[i - 1][1]
        dx2 = points[i + 1][0] - points[i][0]
        dy2 = points[i + 1][1] - points[i][1]
        cross = dx1 * dy2 - dy1 * dx2
        if abs(cross) > 1e-6:
            sign = 1.0 if cross > 0 else -1.0
            break

    return sign / r


def _heading_error_to_waypoint(waypoint, vehicle_transform: carla.Transform, offset: float = 0.0) -> float:
    """
    Return the signed heading error (in radians) from the vehicle's current
    heading to the direction toward `waypoint`.

    Positive → target is to the right of the forward vector (steer right).
    Negative → target is to the left (steer left).
    """
    ego_loc = vehicle_transform.location
    v_vec = vehicle_transform.get_forward_vector()
    v_vec = np.array([v_vec.x, v_vec.y, 0.0])

    if offset != 0.0:
        w_tran = waypoint.transform
        r_vec = w_tran.get_right_vector()
        w_loc = w_tran.location + carla.Location(
            x=offset * r_vec.x, y=offset * r_vec.y
        )
    else:
        w_loc = waypoint.transform.location

    w_vec = np.array([w_loc.x - ego_loc.x, w_loc.y - ego_loc.y, 0.0])

    norm = np.linalg.norm(w_vec) * np.linalg.norm(v_vec)
    if norm < 1e-6:
        return 0.0

    dot = np.clip(np.dot(w_vec, v_vec) / norm, -1.0, 1.0)
    angle = math.acos(dot)

    cross = np.cross(v_vec, w_vec)
    if cross[2] < 0:
        angle *= -1.0

    return angle


# ---------------------------------------------------------------------------
# Lookahead-aware lateral controller
# ---------------------------------------------------------------------------

class LookaheadLateralController:
    """
    Lateral PID controller that blends the heading error to the nearest
    waypoint with the heading error to a waypoint further ahead, weighted
    by estimated path curvature.

    Parameters
    ----------
    lookahead_n : int
        Number of waypoints to look ahead when estimating curvature and
        the far heading error. Larger values → smoother reaction to curves
        but more lag on sharp changes.
    lookahead_weight : float  [0, 1]
        Base weight given to the far (lookahead) heading error in the blend.
        Near-waypoint error weight = 1 - lookahead_weight.
        At high curvature the weight shifts further toward the far error so
        that the vehicle starts turning earlier.
    curvature_weight_boost : float
        Additional weight added to the far error per unit of |κ| (m⁻¹).
        Clipped so the total far weight does not exceed 0.95.
    """

    def __init__(
        self,
        vehicle,
        offset: float = 0.0,
        lookahead_n: int = 8,
        lookahead_weight: float = 0.6,
        curvature_weight_boost: float = 1.5,
        K_P: float = 1.0,
        K_I: float = 0.0,
        K_D: float = 0.0,
        dt: float = 0.03,
    ):
        self._vehicle = vehicle
        self._offset = offset
        self._lookahead_n = lookahead_n
        self._base_lookahead_weight = lookahead_weight
        self._curvature_weight_boost = curvature_weight_boost

        self._k_p = K_P
        self._k_i = K_I
        self._k_d = K_D
        self._dt = dt
        self._e_buffer = deque(maxlen=10)

    def set_offset(self, offset: float):
        self._offset = offset

    def change_parameters(self, K_P, K_I, K_D, dt):
        self._k_p = K_P
        self._k_i = K_I
        self._k_d = K_D
        self._dt = dt

    def run_step(self, waypoint_queue: deque) -> float:
        """
        Compute steering output.

        Parameters
        ----------
        waypoint_queue : deque of (carla.Waypoint, RoadOption)
            The current live waypoint queue from the planner (not consumed).

        Returns
        -------
        float in [-1, 1]
        """
        if not waypoint_queue:
            return 0.0

        vehicle_transform = self._vehicle.get_transform()
        queue_list = list(waypoint_queue)

        # -- Near heading error: toward the immediate next waypoint ----------
        near_wp = queue_list[0][0]
        near_error = _heading_error_to_waypoint(near_wp, vehicle_transform, self._offset)

        # -- Lookahead heading error: toward a waypoint further ahead ---------
        far_idx = min(self._lookahead_n // 2, len(queue_list) - 1)
        far_wp = queue_list[far_idx][0]
        far_error = _heading_error_to_waypoint(far_wp, vehicle_transform, self._offset)

        # -- Curvature estimation from future waypoints -----------------------
        sample_end = min(self._lookahead_n, len(queue_list))
        pts = [
            (queue_list[i][0].transform.location.x,
             queue_list[i][0].transform.location.y)
            for i in range(sample_end)
        ]
        curvature = _fit_circle_curvature(pts)

        # -- Blend near + far errors, boosted by |κ| -------------------------
        w_far = min(
            0.95,
            self._base_lookahead_weight + self._curvature_weight_boost * abs(curvature),
        )
        w_near = 1.0 - w_far
        blended_error = w_near * near_error + w_far * far_error

        # -- PID on blended error --------------------------------------------
        self._e_buffer.append(blended_error)
        if len(self._e_buffer) >= 2:
            _de = (self._e_buffer[-1] - self._e_buffer[-2]) / self._dt
            _ie = sum(self._e_buffer) * self._dt
        else:
            _de = 0.0
            _ie = 0.0

        return float(
            np.clip(
                self._k_p * blended_error + self._k_d * _de + self._k_i * _ie,
                -1.0,
                1.0,
            )
        )


# ---------------------------------------------------------------------------
# Curvature-aware speed advisor
# ---------------------------------------------------------------------------

class CurvatureSpeedAdvisor:
    """
    Reduces target speed when a curve is detected in the lookahead window.

    The adjusted speed is:
        v = v_max / (1 + curvature_gain * |κ|)

    where κ (m⁻¹) is the estimated path curvature and v_max is the planner's
    configured target speed.

    Parameters
    ----------
    curvature_gain : float
        Higher values → more aggressive speed reduction in curves.
        A gain of 10 reduces speed by ~50 % at |κ| = 0.1 m⁻¹ (R = 10 m).
    min_speed_fraction : float
        Floor: speed will never drop below this fraction of v_max.
    lookahead_n : int
        Number of future waypoints to use for curvature estimation.
    """

    def __init__(
        self,
        lookahead_n: int = 8,
        curvature_gain: float = 10.0,
        min_speed_fraction: float = 0.25,
    ):
        self._lookahead_n = lookahead_n
        self._curvature_gain = curvature_gain
        self._min_speed_fraction = min_speed_fraction

    def advise(self, target_speed: float, waypoint_queue: deque) -> float:
        """Return the adjusted target speed (Km/h)."""
        queue_list = list(waypoint_queue)
        sample_end = min(self._lookahead_n, len(queue_list))
        if sample_end < 2:
            return target_speed

        pts = [
            (queue_list[i][0].transform.location.x,
             queue_list[i][0].transform.location.y)
            for i in range(sample_end)
        ]
        curvature = abs(_fit_circle_curvature(pts))
        adjusted = target_speed / (1.0 + self._curvature_gain * curvature)
        floor = self._min_speed_fraction * target_speed
        return max(floor, adjusted)


# ---------------------------------------------------------------------------
# Drop-in replacement for VehiclePIDController
# ---------------------------------------------------------------------------

class LookaheadVehicleController:
    """
    Replaces VehiclePIDController with a lookahead-aware lateral controller
    while keeping the standard longitudinal PID.

    The interface is identical to VehiclePIDController except that
    run_step() takes the full waypoint_queue instead of a single waypoint.

    Extra constructor kwargs (all optional, forwarded to LookaheadLateralController):
      lookahead_n, lookahead_weight, curvature_weight_boost,
      curvature_gain, min_speed_fraction
    """

    def __init__(
        self,
        vehicle,
        args_lateral: dict,
        args_longitudinal: dict,
        offset: float = 0.0,
        max_throttle: float = 0.75,
        max_brake: float = 0.3,
        max_steering: float = 0.8,
        lookahead_n: int = 8,
        lookahead_weight: float = 0.6,
        curvature_weight_boost: float = 1.5,
        curvature_gain: float = 10.0,
        min_speed_fraction: float = 0.25,
    ):
        from agents.navigation.controller import PIDLongitudinalController

        self.max_brake = max_brake
        self.max_throt = max_throttle
        self.max_steer = max_steering
        self.past_steering = 0.0

        self._vehicle = vehicle
        self._lon_controller = PIDLongitudinalController(vehicle, **args_longitudinal)
        self._lat_controller = LookaheadLateralController(
            vehicle,
            offset=offset,
            lookahead_n=lookahead_n,
            lookahead_weight=lookahead_weight,
            curvature_weight_boost=curvature_weight_boost,
            **args_lateral,
        )
        self._speed_advisor = CurvatureSpeedAdvisor(
            lookahead_n=lookahead_n,
            curvature_gain=curvature_gain,
            min_speed_fraction=min_speed_fraction,
        )

    def run_step(self, target_speed: float, waypoint_queue: deque) -> carla.VehicleControl:
        """
        Parameters
        ----------
        target_speed : float
            Desired speed in Km/h (will be modulated by the speed advisor).
        waypoint_queue : deque
            Live queue of (carla.Waypoint, RoadOption) from the planner.
        """
        advised_speed = self._speed_advisor.advise(target_speed, waypoint_queue)
        acceleration = self._lon_controller.run_step(advised_speed)
        current_steering = self._lat_controller.run_step(waypoint_queue)

        control = carla.VehicleControl()
        if acceleration >= 0.0:
            control.throttle = min(acceleration, self.max_throt)
            control.brake = 0.0
        else:
            control.throttle = 0.0
            control.brake = min(abs(acceleration), self.max_brake)

        # Smooth steering rate-limiter (unchanged from vanilla)
        if current_steering > self.past_steering + 0.1:
            current_steering = self.past_steering + 0.1
        elif current_steering < self.past_steering - 0.1:
            current_steering = self.past_steering - 0.1

        steering = (
            min(self.max_steer, current_steering)
            if current_steering >= 0
            else max(-self.max_steer, current_steering)
        )

        control.steer = steering
        control.hand_brake = False
        control.manual_gear_shift = False
        self.past_steering = steering

        return control

    def change_longitudinal_PID(self, args_longitudinal):
        self._lon_controller.change_parameters(**args_longitudinal)

    def change_lateral_PID(self, args_lateral):
        self._lat_controller.change_parameters(**args_lateral)

    def set_offset(self, offset: float):
        self._lat_controller.set_offset(offset)


# ---------------------------------------------------------------------------
# LocalPlanner (lookahead-aware drop-in replacement)
# ---------------------------------------------------------------------------

class LocalPlanner(object):
    """
    Lookahead-aware LocalPlanner.

    Identical public API to the vanilla LocalPlanner. Additional opt_dict keys:

    lookahead_n : int (default 8)
        Number of future waypoints used for curvature estimation and the
        far heading error. Increasing this smooths U-turns further but may
        cause the vehicle to cut corners on routes with many small bends.
        Recommended range: 5–15.

    lookahead_weight : float (default 0.6)
        Base weight [0, 1] of the far heading error in the blended lateral
        error. 0 = pure next-waypoint behaviour (vanilla), 1 = steer entirely
        toward the lookahead point. 0.6 is a good balance for U-turns.

    curvature_weight_boost : float (default 1.5)
        At detected curvature |κ| the far-error weight is boosted by
        curvature_weight_boost * |κ|, capped at 0.95. This ensures the
        vehicle looks even further ahead on tighter curves.

    curvature_gain : float (default 10.0)
        Controls how aggressively speed is reduced in curves.
        v_adjusted = v_max / (1 + curvature_gain * |κ|).

    min_speed_fraction : float (default 0.25)
        Minimum speed as a fraction of target_speed. Prevents the advisor
        from braking to a stop on very tight waypoint sequences.
    """

    def __init__(self, vehicle, opt_dict=None, map_inst=None):
        if opt_dict is None:
            opt_dict = {}

        self._vehicle = vehicle
        self._world = self._vehicle.get_world()

        if map_inst:
            if isinstance(map_inst, carla.Map):
                self._map = map_inst
            else:
                print("Warning: Ignoring the given map as it is not a 'carla.Map'")
                self._map = self._world.get_map()
        else:
            self._map = self._world.get_map()

        self._vehicle_controller = None
        self.target_waypoint = None
        self.target_road_option = None

        self._waypoints_queue = deque(maxlen=10000)
        self._min_waypoint_queue_length = 100
        self._stop_waypoint_creation = False

        # Base parameters
        self._dt = 1.0 / 20.0
        self._target_speed = 20.0          # Km/h
        self._sampling_radius = 2.0
        self._args_lateral_dict = {"K_P": 0.75, "K_I": 0.05, "K_D": 0.0, "dt": self._dt}
        self._args_longitudinal_dict = {"K_P": 0.5, "K_I": 0.025, "K_D": 0.1, "dt": self._dt}
        self._max_throt = 0.75
        self._max_brake = 0.3
        self._max_steer = 0.8
        self._offset = 0.0
        self._base_min_distance = 3.0
        self._distance_ratio = 0.5
        self._follow_speed_limits = False

        # Lookahead parameters
        self._lookahead_n = 4
        self._lookahead_weight = 0.9
        self._curvature_weight_boost = 1.5
        self._curvature_gain = 10.0
        self._min_speed_fraction = 0.25

        # Overload parameters
        if opt_dict:
            if "dt" in opt_dict:
                self._dt = opt_dict["dt"]
            if "target_speed" in opt_dict:
                self._target_speed = opt_dict["target_speed"]
            if "sampling_radius" in opt_dict:
                self._sampling_radius = opt_dict["sampling_radius"]
            if "lateral_control_dict" in opt_dict:
                self._args_lateral_dict = opt_dict["lateral_control_dict"]
            if "longitudinal_control_dict" in opt_dict:
                self._args_longitudinal_dict = opt_dict["longitudinal_control_dict"]
            if "max_throttle" in opt_dict:
                self._max_throt = opt_dict["max_throttle"]
            if "max_brake" in opt_dict:
                self._max_brake = opt_dict["max_brake"]
            if "max_steering" in opt_dict:
                self._max_steer = opt_dict["max_steering"]
            if "offset" in opt_dict:
                self._offset = opt_dict["offset"]
            if "base_min_distance" in opt_dict:
                self._base_min_distance = opt_dict["base_min_distance"]
            if "distance_ratio" in opt_dict:
                self._distance_ratio = opt_dict["distance_ratio"]
            if "follow_speed_limits" in opt_dict:
                self._follow_speed_limits = opt_dict["follow_speed_limits"]
            if "lookahead_n" in opt_dict:
                self._lookahead_n = opt_dict["lookahead_n"]
            if "lookahead_weight" in opt_dict:
                self._lookahead_weight = opt_dict["lookahead_weight"]
            if "curvature_weight_boost" in opt_dict:
                self._curvature_weight_boost = opt_dict["curvature_weight_boost"]
            if "curvature_gain" in opt_dict:
                self._curvature_gain = opt_dict["curvature_gain"]
            if "min_speed_fraction" in opt_dict:
                self._min_speed_fraction = opt_dict["min_speed_fraction"]

        self._init_controller()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def reset_vehicle(self):
        self._vehicle = None

    def _init_controller(self):
        self._vehicle_controller = LookaheadVehicleController(
            self._vehicle,
            args_lateral=self._args_lateral_dict,
            args_longitudinal=self._args_longitudinal_dict,
            offset=self._offset,
            max_throttle=self._max_throt,
            max_brake=self._max_brake,
            max_steering=self._max_steer,
            lookahead_n=self._lookahead_n,
            lookahead_weight=self._lookahead_weight,
            curvature_weight_boost=self._curvature_weight_boost,
            curvature_gain=self._curvature_gain,
            min_speed_fraction=self._min_speed_fraction,
        )

        current_waypoint = self._map.get_waypoint(self._vehicle.get_location())
        self.target_waypoint, self.target_road_option = (
            current_waypoint,
            RoadOption.LANEFOLLOW,
        )
        self._waypoints_queue.append((self.target_waypoint, self.target_road_option))

    # ------------------------------------------------------------------
    # Public API (identical to vanilla LocalPlanner)
    # ------------------------------------------------------------------

    def set_speed(self, speed):
        if self._follow_speed_limits:
            print(
                "WARNING: The max speed is currently set to follow the speed limits. "
                "Use 'follow_speed_limits' to deactivate this"
            )
        self._target_speed = speed

    def follow_speed_limits(self, value=True):
        self._follow_speed_limits = value

    def _compute_next_waypoints(self, k=1):
        available_entries = self._waypoints_queue.maxlen - len(self._waypoints_queue)
        k = min(available_entries, k)

        for _ in range(k):
            last_waypoint = self._waypoints_queue[-1][0]
            next_waypoints = list(last_waypoint.next(self._sampling_radius))

            if len(next_waypoints) == 0:
                break
            elif len(next_waypoints) == 1:
                next_waypoint = next_waypoints[0]
                road_option = RoadOption.LANEFOLLOW
            else:
                road_options_list = _retrieve_options(next_waypoints, last_waypoint)
                road_option = random.choice(road_options_list)
                next_waypoint = next_waypoints[road_options_list.index(road_option)]

            self._waypoints_queue.append((next_waypoint, road_option))

    def set_global_plan(self, current_plan, stop_waypoint_creation=True, clean_queue=True):
        if clean_queue:
            self._waypoints_queue.clear()

        new_plan_length = len(current_plan) + len(self._waypoints_queue)
        if new_plan_length > self._waypoints_queue.maxlen:
            new_waypoint_queue = deque(maxlen=new_plan_length)
            for wp in self._waypoints_queue:
                new_waypoint_queue.append(wp)
            self._waypoints_queue = new_waypoint_queue

        for elem in current_plan:
            self._waypoints_queue.append(elem)

        self._stop_waypoint_creation = stop_waypoint_creation

    def set_offset(self, offset):
        self._vehicle_controller.set_offset(offset)

    def run_step(self, debug=False, verbose=False):
        """
        Execute one planning step.

        The only difference from the vanilla run_step is that
        _vehicle_controller.run_step() receives the entire waypoint_queue
        instead of only target_waypoint, enabling lookahead steering.
        """
        if self._follow_speed_limits:
            self._target_speed = self._vehicle.get_speed_limit()

        if (
            not self._stop_waypoint_creation
            and len(self._waypoints_queue) < self._min_waypoint_queue_length
        ):
            self._compute_next_waypoints(k=self._min_waypoint_queue_length)

        # Purge obsolete waypoints
        veh_location = self._vehicle.get_location()
        veh_location.z = 0
        vehicle_speed = get_speed(self._vehicle) / 3.6
        self._min_distance = self._base_min_distance + self._distance_ratio * vehicle_speed

        num_waypoint_removed = 0
        for waypoint, _ in self._waypoints_queue:
            min_dist = (
                1 if (len(self._waypoints_queue) - num_waypoint_removed == 1)
                else self._min_distance
            )
            if veh_location.distance(waypoint.transform.location) < min_dist:
                num_waypoint_removed += 1
            else:
                break

        if verbose:
            print(
                f"Vehicle location: {veh_location}, speed: {vehicle_speed:.2f} m/s, "
                f"{num_waypoint_removed} waypoints removed, queue length: {len(self._waypoints_queue)}"
            )

        if num_waypoint_removed > 0:
            for _ in range(num_waypoint_removed):
                self._waypoints_queue.popleft()

        if len(self._waypoints_queue) == 0:
            control = carla.VehicleControl()
            control.steer = 0.0
            control.throttle = 0.0
            control.brake = 1.0
            control.hand_brake = False
            control.manual_gear_shift = False
        else:
            self.target_waypoint, self.target_road_option = self._waypoints_queue[0]
            # Pass full queue — lookahead controller uses it for curvature + far error
            control = self._vehicle_controller.run_step(
                self._target_speed, self._waypoints_queue
            )

        if debug:
            draw_waypoints(self._vehicle.get_world(), [self.target_waypoint], 1.0)

        return control

    def get_incoming_waypoint_and_direction(self, steps=3):
        if len(self._waypoints_queue) > steps:
            return self._waypoints_queue[steps]
        try:
            wpt, direction = self._waypoints_queue[-1]
            return wpt, direction
        except IndexError:
            return None, RoadOption.VOID

    def get_plan(self):
        return self._waypoints_queue

    def done(self):
        return len(self._waypoints_queue) == 0


# ---------------------------------------------------------------------------
# Option resolution helpers (unchanged from vanilla)
# ---------------------------------------------------------------------------

def _retrieve_options(list_waypoints, current_waypoint):
    options = []
    for next_waypoint in list_waypoints:
        next_next_waypoint = next_waypoint.next(3.0)[0]
        link = _compute_connection(current_waypoint, next_next_waypoint)
        options.append(link)
    return options


def _compute_connection(current_waypoint, next_waypoint, threshold=35):
    n = next_waypoint.transform.rotation.yaw % 360.0
    c = current_waypoint.transform.rotation.yaw % 360.0
    diff_angle = (n - c) % 180.0
    if diff_angle < threshold or diff_angle > (180 - threshold):
        return RoadOption.STRAIGHT
    elif diff_angle > 90.0:
        return RoadOption.LEFT
    else:
        return RoadOption.RIGHT
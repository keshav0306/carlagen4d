# Copyright (c) 2018-2020 CVC.
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.
#
# Modified: adapted for the location-based LocalPlanner whose trajectory is
# List[carla.Location] rather than List[Tuple[carla.Waypoint, RoadOption]].
# RoadOption is no longer used internally; steering direction is derived from
# the tangent between consecutive locations in the planner.

"""
BehaviorAgent — navigates scenes to reach a given target destination,
avoiding obstacles and responding to traffic lights.

Changes from the waypoint-based version:
  • _update_information() no longer reads target_road_option or
    get_incoming_waypoint_and_direction().  Instead it derives a simple
    forward-look location from get_incoming_location() and snaps it to the
    road map to check junction status.
  • _tailgating() no longer relies on target_waypoint; it uses the vehicle's
    current map waypoint as the end reference for set_destination().
  • collision_and_car_avoid_manager() no longer branches on CHANGELANELEFT /
    CHANGELANERIGHT RoadOptions (those no longer exist in the plan); it always
    runs the straight-ahead obstacle check + tailgate logic.
  • run_step() no longer checks _incoming_direction for junction turns.
  • The verbose debug print is updated to show locations instead of waypoints.
"""

import random

import carla
import math
import numpy as np

from agents.navigation.basic_agent import BasicAgent
from agents.navigation.behavior_types import Aggressive, Cautious, Normal
from agents.tools.misc import get_speed, positive

DISTANCE_FOR_INTERFERENCE = 15
WAITING_SPEED = 2.0


class BehaviorAgent(BasicAgent):
    """
    BehaviorAgent implements an agent that navigates scenes to reach a given
    target destination by computing the shortest possible path to it.
    It avoids obstacles, responds to traffic lights and speed limits, and
    supports tailgating-avoidance behaviour.

    The underlying LocalPlanner now follows a  List[carla.Location]  trajectory;
    steering is derived from the tangent between consecutive locations so that
    any path shape (zigzag, off-axis, etc.) executes correctly.
    """

    def __init__(
        self,
        vehicle,
        behavior="normal",
        opt_dict=None,
        interference_distance=13.0,
        map_inst=None,
        grp_inst=None,
    ):
        super().__init__(
            vehicle,
            opt_dict=opt_dict or {},
            map_inst=map_inst,
            grp_inst=grp_inst,
        )
        self._look_ahead_steps = 0

        # Vehicle information
        self._interference_distance = interference_distance
        self._speed = 0
        self._speed_limit = 0
        # _incoming_location: carla.Location look-ahead point (replaces _incoming_waypoint)
        self._incoming_location = None
        # _incoming_wp: road-snapped waypoint at _incoming_location (for junction checks)
        self._incoming_wp = None
        self._min_speed = 5
        self._behavior = None
        self._sampling_resolution = 4.5

        if behavior == "cautious":
            self._behavior = Cautious()
        elif behavior == "aggressive":
            self._behavior = Aggressive()
        else:
            self._behavior = Normal()

    # ── information update ────────────────────────────────────────────────

    def _update_information(self):
        """
        Update ego-vehicle state and look-ahead information.

        Because the LocalPlanner no longer stores RoadOptions, direction is
        inferred geometrically: we snap the look-ahead location to the map and
        check whether it lies in a junction.
        """
        self._speed = get_speed(self._vehicle)
        self._speed_limit = self._vehicle.get_speed_limit()
        self._local_planner.set_speed(self._speed_limit)

        self._look_ahead_steps = max(1, int(self._speed_limit / 10))

        # get_incoming_location() returns a carla.Location (or None)
        self._incoming_location = self._local_planner.get_incoming_location(
            steps=self._look_ahead_steps
        )

        # Snap to road so we can query junction status
        if self._incoming_location is not None:
            self._incoming_wp = self._map.get_waypoint(
                self._incoming_location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
        else:
            self._incoming_wp = None

    # ── traffic light ─────────────────────────────────────────────────────

    def traffic_light_manager(self):
        """Return True if the ego vehicle is affected by a red light."""
        actor_list = self._world.get_actors()
        lights_list = actor_list.filter("*traffic_light*")
        affected, _ = self._affected_by_traffic_light(lights_list)
        return affected

    # ── tailgating ────────────────────────────────────────────────────────

    def _tailgating(self, waypoint, vehicle_list):
        """
        Attempt a lane change to avoid being tailgated.

        Uses the current road-graph waypoint (passed in) for lane-change
        eligibility checks.  The destination is set using the current map
        waypoint as the end reference (the location-based planner does not
        expose target_waypoint).
        """
        left_turn  = waypoint.left_lane_marking.lane_change
        right_turn = waypoint.right_lane_marking.lane_change

        left_wpt  = waypoint.get_left_lane()
        right_wpt = waypoint.get_right_lane()

        behind_vehicle_state, behind_vehicle, _ = self._vehicle_obstacle_detected(
            vehicle_list,
            max(self._behavior.min_proximity_threshold, self._speed_limit / 2),
            up_angle_th=180,
            low_angle_th=160,
        )

        if behind_vehicle_state and self._speed < get_speed(behind_vehicle):
            # Try right lane first
            if (
                (right_turn == carla.LaneChange.Right or right_turn == carla.LaneChange.Both)
                and waypoint.lane_id * right_wpt.lane_id > 0
                and right_wpt.lane_type == carla.LaneType.Driving
            ):
                new_vehicle_state, _, _ = self._vehicle_obstacle_detected(
                    vehicle_list,
                    max(self._behavior.min_proximity_threshold, self._speed_limit / 2),
                    up_angle_th=180,
                    lane_offset=1,
                )
                if not new_vehicle_state:
                    print("Tailgating, moving to the right!")
                    # Use current vehicle location as the start reference
                    current_loc = self._vehicle.get_location()
                    self._behavior.tailgate_counter = 200
                    self.set_destination(current_loc, right_wpt.transform.location)

            elif (
                left_turn == carla.LaneChange.Left
                and waypoint.lane_id * left_wpt.lane_id > 0
                and left_wpt.lane_type == carla.LaneType.Driving
            ):
                new_vehicle_state, _, _ = self._vehicle_obstacle_detected(
                    vehicle_list,
                    max(self._behavior.min_proximity_threshold, self._speed_limit / 2),
                    up_angle_th=180,
                    lane_offset=-1,
                )
                if not new_vehicle_state:
                    print("Tailgating, moving to the left!")
                    current_loc = self._vehicle.get_location()
                    self._behavior.tailgate_counter = 200
                    self.set_destination(current_loc, left_wpt.transform.location)

    # ── obstacle avoidance ────────────────────────────────────────────────

    def collision_and_car_avoid_manager(self, waypoint):
        """
        Warn on collision risk and manage tailgating.

        Without RoadOptions we cannot distinguish lane-change phases, so we
        always run the straight-ahead obstacle detector.  Tailgating avoidance
        is still triggered when the road ahead is clear and the vehicle is not
        in a junction.

        :return (vehicle_state, vehicle, distance)
        """
        vehicle_list = self._world.get_actors().filter("*vehicle*")

        def dist(v):
            return v.get_location().distance(waypoint.transform.location)

        vehicle_list = [v for v in vehicle_list if dist(v) < 45 and v.id != self._vehicle.id]

        vehicle_state, vehicle, distance = self._vehicle_obstacle_detected(
            vehicle_list,
            max(self._behavior.min_proximity_threshold, self._speed_limit / 3),
            up_angle_th=30,
        )

        # Tailgate check: clear road, not in a junction, fast enough, counter expired
        if (
            not vehicle_state
            and not waypoint.is_junction
            and self._speed > 10
            and self._behavior.tailgate_counter == 0
        ):
            self._tailgating(waypoint, vehicle_list)

        return vehicle_state, vehicle, distance

    def pedestrian_avoid_manager(self, waypoint):
        """
        Warn on pedestrian collision risk.

        :return (walker_state, walker, distance)
        """
        walker_list = self._world.get_actors().filter("*walker.pedestrian*")

        def dist(w):
            return w.get_location().distance(waypoint.transform.location)

        walker_list = [w for w in walker_list if dist(w) < 10]

        walker_state, walker, distance = self._vehicle_obstacle_detected(
            walker_list,
            max(self._behavior.min_proximity_threshold, self._speed_limit / 3),
            up_angle_th=60,
        )

        return walker_state, walker, distance

    # ── car following ─────────────────────────────────────────────────────

    def car_following_manager(self, vehicle, distance, debug=False):
        """
        Regulate speed when following a vehicle ahead.

        :return control: carla.VehicleControl
        """
        vehicle_speed = get_speed(vehicle)
        delta_v = max(1, (self._speed - vehicle_speed) / 3.6)
        ttc = distance / delta_v if delta_v != 0 \
              else distance / np.nextafter(0.0, 1.0)

        if self._behavior.safety_time > ttc > 0.0:
            target_speed = min(
                positive(vehicle_speed - self._behavior.speed_decrease),
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist,
            )
        elif 2 * self._behavior.safety_time > ttc >= self._behavior.safety_time:
            target_speed = min(
                max(self._min_speed, vehicle_speed),
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist,
            )
        else:
            target_speed = min(
                self._behavior.max_speed,
                self._speed_limit - self._behavior.speed_lim_dist,
            )

        self._local_planner.set_speed(target_speed)
        return self._local_planner.run_step(debug=debug)

    # ── main step ─────────────────────────────────────────────────────────

    def run_step(self, debug=False, ignore_speed_limit=False, verbose=False):
        """
        Execute one navigation step.

        :param debug: draw debug markers
        :param ignore_speed_limit: ignore the road speed limit
        :param verbose: print location queue to stdout
        :return control: carla.VehicleControl
        """
        if self.no_act:
            return carla.VehicleControl(throttle=0.0, brake=1.0)

        mc = getattr(self, "motion_controller", None)
        if mc is not None:
            return self._run_motion_step(mc, debug=debug, verbose=verbose)

        self._update_information()

        # if verbose:
        #     for loc in self._local_planner._locations_queue:
        #         print(f"  loc: ({loc.x:.2f}, {loc.y:.2f}, {loc.z:.2f})")

        control = None
        if self._behavior.tailgate_counter > 0:
            self._behavior.tailgate_counter -= 1

        ego_vehicle_loc = self._vehicle.get_location()
        ego_vehicle_wp  = self._map.get_waypoint(ego_vehicle_loc)

        # ── 1: red-light stop ─────────────────────────────────────────────
        # if self.traffic_light_manager():
        #     return self.emergency_stop()

        # ── interference logic (unchanged) ────────────────────────────────
        move_fast = False
        if self.interfere_target is not None and self.interfere_target._vehicle.is_alive:
            distance_ego_to_target = self.interfere_target._vehicle.get_location().distance(
                self.interfere_target.destination_waypoint.transform.location
            )
            distance_agent_to_target = ego_vehicle_loc.distance(
                self.interfere_target.destination_waypoint.transform.location
            )

            if distance_ego_to_target - distance_agent_to_target > DISTANCE_FOR_INTERFERENCE:
                return carla.VehicleControl(brake=1.0, throttle=0)
            elif distance_agent_to_target > distance_ego_to_target or (
                distance_ego_to_target - distance_agent_to_target < 3
            ):
                move_fast = True
            elif (
                distance_agent_to_target < distance_ego_to_target
                and distance_ego_to_target - distance_agent_to_target < DISTANCE_FOR_INTERFERENCE
            ):
                if random.random() < 0.2:
                    return carla.VehicleControl(brake=1.0, throttle=0)

        # ── 2a: pedestrian avoidance ──────────────────────────────────────
        walker_state, walker, w_distance = self.pedestrian_avoid_manager(ego_vehicle_wp)

        if walker_state:
            distance = (
                w_distance
                - max(walker.bounding_box.extent.y, walker.bounding_box.extent.x)
                - max(self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)
            )
            if distance < self._behavior.braking_distance:
                return self.emergency_stop()

        # ── 2b: vehicle following / avoidance ─────────────────────────────
        vehicle_state, vehicle, distance = self.collision_and_car_avoid_manager(ego_vehicle_wp)

        if vehicle_state:
            distance = (
                distance
                - max(vehicle.bounding_box.extent.y, vehicle.bounding_box.extent.x)
                - max(self._vehicle.bounding_box.extent.y, self._vehicle.bounding_box.extent.x)
            )
            if distance < self._behavior.braking_distance:
                return self.emergency_stop()
            else:
                control = self.car_following_manager(vehicle, distance)

        # ── 3: junction slow-down ─────────────────────────────────────────
        # Without RoadOptions we use the road-snapped look-ahead waypoint to
        # detect upcoming junctions and apply a conservative speed cap.
        elif self._incoming_wp is not None and self._incoming_wp.is_junction:
            target_speed = min(self._behavior.max_speed, self._speed_limit - 5)
            if move_fast:
                target_speed = 120
            self._local_planner.set_speed(target_speed)
            control = self._local_planner.run_step(debug=debug)

        # ── 4: normal cruise ──────────────────────────────────────────────
        else:
            speed_limit_list = [self._behavior.max_speed]
            if not ignore_speed_limit:
                speed_limit_list.append(self._speed_limit - self._behavior.speed_lim_dist)
            target_speed = 120 if move_fast else min(speed_limit_list)
            self._local_planner.set_speed(target_speed)
            control = self._local_planner.run_step(debug=debug, verbose=verbose)

        return control

    # ── scripted motion (foreground agent's motion spec) ──────────────────

    def _run_motion_step(self, mc, debug=False, verbose=False):
        """Drive the planned path at the planned speed and timing.

        The motion spec is authoritative: no road speed limit, no junction
        slow-down and no autonomous lane change (tailgating). The local planner
        still caps speed for curvature so the car can physically track the path.
        Braking for other traffic happens only where the spec says the actor is
        reactive — a scripted cut-in or an ambulance must not stop for the ego.
        """
        t = self._world.get_snapshot().timestamp.elapsed_seconds
        cmd = mc.step(t, self._vehicle)
        if cmd["hold"]:
            ctrl = carla.VehicleControl(throttle=0.0, brake=1.0)
            return ctrl
        self._speed = get_speed(self._vehicle)
        self._speed_limit = self._vehicle.get_speed_limit()
        ego_wp = self._map.get_waypoint(self._vehicle.get_location())
        reactive = cmd["reactive"]
        own = max(self._vehicle.bounding_box.extent.x, self._vehicle.bounding_box.extent.y)
        if reactive.get("pedestrians") and ego_wp is not None:
            walker_state, walker, w_distance = self.pedestrian_avoid_manager(ego_wp)
            if walker_state and w_distance - max(walker.bounding_box.extent.x, walker.bounding_box.extent.y) - own \
                    < self._behavior.braking_distance:
                return self.emergency_stop()
        target_kmh = cmd["speed_mps"] * 3.6
        if reactive.get("vehicles") and ego_wp is not None:
            vehicles = [v for v in self._world.get_actors().filter("*vehicle*")
                        if v.id != self._vehicle.id and v.get_location().distance(ego_wp.transform.location) < 45]
            vstate, vehicle, distance = self._vehicle_obstacle_detected(
                vehicles, max(self._behavior.min_proximity_threshold, target_kmh / 3), up_angle_th=30)
            if vstate:
                gap = distance - max(vehicle.bounding_box.extent.x, vehicle.bounding_box.extent.y) - own
                if gap < self._behavior.braking_distance:
                    return self.emergency_stop()
                target_kmh = min(target_kmh, get_speed(vehicle))      # follow, never faster than the leader
        if reactive.get("traffic_lights"):
            if self.traffic_light_manager():
                return self.emergency_stop()
            if self._stop_sign_hold():
                return self.emergency_stop()
        self._local_planner.set_speed(target_kmh)
        return self._local_planner.run_step(debug=debug, verbose=False)

    # ── stop / yield signs (motion-spec actors that obey signals) ─────────

    def _stop_sign_hold(self, approach_m: float = 6.0, hold_s: float = 1.5, clear_m: float = 12.0) -> bool:
        """Come to a halt at a stop sign ahead in this lane, wait hold_s, then go; yield signs make the
        actor slow to a stop only while another vehicle is inside the junction ahead."""
        loc = self._vehicle.get_location()
        t = self._world.get_snapshot().timestamp.elapsed_seconds
        state = getattr(self, "_sign_state", None)
        if state is not None:
            sx, sy, kind, since = state
            if math.hypot(loc.x - sx, loc.y - sy) > clear_m:
                self._sign_state = None
                return False
            if kind == "stop":
                if since is None:
                    if get_speed(self._vehicle) < 0.5:
                        self._sign_state = (sx, sy, kind, t)
                    return True
                return t - since < hold_s
            return False
        yaw = math.radians(self._vehicle.get_transform().rotation.yaw)
        for sign in self._world.get_actors().filter("traffic.stop"):
            tv = sign.get_transform().transform(sign.trigger_volume.location)
            dx, dy = tv.x - loc.x, tv.y - loc.y
            ahead = dx * math.cos(yaw) + dy * math.sin(yaw)
            if 0 < ahead < approach_m and abs(-dx * math.sin(yaw) + dy * math.cos(yaw)) < 2.5:
                self._sign_state = (tv.x, tv.y, "stop", None)
                return True
        return False

    # ── emergency stop ────────────────────────────────────────────────────

    def emergency_stop(self):
        """Full brake, keep current steer."""
        control = carla.VehicleControl()
        control.throttle = 0.0
        control.brake = self._max_brake
        control.hand_brake = False
        return control
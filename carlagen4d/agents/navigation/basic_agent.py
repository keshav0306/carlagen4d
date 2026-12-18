# Copyright (c) 2018-2020 CVC.
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.
#
# Modified: adapted for the location-based LocalPlanner whose plan is
# List[carla.Location] rather than List[Tuple[carla.Waypoint, RoadOption]].
#
# Key changes:
#   • set_destination() / trace_route() extract bare carla.Location lists from
#     the global planner and pass them to LocalPlanner.set_global_plan().
#   • set_global_plan() accepts either List[carla.Location] or the legacy
#     List[Tuple[carla.Waypoint, RoadOption]] and normalises to locations.
#   • _vehicle_obstacle_detected() — get_route_polygon() iterates the location
#     queue instead of (waypoint, road_option) tuples; right-vectors are
#     approximated from consecutive locations since there are no waypoints.
#   • The simplified obstacle path (else branch) uses get_incoming_location()
#     instead of get_incoming_waypoint_and_direction().
#   • _generate_lane_change_path() returns List[carla.Location].
#   • lane_change() passes the location list directly to set_global_plan().
#   • set_destination() no longer reads target_waypoint from the local planner.
#   • RoadOption import kept only where still needed (lane_change eligibility
#     checks inside _generate_lane_change_path use carla.LaneChange, not RoadOption).

"""
BasicAgent — navigates the scene while respecting traffic lights and vehicles.
"""

import math

import carla
from shapely.geometry import Polygon

from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.local_planner import LocalPlanner
from agents.tools.misc import (
    compute_distance,
    get_speed,
    get_trafficlight_trigger_location,
    is_within_distance,
)


class BasicAgent:
    """
    BasicAgent navigates a scene to a destination, avoiding vehicles and
    obeying traffic lights.  The underlying LocalPlanner follows a
    List[carla.Location] trajectory; heading is derived from consecutive
    location tangents so any path shape executes correctly.
    """

    def __init__(self, vehicle, target_speed=20, opt_dict=None,
                 map_inst=None, grp_inst=None):
        self._vehicle = vehicle
        self._world = self._vehicle.get_world()

        if map_inst and isinstance(map_inst, carla.Map):
            self._map = map_inst
        else:
            if map_inst:
                print("Warning: Ignoring the given map as it is not a 'carla.Map'")
            self._map = self._world.get_map()

        self._last_traffic_light = None

        # Base parameters
        self.no_act = False
        self._ignore_traffic_lights = False
        self._ignore_stop_signs = False
        self._ignore_vehicles = False
        self._use_bbs_detection = False
        self._target_speed = target_speed
        self._sampling_resolution = 2.0
        self._base_tlight_threshold = 5.0   # metres
        self._base_vehicle_threshold = 5.0  # metres
        self._speed_ratio = 1
        self._max_brake = 0.5
        self._offset = 0
        self.destination_waypoint = None
        self.interfere_target = None
        self._ego_road_id = None

        opt_dict = opt_dict or {}
        opt_dict["target_speed"] = target_speed

        for key, attr in [
            ("ignore_traffic_lights",  "_ignore_traffic_lights"),
            ("ignore_stop_signs",      "_ignore_stop_signs"),
            ("ignore_vehicles",        "_ignore_vehicles"),
            ("use_bbs_detection",      "_use_bbs_detection"),
            ("sampling_resolution",    "_sampling_resolution"),
            ("base_tlight_threshold",  "_base_tlight_threshold"),
            ("base_vehicle_threshold", "_base_vehicle_threshold"),
            ("max_brake",              "_max_brake"),
            ("offset",                 "_offset"),
        ]:
            if key in opt_dict:
                setattr(self, attr, opt_dict[key])
        if "detection_speed_ratio" in opt_dict:
            self._speed_ratio = opt_dict["detection_speed_ratio"]

        # Local planner (location-based)
        self._local_planner = LocalPlanner(
            self._vehicle, opt_dict=opt_dict, map_inst=self._map
        )

        # Global route planner (still waypoint-based; we strip to locations on use)
        if grp_inst and isinstance(grp_inst, GlobalRoutePlanner):
            self._global_planner = grp_inst
        else:
            if grp_inst:
                print("Warning: Ignoring grp_inst as it is not a GlobalRoutePlanner")
            self._global_planner = GlobalRoutePlanner(
                self._map, self._sampling_resolution
            )

        self._lights_list = self._world.get_actors().filter("*traffic_light*")
        self._lights_map: dict = {}

    # ── speed / mode helpers ──────────────────────────────────────────────

    def add_emergency_stop(self, control):
        control.throttle = 0.0
        control.brake = self._max_brake
        control.hand_brake = False
        return control

    def set_target_speed(self, speed):
        self._target_speed = speed
        self._local_planner.set_speed(speed)

    def follow_speed_limits(self, value=True):
        self._local_planner.follow_speed_limits(value)

    def get_local_planner(self):
        return self._local_planner

    def get_global_planner(self):
        return self._global_planner

    # ── route management ──────────────────────────────────────────────────

    def set_destination(self, end_location, start_location=None,
                        interfere_target=None):
        """
        Build a route from start_location to end_location and load it into
        the local planner as a List[carla.Location].

        If start_location is None the vehicle's current location is used.
        """
        if start_location is None:
            start_location = self._vehicle.get_location()

        start_wp = self._map.get_waypoint(start_location)
        end_wp   = self._map.get_waypoint(end_location)

        self.destination_waypoint = end_wp
        self.interfere_target = interfere_target

        if interfere_target is not None:
            ego_wp = self._map.get_waypoint(
                interfere_target._vehicle.get_location()
            )
            self._ego_road_id = ego_wp.road_id

        locations = self.trace_route(start_wp, end_wp)
        print(f"[BasicAgent] set_destination: {len(locations)} locations "
              f"from {start_location} → {end_location}")
        self._local_planner.set_global_plan(locations, clean_queue=True)

    def set_global_plan(self, plan, stop_waypoint_creation=True,
                        clean_queue=True):
        """
        Load a plan into the local planner.

        Accepts either:
          • List[carla.Location]                         (native format)
          • List[Tuple[carla.Waypoint, RoadOption]]      (legacy format)

        Legacy tuples are silently converted to bare locations.
        stop_waypoint_creation is kept for API compatibility but is ignored
        (the location-based planner never auto-generates waypoints).
        """
        # Normalise legacy (waypoint, road_option) tuples
        if plan and isinstance(plan[0], (tuple, list)):
            plan = [wp.transform.location for wp, _ in plan]

        self._local_planner.set_global_plan(plan, clean_queue=clean_queue)

    def trace_route(self, start_waypoint, end_waypoint):
        """
        Return a List[carla.Location] for the shortest path between two waypoints.
        """
        raw = self._global_planner.trace_route(
            start_waypoint.transform.location,
            end_waypoint.transform.location,
        )
        return [wp.transform.location for wp, _ in raw]

    # ── main step ─────────────────────────────────────────────────────────

    def run_step(self):
        """Execute one navigation step."""
        hazard_detected = False

        vehicle_list  = self._world.get_actors().filter("*vehicle*")
        vehicle_speed = get_speed(self._vehicle) / 3.6

        max_vehicle_distance = self._base_vehicle_threshold + self._speed_ratio * vehicle_speed
        affected_by_vehicle, _, _ = self._vehicle_obstacle_detected(
            vehicle_list, max_vehicle_distance
        )
        if affected_by_vehicle:
            hazard_detected = True

        max_tlight_distance = self._base_tlight_threshold + self._speed_ratio * vehicle_speed
        affected_by_tlight, _ = self._affected_by_traffic_light(
            self._lights_list, max_tlight_distance
        )
        if affected_by_tlight:
            hazard_detected = True

        control = self._local_planner.run_step()
        if hazard_detected:
            control = self.add_emergency_stop(control)
        return control

    def done(self):
        if self.no_act:
            return True
        return self._local_planner.done()

    # ── flag setters ──────────────────────────────────────────────────────

    def ignore_traffic_lights(self, active=True):
        self._ignore_traffic_lights = active

    def ignore_stop_signs(self, active=True):
        self._ignore_stop_signs = active

    def ignore_vehicles(self, active=True):
        self._ignore_vehicles = active

    def set_offset(self, offset):
        """Not applicable to location-based planner — kept for API compatibility."""
        self._offset = offset

    # ── lane change ───────────────────────────────────────────────────────

    def lane_change(self, direction, same_lane_time=0, other_lane_time=0,
                    lane_change_time=2):
        """
        Append a lane-change manoeuvre to the plan.
        Returns the generated List[carla.Location] (empty if impossible).
        """
        speed = self._vehicle.get_velocity().length()
        path = self._generate_lane_change_path(
            self._map.get_waypoint(self._vehicle.get_location()),
            direction,
            same_lane_time   * speed,
            other_lane_time  * speed,
            lane_change_time * speed,
            check=False,
            lane_changes=1,
            step_distance=self._sampling_resolution,
        )
        if not path:
            print("WARNING: Ignoring the lane change as no path was found")
            return []
        # Append to existing queue without clearing it
        self._local_planner.set_global_plan(path, clean_queue=False)
        return path

    # ── traffic light detection ───────────────────────────────────────────

    def _affected_by_traffic_light(self, lights_list=None, max_distance=None):
        if self._ignore_traffic_lights:
            return (False, None)

        if not lights_list:
            lights_list = self._world.get_actors().filter("*traffic_light*")
        if not max_distance:
            max_distance = self._base_tlight_threshold

        if self._last_traffic_light:
            if self._last_traffic_light.state != carla.TrafficLightState.Red:
                self._last_traffic_light = None
            else:
                return (True, self._last_traffic_light)

        ego_location = self._vehicle.get_location()
        ego_wp       = self._map.get_waypoint(ego_location)

        for traffic_light in lights_list:
            if traffic_light.id in self._lights_map:
                trigger_wp = self._lights_map[traffic_light.id]
            else:
                trigger_location = get_trafficlight_trigger_location(traffic_light)
                trigger_wp = self._map.get_waypoint(trigger_location)
                self._lights_map[traffic_light.id] = trigger_wp

            if trigger_wp.transform.location.distance(ego_location) > max_distance:
                continue
            if trigger_wp.road_id != ego_wp.road_id:
                continue

            ve_dir = ego_wp.transform.get_forward_vector()
            wp_dir = trigger_wp.transform.get_forward_vector()
            if ve_dir.x * wp_dir.x + ve_dir.y * wp_dir.y + ve_dir.z * wp_dir.z < 0:
                continue
            if traffic_light.state != carla.TrafficLightState.Red:
                continue
            if is_within_distance(
                trigger_wp.transform, self._vehicle.get_transform(),
                max_distance, [0, 90]
            ):
                self._last_traffic_light = traffic_light
                return (True, traffic_light)

        return (False, None)

    # ── vehicle obstacle detection ────────────────────────────────────────

    def _vehicle_obstacle_detected(
        self, vehicle_list=None, max_distance=None,
        up_angle_th=90, low_angle_th=0, lane_offset=0
    ):
        """
        Check for vehicles blocking the path ahead.

        Route polygon is built from the location queue; right-vectors are
        approximated from consecutive location tangents since waypoints are
        no longer stored in the plan.

        For the simplified (non-bounding-box) check, road/lane matching uses
        the ego waypoint and a look-ahead location snapped to the map.
        """

        def _right_vec_from_tangent(dx, dy):
            """Unit right vector perpendicular to the (dx, dy) forward direction."""
            mag = math.sqrt(dx * dx + dy * dy)
            if mag < 1e-6:
                return 0.0, 0.0
            # right = rotate forward 90° clockwise: (dy/mag, -dx/mag)
            return dy / mag, -dx / mag

        def get_route_polygon():
            route_bb = []
            extent_y = self._vehicle.bounding_box.extent.y
            r_ext =  extent_y + self._offset
            l_ext = -extent_y + self._offset

            # Seed with the ego vehicle front corners using its transform
            r_vec = ego_transform.get_right_vector()
            p1 = ego_location + carla.Location(r_ext * r_vec.x, r_ext * r_vec.y)
            p2 = ego_location + carla.Location(l_ext * r_vec.x, l_ext * r_vec.y)
            route_bb.extend([[p1.x, p1.y, p1.z], [p2.x, p2.y, p2.z]])

            locations = list(self._local_planner.get_plan())
            for i, loc in enumerate(locations):
                if ego_location.distance(loc) > max_distance:
                    break

                # Approximate right vector from tangent between neighbours
                if i < len(locations) - 1:
                    dx = locations[i + 1].x - loc.x
                    dy = locations[i + 1].y - loc.y
                else:
                    dx = loc.x - locations[i - 1].x
                    dy = loc.y - locations[i - 1].y

                rx, ry = _right_vec_from_tangent(dx, dy)
                p1 = carla.Location(loc.x + r_ext * rx, loc.y + r_ext * ry, loc.z)
                p2 = carla.Location(loc.x + l_ext * rx, loc.y + l_ext * ry, loc.z)
                route_bb.extend([[p1.x, p1.y, p1.z], [p2.x, p2.y, p2.z]])

            if len(route_bb) < 3:
                return None
            return Polygon(route_bb)

        if self._ignore_vehicles:
            return (False, None, -1)

        if not vehicle_list:
            vehicle_list = self._world.get_actors().filter("*vehicle*")
        if not max_distance:
            max_distance = self._base_vehicle_threshold

        ego_transform = self._vehicle.get_transform()
        ego_location  = ego_transform.location
        ego_wpt       = self._map.get_waypoint(ego_location)

        if ego_wpt.lane_id < 0 and lane_offset != 0:
            lane_offset *= -1

        ego_front_transform = ego_transform
        ego_front_transform.location += carla.Location(
            self._vehicle.bounding_box.extent.x * ego_transform.get_forward_vector()
        )

        opposite_invasion = (
            abs(self._offset) + self._vehicle.bounding_box.extent.y
            > ego_wpt.lane_width / 2
        )
        use_bbs = self._use_bbs_detection or opposite_invasion or ego_wpt.is_junction

        route_polygon = get_route_polygon()

        # Look-ahead waypoint (road-snapped) for the simplified lane check
        ahead_loc = self._local_planner.get_incoming_location(steps=3)
        ahead_wpt = (
            self._map.get_waypoint(ahead_loc,
                                   project_to_road=True,
                                   lane_type=carla.LaneType.Driving)
            if ahead_loc is not None else None
        )

        for target_vehicle in vehicle_list:
            if target_vehicle.id == self._vehicle.id:
                continue

            target_transform = target_vehicle.get_transform()
            if target_transform.location.distance(ego_location) > max_distance:
                continue

            target_wpt = self._map.get_waypoint(
                target_transform.location, lane_type=carla.LaneType.Any
            )

            # Bounding-box / junction path
            if (use_bbs or target_wpt.is_junction) and route_polygon:
                target_bb       = target_vehicle.bounding_box
                target_vertices = target_bb.get_world_vertices(target_vehicle.get_transform())
                target_polygon  = Polygon([[v.x, v.y, v.z] for v in target_vertices])
                if route_polygon.intersects(target_polygon):
                    return (
                        True, target_vehicle,
                        compute_distance(target_vehicle.get_location(), ego_location),
                    )

            # Simplified road/lane check
            else:
                # Check against ego lane first
                on_ego_lane = (
                    target_wpt.road_id == ego_wpt.road_id
                    and target_wpt.lane_id == ego_wpt.lane_id + lane_offset
                )
                # Fall back to look-ahead lane
                on_ahead_lane = (
                    ahead_wpt is not None
                    and target_wpt.road_id == ahead_wpt.road_id
                    and target_wpt.lane_id == ahead_wpt.lane_id + lane_offset
                )
                if not on_ego_lane and not on_ahead_lane:
                    continue

                target_forward_vector = target_transform.get_forward_vector()
                target_extent = target_vehicle.bounding_box.extent.x
                target_rear_transform = target_transform
                target_rear_transform.location -= carla.Location(
                    x=target_extent * target_forward_vector.x,
                    y=target_extent * target_forward_vector.y,
                )

                if is_within_distance(
                    target_rear_transform, ego_front_transform,
                    max_distance, [low_angle_th, up_angle_th]
                ):
                    return (
                        True, target_vehicle,
                        compute_distance(target_transform.location, ego_transform.location),
                    )

        return (False, None, -1)

    # ── lane change path generation ───────────────────────────────────────

    def _generate_lane_change_path(
        self,
        waypoint,
        direction="left",
        distance_same_lane=10,
        distance_other_lane=25,
        lane_change_distance=25,
        check=True,
        lane_changes=1,
        step_distance=2,
    ):
        """
        Generate a lane-change manoeuvre as a  List[carla.Location].

        Three phases:
          1. Follow current lane for distance_same_lane metres.
          2. Step across to the adjacent lane over lane_change_distance metres
             (repeated lane_changes times).
          3. Follow the new lane for distance_other_lane metres.

        Returns an empty list if the manoeuvre is impossible.
        """
        distance_same_lane   = max(distance_same_lane,   0.1)
        distance_other_lane  = max(distance_other_lane,  0.1)
        lane_change_distance = max(lane_change_distance, 0.1)

        # Work with waypoints internally; extract locations at the end.
        wp_plan = [waypoint]

        # Phase 1 — same lane
        dist = 0.0
        while dist < distance_same_lane:
            nexts = wp_plan[-1].next(step_distance)
            if not nexts:
                return []
            nxt = nexts[0]
            dist += nxt.transform.location.distance(wp_plan[-1].transform.location)
            wp_plan.append(nxt)

        # Phase 2 — lane change(s)
        per_change = lane_change_distance / lane_changes
        for _ in range(lane_changes):
            nexts = wp_plan[-1].next(per_change)
            if not nexts:
                return []
            nxt = nexts[0]

            if direction == "left":
                if check and str(nxt.lane_change) not in ["Left", "Both"]:
                    return []
                side_wp = nxt.get_left_lane()
            elif direction == "right":
                if check and str(nxt.lane_change) not in ["Right", "Both"]:
                    return []
                side_wp = nxt.get_right_lane()
            else:
                return []

            if not side_wp or side_wp.lane_type != carla.LaneType.Driving:
                return []
            wp_plan.append(side_wp)

        # Phase 3 — other lane
        dist = 0.0
        while dist < distance_other_lane:
            nexts = wp_plan[-1].next(step_distance)
            if not nexts:
                return []
            nxt = nexts[0]
            dist += nxt.transform.location.distance(wp_plan[-1].transform.location)
            wp_plan.append(nxt)

        return [wp.transform.location for wp in wp_plan]
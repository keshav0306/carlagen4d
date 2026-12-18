# Copyright (c) # Copyright (c) 2018-2020 CVC.
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.


"""
This module provides GlobalRoutePlanner implementation.
"""

import math

import carla
import networkx as nx
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from enum import IntEnum
from typing import List
import os

# from agents.navigation.local_planner import RoadOption
# from agents.tools.misc import vector

class RoadOption(IntEnum):
    """
    RoadOption represents the possible topological configurations when moving from a segment of lane to other.

    """

    VOID = -1
    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    LANEFOLLOW = 4
    CHANGELANELEFT = 5
    CHANGELANERIGHT = 6

def vector(location_1, location_2):
    """
    Returns the unit vector from location_1 to location_2

        :param location_1, location_2: carla.Location objects
    """
    x = location_2.x - location_1.x
    y = location_2.y - location_1.y
    z = location_2.z - location_1.z
    norm = np.linalg.norm([x, y, z]) + np.finfo(float).eps

    return [x / norm, y / norm, z / norm]


class GlobalRoutePlanner(object):
    """
    This class provides a very high level route plan.
    """

    def __init__(self, wmap, sampling_resolution):
        self._sampling_resolution = sampling_resolution
        self._wmap = wmap
        self._topology = None
        self._graph = None
        self._id_map = None
        self._road_id_to_edge = None

        self._intersection_end_node = -1
        self._previous_decision = RoadOption.VOID

        # Build the graph
        self._build_topology()
        self._build_graph()
        self._find_loose_ends()
        self._lane_change_link()
        # self.visualize_topology()
        # self.visualize_topology_paths()

    def trace_route(self, origin, destination):
        """
        This method returns list of (carla.Waypoint, RoadOption)
        from origin to destination
        """
        route_trace = []
        route = self._path_search(origin, destination)
        current_waypoint = self._wmap.get_waypoint(origin)
        destination_waypoint = self._wmap.get_waypoint(destination)

        for i in range(len(route) - 1):
            road_option = self._turn_decision(i, route)
            edge = self._graph.edges[route[i], route[i + 1]]
            path = []

            if edge["type"] != RoadOption.LANEFOLLOW and edge["type"] != RoadOption.VOID:
                route_trace.append((current_waypoint, road_option))
                exit_wp = edge["exit_waypoint"]
                n1, n2 = self._road_id_to_edge[exit_wp.road_id][exit_wp.section_id][exit_wp.lane_id]
                next_edge = self._graph.edges[n1, n2]
                if next_edge["path"]:
                    closest_index = self._find_closest_in_list(current_waypoint, next_edge["path"])
                    closest_index = min(len(next_edge["path"]) - 1, closest_index + 5)
                    current_waypoint = next_edge["path"][closest_index]
                else:
                    current_waypoint = next_edge["exit_waypoint"]
                route_trace.append((current_waypoint, road_option))

            else:
                path = path + [edge["entry_waypoint"]] + edge["path"] + [edge["exit_waypoint"]]
                closest_index = self._find_closest_in_list(current_waypoint, path)
                for waypoint in path[closest_index:]:
                    current_waypoint = waypoint
                    route_trace.append((current_waypoint, road_option))
                    if (
                        len(route) - i <= 2
                        and waypoint.transform.location.distance(destination)
                        < 2 * self._sampling_resolution
                    ):
                        break
                    elif (
                        len(route) - i <= 2
                        and current_waypoint.road_id == destination_waypoint.road_id
                        and current_waypoint.section_id == destination_waypoint.section_id
                        and current_waypoint.lane_id == destination_waypoint.lane_id
                    ):
                        destination_index = self._find_closest_in_list(destination_waypoint, path)
                        if closest_index > destination_index:
                            break

        return route_trace

    def _build_topology(self):
        """
        This function retrieves topology from the server as a list of
        road segments as pairs of waypoint objects, and processes the
        topology into a list of dictionary objects with the following attributes

        - entry (carla.Waypoint): waypoint of entry point of road segment
        - entryxyz (tuple): (x,y,z) of entry point of road segment
        - exit (carla.Waypoint): waypoint of exit point of road segment
        - exitxyz (tuple): (x,y,z) of exit point of road segment
        - path (list of carla.Waypoint):  list of waypoints between entry to exit, separated by the resolution
        """
        self._topology = []
        # Retrieving waypoints to construct a detailed topology
        for segment in tqdm(self._wmap.get_topology()):
            wp1, wp2 = segment[0], segment[1]
            # print(wp1.road_id, wp1.section_id, wp1.lane_id, "->", wp2.road_id, wp2.section_id, wp2.lane_id)
            l1, l2 = wp1.transform.location, wp2.transform.location
            # Rounding off to avoid floating point imprecision
            x1, y1, z1, x2, y2, z2 = np.round([l1.x, l1.y, l1.z, l2.x, l2.y, l2.z], 0)
            wp1.transform.location, wp2.transform.location = l1, l2
            seg_dict = dict()
            seg_dict["entry"], seg_dict["exit"] = wp1, wp2
            seg_dict["entryxyz"], seg_dict["exitxyz"] = (x1, y1, z1), (x2, y2, z2)
            seg_dict["road_type"] = wp1.lane_type
            seg_dict["path"] = []
            endloc = wp2.transform.location
            if wp1.transform.location.distance(endloc) > self._sampling_resolution:
                w = wp1.next(self._sampling_resolution)[0]
                # print(w.transform.location, endloc, w.road_id, w.section_id, w.lane_id)
                # if(w.road_id == 21 and w.lane_id == -1):
                #     print(w.get_left_lane(), w.get_right_lane())
                #     exit(0)
                while w.transform.location.distance(endloc) > self._sampling_resolution:
                    seg_dict["path"].append(w)
                    next_ws = w.next(self._sampling_resolution)
                    # print(next_ws[0].transform.location)
                    if len(next_ws) == 0:
                        break
                    w = next_ws[0]
            else:
                next_wps = wp1.next(self._sampling_resolution)
                if len(next_wps) == 0:
                    continue
                seg_dict["path"].append(next_wps[0])
            self._topology.append(seg_dict)

    def _build_graph(self):
        """
        This function builds a networkx graph representation of topology, creating several class attributes:
        - graph (networkx.DiGraph): networkx graph representing the world map, with:
            Node properties:
                vertex: (x,y,z) position in world map
            Edge properties:
                entry_vector: unit vector along tangent at entry point
                exit_vector: unit vector along tangent at exit point
                net_vector: unit vector of the chord from entry to exit
                intersection: boolean indicating if the edge belongs to an  intersection
        - id_map (dictionary): mapping from (x,y,z) to node id
        - road_id_to_edge (dictionary): map from road id to edge in the graph
        """

        self._graph = nx.DiGraph()
        self._id_map = dict()  # Map with structure {(x,y,z): id, ... }
        self._road_id_to_edge = dict()  # Map with structure {road_id: {lane_id: edge, ... }, ... }
        self.compressed_graph = {}  # Map with structure {(road_id, lane_id): edge, ... }
        self._seen_sidewalk = set()
        seen_sidewalk = set()
        SIDEWALK_TYPES = {
            carla.LaneType.Sidewalk,
            carla.LaneType.Shoulder,
            carla.LaneType.Parking
        }

        for segment in self._topology:
            entry_xyz, exit_xyz = segment["entryxyz"], segment["exitxyz"]
            path = segment["path"]
            entry_wp, exit_wp = segment["entry"], segment["exit"]
            intersection = entry_wp.is_junction
            road_id, section_id, lane_id = entry_wp.road_id, entry_wp.section_id, entry_wp.lane_id

            for vertex in entry_xyz, exit_xyz:
                # Adding unique nodes and populating id_map
                if vertex not in self._id_map:
                    new_id = len(self._id_map)
                    self._id_map[vertex] = new_id
                    self._graph.add_node(new_id, vertex=vertex)
            n1 = self._id_map[entry_xyz]
            n2 = self._id_map[exit_xyz]
            if road_id not in self._road_id_to_edge:
                self._road_id_to_edge[road_id] = dict()
            if section_id not in self._road_id_to_edge[road_id]:
                self._road_id_to_edge[road_id][section_id] = dict()
            self._road_id_to_edge[road_id][section_id][lane_id] = (n1, n2)

            entry_carla_vector = entry_wp.transform.rotation.get_forward_vector()
            exit_carla_vector = exit_wp.transform.rotation.get_forward_vector()

            # Adding edge with attributes
            self._graph.add_edge(
                n1,
                n2,
                length=len(path) + 1,
                path=path,
                entry_waypoint=entry_wp,
                exit_waypoint=exit_wp,
                entry_vector=np.array(
                    [entry_carla_vector.x, entry_carla_vector.y, entry_carla_vector.z]
                ),
                exit_vector=np.array(
                    [exit_carla_vector.x, exit_carla_vector.y, exit_carla_vector.z]
                ),
                net_vector=vector(entry_wp.transform.location, exit_wp.transform.location),
                intersection=intersection,
                road_id=road_id,
                section_id=section_id,
                lane_id=lane_id,
                type=RoadOption.LANEFOLLOW,
                road_type=entry_wp.lane_type
            )

            # === SIDEWALK / SHOULDER COLLECTION ===
            self.add_sidewalks_for_segment(entry_wp)

            self.compressed_graph[f"({road_id}, {lane_id})"] = {"entry": self.location_to_vec(entry_wp.transform.location), "exit": self.location_to_vec(exit_wp.transform.location), "num_waypoints": len(path), "intersection": intersection, "road_type": str(entry_wp.lane_type)}
            # self.compressed_graph[f"({n1}, {n2})"] = {"road_id": road_id, "lane_id": lane_id, "entry": self.location_to_vec(entry_wp.transform.location), "exit": self.location_to_vec(exit_wp.transform.location), "num_waypoints": len(path), "intersection": intersection}
        
        self.add_sidewalks_to_topology()

    def location_to_vec(self, location):
        return [location.x, location.y, location.z]

    def _find_loose_ends(self):
        """
        This method finds road segments that have an unconnected end, and
        adds them to the internal graph representation
        """
        count_loose_ends = 0
        hop_resolution = self._sampling_resolution
        for segment in self._topology:
            end_wp = segment["exit"]
            exit_xyz = segment["exitxyz"]
            road_id, section_id, lane_id = end_wp.road_id, end_wp.section_id, end_wp.lane_id
            if (
                road_id in self._road_id_to_edge
                and section_id in self._road_id_to_edge[road_id]
                and lane_id in self._road_id_to_edge[road_id][section_id]
            ):
                pass
            else:
                count_loose_ends += 1
                if road_id not in self._road_id_to_edge:
                    self._road_id_to_edge[road_id] = dict()
                if section_id not in self._road_id_to_edge[road_id]:
                    self._road_id_to_edge[road_id][section_id] = dict()
                n1 = self._id_map[exit_xyz]
                n2 = -1 * count_loose_ends
                self._road_id_to_edge[road_id][section_id][lane_id] = (n1, n2)
                next_wp = end_wp.next(hop_resolution)
                path = []
                while (
                    next_wp is not None
                    and next_wp
                    and next_wp[0].road_id == road_id
                    and next_wp[0].section_id == section_id
                    and next_wp[0].lane_id == lane_id
                ):
                    path.append(next_wp[0])
                    next_wp = next_wp[0].next(hop_resolution)
                if path:
                    n2_xyz = (
                        path[-1].transform.location.x,
                        path[-1].transform.location.y,
                        path[-1].transform.location.z,
                    )
                    self._graph.add_node(n2, vertex=n2_xyz)
                    self._graph.add_edge(
                        n1,
                        n2,
                        length=len(path) + 1,
                        path=path,
                        entry_waypoint=end_wp,
                        exit_waypoint=path[-1],
                        entry_vector=None,
                        exit_vector=None,
                        net_vector=None,
                        intersection=end_wp.is_junction,
                        type=RoadOption.LANEFOLLOW,
                    )

    def _lane_change_link(self):
        """
        This method places zero cost links in the topology graph
        representing availability of lane changes.
        """

        for segment in self._topology:
            left_found, right_found = False, False

            for waypoint in segment["path"]:
                if not segment["entry"].is_junction:
                    next_waypoint, next_road_option, next_segment = None, None, None

                    if (
                        waypoint.right_lane_marking
                        and waypoint.right_lane_marking.lane_change & carla.LaneChange.Right
                        and not right_found
                    ):
                        next_waypoint = waypoint.get_right_lane()
                        if (
                            next_waypoint is not None
                            and next_waypoint.lane_type == carla.LaneType.Driving
                            and waypoint.road_id == next_waypoint.road_id
                        ):
                            next_road_option = RoadOption.CHANGELANERIGHT
                            next_segment = self._localize(next_waypoint.transform.location)
                            if next_segment is not None:
                                self._graph.add_edge(
                                    self._id_map[segment["entryxyz"]],
                                    next_segment[0],
                                    entry_waypoint=waypoint,
                                    exit_waypoint=next_waypoint,
                                    intersection=False,
                                    exit_vector=None,
                                    path=[],
                                    length=0,
                                    type=next_road_option,
                                    change_waypoint=next_waypoint,
                                )
                                right_found = True
                    if (
                        waypoint.left_lane_marking
                        and waypoint.left_lane_marking.lane_change & carla.LaneChange.Left
                        and not left_found
                    ):
                        next_waypoint = waypoint.get_left_lane()
                        if (
                            next_waypoint is not None
                            and next_waypoint.lane_type == carla.LaneType.Driving
                            and waypoint.road_id == next_waypoint.road_id
                        ):
                            next_road_option = RoadOption.CHANGELANELEFT
                            next_segment = self._localize(next_waypoint.transform.location)
                            if next_segment is not None:
                                self._graph.add_edge(
                                    self._id_map[segment["entryxyz"]],
                                    next_segment[0],
                                    entry_waypoint=waypoint,
                                    exit_waypoint=next_waypoint,
                                    intersection=False,
                                    exit_vector=None,
                                    path=[],
                                    length=0,
                                    type=next_road_option,
                                    change_waypoint=next_waypoint,
                                )
                                left_found = True
                if left_found and right_found:
                    break

    def add_sidewalks_to_topology(self):
        """
        This method iterates through the topology segments and adds sidewalk/shoulder chains as new edges in the graph
        """

        for edge in self._graph.edges(data=True):
            seg_dict = dict()
            n1, n2 = edge[0], edge[1]
            seg_dict["entry"] = edge[2]["entry_waypoint"]
            seg_dict["exit"] = edge[2]["exit_waypoint"]
            seg_dict["entryxyz"] = self._graph.nodes[n1]["vertex"]
            seg_dict["exitxyz"] = self._graph.nodes[n2]["vertex"]
            seg_dict["path"] = edge[2]["path"]
            seg_dict["road_type"] = edge[2]["road_type"]
            self._topology.append(seg_dict)

    def add_sidewalks_for_segment(self, entry_wp):
        sidewalk_chains = self._collect_sidewalk_chain(entry_wp)

        for sw_entry, chain in sidewalk_chains:
            # print(f"Adding sidewalk chain for lane ({sw_entry.road_id}, {sw_entry.lane_id}), length: {len(chain)}")
            sw_entry_xyz = tuple(np.round([
                sw_entry.transform.location.x,
                sw_entry.transform.location.y,
                sw_entry.transform.location.z
            ], 0))

            sw_exit = chain[-1]
            sw_exit_xyz = tuple(np.round([
                sw_exit.transform.location.x,
                sw_exit.transform.location.y,
                sw_exit.transform.location.z
            ], 0))

            # Add nodes if needed
            for vertex in (sw_entry_xyz, sw_exit_xyz):
                if vertex not in self._id_map:
                    new_id = len(self._id_map)
                    self._id_map[vertex] = new_id
                    self._graph.add_node(new_id, vertex=vertex)
                

            n1_sw = self._id_map[sw_entry_xyz]
            n2_sw = self._id_map[sw_exit_xyz]


            road_id, section_id, lane_id = sw_entry.road_id, sw_entry.section_id, sw_entry.lane_id
            if road_id not in self._road_id_to_edge:
                self._road_id_to_edge[road_id] = dict()
            if section_id not in self._road_id_to_edge[road_id]:
                self._road_id_to_edge[road_id][section_id] = dict()
            self._road_id_to_edge[road_id][section_id][lane_id] = (n1_sw, n2_sw)

            # Add edge
            self._graph.add_edge(
                n1_sw,
                n2_sw,
                length=len(chain),
                path=chain[1:-1],
                entry_waypoint=sw_entry,
                exit_waypoint=sw_exit,
                entry_vector=np.array([
                    sw_entry.transform.rotation.get_forward_vector().x,
                    sw_entry.transform.rotation.get_forward_vector().y,
                    sw_entry.transform.rotation.get_forward_vector().z
                ]),
                exit_vector=np.array([
                    sw_exit.transform.rotation.get_forward_vector().x,
                    sw_exit.transform.rotation.get_forward_vector().y,
                    sw_exit.transform.rotation.get_forward_vector().z
                ]),
                net_vector=vector(
                    sw_entry.transform.location,
                    sw_exit.transform.location
                ),
                intersection=sw_entry.is_junction,
                road_id=sw_entry.road_id,
                section_id=sw_entry.section_id,
                lane_id=sw_entry.lane_id,
                type=RoadOption.LANEFOLLOW,
                road_type=sw_entry.lane_type
            )

            # Compressed graph entry
            key = f"({sw_entry.road_id}, {sw_entry.lane_id})"
            if key not in self.compressed_graph:
                self.compressed_graph[key] = {
                    "entry": self.location_to_vec(sw_entry.transform.location),
                    "exit": self.location_to_vec(sw_exit.transform.location),
                    "num_waypoints": len(chain),
                    "intersection": sw_entry.is_junction,
                    "road_type": str(sw_entry.lane_type)
                }

    def _collect_sidewalk_chain(self, wp):
        chains = []

        for get_fn in (lambda w: w.get_left_lane(),
                    lambda w: w.get_right_lane()):

            nbr = get_fn(wp)
            if nbr is None:
                continue

            if nbr.lane_type not in {
                carla.LaneType.Sidewalk,
                carla.LaneType.Shoulder,
                carla.LaneType.Parking
            }:
                continue

            sid = (nbr.road_id, nbr.section_id, nbr.lane_id)

            if sid in self._seen_sidewalk:
                continue

            self._seen_sidewalk.add(sid)

            chain = [nbr]
            cur = nbr

            for _ in range(150):  # safety cap
                nxts = cur.next(self._sampling_resolution)
                if not nxts:
                    break

                nxt = nxts[0]

                if (nxt.road_id != nbr.road_id or
                    nxt.section_id != nbr.section_id or
                    nxt.lane_id != nbr.lane_id):
                    break

                chain.append(nxt)
                cur = nxt

            if len(chain) >= 2:
                chains.append((nbr, chain))

        return chains

    def _localize(self, location):
        """
        This function finds the road segment that a given location
        is part of, returning the edge it belongs to
        """
        waypoint = self._wmap.get_waypoint(location)
        edge = None
        try:
            edge = self._road_id_to_edge[waypoint.road_id][waypoint.section_id][waypoint.lane_id]
        except KeyError:
            pass
        return edge
    
    def _is_sidewalk_like(self, lane_type):
        # return lane_type in [carla.LaneType.Sidewalk, carla.LaneType.Shoulder]
        return lane_type in [carla.LaneType.Sidewalk, carla.LaneType.Parking, carla.LaneType.Shoulder]
    
    def _distance_heuristic(self, n1, n2):
        """
        Distance heuristic calculator for path searching
        in self._graph
        """
        l1 = np.array(self._graph.nodes[n1]["vertex"])
        l2 = np.array(self._graph.nodes[n2]["vertex"])
        return np.linalg.norm(l1 - l2)

    def _path_search(self, origin, destination):
        """
        This function finds the shortest path connecting origin and destination
        using A* search with distance heuristic.
        origin      :   carla.Location object of start position
        destination :   carla.Location object of of end position
        return      :   path as list of node ids (as int) of the graph self._graph
        connecting origin and destination
        """
        start, end = self._localize(origin), self._localize(destination)
        # print(start, end)
        # print(origin, destination)
        # exit(0)
        route = nx.astar_path(
            self._graph,
            source=start[0],
            target=end[0],
            heuristic=self._distance_heuristic,
            weight="length",
        )
        route.append(end[1])
        return route

    def _successive_last_intersection_edge(self, index, route):
        """
        This method returns the last successive intersection edge
        from a starting index on the route.
        This helps moving past tiny intersection edges to calculate
        proper turn decisions.
        """

        last_intersection_edge = None
        last_node = None
        for node1, node2 in [(route[i], route[i + 1]) for i in range(index, len(route) - 1)]:
            candidate_edge = self._graph.edges[node1, node2]
            if node1 == route[index]:
                last_intersection_edge = candidate_edge
            if candidate_edge["type"] == RoadOption.LANEFOLLOW and candidate_edge["intersection"]:
                last_intersection_edge = candidate_edge
                last_node = node2
            else:
                break

        return last_node, last_intersection_edge

    def _turn_decision(self, index, route, threshold=math.radians(35)):
        """
        This method returns the turn decision (RoadOption) for pair of edges
        around current index of route list
        """

        decision = None
        previous_node = route[index - 1]
        current_node = route[index]
        next_node = route[index + 1]
        next_edge = self._graph.edges[current_node, next_node]
        if index > 0:
            if (
                self._previous_decision != RoadOption.VOID
                and self._intersection_end_node > 0
                and self._intersection_end_node != previous_node
                and next_edge["type"] == RoadOption.LANEFOLLOW
                and next_edge["intersection"]
            ):
                decision = self._previous_decision
            else:
                self._intersection_end_node = -1
                current_edge = self._graph.edges[previous_node, current_node]
                calculate_turn = (
                    current_edge["type"] == RoadOption.LANEFOLLOW
                    and not current_edge["intersection"]
                    and next_edge["type"] == RoadOption.LANEFOLLOW
                    and next_edge["intersection"]
                )
                if calculate_turn:
                    last_node, tail_edge = self._successive_last_intersection_edge(index, route)
                    self._intersection_end_node = last_node
                    if tail_edge is not None:
                        next_edge = tail_edge
                    cv, nv = current_edge["exit_vector"], next_edge["exit_vector"]
                    if cv is None or nv is None:
                        return next_edge["type"]
                    cross_list = []
                    for neighbor in self._graph.successors(current_node):
                        select_edge = self._graph.edges[current_node, neighbor]
                        if select_edge["type"] == RoadOption.LANEFOLLOW:
                            if neighbor != route[index + 1]:
                                sv = select_edge["net_vector"]
                                cross_list.append(np.cross(cv, sv)[2])
                    next_cross = np.cross(cv, nv)[2]
                    deviation = math.acos(
                        np.clip(
                            np.dot(cv, nv) / (np.linalg.norm(cv) * np.linalg.norm(nv)), -1.0, 1.0
                        )
                    )
                    if not cross_list:
                        cross_list.append(0)
                    if deviation < threshold:
                        decision = RoadOption.STRAIGHT
                    elif cross_list and next_cross < min(cross_list):
                        decision = RoadOption.LEFT
                    elif cross_list and next_cross > max(cross_list):
                        decision = RoadOption.RIGHT
                    elif next_cross < 0:
                        decision = RoadOption.LEFT
                    elif next_cross > 0:
                        decision = RoadOption.RIGHT
                else:
                    decision = next_edge["type"]

        else:
            decision = next_edge["type"]

        self._previous_decision = decision
        return decision

    def _find_closest_in_list(self, current_waypoint, waypoint_list):
        min_distance = float("inf")
        closest_index = -1
        for i, waypoint in enumerate(waypoint_list):
            distance = waypoint.transform.location.distance(current_waypoint.transform.location)
            if distance < min_distance:
                min_distance = distance
                closest_index = i

        return closest_index
    
    def visualize_topology(self):
        """
        Visualizes the road topology graph using matplotlib.
        Nodes are plotted at their (x, y) world positions.
        Edges are colored by type: regular roads vs intersections.
        """
        fig, ax = plt.subplots(figsize=(14, 14))
        ax.set_facecolor("#1a1a2e")
        fig.patch.set_facecolor("#1a1a2e")

        # Separate edges by type
        regular_edges = []
        intersection_edges = []
        lane_change_edges = []

        for u, v, data in self._graph.edges(data=True):
            edge_type = data.get("type", RoadOption.LANEFOLLOW)
            is_intersection = data.get("intersection", False)

            if edge_type in (RoadOption.CHANGELANERIGHT, RoadOption.CHANGELANELEFT):
                lane_change_edges.append((u, v))
            elif is_intersection:
                intersection_edges.append((u, v))
            else:
                regular_edges.append((u, v))

        def get_pos(node):
            v = self._graph.nodes[node].get("vertex", (0, 0, 0))
            return v[0], v[1]  # x, y (ignore z for 2D plot)

        # Draw edges
        for u, v in regular_edges:
            x1, y1 = get_pos(u)
            x2, y2 = get_pos(v)
            ax.plot([x1, x2], [y1, y2], color="#4a9eff", linewidth=0.6, alpha=0.6)

        for u, v in intersection_edges:
            x1, y1 = get_pos(u)
            x2, y2 = get_pos(v)
            ax.plot([x1, x2], [y1, y2], color="#ff9f4a", linewidth=1.0, alpha=0.8)

        for u, v in lane_change_edges:
            x1, y1 = get_pos(u)
            x2, y2 = get_pos(v)
            ax.plot([x1, x2], [y1, y2], color="#a0ff4a", linewidth=0.5,
                    alpha=0.5, linestyle="--")

        # Draw nodes
        node_xs, node_ys = [], []
        for node in self._graph.nodes():
            x, y = get_pos(node)
            node_xs.append(x)
            node_ys.append(y)

        ax.scatter(node_xs, node_ys, c="#ffffff", s=4, zorder=3, alpha=0.5)

        # Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color="#4a9eff", linewidth=1.5, label="Road segment"),
            Line2D([0], [0], color="#ff9f4a", linewidth=1.5, label="Intersection"),
            Line2D([0], [0], color="#a0ff4a", linewidth=1.5,
                linestyle="--", label="Lane change"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#ffffff",
                markersize=5, label="Waypoint node", linewidth=0),
        ]
        ax.legend(handles=legend_elements, loc="upper right",
                facecolor="#2a2a4a", edgecolor="#555", labelcolor="white",
                fontsize=9)

        ax.set_title("CARLA Road Topology Graph", color="white", fontsize=14, pad=12)
        ax.set_xlabel("X (meters)", color="#aaa")
        ax.set_ylabel("Y (meters)", color="#aaa")
        ax.tick_params(colors="#aaa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

        ax.set_aspect("equal")
        plt.tight_layout()
        plt.savefig("graph_vis.png", dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.show()
        print("[GlobalRoutePlanner] Topology visualization saved to graph_vis.png")

    def visualize_topology_paths(self):
        """
        Visualizes each road segment's path waypoints with a unique color per segment.
        Entry and exit waypoints are marked distinctly.
        """
        fig, ax = plt.subplots(figsize=(16, 16))
        ax.set_facecolor("#1a1a2e")
        fig.patch.set_facecolor("#1a1a2e")

        cmap = plt.cm.get_cmap("hsv", len(self._topology))

        for idx, segment in enumerate(self._topology):
            color = cmap(idx)

            # Full point list: entry + path + exit
            all_points = [segment["entry"]] + segment["path"] + [segment["exit"]]
            xs = [wp.transform.location.x for wp in all_points]
            ys = [-wp.transform.location.y for wp in all_points]

            # Draw connecting line through all path points
            ax.plot(xs, ys, color=color, linewidth=0.8, alpha=0.7)

            # Path waypoints (middle points)
            if segment["path"]:
                px = [wp.transform.location.x for wp in segment["path"]]
                py = [-wp.transform.location.y for wp in segment["path"]]
                ax.scatter(px, py, color=color, s=6, zorder=3, alpha=0.8)

            # Entry point — green circle
            ex, ey = segment["entry"].transform.location.x, -segment["entry"].transform.location.y
            ax.scatter(ex, ey, color="lime", s=20, zorder=5, marker="o", alpha=0.9)

            # Exit point — red cross
            xx, xy = segment["exit"].transform.location.x, -segment["exit"].transform.location.y
            ax.scatter(xx, xy, color="red", s=20, zorder=5, marker="x", alpha=0.9, linewidths=1.2)

            mid_wp = segment["path"][len(segment["path"]) // 2] if segment["path"] else segment["entry"]
            mx, my = mid_wp.transform.location.x, -mid_wp.transform.location.y
            label = f"({segment['entry'].road_id}, {segment['entry'].lane_id})"
            ax.text(
                mx, my, label,
                fontsize=4.5,
                color="white",
                alpha=0.9,
                zorder=6,
                ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.1", facecolor="#1a1a2e",
                        edgecolor="none", alpha=0.6),
            )

        # Legend
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color="gray", linewidth=1.5, label="Segment path (unique color per segment)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="lime",
                markersize=7, label="Entry waypoint", linewidth=0),
            Line2D([0], [0], marker="x", color="red",
                markersize=7, label="Exit waypoint", linewidth=1.5),
        ]
        ax.legend(handles=legend_elements, loc="upper right",
                facecolor="#2a2a4a", edgecolor="#555", labelcolor="white", fontsize=9)

        ax.set_title("Topology Segments — Path Waypoints", color="white", fontsize=14, pad=12)
        ax.set_xlabel("X (meters)", color="#aaa")
        ax.set_ylabel("Y (meters)", color="#aaa")
        ax.tick_params(colors="#aaa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

        ax.set_aspect("equal")
        plt.tight_layout()
        plt.savefig("topology_paths.png", dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.show()
        print(f"[GlobalRoutePlanner] Plotted {len(self._topology)} segments → topology_paths.png")

    def _get_cardinal_direction(self, entry, exit_):
        """Returns cardinal direction from entry to exit point."""
        dx = exit_[0] - entry[0]
        dy = exit_[1] - entry[1]
        dirn_x = "east" if dx > 0 else "west"
        dirn_y = "south" if dy > 0 else "north"
        if(abs(dx) < 1e-3):
            return dirn_y
        elif(abs(dy) < 1e-3):
            return dirn_x
        else:
            return f"{dirn_y}-{dirn_x}"
        
        # if abs(dx) >= abs(dy):
        #     return "east" if dx > 0 else "west"
        # else:
        #     return "south" if dy < 0 else "north"

    def summarize_topology(self):
        """
        Produces a human-readable text summary of self._topology.
        For each segment, describes lane, road, direction, waypoint count, and connections.
        """
        lines = []

        # Build a lookup: (road_id, section_id, lane_id) -> list of successor (road_id, lane_id)
        # by checking which entry waypoints match our exit waypoints
        exit_to_successors = {}
        for seg in self._topology:
            entry_wp = seg["entry"]
            key = (entry_wp.road_id, entry_wp.section_id, entry_wp.lane_id)
            exit_to_successors.setdefault(key, [])

        for seg in self._topology:
            exit_wp = seg["exit"]
            exit_key = (exit_wp.road_id, exit_wp.section_id, exit_wp.lane_id)
            # Find all segments whose entry matches this exit
            for other_seg in self._topology:
                other_entry = other_seg["entry"]
                if (
                    other_entry.road_id == exit_wp.road_id
                    and other_entry.section_id == exit_wp.section_id
                    and other_entry.lane_id == exit_wp.lane_id
                ):
                    src_key = (seg["entry"].road_id, seg["entry"].section_id, seg["entry"].lane_id)
                    exit_to_successors.setdefault(src_key, [])
                    successor = (other_seg["exit"].road_id, other_seg["exit"].lane_id)
                    if successor not in exit_to_successors[src_key]:
                        exit_to_successors[src_key].append(successor)

        for seg in self._topology:
            entry_wp = seg["entry"]
            entry_xyz = seg["entryxyz"]
            exit_xyz = seg["exitxyz"]
            road_id = entry_wp.road_id
            lane_id = entry_wp.lane_id
            section_id = entry_wp.section_id
            num_waypoints = len(seg["path"])
            direction = self._get_cardinal_direction(entry_xyz, exit_xyz)
            is_junction = entry_wp.is_junction

            entry_xy = [entry_xyz[0], -entry_xyz[1]]
            exit_xy = [exit_xyz[0], -exit_xyz[1]]

            line = (
                f"Lane {lane_id} of road {road_id} "
                f"is going from {entry_xy} to {exit_xy} towards the {direction}"
                f", with {num_waypoints} waypoints."
            )

            key = (road_id, section_id, lane_id)
            successors = exit_to_successors.get(key, [])
            if successors:
                conn_strs = [f"(lane {l}, road {r})" for r, l in successors]
                line += f" It connects to {', '.join(conn_strs)}."
            
            if is_junction:
                line += " It is part of an intersection."

            lines.append(line)

        return "\n".join(lines)


    def summarize_compressed_graph(self):
        """
        Produces a human-readable text summary of self.compressed_graph.
        Each entry is keyed by (road_id, lane_id) and contains entry/exit positions,
        waypoint count, and intersection flag.
        """
        lines = []

        for key, data in self.compressed_graph.items():
            entry = data["entry"]
            exit_ = data["exit"]
            num_wp = data["num_waypoints"]
            is_intersection = data["intersection"]

            entry_xy = [round(entry[0], 1), -round(entry[1], 1)]
            exit_xy  = [round(exit_[0],  1), -round(exit_[1],  1)]
            direction = self._get_cardinal_direction(entry, exit_)

            # Parse road_id and lane_id back out of the string key "(road_id, lane_id)"
            road_id, lane_id = key.strip("()").split(",")
            road_id = road_id.strip()
            lane_id = lane_id.strip()

            line = (
                f"Lane {lane_id} of road {road_id} "
                f"runs from {entry_xy} to {exit_xy} towards the {direction}, "
                f"with {num_wp} waypoints."
            )
            if is_intersection:
                line += " Part of an intersection."

            lines.append(line)

        return "\n".join(lines)


    def _angle_between(self, v1, v2):
        """Compute angle between two 3D vectors."""
        dot = v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]
        n1 = math.sqrt(v1[0]**2 + v1[1]**2 + v1[2]**2)
        n2 = math.sqrt(v2[0]**2 + v2[1]**2 + v2[2]**2)
        if n1 * n2 == 0:
            return 0.0
        cos_theta = max(-1.0, min(1.0, dot / (n1 * n2)))
        return math.acos(cos_theta)


    def _gaussian_kernel(self, size=5, sigma=1.0):
        """Create a normalized Gaussian kernel."""
        kernel = []
        center = size // 2
        for i in range(size):
            x = i - center
            val = math.exp(-(x**2) / (2 * sigma**2))
            kernel.append(val)
        s = sum(kernel)
        return [k / s for k in kernel]


    def _apply_kernel(self, points, kernel):
        """Apply 1D kernel smoothing on trajectory."""
        smoothed = []
        k = len(kernel)
        half = k // 2

        for i in range(len(points)):
            acc_x = acc_y = acc_z = 0.0
            for j in range(k):
                idx = min(max(i + j - half, 0), len(points) - 1)
                w = kernel[j]
                acc_x += points[idx].x * w
                acc_y += points[idx].y * w
                acc_z += points[idx].z * w

            smoothed.append(carla.Location(x=acc_x, y=acc_y, z=acc_z))

        return smoothed


    def interpolate_and_smooth_trajectory(
        self,
        traj: List[carla.Location],
        max_step: float = 1.0,
        angle_threshold_deg: float = 25.0,
        kernel_size: int = 5,
        sigma: float = 2.0,
    ):
        """Interpolate + curvature-aware smoothing of trajectory."""

        if not traj:
            return

        # -------------------------
        # STEP 1: Interpolation
        # -------------------------
        interpolated = [traj[0]]

        for i in range(1, len(traj)):
            prev = interpolated[-1]
            curr = traj[i]

            dx = curr.x - prev.x
            dy = curr.y - prev.y
            dz = curr.z - prev.z
            dist = math.sqrt(dx*dx + dy*dy + dz*dz)

            if dist > max_step:
                steps = int(dist // max_step)
                for s in range(1, steps + 1):
                    ratio = s / (steps + 1)
                    interpolated.append(
                        carla.Location(
                            x=prev.x + ratio * dx,
                            y=prev.y + ratio * dy,
                            z=prev.z + ratio * dz,
                        )
                    )
            interpolated.append(curr)

        # -------------------------
        # STEP 2: Detect sharp turns
        # -------------------------
        sharp_indices = set()
        angle_threshold = math.radians(angle_threshold_deg)

        for i in range(1, len(interpolated) - 1):
            p0 = interpolated[i - 1]
            p1 = interpolated[i]
            p2 = interpolated[i + 1]

            v1 = (p1.x - p0.x, p1.y - p0.y, p1.z - p0.z)
            v2 = (p2.x - p1.x, p2.y - p1.y, p2.z - p1.z)

            angle = self._angle_between(v1, v2)

            if angle > angle_threshold:
                # mark neighborhood for smoothing
                for j in range(i - 2, i + 3):
                    if 0 <= j < len(interpolated):
                        sharp_indices.add(j)

        # -------------------------
        # STEP 3: Apply smoothing
        # -------------------------
        kernel = self._gaussian_kernel(kernel_size, sigma)
        smoothed_full = self._apply_kernel(interpolated, kernel)

        # Only replace sharp regions
        final_traj = []
        for i in range(len(interpolated)):
            if i in sharp_indices:
                final_traj.append(smoothed_full[i])
            else:
                final_traj.append(interpolated[i])

        # Preserve endpoints strictly
        final_traj[0] = interpolated[0]
        final_traj[-1] = interpolated[-1]

        print(f"Interpolated: {len(traj)} → {len(interpolated)}, Smoothed turns: {len(sharp_indices)} points")

        traj.clear()
        traj.extend(final_traj)

        return traj
    
    def find_free_loops(
        self,
        min_loop_area: float = 1200.0,
        snap_resolution: float = None,
        centroid_tol: float = 30.0,
        shrink_margin: float = 2.0
    ):
        """
        Finds enclosed "free" areas between roads using planar graph face tracing.

        Algorithm
        ---------
        1. Build a planar graph: nodes = snapped entry/exit endpoints of all
        topology segments; edges = road segments between them.
        2. Trace every face via the "next clockwise dart" rule.
        3. Group near-duplicate faces by centroid proximity (duplicates arise
        from opposite-direction lane segments tracing the same physical loop
        from each side of the road edge).  Within each group, keep the face
        with the SMALLEST absolute area — that is the tightest inner boundary.
        4. Discard faces with negative signed area (the single outer/infinite face)
        and faces below min_loop_area (thin road-surface inter-lane strips).

        Parameters
        ----------
        min_loop_area  : Minimum m² for a face to be a free loop. Default 500.
        snap_resolution: Endpoint snap distance. Defaults to sampling_resolution.
        centroid_tol   : Max centroid distance (m) to treat two faces as the same
                        loop. Should be > road width. Default 20 m.
        """
        import math
        from collections import defaultdict

        snap = snap_resolution if snap_resolution is not None else self._sampling_resolution

        # ── 1. Build planar graph ─────────────────────────────────────────────
        def snap_key(xyz):
            return (round(xyz[0] / snap) * snap,
                    round(xyz[1] / snap) * snap)

        node_pos: dict = {}   # snapped (x,y) → node id
        node_xy:  dict = {}   # node id → (x, y)

        def get_or_add(xyz) -> int:
            k = snap_key(xyz)
            if k not in node_pos:
                nid = len(node_pos)
                node_pos[k] = nid
                node_xy[nid] = k
            return node_pos[k]

        edge_set: set = set()
        for seg in self._topology:
            n1 = get_or_add(seg["entryxyz"])
            n2 = get_or_add(seg["exitxyz"])
            if n1 == n2:
                continue
            edge_set.add((min(n1, n2), max(n1, n2)))

        edges = list(edge_set)

        # ── 2. Adjacency sorted by polar angle ────────────────────────────────
        adj: dict = defaultdict(list)
        for n1, n2 in edges:
            adj[n1].append(n2)
            adj[n2].append(n1)

        for node, nbrs in adj.items():
            cx, cy = node_xy[node]
            nbrs.sort(key=lambda n: math.atan2(
                node_xy[n][1] - cy, node_xy[n][0] - cx))

        # ── 3. Trace faces ────────────────────────────────────────────────────
        def next_dart(u: int, v: int) -> int:
            nbrs = adj[v]
            idx = nbrs.index(u)
            return nbrs[(idx - 1) % len(nbrs)]

        visited: set = set()
        raw_faces: list = []

        for n1, n2 in edges:
            for u, v in ((n1, n2), (n2, n1)):
                if (u, v) in visited:
                    continue
                face: list = []
                cu, cv = u, v
                for _ in range(100_000):
                    if (cu, cv) in visited:
                        break
                    visited.add((cu, cv))
                    face.append(cu)
                    cu, cv = cv, next_dart(cu, cv)
                if len(face) >= 3:
                    raw_faces.append(face)

        # ── 4. Filter and deduplicate ─────────────────────────────────────────
        def signed_area(face: list) -> float:
            pts = [node_xy[n] for n in face]
            a = 0.0
            for i in range(len(pts)):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % len(pts)]
                a += x1 * y2 - x2 * y1
            return a * 0.5

        def centroid(face: list) -> tuple:
            pts = [node_xy[n] for n in face]
            return (sum(p[0] for p in pts) / len(pts),
                    sum(p[1] for p in pts) / len(pts))

        candidates = []
        for face in raw_faces:
            a = signed_area(face)
            if abs(a) >= min_loop_area:
                candidates.append((face, a, centroid(face)))

        # Group by centroid, keep smallest absolute area (= tightest inner loop)
        groups: list = []
        for item in candidates:
            _, _, c = item
            matched = False
            for g in groups:
                gc = g[0][2]
                if math.hypot(c[0] - gc[0], c[1] - gc[1]) < centroid_tol:
                    g.append(item)
                    matched = True
                    break
            if not matched:
                groups.append([item])

        loops: list = []
        for g in groups:
            best_face, best_area, _ = min(g, key=lambda x: abs(x[1]))
            if best_area > 0:   # CCW = true interior face, not the outer face
                loops.append([node_xy[n] for n in best_face])

        if(shrink_margin > 0):
            loops = self.shrink_loops(loops, margin=shrink_margin)

        return loops
    
    def plot_loops_in_single_image(self, loops, filename="loops.png"):
        """Plots all loops in a single image with matplotlib."""
        fig, ax = plt.subplots(figsize=(12, 12))
        ax.set_facecolor("#1a1a2e")
        fig.patch.set_facecolor("#1a1a2e")

        for i, loop in enumerate(loops):
            if not loop:
                continue

            xs, ys = zip(*loop)
            xs = list(xs) + [xs[0]]
            ys = list(ys) + [ys[0]]

            ax.plot(xs, ys, color="cyan", linewidth=1.5, alpha=0.7)
            ax.annotate(f"Loop {i}", (xs[len(xs) // 2], ys[len(ys) // 2]), color="white", fontsize=8, alpha=0.9)
            ax.scatter(xs, ys, color="black", s=10)

        ax.set_aspect('equal', adjustable='box')
        ax.set_title("Detected Free Loops Between Roads", color="white", fontsize=14)
        ax.set_xlabel("X (meters)", color="#aaa")
        ax.set_ylabel("Y (meters)", color="#aaa")
        ax.tick_params(colors="#aaa")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

        plt.tight_layout()
        plt.savefig(filename, bbox_inches='tight', dpi=200,
                    facecolor=fig.get_facecolor())
        # plt.show()
        print(f"[GlobalRoutePlanner] Plotted {len(loops)} loops → {filename}")
    
    def plot_loops(self, loops, out_dir="loops"):
        """loops is a list of loops, each a list of (x, y) tuples.
        Plots them with matplotlib, saves each loop into a separate image file."""
        
        os.makedirs(out_dir, exist_ok=True)

        for i, loop in enumerate(loops):
            if not loop:
                continue

            fig, ax = plt.subplots(figsize=(10, 10))
            # ax.set_facecolor("#1a1a2e")
            # fig.patch.set_facecolor("#1a1a2e")

            # Unpack points
            xs, ys = zip(*loop)

            # Close the loop
            xs = list(xs) + [xs[0]]
            ys = list(ys) + [ys[0]]

            # Plot
            ax.plot(xs, ys, color="cyan", linewidth=2)
            ax.scatter(xs, ys, color="black", s=10)

            # Styling
            ax.set_aspect('equal', adjustable='box')
            # ax.axis('off')

            # Save
            filename = os.path.join(out_dir, f"loop_{i}.png")
            plt.savefig(filename, bbox_inches='tight', dpi=200)
            plt.close(fig)

    def shrink_loop_towards_centroid(self, loop, margin):
        """
        Moves each point in the loop inward toward the centroid by 'margin'.
        
        Args:
            loop: list of (x, y)
            margin: float (how much to shrink)
        
        Returns:
            new_loop: list of (x, y)
        """
        if not loop:
            return loop

        # Compute centroid
        cx = sum(p[0] for p in loop) / len(loop)
        cy = sum(p[1] for p in loop) / len(loop)

        new_loop = []
        for x, y in loop:
            dx = cx - x
            dy = cy - y
            dist = math.hypot(dx, dy)

            if dist == 0:
                new_loop.append((x, y))
                continue

            scale = min(margin / dist, 1.0)  # avoid overshooting
            new_x = x + dx * scale
            new_y = y + dy * scale

            new_loop.append((new_x, new_y))

        return new_loop
    
    def shrink_loops(self, loops, margin=5.0):
        return [self.shrink_loop_towards_centroid(loop, margin) for loop in loops]
    
    import math

    def _point_to_segment_distance(self, px, py, x1, y1, x2, y2):
        """Distance from point (px, py) to line segment (x1, y1)-(x2, y2)."""
        dx = x2 - x1
        dy = y2 - y1

        if dx == 0 and dy == 0:
            # segment is a point
            return math.hypot(px - x1, py - y1)

        # projection factor t of point onto segment
        t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
        t = max(0.0, min(1.0, t))  # clamp to segment

        proj_x = x1 + t * dx
        proj_y = y1 + t * dy

        return math.hypot(px - proj_x, py - proj_y)


    def _point_to_loop_distance(self, px, py, loop):
        """Minimum distance from point to polygon loop."""
        min_dist = float("inf")

        n = len(loop)
        for i in range(n):
            x1, y1 = loop[i]
            x2, y2 = loop[(i + 1) % n]  # wrap around

            d = self._point_to_segment_distance(px, py, x1, y1, x2, y2)
            min_dist = min(min_dist, d)

        return min_dist


    def find_loops_adjoining_waypoint(self, loops, location, top_k=2):
        """
        Returns top_k closest loops to a given (x, y, z) location.

        Args:
            loops: list of loops, each loop is list of (x, y)
            location: (x, y, z)
            top_k: int

        Returns:
            list of (loop, distance) sorted by distance
        """
        px, py = location.x, location.y

        loop_distances = []

        for loop in loops:
            if not loop:
                continue

            dist = self._point_to_loop_distance(px, py, loop)
            loop_distances.append((loop, dist))

        # sort by distance
        loop_distances.sort(key=lambda x: x[1])

        return loop_distances[:top_k]
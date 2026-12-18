"""Shared helpers for the stock-town control: exact replicas of the easy scenarios on stock CARLA towns."""
import json, math, os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, "..", "..", "..", "..")))
from common import paths  # noqa: E402
paths.add_src_to_path()
import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner

EPI = os.path.abspath(os.path.join(_HERE, "..", "..", "episodes"))   # the 15 benchmark episodes
STOCK = paths.OPENDRIVE_DIR                                          # stock towns' .xodr in the CARLA install
TOWNS = ["Town01", "Town02", "Town03", "Town04", "Town05", "Town06", "Town07", "Town10HD"]
EASY = [(n, n) for n in ("easy_G01_E27", "easy_G03_E03", "easy_A01_E41", "easy_A03_E43", "easy_S01_E48")]
GRP_RES = 2.0          # carla_manager's GlobalRoutePlanner sampling (episode_replay._manager)

_maps = {}
def load_map(name, path):
    if name not in _maps:
        _maps[name] = carla.Map(name, open(path).read())
    return _maps[name]

def gen_map(ep):   return load_map(ep, os.path.join(EPI, ep, "map.xodr"))
def stock_map(t):  return load_map(t, os.path.join(STOCK, t + ".xodr"))

_grps = {}
def grp(name, m):
    if name not in _grps:
        _grps[name] = GlobalRoutePlanner(m, GRP_RES)
    return _grps[name]

def spawn_index(g, wp_road, wp_section, wp_lane, loc):
    """(road, section, lane, index) as carla_manager.spawn_agent consumes it: index into the GRP
    edge path of that lane, nearest to loc."""
    edge = g._road_id_to_edge[wp_road][wp_section][wp_lane]
    path = g._graph.edges[edge]["path"]
    k = min(range(len(path)), key=lambda i: path[i].transform.location.distance(loc))
    return k, len(path), path[k].transform.location.distance(loc)

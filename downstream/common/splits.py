"""Data-mixing splits: which collected route belongs to train / val / test.

The split is defined once, in splits/data_mixing.json, at the level of maps (a hand-authored CARLA
town or a generated map), never at the level of routes: two routes on the same map share its layout,
so a route-level split would leak geometry into validation. Every script that selects training or
evaluation data goes through this module.

On-disk layout (under $CARLAGEN4D_DATA/downstream, see common/paths.py):
    hand_authored/<split>/<scenario>/<Town..._route dir>/{rgb,measurements,bev_semantics,...}
    generated/<Town1xx_Rep0_0>/{rgb,measurements,...,collect_summary.json}
A generated route's map is read from its collect_summary.json ("map_id", or the "episode_dir" whose
episode.json carries "map_id").
"""
import glob
import json
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from common import paths  # noqa: E402

SPLIT_FILE = os.path.join(paths.SPLITS, "data_mixing.json")
DOWNSTREAM_DATA = os.path.join(paths.DATA, "downstream")
HAND_ROOT = os.path.join(DOWNSTREAM_DATA, "hand_authored")
GEN_ROOT = os.path.join(DOWNSTREAM_DATA, "generated")
EPISODE_ROOT = os.path.join(DOWNSTREAM_DATA, "episodes")
DOWNSTREAM_OUT = os.path.join(paths.OUT, "downstream")

SPLITS = ("train", "val", "test")
SOURCES = ("hand", "generated")

# Training mixes shared by the camera-to-BEV and driving-policy experiments.
MIXES = ("hand_only", "matched", "all", "generated_only")
MIX_LABELS = {
    "generated_only": "CARLAGen4D only (control)",
    "hand_only": "Hand-authored towns only",
    "matched": "+ CARLAGen4D (matched)",
    "all": "+ CARLAGen4D (all data)",
}
TABLE_ORDER = ("generated_only", "hand_only", "matched", "all")


def load_split(path=None):
    with open(path or SPLIT_FILE) as f:
        return json.load(f)


def towns(split, path=None):
    """Hand-authored CARLA towns of a split."""
    return list(load_split(path)["hand_authored"][split])


def generated_maps(split, path=None):
    """Generated map ids of a split."""
    return list(load_split(path)["generated"][split])


def split_of_town(town, path=None):
    for s, ts in load_split(path)["hand_authored"].items():
        if town in ts:
            return s
    return None


def split_of_map(map_id, path=None):
    for s, ms in load_split(path)["generated"].items():
        if map_id in ms:
            return s
    return None


def is_route_dir(d):
    return os.path.isdir(os.path.join(d, "rgb")) and os.path.isdir(os.path.join(d, "measurements"))


def find_route_dirs(root):
    """Every route directory (one holding rgb/ and measurements/) below root, sorted."""
    out = []
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        if "rgb" in dirnames and "measurements" in dirnames:
            out.append(dirpath.rstrip("/"))
            dirnames[:] = []          # a route dir has no nested routes
    return sorted(out)


def route_town(route_dir):
    """CARLA town of a hand-authored route directory, e.g. Town02_Rep0_... -> Town02."""
    return os.path.basename(route_dir.rstrip("/")).split("_")[0]


def route_map_id(route_dir):
    """Generated map id of a route directory, from its collect_summary.json."""
    cs = os.path.join(route_dir, "collect_summary.json")
    if not os.path.isfile(cs):
        return None
    with open(cs) as f:
        d = json.load(f)
    if d.get("map_id"):
        return d["map_id"]
    ep = d.get("episode_dir")
    if ep:
        if not os.path.isabs(ep):
            ep = os.path.join(EPISODE_ROOT, ep)
        ej = os.path.join(ep, "episode.json")
        if os.path.isfile(ej):
            with open(ej) as f:
                return json.load(f).get("map_id")
    return None


def hand_routes(split, root=None, path=None):
    """Hand-authored route directories whose town belongs to `split`."""
    want = set(towns(split, path))
    return [d for d in find_route_dirs(root or HAND_ROOT) if route_town(d) in want]


def generated_routes(split, root=None, path=None):
    """Generated-map route directories whose map belongs to `split`.

    One directory per route name: the same episode may be reachable through several collection
    folders (links), and counting it twice would weight its map twice."""
    want = set(generated_maps(split, path))
    seen, out = set(), []
    for d in find_route_dirs(root or GEN_ROOT):
        name = os.path.basename(d)
        if name in seen:
            continue
        if route_map_id(d) in want:
            seen.add(name)
            out.append(d)
    return out


def routes(source, split, root=None, path=None):
    if source == "hand":
        return hand_routes(split, root, path)
    if source == "generated":
        return generated_routes(split, root, path)
    raise ValueError(source)


def route_group(route_dir, source):
    """Town (hand-authored) or map id (generated) of a route, for per-map breakdowns."""
    return route_town(route_dir) if source == "hand" else (route_map_id(route_dir) or "unknown")


def run_name(mix, seed):
    return f"{mix}_s{seed}"


def parse_run_name(name):
    mix, _, seed = name.rpartition("_s")
    return mix, int(seed) if seed.isdigit() else None

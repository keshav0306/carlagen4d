"""The 250-prompt map-generation evaluation suite and the on-disk layout the evaluation reads.

Prompts come from `prompts/map_eval_250.jsonl` (fields: id, set, prompt). Sets are
base (87), ordinary (50), novel (100) and complex (13).

Generated maps are expected under one root (default `$CARLAGEN4D_OUT/map_eval/maps`,
override with `MAP_EVAL_MAPS`), one directory per method, prompt set and prompt id:

    <maps_root>/<Method>/<set>/<id>/<native artifact>

Method names are those in METHODS. `build_manifest.py` turns that tree into the manifest
every metric script reads.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from common import paths  # noqa: E402

SETS = ["base", "ordinary", "novel", "complex"]
METHODS = ["Ours", "ScenarioControl", "LCTGen", "ML-SceGen", "OmniTester"]
XODR_METHODS = ["Ours", "ML-SceGen", "OmniTester"]

PROMPTS_FILE = os.path.join(paths.PROMPTS, "map_eval_250.jsonl")
EVAL_ROOT = os.environ.get("MAP_EVAL_ROOT", os.path.join(paths.OUT, "map_eval"))
MAPS_ROOT = os.environ.get("MAP_EVAL_MAPS", os.path.join(EVAL_ROOT, "maps"))
MANIFEST = os.environ.get("MAP_EVAL_MANIFEST", os.path.join(EVAL_ROOT, "manifest.json"))
LANE_GRAPH_CACHE = os.path.join(EVAL_ROOT, "lane_graph_cache")

BASE_FAMILY_BY_PREFIX = {"G": "grid", "A": "arc", "S": "S-curve", "T": "topology-junction",
                         "H": "elevation"}
_NOVEL_FAMILIES = json.load(open(os.path.join(HERE, "novel_families.json")))


def load_prompts(path=PROMPTS_FILE):
    """-> list of {id, set, prompt} in file order."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_texts(path=PROMPTS_FILE):
    """-> {prompt_id: prompt text}."""
    return {r["id"]: r["prompt"] for r in load_prompts(path)}


def family_of(map_id, prompt_set):
    """Prompt family: id prefix for base, the novel-set family label, else the set name."""
    if prompt_set == "base":
        return BASE_FAMILY_BY_PREFIX[map_id[0]]
    if prompt_set == "novel":
        return _NOVEL_FAMILIES.get(map_id, "unknown")
    return prompt_set


def load_manifest(paths_=None):
    rows = []
    for f in (paths_ or [MANIFEST]):
        if os.path.isfile(f):
            d = json.load(open(f))
            rows += d["rows"] if isinstance(d, dict) and "rows" in d else d
    return rows

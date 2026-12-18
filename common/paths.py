"""Central path configuration. Every script resolves locations through this module.

Set these environment variables (or edit the defaults below):
  CARLA_ROOT          CARLA install (contains PythonAPI/ and CarlaUE4/)
  CARLAGEN4D_DATA     datasets: collected episodes, generated maps, routes
  CARLAGEN4D_OUT      outputs: generated scenarios, evaluation runs, result JSONs
  CARLAGEN4D_CKPT     model checkpoints (driving agents, BEV and policy models)
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARLA_ROOT = os.environ.get("CARLA_ROOT", os.path.expanduser("~/carla"))
DATA = os.environ.get("CARLAGEN4D_DATA", os.path.join(REPO, "data"))
OUT = os.environ.get("CARLAGEN4D_OUT", os.path.join(REPO, "outputs"))
CKPT = os.environ.get("CARLAGEN4D_CKPT", os.path.join(REPO, "checkpoints"))

SRC = os.path.join(REPO, "carlagen4d")
PROMPTS = os.path.join(REPO, "prompts")
SPLITS = os.path.join(REPO, "splits")
CARLA_PYTHONAPI = os.path.join(CARLA_ROOT, "PythonAPI", "carla")
OPENDRIVE_DIR = os.path.join(CARLA_ROOT, "CarlaUE4", "Content", "Carla", "Maps", "OpenDrive")


def add_src_to_path():
    """Make the CARLAGen4D modules and the CARLA PythonAPI importable."""
    for p in (SRC, CARLA_PYTHONAPI):
        if p not in sys.path:
            sys.path.insert(0, p)

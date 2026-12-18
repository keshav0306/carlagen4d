"""Locations used by the policy benchmark: third-party repos, checkpoints, Python envs, Blender.

Everything resolves through common/paths.py plus the environment variables below. Only the standard
library is imported, so this module also loads inside the agents' own Python envs (agent_server.py).

  CARLAGEN4D_THIRD_PARTY  dir holding the third-party clones (default <repo>/third_party):
                            carla-roach/  carla_garage/  2020_CARLA_challenge/  InterFuser/  Bench2DriveZoo/
  ROACH_REPO, CARLA_GARAGE, LBC_REPO, INTERFUSER_REPO, B2D_ZOO   override one clone each
  CARLAGEN4D_CKPT         checkpoints (common/paths.py), laid out as in agents/INSTALL.md
  HARNESS_PY              Python of the harness env (default: the running interpreter)
  INTERFUSER_PY, B2D_PY   Python of the InterFuser env and of the Bench2DriveZoo (UniAD/VAD) env
  BLENDER_BIN             Blender 4.1 binary, for the composited map backgrounds (--background)
  CARLAGEN4D_BG_DIR       where the per-episode background bundles live
                            (default $CARLAGEN4D_DATA/policy_benchmark/backgrounds/<episode name>/)
"""
import os
import sys

HARNESS = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HARNESS)                                   # evaluation/policy_benchmark
AGENTS_DIR = os.path.join(BENCH, "agents")
_REPO = os.path.dirname(os.path.dirname(BENCH))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from common import paths  # noqa: E402

THIRD_PARTY = os.environ.get("CARLAGEN4D_THIRD_PARTY", os.path.join(paths.REPO, "third_party"))
ROACH_REPO = os.environ.get("ROACH_REPO", os.path.join(THIRD_PARTY, "carla-roach"))
CARLA_GARAGE = os.environ.get("CARLA_GARAGE", os.path.join(THIRD_PARTY, "carla_garage"))
LBC_REPO = os.environ.get("LBC_REPO", os.path.join(THIRD_PARTY, "2020_CARLA_challenge"))
INTERFUSER_REPO = os.environ.get("INTERFUSER_REPO", os.path.join(THIRD_PARTY, "InterFuser"))
B2D_ZOO = os.environ.get("B2D_ZOO", os.path.join(THIRD_PARTY, "Bench2DriveZoo"))

CKPT = paths.CKPT
ROACH_CKPT = os.environ.get("ROACH_CKPT", os.path.join(CKPT, "roach", "ckpt_11833344.pth"))
ROACH_CONFIG = os.path.join(AGENTS_DIR, "configs", "roach_config_agent.yaml")
CILRS_CKPT = os.environ.get("CILRS_CKPT", os.path.join(CKPT, "cilrs", "ckpt_24.pth"))
CILRS_CONFIG = os.path.join(AGENTS_DIR, "configs", "cilrs_config_agent.yaml")
LBC_CKPT = os.environ.get("LBC_CKPT", os.path.join(CKPT, "lbc", "epoch=24.ckpt"))
TFPP_MODEL_DIR = os.environ.get("TFPP_PRETRAINED", os.path.join(CKPT, "tfpp", "all_towns"))
INTERFUSER_CKPT = os.environ.get("INTERFUSER_CKPT", os.path.join(CKPT, "interfuser", "interfuser.pth.tar"))
VAD_CKPT = os.environ.get("VAD_CKPT", os.path.join(CKPT, "bench2drive", "vad_b2d_base.pth"))
UNIAD_CKPT = os.environ.get("UNIAD_CKPT", os.path.join(CKPT, "bench2drive", "uniad_base_b2d.pth"))

HARNESS_PY = os.environ.get("HARNESS_PY", sys.executable)
INTERFUSER_PY = os.environ.get("INTERFUSER_PY", "python")
B2D_PY = os.environ.get("B2D_PY", "python")
BLENDER_BIN = os.environ.get("BLENDER_BIN", "blender")
BG_DIR = os.environ.get("CARLAGEN4D_BG_DIR", os.path.join(paths.DATA, "policy_benchmark", "backgrounds"))


def harness_pythonpath(roach_repo=None):
    """sys.path the harness process needs: our harness + adapters, the CARLAGen4D modules (scenario replay),
    carla_garage (BEV raster baking, leaderboard, scenario_runner, TF++), Roach (+ hydra shim), LBC."""
    roach_repo = roach_repo or ROACH_REPO
    cg = CARLA_GARAGE
    return [HARNESS, AGENTS_DIR, os.path.join(HARNESS, "shims"), roach_repo, paths.SRC,
            os.path.join(cg, "team_code"), os.path.join(cg, "team_code", "birds_eye_view"),
            os.path.join(cg, "leaderboard"), os.path.join(cg, "scenario_runner_autopilot"),
            paths.CARLA_PYTHONAPI]

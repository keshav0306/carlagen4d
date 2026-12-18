"""Simulator-side helpers shared with the policy benchmark (evaluation/policy_benchmark/harness).

The downstream data collection and closed-loop evaluation reuse the benchmark's CARLA server manager,
scenario replay, map-asset baking and background compositing instead of carrying their own copies.

  CARLA_GARAGE   carla_garage clone (default <repo>/third_party/carla_garage), with
                 evaluation/policy_benchmark/third_party/patches/carla_garage_birdview.patch and
                 downstream/data_collection/carla_garage_autopilot.patch applied
  COLLECT_PY     Python of the carla_garage environment used to run the expert (default: this interpreter)
"""
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HARNESS = os.path.join(_REPO, "evaluation", "policy_benchmark", "harness")
if HARNESS not in sys.path:
    sys.path.insert(0, HARNESS)

import bench_env as BE  # noqa: E402

CARLA_GARAGE = BE.CARLA_GARAGE
COLLECT_PY = os.environ.get("COLLECT_PY", sys.executable)


def carla_server():
    """The benchmark's CARLA server manager (start / kill_server / alive)."""
    import carla_server as CS
    return CS


def garage_pythonpath(team_code=None, autopilot=True):
    """sys.path for carla_garage's expert: the leaderboard/scenario-runner pair it ships for data collection."""
    cg = CARLA_GARAGE
    tc = team_code or os.path.join(cg, "team_code")
    lb = "leaderboard_autopilot" if autopilot else "leaderboard"
    sr = "scenario_runner_autopilot"
    return [HARNESS, BE.paths.SRC, tc, os.path.join(tc, "birds_eye_view"), os.path.join(cg, lb),
            os.path.join(cg, sr), BE.paths.CARLA_PYTHONAPI]

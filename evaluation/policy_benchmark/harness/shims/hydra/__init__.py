"""Minimal stand-in for hydra-core, on the Roach harness's PYTHONPATH only.

carla_gym/utils/config_utils.py imports hydra at module level but uses it for a single call,
hydra.utils.get_original_cwd(), which returns the directory a Hydra app was launched from before
Hydra changed it. This harness never runs under Hydra, so that is simply the current directory.
Kept out of the harness environment on purpose (only on the harness PYTHONPATH), so nothing else is affected.
"""
from . import utils  # noqa: F401

"""Runtime adaptation for running the pinned TTSG checkout.

Applied by import, so the pinned baseline source stays byte-identical.

1. CARLA client timeout. Upstream hardcodes `client.set_timeout(10.0)` in
   scene_client.py and the SafeBench runners. A cold CARLA 0.9.15 server can need longer than that to finish `load_world`, which surfaces
   as "time-out of 10000ms while waiting for the simulator". We raise the
   floor; we never lower a timeout upstream chose.
"""
import os
import carla

_MIN_TIMEOUT = float(os.environ.get("TTSG_MIN_CARLA_TIMEOUT", "180"))
_orig_set_timeout = carla.Client.set_timeout


def _patched_set_timeout(self, seconds):
    return _orig_set_timeout(self, max(float(seconds), _MIN_TIMEOUT))


carla.Client.set_timeout = _patched_set_timeout

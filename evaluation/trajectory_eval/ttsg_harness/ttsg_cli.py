#!/usr/bin/env python3
"""Run a pinned-TTSG evaluation entrypoint (baselines/ttsg/evaluation) with the compat patch
in ttsg_compat.py applied.

    python ttsg_cli.py build_graph_cache <args...>
    python ttsg_cli.py execute_plans <args...>
"""
import runpy, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TTSG_EVAL = HERE.parents[2] / "baselines" / "ttsg" / "evaluation"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TTSG_EVAL))

import ttsg_compat  # noqa: F401,E402  (applies the patches)

module = sys.argv.pop(1)
sys.argv[0] = str(TTSG_EVAL / f"{module}.py")
runpy.run_path(sys.argv[0], run_name="__main__")

"""Shared helpers for the policy-benchmark tables (tab_policies.py, tab_supp_q2_*.py).

Runs are read from a runs root laid out by evaluation/policy_benchmark/run_benchmark.sh:
    <root>/<agent>/<episode>_s<seed>/{metrics.json, states.jsonl, route.json, map_raster.h5}
(a directory name without _s<seed> counts as seed 0). Scoring is evaluation/policy_benchmark/scoring/rescore.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "evaluation", "policy_benchmark", "scoring"))
from rescore import collect, category, AGENT_NAMES, CATS  # noqa: E402,F401

import numpy as np  # noqa: E402

ALL_AGENTS = ["roach", "cilrs", "lbc", "interfuser", "tfpp", "uniad", "vad"]
CAMERA_AGENTS = ["tfpp", "interfuser", "cilrs", "lbc"]


def merged(roots, agent, horizon=None):
    """{episode: {seed: score}} merged over several runs roots (later roots fill in / override)."""
    out = {}
    for r in roots:
        for ep, seeds in collect(r, agent, horizon).items():
            out.setdefault(ep, {}).update(seeds)
    return out


def complete_seeds(sc, episodes=None):
    """Seeds for which every episode (all of `episodes`, default all present) has a score."""
    eps = list(episodes) if episodes else list(sc)
    if not eps or any(ep not in sc for ep in eps):
        missing = [ep for ep in eps if ep not in sc]
        if missing:
            print(f"[warn] {len(missing)} episode(s) have no finished run: {' '.join(missing[:5])}", file=sys.stderr)
        eps = [ep for ep in eps if ep in sc]
    common = set.intersection(*(set(sc[ep]) for ep in eps)) if eps else set()
    return sorted(common), eps


def mean_std(vals):
    vals = np.asarray(vals, float)
    return float(vals.mean()), (float(vals.std(ddof=1)) if len(vals) > 1 else None)


def fmt(m, s, nd=3):
    return f"{m:.{nd}f}" if s is None else f"{m:.{nd}f}±{s:.{nd}f}"

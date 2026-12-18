#!/usr/bin/env python3
"""Metric 5 -- Spatial extent vs requested extent (Tier A, all 5 methods).

Motivating question: prompts describe 300-500 m networks;
ScenarioControl emits a fixed 64x64 m ego-tile. Quantify the gap.

Definition:
  - requested_extent_m = the LARGEST number immediately followed by a metre
    unit ("m" or "meter(s)") anywhere in the prompt text (lib.
    extract_numbers_with_unit). This is a heuristic proxy for "how big a
    network the prompt describes" -- prompts state arm lengths, radii,
    block sizes, spacings etc. as explicit metre figures, and the largest
    one is usually close to the overall network span. Stated explicitly as
    a heuristic, not a semantic parse of "the requested size".
  - generated_extent_m = max(xmax-xmin, ymax-ymin) of the sample's own
    `extent` from graph_extract (for ScenarioControl this is its declared
    64x64 m ego-tile, per parse_common's convention, not just the bounding
    box of wherever its points land -- the empty declared tile IS what it
    generates).
  - coverage_ratio = generated_extent_m / requested_extent_m. 1.0 = the
    generated network spans as much as the prompt's largest stated figure;
    <1 = under-sized; ScenarioControl's fixed 64 m tile against typical
    300-500 m requests will show ratios well under 1.
  - Reported as the distribution (median, p10, p90) of coverage_ratio per
    method per scope, plus the raw requested/generated medians in metres.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
import graph_extract as ge
from m3_fidelity import parse_max_length_m


def run():
    out = {}
    scatter = []
    for method in lib.METHODS:
        for scope, ids in lib.SCOPE_PAIRS:
            ratios, reqs, gens = [], [], []
            for map_id in ids:
                prompt = lib.get_prompt(map_id, scope)
                req = parse_max_length_m(prompt)
                g = ge.extract(method, map_id, scope)
                if not g.get("ok") or req is None or req <= 0:
                    continue
                xmin, xmax, ymin, ymax = g["extent"]
                gen = max(xmax - xmin, ymax - ymin)
                ratios.append(gen / req)
                reqs.append(req); gens.append(gen)
                scatter.append({"method": method, "scope": scope, "id": map_id, "requested_m": req, "generated_m": gen})
            key = f"{method}|{scope}"
            if ratios:
                out[key] = {
                    "n": len(ratios),
                    "median_requested_m": float(np.median(reqs)),
                    "median_generated_m": float(np.median(gens)),
                    "median_coverage_ratio": float(np.median(ratios)),
                    "p10_coverage_ratio": float(np.percentile(ratios, 10)),
                    "p90_coverage_ratio": float(np.percentile(ratios, 90)),
                }
            else:
                out[key] = {"n": 0}
    return out, scatter


if __name__ == "__main__":
    r, scatter = run()
    lib.save_json({"summary": r, "scatter": scatter}, os.path.join(lib.PARTIALS, "m5_extent.json"))
    for k, v in r.items():
        if v.get("n"):
            print(f"{k:28s} n={v['n']:3d} med_req={v['median_requested_m']:6.1f}m "
                  f"med_gen={v['median_generated_m']:6.1f}m ratio={v['median_coverage_ratio']:.3f}")
        else:
            print(f"{k:28s} n=0")

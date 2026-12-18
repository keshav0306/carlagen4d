#!/usr/bin/env python3
"""Metric 4 -- Diversity / near-duplicate rate (Tier A, all 5 methods).

Motivating question: LCTGen retrieves from a fixed library
of 30 cached Waymo templates -- if 87+ prompts collapse onto a handful of
distinct outputs, that should show up as a NUMBER, not just be asserted.

Definition (reimplementable):
  1. For every successfully-generated (method, map_id) sample, build a
     scale- and translation-normalized 40x40 binary occupancy fingerprint
     of its lane-graph geometry (lib.rasterize: every node's polyline is
     densified and rasterized into a grid whose extent is the sample's OWN
     bounding box +5% pad -- i.e. shape only, not absolute scale/position;
     rotation is NOT normalized, since orientation is a genuine generative
     difference we want the fingerprint to be sensitive to).
  2. For every pair of samples of the SAME method (within the same scope:
     base-vs-base, novel-vs-novel -- never cross-scope), compute cosine
     similarity between their fingerprint vectors.
  3. A pair is a NEAR-DUPLICATE iff cosine similarity >= DUP_THRESH = 0.90.
  4. near_dup_rate = (#near-duplicate pairs) / (#all pairs).
  5. effective_cluster_count = number of connected components of the graph
     whose nodes are samples and whose edges are near-duplicate pairs
     (transitive closure via union-find) -- i.e. "how many effectively
     distinct outputs did this method actually produce over N prompts".
     effective_cluster_ratio = effective_cluster_count / N.
     A method producing genuinely distinct output per prompt should have
     effective_cluster_ratio close to 1.0; a retrieval method drawing from
     a small template library should show a low ratio (and its
     effective_cluster_count should sit near the size of its template
     library, if known -- LCTGen's is 30).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
import graph_extract as ge

DUP_THRESH = 0.90


def union_find_clusters(n, pairs):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in pairs:
        union(a, b)
    roots = set(find(i) for i in range(n))
    return len(roots)


def run(grid=40):
    out = {}
    for method in lib.METHODS:
        for scope, ids in lib.SCOPE_PAIRS:
            fps, valid_ids = [], []
            for map_id in ids:
                g = ge.extract(method, map_id, scope)
                if not g.get("ok"):
                    continue
                pts_list = [nd["pts"] for nd in g["nodes"] if len(nd["pts"]) >= 2]
                if not pts_list:
                    continue
                fps.append(lib.rasterize(pts_list, grid=grid))
                valid_ids.append(map_id)
            n = len(fps)
            if n < 2:
                out[f"{method}|{scope}"] = {"n": n, "note": "too few samples to compute pairwise diversity"}
                continue
            F = np.stack(fps)
            norms = np.linalg.norm(F, axis=1) + 1e-9
            sim = (F @ F.T) / np.outer(norms, norms)
            iu = np.triu_indices(n, 1)
            sims = sim[iu]
            near_dup_pairs = [(int(iu[0][k]), int(iu[1][k])) for k in range(len(sims)) if sims[k] >= DUP_THRESH]
            n_pairs = len(sims)
            near_dup_rate = len(near_dup_pairs) / n_pairs if n_pairs else None
            eff_clusters = union_find_clusters(n, near_dup_pairs)
            out[f"{method}|{scope}"] = {
                "n": n,
                "n_pairs": n_pairs,
                "mean_pairwise_cosine_sim": float(np.mean(sims)),
                "median_pairwise_cosine_sim": float(np.median(sims)),
                "near_dup_threshold": DUP_THRESH,
                "n_near_dup_pairs": len(near_dup_pairs),
                "near_dup_rate": near_dup_rate,
                "effective_cluster_count": eff_clusters,
                "effective_cluster_ratio": eff_clusters / n,
            }
    return out


if __name__ == "__main__":
    r = run()
    lib.save_json(r, os.path.join(lib.PARTIALS, "m4_diversity.json"))
    for k, v in r.items():
        if "effective_cluster_ratio" in v:
            print(f"{k:28s} n={v['n']:3d} near_dup_rate={v['near_dup_rate']:.3f} "
                  f"eff_clusters={v['effective_cluster_count']:3d} ratio={v['effective_cluster_ratio']:.3f}")
        else:
            print(f"{k:28s} {v}")

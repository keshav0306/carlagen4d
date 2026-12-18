"""tab:knn_purity -- fraction of patches with no nuPlan patch among their k nearest neighbours.

Reads patches_v2.json written by evaluation/map_eval/real_world/build_v2.py (200 m road-level
patches of nuPlan, CARLA stock towns, the Waymo retrieval library and our maps). Two full
feature spaces, built exactly as embed_v2.py builds them before projecting to 2-D:
  WL topology        Weisfeiler-Lehman label histogram over the junction graph, L2-normalised
                     per patch
  road-level struct. road-level descriptors (extent dropped), standardised per dimension over
                     all patches
For every patch, the k nearest other patches (Euclidean, the patch itself excluded) are found
in the full space, not in a 2-D projection; the table reports, per corpus, the fraction of its
patches none of whose neighbours is a nuPlan patch. The nuPlan row is the self-baseline.

usage:
  python tables/tab_knn_purity.py $CARLAGEN4D_OUT/map_eval/real_world/patches_v2.json [--k 10]
"""
import argparse
import json

import numpy as np

from _table_fmt import print_md

ORDER = [("nuplan", "nuPlan (self-baseline)"), ("carla", "CARLA stock towns"),
         ("waymo", "Waymo (retrieval library)"), ("ours_novel", "Ours (novel prompts)"),
         ("ours_base", "Ours (base prompts)")]


def no_ref_fraction(X, lab, ref, k):
    sq = (X * X).sum(1)
    D = sq[:, None] + sq[None, :] - 2 * X @ X.T
    np.fill_diagonal(D, np.inf)
    nn = np.argpartition(D, k, axis=1)[:, :k]
    has_ref = (lab[nn] == ref).any(1)
    return {c: float(np.mean(~has_ref[lab == c])) for c in np.unique(lab)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("patches")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--reference", default="nuplan")
    a = ap.parse_args()
    d = json.load(open(a.patches))
    F, R = d["features"], d["records"]
    lab = np.array([r["corpus"] for r in R])
    keep = [i for i, n in enumerate(F) if n != "extent_m"]
    Xs = np.array([[r["fv"][i] for i in keep] for r in R], float)
    Xs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-9)
    vocab = sorted({key for r in R for key in r["wl"]})
    Xw = np.array([[r["wl"].get(key, 0) for key in vocab] for r in R], float)
    Xw = Xw / (np.linalg.norm(Xw, axis=1, keepdims=True) + 1e-9)
    wl = no_ref_fraction(Xw, lab, a.reference, a.k)
    st = no_ref_fraction(Xs, lab, a.reference, a.k)
    rows = [[name, int((lab == c).sum()), f"{100 * wl[c]:.1f}%", f"{100 * st[c]:.1f}%"]
            for c, name in ORDER if c in wl]
    print_md(["Corpus", "patches", "WL topology", "Road-level structure"], rows)


if __name__ == "__main__":
    main()

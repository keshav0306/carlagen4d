"""2D map space, v2: three compression functions over the SAME patches.

  (a) shape     -- rotation-normalised occupancy raster -> t-SNE. No hand-designed features.
  (b) structure -- road-level descriptors, standardised -> PCA (interpretable loadings).
  (c) topology  -- Weisfeiler-Lehman label histogram over the road-level junction graph
                   -> t-SNE. No coordinates and no arity threshold: two patches are close
                   iff their junction neighbourhoods look alike.

Elevation is NOT an axis in any of them. nuPlan's z is a normalisation window rather than
real grade, so it is unmeasurable there, and folding a field the reference does not have
into a shared space would manufacture novelty. It is reported as a separate panel (d).
"""
import json, os, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

HERE = os.environ.get("REAL_WORLD_OUT") or os.path.join(
    os.environ.get("CARLAGEN4D_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "outputs")),
    "map_eval", "real_world")
GRID = 40
ORDER = ["nuplan", "waymo", "carla", "ours_base", "ours_novel"]
STYLE = {"nuplan": ("#9aa5b1", "o", 1, "nuPlan (real logged)"),
         "waymo": ("#c38b5f", "^", 2, "Waymo (retrieval library)"),
         "carla": ("#5a8f4e", "s", 3, "CARLA stock towns"),
         "ours_base": ("#d95f02", "P", 4, "Ours (base)"),
         "ours_novel": ("#123d6b", "*", 5, "Ours (novel)")}


def rot_normalise(fp):
    img = np.asarray(fp, float).reshape(GRID, GRID)
    ys, xs = np.nonzero(img > 0.05)
    if len(xs) < 8:
        return img.ravel()
    P = np.stack([xs - xs.mean(), ys - ys.mean()], 1)
    _, _, V = np.linalg.svd(P - P.mean(0), full_matrices=False)
    ang = np.arctan2(V[0, 1], V[0, 0])
    c, s = np.cos(-ang), np.sin(-ang)
    Q = P @ np.array([[c, -s], [s, c]]).T
    q = np.zeros((GRID, GRID)); hi = np.abs(Q).max() + 1e-9
    idx = np.clip(((Q / hi) * (GRID / 2 - 1) + GRID / 2).astype(int), 0, GRID - 1)
    for a, b in idx:
        q[b, a] = 1.0
    return q.ravel()


def scatter(ax, Y, lab, title, xlab=None, ylab=None):
    for c in ORDER:
        m = lab == c
        col, mk, z, lb = STYLE[c]
        ax.scatter(Y[m, 0], Y[m, 1], s=(30 if c.startswith("ours") else 14), c=col, marker=mk,
                   alpha=0.8 if c.startswith("ours") else 0.45, linewidths=0, zorder=z, label=lb)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)
    if xlab: ax.set_xlabel(xlab, fontsize=7)
    if ylab: ax.set_ylabel(ylab, fontsize=7)


def main():
    d = json.load(open(f"{HERE}/patches_v2.json"))
    F, R = d["features"], d["records"]
    fps = np.load(f"{HERE}/fps_v2.npy")
    lab = np.array([r["corpus"] for r in R])

    keep = [i for i, n in enumerate(F) if n != "extent_m"]   # now constant at 200 everywhere
    Xs = np.array([[r["fv"][i] for i in keep] for r in R], float)
    Xs = (Xs - Xs.mean(0)) / (Xs.std(0) + 1e-9)
    kept = [F[i] for i in keep]

    Xshape = np.array([rot_normalise(f) for f in fps])

    vocab = sorted({k for r in R for k in r["wl"]})
    Xw = np.array([[r["wl"].get(k, 0) for k in vocab] for r in R], float)
    Xw = Xw / (np.linalg.norm(Xw, axis=1, keepdims=True) + 1e-9)   # per-patch L2, so size
    print(f"patches={len(R)} wl_vocab={len(vocab)}")             # does not dominate

    fig, ax = plt.subplots(1, 4, figsize=(16.5, 4.3))
    ts = dict(n_components=2, random_state=0, init="pca", perplexity=30)
    scatter(ax[0], TSNE(**ts).fit_transform(Xshape), lab,
            "(a) shape: rotation-normalised raster (t-SNE)")
    pc = PCA(2, random_state=0).fit(Xs)
    l0 = ", ".join(kept[i] for i in np.argsort(-np.abs(pc.components_[0]))[:2])
    l1 = ", ".join(kept[i] for i in np.argsort(-np.abs(pc.components_[1]))[:2])
    scatter(ax[1], pc.transform(Xs), lab,
            f"(b) structure: road-level descriptors (PCA)\n"
            f"PC1 {pc.explained_variance_ratio_[0]*100:.0f}%, "
            f"PC2 {pc.explained_variance_ratio_[1]*100:.0f}%",
            xlab="PC1 ~ " + l0, ylab="PC2 ~ " + l1)
    scatter(ax[2], TSNE(**ts).fit_transform(Xw), lab,
            "(c) topology: Weisfeiler-Lehman histogram (t-SNE)")

    # (d) elevation: ours-only, since nuPlan/Waymo carry no usable z
    g = collections.defaultdict(list)
    for r in R:
        g[r["corpus"]].append(r["grade_sep"])
    xs = np.arange(len(ORDER))
    fr = [100.0 * np.mean(np.array(g[c]) > 0) if g[c] else 0.0 for c in ORDER]
    ax[3].bar(xs, fr, color=[STYLE[c][0] for c in ORDER], width=0.62)
    for i, c in enumerate(ORDER):
        if c in ("nuplan", "waymo"):
            ax[3].text(i, 1.5, "no usable $z$", rotation=90, fontsize=7, ha="center", color="#555")
    ax[3].set_xticks(xs)
    ax[3].set_xticklabels(["nuPlan", "Waymo", "CARLA", "Ours (base)", "Ours (novel)"],
                          fontsize=7, rotation=20, ha="right")
    ax[3].set_ylabel("patches with grade separation (%)", fontsize=7.5)
    ax[3].set_title("(d) grade separation\n(measurable only where $z$ is real)", fontsize=9)
    ax[3].spines[["top", "right"]].set_visible(False)
    ax[3].tick_params(labelsize=7)

    ax[0].legend(frameon=False, fontsize=7.5, loc="best", markerscale=1.5)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{HERE}/map_space_v2.{e}", dpi=200, bbox_inches="tight")
    print("wrote map_space_v2.png")


if __name__ == "__main__":
    main()

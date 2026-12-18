"""
Standalone scene-graph tools for ScenarioControl outputs (our export format, see sc_prompt_gen.scene_from_batch):
  - structural extraction: successor graph, boundary legs, junction lanes
  - self-verification checks (per sample, per check)
  - BEV renderer: 300 dpi PDF+PNG, lanes with direction, connectivity links, junction extents,
    agent boxes, scale bar, consistent palette; prompt x seed grid.
No dependency on the ScenarioControl repo.
"""
import os, glob, json, pickle, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
from matplotlib.collections import LineCollection

PRED, SUCC, SELF = 1, 2, 3
PALETTE = dict(
    road="#d9d9d9", lane="#6e6e6e", green="#2a9d5c", red="#c0392b",
    link="#1f77b4", junction="#f6d55c", vehicle="#3a6ea5", ego="#e07b00",
    pedestrian="#8e44ad", static="#7f7f7f", boundary="#bbbbbb", text="#222222",
)
LANE_TYPE_COLOR = {0: PALETTE["lane"], 1: PALETTE["green"], 2: PALETTE["red"]}
AGENT_TYPE_COLOR = {0: PALETTE["vehicle"], 1: PALETTE["pedestrian"], 2: PALETTE["static"]}


# ----------------------------------------------------------------------------- loading
def load_scenes(out_dir):
    scenes = []
    for f in sorted(glob.glob(os.path.join(out_dir, "*.pkl"))):
        with open(f, "rb") as fh:
            scenes.append(pickle.load(fh))
    return scenes


# ----------------------------------------------------------------------------- graph
def succ_adjacency(conn):
    """A[i,j]=1 iff edge i->j (i precedes j). Uses the 'pred' entries, the convention documented in
    ScenarioControl utils/metrics_helpers.py:357-362."""
    return (conn == PRED).astype(np.int64)


def polyline_length(pts):
    return float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum())


def _seg_intersect(p1, p2, p3, p4):
    def ccw(a, b, c): return (c[1]-a[1])*(b[0]-a[0]) > (b[1]-a[1])*(c[0]-a[0])
    return ccw(p1, p3, p4) != ccw(p2, p3, p4) and ccw(p1, p2, p3) != ccw(p1, p2, p4)


def self_intersects(pts):
    p = pts[:, :2]; n = len(p) - 1
    for a in range(n):
        for b in range(a + 2, n):
            if _seg_intersect(p[a], p[a+1], p[b], p[b+1]):
                return True
    return False


def obb_corners(x, y, c, s, L, W):
    dx, dy = L / 2, W / 2
    local = np.array([[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy]])
    R = np.array([[c, -s], [s, c]])
    return local @ R.T + np.array([x, y])


def obb_overlap(c1, c2):
    """Separating-axis test for two convex quads."""
    for poly in (c1, c2):
        for k in range(4):
            edge = poly[(k+1) % 4] - poly[k]
            axis = np.array([-edge[1], edge[0]])
            n = np.linalg.norm(axis)
            if n < 1e-9: continue
            axis /= n
            p1 = c1 @ axis; p2 = c2 @ axis
            if p1.max() < p2.min() or p2.max() < p1.min():
                return False
    return True


def agent_boxes(scene):
    A = scene["agent_states"]
    out = []
    for a in A:
        x, y, z, v, c, s, L, W, H = a[:9]
        n = math.hypot(c, s) or 1.0
        out.append(obb_corners(x, y, c / n, s / n, max(L, 0.1), max(W, 0.1)))
    return out


def _perimeter_param(pt, half):
    """Arc-length position of a border point along the square perimeter (clockwise from the bottom-left corner)."""
    x, y = float(pt[0]), float(pt[1]); side = 2 * half
    d = {"bottom": abs(y + half), "right": abs(x - half), "top": abs(y - half), "left": abs(x + half)}
    k = min(d, key=d.get)
    if k == "bottom": return x + half
    if k == "right":  return side + (y + half)
    if k == "top":    return 2 * side + (half - x)
    return 3 * side + (half - y)


def boundary_legs(scene, margin=5.0, gap_m=9.0):
    """Road 'legs' of the 64 m tile: lane ends that enter (no predecessor, start near the border) or leave
    (no successor, end near the border) the tile, clustered by position along the border perimeter (points closer
    than gap_m along the perimeter belong to the same leg; adjacent lanes of one road are ~3-4 m apart).
    Returns list of legs: dict(bearing_deg, n_in, n_out, lanes, one_way)."""
    R = scene["road_points"]; A = succ_adjacency(scene["lane_conn"])
    half = scene.get("fov", 64.0) / 2; per = 8 * half
    outdeg = A.sum(1) - np.diag(A); indeg = A.sum(0) - np.diag(A)
    ends = []
    for i in range(len(R)):
        s, e = R[i, 0, :2], R[i, -1, :2]
        if indeg[i] == 0 and np.max(np.abs(s)) > half - margin:
            ends.append((_perimeter_param(s, half), "in", i, s))
        if outdeg[i] == 0 and np.max(np.abs(e)) > half - margin:
            ends.append((_perimeter_param(e, half), "out", i, e))
    if not ends: return []
    ends.sort(key=lambda t: t[0])
    # de-duplicate coincident crossings (a lane splitting into two right at the border): keep one per 2 m
    dedup = [ends[0]]
    for t in ends[1:]:
        if t[0] - dedup[-1][0] <= 2.0 and t[1] == dedup[-1][1]: continue
        dedup.append(t)
    ends = dedup
    clusters = [[ends[0]]]
    for t in ends[1:]:
        if t[0] - clusters[-1][-1][0] <= gap_m: clusters[-1].append(t)
        else: clusters.append([t])
    if len(clusters) > 1 and (per - clusters[-1][-1][0]) + clusters[0][0][0] <= gap_m:   # wrap-around
        clusters[0] = clusters[-1] + clusters[0]; clusters.pop()
    legs = []
    for cl in clusters:
        c = np.mean([t[3] for t in cl], 0)
        n_in = sum(t[1] == "in" for t in cl); n_out = sum(t[1] == "out" for t in cl)
        legs.append(dict(bearing_deg=math.degrees(math.atan2(c[1], c[0])) % 360, n_in=n_in, n_out=n_out,
                         lanes=[t[2] for t in cl], one_way=int(n_in == 0 or n_out == 0), center=c.tolist()))
    return legs


def junction_lanes(scene):
    """Lanes taking part in a branching/merging or crossing another lane (used for junction shading)."""
    R = scene["road_points"]; A = succ_adjacency(scene["lane_conn"]); n = len(R)
    outdeg = A.sum(1) - np.diag(A); indeg = A.sum(0) - np.diag(A)
    J = set()
    for i in range(n):
        if outdeg[i] > 1: J.add(i); J.update(np.nonzero(A[i])[0].tolist())
        if indeg[i] > 1: J.add(i); J.update(np.nonzero(A[:, i])[0].tolist())
    # crossings between unconnected lanes
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j] or A[j, i]: continue
            pi, pj = R[i, :, :2], R[j, :, :2]
            if np.max(pi.min(0) - pj.max(0)) > 0 or np.max(pj.min(0) - pi.max(0)) > 0: continue
            hit = False
            for a in range(0, 19, 2):
                for b in range(0, 19, 2):
                    if _seg_intersect(pi[a], pi[a+2 if a+2 < 20 else 19], pj[b], pj[b+2 if b+2 < 20 else 19]):
                        hit = True; break
                if hit: break
            if hit: J.add(i); J.add(j)
    J.discard(-1)
    return sorted(J)


# ----------------------------------------------------------------------------- checks
def verify_scene(scene, link_tol=2.5, min_len=1.0):
    R = scene["road_points"]; conn = scene["lane_conn"]; n = len(R)
    res = {}
    # 1. connectivity resolvable + bidirectional: conn[i,j]==PRED <=> conn[j,i]==SUCC ; diagonal == SELF
    diag_ok = bool(np.all(np.diag(conn) == SELF)) and not np.any((conn == SELF) & ~np.eye(n, dtype=bool))
    pred = (conn == PRED); succ = (conn == SUCC)
    asym = int(np.sum(pred & ~succ.T) + np.sum(succ & ~pred.T))
    n_links = int(pred.sum())
    res["diag_self_ok"] = diag_ok
    res["n_links"] = n_links
    res["asymmetric_links"] = asym
    res["bidirectional"] = diag_ok and asym == 0
    half = scene.get("fov", 64.0) / 2; margin = 4.0
    # 2. dangling: predicted link whose endpoints do not meet geometrically
    gaps = []
    for i, j in zip(*np.nonzero(pred)):
        gaps.append(float(np.linalg.norm(R[i, -1, :2] - R[j, 0, :2])))
    gaps = np.array(gaps) if gaps else np.zeros(0)
    res["max_link_gap_m"] = float(gaps.max()) if len(gaps) else 0.0
    res["dangling_links"] = int((gaps > link_tol).sum())
    res["no_dangling"] = res["dangling_links"] == 0
    # unresolved endpoints: lanes ending inside the tile with no successor (or starting inside with no predecessor)
    A = succ_adjacency(conn); outdeg = A.sum(1) - np.diag(A); indeg = A.sum(0) - np.diag(A)
    open_ends = [i for i in range(n) if outdeg[i] == 0 and np.max(np.abs(R[i, -1, :2])) < half - margin]
    open_starts = [i for i in range(n) if indeg[i] == 0 and np.max(np.abs(R[i, 0, :2])) < half - margin]
    res["interior_open_ends"] = len(open_ends); res["interior_open_starts"] = len(open_starts)
    # 3. degenerate lanes
    lens = np.array([polyline_length(R[i]) for i in range(n)])
    at_border = np.array([np.max(np.abs(R[i, :, :2])) > half - 1.0 for i in range(n)]) if n else np.zeros(0, bool)
    res["min_lane_len_m"] = float(lens.min()) if n else 0.0
    res["border_fragments"] = int(((lens < min_len) & at_border).sum())      # lanes clipped by the 64 m crop
    res["zero_length_lanes"] = int(((lens < min_len) & ~at_border).sum())    # interior sub-metre lanes (true degeneracy)
    res["self_intersecting_lanes"] = int(sum(self_intersects(R[i]) for i in range(n) if lens[i] >= min_len))
    res["no_degenerate"] = res["zero_length_lanes"] == 0 and res["self_intersecting_lanes"] == 0
    # 4. agent boxes not stacked
    boxes = agent_boxes(scene); types = scene["agent_types"]
    pairs = 0; veh_pairs = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if obb_overlap(boxes[i], boxes[j]):
                pairs += 1
                if types[i] == 0 and types[j] == 0: veh_pairs += 1
    res["overlapping_agent_pairs"] = pairs; res["overlapping_vehicle_pairs"] = veh_pairs
    res["no_stacked_agents"] = pairs == 0
    # 5. descriptive structure for prompt matching
    legs = boundary_legs(scene)
    res["n_legs"] = len(legs)
    res["legs"] = [dict(bearing=round(l["bearing_deg"]), n_in=l["n_in"], n_out=l["n_out"]) for l in legs]
    res["n_junction_lanes"] = len(junction_lanes(scene))
    res["n_vehicles"] = int((types == 0).sum()); res["n_pedestrians"] = int((types == 1).sum()); res["n_static"] = int((types == 2).sum())
    res["lane_type_counts"] = {int(k): int(v) for k, v in zip(*np.unique(scene["lane_types"], return_counts=True))}
    res["structural_pass"] = bool(res["bidirectional"] and res["no_dangling"] and res["no_degenerate"] and res["no_stacked_agents"])
    return res


# ----------------------------------------------------------------------------- rendering
def rot_up(xy):
    """Model frame has the ego at the origin heading +x. Display frame: ego heading up (BEV caption convention):
    (x, y) -> (-y, x)."""
    xy = np.asarray(xy, dtype=float)
    out = np.empty_like(xy); out[..., 0] = -xy[..., 1]; out[..., 1] = xy[..., 0]
    return out


def draw_scene(ax, scene, title=None, show_links=True, show_junction=True, lane_width=3.2, scale_bar=True, fontsize=6,
               show_agents=True):
    """show_agents=False -> map-only mode: draws road/lane geometry (bands, centrelines, direction
    markers, junction-extent shading, successor links) but omits vehicle/pedestrian/static agent boxes
    entirely, for fair visual comparison against methods whose renders never include agents."""
    conn = scene["lane_conn"]; A = succ_adjacency(conn)
    R = scene["road_points"].copy(); R[..., :2] = rot_up(R[..., :2]); n = len(R)
    half = scene.get("fov", 64.0) / 2
    ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_aspect("equal")
    ax.set_facecolor("white")
    for sp in ax.spines.values(): sp.set_edgecolor(PALETTE["boundary"]); sp.set_linewidth(0.6)
    ax.set_xticks([]); ax.set_yticks([])
    band = lane_width * ax.get_window_extent().width / (2 * half) * 72 / ax.figure.dpi  # points
    # junction extents: wide translucent band under every lane that branches, merges or crosses another lane
    if show_junction:
        J = junction_lanes(scene)
        if J:
            ax.add_collection(LineCollection([R[i, :, :2] for i in J], colors=PALETTE["junction"], linewidths=band * 1.8,
                                             alpha=0.45, capstyle="round", zorder=0.5))
    # road bands
    segs = [R[i, :, :2] for i in range(n)]
    ax.add_collection(LineCollection(segs, colors=PALETTE["road"], linewidths=band, capstyle="round", zorder=1))
    # centrelines by type + direction arrows
    for i in range(n):
        p = R[i, :, :2]; col = LANE_TYPE_COLOR.get(int(scene["lane_types"][i]), PALETTE["lane"])
        ax.plot(p[:, 0], p[:, 1], color=col, lw=0.7, ls=(0, (3, 1.5)), zorder=2)
        k = 9
        d = p[k+1] - p[k]
        if np.linalg.norm(d) > 1e-3:
            ax.annotate("", xy=p[k+1], xytext=p[k], arrowprops=dict(arrowstyle="-|>", color=col, lw=0.6, mutation_scale=6), zorder=3)
        ax.plot(p[0, 0], p[0, 1], marker="o", ms=1.4, color=col, zorder=3, mew=0)
        ax.plot(p[-1, 0], p[-1, 1], marker="s", ms=1.4, color=col, zorder=3, mew=0)
    # connectivity links (end of i -> start of j)
    if show_links:
        for i, j in zip(*np.nonzero(A)):
            if i == j: continue
            a, b = R[i, -1, :2], R[j, 0, :2]
            ax.plot([a[0], b[0]], [a[1], b[1]], color=PALETTE["link"], lw=0.5, alpha=0.9, zorder=2.5)
    # agents (vehicles/pedestrians/static objects) -- skipped entirely in map-only mode
    if show_agents:
        boxes = agent_boxes(scene)
        for k, (box, t) in enumerate(zip(boxes, scene["agent_types"])):
            col = AGENT_TYPE_COLOR.get(int(t), PALETTE["static"])
            a = scene["agent_states"][k]
            is_ego = (k == 0 and abs(a[0]) < 2.0 and abs(a[1]) < 2.0)
            fc = PALETTE["ego"] if is_ego else col
            ax.add_patch(Polygon(rot_up(box), closed=True, facecolor=fc, edgecolor="black", lw=0.3, alpha=0.9, zorder=4))
            c, s = a[4], a[5]; nn_ = math.hypot(c, s) or 1
            p0 = rot_up([a[0], a[1]]); p1 = rot_up([a[0] + 0.5 * a[6] * c / nn_, a[1] + 0.5 * a[6] * s / nn_])
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="white", lw=0.5, zorder=5)
    if scale_bar:
        x0, y0 = -half + 3, -half + 3
        ax.plot([x0, x0 + 10], [y0, y0], color=PALETTE["text"], lw=1.2, zorder=6)
        ax.text(x0 + 5, y0 + 1.0, "10 m", ha="center", va="bottom", fontsize=fontsize, color=PALETTE["text"], zorder=6)
    if title:
        ax.set_title(title, fontsize=fontsize + 1, loc="left", pad=2)


def legend_handles():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    return [
        Line2D([0], [0], color=PALETTE["lane"], lw=1, ls="--", label="lane centreline (arrow = travel dir.)"),
        Line2D([0], [0], color=PALETTE["green"], lw=1, ls="--", label="green-light lane"),
        Line2D([0], [0], color=PALETTE["red"], lw=1, ls="--", label="red-light lane"),
        Line2D([0], [0], color=PALETTE["link"], lw=1, label="predicted successor link"),
        Patch(facecolor=PALETTE["junction"], alpha=0.45, label="junction extent (lanes that branch/merge/cross)"),
        Patch(facecolor=PALETTE["ego"], label="ego vehicle"), Patch(facecolor=PALETTE["vehicle"], label="vehicle"),
        Patch(facecolor=PALETTE["pedestrian"], label="pedestrian"), Patch(facecolor=PALETTE["static"], label="static object"),
    ]


def render_single(scene, out_base, dpi=300, checks=None, show_agents=True, show_status=None):
    """show_agents=False -> map-only render (no vehicle/pedestrian/static boxes). show_status controls
    whether the PASS/FAIL structural-check verdict is burned into the title; defaults to show_agents
    (i.e. map-only renders also omit the PASS/FAIL stamp and the agent count N_a, since neither is a
    property of the road geometry) but can be set independently."""
    if show_status is None:
        show_status = show_agents
    fig, ax = plt.subplots(figsize=(4, 4), dpi=dpi)
    fig.canvas.draw()
    t = f"{scene['sample_id']}  |  N_l={scene['num_lanes']}"
    if show_agents:
        t += f" N_a={scene['num_agents']}"
    t += f" map={scene['map_id']}"
    if checks and show_status: t += f"  |  {'PASS' if checks['structural_pass'] else 'FAIL'}"
    draw_scene(ax, scene, title=t, show_agents=show_agents)
    fig.tight_layout()
    fig.savefig(out_base + ".png", dpi=dpi); fig.savefig(out_base + ".pdf")
    plt.close(fig)


def render_grid(scenes_by_prompt, prompts, seeds, out_base, dpi=300, checks=None, wrap=70, panel=2.6,
                 show_agents=True, show_status=None):
    """scenes_by_prompt: {prompt_id: {seed: scene}}; prompts: list of dicts (id, prompt) -> rows; seeds -> cols.
    show_agents=False -> map-only grid (no agent boxes, no legend entries for agent types); show_status
    defaults to show_agents (map-only also drops the PASS/FAIL stamp and N_a)."""
    if show_status is None:
        show_status = show_agents
    import textwrap
    nr, nc = len(prompts), len(seeds)
    fig, axes = plt.subplots(nr, nc + 1, figsize=(panel * nc + 3.2, panel * nr + 0.9), dpi=dpi,
                             gridspec_kw=dict(width_ratios=[1.25] + [1] * nc, wspace=0.05, hspace=0.12))
    axes = np.atleast_2d(axes)
    fig.canvas.draw()
    for r, p in enumerate(prompts):
        axt = axes[r, 0]; axt.axis("off")
        txt = "\n".join(textwrap.wrap(p["prompt"].replace("\n\n", " "), wrap))
        axt.text(0.0, 1.0, f"[{p['id']}]", fontsize=6.5, weight="bold", va="top", ha="left", transform=axt.transAxes)
        axt.text(0.0, 0.92, txt, fontsize=4.6, va="top", ha="left", transform=axt.transAxes, wrap=True)
        for c, s in enumerate(seeds):
            ax = axes[r, c + 1]
            sc = scenes_by_prompt.get(p["id"], {}).get(s)
            if sc is None:
                ax.axis("off"); ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes); continue
            ck = checks.get(sc["sample_id"]) if checks else None
            t = f"seed {s}  N_l={sc['num_lanes']}"
            if show_agents:
                t += f" N_a={sc['num_agents']}"
            if ck and show_status: t += f"  {'PASS' if ck['structural_pass'] else 'FAIL'}"
            draw_scene(ax, sc, title=t, fontsize=5, show_agents=show_agents)
    legend = [h for h in legend_handles() if show_agents or getattr(h, "get_label", lambda: "")() not in
              ("ego vehicle", "vehicle", "pedestrian", "static object")]
    fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=5.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.06)
    fig.savefig(out_base + ".png", dpi=dpi); fig.savefig(out_base + ".pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- cli
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes_dir", required=True); ap.add_argument("--prompts", required=True)
    ap.add_argument("--fig_dir", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--singles", action="store_true")
    ap.add_argument("--rows_per_page", type=int, default=10)
    ap.add_argument("--map_only", action="store_true",
                     help="Render road/lane geometry only (no agent boxes, no PASS/FAIL stamp). "
                          "Writes alongside the default agent-inclusive output under a '_maponly' name; "
                          "does not overwrite/replace the existing agent-inclusive renders.")
    args = ap.parse_args()
    show_agents = not args.map_only
    name_suffix = "_maponly" if args.map_only else ""
    os.makedirs(args.fig_dir, exist_ok=True)
    prompts = json.load(open(args.prompts))
    scenes = load_scenes(args.scenes_dir)
    checks = {sc["sample_id"]: verify_scene(sc) for sc in scenes}
    json.dump(checks, open(os.path.join(args.scenes_dir, "verification.json"), "w"), indent=1, default=str)
    by = {}
    for sc in scenes:
        by.setdefault(sc["prompt_id"], {})[sc["seed"]] = sc
    # paginate: one tall grid over ~20 rows exceeds matplotlib's 2^16-pixel limit at 300 dpi
    rpp = args.rows_per_page
    if len(prompts) <= rpp:
        render_grid(by, prompts, args.seeds, os.path.join(args.fig_dir, args.name + name_suffix), checks=checks, show_agents=show_agents)
    else:
        for k in range(0, len(prompts), rpp):
            render_grid(by, prompts[k:k + rpp], args.seeds, os.path.join(args.fig_dir, f"{args.name}{name_suffix}_p{k // rpp + 1:02d}"), checks=checks, show_agents=show_agents)
    if args.singles:
        sd = os.path.join(args.fig_dir, args.name + name_suffix + "_singles"); os.makedirs(sd, exist_ok=True)
        for sc in scenes:
            render_single(sc, os.path.join(sd, sc["sample_id"]), checks=checks[sc["sample_id"]], show_agents=show_agents)
    # summary table
    keys = ["bidirectional", "asymmetric_links", "n_links", "no_dangling", "dangling_links", "max_link_gap_m",
            "no_degenerate", "zero_length_lanes", "border_fragments", "self_intersecting_lanes", "no_stacked_agents", "overlapping_agent_pairs",
            "n_legs", "n_vehicles", "n_pedestrians", "n_static", "structural_pass"]
    print("sample_id\t" + "\t".join(keys))
    for sid, ck in checks.items():
        print(sid + "\t" + "\t".join(f"{ck[k]:.2f}" if isinstance(ck[k], float) else str(ck[k]) for k in keys))

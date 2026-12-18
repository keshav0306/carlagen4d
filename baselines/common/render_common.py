#!/usr/bin/env python3
"""The one renderer shared by LCTGen, ML-SceGen and OmniTester.

Same palette, line weights, scale bar, 300-dpi PNG+PDF for every figure so
panels from the three baselines can sit in one table.

    render_scene(scene_dict, "out/base")            -> out/base.png, out/base.pdf
    render_grid(rows, "out/grid")                   -> prompts down rows, seeds across columns
        rows = [{"label": "P1: ...prompt...", "cells": [scene_or_None, ...]}]
"""
from __future__ import annotations
import json, math, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

DPI = 300
PALETTE = {
    "bg": "#ffffff",
    "driving": "#d4d4d4", "driving_junction": "#bdbdbd",
    "shoulder": "#e6e6e6", "sidewalk": "#efe9d6", "biking": "#dbe8d4", "parking": "#e2dcec",
    "median": "#c9c9c9", "border": "#e6e6e6", "other": "#e0e0e0",
    "lane_edge": "#4a4a4a", "lane_center": "#8a9aa8", "ref_line": "#2f6db3",
    "road_edge": "#333333", "road_line": "#9a9a9a", "crosswalk": "#c58f2a", "stop_line": "#b03030",
    "ego": "#d62728", "vehicle": "#1f77b4", "pedestrian": "#2ca02c", "cyclist": "#9467bd",
    "traj": "#1f77b4", "scalebar": "#000000", "text": "#222222",
}
LW = {"lane_edge": 0.5, "lane_center": 0.35, "ref_line": 0.6, "polyline": 0.8, "agent": 0.6, "traj": 0.7}


def _fill_color(lane):
    t = lane.get("type", "driving")
    if t == "driving":
        return PALETTE["driving_junction"] if lane.get("in_junction") else PALETTE["driving"]
    return PALETTE.get(t, PALETTE["other"])


def _extent(scene, pad_frac=0.06):
    pts = []
    for ln in scene.get("lanes", []):
        for k in ("left", "right", "center"):
            if ln.get(k):
                pts.extend(ln[k])
    for pl in scene.get("polylines", []):
        pts.extend(pl["points"])
    for rl in scene.get("reference_lines", []):
        pts.extend(rl["points"])
    for ag in scene.get("agents", []):
        pts.append([ag["x"], ag["y"]])
    if not pts:
        return (-50, 50, -50, 50)
    a = np.asarray(pts, dtype=float)
    x0, y0 = a.min(0); x1, y1 = a.max(0)
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    side = max(w, h) * (1 + 2 * pad_frac)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2)


def _scale_bar(ax, extent):
    span = extent[1] - extent[0]
    for L in (5, 10, 20, 50, 100, 200, 500, 1000, 2000):
        if L >= span * 0.15:
            break
    x0 = extent[0] + span * 0.05
    y0 = extent[2] + span * 0.05
    ax.plot([x0, x0 + L], [y0, y0], color=PALETTE["scalebar"], lw=1.6, solid_capstyle="butt", zorder=10)
    for x in (x0, x0 + L):
        ax.plot([x, x], [y0 - span * 0.008, y0 + span * 0.008], color=PALETTE["scalebar"], lw=1.2, zorder=10)
    ax.text(x0 + L / 2, y0 + span * 0.015, f"{L} m", ha="center", va="bottom", fontsize=6, color=PALETTE["text"], zorder=10)


def _agent_patch(ag):
    L = float(ag.get("length", 4.5)); W = float(ag.get("width", 2.0)); h = float(ag.get("heading", 0.0))
    c, s = math.cos(h), math.sin(h)
    corners = np.array([[L / 2, W / 2], [L / 2, -W / 2], [-L / 2, -W / 2], [-L / 2, W / 2]])
    R = np.array([[c, -s], [s, c]])
    pts = corners @ R.T + np.array([ag["x"], ag["y"]])
    return pts, np.array([ag["x"], ag["y"]]) + R @ np.array([L / 2, 0])


def draw_scene(ax, scene, extent=None, show_scale=True, show_agents=True):
    ax.set_facecolor(PALETTE["bg"])
    for ln in scene.get("lanes", []):
        if ln.get("left") and ln.get("right") and len(ln["left"]) >= 2:
            poly = np.vstack([np.asarray(ln["left"]), np.asarray(ln["right"])[::-1]])
            ax.add_patch(Polygon(poly, closed=True, facecolor=_fill_color(ln), edgecolor=PALETTE["lane_edge"],
                                 lw=LW["lane_edge"], zorder=1))
        if ln.get("center") and ln.get("type", "driving") == "driving":
            c = np.asarray(ln["center"])
            ax.plot(c[:, 0], c[:, 1], color=PALETTE["lane_center"], lw=LW["lane_center"], ls=(0, (3, 3)), zorder=2)
    for rl in scene.get("reference_lines", []):
        p = np.asarray(rl["points"])
        ax.plot(p[:, 0], p[:, 1], color=PALETTE["ref_line"], lw=LW["ref_line"], alpha=0.8, zorder=3)
    for pl in scene.get("polylines", []):
        p = np.asarray(pl["points"])
        if len(p) < 2:
            continue
        kind = pl.get("kind", "lane_center")
        style = {"lane_center": dict(color=PALETTE["lane_center"], lw=LW["polyline"], ls=(0, (3, 2))),
                 "road_edge": dict(color=PALETTE["road_edge"], lw=LW["polyline"] * 1.3),
                 "road_line": dict(color=PALETTE["road_line"], lw=LW["polyline"]),
                 "crosswalk": dict(color=PALETTE["crosswalk"], lw=LW["polyline"]),
                 "stop_line": dict(color=PALETTE["stop_line"], lw=LW["polyline"] * 1.3)}.get(kind, dict(color=PALETTE["other"], lw=LW["polyline"]))
        ax.plot(p[:, 0], p[:, 1], zorder=2, **style)
    if show_agents:
        for ag in scene.get("agents", []):
            role = ag.get("role", "vehicle")
            col = PALETTE.get(role, PALETTE["vehicle"])
            if ag.get("trajectory") and len(ag["trajectory"]) >= 2:
                t = np.asarray(ag["trajectory"])
                ax.plot(t[:, 0], t[:, 1], color=col, lw=LW["traj"], alpha=0.75, zorder=4)
            pts, nose = _agent_patch(ag)
            ax.add_patch(Polygon(pts, closed=True, facecolor=col, edgecolor="black", lw=LW["agent"], zorder=5))
            ax.plot([nose[0]], [nose[1]], marker=".", ms=2.5, color="black", zorder=6)
    ext = extent or _extent(scene)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5); sp.set_color("#888888")
    if show_scale:
        _scale_bar(ax, ext)


def _save(fig, out_base):
    fig.savefig(out_base + ".png", dpi=DPI, bbox_inches="tight", facecolor=PALETTE["bg"])
    fig.savefig(out_base + ".pdf", dpi=DPI, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    return out_base + ".png", out_base + ".pdf"


def render_scene(scene, out_base, size_in=4.0, title=None, annotation=None, show_agents=True, show_annotation=True):
    """show_agents=False -> map-only render (no vehicle/pedestrian/cyclist boxes or trajectories),
    for fair comparison against renderers that never draw agents. show_annotation=False additionally
    suppresses the free-text `annotation` line (e.g. LCTGen's requested-vs-retrieved descriptor stamp)
    burned under the plot; defaults to True to keep existing callers' behavior unchanged."""
    fig, ax = plt.subplots(figsize=(size_in, size_in))
    draw_scene(ax, scene, show_agents=show_agents)
    ttl = title if title is not None else scene.get("prompt", scene.get("name", ""))
    if ttl:
        ax.set_title("\n".join(textwrap.wrap(ttl, 60)), fontsize=6.5, color=PALETTE["text"])
    ann = (annotation if annotation is not None else scene.get("annotation")) if show_annotation else None
    if ann:
        ax.text(0.5, -0.02, ann, transform=ax.transAxes, ha="center", va="top", fontsize=5.5,
                family="monospace", color=PALETTE["text"])
    return _save(fig, out_base)


def render_grid(rows, out_base, cell_in=3.2, col_labels=None, suptitle=None, label_width=34):
    """rows: [{"label": str, "cells": [scene|None,...], "annotations": [str|None,...] (optional)}]"""
    n_rows = len(rows); n_cols = max(len(r["cells"]) for r in rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(cell_in * n_cols + 1.6, cell_in * n_rows + 0.4), squeeze=False)
    for i, row in enumerate(rows):
        for j in range(n_cols):
            ax = axes[i][j]
            sc = row["cells"][j] if j < len(row["cells"]) else None
            if sc is None:
                ax.set_facecolor("#f7f7f7"); ax.set_xticks([]); ax.set_yticks([])
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=9, color="#999999", transform=ax.transAxes)
            else:
                draw_scene(ax, sc)
                ann = (row.get("annotations") or [None] * n_cols)[j] if j < len(row.get("annotations") or []) else sc.get("annotation")
                if ann:
                    ax.text(0.5, -0.03, ann, transform=ax.transAxes, ha="center", va="top", fontsize=5,
                            family="monospace", color=PALETTE["text"])
            if i == 0:
                lab = (col_labels[j] if col_labels and j < len(col_labels) else f"seed {j}")
                ax.set_title(lab, fontsize=8, color=PALETTE["text"])
        axes[i][0].set_ylabel("\n".join(textwrap.wrap(row["label"], label_width)), fontsize=6.5,
                              color=PALETTE["text"], rotation=0, ha="right", va="center", labelpad=8)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10, color=PALETTE["text"])
    fig.subplots_adjust(left=0.22, right=0.99, top=0.95, bottom=0.05, wspace=0.08, hspace=0.35)
    return _save(fig, out_base)


if __name__ == "__main__":
    import sys
    scene = json.load(open(sys.argv[1]))
    print(render_scene(scene, sys.argv[2]))

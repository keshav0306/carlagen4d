"""
visualizer.py
─────────────
Renders a SceneState to a matplotlib figure and returns a base-64 PNG
(suitable for passing to Claude vision) or saves it to disk.
"""

from __future__ import annotations

import base64
import io
import math
import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon as MplPolygon
from matplotlib.collections import PatchCollection

from scene_state import SceneState, PlacedAsset, _polygon_centroid


# ─────────────────────────────────────────────────────────────────────────────
# Colour helpers
# ─────────────────────────────────────────────────────────────────────────────

CATEGORY_BORDER = {
    "residential": "#1A3A6B",
    "commercial":  "#4B0082",
    "industrial":  "#3D2B00",
    "vegetation":  "#1A4A1A",
    "utility":     "#4A4A4A",
    "civic":       "#7A3B00",
}


def _hex_to_rgba(hex_color: str, alpha: float = 0.85) -> Tuple[float, ...]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16)/255, int(h[2:4], 16)/255, int(h[4:6], 16)/255
    return r, g, b, alpha


def _lighten(hex_color: str, factor: float = 0.4) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02X}{g:02X}{b:02X}"


# ─────────────────────────────────────────────────────────────────────────────
# Arrow helper (orientation indicator)
# ─────────────────────────────────────────────────────────────────────────────

def _orientation_arrow(ax, x, y, orientation_deg, length=3.0, color="white"):
    rad = math.radians(orientation_deg)
    dx = length * math.cos(rad)
    dy = length * math.sin(rad)
    ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                 arrowprops=dict(arrowstyle="-|>", color=color,
                                 lw=1.0, mutation_scale=8))


# ─────────────────────────────────────────────────────────────────────────────
# Main render function
# ─────────────────────────────────────────────────────────────────────────────

def render_scene(scene: SceneState,
                 title: str = "Subblock Plan",
                 show_grid: bool = True,
                 show_labels: bool = True,
                 show_orientations: bool = True,
                 show_coords: bool = True,
                 show_legend: bool = True,
                 dpi: int = 150,
                 figsize: Tuple[float, float] = (14, 12),
                 save_path: Optional[str] = None) -> str:
    """
    Render the scene to a matplotlib figure.

    Returns a base-64 encoded PNG string.
    If `save_path` is provided the figure is also saved to that path.
    """

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("#1C1C2E")
    ax.set_facecolor("#2A2A3E")

    minx, miny, maxx, maxy = scene.bbox
    pad_x = max((maxx - minx) * 0.08, 10)
    pad_y = max((maxy - miny) * 0.08, 10)
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)
    ax.set_aspect("equal")

    # ── Grid ──────────────────────────────────────────────────────────────
    if show_grid:
        grid_step = _nice_grid_step(max(maxx - minx, maxy - miny))
        xs = np.arange(math.floor((minx - pad_x) / grid_step) * grid_step,
                       maxx + pad_x + grid_step, grid_step)
        ys = np.arange(math.floor((miny - pad_y) / grid_step) * grid_step,
                       maxy + pad_y + grid_step, grid_step)
        for xg in xs:
            ax.axvline(xg, color="#3A3A5A", lw=0.4, zorder=0)
        for yg in ys:
            ax.axhline(yg, color="#3A3A5A", lw=0.4, zorder=0)

    # ── Boundary fill ─────────────────────────────────────────────────────
    bpoly = plt.Polygon(scene.boundary, closed=True,
                        facecolor="#252535", edgecolor="#00E5FF",
                        linewidth=2.5, zorder=1, alpha=0.95)
    ax.add_patch(bpoly)

    # ── Boundary vertices + labels ────────────────────────────────────────
    if show_coords:
        for i, (vx, vy) in enumerate(scene.boundary):
            ax.plot(vx, vy, "o", color="#00E5FF", markersize=5, zorder=6)
            ax.text(vx, vy + (pad_y * 0.18), f"V{i}\n({vx:.0f},{vy:.0f})",
                    color="#00E5FF", fontsize=6, ha="center", va="bottom",
                    zorder=7,
                    path_effects=[pe.withStroke(linewidth=1.5, foreground="#1C1C2E")])

    # ── Assets ────────────────────────────────────────────────────────────
    legend_handles: Dict[str, mpatches.Patch] = {}

    for asset in scene.assets.values():
        corners = asset.corners()
        fill_color = _hex_to_rgba(asset.color, alpha=0.88)
        edge_color = CATEGORY_BORDER.get(asset.category, "#555555")

        patch = plt.Polygon(corners, closed=True,
                             facecolor=fill_color,
                             edgecolor=edge_color,
                             linewidth=1.2, zorder=3)
        ax.add_patch(patch)

        # Orientation arrow
        if show_orientations and asset.asset_type not in ("vegetation",):
            arrow_len = min(asset.width, asset.length) * 0.35
            _orientation_arrow(ax, asset.x, asset.y,
                                asset.orientation, arrow_len, color="white")

        # Label
        if show_labels:
            short = _short_label(asset)
            ax.text(asset.x, asset.y, short,
                    color="white", fontsize=5.5, ha="center", va="center",
                    zorder=5, fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=1.5,
                                                foreground=edge_color)])

        # Legend entry
        lk = asset.asset_type
        if lk not in legend_handles:
            legend_handles[lk] = mpatches.Patch(
                facecolor=asset.color, edgecolor=edge_color,
                label=asset.asset_type.replace("_", " ").title())

    # ── Legend ────────────────────────────────────────────────────────────
    if show_legend and legend_handles:
        leg = ax.legend(handles=list(legend_handles.values()),
                        loc="upper right", fontsize=7,
                        framealpha=0.7, facecolor="#1C1C2E",
                        edgecolor="#00E5FF", labelcolor="white",
                        markerscale=1.2)

    # ── Summary text ──────────────────────────────────────────────────────
    summary = scene.summary()
    info_lines = [
        f"Assets: {summary['num_assets']}",
        f"Coverage: {summary['coverage_ratio']*100:.1f}%",
        f"Peripheral density: {summary['peripheral_density']*100:.1f}%",
        f"Area: {summary['area_m2']:.0f} m²",
    ]
    for k, v in summary["asset_type_counts"].items():
        info_lines.append(f"  {k}: {v}")
    info_text = "\n".join(info_lines)
    ax.text(minx - pad_x + 1, maxy + pad_y - 1, info_text,
            color="#CCCCFF", fontsize=6.5, va="top", ha="left",
            family="monospace", zorder=8,
            path_effects=[pe.withStroke(linewidth=1.5, foreground="#1C1C2E")])

    # ── Compass rose ──────────────────────────────────────────────────────
    _draw_compass(ax, minx - pad_x * 0.6, miny - pad_y * 0.6, size=pad_x * 0.4)

    # ── Scale bar ─────────────────────────────────────────────────────────
    _draw_scale_bar(ax, minx - pad_x + 1, miny - pad_y + 1,
                    grid_step if show_grid else 20)

    # ── Titles and axis labels ─────────────────────────────────────────────
    ax.set_title(title, color="white", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("X (metres)", color="#AAAACC", fontsize=8)
    ax.set_ylabel("Y (metres)", color="#AAAACC", fontsize=8)
    ax.tick_params(colors="#AAAACC", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#3A3A5A")

    plt.tight_layout()

    # ── Encode / save ─────────────────────────────────────────────────────
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor=fig.get_facecolor())
    fig.savefig("debug_render.png", format="png", bbox_inches="tight",
                facecolor=fig.get_facecolor(), dpi=dpi)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".",
                    exist_ok=True)
        fig.savefig(save_path, format="png", bbox_inches="tight",
                    facecolor=fig.get_facecolor(), dpi=dpi)

    plt.close(fig)
    return b64


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _nice_grid_step(span: float) -> float:
    raw = span / 10
    magnitude = 10 ** math.floor(math.log10(raw))
    for step in (1, 2, 5, 10):
        if step * magnitude >= raw:
            return step * magnitude
    return magnitude * 10


def _short_label(asset: PlacedAsset) -> str:
    label = asset.label or asset.asset_id
    words = label.split()
    if len(words) == 1:
        return label[:8]
    # abbreviate multi-word
    return "".join(w[0].upper() for w in words[:4])


def _draw_compass(ax, cx, cy, size=5):
    """Draw a simple N/S/E/W compass at (cx, cy)."""
    for dx, dy, lbl in [(0, size, "N"), (0, -size, "S"),
                         (size, 0, "E"), (-size, 0, "W")]:
        ax.annotate("", xy=(cx + dx, cy + dy), xytext=(cx, cy),
                     arrowprops=dict(arrowstyle="-|>", color="#00E5FF",
                                     lw=1.0, mutation_scale=6))
        ax.text(cx + dx * 1.4, cy + dy * 1.4, lbl,
                color="#00E5FF", fontsize=6, ha="center", va="center")


def _draw_scale_bar(ax, x, y, length=20):
    ax.plot([x, x + length], [y, y], color="#AAAACC", lw=2, zorder=8)
    ax.plot([x, x], [y - 1, y + 1], color="#AAAACC", lw=1.5, zorder=8)
    ax.plot([x + length, x + length], [y - 1, y + 1], color="#AAAACC", lw=1.5, zorder=8)
    ax.text(x + length / 2, y + 1.5, f"{length:.0f} m",
            color="#AAAACC", fontsize=6, ha="center", va="bottom", zorder=8)


# ─────────────────────────────────────────────────────────────────────────────
# Comparison render (before / after)
# ─────────────────────────────────────────────────────────────────────────────

def render_comparison(scene_before: SceneState,
                      scene_after: SceneState,
                      title_before: str = "Before",
                      title_after: str = "After",
                      save_path: Optional[str] = None,
                      dpi: int = 120) -> str:
    """Render two scenes side by side. Returns base-64 PNG."""
    b64_before = render_scene(scene_before, title=title_before, dpi=dpi,
                               figsize=(10, 8))
    b64_after  = render_scene(scene_after,  title=title_after,  dpi=dpi,
                               figsize=(10, 8))

    def decode(b64):
        import PIL.Image
        return PIL.Image.open(io.BytesIO(base64.b64decode(b64)))

    try:
        img_b = decode(b64_before)
        img_a = decode(b64_after)
        w = img_b.width + img_a.width
        h = max(img_b.height, img_a.height)
        combined = __import__("PIL").Image.new("RGB", (w, h))
        combined.paste(img_b, (0, 0))
        combined.paste(img_a, (img_b.width, 0))
        buf = io.BytesIO()
        combined.save(buf, format="PNG")
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode()
        if save_path:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".",
                        exist_ok=True)
            combined.save(save_path)
        return b64
    except ImportError:
        # Pillow not available – return the after image
        return b64_after
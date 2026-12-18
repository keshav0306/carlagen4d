from __future__ import annotations

import base64
import concurrent.futures
import inspect
import io
import json
import math
import os
import textwrap
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

import carla
import sys
sys.path.append("carla_manager")
from carla_manager import CARLAManager, CARLAConfig
from agents.navigation.global_route_planner import GlobalRoutePlanner

# ─────────────────────────────────────────────────────────────────────────────
# Graph Snapshot Renderer
# ─────────────────────────────────────────────────────────────────────────────
 
def render_graph_snapshot(grp, center_road_id: int, center_lane_id: int,
                           radius_m: float = 80.0) -> str:
    """
    Render a top-down BEV of the road graph centred on (center_road_id, center_lane_id).
 
    Features
    --------
    - Lane centre-lines drawn from actual topology waypoints (curves, not just
      entry→exit straight lines).
    - Sidewalk / shoulder lanes queried via get_left_lane() / get_right_lane()
      and rendered in a distinct tan colour with (r, l) annotations.
    - Dashed lane-marking lines drawn mid-way between adjacent driving lanes.
    - Per-road colour coding (tab20 palette) so parallel lanes share a hue.
    - Direction arrows at the midpoint of every segment.
    - (r, l) labels clipped to the visible bounding box — never float outside.
    - Query node highlighted with entry (red circle) and exit (orange triangle).
    - Y axis is NOT flipped — raw CARLA coordinates used directly.
 
    Returns a base64-encoded PNG string.
    """
    import carla as _carla
 
    # ── centre of view ────────────────────────────────────────────────────────
    key = f"({center_road_id}, {center_lane_id})"
    node = grp.compressed_graph.get(key)
    if node is None:
        node = next(iter(grp.compressed_graph.values()))
 
    # Use the actual entry waypoint for a precise centre
    try:
        sec0 = next(iter(grp._road_id_to_edge[center_road_id]))
        n1, _ = grp._road_id_to_edge[center_road_id][sec0][center_lane_id]
        edge0 = grp._graph.edges[n1, list(grp._graph.successors(n1))[0]]
        ew = edge0["entry_waypoint"]
        cx, cy = ew.transform.location.x, ew.transform.location.y
    except (KeyError, IndexError, StopIteration):
        cx, cy = node["entry"][0], node["entry"][1]
 
    xmin, xmax = cx - radius_m, cx + radius_m
    ymin, ymax = cy - radius_m, cy + radius_m
 
    def _in_view(x, y, pad=0.0):
        return (xmin - pad) <= x <= (xmax + pad) and (ymin - pad) <= y <= (ymax + pad)
 
    # ── figure setup ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 10), facecolor="#1a1a2e")
    ax.set_facecolor("#1a1a2e")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.tick_params(colors="#888888", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444444")
 
    cmap = plt.cm.get_cmap("tab20", 20)
    road_color_map: Dict[int, Any] = {}
    color_idx = 0
 
    # ── helpers ───────────────────────────────────────────────────────────────
 
    def _road_color(r_id):
        nonlocal color_idx
        if r_id not in road_color_map:
            road_color_map[r_id] = cmap(color_idx % 20)
            color_idx += 1
        return road_color_map[r_id]
 
    def _waypoints_for_segment(seg_dict) -> List:
        """Return full list: entry + path + exit for one topology segment."""
        return ([seg_dict["entry"]]
                + seg_dict["path"]
                + [seg_dict["exit"]])
 
    def _plot_lane(wps, color, lw, alpha, ls="-", zorder=2):
        """Plot a lane given a list of carla.Waypoint objects."""
        if len(wps) < 2:
            return
        xs = [w.transform.location.x for w in wps]
        ys = [w.transform.location.y for w in wps]
        # Only plot segments that have at least one point inside the view
        if not any(_in_view(x, y, pad=radius_m * 0.1) for x, y in zip(xs, ys)):
            return
        ax.plot(xs, ys, color=color, linewidth=lw, alpha=alpha,
                linestyle=ls, solid_capstyle="round", zorder=zorder)
 
    def _arrow_at_midpoint(wps, color, zorder=4):
        """Draw a direction arrow at the midpoint of a waypoint list."""
        if len(wps) < 2:
            return
        mid = len(wps) // 2
        i0 = max(0, mid - 1)
        i1 = min(len(wps) - 1, mid + 1)
        x0 = wps[i0].transform.location.x
        y0 = wps[i0].transform.location.y
        x1 = wps[i1].transform.location.x
        y1 = wps[i1].transform.location.y
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        axmin, axmax = ax.get_xlim()
        aymin, aymax = ax.get_ylim()
        if not (axmin <= mx <= axmax and aymin <= my <= aymax):
            return
        dx, dy = x1 - x0, y1 - y0
        norm = math.hypot(dx, dy) + 1e-9
        ax.annotate(
            "", xy=(mx + dx / norm * 2.5, my + dy / norm * 2.5),
            xytext=(mx, my),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.1),
            zorder=zorder, annotation_clip=True,
        )
 
    def _label_segment(wps, r_id, l_id, labeled_set, color="white",
                        fontsize=5.5, fc="#00000099"):
        """Place a r{id}|l{id} label at the midpoint, only if strictly inside axes."""
        if not wps:
            return
        mid_wp = wps[len(wps) // 2]
        lx = mid_wp.transform.location.x
        ly = mid_wp.transform.location.y
        # Read the live axes limits so the check matches the rendered plot area exactly
        axmin, axmax = ax.get_xlim()
        aymin, aymax = ax.get_ylim()
        margin = radius_m * 0.04
        if not (axmin + margin <= lx <= axmax - margin and
                aymin + margin <= ly <= aymax - margin):
            return
        label = f"r{r_id}|l{l_id}"
        if label in labeled_set:
            return
        labeled_set.add(label)
        ax.text(lx, ly, label, fontsize=fontsize, color=color,
                ha="center", va="center", zorder=7, clip_on=True,
                bbox=dict(boxstyle="round,pad=0.15", fc=fc, ec="none",
                          clip_on=True))
 
    # ── collect sidewalk waypoints from adjacent lanes ────────────────────────
    # (road_id, section_id, lane_id, chain) stored for later rendering + labelling
    sidewalk_segments: List[Tuple] = []   # (r_id, l_id, chain_list)
    seen_sidewalk: set = set()
 
    def _collect_sidewalk(wp):
        """Walk left/right from wp collecting non-driving lane chains."""
        for get_fn in (lambda w: w.get_left_lane(), lambda w: w.get_right_lane()):
            nbr = get_fn(wp)
            if nbr is None:
                continue
            if nbr.lane_type not in (_carla.LaneType.Sidewalk,
                                     _carla.LaneType.Shoulder,
                                     _carla.LaneType.Parking):
                continue
            sid = (nbr.road_id, nbr.section_id, nbr.lane_id)
            if sid in seen_sidewalk:
                continue
            seen_sidewalk.add(sid)
            # Walk forward along the sidewalk to build a mini-path
            chain = [nbr]
            cur = nbr
            for _ in range(80):
                nexts = cur.next(2.0)
                if not nexts:
                    break
                nxt = nexts[0]
                if (nxt.road_id != nbr.road_id or
                        nxt.section_id != nbr.section_id or
                        nxt.lane_id != nbr.lane_id):
                    break
                chain.append(nxt)
                cur = nxt
            if len(chain) >= 2:
                sidewalk_segments.append((nbr.road_id, nbr.lane_id, chain))
 
    # ── lane-marking helpers ──────────────────────────────────────────────────
    def _marking_between(wps_a, wps_b, color="#ffff88", lw=0.6, alpha=0.55):
        """Dashed lane marking interpolated between two adjacent lane paths."""
        n = min(len(wps_a), len(wps_b))
        if n < 2:
            return
        xs, ys = [], []
        for i in range(n):
            xa = wps_a[i].transform.location.x
            ya = wps_a[i].transform.location.y
            xb = wps_b[i].transform.location.x
            yb = wps_b[i].transform.location.y
            xs.append((xa + xb) / 2)
            ys.append((ya + yb) / 2)
        if not any(_in_view(x, y) for x, y in zip(xs, ys)):
            return
        ax.plot(xs, ys, color=color, linewidth=lw, alpha=alpha,
                linestyle="--", dashes=(4, 3), zorder=3)
 
    # ── main rendering pass ───────────────────────────────────────────────────
    labeled: set = set()
 
    # Group segments by road_id so we can draw markings between adjacent lanes
    road_segments: Dict[int, List] = {}   # road_id -> list of (wps, lane_id)
 
    for seg in grp._topology:
        entry_wp = seg["entry"]
        r_id = entry_wp.road_id
        l_id = entry_wp.lane_id
 
        wps = _waypoints_for_segment(seg)
 
        # Coarse visibility test — skip if both entry & exit are outside view
        ex = entry_wp.transform.location.x
        ey = entry_wp.transform.location.y
        if not _in_view(ex, ey, pad=radius_m * 0.3):
            xw = seg["exit"].transform.location.x
            yw = seg["exit"].transform.location.y
            if not _in_view(xw, yw, pad=radius_m * 0.3):
                continue
 
        color = _road_color(r_id)
        is_junc = entry_wp.is_junction
        lw = 2.2 if is_junc else 1.6
 
        # Draw centre-line
        _plot_lane(wps, color, lw, alpha=0.9, zorder=2)
        _arrow_at_midpoint(wps, color, zorder=4)
        _label_segment(wps, r_id, l_id, labeled)
 
        # Collect sidewalk neighbours from entry wp
        _collect_sidewalk(entry_wp)
 
        # Accumulate for marking pass
        road_segments.setdefault(r_id, []).append((wps, l_id))
 
    # ── lane markings between adjacent driving lanes ──────────────────────────
    for r_id, lane_list in road_segments.items():
        if len(lane_list) < 2:
            continue
        lane_list_sorted = sorted(lane_list, key=lambda x: x[1])
        for i in range(len(lane_list_sorted) - 1):
            wps_a, la = lane_list_sorted[i]
            wps_b, lb = lane_list_sorted[i + 1]
            marking_color = "#ffff88" if (la * lb > 0) else "#ffffff"
            _marking_between(wps_a, wps_b, color=marking_color)
 
    # ── sidewalk / shoulder rendering + labels ────────────────────────────────
    SIDEWALK_COLOR = "#c8a96e"   # tan/pavement colour
    sidewalk_labeled: set = set()
    for sw_r_id, sw_l_id, chain in sidewalk_segments:
        _plot_lane(chain, SIDEWALK_COLOR, lw=2.8, alpha=0.55, ls="-", zorder=1)
        _label_segment(chain, sw_r_id, sw_l_id, sidewalk_labeled,
                       color="#1a1a2e", fontsize=5.0, fc="#c8a96ecc")
 
    # ── query-node highlight ──────────────────────────────────────────────────
    try:
        sec_ids = list(grp._road_id_to_edge[center_road_id].keys())
        for sec_id in sec_ids:
            if center_lane_id in grp._road_id_to_edge[center_road_id][sec_id]:
                n1, n2 = grp._road_id_to_edge[center_road_id][sec_id][center_lane_id]
                q_edge = grp._graph.edges[n1, n2]
                q_entry = q_edge["entry_waypoint"]
                q_exit  = q_edge["exit_waypoint"]
                ax.scatter([q_entry.transform.location.x],
                           [q_entry.transform.location.y],
                           s=160, color="#ff4757", zorder=8,
                           label="query entry", edgecolors="white", linewidths=0.8)
                ax.scatter([q_exit.transform.location.x],
                           [q_exit.transform.location.y],
                           s=100, color="#ffa502", zorder=8,
                           marker="^", label="query exit",
                           edgecolors="white", linewidths=0.8)
                break
    except (KeyError, Exception):
        pass
 
    # ── legend ────────────────────────────────────────────────────────────────
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], color="#4a9eff",    lw=1.6, label="Driving lane"),
        Line2D([0], [0], color=SIDEWALK_COLOR, lw=2.5, label="Sidewalk / shoulder"),
        Line2D([0], [0], color="#ffff88",    lw=0.8,
               linestyle="--", label="Lane marking (same dir)"),
        Line2D([0], [0], color="#ffffff",    lw=0.8,
               linestyle="--", label="Lane marking (opp dir)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ff4757",
               markersize=7, linewidth=0, label="Query entry"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#ffa502",
               markersize=7, linewidth=0, label="Query exit"),
    ]
    ax.legend(handles=legend_elems, loc="upper left", fontsize=6,
              facecolor="#1a1a2e", edgecolor="#444444", labelcolor="white",
              framealpha=0.85)
 
    ax.set_title(
        f"Graph snapshot   road_id={center_road_id}   lane_id={center_lane_id}",
        color="white", fontsize=10, pad=8,
    )
    ax.set_xlabel("x (m)", color="#888888", fontsize=7)
    ax.set_ylabel("y (m)", color="#888888", fontsize=7)
 
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    fig.savefig("debug_graph_snapshot.png", format="png", dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.standard_b64encode(buf.read()).decode()
 
 
# ─────────────────────────────────────────────────────────────────────────────
# BEV Renderers
# ─────────────────────────────────────────────────────────────────────────────
 
# Marker style per asset type: (matplotlib marker, face-colour, edge-colour, size)
_ASSET_STYLE: Dict[str, Tuple] = {
    "vehicle":     ("o",  "#3498db", "#2980b9", 120),
    "ambulance":   ("D",  "#e74c3c", "#c0392b", 130),
    "police":      ("D",  "#2ecc71", "#27ae60", 130),
    "firetruck":   ("D",  "#e67e22", "#d35400", 130),
    "two_wheeler": ("^",  "#9b59b6", "#8e44ad", 110),
    "pedestrian":  ("P",  "#f1c40f", "#f39c12", 100),
}
_EGO_STYLE = ("*", "#ff4757", "#c0392b", 260)
 
# Road-option colour for trajectory colouring
_RO_COLOR: Dict[int, str] = {
    -1: "#888888",  # VOID
     1: "#e74c3c",  # LEFT
     2: "#3498db",  # RIGHT
     3: "#2ecc71",  # STRAIGHT
     4: "#ffffff",  # LANEFOLLOW
     5: "#f39c12",  # CHANGELANELEFT
     6: "#9b59b6",  # CHANGELANERIGHT
}
 
 
def _draw_road_background(ax, grp, cx: float, cy: float, radius_m: float) -> None:
    """
    Draw road topology behind actor markers / trajectory lines.
 
    Uses actual topology waypoints (curves).  Sidewalks rendered in tan with
    (r, l) annotations.  Dashed lane markings between adjacent lanes.
    All labels are strictly clipped against the AXES limits so nothing
    overflows the plot box.  Raw CARLA Y coordinates (no flip).
    """
    import carla as _carla
 
    # Use a slightly enlarged window for deciding which *segments* to draw
    # (so lanes that enter from the edge are still rendered), but labels
    # are clipped against the tighter axes limits set by the caller.
    draw_pad = radius_m * 0.15
    dxmin = cx - radius_m - draw_pad
    dxmax = cx + radius_m + draw_pad
    dymin = cy - radius_m - draw_pad
    dymax = cy + radius_m + draw_pad
 
    def _seg_visible(x, y):
        """True if a point is inside the padded draw window."""
        return dxmin <= x <= dxmax and dymin <= y <= dymax
 
    def _label_visible(x, y):
        """True if a point is strictly inside the axes plot area."""
        (axmin, axmax) = ax.get_xlim()
        (aymin, aymax) = ax.get_ylim()
        # Shrink by a small margin so the label bbox doesn't bleed over the spine
        margin = radius_m * 0.04
        return (axmin + margin <= x <= axmax - margin and
                aymin + margin <= y <= aymax - margin)
 
    cmap = plt.cm.get_cmap("tab20", 20)
    road_color_map: Dict[int, Any] = {}
    color_idx = 0
 
    def _road_color(r_id):
        nonlocal color_idx
        if r_id not in road_color_map:
            road_color_map[r_id] = cmap(color_idx % 20)
            color_idx += 1
        return road_color_map[r_id]
 
    def _plot_wps(wps, color, lw, alpha, ls="-", zorder=1):
        if len(wps) < 2:
            return
        xs = [w.transform.location.x for w in wps]
        ys = [w.transform.location.y for w in wps]
        if not any(_seg_visible(x, y) for x, y in zip(xs, ys)):
            return
        ax.plot(xs, ys, color=color, linewidth=lw, alpha=alpha,
                linestyle=ls, solid_capstyle="round", zorder=zorder,
                clip_on=True)
 
    def _label_wps(wps, r_id, l_id, labeled_set,
                   color="white", fontsize=5.0, fc="#00000099"):
        if not wps:
            return
        mid = wps[len(wps) // 2]
        lx = mid.transform.location.x
        ly = mid.transform.location.y
        # Hard clip: midpoint must be inside axes area with margin
        if not _label_visible(lx, ly):
            return
        key = f"r{r_id}|l{l_id}"
        if key in labeled_set:
            return
        labeled_set.add(key)
        ax.text(lx, ly, key, fontsize=fontsize, color=color,
                ha="center", va="center", zorder=3, clip_on=True,
                bbox=dict(boxstyle="round,pad=0.1", fc=fc, ec="none",
                          clip_on=True))
 
    def _marking_between(wps_a, wps_b, color, lw=0.5, alpha=0.5):
        n = min(len(wps_a), len(wps_b))
        if n < 2:
            return
        xs = [(wps_a[i].transform.location.x + wps_b[i].transform.location.x) / 2
              for i in range(n)]
        ys = [(wps_a[i].transform.location.y + wps_b[i].transform.location.y) / 2
              for i in range(n)]
        if not any(_seg_visible(x, y) for x, y in zip(xs, ys)):
            return
        ax.plot(xs, ys, color=color, linewidth=lw, alpha=alpha,
                linestyle="--", dashes=(4, 3), zorder=2, clip_on=True)
 
    labeled: set = set()
    sidewalk_labeled: set = set()
    road_segs: Dict[int, List] = {}
    seen_sw: set = set()
    sidewalk_chains: List[Tuple] = []
 
    def _collect_sidewalk(wp):
        for get_fn in (lambda w: w.get_left_lane(),
                       lambda w: w.get_right_lane()):
            nbr = get_fn(wp)
            if nbr is None:
                continue
            if nbr.lane_type not in (_carla.LaneType.Sidewalk,
                                     _carla.LaneType.Shoulder,
                                     _carla.LaneType.Parking):
                continue
            sid = (nbr.road_id, nbr.section_id, nbr.lane_id)
            if sid in seen_sw:
                continue
            seen_sw.add(sid)
            chain, cur = [nbr], nbr
            for _ in range(80):
                nexts = cur.next(2.0)
                if not nexts:
                    break
                nxt = nexts[0]
                if (nxt.road_id != nbr.road_id or
                        nxt.section_id != nbr.section_id or
                        nxt.lane_id != nbr.lane_id):
                    break
                chain.append(nxt)
                cur = nxt
            if len(chain) >= 2:
                sidewalk_chains.append((nbr.road_id, nbr.lane_id, chain))
 
    for seg in grp._topology:
        entry_wp = seg["entry"]
        r_id, l_id = entry_wp.road_id, entry_wp.lane_id
        ex = entry_wp.transform.location.x
        ey = entry_wp.transform.location.y
        xw = seg["exit"].transform.location.x
        yw = seg["exit"].transform.location.y
        if not _seg_visible(ex, ey) and not _seg_visible(xw, yw):
            continue
 
        wps = [entry_wp] + seg["path"] + [seg["exit"]]
        color = _road_color(r_id)
        lw = 2.0 if entry_wp.is_junction else 1.3
        _plot_wps(wps, color, lw, alpha=0.5, zorder=1)
        _label_wps(wps, r_id, l_id, labeled,
                   color="#cccccc", fontsize=5.0, fc="#00000077")
        _collect_sidewalk(entry_wp)
        road_segs.setdefault(r_id, []).append((wps, l_id))
 
    # Lane markings between adjacent driving lanes
    for r_id, lane_list in road_segs.items():
        if len(lane_list) < 2:
            continue
        for (wps_a, la), (wps_b, lb) in zip(
                sorted(lane_list, key=lambda x: x[1]),
                sorted(lane_list, key=lambda x: x[1])[1:]):
            mc = "#ffff6688" if (la * lb > 0) else "#ffffff66"
            _marking_between(wps_a, wps_b, color=mc)
 
    # Sidewalks + labels
    SW_COLOR = "#c8a96e"
    for sw_r, sw_l, chain in sidewalk_chains:
        _plot_wps(chain, SW_COLOR, lw=2.5, alpha=0.45, zorder=1)
        _label_wps(chain, sw_r, sw_l, sidewalk_labeled,
                   color="#1a1a2e", fontsize=4.5, fc="#c8a96ecc")
 
 
def render_placement_bev(grp, plan: List[Dict], radius_m: float = 100.0) -> str:
    """
    Render a Bird's-Eye View showing all placed assets on the road graph.
 
    Road background is drawn from actual topology waypoints (curves), with
    sidewalk annotations and lane markings.  Raw CARLA Y coordinates used.
    Each actor is plotted at its interpolated waypoint_index position.
    Ego vehicle shown as a large red star; distance lines connect ego to all
    other actors.
 
    Returns a base64-encoded PNG string.
    """
    if not plan:
        return ""
 
    ego = next((a for a in plan if a.get("is_ego")), plan[0])
 
    def _get_xy(actor: Dict) -> Tuple[float, float]:
        """Interpolate actor position along its lane using waypoint_index."""
        road_id = actor["road_id"]
        lane_id = actor["lane_id"]
        wp_idx  = actor.get("waypoint_index", 0)
        # Walk the actual topology waypoints for a precise position
        try:
            sec_ids = list(grp._road_id_to_edge[road_id].keys())
            for sec_id in sec_ids:
                if lane_id in grp._road_id_to_edge[road_id][sec_id]:
                    n1, n2 = grp._road_id_to_edge[road_id][sec_id][lane_id]
                    edge = grp._graph.edges[n1, n2]
                    wps = ([edge["entry_waypoint"]]
                           + edge["path"]
                           + [edge["exit_waypoint"]])
                    idx = min(wp_idx, len(wps) - 1)
                    loc = wps[idx].transform.location
                    return loc.x, loc.y
        except (KeyError, IndexError):
            pass
        # Fallback: linear interpolation on compressed graph
        key = f"({road_id}, {lane_id})"
        node = grp.compressed_graph.get(key)
        if node:
            entry = np.array(node["entry"][:2])
            exit_ = np.array(node["exit"][:2])
            n_wp  = max(node.get("num_waypoints", 1), 1)
            t = min(wp_idx / n_wp, 1.0)
            pos = entry + t * (exit_ - entry)
            return float(pos[0]), float(pos[1])
        return 0.0, 0.0
 
    ecx, ecy = _get_xy(ego)
 
    fig, ax = plt.subplots(figsize=(10, 10), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.set_xlim(ecx - radius_m, ecx + radius_m)
    ax.set_ylim(ecy - radius_m, ecy + radius_m)
    ax.set_aspect("equal")
    ax.tick_params(colors="#666666", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
 
    _draw_road_background(ax, grp, ecx, ecy, radius_m)
 
    legend_handles = []
 
    for idx, actor in enumerate(plan):
        x, y = _get_xy(actor)
        atype  = actor.get("type", "vehicle")
        is_ego = actor.get("is_ego", False)
 
        if is_ego:
            mk, fc, ec, sz = _EGO_STYLE
            label = (f"[EGO] {atype}  r{actor['road_id']}|l{actor['lane_id']}"
                     f"  wp{actor.get('waypoint_index', 0)}")
        else:
            mk, fc, ec, sz = _ASSET_STYLE.get(atype, ("o", "#aaaaaa", "#888888", 100))
            label = (f"[{idx}] {atype}  r{actor['road_id']}|l{actor['lane_id']}"
                     f"  wp{actor.get('waypoint_index', 0)}")
 
        ax.scatter(x, y, marker=mk, s=sz, c=fc,
                   edgecolors=ec, linewidths=1.5, zorder=5, clip_on=True)
        ax.annotate("", xy=(x + 3, y), xytext=(x, y),
                    annotation_clip=True,
                    arrowprops=dict(arrowstyle="->", color=ec, lw=1.2), zorder=6)
        ax.text(x + 2.5, y + 2.5, f"{idx}{'★' if is_ego else ''}",
                fontsize=7, color="white", fontweight="bold", zorder=7,
                clip_on=True,
                bbox=dict(boxstyle="round,pad=0.2", fc="#00000099", ec="none",
                          clip_on=True))
        legend_handles.append(mpatches.Patch(color=fc, label=label))
 
    # Ego→actor distance lines
    for actor in plan:
        if actor.get("is_ego"):
            continue
        ax2, ay2 = _get_xy(actor)
        dist = math.hypot(ax2 - ecx, ay2 - ecy)
        ax.plot([ecx, ax2], [ecy, ay2], color="#ffffff22",
                linewidth=0.8, linestyle="--", zorder=3)
        mx, my = (ecx + ax2) / 2, (ecy + ay2) / 2
        ax.text(mx, my, f"{dist:.1f}m", fontsize=5.5, color="#aaaaaa",
                ha="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.1", fc="#00000066", ec="none",
                          clip_on=True))
 
    ax.legend(handles=legend_handles, loc="upper left",
              fontsize=6.5, facecolor="#1a1a2e", edgecolor="#444444",
              labelcolor="white", framealpha=0.85)
    ax.set_title("Asset Placement BEV  —  verify spatial relationships",
                 color="white", fontsize=10, pad=8)
    ax.set_xlabel("x (m)", color="#666666", fontsize=7)
    ax.set_ylabel("y (m)", color="#666666", fontsize=7)
 
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    fig.savefig("debug_placement_bev.png", format="png", dpi=115, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.standard_b64encode(buf.read()).decode()
 
 
def render_trajectory_bev(grp, ctx: "TrajectoryContext",
                           trajectory: List[Tuple],
                           asset_type: str = "vehicle",
                           asset_label: str = "", output_dir=None) -> str:
    """
    Render a Bird's-Eye View of a single actor's trajectory overlaid on the
    road graph.
 
    Road background uses actual topology waypoints (curves), sidewalk
    annotations, and lane markings.  Raw CARLA Y coordinates used (no flip).
    Trajectory is a green→red gradient polyline; RoadOption transitions are
    annotated; a colourbar shows temporal progress.
 
    Returns a base64-encoded PNG string.
    """
    if not trajectory:
        return ""
 
    xs  = [wp.transform.location.x for wp, _ in trajectory]
    ys  = [wp.transform.location.y for wp, _ in trajectory]
    ros = [int(ro) for _, ro in trajectory]
 
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    span     = max(max(xs) - min(xs), max(ys) - min(ys), 20.0)
    radius_m = span * 0.75 + 30.0
 
    fig, ax = plt.subplots(figsize=(10, 10), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")
    ax.set_xlim(cx - radius_m, cx + radius_m)
    ax.set_ylim(cy - radius_m, cy + radius_m)
    ax.set_aspect("equal")
    ax.tick_params(colors="#666666", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
 
    _draw_road_background(ax, grp, cx, cy, radius_m)
 
    # ── Trajectory gradient polyline ──────────────────────────────────────
    n = len(xs)
    cmap_traj = plt.cm.get_cmap("RdYlGn")
    for i in range(n - 1):
        t = i / max(n - 2, 1)
        ax.plot([xs[i], xs[i + 1]], [ys[i], ys[i + 1]],
                color=cmap_traj(t), linewidth=2.2,
                solid_capstyle="round", zorder=4)
 
    # ── Waypoint dots coloured by RoadOption ──────────────────────────────
    for x, y, ro in zip(xs, ys, ros):
        sz = 35 if ro in (1, 2, 5, 6) else 12
        ax.scatter(x, y, s=sz, c=_RO_COLOR.get(ro, "#ffffff"),
                   zorder=5, alpha=0.85)
 
    # ── RoadOption transition annotations ─────────────────────────────────
    ro_names = {-1: "VOID", 1: "LEFT", 2: "RIGHT", 3: "STRAIGHT",
                4: "FOLLOW", 5: "CHG←", 6: "CHG→"}
    prev_ro, annotated = ros[0] if ros else 4, set()
    for x, y, ro in zip(xs, ys, ros):
        if ro != prev_ro and ro not in annotated and ro != 4:
            ax.annotate(ro_names.get(ro, str(ro)),
                        xy=(x, y), xytext=(x + 3, y + 3),
                        fontsize=6.5, color=_RO_COLOR.get(ro, "#ffffff"),
                        fontweight="bold", zorder=8,
                        annotation_clip=True,
                        arrowprops=dict(arrowstyle="-", color="#ffffff44", lw=0.6),
                        bbox=dict(boxstyle="round,pad=0.2", fc="#00000099",
                                  ec="none", clip_on=True))
            annotated.add(ro)
        prev_ro = ro
 
    # ── Direction arrows every ~N waypoints ───────────────────────────────
    step = max(1, n // 12)
    for i in range(0, n - 1, step):
        dx, dy = xs[i + 1] - xs[i], ys[i + 1] - ys[i]
        norm = math.hypot(dx, dy) + 1e-9
        ax.annotate("",
                    xy=(xs[i] + dx / norm * 2.5, ys[i] + dy / norm * 2.5),
                    xytext=(xs[i], ys[i]),
                    annotation_clip=True,
                    arrowprops=dict(arrowstyle="->", color="#ffffffaa", lw=1.0),
                    zorder=6)
 
    # ── Waypoint index labels ─────────────────────────────────────────────
    label_indices = {0, n - 1} | set(range(0, n, max(1, n // 8)))
    for i in label_indices:
        ax.text(xs[i] + 1.5, ys[i] + 1.5, str(i),
                fontsize=5.5, color="#dddddd", zorder=9, clip_on=True,
                bbox=dict(boxstyle="round,pad=0.1", fc="#00000077", ec="none",
                          clip_on=True))
 
    # ── Spawn marker ──────────────────────────────────────────────────────
    mk, fc, ec, sz = _ASSET_STYLE.get(asset_type, ("o", "#3498db", "#2980b9", 120))
    ax.scatter(xs[0], ys[0], marker=mk, s=sz + 60, c=fc,
               edgecolors="white", linewidths=1.8, zorder=10,
               label=f"Spawn ({asset_type})")
 
    # ── Ego marker ────────────────────────────────────────────────────────
    ex = ctx.ego_waypoint.transform.location.x
    ey = ctx.ego_waypoint.transform.location.y
    ax.scatter(ex, ey, marker="*", s=280, c="#ff4757",
               edgecolors="white", linewidths=1.5, zorder=10, label="Ego")
 
    # ── Legend ────────────────────────────────────────────────────────────
    ro_patches = [mpatches.Patch(color=c, label=ro_names.get(k, str(k)))
                  for k, c in _RO_COLOR.items() if k != 4]
    ro_patches += [
        mpatches.Patch(color=fc,       label=f"Spawn ({asset_type})"),
        mpatches.Patch(color="#ff4757", label="Ego"),
    ]
    ax.legend(handles=ro_patches, loc="upper left",
              fontsize=6, facecolor="#1a1a2e", edgecolor="#444444",
              labelcolor="white", framealpha=0.85, ncol=2)
 
    # ── Colourbar ─────────────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=cmap_traj,
                                norm=plt.Normalize(vmin=0, vmax=n - 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Waypoint index (0=start)", color="white", fontsize=7)
    cbar.ax.yaxis.set_tick_params(color="white", labelsize=6)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
 
    ax.set_title(f"Trajectory BEV — {asset_label or asset_type}  ({n} waypoints)",
                 color="white", fontsize=10, pad=8)
    ax.set_xlabel("x (m)", color="#666666", fontsize=7)
    ax.set_ylabel("y (m)", color="#666666", fontsize=7)
 
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    
    if(output_dir):
        save_path = os.path.join(output_dir, f"debug_trajectory_bev_{asset_label or asset_type}.png")
    else:
        save_path = f"debug_trajectory_bev_{asset_label or asset_type}.png"
    fig.savefig(save_path, format="png", dpi=115, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.standard_b64encode(buf.read()).decode()
"""
scene_state.py
──────────────
Shared data model for the subblock planning system.
Holds the current plan (list of placed assets), the subblock boundary,
and helper methods for geometry, validation, serialisation and checkpointing.
"""

from __future__ import annotations

import copy
import json
import math
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Asset catalogue loader
# ─────────────────────────────────────────────────────────────────────────────
_ASSET_CATALOGUE: Dict[str, Dict] = {}


def load_asset_catalogue(path: str = "assets.json") -> Dict[str, Dict]:
    global _ASSET_CATALOGUE
    if _ASSET_CATALOGUE:
        return _ASSET_CATALOGUE
    # Try the given path, then relative to this file's directory.
    if not os.path.exists(path):
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets.json")
        if os.path.exists(alt):
            path = alt
    with open(path, "r") as fh:
        data = json.load(fh)
    assets = data["assets"]
    # ASSET_ID_PREFIX restricts the catalogue to ids starting with any of the
    # given comma-separated prefixes (e.g. "proc_"). Used to run the background
    # stage against a specific asset subset without editing assets.json.
    prefixes = [p.strip() for p in os.environ.get("ASSET_ID_PREFIX", "").split(",")
                if p.strip()]
    if prefixes:
        assets = {k: v for k, v in assets.items()
                  if any(k.startswith(pf) for pf in prefixes)}
        print(f"[scene_state] ASSET_ID_PREFIX={prefixes} -> {len(assets)} asset(s)")
    _ASSET_CATALOGUE = assets
    return _ASSET_CATALOGUE


def get_asset_info(asset_id: str) -> Optional[Dict]:
    cat = load_asset_catalogue()
    return cat.get(asset_id)


def list_asset_ids() -> List[str]:
    return list(load_asset_catalogue().keys())


# ─────────────────────────────────────────────────────────────────────────────
# Placed asset
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class PlacedAsset:
    """One asset instance in the scene."""
    instance_id: str
    asset_id: str
    x: float                # centre x (metres)
    y: float                # centre y (metres)
    orientation: float      # degrees CCW from +x axis
    label: str = ""
    # derived / cached from catalogue
    width: float = 0.0      # extent along local x-axis
    length: float = 0.0     # extent along local y-axis
    height: float = 0.0
    asset_type: str = ""
    category: str = ""
    color: str = "#888888"

    # ── corners in world space ────────────────────────────────────────────
    def corners(self) -> List[Tuple[float, float]]:
        """Return the four corners of the oriented bounding rectangle."""
        hw, hl = self.width / 2, self.length / 2
        rad = math.radians(self.orientation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        local = [(-hw, -hl), (hw, -hl), (hw, hl), (-hw, hl)]
        return [
            (self.x + lx * cos_r - ly * sin_r,
             self.y + lx * sin_r + ly * cos_r)
            for lx, ly in local
        ]

    def to_dict(self) -> Dict:
        return {
            "instance_id": self.instance_id,
            "asset_id": self.asset_id,
            "x": self.x,
            "y": self.y,
            "orientation": self.orientation,
            "label": self.label,
            "width": self.width,
            "length": self.length,
            "height": self.height,
            "asset_type": self.asset_type,
            "category": self.category,
            "color": self.color,
        }

    @staticmethod
    def from_dict(d: Dict) -> "PlacedAsset":
        return PlacedAsset(**d)


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────

def _poly_area(pts: List[Tuple[float, float]]) -> float:
    """Shoelace formula."""
    n = len(pts)
    a = 0.0
    for i in range(n):
        j = (i + 1) % n
        a += pts[i][0] * pts[j][1]
        a -= pts[j][0] * pts[i][1]
    return abs(a) / 2.0


def _point_in_polygon(px: float, py: float,
                      poly: List[Tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon test."""
    n = len(poly)
    inside = False
    x, y = px, py
    j = n - 1
    for i in range(n):
        xi, yi = poly[i][0], poly[i][1]
        xj, yj = poly[j][0], poly[j][1]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _polygons_overlap(c1: List[Tuple], c2: List[Tuple]) -> bool:
    """Separating-axis theorem for convex polygon overlap check."""
    def project(poly, axis):
        dots = [p[0] * axis[0] + p[1] * axis[1] for p in poly]
        return min(dots), max(dots)

    def axes(poly):
        axs = []
        n = len(poly)
        for i in range(n):
            edge = (poly[(i + 1) % n][0] - poly[i][0],
                    poly[(i + 1) % n][1] - poly[i][1])
            axs.append((-edge[1], edge[0]))
        return axs

    for axis in axes(c1) + axes(c2):
        mn1, mx1 = project(c1, axis)
        mn2, mx2 = project(c2, axis)
        if mx1 < mn2 or mx2 < mn1:
            return False
    return True


def _point_to_segment_dist(px, py, ax, ay, bx, by) -> float:
    """Distance from point (px, py) to segment (ax,ay)-(bx,by)."""
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _polygon_centroid(pts: List[Tuple[float, float]]) -> Tuple[float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _distance_to_boundary(x: float, y: float,
                           boundary: List[Tuple[float, float]]) -> float:
    """Minimum distance from point to any boundary edge."""
    min_d = float("inf")
    n = len(boundary)
    for i in range(n):
        ax, ay = boundary[i][0], boundary[i][1]
        bx, by = boundary[(i + 1) % n][0], boundary[(i + 1) % n][1]
        d = _point_to_segment_dist(x, y, ax, ay, bx, by)
        if d < min_d:
            min_d = d
    return min_d


def _bbox_of_polygon(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _normalise_boundary(boundary) -> List[Tuple[float, float]]:
    """
    Accept boundary as list-of-tuples or list-of-lists and return
    a clean list of (float, float) tuples.
    """
    result = []
    for pt in boundary:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            result.append((float(pt[0]), float(pt[1])))
        else:
            raise ValueError(f"Invalid boundary point: {pt!r}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Scene State
# ─────────────────────────────────────────────────────────────────────────────
class SceneState:
    """
    Mutable state of a subblock planning scene.

    Attributes
    ----------
    boundary : list of (x, y) tuples forming a closed polygon (no repeat of first point)
    assets   : dict of instance_id -> PlacedAsset
    metadata : free-form dict for notes / prompts
    """

    def __init__(self,
                 boundary: List,
                 metadata: Optional[Dict] = None):
        boundary = _normalise_boundary(boundary)
        if len(boundary) < 3:
            raise ValueError("Boundary must have at least 3 vertices.")
        self.boundary: List[Tuple[float, float]] = boundary
        self.assets: Dict[str, PlacedAsset] = {}
        self.metadata: Dict = metadata or {}
        self._checkpoints: List[Dict] = []   # stack of serialised snapshots
        self._catalogue = load_asset_catalogue()

        # Pre-compute boundary properties
        self.area = _poly_area(boundary)
        self.centroid = _polygon_centroid(boundary)
        self.bbox = _bbox_of_polygon(boundary)   # (minx, miny, maxx, maxy)

    # ── Placement ─────────────────────────────────────────────────────────

    def _make_asset(self, asset_id: str, x: float, y: float,
                    orientation: float, label: str = "") -> Optional[PlacedAsset]:
        info = self._catalogue.get(asset_id)
        if info is None:
            return None
        iid = str(uuid.uuid4())[:8]
        return PlacedAsset(
            instance_id=iid,
            asset_id=asset_id,
            x=x, y=y,
            orientation=orientation,
            label=label or info.get("label", asset_id),
            width=info["width"],
            length=info["length"],
            height=info["height"],
            asset_type=info["type"],
            category=info["category"],
            color=info["color"],
        )

    def place_asset(self, asset_id: str, x: float, y: float,
                    orientation: float = 0.0, label: str = "",
                    allow_overlap: bool = False,
                    require_inside: bool = True) -> Tuple[bool, str]:
        """Place a single asset. Returns (success, message/instance_id)."""
        asset = self._make_asset(asset_id, x, y, orientation, label)
        if asset is None:
            return False, f"Unknown asset_id '{asset_id}'"

        if require_inside:
            ok, msg = self.validate_placement(asset)
            if not ok:
                return False, msg

        if not allow_overlap:
            overlapping = self._check_overlap(asset)
            if overlapping:
                return False, f"Overlaps with existing asset {overlapping}"

        self.assets[asset.instance_id] = asset
        return True, asset.instance_id

    def remove_asset(self, instance_id: str) -> Tuple[bool, str]:
        if instance_id not in self.assets:
            return False, f"Instance '{instance_id}' not found"
        del self.assets[instance_id]
        return True, f"Removed {instance_id}"

    def move_asset(self, instance_id: str, x: float, y: float,
                   orientation: Optional[float] = None) -> Tuple[bool, str]:
        if instance_id not in self.assets:
            return False, f"Instance '{instance_id}' not found"
        a = self.assets[instance_id]
        old = copy.deepcopy(a)
        a.x, a.y = x, y
        if orientation is not None:
            a.orientation = orientation
        ok, msg = self.validate_placement(a)
        if not ok:
            self.assets[instance_id] = old
            return False, f"Move invalid: {msg}"
        return True, f"Moved {instance_id}"

    def clear_all(self):
        self.assets.clear()

    # ── Validation ────────────────────────────────────────────────────────

    def validate_placement(self, asset: PlacedAsset) -> Tuple[bool, str]:
        """Check that all corners are inside the boundary."""
        for cx, cy in asset.corners():
            if not _point_in_polygon(cx, cy, self.boundary):
                return False, (
                    f"Asset '{asset.asset_id}' corner ({cx:.1f},{cy:.1f}) "
                    f"is outside the boundary"
                )
        return True, "ok"

    def _check_overlap(self, new_asset: PlacedAsset) -> Optional[str]:
        nc = new_asset.corners()
        for iid, existing in self.assets.items():
            if _polygons_overlap(nc, existing.corners()):
                return iid
        return None

    def check_all_overlaps(self) -> List[Tuple[str, str]]:
        """Return list of (id1, id2) pairs that overlap."""
        ids = list(self.assets.keys())
        overlaps = []
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a1 = self.assets[ids[i]]
                a2 = self.assets[ids[j]]
                if _polygons_overlap(a1.corners(), a2.corners()):
                    overlaps.append((ids[i], ids[j]))
        return overlaps

    # ── Queries ───────────────────────────────────────────────────────────

    def get_asset(self, instance_id: str) -> Optional[PlacedAsset]:
        return self.assets.get(instance_id)

    def list_assets(self) -> List[Dict]:
        return [a.to_dict() for a in self.assets.values()]

    def assets_by_type(self, asset_type: str) -> List[PlacedAsset]:
        return [a for a in self.assets.values() if a.asset_type == asset_type]

    def assets_by_category(self, category: str) -> List[PlacedAsset]:
        return [a for a in self.assets.values() if a.category == category]

    def coverage_ratio(self) -> float:
        """Fraction of boundary area covered by asset footprints."""
        if self.area == 0:
            return 0.0
        total = sum(a.width * a.length for a in self.assets.values())
        return min(total / self.area, 1.0)

    def peripheral_density(self, band_width: float = 15.0) -> float:
        """
        Fraction of assets whose centre is within `band_width` metres
        of the boundary.
        """
        if not self.assets:
            return 0.0
        near = sum(
            1 for a in self.assets.values()
            if _distance_to_boundary(a.x, a.y, self.boundary) <= band_width
        )
        return near / len(self.assets)

    def distance_to_boundary(self, x: float, y: float) -> float:
        return _distance_to_boundary(x, y, self.boundary)

    def point_inside(self, x: float, y: float) -> bool:
        return _point_in_polygon(x, y, self.boundary)

    def summary(self) -> Dict:
        counts: Dict[str, int] = {}
        for a in self.assets.values():
            counts[a.asset_type] = counts.get(a.asset_type, 0) + 1
        return {
            "num_assets": len(self.assets),
            "asset_type_counts": counts,
            "coverage_ratio": round(self.coverage_ratio(), 3),
            "peripheral_density": round(self.peripheral_density(), 3),
            "area_m2": round(self.area, 1),
            "centroid": list(self.centroid),
            "boundary_vertex_count": len(self.boundary),
        }

    # ── Checkpoints ───────────────────────────────────────────────────────

    def save_checkpoint(self) -> int:
        snap = {
            "assets": {iid: a.to_dict() for iid, a in self.assets.items()},
            "metadata": copy.deepcopy(self.metadata),
        }
        self._checkpoints.append(snap)
        return len(self._checkpoints) - 1   # checkpoint index

    def restore_checkpoint(self, index: int = -1) -> Tuple[bool, str]:
        if not self._checkpoints:
            return False, "No checkpoints available"
        try:
            snap = self._checkpoints[index]
        except IndexError:
            return False, f"Checkpoint index {index} out of range"
        self.assets = {
            iid: PlacedAsset.from_dict(d) for iid, d in snap["assets"].items()
        }
        self.metadata = copy.deepcopy(snap["metadata"])
        return True, f"Restored checkpoint {index}"

    def num_checkpoints(self) -> int:
        return len(self._checkpoints)

    # ── Serialisation ─────────────────────────────────────────────────────

    def to_dict(self) -> Dict:
        return {
            "boundary": [list(pt) for pt in self.boundary],
            "assets": [a.to_dict() for a in self.assets.values()],
            "metadata": self.metadata,
        }

    @staticmethod
    def from_dict(d: Dict) -> "SceneState":
        scene = SceneState(boundary=d["boundary"], metadata=d.get("metadata", {}))
        for ad in d.get("assets", []):
            asset = PlacedAsset.from_dict(ad)
            scene.assets[asset.instance_id] = asset
        return scene

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    # ── Position samplers ─────────────────────────────────────────────────

    def suggest_peripheral_positions(
            self, band_width: float = 12.0,
            step: float = 5.0) -> List[Tuple[float, float]]:
        """
        Sample positions inside the boundary that are within `band_width`
        metres of the boundary edge (the peripheral ring).
        """
        minx, miny, maxx, maxy = self.bbox
        positions = []
        x = minx + step / 2
        while x < maxx:
            y = miny + step / 2
            while y < maxy:
                if (_point_in_polygon(x, y, self.boundary) and
                        _distance_to_boundary(x, y, self.boundary) <= band_width):
                    positions.append((x, y))
                y += step
            x += step
        return positions

    def suggest_interior_positions(
            self, margin: float = 12.0,
            step: float = 8.0) -> List[Tuple[float, float]]:
        """
        Sample positions strictly inside the interior (> margin from boundary).
        """
        minx, miny, maxx, maxy = self.bbox
        positions = []
        x = minx + step / 2
        while x < maxx:
            y = miny + step / 2
            while y < maxy:
                if (_point_in_polygon(x, y, self.boundary) and
                        _distance_to_boundary(x, y, self.boundary) > margin):
                    positions.append((x, y))
                y += step
            x += step
        return positions
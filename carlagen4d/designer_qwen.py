"""
designer_agent.py
─────────────────
The Designer Agent executes scene modifications through tool calls.
It can observe the scene via visual renders and structured state queries,
and places / modifies / removes assets using a rich tool set.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from base_qwen import BaseAgent
from scene_state import SceneState, load_asset_catalogue, _distance_to_boundary
from visualizer import render_scene

# ─────────────────────────────────────────────────────────────────────────────
# System prompt
# ─────────────────────────────────────────────────────────────────────────────

DESIGNER_SYSTEM_PROMPT = """\
You are the Designer Agent for a city subblock planner. You populate a subblock
(a free-space polygon between roads) with buildings, apartments and trees that
match the design brief.

────────────────────────────────────────────────────────────────────────
HARD GEOMETRY RULE (read carefully — this is why placements get rejected):
Every asset occupies a rectangular footprint of width×length centred on (x, y).
A placement is REJECTED unless ALL FOUR corners lie inside the boundary
polygon. So the centre (x, y) must be inset from every edge by at least HALF of
the footprint dimension facing that edge. Placing a building's centre right on
the boundary (e.g. x = ±edge) ALWAYS fails — its outer half pokes outside.
Do NOT retry a rejected position with a ~0.5 m nudge; move the centre INWARD by
several metres or use a smaller asset.
────────────────────────────────────────────────────────────────────────

ASSET FOOTPRINTS: the exact width×length of every available asset, grouped by
category, is listed in the user message under "AVAILABLE ASSETS". Use SMALL
footprints for the peripheral ring; only use large assets (max dim > 20 m) in
the deep interior of BIG blocks (they need ~15-20 m clearance from every edge).

FAST, RELIABLE WORKFLOW (aim for 2-4 tool calls total, then STOP):
1. Fill the ring with VARIED building types in ONE call:
   `fill_peripheral_ring(asset_ids=[id1, id2, ...])` — pass the LIST of
   style-appropriate building ids from the STYLE PLAN and the tool cycles
   through them slot-by-slot, so the street wall is diverse (no two identical
   neighbours) and correctly inset. Prefer this over manual edge placement.
   (You may still pass a single `asset_id=` for a one-type ring, e.g. a tree
   buffer.)
2. (Optional) Add a few interior accents with ONE `place_asset_batch` call:
   put trees / a medium building near the CENTROID, keeping each centre well
   clear of the edges (interior only). Use `get_interior_positions` if unsure.
3. Read the returned {placed, total}. If placed is low, switch to a SMALLER
   asset or move centres further inward — do not repeat the same coordinates.
4. Stop as soon as the ring is filled plus a few interior accents. Do NOT call
   `render_current_scene` (rendering is unavailable and wastes a turn) and do
   NOT loop endlessly refining.

Design goals: dense peripheral ring (no big gaps), MAXIMUM variety of building
types (mix every available type in the category), scattered ground cover
(trees, bushes and grass patches — the bush/grass ids are tiny <3 m fillers for
interior open space between buildings), no roads (buildings and vegetation
only), orient long axis parallel to the nearest edge.

Only place asset IDs that appear in the AVAILABLE ASSETS list in the user
message. Use tool calls exclusively to interact with the scene.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Style → asset-mix logic
# ─────────────────────────────────────────────────────────────────────────────

def _catalogue_groups() -> Dict[str, List[tuple]]:
    """Group the live catalogue by category → list of (id, width, length).

    Reading the catalogue at call time means any newly ingested asset (e.g. the
    procedurally generated proc_* buildings) is picked up automatically — the
    style plan and the prompt asset listing scale without code edits.
    """
    cat = load_asset_catalogue()
    groups: Dict[str, List[tuple]] = {}
    for aid, info in cat.items():
        if aid == "tree":                      # generic placeholder, skip
            continue
        c = info.get("category", "")
        groups.setdefault(c, []).append(
            (aid, float(info.get("width", 0)), float(info.get("length", 0))))
    for c in groups:
        groups[c].sort(key=lambda t: t[0])     # deterministic order
    return groups


def _ring_ids(items: List[tuple], max_dim: float = 20.0, limit: int = 8) -> List[str]:
    """IDs from `items` whose footprint fits a peripheral ring (small/medium)."""
    small = [aid for (aid, w, l) in items if max(w, l) <= max_dim]
    if not small and items:
        small = [min(items, key=lambda t: max(t[1], t[2]))[0]]
    return small[:limit]


def _fmt(ids: List[str]) -> str:
    return "[" + ", ".join(f"'{i}'" for i in ids) + "]"


def _spread(ids: List[str], k: int) -> List[str]:
    """Pick k evenly-spaced ids so mixes span originals AND proc_* variants."""
    if len(ids) <= k:
        return list(ids)
    step = len(ids) / float(k)
    return [ids[int(i * step)] for i in range(k)]


def style_asset_plan(block_type: str, brief: str) -> str:
    """
    Return a concrete, per-style placement recommendation (which asset_ids to
    tile on the ring, which trees / interior accents to add, and how densely).
    Keyed off keywords in `block_type` / `brief`, and populated from the LIVE
    catalogue so the designer mixes ALL available building types per category
    (diversity) instead of repeating a single hard-coded asset.
    """
    text = f"{block_type} {brief}".lower()
    g = _catalogue_groups()
    resi = _ring_ids(g.get("residential", []))
    comm = _ring_ids(g.get("commercial", []))
    indu = g.get("industrial", [])
    indu_ids = [a for (a, w, l) in indu]
    trees = [a for (a, w, l) in g.get("tree", [])]
    tree_mix = _fmt(_spread(trees, 4)) if trees else "['oak_tree', 'pine_tree']"
    bushes = [a for (a, w, l) in g.get("bush", [])]
    grasses = [a for (a, w, l) in g.get("grass", [])]
    # Small ground-cover mix (trees + bushes + grass) for scattering in the
    # interior and along frontages. These are tiny (<3 m) so they almost never
    # get rejected, and they add green texture between the buildings.
    ground = (_spread(trees, 2) + bushes[:2] + grasses[:2]) or trees[:3]
    ground_mix = _fmt(ground)
    understory = _fmt((bushes[:2] + grasses[:2]) or trees[:2])

    def has(*words):
        return any(w in text for w in words)

    if has("industrial", "warehouse", "factory"):
        indu_ring = _ring_ids(indu, max_dim=26.0)
        return (
            "STYLE = INDUSTRIAL. Wide industrial/warehouse buildings, spaced out, "
            "with a perimeter TREE buffer. VARY the building types.\n"
            f"  1. fill_peripheral_ring(asset_ids={tree_mix}, spacing=3) — the "
            "green buffer along every edge.\n"
            f"  2. ONE place_asset_batch mixing the industrial buildings "
            f"{_fmt(indu_ring)} along the interior centre-line, spaced ~26 m "
            "apart for truck access (an 80 m block fits ~3; a 50 m block ~2). "
            "Cycle through the different industrial ids so no two neighbours are "
            "identical. Keep each centre >=14 m from every edge.\n"
            f"  3. ONE more place_asset_batch scattering 4-6 bushes/grass patches "
            f"from {understory} in the gaps between buildings for ground texture "
            "(they are tiny, keep them >=5 m from edges).\n"
            "Do NOT put buildings on the ring. Then STOP."
        )

    if has("residential", "apartment", "family house", "housing", "neighborhood"):
        return (
            "STYLE = MID-DENSITY RESIDENTIAL. A varied wall of houses and small "
            "apartments along every street edge, plus interior street trees.\n"
            f"  1. fill_peripheral_ring(asset_ids={_fmt(resi)}, spacing=3) — "
            "residential buildings hug all edges, CYCLING through the different "
            "house/apartment types for variety.\n"
            f"  2. ONE place_asset_batch: a mix of 4-6 trees, bushes and grass "
            f"from {ground_mix} through the interior near the centroid (street "
            "trees + yard shrubs), spaced >=8 m apart and >=6 m from edges.\n"
            "Use ONLY residential assets on the ring; NEVER commercial/industrial."
        )

    commercial_office = "office" in text and "post office" not in text
    if has("commercial", "downtown", "retail", "business") or commercial_office:
        return (
            "STYLE = COMMERCIAL DOWNTOWN. Office/retail towers packed "
            "shoulder-to-shoulder with MINIMAL setback. MAXIMISE variety.\n"
            f"  1. fill_peripheral_ring(asset_ids={_fmt(comm)}, spacing=1) — one "
            "packed street wall that CYCLES through every commercial type so the "
            "skyline varies building-to-building.\n"
            f"  2. ONE place_asset_batch: 2-3 interior accents from {_fmt(comm)} "
            f"near the centroid plus a few plaza trees/bushes from {ground_mix} "
            "(>=8 m from edges) for street-level greenery.\n"
            "Use ONLY commercial buildings on the ring."
        )

    if has("medium", "mid-density", "row of"):
        return (
            "STYLE = MID-DENSITY RESIDENTIAL. A varied wall of houses and small "
            "apartments along every street edge, plus interior street trees.\n"
            f"  1. fill_peripheral_ring(asset_ids={_fmt(resi)}, spacing=3) — "
            "residential buildings hug all edges, CYCLING through the different "
            "house/apartment types for variety.\n"
            f"  2. ONE place_asset_batch: a mix of 4-6 trees, bushes and grass "
            f"from {ground_mix} through the interior near the centroid (street "
            "trees + yard shrubs), spaced >=8 m apart and >=6 m from edges.\n"
            "Use ONLY residential assets on the ring; NEVER commercial/industrial."
        )

    return (
        "STYLE = LOW-DENSITY RESIDENTIAL. Detached homes / small apartments set "
        "back from the street with front-yard trees; green and varied.\n"
        f"  1. fill_peripheral_ring(asset_ids={_fmt(resi)}, spacing=4) — homes "
        "hug the edges with a setback, CYCLING through the different residential "
        "types so neighbouring houses differ.\n"
        f"  2. ONE place_asset_batch of 5-7 trees, bushes and grass patches from "
        f"{ground_mix} in the interior near the centroid as front-yard greenery, "
        "spaced >=8 m apart and >=6 m from edges.\n"
        "Use ONLY residential assets on the ring plus vegetation; NEVER "
        "commercial or industrial buildings."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Designer Agent
# ─────────────────────────────────────────────────────────────────────────────

class DesignerAgent(BaseAgent):
    """
    Executes scene modifications.  The agent is instantiated fresh for each
    design/improvement pass and operates on a shared SceneState object.
    """

    def __init__(self, scene: SceneState, output_dir=None, model="qwen3-small",
                 max_iterations=40):
        super().__init__(
            name="DesignerAgent",
            instructions=DESIGNER_SYSTEM_PROMPT,
            model=model,
            max_iterations=max_iterations
        )
        self.scene = scene
        self.tools = self._build_designer_tools()
        self.output_dir = output_dir

    # ── Tool definitions ──────────────────────────────────────────────────

    def _build_designer_tools(self) -> List[Dict]:
        return [
            # ── Observation ────────────────────────────────────────────
            # {
            #     "type": "function",
            #     "name": "render_current_scene",
            #     "description": (
            #         "Render the current scene to a visual image. Returns the "
            #         "image so you can inspect the layout. Call this only when you are sure "
            #         "to verify your placements. DO NOT call this repeatedly after every small change, as rendering is expensive."
            #     ),
            #     "parameters": {
            #         "type": "object",
            #         "properties": {
            #             "title": {
            #                 "type": "string",
            #                 "description": "Title for the render (optional)."
            #             }
            #         },
            #         "required": []
            #     }
            # },
            {
                "type": "function",
                "name": "get_scene_summary",
                "description": (
                    "Return a structured JSON summary of the current scene: "
                    "asset count, coverage ratio, peripheral density, area, "
                    "and per-type counts."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []}
            },
            {
                "type": "function",
                "name": "get_asset_catalogue",
                "description": (
                    "Return the full asset catalogue with IDs, dimensions, "
                    "categories and descriptions."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []}
            },
            {
                "type": "function",
                "name": "list_placed_assets",
                "description": "Return a list of all currently placed asset instances.",
                "parameters": {"type": "object", "properties": {}, "required": []}
            },
            {
                "type": "function",
                "name": "get_boundary_info",
                "description": (
                    "Return the boundary polygon vertices, area, centroid, "
                    "and bounding box."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []}
            },
            # ── Position helpers ───────────────────────────────────────
            {
                "type": "function",
                "name": "get_peripheral_positions",
                "description": (
                    "Return a list of candidate (x, y) positions inside the "
                    "boundary that lie within `band_width` metres of the edge "
                    "(the peripheral ring). Useful for placing boundary-hugging assets."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "band_width": {
                            "type": "number",
                            "description": "Width of peripheral band in metres (default 15)."
                        },
                        "step": {
                            "type": "number",
                            "description": "Grid sampling step in metres (default 6)."
                        }
                    },
                    "required": []
                }
            },
            {
                "type": "function",
                "name": "get_interior_positions",
                "description": (
                    "Return candidate (x, y) positions inside the boundary "
                    "that are strictly interior (> margin from edge)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "margin": {
                            "type": "number",
                            "description": "Minimum distance from boundary in metres (default 12)."
                        },
                        "step": {
                            "type": "number",
                            "description": "Grid sampling step in metres (default 8)."
                        }
                    },
                    "required": []
                }
            },
            {
                "type": "function",
                "name": "check_position_valid",
                "description": (
                    "Check whether placing `asset_id` at (x, y) with given "
                    "orientation would be valid (inside boundary, no overlap)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "asset_id": {"type": "string"},
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                        "orientation": {
                            "type": "number",
                            "description": "Degrees CCW from +x axis."
                        }
                    },
                    "required": ["asset_id", "x", "y"]
                }
            },
            # ── Single placement ───────────────────────────────────────
            {
                "type": "function",
                "name": "place_asset",
                "description": (
                    "Place a single asset in the scene. "
                    "Returns {success, instance_id, message}."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "asset_id": {
                            "type": "string",
                            "description": "ID from the asset catalogue."
                        },
                        "x": {"type": "number", "description": "Centre x in metres."},
                        "y": {"type": "number", "description": "Centre y in metres."},
                        "orientation": {
                            "type": "number",
                            "description": "Rotation in degrees CCW from +x axis (default 0)."
                        },
                        "label": {
                            "type": "string",
                            "description": "Optional display label override."
                        }
                    },
                    "required": ["asset_id", "x", "y"]
                }
            },
            # ── Batch placement ────────────────────────────────────────
            {
                "type": "function",
                "name": "place_asset_batch",
                "description": (
                    "Place multiple assets in one call. Each item in `placements` "
                    "must have keys: asset_id, x, y, and optionally orientation, label. "
                    "Returns a list of {success, instance_id, message} per item."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "placements": {
                            "type": "array",
                            "description": (
                                "Array of placement objects, each with "
                                "{asset_id, x, y, orientation?, label?}."
                            ),
                            "items": {"type": "object"}
                        },
                        "skip_overlaps": {
                            "type": "boolean",
                            "description": "If true, skip overlapping items instead of aborting (default true)."
                        }
                    },
                    "required": ["placements"]
                }
            },
            # ── Grid placement ─────────────────────────────────────────
            {
                "type": "function",
                "name": "place_asset_grid",
                "description": (
                    "Place a grid (rows × cols) of the same asset_id starting at "
                    "origin (origin_x, origin_y), with given row_spacing and "
                    "col_spacing in metres and a uniform orientation. "
                    "Returns a summary of successes/failures."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "asset_id": {"type": "string"},
                        "origin_x": {"type": "number",
                                     "description": "X of the top-left grid cell centre."},
                        "origin_y": {"type": "number",
                                     "description": "Y of the top-left grid cell centre."},
                        "rows": {"type": "integer", "description": "Number of rows."},
                        "cols": {"type": "integer", "description": "Number of columns."},
                        "row_spacing": {"type": "number",
                                        "description": "Distance between row centres (metres)."},
                        "col_spacing": {"type": "number",
                                        "description": "Distance between column centres (metres)."},
                        "orientation": {"type": "number",
                                        "description": "Degrees CCW from +x (default 0)."},
                        "label_prefix": {"type": "string",
                                         "description": "Optional label prefix (e.g. 'Apt')."}
                    },
                    "required": ["asset_id", "origin_x", "origin_y",
                                 "rows", "cols", "row_spacing", "col_spacing"]
                }
            },
            # ── Linear row placement ───────────────────────────────────
            {
                "type": "function",
                "name": "place_asset_row",
                "description": (
                    "Place `count` copies of `asset_id` in a straight line "
                    "starting at (start_x, start_y), stepping by (dx, dy) each time. "
                    "Useful for placing trees along a path or buildings along an edge."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "asset_id": {"type": "string"},
                        "start_x": {"type": "number"},
                        "start_y": {"type": "number"},
                        "count": {"type": "integer"},
                        "dx": {"type": "number", "description": "Step in x per item."},
                        "dy": {"type": "number", "description": "Step in y per item."},
                        "orientation": {"type": "number", "description": "Rotation degrees (default 0)."},
                        "label_prefix": {"type": "string"}
                    },
                    "required": ["asset_id", "start_x", "start_y", "count", "dx", "dy"]
                }
            },
            # ── Peripheral ring fill ───────────────────────────────────
            {
                "type": "function",
                "name": "fill_peripheral_ring",
                "description": (
                    "Automatically fill the peripheral ring of the boundary with "
                    "the specified asset. Attempts to pack copies along every "
                    "boundary edge with the given spacing. "
                    "Returns count of assets placed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "asset_id": {
                            "type": "string",
                            "description": "Single asset to tile along the boundary."
                        },
                        "asset_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "List of assets to tile along the boundary; the "
                                "ring cycles through them slot-by-slot for a "
                                "VARIED street wall. Overrides asset_id."
                            )
                        },
                        "offset": {
                            "type": "number",
                            "description": "Inset distance from boundary edge in metres (default = half asset width)."
                        },
                        "spacing": {
                            "type": "number",
                            "description": "Gap between asset centres along edge (metres, default 2)."
                        }
                    },
                    "required": []
                }
            },
            # ── Modification ───────────────────────────────────────────
            {
                "type": "function",
                "name": "move_asset",
                "description": "Move an already-placed asset to a new position.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "instance_id": {"type": "string"},
                        "x": {"type": "number"},
                        "y": {"type": "number"},
                        "orientation": {
                            "type": "number",
                            "description": "New orientation (optional)."
                        }
                    },
                    "required": ["instance_id", "x", "y"]
                }
            },
            {
                "type": "function",
                "name": "remove_asset",
                "description": "Remove an asset instance from the scene.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "instance_id": {"type": "string"}
                    },
                    "required": ["instance_id"]
                }
            },
            {
                "type": "function",
                "name": "remove_assets_by_type",
                "description": "Remove all placed assets of a given asset_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "asset_id": {
                            "type": "string",
                            "description": "Catalogue ID to remove."
                        }
                    },
                    "required": ["asset_id"]
                }
            },
            {
                "type": "function",
                "name": "clear_scene",
                "description": "Remove ALL assets from the scene (full reset).",
                "parameters": {"type": "object", "properties": {}, "required": []}
            },
            # ── Validation ─────────────────────────────────────────────
            {
                "type": "function",
                "name": "validate_scene",
                "description": (
                    "Run full validation: check all assets for boundary violations "
                    "and overlaps. Returns a JSON report."
                ),
                "parameters": {"type": "object", "properties": {}, "required": []}
            },
        ]

    # ── Tool execution ─────────────────────────────────────────────────────

    def execute_tool(self, tool_name: str, args: Dict) -> Any:
        print(f"\n[Designer : Tool call] {tool_name} with args: {args}\n")

        # ── Observation ────────────────────────────────────────────────
        if tool_name == "render_current_scene":
            title = args.get("title", "Current Scene")
            b64 = render_scene(self.scene, title=title)
            return json.dumps({
                "text": "Scene rendered. Inspect the image for layout quality.",
                "image_base64": b64,
                "media_type": "image/png"
            })

        if tool_name == "get_scene_summary":
            return json.dumps(self.scene.summary(), indent=2)

        if tool_name == "get_asset_catalogue":
            cat = load_asset_catalogue()
            return json.dumps(cat, indent=2)

        if tool_name == "list_placed_assets":
            return json.dumps(self.scene.list_assets(), indent=2)

        if tool_name == "get_boundary_info":
            return json.dumps({
                "boundary": self.scene.boundary,
                "area_m2": round(self.scene.area, 2),
                "centroid": self.scene.centroid,
                "bbox": self.scene.bbox,
                "num_vertices": len(self.scene.boundary),
            }, indent=2)

        # ── Position helpers ───────────────────────────────────────────
        if tool_name == "get_peripheral_positions":
            bw = float(args.get("band_width", 15.0))
            step = float(args.get("step", 6.0))
            pts = self.scene.suggest_peripheral_positions(bw, step)
            return json.dumps({"count": len(pts), "positions": pts[:200]}, indent=2)

        if tool_name == "get_interior_positions":
            margin = float(args.get("margin", 12.0))
            step = float(args.get("step", 8.0))
            pts = self.scene.suggest_interior_positions(margin, step)
            return json.dumps({"count": len(pts), "positions": pts[:200]}, indent=2)

        if tool_name == "check_position_valid":
            asset_id = args["asset_id"]
            x, y = float(args["x"]), float(args["y"])
            orientation = float(args.get("orientation", 0.0))
            ok, msg = self.scene.place_asset(
                asset_id, x, y, orientation, allow_overlap=False,
                require_inside=True)
            if ok:
                # roll back – we only wanted to check
                iid = msg  # place_asset returns instance_id on success
                self.scene.remove_asset(iid)
                return json.dumps({"valid": True, "message": "Position is valid."})
            return json.dumps({"valid": False, "message": msg})

        # ── Single placement ───────────────────────────────────────────
        if tool_name == "place_asset":
            asset_id = args["asset_id"]
            x, y = float(args["x"]), float(args["y"])
            orientation = float(args.get("orientation", 0.0))
            label = args.get("label", "")
            ok, msg = self.scene.place_asset(asset_id, x, y, orientation, label)
            return json.dumps({"success": ok,
                                "instance_id": msg if ok else None,
                                "message": msg})

        # ── Batch placement ────────────────────────────────────────────
        if tool_name == "place_asset_batch":
            placements = args.get("placements", [])
            if isinstance(placements, str):
                placements = json.loads(placements)
            skip = bool(args.get("skip_overlaps", True))
            results = []
            for p in placements:
                aid = p.get("asset_id", "")
                px, py = float(p.get("x", 0)), float(p.get("y", 0))
                ori = float(p.get("orientation", 0.0))
                lbl = p.get("label", "")
                ok, msg = self.scene.place_asset(aid, px, py, ori, lbl,
                                                  allow_overlap=not skip)
                results.append({"success": ok,
                                 "instance_id": msg if ok else None,
                                 "message": msg,
                                 "asset_id": aid, "x": px, "y": py})
            placed = sum(1 for r in results if r["success"])
            return json.dumps({"placed": placed, "total": len(placements),
                                "results": results}, indent=2)

        # ── Grid placement ─────────────────────────────────────────────
        if tool_name == "place_asset_grid":
            asset_id = args["asset_id"]
            ox, oy = float(args["origin_x"]), float(args["origin_y"])
            rows, cols = int(args["rows"]), int(args["cols"])
            rs, cs = float(args["row_spacing"]), float(args["col_spacing"])
            orientation = float(args.get("orientation", 0.0))
            prefix = args.get("label_prefix", "")
            placed, failed = 0, 0
            for r in range(rows):
                for c in range(cols):
                    xp = ox + c * cs
                    yp = oy + r * rs
                    lbl = f"{prefix}{r}-{c}" if prefix else ""
                    ok, _ = self.scene.place_asset(asset_id, xp, yp,
                                                    orientation, lbl)
                    if ok:
                        placed += 1
                    else:
                        failed += 1
            return json.dumps({"placed": placed, "failed": failed,
                                "rows": rows, "cols": cols})

        # ── Linear row ─────────────────────────────────────────────────
        if tool_name == "place_asset_row":
            asset_id = args["asset_id"]
            sx, sy = float(args["start_x"]), float(args["start_y"])
            count = int(args["count"])
            dx, dy = float(args["dx"]), float(args["dy"])
            orientation = float(args.get("orientation", 0.0))
            prefix = args.get("label_prefix", "")
            placed, failed = 0, 0
            for i in range(count):
                xp = sx + i * dx
                yp = sy + i * dy
                lbl = f"{prefix}{i}" if prefix else ""
                ok, _ = self.scene.place_asset(asset_id, xp, yp,
                                                orientation, lbl)
                if ok:
                    placed += 1
                else:
                    failed += 1
            return json.dumps({"placed": placed, "failed": failed})

        # ── Peripheral ring fill ───────────────────────────────────────
        if tool_name == "fill_peripheral_ring":
            return json.dumps(self._fill_peripheral_ring(args))

        # ── Move / Remove ──────────────────────────────────────────────
        if tool_name == "move_asset":
            iid = args["instance_id"]
            x, y = float(args["x"]), float(args["y"])
            ori = args.get("orientation")
            if ori is not None:
                ori = float(ori)
            ok, msg = self.scene.move_asset(iid, x, y, ori)
            return json.dumps({"success": ok, "message": msg})

        if tool_name == "remove_asset":
            iid = args["instance_id"]
            ok, msg = self.scene.remove_asset(iid)
            return json.dumps({"success": ok, "message": msg})

        if tool_name == "remove_assets_by_type":
            aid = args["asset_id"]
            removed = [iid for iid, a in list(self.scene.assets.items())
                       if a.asset_id == aid]
            for iid in removed:
                self.scene.remove_asset(iid)
            return json.dumps({"removed": len(removed), "asset_id": aid})

        if tool_name == "clear_scene":
            self.scene.clear_all()
            return json.dumps({"success": True, "message": "Scene cleared."})

        # ── Validation ─────────────────────────────────────────────────
        if tool_name == "validate_scene":
            return json.dumps(self._validate_scene())
        
        return json.dumps({"error": f"Unknown tool: {tool_name}"})

    # ── Private helpers ────────────────────────────────────────────────────

    def _fill_peripheral_ring(self, args: Dict) -> Dict:
        """Pack asset(s) along every boundary edge.

        If `asset_ids` (a non-empty list) is given, the ring cycles through the
        types slot-by-slot for a varied street wall (each slot uses that asset's
        own width for the step and its own length for the inward setback, so
        facades stay aligned to the edge). Otherwise a single `asset_id` tiles
        the whole ring (legacy centred algorithm, preserved unchanged).
        """
        asset_ids = args.get("asset_ids")
        if isinstance(asset_ids, list) and len(asset_ids) > 0:
            return self._fill_peripheral_ring_multi(args, asset_ids)

        asset_id = args["asset_id"]
        cat = load_asset_catalogue()
        info = cat.get(asset_id)
        if info is None:
            return {"error": f"Unknown asset_id '{asset_id}'"}

        half_w = info["width"] / 2
        half_l = info["length"] / 2
        # With orientation = edge angle, the asset's WIDTH runs along the edge
        # and its LENGTH points perpendicular into the block, so the centre must
        # clear the edge by half the length plus a road-clearance margin. The
        # loop boundary traces the surrounding road reference line, so a tiny
        # margin leaves buildings poking into the carriageway/sidewalk; use a
        # few metres of clearance so the near face sits clear of the road.
        clearance = float(args.get("clearance", 3.5))
        offset = float(args.get("offset", half_l + clearance))
        spacing = float(args.get("spacing", 1.0))
        step = info["width"] + spacing

        boundary = self.scene.boundary
        placed = 0

        for i in range(len(boundary)):
            ax, ay = boundary[i]
            bx, by = boundary[(i + 1) % len(boundary)]
            edge_len = math.hypot(bx - ax, by - ay)
            if edge_len < step:
                continue

            # Unit vector along edge and inward normal
            ux, uy = (bx - ax) / edge_len, (by - ay) / edge_len
            # Inward normal: rotate 90° towards centroid
            nx, ny = -uy, ux
            cx, cy = self.scene.centroid
            mid_x, mid_y = (ax + bx) / 2, (ay + by) / 2
            if (cx - mid_x) * nx + (cy - mid_y) * ny < 0:
                nx, ny = -nx, -ny

            # Orientation: angle of the edge direction
            orientation = math.degrees(math.atan2(uy, ux))

            # Leave a clear zone at each corner so assets tiled on this edge do
            # not overlap the perpendicular edge's assets. Reserve `offset` at
            # both ends and tile within the usable middle span.
            corner_clear = offset
            usable = edge_len - 2 * corner_clear
            if usable < info["width"]:
                # Edge too short for a clear middle span: fall back to one item
                # centred on the edge.
                start = edge_len / 2
                positions = [start]
            else:
                # n centres spaced by `step` occupy (n-1)*step of span, so the
                # largest n that fits is floor(usable/step)+1 (NOT floor alone –
                # that undercounts by one item on every edge and halves the
                # perimeter density).
                n_items = int(usable / step) + 1
                span = (n_items - 1) * step
                start = corner_clear + (usable - span) / 2
                positions = [start + k * step for k in range(n_items)]

            for t in positions:
                px = ax + t * ux + offset * nx
                py = ay + t * uy + offset * ny
                if not self.scene.point_inside(px, py):
                    continue
                ok, _ = self.scene.place_asset(asset_id, px, py, orientation)
                if ok:
                    placed += 1

        return {"placed": placed, "asset_id": asset_id}

    def _fill_peripheral_ring_multi(self, args: Dict, asset_ids: List[str]) -> Dict:
        """Cycle through several asset types slot-by-slot around the ring.

        Each slot advances by the CURRENT asset's width (+ spacing) and is inset
        by that asset's own half-length (+ clearance), so buildings of different
        depths still present an aligned street facade to the road. The cycle
        index is carried across edges so variety continues around corners.
        """
        cat = load_asset_catalogue()
        infos = []
        for aid in asset_ids:
            info = cat.get(aid)
            if info is not None:
                infos.append((aid, info))
        if not infos:
            return {"error": f"No valid assets in {asset_ids}"}

        clearance = float(args.get("clearance", 3.5))
        spacing = float(args.get("spacing", 1.0))
        offset_override = args.get("offset")

        boundary = self.scene.boundary
        cx, cy = self.scene.centroid
        by_asset: Dict[str, int] = {}
        placed = 0
        cyc = 0

        for i in range(len(boundary)):
            ax, ay = boundary[i]
            bx, by = boundary[(i + 1) % len(boundary)]
            edge_len = math.hypot(bx - ax, by - ay)
            if edge_len < 1e-6:
                continue

            ux, uy = (bx - ax) / edge_len, (by - ay) / edge_len
            nx, ny = -uy, ux
            mid_x, mid_y = (ax + bx) / 2, (ay + by) / 2
            if (cx - mid_x) * nx + (cy - mid_y) * ny < 0:
                nx, ny = -nx, -ny
            orientation = math.degrees(math.atan2(uy, ux))

            # Reserve a corner-clear zone sized to the deepest asset so no slot
            # collides with the perpendicular edge's ring.
            max_half_l = max(inf["length"] for _, inf in infos) / 2
            corner_clear = float(offset_override) if offset_override is not None \
                else max_half_l + clearance
            t = corner_clear
            limit = edge_len - corner_clear

            while t <= limit:
                aid, info = infos[cyc % len(infos)]
                half_w = info["width"] / 2
                half_l = info["length"] / 2
                offset = float(offset_override) if offset_override is not None \
                    else half_l + clearance
                # Place this slot's centre at t + half_w so the asset spans
                # [t, t+width] along the edge.
                c = t + half_w
                if c + half_w > limit:
                    break
                px = ax + c * ux + offset * nx
                py = ay + c * uy + offset * ny
                if self.scene.point_inside(px, py):
                    ok, _ = self.scene.place_asset(aid, px, py, orientation)
                    if ok:
                        placed += 1
                        by_asset[aid] = by_asset.get(aid, 0) + 1
                t += info["width"] + spacing
                cyc += 1

        return {"placed": placed, "by_asset": by_asset}
        boundary_violations = []
        for iid, asset in self.scene.assets.items():
            ok, msg = self.scene.validate_placement(asset)
            if not ok:
                boundary_violations.append({"instance_id": iid,
                                             "asset_id": asset.asset_id,
                                             "issue": msg})
        overlaps = self.scene.check_all_overlaps()
        summary = self.scene.summary()
        return {
            "valid": len(boundary_violations) == 0 and len(overlaps) == 0,
            "boundary_violations": boundary_violations,
            "overlaps": [{"a": a, "b": b} for a, b in overlaps],
            "summary": summary,
        }

    # ── Public API for orchestrator ────────────────────────────────────────

    def run_design_pass(self, brief: str) -> str:
        """
        Run a full design pass given a textual brief.
        Returns a text summary of what was done.
        """
        response = self.pipeline(brief)
        if response is None:
            return "Designer iteration limit reached."

        # Extract text from output items
        texts = []
        for item in response.output:
            if hasattr(item, "type") and item.type == "message":
                for content_block in item.content:
                    if hasattr(content_block, "type") and content_block.type == "output_text":
                        texts.append(content_block.text)
            elif hasattr(item, "type") and item.type == "text" and hasattr(item, "text"):
                texts.append(item.text)

        return "\n".join(texts) if texts else "Designer completed (no text output)."
    

    def design(self) -> Dict:
        """
        Run the full design loop.

        Returns
        -------
        dict with keys:
          scene        – final SceneState
          final_score  – float
          history      – list of iteration dicts
          render_b64   – base-64 PNG of final scene
          output_path  – path to saved PNG (if output_dir set)
        """
        print(f"\n{'='*60}")
        print(f"Starting DESIGN phase with brief:\n{self.scene.metadata['design_brief']}")
        print(f"{'='*60}\n")
        import textwrap

        # Build the orchestrator prompt
        boundary_str = json.dumps(self.scene.boundary)
        plan = style_asset_plan(
            self.scene.metadata.get("block_type", ""),
            self.scene.metadata.get("design_brief", ""),
        )

        # Dynamic asset listing (grouped by category) so every ingested asset —
        # including procedurally generated ones — is visible to the LLM without
        # editing the static system prompt.
        groups = _catalogue_groups()
        asset_lines = []
        for cat_name in ("residential", "commercial", "industrial", "tree",
                         "bush", "grass"):
            items = groups.get(cat_name, [])
            if not items:
                continue
            listing = " · ".join(f"{a} {w:.1f}×{l:.1f}" for (a, w, l) in items)
            asset_lines.append(f"  {cat_name}: {listing}")
        available_assets = "\n".join(asset_lines)
        prompt = textwrap.dedent(f"""
            Design a subblock with the following brief:

            Brief     : {self.scene.metadata['design_brief']}
            Block type: {self.scene.metadata['block_type']}
            Boundary  : {boundary_str}
            BBox      : {self.scene.bbox}   (minx, miny, maxx, maxy)
            Centroid  : {self.scene.centroid}
            Area      : {self.scene.area:.1f} m²

            AVAILABLE ASSETS (width × length, metres — place ONLY these ids):
            {available_assets}

            STYLE PLAN (follow this asset mix — it matches the brief):
            {plan}

            Execute the plan above with the fewest tool calls (fill the ring,
            then ONE interior place_asset_batch). Keep every centre inset from
            the edges (all corners must be inside). Do NOT render. Stop once the
            ring is filled and the interior accents are placed.

        """).strip()

        response = self.pipeline(prompt)

        # Gather final render
        os.makedirs(self.output_dir, exist_ok=True)
        final_path = os.path.join(self.output_dir, "final_scene.png")
        render_b64 = render_scene(
            self.scene,
            title=f"{self.scene.metadata['block_type'].title()} Subblock",
            save_path=final_path,
        )

        # Save JSON
        json_path = os.path.join(self.output_dir, "final_scene.json")
        with open(json_path, "w") as fh:
            fh.write(self.scene.to_json())


        return {
            "scene": self.scene,
            "render_b64": render_b64,
            "output_path": final_path,
            "json_path": json_path,
        }
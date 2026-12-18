# Shared scene JSON (all three baselines render through render_common.py)

One JSON file per generated sample. Coordinates in metres, arbitrary origin,
x east / y north (right-handed, matches OpenDRIVE and Waymo).

```
{
  "name": "b2_p1_s0",                 # unique sample id
  "baseline": "lctgen|ml_scegen|omnitester",
  "prompt": "...verbatim prompt...",
  "seed": 0,
  "lanes": [                          # lane-polygon representation (from .xodr via xodr_to_scene.py)
    {"road_id": "1", "lane_id": -1, "type": "driving",     # OpenDRIVE lane type string
     "in_junction": false,
     "center": [[x,y],...], "left": [[x,y],...], "right": [[x,y],...]}
  ],
  "reference_lines": [{"road_id": "1", "points": [[x,y],...]}],   # optional
  "polylines": [                      # polyline representation (LCTGen / Waymo-style maps)
    {"kind": "lane_center|road_edge|road_line|crosswalk|stop_line", "points": [[x,y],...]}
  ],
  "agents": [                         # optional
    {"x": 0, "y": 0, "heading": 0.0, "length": 4.5, "width": 2.0,
     "role": "ego|vehicle|pedestrian|cyclist", "trajectory": [[x,y],...]}
  ],
  "annotation": "free text drawn under the panel (e.g. LCTGen 6-D map descriptor)",
  "checks": {"check_name": {"pass": true, "detail": "..."}}      # optional, from validate_xodr.py
}
```

Either `lanes` (polygon maps) or `polylines` (polyline maps) may be empty; the
renderer draws whichever is present with the same palette, line weights, scale
bar and 300-dpi PNG+PDF output. `render_common.render_grid` lays out
prompts (rows) x seeds (columns).

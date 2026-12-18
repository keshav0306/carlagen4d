# Appearance control: easy scenarios on stock towns

Each easy scenario (ego path and every actor's path, motion spec, triggers and stops) is transplanted onto a stock
CARLA junction with the same local topology, so only the map's appearance changes.

| file | what it does |
|---|---|
| `transplant.py` | expresses every path point relative to the ego's junction (arm, lane rank, with/against lane, distance from the junction, lateral offset; or position along a junction connector) and re-places it on a stock junction whose arms match by direction and lane count; validates by recomputing lane features on the stock map |
| `search.py` | step 1: tries every junction x approach arm of Town01-07 and Town10HD, ranks placements (lane-feature agreement, arm count, path shape, path length) into `matches.json` |
| `build.py` | step 2: writes the chosen placements (`CHOSEN`) as episodes + side-by-side figures and `jobs_stock.json` |
| `st_common.py` | map loading and route-planner helpers |
| `episodes/` | the five released replicas (`foreground.json`, `episode.json`; the map is the stock town itself) |
| `jobs_stock.json`, `jobs_generated.json` | the two arms (seed 0) |
| `run.sh` | runs both arms with `--lights-green --keep-scenario` for the camera agents |

search.py / build.py need only the CARLA Python API (no server). To run the control:
```bash
LANES="3800:0:<roach lane>" bash run.sh                 # default agents: tfpp interfuser cilrs lbc
python ../../../../tables/tab_supp_q2_stock.py \
    --generated $CARLAGEN4D_OUT/policy_benchmark/stock_towns/runs/generated \
    --stock     $CARLAGEN4D_OUT/policy_benchmark/stock_towns/runs/stock
```
Traffic lights are forced green in both arms because the stock towns carry many more signals than the generated
maps, and legal waiting at red lights would otherwise trip the 30 s blocked cutoff.

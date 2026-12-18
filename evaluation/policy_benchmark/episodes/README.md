# Benchmark episodes

The 15 held-out generated maps, one episode each, named `<category>_<map id>_<episode id>`:
5 `easy`, 5 `junction` (multi-arm hubs), 5 `elevation` (ramps, hills, a corkscrew).

Each directory holds
- `map.xodr` — the generated OpenDRIVE map,
- `foreground.json` — the scenario: ego route and every scripted actor's path and motion spec,
- `episode.json` — map id, category, scenario category and the scenario prompt.

**Background bundles.** Camera and LiDAR agents are evaluated with the map's generated background composited
into their sensors (`--background`). Each bundle (`bg/`: `scene.blend`, `assets.npz`, `scene_params.json`,
`bg.json`; about 45 MB per map, about 700 MB in total) is distributed separately with the data release. Put them at
`$CARLAGEN4D_BG_DIR/<episode name>/` (default `$CARLAGEN4D_DATA/policy_benchmark/backgrounds/`), or at
`<episode dir>/bg/`. Without a bundle, `harness/bg_assets.py` rebuilds it from the map's background-agent record
(`$CARLAGEN4D_BG_RECORDS/<map id>/gen_record.json`) and the asset library. Roach needs no bundle.

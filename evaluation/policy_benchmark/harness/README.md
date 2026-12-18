# Evaluation harness

One closed-loop episode = one CARLA 0.9.15 server + `eval_harness.py`: load the generated map (or a stock town),
bake its BEV raster, replay the episode's scripted actors from `foreground.json`, drive the agent along the ego's
route, write metrics and trajectories. Every agent is reached only through `agent_base.EvalAgent`.

| file | role |
|---|---|
| `agent_base.py` | the agent contract: sensor-spec, route and sensor-data formats |
| `agent_registry.py` | the seven agents: adapter, Python env, rendering yes/no |
| `agent_client.py`, `agent_server.py` | run an adapter in-process or in its own env over a unix socket |
| `eval_harness.py` | one episode (map, raster, replay, sensors, optional background compositing, metrics) |
| `run_episode.py` | start a private CARLA server (rendering only if needed), run the harness, stop the server |
| `sweep.py` | a jobs file over parallel lanes (`port:gpu:roach_repo`), resumable |
| `carla_server.py` | per-port CARLA instances (hard-linked copies, so generated maps do not collide) |
| `episode_replay.py`, `ambient_traffic.py` | scenario replay around an externally driven ego; route building |
| `bake_map_assets.py` | load a generated `.xodr`; bake the BEV raster (`map_raster.h5`) |
| `make_novel_episode.py` | ego-only episode for a map without `foreground.json` |
| `bg_assets.py`, `bg_composite.py`, `blender_render_server.py`, `egl_device_shim/` | `--background`: render the map's generated background (buildings, vegetation, lane paint) in a persistent Blender EEVEE process and merge it with CARLA's camera images by depth; LiDAR rays are cast against the same meshes |
| `bench_env.py` | every location (third-party repos, checkpoints, Python envs, Blender) from environment variables |
| `make_roach_lanes.sh` | one Roach repo copy per lane (each episode bakes its raster into the repo) |
| `shims/hydra` | stand-in for the one hydra call carla_gym makes |

Setup: `pip install -r requirements.txt`; set `CARLA_ROOT` (and the variables in `bench_env.py` if the defaults
do not fit). For `--background`: Blender 4.1 (`BLENDER_BIN`), and optionally build the EGL device shim so
Blender renders on the lane's GPU: `gcc -shared -fPIC -O2 -o egl_device_shim/egl_device_shim.so egl_device_shim/egl_device_shim.c -ldl`.

One episode:
```bash
python run_episode.py --agent roach --port 3800 --gpu 0 --log /tmp/ep -- \
    --episode-dir ../episodes/easy_G01_E27 --out /tmp/ep_out --seed 0 \
    --ambient 0 --max-seconds 60 --blocked-seconds 30
```
Outputs in `--out`: `metrics.json`, `states.jsonl` (pose every 0.5 s), `route.json`, `map_raster.h5`,
optional `cam_pngs/`, `view_pngs/`, `debug.jsonl`. Lanes running at the same time need different ports and
different Roach repo copies.

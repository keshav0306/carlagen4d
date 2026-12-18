# Data collection

Expert data on both sources with the same expert and on-disk format (carla_garage's privileged
`DataAgent`: rgb / semantics / depth / lidar / boxes / measurements / bev_semantics), so models train on
either without conversion.

| script | what |
|---|---|
| `collect_hand_authored.py --split {train,val,test} --lanes gpu:port ...` | CARLA towns of the split; train/val use carla_garage's `data/lb1_split` routes, test uses `splits/test_routes/` |
| `collect_generated.py --split {train,val} --lanes gpu:port ...` | generated episodes whose map is in the split; background composited into camera and LiDAR |
| `collect_episode.py` | one generated episode (called by `collect_generated.py`) |
| `collect_buffer.py` | sensor buffer for driving the DataAgent without the leaderboard |
| `make_front_bev.py` | camera-visible BEV target `bev_front/` (50x50 m ahead, 0.5 m/px, unseen cells = 255) |
| `front_bev_mask.py` | visibility mask: FOV, background-mesh ray casting (generated) or depth camera (CARLA towns), vehicle shadows |
| `verify_dataset.py` | alignment / readability / split-coverage report |

## Requirements

* CARLA 0.9.15 (`CARLA_ROOT`); Town06/07 need the `AdditionalMaps_0.9.15` package.
* [carla_garage](https://github.com/autonomousvision/carla_garage) at commit
  `72f39a63423a5edef6904b1487e0360a64bcf445` (`CARLA_GARAGE`, default `third_party/carla_garage`), with two patches:
  `evaluation/policy_benchmark/third_party/patches/carla_garage_birdview.patch` (BEV raster drew only part of
  the lanes of generated maps and could hang on some) and `carla_garage_autopilot.patch` here (the command
  history never advanced on flat maps, so no turn command reached the labels).
  `git -C $CARLA_GARAGE apply <patch>`.
* The policy benchmark harness (`evaluation/policy_benchmark/harness`) for the CARLA server manager, scenario
  replay and background compositing; Blender 4.1 (`BLENDER_BIN`) for `--background`.
* `COLLECT_PY`: Python of the carla_garage environment (default: the current interpreter). Ports and GPU ids
  are given per lane; each lane runs its own CARLA server.

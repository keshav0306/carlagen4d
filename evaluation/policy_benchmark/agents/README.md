# Driving-agent adapters

Each file wraps one released driving agent behind the harness's `EvalAgent` interface
(`../harness/agent_base.py`: `setup`, `sensors`, `set_route`, `run_step`, `destroy`). Only our adapter code
is here; the agents themselves are cloned from upstream by `../third_party/setup_third_party.sh`.

| agent | adapter | runs in | input |
|---|---|---|---|
| Roach | `roach_adapter.py` (+ `_roach_common.py`) | harness env, in-process | privileged ground-truth BEV raster |
| CILRS | `cilrs_adapter.py` (+ `_roach_common.py`) | harness env, in-process | 1 wide front RGB + speed + route |
| LBC | `lbc_eval_adapter.py`, `lbc_agent.py` | harness env | 3 RGB + speed + route |
| TF++ (TransFuser++) | `tfpp_adapter.py` | harness env | front RGB + LiDAR + GNSS/IMU/speed |
| InterFuser | `interfuser_adapter.py` | own env (`$INTERFUSER_PY`), via `agent_server.py` | 3 RGB + LiDAR |
| UniAD, VAD | `b2d_adapter.py` (`UniADAgent`, `VADAgent`) | own env (`$B2D_PY`), via `agent_server.py` | 6 surround RGB |

`configs/` holds the Roach and CILRS agent configs (upstream files, W&B download disabled).

Our maps have geo-reference (0, 0). Agents that convert GPS with the stock towns' 49°N/8°E reference
(LBC, InterFuser, UniAD/VAD) are given positions from the world route and `data['_ego']` instead; TF++ is
given the map's own geo-reference. Everything else (preprocessing, networks, controllers) is the upstream code.

## Install

1. `bash ../third_party/setup_third_party.sh` — clones carla-roach, carla_garage, 2020_CARLA_challenge,
   InterFuser and Bench2DriveZoo at the commits we used, and applies `../third_party/patches/`
   (Roach: CARLA 0.9.15 map names / per-type vehicle labels / numpy and OpenCV API updates / dead-end traffic
   lights; carla_garage: BEV raster drawing that covers every lane of generated maps).
2. Harness env (Python 3.10): `pip install -r ../harness/requirements.txt` (see its header for CARLA/torch).
   Roach, CILRS, LBC and TF++ run here.
3. InterFuser env (Python 3.9, torch 2.4 + cu121, `numpy<1.24`, `opencv-python-headless<4.10`, easydict, imgaug,
   scikit-image), then `cd InterFuser/interfuser && python setup.py develop` (its timm fork). Set `INTERFUSER_PY`.
4. Bench2DriveZoo env: follow `Bench2DriveZoo/docs/INSTALL.md` (Python 3.8, torch 2.0.1 + cu118,
   `pip install -e .` to build its bundled mmcv). Pin `numpy==1.20.0` after installing nuscenes-devkit,
   and `open3d==0.16.0`, `Pillow==9.5.0`. Set `B2D_PY`. The registry sets `NUMBA_CPU_NAME=generic` for it.

## Checkpoints (`$CARLAGEN4D_CKPT`, override any path with the variable in brackets)

| agent | file | source |
|---|---|---|
| Roach | `roach/ckpt_11833344.pth` [`ROACH_CKPT`] | carla-roach W&B run `iccv21-roach/trained-models/1929isj0` |
| CILRS | `cilrs/ckpt_24.pth` [`CILRS_CKPT`] | carla-roach W&B run `iccv21-roach/trained-models/21trg553` (L_K+L_V+L_F(c), LeaderBoard) |
| LBC | `lbc/epoch=24.ckpt` [`LBC_CKPT`] | 2020_CARLA_challenge stage-2 image model `epoch=24.ckpt` (the repo's W&B link is no longer online; obtain the same file from a mirror) |
| TF++ | `tfpp/all_towns/` (`config.json` + `model_*.pth`) [`TFPP_PRETRAINED`] | carla_garage README, pretrained models, `all_towns` |
| InterFuser | `interfuser/interfuser.pth.tar` [`INTERFUSER_CKPT`] | released `interfuser.pth.tar` (the README link is no longer online; Kaggle mirror `yxccccc/interfuser-pretrain-weights`) |
| VAD | `bench2drive/vad_b2d_base.pth` [`VAD_CKPT`] | huggingface.co/rethinklab/Bench2DriveZoo |
| UniAD | `bench2drive/uniad_base_b2d.pth` [`UNIAD_CKPT`] | huggingface.co/rethinklab/Bench2DriveZoo |

## Adding an agent

Write `class MyAgent(EvalAgent)` here, register it in `../harness/agent_registry.py` (`python` = its env's
interpreter or `None` for in-process, `render=True` if it uses cameras/LiDAR), and smoke-test one episode with
`../harness/run_episode.py`.

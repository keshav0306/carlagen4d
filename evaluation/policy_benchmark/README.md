# Closed-loop policy benchmark

Seven released driving agents — Roach, CILRS, LBC, InterFuser, TF++ (TransFuser++), UniAD, VAD — driven closed-loop
in CARLA 0.9.15 on 15 held-out generated maps (5 easy, 5 junction, 5 elevation), one scenario episode per map,
three runs (seeds 0, 1, 2) per map. Scored by route completion (RC), driving score (DS = RC x infraction penalty)
and collisions, with episodes truncated where the ego leaves the drivable surface.

```
policy_benchmark/
  run_benchmark.sh   run agents x jobs over parallel lanes (resumable)
  harness/           episode runner, agent interface, CARLA server handling, scenario replay, background compositing
  agents/            adapters for the seven agents (+ install and checkpoint instructions)
  third_party/       setup_third_party.sh (upstream clones at fixed commits) and our patches to them
  episodes/          the 15 maps: map.xodr, foreground.json (scenario), episode.json
  jobs/              policies_15maps.json (one run per map), policies_15maps_3seeds.json (seeds 0-2)
  scoring/           re-scoring from saved trajectories (off-road truncation, forward-only progress)
  controls/          difficulty controls: stock_towns/, length_matched/, no_actors/
```

## Setup
1. CARLA 0.9.15 at `$CARLA_ROOT`; set `CARLAGEN4D_OUT` / `CARLAGEN4D_CKPT` / `CARLAGEN4D_DATA` (see `common/paths.py`).
2. `bash third_party/setup_third_party.sh`, then the Python envs and checkpoints in `agents/README.md`.
3. Background bundles for camera agents: `episodes/README.md`. Blender 4.1 at `$BLENDER_BIN`.
4. `bash harness/make_roach_lanes.sh 4` — one Roach repo copy per parallel lane.

## Run
```bash
LANES="3800:0:$CARLAGEN4D_OUT/roach_lanes/L1/repo 3820:1:$CARLAGEN4D_OUT/roach_lanes/L2/repo" bash run_benchmark.sh            # all 7 agents
LANES="3800:0:$CARLAGEN4D_OUT/roach_lanes/L1/repo" JOBS=jobs/policies_15maps.json bash run_benchmark.sh roach tfpp  # one run per map
```
Each lane is `port:gpu:roach_repo` (one CARLA server per lane). Results: `$CARLAGEN4D_OUT/policy_benchmark/runs/<agent>/<episode>_s<seed>/`.
Protocol, identical for all agents: no ambient traffic, 60 s simulated-time cap, end after 30 s stationary or on
leaving the road; camera/LiDAR agents see the composited map background (UniAD/VAD at half resolution).
The seed changes the blueprints drawn for generic scenario actors, the junction choices of the drive after the
scripted event, and the background noise; physics and agents are deterministic for a fixed seed.

## Tables
```bash
R=$CARLAGEN4D_OUT/policy_benchmark/runs
python ../../tables/tab_policies.py --runs $R                # mean ± std over runs, per agent and category
python ../../tables/tab_supp_q2_length.py --runs $R          # first 200 m of every route
python ../../tables/tab_supp_q2_traffic.py --with-actors $R --without-actors $CARLAGEN4D_OUT/policy_benchmark/no_actors/runs
python ../../tables/tab_supp_q2_stock.py --generated <...>/stock_towns/runs/generated --stock <...>/stock_towns/runs/stock
```
`--seeds 0` restricts tab_policies / length to the first run (e.g. for agents with a single run).

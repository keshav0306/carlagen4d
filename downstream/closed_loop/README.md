# Closed-loop evaluation of the trained policies

The `final_model.pt` checkpoints of `policy/` drive through the policy benchmark harness
(`evaluation/policy_benchmark/harness`) with one front camera placed as in training (FOV 110) and two PID
controllers (speed, steering) following the predicted waypoints. Protocol as in the benchmark: no ambient
traffic, scripted scenario actors, traffic lights cycling, 60 s per episode, blocked after 30 s without
progress. Held-out maps only: the generated validation maps and the hand-authored validation towns.

| file | what |
|---|---|
| `policy_adapter.py` | `MixPolicyAgent` (harness agent; checkpoint from `MIXPOLICY_CKPT`, optional `MIXPOLICY_UNSTICK=1`) |
| `build_val_town_episodes.py` | stock-town versions of the 15 benchmark scenarios on Town02/05 (`episodes_val_towns/`, 30 episodes). Run `--link-maps` once to copy the stock maps in; `--build` regenerates them with the foreground agent |
| `make_jobs.py` | episode lists: benchmark episodes on generated val maps; stock-town scenario versions on the val towns |
| `run_closed_loop.sh <policy runs> <out> <port:gpu> ...` | all mixes x seeds on both map sets; `UNSTICK=1` = controller check (seed 0) |
| `score.py <out>` | route completion (off-road truncation + forward-only matcher, from the benchmark scoring) and collisions per km driven -> `<out>/scored.json` |

The `mixpolicy` agent is registered in `evaluation/policy_benchmark/harness/agent_registry.py`.

Table: `tables/tab_supp_q3_closedloop.py --scored <out>/scored.json`.

# Scenario-actor control

The 15 benchmark episodes with every non-ego actor removed; map, background, ego route, seed (0) and flags
unchanged.

```bash
python make_episodes.py          # -> $CARLAGEN4D_OUT/policy_benchmark/no_actors/{episodes/, jobs_no_actors.json}
LANES="3800:0:<roach lane>" bash run.sh                 # default agents: roach cilrs tfpp lbc interfuser
python ../../../../tables/tab_supp_q2_traffic.py \
    --with-actors    $CARLAGEN4D_OUT/policy_benchmark/runs \
    --without-actors $CARLAGEN4D_OUT/policy_benchmark/no_actors/runs
```
`make_episodes.py` keeps only the ego in `foreground.json` and symlinks `map.xodr`, `episode.json` (and `bg/` if
present) to the original episode; the episode directories keep the original names, so the same background
bundles are found.

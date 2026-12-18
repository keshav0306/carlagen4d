# Difficulty controls

Three controls test whether the gap between map categories comes from the maps' road structure or from factors
that are not matched across categories. Each changes one factor and keeps everything else (agents, flags,
scoring) as in the benchmark.

| control | factor | what is run | table script |
|---|---|---|---|
| `stock_towns/` | appearance | the 5 easy scenarios transplanted onto matching stock-town junctions, vs the originals; lights forced green in both arms | `tables/tab_supp_q2_stock.py` |
| `length_matched/` | route length | nothing new: every benchmark run re-scored over the first 200 m of its route | `tables/tab_supp_q2_length.py` |
| `no_actors/` | scenario actors | the 15 episodes with every non-ego actor removed | `tables/tab_supp_q2_traffic.py` |

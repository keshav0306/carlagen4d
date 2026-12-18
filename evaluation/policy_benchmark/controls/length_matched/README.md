# Route-length control

No new runs: every benchmark run is re-scored over the first H metres of its route
(`scoring/rescore.py`, `score_run(run_dir, horizon=H)`): RC over min(H, goal), and only infractions before the
ego first reached that point count. Routes shorter than H are scored over their full length.

```bash
python ../../../../tables/tab_supp_q2_length.py --runs $CARLAGEN4D_OUT/policy_benchmark/runs --horizon 200
python bootstrap_ci.py --runs $CARLAGEN4D_OUT/policy_benchmark/runs      # route-level bootstrap CIs
```
`bootstrap_ci.py`: resamples routes within each category (the same draw for every agent) and reports 95%
bootstrap and t-intervals for the category means and for the junction - easy and elevation - easy contrasts, at
the full route, 200 m and 100 m.

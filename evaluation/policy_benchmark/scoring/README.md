# Scoring

All policy-benchmark tables score runs from the files the harness writes (`states.jsonl`, `route.json`,
`map_raster.h5`, `metrics.json`); nothing is re-simulated.

| file | what it does |
|---|---|
| `rescore.py` | `score_run(run_dir, horizon=None)`: off-road truncation, forward-only route progress, RC and DS (and RC/DS over the first `horizon` metres). CLI: per-agent means for a runs root |
| `onroad.py` | is a position on the drivable surface, from the map's road raster (grown by 1.5 m, 2 consecutive off-road samples end the run) |
| `audit_rc.py` | compares the harness's online route completion with the progress the agent can actually claim, per run |

```bash
python rescore.py --runs $CARLAGEN4D_OUT/policy_benchmark/runs --horizon 200 --json rows.json
python audit_rc.py --runs $CARLAGEN4D_OUT/policy_benchmark/runs
```
Runs roots are laid out as `<root>/<agent>/<episode>_s<seed>/`. Runs that ended with an agent error (e.g. an
out-of-memory crash) are skipped; delete their directory and re-run the sweep to fill them in.

# Prompts

`map_eval_250.jsonl`: the 250 road-network prompts used for map-generation evaluation, one JSON object per line:
`{"id": ..., "set": ..., "prompt": ...}`.

| Set | Prompts | Ids | Description |
|---|---|---|---|
| `base` | 87 | `A01`–`A20`, `G01`–`G20`, `H01`–`H05`, `S01`–`S10`, `T01`–`T32` | the base prompt suite, grouped by map family |
| `ordinary` | 50 | `r001`–`r050` | everyday road layouts |
| `novel` | 100 | `n001`–`n100` | topologies outside the base families |
| `complex` | 13 | `c001`–`c013` | large networks combining several structures |

`subset30.json`: the 30-prompt subset (8 base, 7 ordinary, 8 novel, 7 complex) used for the cost,
matched-budget, road-representation and open-weight-model experiments.

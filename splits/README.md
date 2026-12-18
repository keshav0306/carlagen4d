# Data splits

`data_mixing.json` defines the map-level train / val / test splits used for the training-data experiments
(RGB-to-BEV segmentation and the driving policy). Splitting is by map, never by route: routes on the same map
share its layout, so a route-level split would leak road geometry between splits.

| Split | Hand-authored CARLA towns | Generated maps |
|---|---|---|
| train | Town01, Town03, Town04 | 39 maps |
| val   | Town02, Town05 | 8 maps |
| test  | Town06, Town07, Town10HD | — |

- **train**: all training data mixes draw from these maps only.
- **val**: checkpoint selection and model development.
- **test**: held-out towns never used for training or model selection. The 32 test routes are in
  `test_routes/ControlLoss/` (16 on Town10HD from the CARLA leaderboard route set, 8 each on Town06 and Town07
  generated with `make_test_routes.py` to match their length distribution).

Generated-map ids refer to the generated scenarios released with the dataset.
The training mixes (hand-authored only, matched size, all data, generated only) are defined in
`downstream/` and read this file.

# Transfer to photorealistic video (Cosmos-Transfer2.5)

A simulated episode is translated to photorealistic video with NVIDIA Cosmos-Transfer2.5 (2B), conditioned on
the simulator's own semantic segmentation and a single appearance prompt: actors and road geometry carry
over, only appearance is resynthesised.

| file | what |
|---|---|
| `make_seg_control.py` | CARLA segmentation frames (tag ids, e.g. a collected route's `semantics/`) -> CityScapes-coloured 93-frame 1280x720 control clip at 29 fps, matching RGB clip, and `spec.json` (seg control, weight 1.0, guidance 3, seed 2025) |
| `run_transfer.sh <spec.json> ... <out>` | runs the upstream `examples/inference.py` unchanged (`--disable-guardrails`) |
| `side_by_side.py` | simulator clip above the translated clip (one column = one frame before/after), optional caption |

```bash
python make_seg_control.py --seg-dir <route>/semantics --rgb-dir <route>/rgb --start 40 --out clips/ep1
COSMOS_REPO=/path/to/cosmos-transfer2.5 bash run_transfer.sh clips/ep1/spec.json outputs/transfer
python side_by_side.py --top clips/ep1/rgb.mp4 --bottom outputs/transfer/ep1.mp4 --out ep1_rgb_vs_transfer.mp4
```

## Installing Cosmos-Transfer2.5 (not vendored)

```bash
git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5.git
cd cosmos-transfer2.5 && git checkout 2ff49d0717af02057ae79bc75c00fbff9da1b4e7
git lfs pull
uv sync --extra=cu128          # see docs/setup.md of that repo
```

Weights (`nvidia/Cosmos-Transfer2.5-2B`, seg control, plus the tokenizer and text encoder it lists) are
downloaded from Hugging Face on first run; accept the model licences there and `export HF_TOKEN=...`.
A 93-frame 720p clip with 35 denoising steps needs one large-memory GPU (80 GB class).

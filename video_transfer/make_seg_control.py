"""Build the Cosmos-Transfer2.5 segmentation control clip (and spec) for one simulated episode.

Input: a directory of CARLA semantic-segmentation frames, either raw tag ids (the red channel / single
channel PNGs that carla_garage writes to <route>/semantics/) or frames already coloured with CARLA's
CityScapes palette. Output, in --out:
    seg_control.mp4   the control: CityScapes-coloured segmentation, --frames frames at --fps, 1280x720
    rgb.mp4           the matching simulator RGB clip (if --rgb-dir is given), for side-by-side figures
    spec.json         the inference spec for cosmos-transfer2.5 examples/inference.py (seg control only)

    python make_seg_control.py --seg-dir <route>/semantics --rgb-dir <route>/rgb --start 40 --out <dir>/<name>
Then: bash run_transfer.sh <dir>/<name>/spec.json <out dir>
"""
import argparse
import json
import os

import cv2
import numpy as np

# CARLA 0.9.15 semantic tags -> CityScapes palette (RGB), as in carla.ColorConverter.CityScapesPalette
CITYSCAPES = {
    0: (0, 0, 0), 1: (128, 64, 128), 2: (244, 35, 232), 3: (70, 70, 70), 4: (102, 102, 156), 5: (190, 153, 153),
    6: (153, 153, 153), 7: (250, 170, 30), 8: (220, 220, 0), 9: (107, 142, 35), 10: (152, 251, 152),
    11: (70, 130, 180), 12: (220, 20, 60), 13: (255, 0, 0), 14: (0, 0, 142), 15: (0, 0, 70), 16: (0, 60, 100),
    17: (0, 80, 100), 18: (0, 0, 230), 19: (119, 11, 32), 20: (110, 190, 160), 21: (170, 120, 50), 22: (55, 90, 80),
    23: (45, 60, 150), 24: (157, 234, 50), 25: (81, 0, 81), 26: (150, 100, 100), 27: (230, 150, 140), 28: (180, 165, 180),
}
LUT = np.zeros((256, 3), np.uint8)
for k, c in CITYSCAPES.items():
    LUT[k] = c[::-1]                                     # BGR for OpenCV

DEFAULT_PROMPT = ("A photorealistic dashcam view driving through a realistic urban road scene at dusk after rain, "
                  "wet asphalt reflecting traffic lights, realistic vehicles, road markings, sidewalks, trees, and buildings.")


def colourise(img):
    """Tag-id frame (HxW, or HxWx3/4 with the tag in the red channel as CARLA writes it) -> CityScapes BGR."""
    return LUT[img] if img.ndim == 2 else LUT[img[..., 2]]


def frames_of(d, ext):
    return sorted(os.path.join(d, n) for n in os.listdir(d) if n.lower().endswith(ext))


def write_clip(paths, out, size, fps, fn):
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        vw.write(cv2.resize(fn(img), size, interpolation=cv2.INTER_NEAREST))
    vw.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg-dir", required=True)
    ap.add_argument("--coloured", action="store_true", help="segmentation frames are already CityScapes-coloured")
    ap.add_argument("--rgb-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None, help="sample name (default: basename of --out)")
    ap.add_argument("--start", type=int, default=0, help="index of the first frame")
    ap.add_argument("--frames", type=int, default=93, help="clip length (93 = one cosmos-transfer2.5 chunk)")
    ap.add_argument("--step", type=int, default=1, help="use every k-th frame")
    ap.add_argument("--fps", type=float, default=29.0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--control-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=2025)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    seg = frames_of(a.seg_dir, ".png")[a.start::a.step][:a.frames]
    if len(seg) < a.frames:
        raise SystemExit(f"only {len(seg)} segmentation frames from index {a.start}; need {a.frames}")
    size = (a.width, a.height)
    ctrl = os.path.abspath(os.path.join(a.out, "seg_control.mp4"))
    write_clip(seg, ctrl, size, a.fps, (lambda x: x[..., :3]) if a.coloured else colourise)
    if a.rgb_dir:
        names = {os.path.splitext(os.path.basename(p))[0] for p in seg}
        rgb = [p for p in frames_of(a.rgb_dir, (".jpg", ".png")) if os.path.splitext(os.path.basename(p))[0] in names]
        write_clip(rgb, os.path.join(a.out, "rgb.mp4"), size, a.fps, lambda x: x[..., :3])
    spec = {"name": a.name or os.path.basename(os.path.normpath(a.out)), "prompt": a.prompt, "seed": a.seed,
            "video_path": ctrl, "guidance": a.guidance,
            "seg": {"control_path": ctrl, "control_weight": a.control_weight}}
    json.dump(spec, open(os.path.join(a.out, "spec.json"), "w"), indent=1)
    print("wrote", os.path.join(a.out, "spec.json"))


if __name__ == "__main__":
    main()

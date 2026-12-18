#!/usr/bin/env python
"""Build the ADAPT-format captioning dataset (TSV shards + h5 sensor files + COCO json + yaml) from the
generated-map clips of clips.py, following the row/format conventions of ADAPT's
src/prepro/{tsv_preproc_BDDX.py, create_image_frame_tsv.py} and src/datasets/vision_language_tsv.py.
Captions (narration + reasoning) come from the simulator's logged state (captioning.py).

    python build_dataset.py [--out $CARLAGEN4D_OUT/downstream/adapt/dataset]
"""
from __future__ import annotations

import base64
import json
import os
import sys

import cv2
import h5py
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clips import enumerate_clips, load_measurements, frame_image_path, S  # noqa: E402
from captioning import caption_clip  # noqa: E402

OUT_ROOT = os.path.join(S.DOWNSTREAM_OUT, "adapt", "dataset")
RESIZE_SHORT_SIDE = 256  # matches create_image_frame_tsv.py's BDD-X convention
JPEG_QUALITY = 87


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def tsv_writer(rows, tsv_path):
    """Same on-disk format as src/utils/tsv_file_ops.py::tsv_writer (writes
    matching .lineidx / .lineidx.8b so the repo's own TSVFile reader works),
    reimplemented here so this script has no import-time dependency on the
    ADAPT repo (keeps the converter runnable standalone)."""
    ensure_dir(os.path.dirname(tsv_path))
    lineidx_path = os.path.splitext(tsv_path)[0] + ".lineidx"
    idx8b_path = lineidx_path + ".8b"
    idx = 0
    with open(tsv_path, "wb") as fp, open(lineidx_path, "w") as fpidx, open(idx8b_path, "wb") as fp8b:
        for row in rows:
            enc = [v if isinstance(v, bytes) else str(v).encode() for v in row]
            line = b"\t".join(enc) + b"\n"
            fp.write(line)
            fpidx.write(str(idx) + "\n")
            fp8b.write(idx.to_bytes(8, "little"))
            idx += len(line)


def encode_frame(path: str) -> tuple[bytes, int, int]:
    im = cv2.imread(path)
    h, w = im.shape[:2]
    short = min(h, w)
    r = RESIZE_SHORT_SIDE / short
    new_size = (round(w * r), round(h * r))
    resized = cv2.resize(im, new_size)
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    assert ok
    b64 = base64.b64encode(buf.tobytes())
    return b64, new_size[0], new_size[1]


def course_deg(theta_rad: float) -> float:
    return (np.degrees(theta_rad) + 360.0) % 360.0


def write_sensor_h5(img_key: str, frames: list[dict], out_dir: str):
    ensure_dir(out_dir)
    path = os.path.join(out_dir, f"{img_key}.h5")
    speed = np.array([f["speed"] for f in frames], dtype=np.float32)  # m/s, raw
    course = np.array([course_deg(f["theta"]) for f in frames], dtype=np.float32)  # deg [0,360)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("speed", data=speed)
        hf.create_dataset("course", data=course)


def dump_coco_format(caption_rows, out_path):
    annotations, images = [], []
    cap_id = 0
    for img_key, caps in caption_rows:
        for c in caps:
            annotations.append({
                "image_id": img_key, "action": c["action"], "justification": c["justification"], "id": cap_id,
            })
            cap_id += 1
        images.append({"id": img_key, "file_name": img_key})
    with open(out_path, "w") as fp:
        json.dump({"annotations": annotations, "images": images, "type": "captions",
                    "info": "CARLAGen4D -> ADAPT", "licenses": "n/a"}, fp)


def build_split(split: str):
    clips = enumerate_clips(split)
    n = len(clips)
    print(f"[{split}] {n} clips")

    img_rows = []
    cap_rows = []          # (img_key, [ {action, justification} ])
    coco_rows = []
    sensor_dir = os.path.join(OUT_ROOT, "processed_video_info")

    for i, c in enumerate(clips):
        img_key = c["clip_key"]
        frames = load_measurements(c["route"], c["frame_ids"])
        cap = caption_clip(frames, img_key)

        binaries, w, hgt = [], None, None
        for fid in c["frame_ids"]:
            b64, w, hgt = encode_frame(frame_image_path(c["route"], fid))
            binaries.append(b64)
        img_row = [img_key, json.dumps({"class": -1, "width": w, "height": hgt})] + binaries
        img_rows.append(img_row)

        caps = [cap]
        cap_rows.append([img_key, json.dumps(caps)])
        coco_rows.append((img_key, caps))

        write_sensor_h5(img_key, frames, sensor_dir)

        if (i + 1) % 200 == 0 or i == n - 1:
            print(f"  [{split}] {i + 1}/{n}")

    img_tsv_path = os.path.join(OUT_ROOT, f"{split}.img.tsv")
    cap_tsv_path = os.path.join(OUT_ROOT, f"{split}.caption.tsv")
    tsv_writer(img_rows, img_tsv_path)
    tsv_writer(cap_rows, cap_tsv_path)

    # caption linelist: (img_idx, cap_idx) pairs -- one caption per clip here
    linelist_path = os.path.join(OUT_ROOT, f"{split}.caption.linelist.tsv")
    with open(linelist_path, "w") as f:
        f.write("\n".join(f"{i}\t0" for i in range(n)))

    coco_path = os.path.join(OUT_ROOT, f"{split}_32frames_caption_coco_format.json")
    dump_coco_format(coco_rows, coco_path)

    yaml_path = os.path.join(OUT_ROOT, f"{split}_32frames.yaml")
    cfg = {
        "img": f"{split}.img.tsv",
        "caption": f"{split}.caption.tsv",
        "caption_linelist": f"{split}.caption.linelist.tsv",
        "composite": False,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f)

    print(f"[{split}] wrote {img_tsv_path} ({os.path.getsize(img_tsv_path) / 1e6:.1f} MB), "
          f"{cap_tsv_path}, {coco_path}, {yaml_path}, {n} sensor h5 files under {sensor_dir}/")


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT_ROOT)
    OUT_ROOT = ap.parse_args().out
    ensure_dir(OUT_ROOT)
    t0 = time.time()
    for split in ("train", "val"):
        build_split(split)
    print(f"Done in {time.time() - t0:.0f}s")

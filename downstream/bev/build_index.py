"""Index the camera-to-BEV frames of every split: (rgb/NNNN.jpg, bev_front/NNNN.png) pairs per route.

Route selection goes through splits/data_mixing.json (downstream/common/splits.py), so a frame's split is
decided by its map. Run data_collection/make_front_bev.py first.

    python build_index.py [--out $CARLAGEN4D_OUT/downstream/bev/index.json]
Keys: hand_train, hand_val, hand_test, generated_train, generated_val (generated_test if the split defines one).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from downstream.common import splits as S  # noqa: E402

DEFAULT_INDEX = os.path.join(S.DOWNSTREAM_OUT, "bev", "index.json")


def route_frames(route_dir):
    rgb_dir, bev_dir = os.path.join(route_dir, "rgb"), os.path.join(route_dir, "bev_front")
    if not (os.path.isdir(rgb_dir) and os.path.isdir(bev_dir)):
        return []
    rgb_ids = {f[:-4] for f in os.listdir(rgb_dir) if f.endswith(".jpg")}
    bev_ids = {f[:-4] for f in os.listdir(bev_dir) if f.endswith(".png")}
    return [(os.path.join(rgb_dir, i + ".jpg"), os.path.join(bev_dir, i + ".png")) for i in sorted(rgb_ids & bev_ids)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-root", default=S.HAND_ROOT)
    ap.add_argument("--generated-root", default=S.GEN_ROOT)
    ap.add_argument("--out", default=DEFAULT_INDEX)
    a = ap.parse_args()
    roots = {"hand": a.hand_root, "generated": a.generated_root}
    idx = {}
    for src in S.SOURCES:
        for split in S.SPLITS:
            if not (S.towns(split) if src == "hand" else S.generated_maps(split)):
                continue
            frames = []
            for rd in S.routes(src, split, roots[src]):
                frames.extend(route_frames(rd))
            idx[f"{src}_{split}"] = frames
            print(f"{src}_{split}: {len(frames)} frames", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(idx, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

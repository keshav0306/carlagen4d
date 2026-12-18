"""Build the driving-policy sample cache: every frame of every split with its 1/2/3 s future waypoints.

Route selection goes through splits/data_mixing.json. Keys: hand_train, hand_val, hand_test,
generated_train, generated_val.

    python build_cache.py [--out $CARLAGEN4D_OUT/downstream/policy/samples_cache.pkl]
"""
import argparse
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dataset import build_samples, split_routes  # noqa: E402
from downstream.common import splits as S  # noqa: E402

DEFAULT_CACHE = os.path.join(S.DOWNSTREAM_OUT, "policy", "samples_cache.pkl")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hand-root", default=S.HAND_ROOT)
    ap.add_argument("--generated-root", default=S.GEN_ROOT)
    ap.add_argument("--out", default=DEFAULT_CACHE)
    a = ap.parse_args()
    roots = {"hand": a.hand_root, "generated": a.generated_root}
    t0 = time.time()
    d = {}
    for src in S.SOURCES:
        for split in S.SPLITS:
            if not (S.towns(split) if src == "hand" else S.generated_maps(split)):
                continue
            d[f"{src}_{split}"] = build_samples(split_routes(src, split, roots[src]), src)
            print(f"{src}_{split}: {len(d[f'{src}_{split}'])} samples", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(d, f)
    print(f"wrote {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

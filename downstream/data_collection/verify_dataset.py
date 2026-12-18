"""Verify the collected downstream data: completeness, per-frame alignment, label validity, split coverage.

For every route of every source (hand-authored, generated) and split (train / val / test):
  * frame-index alignment: the same frame ids must exist in rgb, bev_semantics (and bev_front) and measurements
  * readability + shape of a sample of frames, the BEV class histogram, required measurement keys
  * which towns / generated maps of splits/data_mixing.json actually have data
Writes <out>/report.json and prints a per-split summary.

    python verify_dataset.py --out $CARLAGEN4D_OUT/downstream/data_report
"""
import argparse
import collections
import gzip
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from downstream.common import splits as S  # noqa: E402

SAMPLE_PER_ROUTE = 3
MEAS_KEYS = ('steer', 'throttle', 'brake', 'speed', 'command', 'target_point', 'ego_matrix')


def ids(d, ext):
    if not os.path.isdir(d):
        return set()
    return {n.split('.')[0] for n in os.listdir(d) if n.endswith(ext)}


def check_route(rd):
    rgb_i, bev_i = ids(f'{rd}/rgb', '.jpg'), ids(f'{rd}/bev_semantics', '.png')
    mea_i, front_i = ids(f'{rd}/measurements', '.json.gz'), ids(f'{rd}/bev_front', '.png')
    rec = {'dir': rd, 'n_rgb': len(rgb_i), 'n_bev': len(bev_i), 'n_meas': len(mea_i), 'n_bev_front': len(front_i),
           'aligned': len(rgb_i & bev_i & mea_i)}
    bad, cls = [], collections.Counter()
    common = sorted(rgb_i & bev_i & mea_i)
    for fid in random.sample(common, min(SAMPLE_PER_ROUTE, len(common))):
        r = cv2.imread(f'{rd}/rgb/{fid}.jpg')
        b = cv2.imread(f'{rd}/bev_semantics/{fid}.png', cv2.IMREAD_UNCHANGED)
        if r is None or b is None:
            bad.append(fid)
            continue
        rec['rgb_shape'], rec['bev_shape'] = list(r.shape), list(b.shape)
        cls.update(np.unique(b).tolist())
        try:
            with gzip.open(f'{rd}/measurements/{fid}.json.gz') as fh:
                m = json.load(fh)
            missing = [k for k in MEAS_KEYS if k not in m]
            if missing:
                rec.setdefault('missing_meas_keys', sorted(set(rec.get('missing_meas_keys', []) + missing)))
        except Exception as exc:
            bad.append(f'{fid}:meas:{type(exc).__name__}')
    rec['unreadable'] = bad
    rec['bev_classes'] = sorted(cls)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--hand-root', default=S.HAND_ROOT)
    ap.add_argument('--generated-root', default=S.GEN_ROOT)
    ap.add_argument('--out', default=os.path.join(S.DOWNSTREAM_OUT, 'data_report'))
    a = ap.parse_args()
    random.seed(0)
    os.makedirs(a.out, exist_ok=True)
    roots = {'hand': a.hand_root, 'generated': a.generated_root}
    report = {'routes': [], 'summary': {}}
    for src in S.SOURCES:
        for split in S.SPLITS:
            want = S.towns(split) if src == 'hand' else S.generated_maps(split)
            if not want:
                continue
            rds = S.routes(src, split, roots[src])
            c = collections.Counter()
            groups = collections.Counter()
            for rd in rds:
                rec = check_route(rd)
                rec.update(source=src, split=split, group=S.route_group(rd, src))
                report['routes'].append(rec)
                c['routes'] += 1
                c['frames'] += rec['n_rgb']
                c['aligned'] += rec['aligned']
                c['bev_front'] += rec['n_bev_front']
                c['unreadable'] += len(rec['unreadable'])
                groups[rec['group']] += rec['n_rgb']
            missing = sorted(set(want) - set(groups))
            report['summary'][f'{src}/{split}'] = dict(c, frames_per_map=dict(groups), maps_without_data=missing)
            print(f'{src:9s} {split:5s} routes {c["routes"]:4d}  frames {c["frames"]:6d}  aligned {c["aligned"]:6d}  '
                  f'bev_front {c["bev_front"]:6d}  unreadable {c["unreadable"]}  maps without data: {missing or "-"}')
    json.dump(report, open(os.path.join(a.out, 'report.json'), 'w'), indent=1)
    print('per-route report:', os.path.join(a.out, 'report.json'))


if __name__ == '__main__':
    main()

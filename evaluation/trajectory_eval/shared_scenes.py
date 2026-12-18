#!/usr/bin/env python
"""Trajectory metrics restricted to the prompts that BOTH methods execute successfully.

Reads the per-method outputs of tally.py (<root>/<method>/evaluation/trajectory_metrics.json
and <root>/<method>/evaluation/final/summary.json) and writes, for every metric, the mean
and a 95% percentile bootstrap CI (10,000 resamples over prompts, numpy default_rng(0)) on
the shared prompt set and on each method's own success set, plus pooled (micro) collision
and heading-discontinuity rates on the shared set.

    python shared_scenes.py --root $CARLAGEN4D_OUT/trajectory_eval --out shared_scenes.json
"""
import argparse, json, os, re, sys, collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from common import paths  # noqa: E402


def boot(x, seed=0, B=10000):
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return {'n': 0, 'mean': None, 'median': None, 'ci95': None}
    return {'n': len(v), 'mean': float(np.mean(v)), 'median': float(np.median(v)), 'ci95': boot(v)}


def overlap(a, b):
    if a is None or b is None:
        return None
    return not (a[1] < b[0] or b[1] < a[0])


def shared_scenes(root, f):
    tm, fin = {}, {}
    for m in ('ours', 'ttsg'):
        tm[m] = {r['prompt_id']: r for r in json.load(open(f'{root}/{m}/evaluation/trajectory_metrics.json'))['per_prompt']}
        # judge-based scores live in final/summary.json per_prompt (same prompt_ids)
        fin[m] = {r['prompt_id']: r for r in json.load(open(f'{root}/{m}/evaluation/final/summary.json'))['per_prompt']}
    ok = {m: sorted(p for p, r in tm[m].items() if r['status'] == 'ok') for m in tm}
    shared = sorted(set(ok['ours']) & set(ok['ttsg']))
    metrics = ['overall_collision', 'ego_actor_collision', 'actor_actor_collision', 'heading_discontinuity_rate',
               'motion_fidelity', 'scene_geometry_alignment', 'holistic_score']

    def val(m, p, k):
        r = fin[m].get(p, {}) if k in ('motion_fidelity', 'scene_geometry_alignment', 'holistic_score') else tm[m][p]
        return r.get(k)

    res = {'schema_per_prompt_trajectory_metrics': sorted(next(iter(tm['ttsg'].values())).keys()),
           'success_rule': "status == 'ok' in trajectory_metrics.json per_prompt (failed rows have status 'failed' + failure_reason and no metric fields)",
           'n_prompts': {m: len(tm[m]) for m in tm}, 'n_ok': {m: len(ok[m]) for m in ok},
           'ttsg_failure_reasons': dict(collections.Counter(re.sub(r'\d+', 'N', r.get('failure_reason', ''))[:90] for r in tm['ttsg'].values() if r['status'] != 'ok')),
           'shared_ids': shared, 'n_shared': len(shared),
           'ours_ok_superset_of_ttsg_ok': set(ok['ttsg']) <= set(ok['ours']),
           'notes': ['heading_discontinuity_rate is in PERCENT (discontinuities / transitions * 100), as in the source file.',
                     'motion_fidelity/scene_geometry_alignment/holistic_score come from evaluation/final/summary.json per_prompt (same prompt_ids); the others from trajectory_metrics.json.',
                     'actor_actor_collision is null for prompts with no actor-actor pair; n counts only non-null prompts.',
                     'Bootstrap: percentile, 10000 resamples over prompts, numpy default_rng(0).'],
           'metrics': {}}
    for k in metrics:
        e = {}
        for m in ('ours', 'ttsg'):
            e[m] = {'shared': stats([val(m, p, k) for p in shared]),
                    'own_full_success_set': stats([val(m, p, k) for p in ok[m]])}
        o, t = e['ours']['shared'], e['ttsg']['shared']
        e['shared_ci_overlap'] = overlap(o['ci95'], t['ci95'])
        e['shared_mean_diff_ours_minus_ttsg'] = None if o['mean'] is None or t['mean'] is None else o['mean'] - t['mean']
        res['metrics'][k] = e
    # pooled (micro) rates on shared subset, bootstrap over prompts
    micro = {}
    for k, (num, den) in {'overall_collision': ('colliding_pairs', 'pair_count'),
                          'ego_actor_collision': ('colliding_ego_pairs', 'ego_pair_count'),
                          'heading_discontinuity_rate_pct': ('heading_discontinuities', 'heading_transitions')}.items():
        micro[k] = {}
        for m in ('ours', 'ttsg'):
            N = np.array([tm[m][p][num] for p in shared], float); D = np.array([tm[m][p][den] for p in shared], float)
            sc = 100 if 'pct' in k else 1
            pt = float(N.sum() / D.sum() * sc) if D.sum() else None
            rng = np.random.default_rng(0); idx = rng.integers(0, len(shared), size=(10000, len(shared)))
            dd = D[idx].sum(1); nn = N[idx].sum(1); ok_ = dd > 0
            r = nn[ok_] / dd[ok_] * sc
            micro[k][m] = {'numerator': int(N.sum()), 'denominator': int(D.sum()), 'rate': pt,
                           'ci95': [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}
        micro[k]['ci_overlap'] = overlap(micro[k]['ours']['ci95'], micro[k]['ttsg']['ci95'])
    res['pooled_micro_on_shared'] = micro
    json.dump(res, open(f, 'w'), indent=1)
    print('wrote', f, '| shared prompts:', len(shared))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("TRAJ_EVAL_OUT", os.path.join(paths.OUT, "trajectory_eval")))
    ap.add_argument("--out", default=None, help="default: <root>/shared_scenes.json")
    a = ap.parse_args()
    shared_scenes(a.root, a.out or os.path.join(a.root, "shared_scenes.json"))


if __name__ == "__main__":
    main()

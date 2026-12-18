"""Expert data on the hand-authored CARLA towns, one split at a time, for the data-mixing experiments.

Pairs with the generated-map data (collect_generated.py): same expert (carla_garage
leaderboard_autopilot + DataAgent), same on-disk format (rgb / bev_semantics / semantics / depth /
lidar / boxes / measurements), so a model trains on both without any conversion.

The towns of each split come from splits/data_mixing.json (a town is only ever in one split):
    train / val : routes are carla_garage's own training routes, data/lb1_split/<scenario>/<Town>_*.xml
    test        : splits/test_routes/<scenario>/<Town>_*.xml (ControlLoss routes on Town06/07/10HD;
                  Town06/07 need CARLA's AdditionalMaps package)

One CARLA boot per route, run over lanes "gpu:port". Resumable: a route whose output directory already
holds measurements is skipped.

    python collect_hand_authored.py --split train --lanes 0:3900 1:3920
    python collect_hand_authored.py --split val   --lanes 0:3900 --scenarios ControlLoss
    python collect_hand_authored.py --split test  --lanes 0:3900
"""
import argparse
import glob
import json
import os
import queue
import random
import re
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from common import paths  # noqa: E402
from downstream.common import splits as S  # noqa: E402
from downstream.common import carla_env as CE  # noqa: E402


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def default_route_base(split):
    if split == 'test':
        return os.path.join(paths.SPLITS, 'test_routes')
    return os.path.join(CE.CARLA_GARAGE, 'data', 'lb1_split')


def routes_for(towns, base, scenarios=None):
    """Routes whose town is in `towns`, as (scenario, town, path), sorted."""
    out = []
    for scen in sorted(os.listdir(base)):
        if scenarios and scen not in scenarios:
            continue
        for f in sorted(glob.glob(os.path.join(base, scen, '*.xml'))):
            m = re.search(r'town="([^"]+)"', open(f).read())
            if m and m.group(1) in towns:
                out.append((scen, m.group(1), f))
    return out


def done(save, name):
    return bool(glob.glob(os.path.join(save, f'{name}*', 'measurements', '*.json.gz')) or
                glob.glob(os.path.join(save, '*', f'*{name}*', 'measurements', '*.json.gz')))


def collect_route(route, save_path, port, gpu, seed, wall_limit, log_dir):
    """Drive carla_garage's DataAgent along one route on a private CARLA server."""
    CS = CE.carla_server()
    os.makedirs(save_path, exist_ok=True)
    name = os.path.splitext(os.path.basename(route))[0]
    town = re.search(r'town="([^"]+)"', open(route).read()).group(1)
    ckpt = os.path.join(save_path, '_checkpoints', f'{name}.json')
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    server = CS.start(port, gpu, os.path.join(log_dir, f'{name}_carla.log'))
    cg = CE.CARLA_GARAGE
    t0 = time.time()
    try:
        env = dict(os.environ)
        env.update({
            'PYTHONPATH': ':'.join([os.path.join(cg, 'scenario_runner_autopilot'), os.path.join(cg, 'leaderboard_autopilot'),
                                    os.path.join(cg, 'team_code'), paths.CARLA_PYTHONAPI]),
            'CUDA_VISIBLE_DEVICES': str(gpu), 'PYTHONUNBUFFERED': '1', 'CARLA_ROOT': paths.CARLA_ROOT,
            'SCENARIO_RUNNER_ROOT': os.path.join(cg, 'scenario_runner_autopilot'),
            'LEADERBOARD_ROOT': os.path.join(cg, 'leaderboard_autopilot'),
            'CHALLENGE_TRACK_CODENAME': 'MAP', 'DEBUG_CHALLENGE': '0', 'DATAGEN': '1', 'TMP_VISU': '0',
            'SAVE_PATH': save_path, 'TOWN': town, 'REPETITION': '0', 'RESUME': '1',
        })
        tm_port = port + 50 + random.Random(port).randint(0, 40)
        cmd = [CE.COLLECT_PY, os.path.join(cg, 'leaderboard_autopilot', 'leaderboard', 'leaderboard_evaluator_local.py'),
               f'--port={port}', f'--traffic-manager-port={tm_port}', f'--traffic-manager-seed={seed}',
               f'--routes={route}', '--repetitions=1', '--track=MAP', f'--checkpoint={ckpt}',
               f"--agent={os.path.join(cg, 'team_code', 'data_agent.py')}", f'--agent-config={route}',
               '--debug=0', '--resume=1', '--timeout=600']
        with open(os.path.join(log_dir, f'{name}.log'), 'w') as fh:
            p = subprocess.Popen(cmd, cwd=cg, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=wall_limit)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                rc = 'wall_limit'
    finally:
        CS.kill_server(server)
    status = None
    if os.path.isfile(ckpt):
        recs = (json.load(open(ckpt)).get('_checkpoint') or {}).get('records') or []
        status = recs[0].get('status') if recs else None
    return {'route': name, 'town': town, 'returncode': rc, 'status': status, 'seconds': round(time.time() - t0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', choices=S.SPLITS, required=True)
    ap.add_argument('--lanes', nargs='+', required=True, help='gpu:port, e.g. 0:3900 1:3920')
    ap.add_argument('--routes', type=int, default=0, help='limit number of routes (0 = all)')
    ap.add_argument('--scenarios', nargs='*', default=None, help='limit to these scenario dirs')
    ap.add_argument('--towns', nargs='*', default=None, help='a subset of the split towns')
    ap.add_argument('--out', default=None, help=f'default {S.HAND_ROOT}/<split>')
    ap.add_argument('--route-base', default=None, help='<scenario>/<Town>_*.xml route dir; default per split (see above)')
    ap.add_argument('--timeout', type=int, default=3600, help='wall-clock limit per route (s)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()

    towns = S.towns(a.split)
    if a.towns:
        bad = set(a.towns) - set(towns)
        if bad:                                  # guard the split: never collect a val/test town into train
            raise SystemExit(f'{sorted(bad)} are not in the {a.split} split {towns}')
        towns = a.towns
    out_root = a.out or os.path.join(S.HAND_ROOT, a.split)
    log_root = os.path.join(S.DOWNSTREAM_OUT, 'logs', 'collect_hand_authored', a.split)
    rs = routes_for(towns, a.route_base or default_route_base(a.split), a.scenarios)
    jobs = []
    for scen, town, path in rs:
        name = os.path.splitext(os.path.basename(path))[0]
        save = os.path.join(out_root, scen)
        if done(save, name):
            continue
        jobs.append({'name': f'{scen}/{name}', 'route': path, 'save': save})
        if a.routes and len(jobs) >= a.routes:
            break
    log(f'{a.split}: {len(rs)} route(s) in {towns}, {len(jobs)} to collect -> {out_root}')
    if a.dry_run:
        for j in jobs[:20]:
            log('  ' + j['name'])
        return

    q = queue.Queue()
    for j in jobs:
        q.put(j)
    results = []

    def worker(gpu, port):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            ld = os.path.join(log_root, job['name'].split('/')[0])
            os.makedirs(ld, exist_ok=True)
            try:
                r = collect_route(job['route'], job['save'], port, gpu, a.seed, a.timeout, ld)
            except Exception as exc:                 # server failed to start etc.: record and go on
                r = {'route': job['name'], 'returncode': f'error: {exc}'}
            log(f"[{job['name']}] {r}")
            results.append(r)

    lanes = [(int(l.split(':')[0]), int(l.split(':')[1])) for l in a.lanes]
    ts = [threading.Thread(target=worker, args=lane) for lane in lanes]
    t0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    good = sum(1 for r in results if r.get('returncode') == 0)
    log(f'done: {good}/{len(results)} route(s) ok in {(time.time() - t0) / 60:.1f} min')
    os.makedirs(out_root, exist_ok=True)
    json.dump({'split': a.split, 'towns': towns, 'routes': results},
              open(os.path.join(out_root, 'collection_log.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

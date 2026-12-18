#!/usr/bin/env python3
"""LCTGen batch driver, parameterized (does not touch the 4-prompt demo run).
Usage: lctgen_run_manifest.py --prompts prompts/map_eval_250.jsonl --out map_eval_250 --seeds 0 [--limit N] [--start-id ID]
Per-prompt try/except so one bad sample (novel topology text, degenerate retrieval, NaN trajectory) can't
kill the batch; failures write ERROR.txt and are skipped in the summary.
"""
import sys, os, json, argparse, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lctgen_common import *
from verify_sample import verify

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--start-id")
a = ap.parse_args()

from prompt_io import load_prompts
PROMPTS = load_prompts(a.prompts)
if a.start_id:
    idx = next((i for i, p in enumerate(PROMPTS) if p["id"] == a.start_id), 0)
    PROMPTS = PROMPTS[idx:]
if a.limit:
    PROMPTS = PROMPTS[:a.limit]
OUT = os.path.join(RESULTS, a.out) if not a.out.startswith("/") else a.out
os.makedirs(OUT, exist_ok=True)


def main():
    cfg = load_gen_cfg()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_generator(cfg, dev)
    vecs, list_entries, raw_ids = load_map_library()
    llm = load_llm()
    print(f'[b1] map library: {len(raw_ids)} maps | {len(PROMPTS)} prompts x seeds {a.seeds} -> {OUT}', flush=True)

    ok, failed = 0, 0
    for pi, P in enumerate(PROMPTS):
        pdir = os.path.join(OUT, P['id']); os.makedirs(pdir, exist_ok=True)
        t0 = time.time()
        try:
            raw_path = os.path.join(pdir, 'llm_raw_reply.txt')
            if os.path.exists(raw_path):
                raw = open(raw_path).read()
            else:
                raw = llm.forward(P['prompt'])
                open(raw_path, 'w').write(raw)
            agents_vec, map_vec = parse_llm(raw)
            json.dump({'prompt': P['prompt'], 'agent_vectors': agents_vec, 'map_vector': map_vec,
                       'schema': schema_report(agents_vec, map_vec)},
                      open(os.path.join(pdir, 'structured_representation.json'), 'w'), indent=1)
            order = map_retrival(map_vec, vecs)
            dist_all = map_vec_distance(map_vec, vecs)

            for k in a.seeds:
                sdir = os.path.join(pdir, f'seed_{k}')
                if os.path.exists(os.path.join(sdir, 'checks.json')):
                    continue   # resume
                os.makedirs(sdir, exist_ok=True)
                midx = int(order[k])
                map_id = raw_ids[midx]
                batch = build_batch(cfg, list_entries[midx], agents_vec)
                scene = run_generator(model, batch, dev, seed=k)
                agents = scene_to_serializable(scene)
                polylines = batch_map_polylines(batch)
                center = batch['center'][0].cpu().numpy()
                center_segs = [c for c, m in zip(center, batch['center_mask'][0].cpu().numpy()) if m]

                sample = {
                    'prompt_id': P['id'], 'seed': k, 'category': P.get('category'),
                    'agent_vectors': agents_vec, 'requested_descriptor': map_vec,
                    'retrieved_map_id': map_id, 'retrieved_map_list_entry': list_entries[midx], 'retrieval_rank': k,
                    'retrieved_descriptor': vecs[midx].astype(int).tolist(),
                    'retrieval_weighted_L1': int(dist_all[midx]),
                    'agents': agents,
                }
                json.dump(sample, open(os.path.join(sdir, 'sample.json'), 'w'), indent=1)

                checks = verify(sample, center_segs, polylines, P.get('expect'))
                json.dump(checks, open(os.path.join(sdir, 'checks.json'), 'w'), indent=1)

                req_s = ' '.join(str(v) for v in map_vec); got_s = ' '.join(str(v) for v in sample['retrieved_descriptor'])
                ann = (f"req [{req_s}]  got [{got_s}]  L1={checks['descriptor_match']['L1']}  map={map_id} (rank {k})")
                scene_json = {
                    'name': f"lctgen_{P['id']}_s{k}", 'baseline': 'lctgen', 'prompt': P['prompt'], 'category': P.get('category'), 'seed': k,
                    'lanes': [], 'reference_lines': [], 'polylines': polylines,
                    'agents': [{'x': ag['x'], 'y': ag['y'], 'heading': ag['heading'], 'length': ag['length'], 'width': ag['width'],
                                'role': ag['role'], 'trajectory': ag['trajectory']} for ag in agents],
                    'annotation': ann,
                    'checks': {n: {'pass': c['pass'], 'detail': c['detail']} for n, c in checks.items()},
                }
                json.dump(scene_json, open(os.path.join(sdir, 'scene.json'), 'w'))
            ok += 1
            print(f"[b1] {pi+1}/{len(PROMPTS)} {P['id']}: ok ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            failed += 1
            open(os.path.join(pdir, 'ERROR.txt'), 'w').write(traceback.format_exc())
            print(f"[b1] {pi+1}/{len(PROMPTS)} {P['id']}: FAILED {e} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[b1] DONE ok={ok} failed={failed}", flush=True)


if __name__ == "__main__":
    main()

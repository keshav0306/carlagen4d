#!/usr/bin/env python3
"""ML-SceGen batch driver, parameterized. Usage:
  run_manifest.py --prompts prompts/map_eval_250.jsonl --out map_eval_250 --seeds 0 [--limit N] [--shard i/n]
Per-sample try/except (existing ml_scegen behaviour, unchanged); resumable from disk.
"""
import argparse, json, os, sys, time, traceback
ROOT = os.path.join(os.environ.get("CARLAGEN4D_OUT", "outputs"), "baselines", "ml_scegen")
os.environ.setdefault("ANTHROPIC_MODEL", "claude-sonnet-5")
os.environ.setdefault("LLM_TRACE_PATH", f"{ROOT}/llm_trace.jsonl")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common"))
import ml_scegen

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--limit", type=int)
ap.add_argument("--sets", nargs="+", help="prompt sets to run (base ordinary novel complex); default all")
ap.add_argument("--shard", help="i/n : 0-indexed shard i of n, round-robin over prompts")
a = ap.parse_args()

pfile = a.prompts if a.prompts.startswith("/") else f"{ROOT}/{a.prompts}"
from prompt_io import load_prompts
prompts = load_prompts(pfile, a.sets)
if a.limit:
    prompts = prompts[:a.limit]
if a.shard:
    i, n = (int(x) for x in a.shard.split("/"))
    prompts = prompts[i::n]
OUT = a.out if a.out.startswith("/") else f"{ROOT}/{a.out}"
os.makedirs(OUT, exist_ok=True)
print(f"[b2] {len(prompts)} prompts x seeds {a.seeds} -> {OUT}", flush=True)

ok, failed = 0, 0
for p in prompts:
    cache = None
    for s in a.seeds:
        out = f"{OUT}/{p['id']}/seed_{s}"
        t0 = time.time()
        if os.path.exists(f"{out}/scene.json") and os.path.exists(f"{out}/checks.json"):
            ok += 1; continue
        try:
            scene, checks, cache = ml_scegen.run_sample(p, s, out, stage1_cache=cache)
            from render_common import render_scene
            render_scene(scene, f"{out}/scene")
            ok += 1
            print(f"[b2] {p['id']}/s{s}: {'ALL_PASS' if checks['all_pass'] else 'SOME_FAIL'} ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            failed += 1
            os.makedirs(out, exist_ok=True)
            open(f"{out}/ERROR.txt", "w").write(traceback.format_exc())
            print(f"[b2] {p['id']}/s{s}: FAILED {e} ({time.time()-t0:.0f}s)", flush=True)
print(f"[b2] DONE ok={ok} failed={failed}", flush=True)

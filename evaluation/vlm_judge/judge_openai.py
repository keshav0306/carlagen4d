"""Re-judge the map-generation outputs with an OpenAI model, for a cross-provider check.

The main results are judged by claude-opus-5, and the generating agents default to
claude-sonnet-5, so one can ask whether the ordering is an artefact of one
vendor scoring its own family. This runs the *same* system prompt, the same structured facts
and the same rendered image through a different provider.

It deliberately does NOT go through anthropic_agent.BaseAgent: that class silently remaps an
unrecognised model id to claude-sonnet-5, so asking it for a GPT model would quietly return a
Claude judgement and fabricate the very comparison we are trying to make.

Credentials come from the environment: OPENAI_API_KEY, and optionally OPENAI_BASE_URL
(default https://api.openai.com/v1).
"""
import argparse, base64, io, json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

API = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"


def api_key():
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    if not k:
        raise SystemExit("set OPENAI_API_KEY")
    return k


def load_judge_bits():
    """Reuse judge.py's system prompt and fact extraction verbatim, so only the model differs."""
    import judge
    return judge.SYSTEM, judge.facts_for, judge.MAX_PX


def img_data_url(path, max_px):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_px:
        im.thumbnail((max_px, max_px), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def judge_one(model, key, system, facts_for, max_px, pid, method, prompt, row):
    facts = facts_for(row)
    png = row.get("render_png")
    head = (f"PROMPT (prompt id {pid}):\n{prompt}\n\n"
            f"STRUCTURED FACTS parsed from the produced map file:\n{json.dumps(facts, indent=1)}\n\n"
            + ("RENDERED MAP IMAGE follows." if png and os.path.isfile(png)
               else "NO IMAGE: the method produced no render."))
    content = [{"type": "text", "text": head}]
    if png and os.path.isfile(png):
        content.append({"type": "image_url", "image_url": {"url": img_data_url(png, max_px)}})
    body = {"model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": content}]}
    req = urllib.request.Request(
        API, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as r:
        resp = json.loads(r.read().decode())
    dt = time.time() - t0
    txt = (resp["choices"][0]["message"].get("content") or "").strip()
    try:
        parsed = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
    except Exception:
        parsed = {"parse_error": txt[:300]}
    return {"prompt_id": pid, "method": method, "scores": parsed, "facts": facts,
            "usage": resp.get("usage") or {}, "seconds": round(dt, 1), "model": model}


def load_rows(manifests=None):
    """The same manifest rows judge.py scores, keyed by prompt then method."""
    import judge
    rows = judge.PS.load_manifest(manifests or [judge.PS.MANIFEST])
    by = {}
    for r in rows:
        by.setdefault(r["prompt_id"], {})[r["method"]] = r
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5.6-sol")
    ap.add_argument("--sample", type=int, default=5,
                    help="number of real judgements to run (cost probe); 0 = all")
    ap.add_argument("--prompts-n", type=int, default=0,
                    help="stratified subset: pick N prompts across the families and judge "
                         "EVERY method on each, so the columns stay comparable")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: <eval root>/vlm_judge/results_openai.json")
    ap.add_argument("--reference", default=None,
                    help="the main judge's results (prompts/methods are taken from it); "
                         "default: <eval root>/vlm_judge/results_250.json")
    ap.add_argument("--manifest", nargs="+", help="manifest file(s); default: the main manifest")
    ap.add_argument("--full-n", type=int, default=1250,
                    help="size of the full run, used only to extrapolate cost")
    a = ap.parse_args()

    key = api_key()
    system, facts_for, max_px = load_judge_bits()
    import judge
    a.out = a.out or os.path.join(judge.OUT, "results_openai.json")
    a.reference = a.reference or os.path.join(judge.OUT, "results_250.json")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    by = load_rows(a.manifest)
    # The manifest rows carry only artefact paths -- the prompt text lives in a separate file,
    # exactly as judge.py loads it. Without this the judge scores a map against an empty prompt
    # and every adherence score collapses to 0.
    texts = judge.PS.prompt_texts()
    prev = json.load(open(a.reference))
    prompts = {r["prompt_id"] for r in prev}
    methods = sorted({r["method"] for r in prev})

    # stratify the probe across methods so the per-call cost is not measured on one method's
    # artefacts (they differ in how much structured-fact text they carry)
    # Spread the probe over both methods AND prompt families: the base/novel/ordinary/complex
    # sets differ a lot in prompt length and in how much structured-fact text their artefacts
    # carry, so measuring one prompt across five methods would misstate the mean.
    def family(pid):
        return ("complex" if pid.startswith("c") else
                "novel" if pid.startswith("n") else
                "ordinary" if pid.startswith("r") else "base")
    fams = sorted({family(p) for p in prompts})
    jobs, seen = [], set()
    for f in fams:
        for m in methods:
            cand = [p for p in sorted(prompts)
                    if family(p) == f and by.get(p, {}).get(m) and (p, m) not in seen]
            if cand:
                pid = cand[len(jobs) % len(cand)]
                jobs.append((pid, m)); seen.add((pid, m))
    if a.prompts_n:
        # proportional stratified draw over the families, then every method on each prompt:
        # a subset is only useful for checking the ORDERING if all methods see the same prompts
        import random
        rng = random.Random(a.seed)
        byfam = {}
        for pid in sorted(prompts):
            byfam.setdefault(family(pid), []).append(pid)
        total = sum(len(v) for v in byfam.values())
        chosen = []
        for f in sorted(byfam):
            k = max(1, round(a.prompts_n * len(byfam[f]) / total))
            chosen += rng.sample(byfam[f], min(k, len(byfam[f])))
        chosen = sorted(chosen)[:a.prompts_n]
        jobs = [(pid, m) for pid in chosen for m in methods if by.get(pid, {}).get(m)]
        print(f"stratified subset: {len(chosen)} prompts x {len(methods)} methods "
              f"= {len(jobs)} judgements")
        print("  per family:", {f: sum(1 for p in chosen if family(p) == f) for f in sorted(byfam)})
    elif a.sample:
        step = max(1, len(jobs) // a.sample)
        jobs = jobs[::step][:a.sample]

    import concurrent.futures as cf, threading
    out, lock = [], threading.Lock()
    if os.path.isfile(a.out):                      # resume: never pay twice for the same cell
        out = json.load(open(a.out))
        done = {(r["prompt_id"], r["method"]) for r in out}
        jobs = [j for j in jobs if j not in done]
        print(f"resuming: {len(done)} already judged, {len(jobs)} to go")

    def work(job):
        pid, m = job
        row = by[pid][m]
        prompt = texts.get(pid, "")
        if not prompt:
            print(f"  {pid:>5} {m:<16} SKIPPED: no prompt text", flush=True)
            return None
        for attempt in range(3):
            try:
                return judge_one(a.model, key, system, facts_for, max_px, pid, m, prompt, row)
            except Exception as e:
                if attempt == 2:
                    print(f"  {pid:>5} {m:<16} FAILED {type(e).__name__}: {str(e)[:110]}", flush=True)
                    return None
                time.sleep(2 ** attempt)

    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for rec in ex.map(work, jobs):
            if rec is None:
                continue
            u = rec["usage"]
            with lock:
                out.append(rec)
                json.dump(out, open(a.out, "w"), indent=1)   # checkpoint every result
            print(f"  {rec['prompt_id']:>5} {rec['method']:<16} "
                  f"in={u.get('prompt_tokens',0):>6} out={u.get('completion_tokens',0):>5} "
                  f"{rec['seconds']:>5.1f}s", flush=True)

    tin = sum((r['usage'] or {}).get('prompt_tokens', 0) for r in out)
    tout = sum((r['usage'] or {}).get('completion_tokens', 0) for r in out)
    n = len(out)
    if not n:
        raise SystemExit("no successful calls; nothing to extrapolate")
    print(f"\nsampled {n} real judgements with {a.model}")
    print(f"  mean input  {tin/n:8.0f} tokens")
    print(f"  mean output {tout/n:8.0f} tokens")
    print(f"  extrapolated to {a.full_n} judgements:")
    print(f"     input  {tin/n*a.full_n/1e6:7.2f} M tokens")
    print(f"     output {tout/n*a.full_n/1e6:7.2f} M tokens")
    print(f"  kept: {a.out} (reusable, not thrown away)")


if __name__ == "__main__":
    main()

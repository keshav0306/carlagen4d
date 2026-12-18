"""VLM-as-judge for text-to-map generation: scores each method's map against the prompt.

The judge sees TWO modalities per cell, because neither alone is sufficient:
  1. the rendered map image -- carries topology a human reads at a glance, but is a lossy
     picture whose scale/style differs per method;
  2. structured facts parsed from the produced .xodr (road/junction/lane counts, extent,
     elevation range, geometry primitives) -- exact, method-independent, and the thing a
     simulator actually consumes.
Scoring the image alone would reward pretty renders; scoring the file alone would miss
layout. The judge is also asked whether the two AGREE, which catches a render that flatters
a broken file.

Judgements are per (prompt, method) and independent -- no method sees another's output, so
there is no ordering bias to control for.
"""
import argparse, base64, io, json, os, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "map_eval"))
import prompt_set as PS  # noqa: E402

PS.paths.add_src_to_path()
from anthropic_agent import BaseAgent  # noqa: E402  (ANTHROPIC_API_KEY from the environment)

OUT = os.path.join(PS.EVAL_ROOT, "vlm_judge")
MODEL = os.environ.get("JUDGE_MODEL", "claude-opus-5")
ORDER = ["Ours", "ScenarioControl", "LCTGen", "ML-SceGen", "OmniTester"]
MAX_PX = 1100          # longest edge sent to the API; caps per-image input tokens

SYSTEM = """You are an expert evaluator of automatically generated road networks for driving simulation.

You will be given: (a) a natural-language prompt describing a road layout, (b) structured facts
parsed directly from the map file the method produced, and (c) a rendered image of that map.

Score on four axes, each an integer 0-5:
- prompt_adherence: does the map realise what the prompt asks for (counts of arms/lanes/streets,
  angles, spacing, stated distances)? Quantitative claims in the prompt are checkable against the
  structured facts -- use them.
- topology_correctness: are junctions, connectivity and road continuity sane and consistent with
  the described structure (as opposed to disconnected fragments or accidental extra junctions)?
- geometric_plausibility: is this drivable road geometry (sane lane widths, curvature, no
  degenerate or overlapping segments)?
- image_file_consistency: does the render agree with the structured facts? Score 5 when they tell
  the same story, low when the picture looks richer or poorer than the file supports.
- elevation_correctness: ONLY when the prompt makes a vertical claim (a climb, descent, grade,
  bridge/overpass/underpass, ramp, multi-level or sunken/raised structure, or an explicit height
  in metres). Judge it from the STRUCTURED FACTS, never from the image: every render here is
  top-down 2D, so a flat map and a correct 3D one look identical. Use elevation_range_m,
  elevation_span_m, max_gradient_pct and is_flat, and check them against the height the prompt
  asks for. A map with is_flat=true for a prompt that demands a grade separation scores 0.
  If the prompt makes NO vertical claim, return null for this field -- do not guess.

Be strict and comparative-free: judge only this one map against this one prompt. A map that is
a valid road network but does NOT match the prompt should score low on prompt_adherence even if
it scores high elsewhere. If the structured facts show an empty or trivial network, say so.

Reply with ONLY a JSON object, no prose outside it:
{"prompt_adherence": int, "topology_correctness": int, "geometric_plausibility": int,
 "image_file_consistency": int, "elevation_correctness": int or null,
 "prompt_has_vertical_claim": bool, "verdict": "<=25 words",
 "evidence": "<=40 words citing a specific number from the facts or a specific image feature"}"""


def xodr_facts(path):
    """Parse an OpenDRIVE file into the handful of facts a judge can actually check.
    Deliberately a plain XML parse rather than carla.Map: no simulator dependency, and it
    reports what the FILE says rather than what a loader manages to salvage from it."""
    try:
        root = ET.parse(path).getroot()
    except Exception as e:
        return {"parse_error": str(e)[:200]}
    roads = root.findall("road")
    juncs = root.findall("junction")
    lens, lanes, zs, prims, grades = [], [], [], {}, []
    for r in roads:
        try:
            L = float(r.get("length", 0))
            lens.append(L)
        except Exception:
            L = 0.0
        for g in r.findall("./planView/geometry"):
            for ch in list(g):
                prims[ch.tag] = prims.get(ch.tag, 0) + 1
        # OpenDRIVE elevation is a cubic a + b*s + c*s^2 + d*s^3 over each record. Reading `a`
        # alone gives the height at the record START, so a road that climbs within a single
        # record via b/c/d reports as perfectly flat -- which is exactly what happened on n057,
        # where a real -6..+6 m saddle was reported as [0, 0]. Evaluate both ends.
        evs = r.findall("./elevationProfile/elevation")
        for i, e in enumerate(evs):
            try:
                a, b, c, d = (float(e.get(k, 0)) for k in "abcd")
                s0 = float(e.get("s", 0))
                s1 = float(evs[i + 1].get("s")) if i + 1 < len(evs) else L
                ds = max(s1 - s0, 0.0)
                z1 = a + b * ds + c * ds ** 2 + d * ds ** 3
                zs += [a, z1]
                if ds > 1e-6:
                    grades.append(abs(z1 - a) / ds * 100.0)
            except Exception:
                pass
        n = len(r.findall("./lanes/laneSection/left/lane")) + \
            len(r.findall("./lanes/laneSection/right/lane"))
        lanes.append(n)
    arms = {}
    for j in juncs:
        arms[j.get("id")] = len({c.get("incomingRoad") for c in j.findall("connection")})
    return {
        "n_roads": len(roads), "n_junctions": len(juncs),
        "total_road_length_m": round(sum(lens), 1),
        "road_length_min_max_m": [round(min(lens), 1), round(max(lens), 1)] if lens else None,
        "lanes_per_road_min_max": [min(lanes), max(lanes)] if lanes else None,
        "junction_incoming_arm_counts": arms or None,
        "elevation_range_m": [round(min(zs), 2), round(max(zs), 2)] if zs else None,
        "elevation_span_m": round(max(zs) - min(zs), 2) if zs else None,
        "max_gradient_pct": round(max(grades), 1) if grades else None,
        "is_flat": (not zs) or (max(zs) - min(zs) < 0.05),
        "geometry_primitives": prims or None,
    }


def scene_json_facts(path):
    """LCTGen emits a vectorised scene, not OpenDRIVE; summarise the equivalent quantities
    so it is judged on the same axes rather than penalised for a different file format."""
    try:
        d = json.load(open(path))
    except Exception as e:
        return {"parse_error": str(e)[:200]}
    lanes = d.get("lanes") or d.get("map") or d.get("centerlines") or []
    f = {"format": "vectorised scene.json (not OpenDRIVE)", "n_polylines": len(lanes)}
    if isinstance(lanes, list) and lanes and isinstance(lanes[0], dict):
        f["polyline_keys"] = list(lanes[0].keys())[:8]
    f["top_level_keys"] = list(d.keys())[:12]
    return f


def facts_for(row):
    p = row.get("native_path")
    if not p or not os.path.isfile(p):
        return {"artifact": "MISSING -- method produced no output for this prompt",
                "status": row.get("status")}
    return scene_json_facts(p) if p.endswith(".json") else xodr_facts(p)


def img_block(path):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if max(im.size) > MAX_PX:
        im.thumbnail((MAX_PX, MAX_PX), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "PNG")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(b.getvalue()).decode()}}


def judge_one(agent, pid, method, prompt, row):
    facts = facts_for(row)
    content = [{"type": "text", "text":
                f"PROMPT (prompt id {pid}):\n{prompt}\n\n"
                f"STRUCTURED FACTS parsed from the produced map file:\n"
                f"{json.dumps(facts, indent=1)}\n\n"
                f"RENDERED MAP IMAGE follows." if row.get("render_png") else
                f"PROMPT (prompt id {pid}):\n{prompt}\n\n"
                f"STRUCTURED FACTS:\n{json.dumps(facts, indent=1)}\n\n"
                f"NO IMAGE: the method produced no render."}]
    png = row.get("render_png")
    if png and os.path.isfile(png):
        content.append(img_block(png))
    t0 = time.time()
    resp = agent._post(SYSTEM, [{"role": "user", "content": content}])
    dt = time.time() - t0
    txt = (resp.get("content") or "").strip()
    try:
        s = txt[txt.index("{"): txt.rindex("}") + 1]
        parsed = json.loads(s)
    except Exception:
        parsed = {"parse_error": txt[:300]}
    u = resp.get("usage") or {}
    return {"prompt_id": pid, "method": method, "scores": parsed, "facts": facts,
            "usage": u, "seconds": round(dt, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+")
    ap.add_argument("--sample", type=int, help="stratified sample of N prompts across the sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5,
                    help="concurrent judgements; kept modest to stay clear of rate limits")
    ap.add_argument("--out", default=os.path.join(OUT, "results_250.json"))
    ap.add_argument("--all", action="store_true", help="judge every prompt in the manifest(s)")
    # Judge arms that are not in the main manifest (e.g. the map-agent ablations): pass their
    # manifest and method labels. Both default to the main 250-prompt evaluation.
    ap.add_argument("--manifest", nargs="+", help="manifest file(s) to use instead of the default")
    ap.add_argument("--methods", nargs="+", help="method labels to judge instead of ORDER")
    a = ap.parse_args()

    rows = []
    rows = PS.load_manifest(a.manifest or [PS.MANIFEST])
    by = {}
    for r in rows:
        by.setdefault(r["prompt_id"], {})[r["method"]] = r
    texts = PS.prompt_texts()

    if a.sample:
        # Stratified by prompt set, proportional to set size, so the sample is not dominated
        # by whichever family happens to sort first. Deterministic given --seed.
        sets = {}
        for r in rows:
            sets.setdefault(r["prompt_set"], set()).add(r["prompt_id"])
        total = sum(len(v) for v in sets.values())
        rng = random.Random(a.seed)
        pids, alloc = [], {}
        for k in sorted(sets):
            alloc[k] = max(1, round(a.sample * len(sets[k]) / total))
        while sum(alloc.values()) > a.sample:
            alloc[max(alloc, key=lambda k: alloc[k])] -= 1
        while sum(alloc.values()) < a.sample:
            alloc[max(alloc, key=lambda k: len(sets[k]) - alloc[k])] += 1
        for k in sorted(sets):
            pids += rng.sample(sorted(sets[k]), min(alloc[k], len(sets[k])))
        a.prompts = sorted(pids)
        print(f"stratified sample: {alloc}  -> {len(a.prompts)} prompts")
    elif a.all:
        a.prompts = sorted({r["prompt_id"] for r in rows})
    elif not a.prompts:
        a.prompts = ["A01", "T02"]

    # One agent per worker thread. A single shared BaseAgent serialised the run -- 250
    # judgements at 5 workers took 36 min rather than the ~7 min the per-call latency implies.
    local = threading.local()

    def agent_for():
        if not hasattr(local, "a"):
            local.a = BaseAgent(name="map-judge", model=MODEL)
        return local.a

    methods = a.methods or ORDER
    jobs = [(pid, m) for pid in a.prompts for m in methods]
    out, lock, done = [], threading.Lock(), [0]

    def work(job):
        pid, m = job
        row = by.get(pid, {}).get(m, {})
        for attempt in range(3):                 # transient 429/5xx: back off rather than lose the cell
            try:
                return judge_one(agent_for(), pid, m, texts.get(pid, ""), row)
            except Exception as e:
                if attempt == 2:
                    return {"prompt_id": pid, "method": m, "scores": {"error": str(e)[:200]},
                            "usage": {}, "seconds": 0.0, "facts": None}
                time.sleep(5 * (attempt + 1))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        for f in as_completed(futs):
            r = f.result()
            with lock:
                out.append(r); done[0] += 1
                if done[0] % 25 == 0 or done[0] == len(jobs):
                    print(f"  {done[0]}/{len(jobs)}", flush=True)
                json.dump(out, open(a.out, "w"), indent=1)   # checkpoint every cell
    out.sort(key=lambda r: (r["prompt_id"], ORDER.index(r["method"]) if r["method"] in ORDER else 99, r["method"]))
    json.dump(out, open(a.out, "w"), indent=1)
    errs = sum(1 for r in out if "error" in (r.get("scores") or {}))
    print(f"\nwrote {a.out}  ({len(out)} judgements, {errs} errors)")


if __name__ == "__main__":
    main()

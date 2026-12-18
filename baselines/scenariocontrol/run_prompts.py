"""
One-command ScenarioControl run on a prompt file.

  python run_prompts.py --prompts my_prompts.txt --run_name my_run [--seeds 0 1 2] [--with_base] [--with_shuffled]

Input:  .txt (one prompt per line; blank lines and lines starting with '#' ignored)
        or .json (list of {"id": ..., "prompt": ...} or list of strings)
Output: $CARLAGEN4D_OUT/baselines/scenariocontrol/runs/<run_name>/
          prompts.json                  normalised prompts with ids
          scenes/<id>__seed<k>.pkl      decoded scene graphs (native format)
          lane_graphs/<id>__seed<k>.json  tool-agnostic lane graph + agents (see LANE_GRAPH_SCHEMA below)
          figs/grid.{png,pdf}, figs/singles/  300 dpi renders
          scenes/verification.json      per-sample structural checks
          metrics/metrics_prompt.json   control / collision / structural / fidelity metrics
          CHECKS.txt                    pass/fail of the pipeline self-checks (read this first)
          [scenes_base/, scenes_shuffled/, metrics/metrics_base.json]  with --with_base / --with_shuffled

No OpenDRIVE (.xodr) is produced: ScenarioControl outputs a vectorised lane graph (2-D centreline polylines + successor
links), not road/lane-section geometry with widths or elevation. lane_graphs/*.json is the exchange format.
"""
import os, sys, json, re, argparse, subprocess, pickle, glob, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.environ.get("CARLAGEN4D_OUT", "outputs"), "baselines", "scenariocontrol")
REPO = os.environ.get("SC_REPO", "ScenarioControl")
SCRATCH = os.environ.get("SCRATCH_ROOT", "scratch")
EMBEDS = os.environ.get("SC_EMBEDS_ROOT", os.path.join(SCRATCH, "text_embeds", "custom"))
PY = sys.executable

LANE_GRAPH_SCHEMA = {
    "frame": "ego-centred metres; ego at (0,0) heading +x; tile is 64 x 64 m ([-32, 32] on both axes)",
    "lanes[].points": "20 centreline points [x, y] in travel order (the released autoencoder decodes 2-D lanes, lane_attr=2; no lane elevation)",
    "lanes[].type": "lane | green_light | red_light",
    "lanes[].successors / predecessors": "lane ids; derived from lane_conn[i, j] == 1 ('pred' => i precedes j)",
    "agents[]": "x, y, z, speed (m/s), heading (rad), length, width, height (m), type vehicle|pedestrian|static",
    "agents[0]": "ego vehicle when it sits at the origin",
}
LANE_TYPES = {0: "lane", 1: "green_light", 2: "red_light"}
AGENT_TYPES = {0: "vehicle", 1: "pedestrian", 2: "static"}


def env():
    e = dict(os.environ)
    e.update(SCRATCH_ROOT=SCRATCH, PROJECT_ROOT=REPO, DATASET_ROOT=SCRATCH, CONFIG_PATH=os.path.join(REPO, "cfgs"),
             PYTHONPATH=REPO, WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false")
    e.setdefault("CUDA_VISIBLE_DEVICES", "0")
    return e


def run(cmd, log):
    print("$", " ".join(cmd), flush=True)
    with open(log, "w") as fh:
        p = subprocess.run(cmd, cwd=REPO, env=env(), stdout=fh, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = open(log).read()[-3000:]
        raise SystemExit(f"FAILED ({p.returncode}): {' '.join(cmd)}\n--- log tail ({log}) ---\n{tail}")


def slug(s, n=40):
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return s[:n] or "prompt"


def load_prompts(path):
    if path.endswith((".json", ".jsonl")):
        raw = ([json.loads(l) for l in open(path) if l.strip()] if path.endswith(".jsonl")
               else json.load(open(path)))
        if isinstance(raw, dict):
            if "prompts" not in raw:
                raise SystemExit("JSON object input must have a 'prompts' list")
            raw = raw["prompts"]
        out = []
        for i, r in enumerate(raw):
            if isinstance(r, str):
                out.append({"id": f"p{i:03d}", "prompt": r})
            else:
                text = r.get("prompt") or r.get("text") or r.get("caption")
                if not text:
                    raise SystemExit(f"prompt {i} has no 'prompt'/'text'/'caption' field: {r}")
                out.append({**r, "id": str(r.get("id") or r.get("prompt_id") or f"p{i:03d}"), "prompt": text})
    else:
        lines = [l.strip() for l in open(path, encoding="utf-8")]
        lines = [l for l in lines if l and not l.startswith("#")]
        out = [{"id": f"p{i:03d}", "prompt": l} for i, l in enumerate(lines)]
    ids = [p["id"] for p in out]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate prompt ids in input")
    for p in out:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", p["id"]):
            raise SystemExit(f"prompt id '{p['id']}' must be filename-safe [A-Za-z0-9_.-]")
    return out


def export_lane_graph(sc):
    R = sc["road_points"]; conn = sc["lane_conn"]; n = len(R)
    A = (conn == 1)
    lanes = []
    for i in range(n):
        lanes.append({
            "id": i, "type": LANE_TYPES.get(int(sc["lane_types"][i]), "lane"),
            "points": np.round(R[i, :, :2], 3).tolist(),
            "successors": [int(j) for j in np.nonzero(A[i])[0] if j != i],
            "predecessors": [int(j) for j in np.nonzero(A[:, i])[0] if j != i],
        })
    agents = []
    for k, a in enumerate(sc["agent_states"]):
        agents.append({"id": k, "type": AGENT_TYPES.get(int(sc["agent_types"][k]), "static"),
                       "x": float(a[0]), "y": float(a[1]), "z": float(a[2]), "speed": float(a[3]),
                       "heading": float(np.arctan2(a[5], a[4])), "length": float(a[6]), "width": float(a[7]),
                       "height": float(a[8])})
    return {"lane_elevation_available": False, "sample_id": sc["sample_id"], "prompt_id": sc["prompt_id"], "prompt": sc["prompt"], "seed": int(sc["seed"]),
            "map_id": int(sc["map_id"]), "fov_m": 64.0, "schema": LANE_GRAPH_SCHEMA, "lanes": lanes, "agents": agents}


def self_checks(out, prompts, seeds, with_base, with_shuffled):
    lines, ok = [], True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        lines.append(f"[{'PASS' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    expected = {f"{p['id']}__seed{s}" for p in prompts for s in seeds}
    got = {os.path.basename(f)[:-4] for f in glob.glob(os.path.join(out, "scenes", "*.pkl"))}
    check("every (prompt, seed) produced a scene", expected == got, f"{len(got)}/{len(expected)}; missing {sorted(expected - got)[:5]}")
    lg = {os.path.basename(f)[:-5] for f in glob.glob(os.path.join(out, "lane_graphs", "*.json"))}
    check("every scene has a lane-graph JSON", expected <= lg, f"{len(lg & expected)}/{len(expected)}")
    # lane graph content sanity
    bad = []
    for f in sorted(glob.glob(os.path.join(out, "lane_graphs", "*.json")))[:len(expected)]:
        g = json.load(open(f))
        ids = {l["id"] for l in g["lanes"]}
        if not g["lanes"] or not g["agents"]: bad.append((g["sample_id"], "empty"))
        elif any(len(l["points"]) != 20 or len(l["points"][0]) != 2 for l in g["lanes"]): bad.append((g["sample_id"], "points shape"))
        elif any(s not in ids for l in g["lanes"] for s in l["successors"] + l["predecessors"]): bad.append((g["sample_id"], "unresolved id"))
        elif any(not all(np.isfinite(v) for v in (a["x"], a["y"], a["length"], a["width"])) for a in g["agents"]): bad.append((g["sample_id"], "non-finite agent"))
    check("lane graphs well formed (20x2 points, ids resolve, finite agents, non-empty)", not bad, str(bad[:5]))
    ver = os.path.join(out, "scenes", "verification.json")
    check("structural verification written", os.path.exists(ver))
    if os.path.exists(ver):
        V = json.load(open(ver))
        check("verification covers every scene", expected <= set(V), f"{len(set(V) & expected)}/{len(expected)}")
        tot = len(V)
        lines.append("      structural pass rates: " + ", ".join(
            f"{k} {sum(bool(v[k]) for v in V.values())}/{tot}" for k in ["bidirectional", "no_dangling", "no_degenerate", "no_stacked_agents", "structural_pass"]))
    pngs = glob.glob(os.path.join(out, "figs", "grid*.png")); pdfs = glob.glob(os.path.join(out, "figs", "grid*.pdf"))
    check("grid figure(s) rendered", len(pngs) > 0 and len(pngs) == len(pdfs), f"{len(pngs)} page(s)")
    m = os.path.join(out, "metrics", "metrics_prompt.json")
    check("metrics computed", os.path.exists(m))
    if os.path.exists(m):
        M = json.load(open(m))
        vals = [M["control"][lv][k] for lv in ["global", "lane", "agent"] for k in ["CCS", "SPG", "CSC"]]
        check("control metrics finite", all(np.isfinite(v) for v in vals), str(np.round(vals, 4).tolist()))
        check("per-scene fidelity covers every scene", expected <= set(M.get("per_scene_fidelity", {})))
        lines.append(f"      collision_rate_all {M['collision_rate_all']:.3f}; agent_ap: {M['agent_ap'] if isinstance(M['agent_ap'], str) else 'computed'}")
        if len(prompts) < 3:
            lines.append("      NOTE: < 3 prompts, control metrics (centred features, permutations) are not meaningful")
    if with_base:
        mb = os.path.join(out, "metrics", "metrics_base.json")
        check("base (unconditional) scenes + metrics", os.path.exists(mb) and len(glob.glob(os.path.join(out, "scenes_base", "*.pkl"))) == len(expected))
        if os.path.exists(mb) and os.path.exists(m):
            M, B = json.load(open(m)), json.load(open(mb))
            wins = sum(M["control"][lv][k] > B["control"][lv][k] for lv in ["global", "lane", "agent"] for k in ["CCS", "SPG", "CSC"])
            lines.append(f"      conditioned beats base on {wins}/9 control cells (expected sign: all 9)")
    if with_shuffled:
        check("shuffled-prompt scenes + SPG_gen", len(glob.glob(os.path.join(out, "scenes_shuffled", "*.pkl"))) == len(expected)
              and os.path.exists(m) and "SPG_gen" in json.load(open(m))["control"]["lane"])
    lines.insert(0, f"OVERALL: {'PASS' if ok else 'FAIL'}   ({time.strftime('%Y-%m-%d %H:%M')}, {len(prompts)} prompts x {len(seeds)} seeds)")
    open(os.path.join(out, "CHECKS.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help=".txt (one per line) or .json")
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--batch_size", type=int, default=32, help="cached path; 128 fits in 12 GiB")
    ap.add_argument("--with_base", action="store_true", help="also run the unconditional base checkpoint on the same slots")
    ap.add_argument("--with_shuffled", action="store_true", help="also regenerate with deranged prompts (SPG_gen)")
    ap.add_argument("--no_singles", action="store_true", help="skip one-PNG/PDF-per-sample renders")
    ap.add_argument("--from_stage", choices=["render", "metrics"], default=None,
                    help="existing run: skip encode/generate (and render) and resume from this stage")
    ap.add_argument("--check_only", action="store_true", help="existing run: re-export lane graphs and re-run the self-checks only")
    args = ap.parse_args()

    out = os.path.join(RESULTS, "runs", args.run_name)
    if args.check_only:
        prompts = json.load(open(os.path.join(out, "prompts.json")))
        for f in sorted(glob.glob(os.path.join(out, "scenes", "*.pkl"))):
            sc = pickle.load(open(f, "rb"))
            json.dump(export_lane_graph(sc), open(os.path.join(out, "lane_graphs", sc["sample_id"] + ".json"), "w"))
        sys.exit(0 if self_checks(out, prompts, args.seeds, os.path.isdir(os.path.join(out, "scenes_base")),
                                  os.path.isdir(os.path.join(out, "scenes_shuffled"))) else 1)
    if not args.from_stage and os.path.exists(os.path.join(out, "scenes")) and glob.glob(os.path.join(out, "scenes", "*.pkl")):
        raise SystemExit(f"{out} already has scenes; choose a new --run_name or delete it")
    for d in ["scenes", "lane_graphs", "figs", "metrics", "logs"]:
        os.makedirs(os.path.join(out, d), exist_ok=True)
    prompts = load_prompts(args.prompts)
    pj = os.path.join(out, "prompts.json")
    json.dump(prompts, open(pj, "w"), indent=1)
    print(f"{len(prompts)} prompts -> {pj}")
    G = os.path.join(HERE, "sc_prompt_gen.py")

    # 1. encode (UMT5-XXL, ~23 GiB peak, ~10 s load); cache is shared across runs, keyed by prompt id -> use run-scoped dir
    emb = os.path.join(EMBEDS, args.run_name)
    gen = args.from_stage is None
    if gen: run([PY, G, "encode", "--prompts", pj, "--out_dir", emb], os.path.join(out, "logs", "encode.log"))
    # 2. generate with the prompt-conditioned checkpoint (EMA weights, cached embeddings)
    common = ["--prompts", pj, "--embeds_dir", emb, "--seeds", *map(str, args.seeds), "--batch_size", str(args.batch_size),
              "--count_mode", "prompt_prior"]
    if gen: run([PY, G, "generate", *common, "--out_dir", os.path.join(out, "scenes"), "--tag", f"{args.run_name}_prompt"],
        os.path.join(out, "logs", "generate_prompt.log"))
    if gen and args.with_base:
        run([PY, G, "generate", *common, "--ckpt", "base", "--out_dir", os.path.join(out, "scenes_base"), "--tag", f"{args.run_name}_base"],
            os.path.join(out, "logs", "generate_base.log"))
    if gen and args.with_shuffled:
        run([PY, G, "generate", *common, "--shuffle_seed", "0", "--out_dir", os.path.join(out, "scenes_shuffled"), "--tag", f"{args.run_name}_shuffled"],
            os.path.join(out, "logs", "generate_shuffled.log"))
    # 3. lane graph export
    for f in sorted(glob.glob(os.path.join(out, "scenes", "*.pkl"))):
        sc = pickle.load(open(f, "rb"))
        json.dump(export_lane_graph(sc), open(os.path.join(out, "lane_graphs", sc["sample_id"] + ".json"), "w"))
    # 4. render + structural verification
    S = os.path.join(HERE, "scene_tools.py")
    rend = [PY, S, "--scenes_dir", os.path.join(out, "scenes"), "--prompts", pj, "--fig_dir", os.path.join(out, "figs"),
            "--name", "grid", "--seeds", *map(str, args.seeds)]
    if not args.no_singles:
        rend.append("--singles")
    if args.from_stage != "metrics":
        run(rend, os.path.join(out, "logs", "render.log"))
    if os.path.isdir(os.path.join(out, "figs", "grid_singles")):
        os.replace(os.path.join(out, "figs", "grid_singles"), os.path.join(out, "figs", "singles"))
    # 5. metrics
    Mx = os.path.join(HERE, "sc_metrics.py")
    mcmd = [PY, Mx, "--scenes_dir", os.path.join(out, "scenes"), "--prompts", pj, "--embeds_dir", emb,
            "--out", os.path.join(out, "metrics", "metrics_prompt.json")]
    if args.with_shuffled:
        mcmd += ["--shuffled_dir", os.path.join(out, "scenes_shuffled")]
    run(mcmd, os.path.join(out, "logs", "metrics_prompt.log"))
    if args.with_base:
        run([PY, Mx, "--scenes_dir", os.path.join(out, "scenes_base"), "--prompts", pj, "--embeds_dir", emb,
             "--out", os.path.join(out, "metrics", "metrics_base.json")], os.path.join(out, "logs", "metrics_base.log"))
    ok = self_checks(out, prompts, args.seeds, args.with_base, args.with_shuffled)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

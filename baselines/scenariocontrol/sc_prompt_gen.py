"""
Free-form prompt shim for ScenarioControl (prompt-conditioned initial-scene generation).

The released test.py can only iterate real preprocessed nuPlan test scenes. This module replaces
that dataset with a CustomPromptDataset that carries exactly the fields the sampling path reads
(see NOTES.md / report §2), and drives ScenarioControlLDM.forward() directly (same call as
ScenarioControlLDM.test_step, incl. EMA weights).

Sub-commands
  encode    : encode prompts once with the frozen UMT5-XXL encoder -> per-prompt .pt cache
  generate  : sample scenes for (prompt x seed) from a cache (text encoder never loaded) or online

Usage examples are in README_code.md next to this file.
"""
import os, sys, json, time, pickle, argparse, math
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO = os.environ.get("SC_REPO", "ScenarioControl")
SCRATCH = os.environ.get("SCRATCH_ROOT", "scratch")
os.environ.setdefault("SCRATCH_ROOT", SCRATCH)
os.environ.setdefault("PROJECT_ROOT", REPO)
os.environ.setdefault("DATASET_ROOT", SCRATCH)
os.environ.setdefault("CONFIG_PATH", os.path.join(REPO, "cfgs"))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np
import torch
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir

from utils.data_container import ScenarioDreamerData
from utils.pyg_helpers import get_edge_index_complete_graph, get_edge_index_bipartite
from cfgs.config import NON_PARTITIONED

CKPTS = {
    "prompt": os.path.join(SCRATCH, "checkpoints/scenario_control_ldm_prompt_cond_nuplan/last.ckpt"),
    "base":   os.path.join(SCRATCH, "checkpoints/scenario_control_ldm_base_nuplan/last.ckpt"),
}
NEG_PROMPT = "An unrealistic driving scene."   # cfgs/dataset/nuplan_ldm.yaml: neg_text


# ----------------------------------------------------------------------------- config
def build_cfg(ckpt_kind="prompt", use_cached_text_embeds=True, text_embeds_dir=None, extra_overrides=(), latent_stats="ckpt"):
    """Compose the same config test.py would see for the README prompt-conditioning command."""
    overrides = [
        "dataset_name=nuplan",
        "model_name=ldm_cond",
        f"ckpt_path={CKPTS[ckpt_kind]}",
        "ldm.model.autoencoder_run_name=scenario_control_autoencoder3d_nuplan",
        f"ldm.model.text_conditioning={'True' if ckpt_kind == 'prompt' else 'False'}",
        # README says decode_in_training=True, but that puts the (frozen) autoencoder inside diff_model, so
        # diff_model.parameters() has 989 tensors while the checkpoint's EMA has 411 -> on_load_checkpoint skips
        # the EMA restore and samples come from raw weights. False (AE not needed for sampling) restores EMA. (NOTES F4)
        "ldm.model.decode_in_training=False",
        f"ldm.dataset.load_captions={'True' if ckpt_kind == 'prompt' else 'False'}",
        f"ldm.dataset.use_cached_text_embeds={'True' if use_cached_text_embeds else 'False'}",
        "ldm.dataset.load_scene_type='0'",
        "ldm.eval.mode=initial_scene",
        "ldm.eval.run_name=sc_prompt_shim",
        # deviation F2 (NOTES.md): repo ships the stats file under the Scenario-Dreamer AE name
        f"ldm.dataset.latent_stats_path={REPO}/metadata/latent_stats/scenario_dreamer_autoencoder3d_nuplan_nofilter.pkl",
    ]
    if text_embeds_dir is not None:
        overrides.append(f"ldm.dataset.text_embeds_dir={text_embeds_dir}")
    overrides += list(extra_overrides)
    with initialize_config_dir(config_dir=os.path.join(REPO, "cfgs"), version_base=None):
        cfg = compose(config_name="config3dtemp", overrides=overrides)
    # replicate test.py::main restructuring
    dataset_name = cfg.dataset_name.name
    model_name = cfg.model_name
    ckpt_path = cfg.get("ckpt_path", None)
    dimension = cfg.get("dimension", "2d")
    cfg_ae = cfg.ae
    cfg = cfg.ldm
    OmegaConf.set_struct(cfg, False); OmegaConf.set_struct(cfg_ae, False)
    cfg.dataset_name = dataset_name; cfg_ae.dataset_name = dataset_name
    cfg.model_name = model_name; cfg.ckpt_path = ckpt_path; cfg.dimension = dimension
    OmegaConf.set_struct(cfg, True); OmegaConf.set_struct(cfg_ae, True)
    from utils.train_helpers import set_latent_stats
    cfg = set_latent_stats(cfg)
    if latent_stats == "ckpt":
        # values stored in hyper_parameters.cfg.dataset of BOTH released LDM checkpoints (training-time stats);
        # the shipped pkl has agent (-0.0078, 0.9949) / lane (-0.0459, 1.0399) instead. (NOTES F2)
        OmegaConf.set_struct(cfg, False)
        cfg.dataset.agent_latents_mean = 0.012235854752361774; cfg.dataset.agent_latents_std = 0.992512047290802
        cfg.dataset.lane_latents_mean = -0.002349400194361806; cfg.dataset.lane_latents_std = 1.0353789329528809
        OmegaConf.set_struct(cfg, True)
        print("Latent stats overridden with checkpoint hyper_parameters values (agent 0.0122/0.9925, lane -0.0023/1.0354)")
    return cfg, cfg_ae


# ----------------------------------------------------------------------------- counts
def sample_counts(init_prob_matrix, map_id, max_num_agents, generator):
    """Same sampler as ScenarioControlLDM._initialize_pyg_dset (models/scenario_control_ldm.py:396-402).
    NOTE: f_count (count regression from the conditioning) is not in the released code; this is the
    released unconditional prior p(N_l, N_a | map_id)."""
    probs = init_prob_matrix[map_id].reshape(1, -1)
    folded = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
    num_lanes = (folded // (max_num_agents + 1)).item()
    num_agents = (folded % (max_num_agents + 1)).item()
    assert num_lanes > 0 and num_agents > 0
    return int(num_lanes), int(num_agents)


# ----------------------------------------------------------------------------- dataset
class CustomPromptDataset(Dataset):
    """Yields one ScenarioDreamerData per (prompt, seed) with only the fields the sampler reads:
        num_lanes, num_agents, map_id, lg_type, lane.x / agent.x (empty placeholders of latent dim),
        the three complete/bipartite edge_index sets, text, neg_text and (optionally) cached
        text_embeds / neg_text_embeds.  No ground-truth latents, no ego_state, no images."""
    def __init__(self, items, cfg, text_embeds_dir=None, cond_text_key="cond_text"):
        super().__init__()
        self.items = items                     # list of dicts, see make_items()
        self.cfg = cfg
        self.text_embeds_dir = text_embeds_dir
        self.cond_text_key = cond_text_key
        self.use_text = bool(cfg.model.text_conditioning)
        self.cached = bool(cfg.dataset.get("use_cached_text_embeds", False))
        self.lane_latent_dim = cfg.model.lane_latent_dim
        self.agent_latent_dim = cfg.model.agent_latent_dim
        self._neg = None

    def len(self):
        return len(self.items)

    def get(self, idx):
        it = self.items[idx]
        nl, na = it["num_lanes"], it["num_agents"]
        d = ScenarioDreamerData()
        d["idx"] = idx
        d["raw_file_name"] = it["sample_id"]
        d["num_lanes"] = nl
        d["num_agents"] = na
        d["lg_type"] = int(NON_PARTITIONED)
        d["map_id"] = int(it["map_id"])
        d["lane"].x = torch.empty((nl, self.lane_latent_dim))
        d["agent"].x = torch.empty((na, self.agent_latent_dim))
        d["lane", "to", "lane"].edge_index = get_edge_index_complete_graph(nl)
        d["agent", "to", "agent"].edge_index = get_edge_index_complete_graph(na)
        d["lane", "to", "agent"].edge_index = get_edge_index_bipartite(nl, na)
        d["text"] = None
        d["text_embeds"] = None
        if self.use_text:
            d["text"] = it[self.cond_text_key]
            d["neg_text"] = NEG_PROMPT
            if self.cached:
                d["text_embeds"] = torch.load(os.path.join(self.text_embeds_dir, f"{it['cond_prompt_id']}.pt")).float()
                if self._neg is None:
                    self._neg = torch.load(os.path.join(self.text_embeds_dir, "negative_prompt.pt")).float()
                d["neg_text_embeds"] = self._neg
        return d


def prompt_count_ranges(prompt_text):
    """Stand-in for the unreleased f_count: a prompt-derived admissible range for (N_l, N_a), used to truncate the
    released prior p(N_l, N_a | map_id) before sampling (NOTES F1/A3). Rule based, on the same parser as sc_metrics."""
    from sc_metrics import parse_prompt
    a = parse_prompt(prompt_text)
    m = a["lanes_per_approach"] or (3 if a.get("multi_lane") else 2)
    if a["roundabout"]:            nl = (16, 100)
    elif a["legs"] is not None and a["legs"] >= 4:  nl = (max(16, 4 * m), 100)
    elif a["legs"] == 3:           nl = (max(12, 3 * m), 100)
    elif a["n_ramps"] > 0:         nl = (max(8, 2 * m + 2), 60)
    else:                          nl = (2 * m + 2, 40)
    v, pd, st = a["n_vehicles_est"], a["n_pedestrians_est"], a["n_static_est"]
    tot = 1 + v + pd + st           # +1 ego (always present in nuPlan scenes)
    na = (max(1, tot - 2), min(61, tot + 6)) if v < 10 else (max(10, tot - 2), min(61, tot + 20))
    return nl, na, a


def sample_counts_truncated(init_prob_matrix, map_id, max_num_agents, generator, nl_range, na_range):
    P = init_prob_matrix[map_id].clone()          # [max_num_lanes+1, max_num_agents+1]
    mask = torch.zeros_like(P, dtype=torch.bool)
    mask[nl_range[0]:nl_range[1] + 1, na_range[0]:na_range[1] + 1] = True
    Pt = P * mask
    if Pt.sum() <= 0:
        Pt = P   # fall back to the full prior
    folded = torch.multinomial(Pt.reshape(1, -1), 1, generator=generator).squeeze(-1)
    return int((folded // (max_num_agents + 1)).item()), int((folded % (max_num_agents + 1)).item())


def make_items(prompts, seeds, init_prob_matrix, max_num_agents, count_mode="prior", fixed_counts=None,
               shuffle_seed=None, map_id_mode="cycle"):
    """Build the (prompt x seed) job list. Counts are sampled once per (prompt, seed) from the released
    prior; the sampled counts are recorded so every downstream table can report them.
    shuffle_seed: if not None, the conditioning text is a random permutation of the prompt list
    (used by the SPG metric) while counts/map_id/noise seed stay attached to the original slot."""
    n = len(prompts)
    perm = np.arange(n)
    if shuffle_seed is not None:
        rng = np.random.RandomState(shuffle_seed)
        perm = rng.permutation(n)
        # guarantee a derangement for n > 1 so no prompt keeps its own text
        while n > 1 and np.any(perm == np.arange(n)):
            perm = rng.permutation(n)
    items = []
    for pi, p in enumerate(prompts):
        map_id = (pi % 4) if map_id_mode == "cycle" else int(map_id_mode)
        for seed in seeds:
            g = torch.Generator().manual_seed(int(seed) * 100003 + pi)
            if count_mode == "prior":
                nl, na = sample_counts(init_prob_matrix, map_id, max_num_agents, g)
            elif count_mode == "fixed":
                nl, na = fixed_counts
            elif count_mode == "from_prompt":
                nl, na = int(p["num_lanes"]), int(p["num_agents"])
            elif count_mode == "prompt_prior":
                nl_r, na_r, _ = prompt_count_ranges(p["prompt"])
                nl, na = sample_counts_truncated(init_prob_matrix, map_id, max_num_agents, g, nl_r, na_r)
            else:
                raise ValueError(count_mode)
            q = prompts[perm[pi]]
            items.append(dict(
                count_mode=count_mode,
                sample_id=f"{p['id']}__seed{seed}",
                prompt_id=p["id"], prompt=p["prompt"],
                cond_prompt_id=q["id"], cond_text=q["prompt"],
                seed=int(seed), map_id=map_id, num_lanes=nl, num_agents=na,
            ))
    return items


# ----------------------------------------------------------------------------- encode
def cmd_encode(args):
    prompts = json.load(open(args.prompts))
    os.makedirs(args.out_dir, exist_ok=True)
    cfg, _ = build_cfg("prompt", use_cached_text_embeds=False)
    tcfg = cfg.text_encoder
    from nn_modules.text_encoders.umt5 import T5EncoderModel
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    enc = T5EncoderModel(text_len=tcfg.text_len, dtype=tcfg.dtype, device=dev,
                         checkpoint_path=tcfg.checkpoint_path, tokenizer_path=tcfg.tokenizer)
    n_params = sum(p.numel() for p in enc.model.parameters())
    print(f"[encode] UMT5 loaded in {time.time()-t0:.1f}s; params={n_params/1e9:.3f}B; "
          f"weights bf16 = {n_params*2/2**30:.2f} GiB; cuda allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB")
    todo = [p for p in prompts if args.overwrite or not os.path.exists(os.path.join(args.out_dir, f"{p['id']}.pt"))]
    texts = [p["prompt"] for p in todo]
    ids = [p["id"] for p in todo]
    if not os.path.exists(os.path.join(args.out_dir, "negative_prompt.pt")) or args.overwrite:
        texts.append(NEG_PROMPT); ids.append("negative_prompt")
    lens = []
    for s in range(0, len(texts), args.batch_size):
        with torch.no_grad():
            embs = enc(texts[s:s+args.batch_size], device=dev)
        for pid, e in zip(ids[s:s+args.batch_size], embs):
            lens.append(int(e.shape[0]))
            e = torch.cat([e, e.new_zeros(tcfg.text_len - e.shape[0], e.shape[1])])   # pad to text_len, as ldm.py does
            torch.save(e.to(torch.bfloat16).cpu(), os.path.join(args.out_dir, f"{pid}.pt"))
    peak = torch.cuda.max_memory_allocated() / 2**30
    stats = f"{min(lens)}/{np.mean(lens):.1f}/{max(lens)}" if lens else "n/a (all cached already)"
    print(f"[encode] wrote {len(ids)} embeddings to {args.out_dir}; token lengths min/mean/max = {stats}; "
          f"peak cuda allocated {peak:.2f} GiB")
    json.dump({"n_params": n_params, "bf16_gib": n_params*2/2**30, "peak_alloc_gib": peak,
               "text_len": tcfg.text_len, "checkpoint": tcfg.checkpoint_path, "tokenizer": tcfg.tokenizer,
               "token_lengths": dict(zip(ids, lens))},
              open(os.path.join(args.out_dir, "encode_stats.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- generate
def scene_from_batch(data, i, item):
    """Export sample i of a decoded batch to a plain dict (our scene-graph format)."""
    ab = (data["agent"].batch == i); lb = (data["lane"].batch == i)
    lane_row = data["lane", "to", "lane"].edge_index[0]
    cb = lb[lane_row]
    agents = data["agent"].x[ab].detach().cpu().numpy().astype(np.float32)          # [Na, 9]
    lanes = data["lane"].x[lb].detach().cpu().numpy().astype(np.float32)            # [Nl, 20, 2]
    agent_types = data["agent"].type[ab].argmax(-1).detach().cpu().numpy().astype(np.int64)
    lane_types = data["lane"].type[lb].argmax(-1).detach().cpu().numpy().astype(np.int64)
    conn = data["lane", "to", "lane"].type[cb].argmax(-1).detach().cpu().numpy().astype(np.int64)
    nl = lanes.shape[0]
    conn = conn.reshape(nl, nl)   # edge_index is cartesian_prod -> row-major (i, j)
    return dict(
        sample_id=item["sample_id"], prompt_id=item["prompt_id"], prompt=item["prompt"],
        cond_prompt_id=item["cond_prompt_id"], cond_text=item["cond_text"],
        seed=item["seed"], map_id=item["map_id"], lg_type=0,
        num_lanes=int(nl), num_agents=int(agents.shape[0]),
        agent_states=agents,          # [x, y, z, speed, cos, sin, length, width, height], metres, ego-centred
        agent_types=agent_types,      # 0 vehicle, 1 pedestrian, 2 static object
        road_points=lanes,            # [Nl, 20, 2] centreline x, y in travel order (released AE has lane_attr=2: no lane z)
        lane_types=lane_types,        # 0 lane, 1 green-light lane, 2 red-light lane
        lane_conn=conn,               # [Nl, Nl]; conn[i,j]==1 ('pred'): i precedes j (edge i->j); 2 ('succ'): j precedes i; 3 self
        fov=64.0,
    )


def load_model(cfg, cfg_ae, ckpt_path, device="cuda"):
    from models.scenario_control_ldm import ScenarioControlLDM
    t0 = time.time()
    model = ScenarioControlLDM.load_from_checkpoint(ckpt_path, cfg=cfg, cfg_ae=cfg_ae, map_location="cpu", strict=False)
    model = model.to(device).eval()
    model.ema.to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"[generate] loaded {ckpt_path} in {time.time()-t0:.1f}s; total params {n/1e6:.1f}M "
          f"(diff_model {sum(p.numel() for p in model.diff_model.model.parameters())/1e6:.1f}M); "
          f"cuda allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB")
    return model


def run_generation(model, dataset, batch_size, out_dir, tag, guidance_scale=None):
    os.makedirs(out_dir, exist_ok=True)
    # one DataLoader per noise seed: p_sample_loop takes a single generator seed per batch, so a batch must never
    # span two seeds (a batch larger than the prompt count used to cross the seed boundary)
    seed_groups = {}
    for i, it in enumerate(dataset.items):
        seed_groups.setdefault(it["seed"], []).append(i)
    loaders = [DataLoader([dataset[i] for i in idx], batch_size=batch_size, shuffle=False) for _, idx in sorted(seed_groups.items())]
    def _batches():
        for L in loaders:
            yield from L
    loader = _batches()
    if guidance_scale is not None:
        OmegaConf.set_struct(model.cfg, False); model.cfg.train.guidance_scale = float(guidance_scale); OmegaConf.set_struct(model.cfg, True)
    manifest = []
    torch.cuda.reset_peak_memory_stats()
    t_all = time.time()
    for bi, data in enumerate(loader):
        items = [dataset.items[int(j)] for j in data["idx"]]
        seeds = sorted(set(it["seed"] for it in items))
        assert len(seeds) == 1, "put one noise seed per batch (dataset is ordered seed-major)"
        # p_sample_loop seeds its torch.Generator from cfg.eval.seed (nn_modules/ldm.py:262-263)
        OmegaConf.set_struct(model.cfg, False); model.cfg.eval.seed = int(seeds[0]); OmegaConf.set_struct(model.cfg, True)
        t0 = time.time()
        with torch.no_grad(), model.ema.average_parameters():
            data, _, _ = model.forward(data, "initial_scene", bi, visualize=False, vis_gt=False)
        dt = time.time() - t0
        for i, it in enumerate(items):
            sc = scene_from_batch(data, i, it)
            sc["batch_idx"] = bi; sc["batch_pos"] = i; sc["batch_size"] = len(items); sc["tag"] = tag
            with open(os.path.join(out_dir, f"{it['sample_id']}.pkl"), "wb") as f:
                pickle.dump(sc, f)
            manifest.append({k: sc[k] for k in ["sample_id", "prompt_id", "cond_prompt_id", "seed", "map_id",
                                                  "num_lanes", "num_agents", "batch_idx", "batch_pos", "batch_size"]})
        print(f"[generate] batch {bi}: {len(items)} scenes, seed {seeds[0]}, {dt:.1f}s, "
              f"peak alloc {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB", flush=True)
    stats = dict(tag=tag, n=len(manifest), batch_size=batch_size, seconds=time.time()-t_all,
                 peak_alloc_gib=torch.cuda.max_memory_allocated()/2**30, peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                 guidance_scale=float(model.cfg.train.guidance_scale))
    json.dump({"stats": stats, "samples": manifest}, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    print(f"[generate] done: {stats}")
    return stats


def cmd_generate(args):
    prompts = json.load(open(args.prompts))
    if args.limit: prompts = prompts[:args.limit]
    cached = not args.online and args.ckpt == "prompt"
    cfg, cfg_ae = build_cfg(args.ckpt, use_cached_text_embeds=cached, text_embeds_dir=args.embeds_dir,
                            extra_overrides=args.override or (), latent_stats=args.latent_stats)
    init_prob_matrix = torch.load(cfg.eval.init_prob_matrix_path)
    fixed = tuple(args.fixed_counts) if args.fixed_counts else None
    items = make_items(prompts, args.seeds, init_prob_matrix, cfg.dataset.max_num_agents,
                       count_mode=args.count_mode, fixed_counts=fixed, shuffle_seed=args.shuffle_seed)
    # seed-major ordering so each batch has one noise seed
    items.sort(key=lambda it: (it["seed"], it["prompt_id"]))
    dataset = CustomPromptDataset(items, cfg, text_embeds_dir=args.embeds_dir)
    model = load_model(cfg, cfg_ae, CKPTS[args.ckpt])
    tag = args.tag or f"{args.ckpt}_{'online' if args.online else 'cached'}"
    run_generation(model, dataset, args.batch_size, args.out_dir, tag, guidance_scale=args.guidance_scale)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode"); e.add_argument("--prompts", required=True); e.add_argument("--out_dir", required=True)
    e.add_argument("--batch_size", type=int, default=8); e.add_argument("--overwrite", action="store_true")
    g = sub.add_parser("generate"); g.add_argument("--prompts", required=True); g.add_argument("--out_dir", required=True)
    g.add_argument("--embeds_dir", default=None); g.add_argument("--ckpt", choices=list(CKPTS), default="prompt")
    g.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); g.add_argument("--batch_size", type=int, default=8)
    g.add_argument("--online", action="store_true", help="load UMT5 and encode on the fly (memory probe)")
    g.add_argument("--count_mode", choices=["prior", "fixed", "from_prompt", "prompt_prior"], default="prompt_prior")
    g.add_argument("--fixed_counts", type=int, nargs=2, default=None)
    g.add_argument("--shuffle_seed", type=int, default=None, help="derange prompt->text mapping (SPG)")
    g.add_argument("--guidance_scale", type=float, default=None)
    g.add_argument("--limit", type=int, default=0); g.add_argument("--tag", default=None)
    g.add_argument("--override", nargs="*", default=None)
    g.add_argument("--latent_stats", choices=["ckpt", "pkl"], default="ckpt")
    args = ap.parse_args()
    {"encode": cmd_encode, "generate": cmd_generate}[args.cmd](args)


if __name__ == "__main__":
    main()

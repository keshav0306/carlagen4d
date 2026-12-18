"""Shared helpers for the LCTGen baseline (inference only).

Run from the LCTGen clone root ($LCTGEN_ROOT) so that `lctgen` and
`trafficgen` import the same way main.py does. Nothing here trains; the demo checkpoint is used as-is.
"""
import os, sys, json, math, copy
import numpy as np
import torch

LCTGEN_ROOT = os.environ.get("LCTGEN_ROOT", "lctgen")
RESULTS = os.path.join(os.environ.get("CARLAGEN4D_OUT", "outputs"), "baselines", "lctgen")
ANTHROPIC_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "carlagen4d")
COMMON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common")
for p in (LCTGEN_ROOT, ANTHROPIC_SRC, COMMON):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(LCTGEN_ROOT)

from trafficgen.utils.typedef import *          # noqa  (pickles reference RoadLineType etc. via __main__)
import __main__
for _n in ('RoadLineType', 'RoadEdgeType', 'AgentType'):
    setattr(__main__, _n, globals()[_n])

from lctgen.config.default import get_config
from lctgen.core.registry import registry
from lctgen.inference.utils import (map_vec_distance, map_retrival, load_all_map_vectors,
                                    get_map_data_batch, load_inference_model, output_formating_cot)

MAP_LIB = os.path.join(LCTGEN_ROOT, 'data/demo/waymo/demo_map_vec.npy')
GEN_CFG = os.path.join(LCTGEN_ROOT, 'cfgs/demo_inference.yaml')
LLM_CFG = os.path.join(LCTGEN_ROOT, 'lctgen/gpt/cfgs/attr_ind_motion/non_api_cot_attr_20m_anthropic.yaml')
MAX_AGENT = 32
ACTOR_DIM = 8
MAP_DIM = 6
DESC_NAMES = ['same', 'opp', 'up', 'down', 'dist', 'ego']


def load_gen_cfg():
    cfg = get_config(GEN_CFG)
    cfg.defrost()
    cfg.DATASET.CACHE = False
    cfg.DEBUG = True
    cfg.freeze()
    return cfg


def load_llm(cfg_path=LLM_CFG):
    cfg = get_config(cfg_path)
    return registry.get_llm(cfg.LLM.TYPE)(cfg)


def load_generator(cfg, device):
    model = load_inference_model(cfg)
    model.eval().to(device)
    return model


def load_map_library():
    vecs, ids = load_all_map_vectors(MAP_LIB)
    raw = np.load(MAP_LIB, allow_pickle=True).item()
    return np.asarray(vecs), list(ids), list(raw['ids'])


def parse_llm(text):
    """output_formating_cot + basic validation. Returns (agent_vectors, map_vector) as python ints."""
    agents, mp = output_formating_cot(text)
    agents = [[int(v) for v in a] for a in agents]
    mp = [int(v) for v in mp]
    return agents, mp


def schema_report(agents, mp):
    """Schema facts about one parsed structured representation (no judgement of values)."""
    rep = {
        'n_agents': len(agents),
        'agent_dims': sorted({len(a) for a in agents}),
        'map_dim': len(mp),
        'all_int': all(isinstance(v, int) for a in agents for v in a) and all(isinstance(v, int) for v in mp),
        'ego_first': bool(agents) and agents[0][0] == -1,
    }
    if agents:
        A = np.array(agents)
        rep['ranges'] = {
            'pos': [int(A[:, 0].min()), int(A[:, 0].max())],
            'distance': [int(A[:, 1].min()), int(A[:, 1].max())],
            'direction': [int(A[:, 2].min()), int(A[:, 2].max())],
            'speed': [int(A[:, 3].min()), int(A[:, 3].max())],
            'action': [int(A[:, 4:8].min()), int(A[:, 4:8].max())],
        }
        rep['in_spec'] = bool(
            A[:, 0].min() >= -1 and A[:, 0].max() <= 3 and A[:, 1].min() >= 0 and A[:, 1].max() <= 3
            and A[:, 2].min() >= 0 and A[:, 2].max() <= 3 and A[:, 3].min() >= 0 and A[:, 3].max() <= 8
            and A[:, 4:8].min() >= 0 and A[:, 4:8].max() <= 7 and 1 <= len(agents) <= 32
            and all(len(a) == ACTOR_DIM for a in agents))
    rep['map_in_spec'] = (len(mp) == MAP_DIM and mp[0] >= 1 and mp[1] >= 0 and mp[2] >= 0 and mp[3] >= 0
                          and mp[4] >= -1 and mp[5] >= 1)
    return rep


def build_batch(cfg, map_list_entry, agents):
    """Batch for the Generator: the retrieved map's tensors + the LLM actor vectors as the 'text' query."""
    batch = get_map_data_batch(map_list_entry, cfg)
    n = len(agents)
    text = np.full((MAX_AGENT, ACTOR_DIM), -1, dtype=np.float32)
    text[:n] = np.asarray(agents, dtype=np.float32)
    batch['text'] = torch.tensor(text)[None]
    mask = torch.zeros(MAX_AGENT, dtype=torch.bool)
    mask[:n] = True
    batch['agent_mask'] = mask[None]
    return batch


@torch.no_grad()
def run_generator(model, batch, device, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
    out = model.trafficgen_model(b)
    scene = model.process(out, b, num_limit=1, with_attribute=True, pred_ego=True, pred_motion=True)[0]
    return scene


def scene_to_serializable(scene):
    agents = []
    for i, ag in enumerate(scene['agent']):
        agents.append({
            'x': float(ag.position[0, 0]), 'y': float(ag.position[0, 1]),
            'heading': float(ag.heading[0, 0]),
            'vx': float(ag.velocity[0, 0]), 'vy': float(ag.velocity[0, 1]),
            'length': float(ag.length_width[0, 0]), 'width': float(ag.length_width[0, 1]),
            'role': 'ego' if i == 0 else 'vehicle',
            'lane_vec_index': int(scene['agent_vec_index'][i]),
        })
    traj = np.asarray(scene['traj'])  # (T, N, 2)
    for i in range(len(agents)):
        agents[i]['trajectory'] = [[float(x), float(y)] for x, y in traj[:, i]]
    return agents


def batch_map_polylines(batch):
    """Segments of the retrieved Waymo map (ego frame, metres) as shared-format polylines."""
    polys = []
    def add(arr, kind):
        arr = arr[0].cpu().numpy() if torch.is_tensor(arr) else arr[0]
        for seg in arr:
            if seg[0] == 0 and seg[1] == 0 and seg[2] == 0 and seg[3] == 0:
                continue
            polys.append({'kind': kind, 'points': [[float(seg[0]), float(seg[1])], [float(seg[2]), float(seg[3])]]})
    add(batch['center'], 'lane_center')
    add(batch['bound'], 'road_edge')
    add(batch['cross'], 'crosswalk')
    add(batch['rest'], 'road_line')
    return polys


def descriptor_str(v):
    return '[' + ' '.join(f'{n}={int(x)}' for n, x in zip(DESC_NAMES, v)) + ']'

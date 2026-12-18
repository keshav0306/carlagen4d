"""
Standalone evaluation for ScenarioControl-style scene graphs (our export format; see scene_tools.py).

Implements, from the ScenarioControl appendix E (project-page PDF; the arXiv version has no appendix):
  * Control adherence at global / lane / agent level
      u_i = phi(C_i) - mean_j phi(C_j);  v_i = f(I_i) - mean_j f(I_j)
      CCS  = mean_i cos(u_i, v_i)                                                (Eq. 11)
      SPG  = CCS_correct - mean_t CCS(u_{pi_t(i)}, v_i) over T random permutations (Eq. 12)
      CSC  = Pearson( ||u_i-u_j||_2 , ||v_i-v_j||_2 ) over all i<j
    The appendix does not say how phi(C) and f(I) are put in a common inner-product space. We use a
    shared *attribute space*: phi = rule-based prompt parser, f = graph-based extractor of the same
    attributes (INTERPRETATION-1, see NOTES.md M1). For CSC we additionally report a variant whose
    condition distance is taken in UMT5 embedding space (mean-pooled), which needs no common space.
  * SPG-gen (ours, requested): CCS_correct - CCS on scenes *regenerated* under deranged prompts.
  * Agent AP_delta = Precision x Recall after greedy one-to-one centre matching, delta in {1,2,3} m, and mean (E.2).
    Needs ground-truth centres -> N/A unless a reference set is given.
  * Collision rate: fraction of scenes with >=1 pair of intersecting agent boxes (all agents; also vehicle-only).
  * Structural validity (ours): bidirectional links, no dangling links, non-negative sizes, G0/G1 continuity at
    links, junction connecting-road completeness.
  * Prompt fidelity (ours): per-attribute accuracy, counting MAE, topology-class label.
"""
import os, re, json, math, argparse
import numpy as np
from scene_tools import (load_scenes, verify_scene, succ_adjacency, boundary_legs, junction_lanes,
                         agent_boxes, obb_overlap, polyline_length)

# ----------------------------------------------------------------------------- prompt parser
NUM_WORDS = {"one": 1, "a": 1, "an": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
V = r"[^.;]{0,25}?\b(vehicles|cars|trucks|buses)\b"   # up to a few adjectives between the count word and the noun
COUNT_WORDS = [  # (regex, estimate)
    (r"\bno (other )?(vehicles?|cars?|traffic|agents?)\b", 0), (r"\b(a|one|single) (vehicle|car|truck|bus)\b", 1),
    (r"\btwo" + V, 2), (r"\bthree" + V, 3), (r"\bfour" + V, 4),
    (r"\b(a few|few|some|a couple of)" + V, 3), (r"\bseveral" + V, 5),
    (r"\bmultiple" + V, 5), (r"\b(many|numerous|heavy traffic|dense traffic|a lot of)\b", 10),
]


def _has(t, pat): return re.search(pat, t) is not None


def parse_prompt(text):
    """Rule-based attribute extraction from a caption in the GPT-4.1-mini BEV template."""
    t = text.lower().replace("\n", " ")
    road = t.split("agents:")[0]
    agents = t.split("agents:")[1] if "agents:" in t else t
    a = {}
    # topology / legs
    a["roundabout"] = int(_has(road, r"roundabout|traffic circle|circular intersection"))
    a["n_ramps"] = len(re.findall(r"\b(on-?ramp|off-?ramp|ramp|slip road)\b", road))
    a["interchange"] = int(_has(road, r"interchange") or (a["n_ramps"] > 0 and _has(road, r"highway|freeway|motorway")))
    if _has(road, r"four-way|4-way|crossroad|cross-road"): legs = 4
    elif _has(road, r"t-intersection|t-junction|three-way|3-way|t intersection"): legs = 3
    elif _has(road, r"five-way|5-way"): legs = 5
    elif a["roundabout"]: legs = None
    elif _has(re.sub(r"\bno (visible )?(intersections?|junctions?)\b", "", road),
              r"intersection|junction|cross street|crossing road|perpendicular road|side road|side street"): legs = 3  # generic: at least 3
    elif _has(road, r"merg|split|fork|ramp"): legs = 2
    else: legs = 2
    a["legs"] = legs
    a["has_intersection"] = int(legs is not None and legs >= 3 or a["roundabout"] == 1)
    a["curved"] = int(_has(road, r"\bcurv|\bbend|\bwinding|curves? (gently |sharply )?(to the )?(left|right)"))
    m = re.search(r"\b(one|two|three|four|five|six|single|multi|1|2|3|4|5|6)[- ]lane", road)
    if m:
        w = m.group(1); a["lanes_per_approach"] = None if w == "multi" else (NUM_WORDS.get(w) or int(w))
    else:
        a["lanes_per_approach"] = None
    a["multi_lane"] = int(_has(road, r"multi-?lane|multiple lanes|several lanes|wide road|wider road"))
    # signals
    if _has(road, r"\bno\b[^.;]{0,40}traffic (lights?|signals?)|traffic lights? (are |is )?(not visible|absent)|no traffic control|without traffic lights|not (shown|visible)"):
        sig = "none"
    elif _has(road, r"\bred\b") and _has(road, r"\bgreen\b"): sig = "mixed"
    elif _has(road, r"\bred\b"): sig = "red"
    elif _has(road, r"\bgreen\b"): sig = "green"
    elif _has(road, r"traffic light|signal"): sig = "unknown_state"
    else: sig = "none"
    a["signal"] = sig
    a["crosswalk"] = int(_has(road, r"crosswalk|zebra|pedestrian crossing"))
    # agents
    nv = None
    for pat, est in COUNT_WORDS:
        if _has(agents, pat): nv = est if nv is None else max(nv, est)
    if nv is None: nv = 3 if _has(agents, r"vehicle|car|truck|bus") else 0
    mnum = re.findall(r"\b(\d+) (vehicles|cars)\b", agents)
    if mnum: nv = max(nv, max(int(x[0]) for x in mnum))
    a["n_vehicles_est"] = nv
    if _has(agents, r"no pedestrians|without pedestrians"): npd = 0
    elif _has(agents, r"several pedestrians|multiple pedestrians|many pedestrians|group of pedestrians"): npd = 4
    elif _has(agents, r"(a few|few|some|two) pedestrians"): npd = 2
    elif _has(agents, r"pedestrian|person|people|cyclist|bicycl"): npd = 1
    else: npd = 0
    a["n_pedestrians_est"] = npd
    ns = 0
    for sent in re.split(r"[.;]", agents):
        if _has(sent, r"static|obstacle|cone|barrier|debris|furniture|objects?\b"):
            if _has(sent, r"several|multiple|many|numerous|scattered"): ns = max(ns, 4)
            elif _has(sent, r"a few|few|some|two"): ns = max(ns, 2)
            else: ns = max(ns, 1)
    a["n_static_est"] = ns
    a["occ_front"] = int(_has(agents, r"ahead|in front|front"))
    a["occ_behind"] = int(_has(agents, r"behind|rear"))
    a["occ_left"] = int(_has(agents, r"\bleft\b"))
    a["occ_right"] = int(_has(agents, r"\bright\b"))
    a["topology_class"] = topology_class_from_attrs(a)
    return a


def topology_class_from_attrs(a):
    if a.get("roundabout"): return "roundabout"
    legs = a.get("legs")
    if legs is not None and legs >= 4: return "four_way"
    if legs == 3 and not a.get("n_ramps", 0): return "t_intersection"
    if a.get("n_ramps", 0) > 0: return "ramp_merge"
    if legs == 3: return "t_intersection"
    if a.get("curved"): return "curved_road"
    return "straight_road"


# ----------------------------------------------------------------------------- scene extractor
def ego_frame(scene):
    """Ego = agent 0 when it sits at the origin (training convention: ego-centred scenes)."""
    a = scene["agent_states"][0]
    if abs(a[0]) < 2.0 and abs(a[1]) < 2.0:
        c, s = a[4], a[5]; n = math.hypot(c, s) or 1
        return np.array([c / n, s / n])
    return np.array([0.0, 1.0])   # BEV convention: ego moving bottom-to-top


def has_cycle(A):
    import networkx as nx
    G = nx.DiGraph(); n = len(A); G.add_nodes_from(range(n))
    G.add_edges_from([(i, j) for i, j in zip(*np.nonzero(A)) if i != j])
    try:
        nx.find_cycle(G); return 1
    except nx.NetworkXNoCycle:
        return 0


def lane_heading(p, k0, k1):
    d = p[k1, :2] - p[k0, :2]; n = np.linalg.norm(d)
    return d / n if n > 1e-6 else np.array([0.0, 0.0])


def extract_scene_attrs(scene):
    R = scene["road_points"]; A = succ_adjacency(scene["lane_conn"]); n = len(R)
    outdeg = A.sum(1) - np.diag(A); indeg = A.sum(0) - np.diag(A)
    legs = boundary_legs(scene)
    a = {}
    a["legs_all"] = len(legs)
    a["lanes_per_approach"] = int(max([max(l["n_in"], l["n_out"]) for l in legs])) if legs else 0
    a["ego_approach_lanes"] = None
    # ego leg = leg behind the ego (bearing opposite to the ego heading); its entering lanes = ego-direction lanes
    h = ego_frame(scene); ego_b = math.degrees(math.atan2(-h[1], -h[0])) % 360
    for l in legs:
        if abs((l["bearing_deg"] - ego_b + 180) % 360 - 180) < 40:
            a["ego_approach_lanes"] = int(l["n_in"]) if l["n_in"] > 0 else int(l["n_out"])
    a["roundabout"] = has_cycle(A)
    # ramps: one-way legs whose lanes merge into / split from lanes of another leg at a shallow angle (<= 50 deg)
    ramps = 0
    for leg in legs:
        if not leg["one_way"]: continue
        for i in leg["lanes"]:
            if indeg[i] == 0:      # entering ramp: follow to its first merge node
                cur, hops = i, 0
                while hops < 6:
                    succ = [j for j in np.nonzero(A[cur])[0] if j != cur]
                    if not succ: break
                    j = succ[0]; preds = [k for k in np.nonzero(A[:, j])[0] if k != j]
                    if len(preds) >= 2:
                        hs = [lane_heading(R[k], 15, 19) for k in preds]
                        h0 = lane_heading(R[cur], 15, 19)
                        if any(0 < math.degrees(math.acos(np.clip(h0 @ hh, -1, 1))) <= 50 for hh in hs if not np.allclose(hh, h0)):
                            ramps += 1
                        break
                    cur = j; hops += 1
            elif outdeg[i] == 0:   # exiting ramp: follow backwards to its first split node
                cur, hops = i, 0
                while hops < 6:
                    pred = [j for j in np.nonzero(A[:, cur])[0] if j != cur]
                    if not pred: break
                    j = pred[0]; succs = [k for k in np.nonzero(A[j])[0] if k != j]
                    if len(succs) >= 2:
                        hs = [lane_heading(R[k], 0, 4) for k in succs]
                        h0 = lane_heading(R[cur], 0, 4)
                        if any(0 < math.degrees(math.acos(np.clip(h0 @ hh, -1, 1))) <= 50 for hh in hs if not np.allclose(hh, h0)):
                            ramps += 1
                        break
                    cur = j; hops += 1
    a["n_ramps"] = ramps
    a["two_way_legs"] = int(sum(1 - l["one_way"] for l in legs))
    a["legs"] = max(0, len(legs) - ramps)          # ramp legs are not intersection legs
    a["interchange"] = int(ramps > 0 and a["two_way_legs"] <= 2)
    a["has_intersection"] = int(a["legs"] >= 3 or a["roundabout"] == 1)
    # curvature of through lanes (border to border, > 25 m); fallback: all lanes > 15 m
    def _curv(idx):
        return [math.degrees(math.acos(np.clip(lane_heading(R[i], 0, 4) @ lane_heading(R[i], 15, 19), -1, 1))) for i in idx]
    # lanes of the ego road: start heading within 30 deg of the ego heading (or opposite), length > 15 m
    ego_par = [i for i in range(n) if polyline_length(R[i]) > 15 and abs(lane_heading(R[i], 0, 4) @ h) > math.cos(math.radians(30))]
    curv = _curv(ego_par) if ego_par else _curv([i for i in range(n) if polyline_length(R[i]) > 15])
    a["mean_curv_deg"] = float(np.median(curv)) if curv else 0.0
    a["curved"] = int(a["mean_curv_deg"] > 12.0)
    lt = scene["lane_types"]
    ng, nr = int((lt == 1).sum()), int((lt == 2).sum())
    a["n_green"] = ng; a["n_red"] = nr
    a["signal"] = "none" if ng + nr == 0 else ("mixed" if ng and nr else ("green" if ng else "red"))
    a["crosswalk"] = 0  # not represented in the vectorised scene graph
    ty = scene["agent_types"]; S = scene["agent_states"]
    a["n_vehicles_est"] = int((ty == 0).sum()) - (1 if (ty[0] == 0 and abs(S[0, 0]) < 2 and abs(S[0, 1]) < 2) else 0)  # exclude ego
    a["n_pedestrians_est"] = int((ty == 1).sum()); a["n_static_est"] = int((ty == 2).sum())
    # ego-relative occupancy of non-ego vehicles
    fwd = h; left = np.array([-h[1], h[0]])
    occ = dict(front=0, behind=0, left=0, right=0)
    for k in range(1, len(S)):
        if ty[k] != 0: continue
        d = S[k, :2]; x = d @ fwd; y = d @ left
        if abs(x) >= abs(y): occ["front" if x > 0 else "behind"] += 1
        else: occ["left" if y > 0 else "right"] += 1
    for k, v in occ.items(): a[f"occ_{k}"] = int(v > 0); a[f"n_occ_{k}"] = v
    a["num_lanes"] = int(scene["num_lanes"]); a["num_agents"] = int(scene["num_agents"])
    a["topology_class"] = topology_class_from_attrs(a)
    return a


# ----------------------------------------------------------------------------- feature vectors
SIG = {"none": [1, 0, 0], "green": [0, 1, 0], "red": [0, 0, 1], "mixed": [0, 1, 1], "unknown_state": [0, 0.5, 0.5]}
LANE_KEYS = ["legs", "lanes_per_approach", "n_ramps", "roundabout", "curved", "has_intersection"]
AGENT_KEYS = ["n_vehicles_est", "n_pedestrians_est", "n_static_est", "occ_front", "occ_behind", "occ_left", "occ_right"]


def attr_vector(a, level):
    def g(k, default=0.0):
        v = a.get(k); return float(default if v is None else v)
    lane = [g(k) for k in LANE_KEYS] + [float(x) for x in SIG.get(a.get("signal", "none"), [1, 0, 0])]
    if a.get("lanes_per_approach") is None and a.get("multi_lane"):
        lane[1] = 2.5   # "multi-lane" -> at least two
    agent = [g(k) for k in AGENT_KEYS]
    if level == "lane": return np.array(lane)
    if level == "agent": return np.array(agent)
    return np.array(lane + agent)


def control_metrics(U, V, T=200, seed=0):
    """U: [N, D] condition features, V: [N, D] scene features (same D). Returns CCS, SPG(perm), CSC."""
    N = len(U)
    u = U - U.mean(0, keepdims=True); v = V - V.mean(0, keepdims=True)
    un = np.linalg.norm(u, axis=1) + 1e-9; vn = np.linalg.norm(v, axis=1) + 1e-9
    cos = (u * v).sum(1) / (un * vn)
    ccs = float(cos.mean())
    rng = np.random.RandomState(seed); sh = []
    for _ in range(T):
        p = rng.permutation(N)
        sh.append(float(((u[p] * v).sum(1) / (un[p] * vn)).mean()))
    spg = ccs - float(np.mean(sh))
    iu = np.triu_indices(N, 1)
    dc = np.linalg.norm(u[:, None] - u[None], axis=-1)[iu]; dx = np.linalg.norm(v[:, None] - v[None], axis=-1)[iu]
    csc = float(np.corrcoef(dc, dx)[0, 1]) if dc.std() > 0 and dx.std() > 0 else float("nan")
    return dict(CCS=ccs, SPG=spg, CCS_shuffled=float(np.mean(sh)), CSC=csc, N=int(N), T=int(T))


def csc_from_distances(dcond, V):
    v = V - V.mean(0, keepdims=True); N = len(V); iu = np.triu_indices(N, 1)
    dx = np.linalg.norm(v[:, None] - v[None], axis=-1)[iu]; dc = dcond[iu]
    return float(np.corrcoef(dc, dx)[0, 1]) if dc.std() > 0 and dx.std() > 0 else float("nan")


# ----------------------------------------------------------------------------- quality
def agent_ap(gen_centers, gt_centers, deltas=(1.0, 2.0, 3.0)):
    out = {}
    for d in deltas:
        if len(gen_centers) == 0 or len(gt_centers) == 0:
            out[f"AP@{d}"] = 0.0; continue
        D = np.linalg.norm(gen_centers[:, None] - gt_centers[None], axis=-1)
        pairs = sorted([(D[i, j], i, j) for i in range(len(gen_centers)) for j in range(len(gt_centers)) if D[i, j] <= d])
        used_i, used_j, tp = set(), set(), 0
        for dist, i, j in pairs:
            if i in used_i or j in used_j: continue
            used_i.add(i); used_j.add(j); tp += 1
        fp = len(gen_centers) - tp; fn = len(gt_centers) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
        out[f"AP@{d}"] = prec * rec
    out["mAP"] = float(np.mean([out[f"AP@{d}"] for d in deltas]))
    return out


def collision_flags(scene):
    boxes = agent_boxes(scene); ty = scene["agent_types"]; any_c = False; veh_c = False
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if obb_overlap(boxes[i], boxes[j]):
                any_c = True
                if ty[i] == 0 and ty[j] == 0: veh_c = True
    return any_c, veh_c


def structural_validity(scene, gap_tol=2.5, g1_tol_deg=30.0):
    ck = verify_scene(scene, link_tol=gap_tol)
    R = scene["road_points"]; A = succ_adjacency(scene["lane_conn"]); n = len(R)
    S = scene["agent_states"]
    ck["nonneg_sizes"] = bool(np.all(S[:, 6] > 0) and np.all(S[:, 7] > 0) and np.all(S[:, 8] > 0))
    # G0/G1 at links
    g0, g1 = [], []
    for i, j in zip(*np.nonzero(A)):
        if i == j: continue
        g0.append(float(np.linalg.norm(R[i, -1, :2] - R[j, 0, :2])))
        h0, h1 = lane_heading(R[i], 17, 19), lane_heading(R[j], 0, 2)
        g1.append(math.degrees(math.acos(np.clip(h0 @ h1, -1, 1))) if h0.any() and h1.any() else 0.0)
    ck["g0_mean_gap_m"] = float(np.mean(g0)) if g0 else 0.0
    ck["g0_ok"] = bool(all(g <= gap_tol for g in g0))
    ck["g1_mean_deg"] = float(np.mean(g1)) if g1 else 0.0
    ck["g1_violations"] = int(sum(g > g1_tol_deg for g in g1))
    ck["g1_ok"] = ck["g1_violations"] == 0
    # junction connecting-road completeness: every entering boundary lane reaches some exiting boundary lane
    import networkx as nx
    G = nx.DiGraph(); G.add_nodes_from(range(n)); G.add_edges_from([(i, j) for i, j in zip(*np.nonzero(A)) if i != j])
    legs = boundary_legs(scene)
    ins = [l for leg in legs for l in leg["lanes"] if (A[:, l].sum() - A[l, l]) == 0]
    outs = set(l for leg in legs for l in leg["lanes"] if (A[l].sum() - A[l, l]) == 0)
    reach = [any(nx.has_path(G, i, o) for o in outs) for i in ins] if ins and outs else []
    ck["entry_lanes"] = len(ins); ck["entry_lanes_reaching_exit"] = int(sum(reach))
    ck["junction_complete"] = bool(all(reach)) if reach else True
    ck["valid"] = bool(ck["bidirectional"] and ck["no_dangling"] and ck["no_degenerate"] and ck["nonneg_sizes"]
                       and ck["g0_ok"] and ck["g1_ok"] and ck["junction_complete"])
    return ck


# ----------------------------------------------------------------------------- prompt fidelity
def fidelity(pa, sa):
    """pa: parsed prompt attrs, sa: extracted scene attrs -> per-attribute correctness + abs errors."""
    out = {}
    if pa["legs"] is not None: out["legs_ok"] = int(pa["legs"] == sa["legs"]); out["legs_ae"] = abs(pa["legs"] - sa["legs"])
    if pa["lanes_per_approach"] is not None:
        s = sa["ego_approach_lanes"] if sa["ego_approach_lanes"] is not None else sa["lanes_per_approach"]
        out["lanes_ok"] = int(pa["lanes_per_approach"] == s); out["lanes_ae"] = abs(pa["lanes_per_approach"] - s)
    out["ramps_ok"] = int(pa["n_ramps"] == sa["n_ramps"]); out["ramps_ae"] = abs(pa["n_ramps"] - sa["n_ramps"])
    out["roundabout_ok"] = int(pa["roundabout"] == sa["roundabout"])
    out["interchange_ok"] = int(pa["interchange"] == sa["interchange"])
    if pa["signal"] != "unknown_state":
        out["signal_ok"] = int(pa["signal"] == sa["signal"])
    out["vehicles_ae"] = abs(pa["n_vehicles_est"] - sa["n_vehicles_est"])
    out["pedestrians_ae"] = abs(pa["n_pedestrians_est"] - sa["n_pedestrians_est"])
    out["topology_ok"] = int(pa["topology_class"] == sa["topology_class"])
    out["prompt_topology"] = pa["topology_class"]; out["scene_topology"] = sa["topology_class"]
    return out


# ----------------------------------------------------------------------------- driver
def mean_pooled_embedding(embeds_dir, pid, token_len=None):
    import torch
    e = torch.load(os.path.join(embeds_dir, f"{pid}.pt")).float().numpy()
    if token_len is None:
        nz = np.nonzero(np.abs(e).sum(1))[0]; token_len = int(nz.max()) + 1 if len(nz) else 1
    return e[:token_len].mean(0)


def evaluate(scenes_dir, prompts_path=None, embeds_dir=None, shuffled_dir=None, gt_dir=None, T=200):
    scenes = load_scenes(scenes_dir)
    rep = {"scenes_dir": scenes_dir, "n_scenes": len(scenes)}
    # structural + collision
    sv = {sc["sample_id"]: structural_validity(sc) for sc in scenes}
    col = {sc["sample_id"]: collision_flags(sc) for sc in scenes}
    rep["collision_rate_all"] = float(np.mean([c[0] for c in col.values()]))
    rep["collision_rate_vehicles"] = float(np.mean([c[1] for c in col.values()]))
    keys = ["bidirectional", "no_dangling", "no_degenerate", "nonneg_sizes", "g0_ok", "g1_ok", "junction_complete", "valid"]
    rep["structural"] = {k: float(np.mean([v[k] for v in sv.values()])) for k in keys}
    rep["structural"]["mean_asymmetric_links"] = float(np.mean([v["asymmetric_links"] for v in sv.values()]))
    rep["structural"]["mean_dangling_links"] = float(np.mean([v["dangling_links"] for v in sv.values()]))
    rep["structural"]["mean_g0_gap_m"] = float(np.mean([v["g0_mean_gap_m"] for v in sv.values()]))
    rep["structural"]["mean_g1_deg"] = float(np.mean([v["g1_mean_deg"] for v in sv.values()]))
    rep["per_scene_structural"] = sv
    # agent AP
    if gt_dir:
        aps = []
        for sc in scenes:
            gp = os.path.join(gt_dir, sc["sample_id"] + ".pkl")
            if os.path.exists(gp):
                import pickle; gt = pickle.load(open(gp, "rb"))
                aps.append(agent_ap(sc["agent_states"][:, :2], gt["agent_states"][:, :2]))
        rep["agent_ap"] = {k: float(np.mean([a[k] for a in aps])) for k in aps[0]} if aps else "N/A (no matching reference scenes)"
    else:
        rep["agent_ap"] = "N/A: requires ground-truth agent centres for the same conditioning (real nuPlan test scenes not available)"
    # control + fidelity
    if prompts_path:
        prompts = {p["id"]: p for p in json.load(open(prompts_path))}
        pa = {sc["sample_id"]: parse_prompt(prompts[sc["prompt_id"]]["prompt"]) for sc in scenes}
        sa = {sc["sample_id"]: extract_scene_attrs(sc) for sc in scenes}
        rep["per_scene_attrs"] = {sid: {"prompt": pa[sid], "scene": sa[sid]} for sid in sa}
        fid = {sid: fidelity(pa[sid], sa[sid]) for sid in sa}
        rep["per_scene_fidelity"] = fid
        agg = {}
        for k in ["legs_ok", "lanes_ok", "ramps_ok", "roundabout_ok", "interchange_ok", "signal_ok", "topology_ok"]:
            vals = [f[k] for f in fid.values() if k in f]
            agg[k.replace("_ok", "_acc")] = float(np.mean(vals)) if vals else "N/A"
        for k in ["legs_ae", "lanes_ae", "ramps_ae", "vehicles_ae", "pedestrians_ae"]:
            vals = [f[k] for f in fid.values() if k in f]
            agg[k.replace("_ae", "_mae")] = float(np.mean(vals)) if vals else "N/A"
        rep["prompt_fidelity"] = agg
        ids = [sc["sample_id"] for sc in scenes]
        rep["control"] = {}
        for level in ["global", "lane", "agent"]:
            U = np.stack([attr_vector(pa[s], level) for s in ids]); V = np.stack([attr_vector(sa[s], level) for s in ids])
            # per-dimension scaling by the pooled std so no attribute dominates the inner product (NOTES M1)
            sd = np.concatenate([U, V]).std(0) + 1e-6
            rep["control"][level] = control_metrics(U / sd, V / sd, T=T)
            if embeds_dir:
                E = np.stack([mean_pooled_embedding(embeds_dir, scenes[k]["cond_prompt_id"]) for k in range(len(scenes))])
                E = E - E.mean(0, keepdims=True)
                D = np.linalg.norm(E[:, None] - E[None], axis=-1)
                rep["control"][level]["CSC_umt5"] = csc_from_distances(D, V / sd)
            if shuffled_dir:
                sh = {s["sample_id"]: s for s in load_scenes(shuffled_dir)}
                common = [s for s in ids if s in sh]
                if common:
                    Vs = np.stack([attr_vector(extract_scene_attrs(sh[s]), level) for s in common])
                    Uc = np.stack([attr_vector(pa[s], level) for s in common])
                    u = (Uc - Uc.mean(0)) / sd; v = (Vs - Vs.mean(0)) / sd
                    cs = float(((u * v).sum(1) / ((np.linalg.norm(u, axis=1) + 1e-9) * (np.linalg.norm(v, axis=1) + 1e-9))).mean())
                    rep["control"][level]["CCS_shuffled_gen"] = cs
                    rep["control"][level]["SPG_gen"] = rep["control"][level]["CCS"] - cs
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes_dir", required=True); ap.add_argument("--prompts", default=None)
    ap.add_argument("--embeds_dir", default=None); ap.add_argument("--shuffled_dir", default=None)
    ap.add_argument("--gt_dir", default=None); ap.add_argument("--out", required=True); ap.add_argument("--T", type=int, default=200)
    args = ap.parse_args()
    rep = evaluate(args.scenes_dir, args.prompts, args.embeds_dir, args.shuffled_dir, args.gt_dir, args.T)
    json.dump(rep, open(args.out, "w"), indent=1, default=str)
    slim = {k: v for k, v in rep.items() if not k.startswith("per_scene")}
    print(json.dumps(slim, indent=1, default=str))

#!/usr/bin/env python3
"""Metric 3 -- Prompt fidelity (Tier A, all 5 methods). The headline metric.

Two complementary parts, both computed on the SAME common lane-graph
abstraction (graph_extract.extract) so every method is checked the same way:

(A) Explicit-assertion fidelity (ours, defined here; no baseline covers this
    directly). Prompts are parsed for a SMALL set of assertion types we can
    check MECHANICALLY and RELIABLY from a bare lane-graph (no lane-width or
    elevation field required, so it is fair across all 5 methods):
      1. Junction arity claims: "<N>-way junction/intersection", or
         "T-junction"/"T-intersection" (=3). Checked against a format-agnostic
         "junction-like cluster" detector (graph_extract.cluster_junctions):
         endpoints of every lane node within 6 m of each other are merged by
         union-find; a cluster touched by >=3 distinct lane nodes counts as a
         junction. PASS iff some cluster has degree exactly N.
         Negative form ("no <N>-way junction anywhere") also matched and
         scored as PASS iff NO cluster has degree exactly N. (0 negative
         claims were found in the actual 87+92 prompt corpus -- the task
         brief's example phrasing does not literally occur in our prompts;
         reported as 0 applicable rather than faked.)
      2. Closed-loop / roundabout claims: "roundabout", "traffic circle",
         "rotary", or "clos[ing|es] ... into a ... loop" / "forming a loop".
         Checked via graph_extract.has_cycle (a directed-graph cycle of >=3
         nodes in the successor/adjacency edges). PASS iff a cycle exists.
      Assertions that are NOT checked here (stated explicitly, not silently
      passed): lane-count-per-direction / one-way-vs-two-way claims (no
      lane-width or lane-direction field exists uniformly across all 5
      formats -- ScenarioControl and LCTGen carry bare centerlines only, so
      this would be checkable for Tier B's 3 xodr methods only and is
      skipped here to keep Tier A uniform); elevation/grade claims (belong
      to Tier B metric 8, since 2 of 5 methods carry no z at all).

(B) Block/tessellation-count RATIO (informational, not pass/fail): for
    family in {grid, tessellation} prompts that state a block count (via
    "<rows> rows of ... blocks, <n> (blocks )?per row" or "<N>x<M> block
    grid" or a bare "<N> ... blocks" count), we rasterize the generated
    lane-graph onto a 40x40 occupancy grid (lib.rasterize) and count
    enclosed background components (scipy.ndimage.label on the INVERTED
    occupancy grid, excluding the one component touching the grid border)
    as an estimate of enclosed city blocks. This is a coarse, resolution-
    dependent PROXY, not exact block segmentation -- reported as a ratio
    (estimated / requested) and a median absolute relative error, not a
    pass/fail, per the "do not silently score unverifiable claims as
    passes" instruction.

(C) SPG-style shuffled-prompt control (ADOPTED from ScenarioControl's own
    evaluation protocol: sc_metrics.py, "Control adherence" section,
    CCS = mean_i cos(u_i, v_i) [their Eq. 11] and
    SPG = CCS - mean_t CCS(u_perm_t, v) over T random permutations
    [their Eq. 12]). We reimplement the PARSER (phi/u from the prompt,
    f/v from the scene) against OUR prompt schema instead of their
    GPT-4.1-mini BEV-caption parser (their original parser is unreliable on
    our vocabulary). u and v are 6-dim vectors of
    attributes extractable uniformly across all 5 methods:
      u (from prompt text):  [n_way_claim, roundabout_claim(0/1),
                               block_total_claim, max_length_claim_m,
                               elevation_mentioned(0/1), lanes_per_dir_claim]
      v (from generated graph): [max_junction_cluster_degree, has_cycle(0/1),
                               block_count_estimate, bbox_max_dim_m,
                               z_range_span_m(0 if format has no z),
                               node_count_proxy]
    CCS/SPG are computed PER METHOD PER SCOPE (base/novel) over all samples
    with a successfully extracted graph. SPG > 0 means the scene tracks ITS
    OWN prompt more than a randomly reassigned one -- a control against a
    method that just emits plausible-looking maps regardless of the prompt.
    T=200 permutations, seed=0, matching sc_metrics.py's defaults.
"""
import collections
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
import graph_extract as ge

NUM_WORDS = {"one": 1, "a": 1, "an": 1, "single": 1, "two": 2, "three": 3, "four": 4,
             "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def _word_or_digit(tok):
    tok = tok.lower()
    if tok.isdigit():
        return int(tok)
    return NUM_WORDS.get(tok)


# ---------------------------------------------------------------- (A) parsing

def parse_junction_arity_claims(prompt):
    """Returns list of (n:int, polarity:'pos'|'neg')."""
    claims = []
    # Arity is written both ways in our prompt corpus ("6-way radial", "plain four-way
    # junctions"). A digit-only pattern missed the word form in 114 of 250 prompts -- all 48
    # r-set prompts among them -- so n_way was silently 0 for whole families.
    NUM = r"(\d+|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    neg_spans = set()
    for m in re.finditer(rf"\bno\b[^.;]{{0,30}}\b{NUM}[- ]way\b", prompt, re.I):
        v = _word_or_digit(m.group(1))
        if v:
            claims.append((v, "neg"))
        neg_spans.add(m.span())
    for m in re.finditer(rf"\b{NUM}[- ]way\b", prompt, re.I):
        if any(s0 <= m.start() <= s1 for s0, s1 in neg_spans):
            continue
        v = _word_or_digit(m.group(1))
        if v:
            claims.append((v, "pos"))
    if re.search(r"\bno\b[^.;]{0,20}\bT-(junction|intersection)\b", prompt, re.I):
        claims.append((3, "neg"))
    elif re.search(r"\bT-(junction|intersection)\b", prompt, re.I):
        claims.append((3, "pos"))
    # dedupe
    return sorted(set(claims))


def parse_loop_claim(prompt):
    return bool(re.search(
        r"\b(roundabout|traffic circle|rotary)\b|clos\w* .{0,25}into a( single)? loop|forming a loop|closed[- ]?loop",
        prompt, re.I))


def parse_block_total_claim(prompt):
    """Returns int total block count claimed, or None."""
    m = re.search(r"(\d+)\s*x\s*(\d+)\s*block\s*grid", prompt, re.I)
    if m:
        return int(m.group(1)) * int(m.group(2))
    m_rows = re.search(r"\b(\w+)\s+rows?\s+of\b[^.;]{0,60}?\bblocks?\b", prompt, re.I)
    m_percol = re.search(r"\b(\w+)\s+(?:rectangular |square )?blocks?\s+per\s+row\b", prompt, re.I)
    if m_rows and m_percol:
        r = _word_or_digit(m_rows.group(1)); c = _word_or_digit(m_percol.group(1))
        if r and c:
            return r * c
    m_bare = re.search(r"\b(\d+)\s+(?:surrounding |rectangular |square )*blocks\b", prompt, re.I)
    if m_bare:
        return int(m_bare.group(1))
    return None


def parse_max_length_m(prompt):
    vals = lib.extract_numbers_with_unit(prompt)
    return max(vals) if vals else None


def parse_elevation_mentioned(prompt):
    return bool(re.search(r"\b(elevation|climb|grade|hill|slope|descend|sunken|viaduct|overpass|underpass|bridge|z-axis|z axis)\b", prompt, re.I))


def parse_lanes_per_direction(prompt):
    m = re.search(r"\b(\w+)[- ]lane[s]?\s+per\s+direction\b", prompt, re.I)
    if m:
        v = _word_or_digit(m.group(1))
        if v:
            return v
    m2 = re.search(r"\bone lane each direction\b", prompt, re.I)
    if m2:
        return 1
    return None


# ------------------------------------------------------------- (B) block est.

def estimate_block_count(graph, grid=40):
    from scipy import ndimage
    pts_list = [n["pts"] for n in graph["nodes"] if len(n["pts"]) >= 2]
    if not pts_list:
        return None
    occ = lib.rasterize(pts_list, grid=grid).reshape(grid, grid)
    bg = (occ < 0.5).astype(np.uint8)
    lbl, nlab = ndimage.label(bg, structure=np.ones((3, 3)))
    if nlab == 0:
        return 0
    border_labels = set(lbl[0, :]) | set(lbl[-1, :]) | set(lbl[:, 0]) | set(lbl[:, -1])
    border_labels.discard(0)
    enclosed = [l for l in range(1, nlab + 1) if l not in border_labels]
    return len(enclosed)


# --------------------------------------------------------------- (C) SPG vectors

def u_vector(prompt):
    arity = parse_junction_arity_claims(prompt)
    n_way = next((n for n, pol in arity if pol == "pos"), 0)
    loop = 1.0 if parse_loop_claim(prompt) else 0.0
    block = parse_block_total_claim(prompt) or 0
    maxlen = parse_max_length_m(prompt) or 0.0
    elev = 1.0 if parse_elevation_mentioned(prompt) else 0.0
    lanes = parse_lanes_per_direction(prompt) or 0
    return np.array([n_way, loop, block, maxlen, elev, lanes], dtype=np.float64)


U_DIMS = ["n_way", "loop", "block_total", "max_length_m", "elevation", "lanes_per_dir"]
V_DIMS = ["max_junction_degree", "has_cycle", "block_estimate", "bbox_max_dim_m",
          "z_span_m", "lanes_per_road"]


def v_vector(graph):
    n_junc, degrees = ge.cluster_junctions(graph)
    max_deg = max(degrees) if degrees else 0
    cyc = 1.0 if ge.has_cycle(graph) else 0.0
    block_est = estimate_block_count(graph) or 0
    xmin, xmax, ymin, ymax = graph["extent"]
    bbox = max(xmax - xmin, ymax - ymin)
    zr = graph.get("z_range")
    zspan = (zr[1] - zr[0]) if zr else 0.0
    # Pair lanes-per-direction against a MEASURED lane count, not node count: the prompt claim
    # is 1-4 while node count is in the hundreds, so the old pairing compared incommensurable
    # quantities and could only ever act as a size term.
    lanes_meas = graph.get("median_lanes_per_road")
    if lanes_meas is None:
        deg = collections.Counter()
        for a, b in graph.get("edges", []):
            deg[a] += 1
        par = [c for c in deg.values()] or [0]
        lanes_meas = float(np.median(par))
    return np.array([max_deg, cyc, block_est, bbox, zspan, float(lanes_meas)], dtype=np.float64)


def control_metrics(U, V, T=200, seed=0):
    """CCS/SPG with per-dimension standardisation.

    Mean-centring alone left the six axes on their native units, so the cosine was carried
    almost entirely (99.8% of the centred dot product, measured) by max_length vs bbox --
    i.e. it scored "is the map the right size" and nothing else, while junction arity, loops,
    blocks and elevation contributed ~0%. Dividing each dimension by its own standard
    deviation puts the axes on equal footing, which is what the metric is supposed to measure.

    Rows whose prompt vector is entirely zero carry no claim to check, so they are dropped
    rather than contributing a degenerate cosine; N reports the rows actually used.
    """
    U = np.asarray(U, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    keep = np.abs(U).sum(1) > 0
    U, V = U[keep], V[keep]
    N = len(U)
    if N < 3:
        return None
    u = U - U.mean(0, keepdims=True)
    v = V - V.mean(0, keepdims=True)
    u = u / (u.std(0, keepdims=True) + 1e-9)
    v = v / (v.std(0, keepdims=True) + 1e-9)
    un = np.linalg.norm(u, axis=1) + 1e-9
    vn = np.linalg.norm(v, axis=1) + 1e-9
    cos = (u * v).sum(1) / (un * vn)
    ccs = float(cos.mean())
    rng = np.random.RandomState(seed)
    sh = []
    for _ in range(T):
        p = rng.permutation(N)
        sh.append(float(((u[p] * v).sum(1) / (un[p] * vn)).mean()))
    spg = ccs - float(np.mean(sh))
    return {"CCS": ccs, "CCS_shuffled_mean": float(np.mean(sh)), "SPG": spg,
            "N": N, "N_dropped_zero_u": int((~keep).sum()), "T": T}


# ------------------------------------------------------------------- driver

def run():
    result = {"assertions": {}, "block_ratio": {}, "spg_control": {}}
    for method in lib.METHODS:
        for scope, ids in lib.SCOPE_PAIRS:
            src = scope
            arity_n = arity_pass = 0
            loop_n = loop_pass = 0
            block_ratios = []
            U_list, V_list = [], []
            for map_id in ids:
                prompt = lib.get_prompt(map_id, src)
                graph = ge.extract(method, map_id, src)
                if not graph.get("ok"):
                    continue
                n_junc, degrees = ge.cluster_junctions(graph)
                deg_set = set(degrees)

                for n, pol in parse_junction_arity_claims(prompt):
                    arity_n += 1
                    if pol == "pos":
                        arity_pass += int(n in deg_set)
                    else:
                        arity_pass += int(n not in deg_set)

                if parse_loop_claim(prompt):
                    loop_n += 1
                    loop_pass += int(ge.has_cycle(graph))

                bclaim = parse_block_total_claim(prompt)
                fam = lib.family_of(map_id, src)
                if bclaim and fam in ("grid", "tessellation"):
                    est = estimate_block_count(graph)
                    if est is not None:
                        block_ratios.append({"id": map_id, "claimed": bclaim, "estimated": est,
                                              "ratio": est / bclaim if bclaim else None,
                                              "abs_rel_err": abs(est - bclaim) / bclaim if bclaim else None})

                U_list.append(u_vector(prompt))
                V_list.append(v_vector(graph))

            key = f"{method}|{scope}"
            result["assertions"][key] = {
                "junction_arity": {"n_applicable": arity_n, "n_pass": arity_pass,
                                    "rate": (arity_pass / arity_n) if arity_n else None},
                "loop_roundabout": {"n_applicable": loop_n, "n_pass": loop_pass,
                                     "rate": (loop_pass / loop_n) if loop_n else None},
            }
            if block_ratios:
                errs = [b["abs_rel_err"] for b in block_ratios]
                result["block_ratio"][key] = {
                    "n": len(block_ratios), "median_abs_rel_err": float(np.median(errs)),
                    "mean_abs_rel_err": float(np.mean(errs)), "details": block_ratios,
                }
            else:
                result["block_ratio"][key] = {"n": 0, "median_abs_rel_err": None, "mean_abs_rel_err": None, "details": []}

            if len(U_list) >= 3:
                U = np.stack(U_list); V = np.stack(V_list)
                sd = np.concatenate([U, V]).std(0) + 1e-6
                cm = control_metrics(U / sd, V / sd, T=200, seed=0)
                result["spg_control"][key] = cm
            else:
                result["spg_control"][key] = None
    return result


if __name__ == "__main__":
    r = run()
    lib.save_json(r, os.path.join(lib.PARTIALS, "m3_fidelity.json"))
    for k, v in r["assertions"].items():
        ja, lr = v["junction_arity"], v["loop_roundabout"]
        print(f"{k:28s} arity {ja['n_pass']}/{ja['n_applicable']}  loop {lr['n_pass']}/{lr['n_applicable']}")
    for k, v in r["spg_control"].items():
        if v:
            print(f"{k:28s} CCS={v['CCS']:+.3f} SPG={v['SPG']:+.3f} (N={v['N']})")

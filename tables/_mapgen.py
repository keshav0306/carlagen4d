"""Pooled text-to-map metrics over the four prompt sets, from the quant results and the VLM judge.

Pooling (every quantity is pooled over the prompt sets present in the results):
  Success  m1_success overall rate (manifest-adjudicated parseable artifact)
  Conn.    m2_structural connected_component_coverage, n-weighted over sets
  Div.     m4_diversity effective_cluster_ratio (distinct layouts / samples), n-weighted over sets
  Ext.     m5_extent per-set median coverage ratio, n-weighted over the non-base sets
  SPG      m3_fidelity spg_control SPG, N-weighted over sets (N = prompts with a checkable claim)
  VLM      mean over judgements of the mean of the four 0-5 axes (adherence, topology,
           geometry, image/file consistency)
  Load     m6_tierB loadable fraction (OpenDRIVE methods only)
  Elev.    m6_tierB fraction of elevation/composite-family outputs with non-zero grade
"""
import json
import os

METHODS = ["ScenarioControl", "LCTGen", "ML-SceGen", "OmniTester", "Ours"]
AXES4 = ["prompt_adherence", "topology_correctness", "geometric_plausibility",
         "image_file_consistency"]


def load_quant(path):
    """results.json from quant/run_all.py, or the partials/ directory."""
    if os.path.isdir(path):
        return {k: json.load(open(os.path.join(path, k + ".json")))
                for k in ("m1_success", "m2_structural", "m3_fidelity", "m4_diversity",
                          "m5_extent", "m6_tierB")}
    return json.load(open(path))


def _wavg(pairs):
    pairs = [(v, n) for v, n in pairs if v is not None and n]
    return sum(v * n for v, n in pairs) / sum(n for _, n in pairs) if pairs else None


def _keys(d, m):
    return [k for k in d if isinstance(k, str) and k.split("|")[0] == m and "|" in k]


def pooled(q, judge_path=None, ext_exclude_base=True):
    out = {}
    m1, m2, m3, m4, m5, m6 = (q[k] for k in ("m1_success", "m2_structural", "m3_fidelity",
                                               "m4_diversity", "m5_extent", "m6_tierB"))
    vlm = {}
    if judge_path:
        acc = {}
        for r in json.load(open(judge_path)):
            s = r.get("scores") or {}
            vals = [s.get(a) if isinstance(s.get(a), (int, float)) else 0 for a in AXES4]
            acc.setdefault(r["method"], []).append(sum(vals) / len(vals))
        vlm = {m: sum(v) / len(v) for m, v in acc.items()}
    for m in METHODS:
        r = {}
        r["success"] = (m1.get("overall", {}).get(m) or {}).get("rate")
        r["conn"] = _wavg([(m2[k]["aggregate"]["connected_component_coverage"], m2[k]["n_analyzed"])
                           for k in _keys(m2, m) if m2[k].get("aggregate")])
        r["div"] = _wavg([(m4[k]["effective_cluster_ratio"], m4[k]["n"]) for k in _keys(m4, m)])
        s5 = m5["summary"]
        r["ext"] = _wavg([(s5[k]["median_coverage_ratio"], s5[k]["n"]) for k in _keys(s5, m)
                          if not (ext_exclude_base and k.endswith("|base"))])
        sp = m3["spg_control"]
        r["spg"] = _wavg([(sp[k]["SPG"], sp[k]["N"]) for k in _keys(sp, m)])
        r["spg_n"] = sum(sp[k]["N"] for k in _keys(sp, m))
        r["vlm"] = vlm.get(m)
        ld = m6["loadability"]
        lk = _keys(ld, m)
        if lk:
            att = sum(ld[k]["n_attempted"] for k in lk)
            r["load"] = sum(ld[k]["n_loadable"] for k in lk) / att if att else None
            r["elev"] = (m6["elevation"].get(m) or {}).get("fraction_non_flat_of_generated")
        else:
            r["load"] = r["elev"] = None
        out[m] = r
    return out

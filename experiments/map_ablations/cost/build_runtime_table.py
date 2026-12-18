#!/usr/bin/env python3
"""Runtime and repair iterations per prompt, for every system on the 30-prompt subset.
Re-runnable; reads <root>/runs/ + <root>/logs/ only, writes <root>/runtime_repairs.json.

    python build_runtime_table.py --root $CARLAGEN4D_OUT/map_ablations/subset30

Definitions (the same for every arm that has a loop):
  runtime        wall-clock seconds for the prompt, as recorded by the system's own driver
                 (ours/high-level API: result.json `seconds`; OmniTester: attempts.json `seconds`;
                  ML-SceGen: the per-prompt time its driver prints in logs/mlscegen.log)
  LLM calls      API calls for the prompt (result.json `llm_calls`; OmniTester: counted from
                 the per-attempt reply files; ML-SceGen: stage reply files)
  repair iters   generate->check->regenerate cycles AFTER the first artifact:
                 ours / high-level API: compile-loop runs - 1  (each run = compile + render + diagnostics)
                 OmniTester:   attempts - 1          (each attempt = netgen + netconvert + evaluator)
                 ML-SceGen:    0, it is a fixed 3-stage pipeline with no feedback loop
"""
import argparse, json, os, glob, re, sys, statistics as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from common import paths  # noqa: E402

_ap = argparse.ArgumentParser()
_ap.add_argument("--root", default=os.path.join(paths.OUT, "map_ablations", "subset30"))
_ap.add_argument("--subset", default=os.path.join(paths.PROMPTS, "subset30.json"))
_ap.add_argument("--omnitester-raised-cap", nargs="*", default=[],
                 help="prompt ids OmniTester was re-run on at a raised per-call output cap; "
                      "an extra summary excludes them")
_A = _ap.parse_args()
HERE = _A.root
SUB = [p["id"] for p in json.load(open(_A.subset))]

def loop_arm(arm):
    out = {}
    for pid in SUB:
        f = os.path.join(HERE, "runs", arm, pid, "result.json")
        if not os.path.exists(f):
            out[pid] = None; continue
        r = json.load(open(f))
        out[pid] = dict(seconds=r.get("seconds"), calls=r.get("llm_calls"),
                        repairs=max((r.get("runs") or 1) - 1, 0), out_tok=r.get("output_tokens"),
                        finished=bool(r.get("finished")), stopped_on=r.get("stopped_on"))
    return out

def omnitester():
    out = {}
    for pid in SUB:
        d = os.path.join(HERE, "runs", "omnitester", pid, "seed_0")
        f = os.path.join(d, "attempts.json")
        if not os.path.exists(f):
            out[pid] = None; continue
        a = json.load(open(f))
        n = len(a["attempts"])
        # calls: interpreter once, then per attempt netgen + VLM description + evaluator
        calls = len(glob.glob(os.path.join(d, "netgen_reply_attempt*.md"))) + \
                len(glob.glob(os.path.join(d, "vlm_description_attempt*.txt"))) + \
                len(glob.glob(os.path.join(d, "evaluator_attempt*.md"))) + \
                (1 if os.path.exists(os.path.join(d, "interpreter_description.txt")) else 0)
        out[pid] = dict(seconds=a.get("seconds"), calls=calls, repairs=n - 1,
                        finished=a.get("converged_at") is not None,
                        raised_cap=pid in _A.omnitester_raised_cap)
    return out

def mlscegen():
    out = {pid: None for pid in SUB}
    lp = os.path.join(HERE, "logs", "mlscegen.log")
    if not os.path.exists(lp):
        return out
    for l in open(lp):
        m = re.match(r"\[b2\] (\S+)/s0: (\S+).*\((\d+)s\)", l)
        if m and m.group(1) in out:
            d = os.path.join(HERE, "runs", "mlscegen", m.group(1), "seed_0")
            out[m.group(1)] = dict(seconds=float(m.group(3)), repairs=0,
                                   calls=len(glob.glob(os.path.join(d, "llm_stage*_reply.txt"))),
                                   finished=m.group(2) == "ALL_PASS")
    return out

ARMS = {"ours": ("Ours (DSL + compile loop)", loop_arm("ours")),
        "ours_matched": ("Ours, matched budget", loop_arm("ours_matched")),
        "high_level_api": ("High-level road API (SUMO)", loop_arm("high_level_api")),
        "open_weight": ("Ours, open-weight model", loop_arm("open_weight")),
        "omnitester": ("OmniTester", omnitester()),
        "mlscegen": ("ML-SceGen", mlscegen())}

def summ(rows, key):
    v = [r[key] for r in rows.values() if r and r.get(key) is not None]
    return dict(n=len(v), mean=st.mean(v), median=st.median(v), max=max(v), total=sum(v)) if v else None

S = {}
for a, (lab, rows) in ARMS.items():
    S[a] = dict(label=lab, seconds=summ(rows, "seconds"), calls=summ(rows, "calls"),
                repairs=summ(rows, "repairs"),
                repairs_dist={k: sum(1 for r in rows.values() if r and r["repairs"] == k)
                              for k in sorted({r["repairs"] for r in rows.values() if r})})
# OmniTester without the prompts that needed a raised per-call output cap
omd = {k: v for k, v in ARMS["omnitester"][1].items() if k not in set(_A.omnitester_raised_cap)}
S["omnitester_default_cap"] = dict(label="OmniTester (default cap prompts only)",
                                   seconds=summ(omd, "seconds"), calls=summ(omd, "calls"),
                                   repairs=summ(omd, "repairs"))
json.dump(dict(summary=S, per_prompt={a: r for a, (_, r) in ARMS.items()}),
          open(os.path.join(HERE, "runtime_repairs.json"), "w"), indent=1)

for a in S:
    sec = S[a].get("seconds") or {}
    print(f"{S[a]['label']:40s} n={sec.get('n', 0):3d}")
print("wrote", os.path.join(HERE, "runtime_repairs.json"))

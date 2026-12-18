#!/usr/bin/env python3
"""Score finished bundles and write results.json.

Metric definitions are NOT reimplemented here: this drives the paper's own
evaluate_bundles.py (deterministic collision / heading-discontinuity metrics
and BEV rendering), judge_bundles.py (VLM judge) and summarize_method.py
(bootstrap CIs), so every metric follows one definition for every method.

    python tally.py --out $CARLAGEN4D_OUT/trajectory_eval --methods ours,ttsg
Expects <out>/ours/bundles/<pid>/bundle.json (run_ours.py) and <out>/ttsg/<pid>/bundle.json
(TTSG harness, see ttsg_harness/). Writes <out>/results.json.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from common import paths  # noqa: E402

ROOT = Path(paths.REPO)
COMMON = HERE
PY = sys.executable
MANIFEST = HERE / "prompts/trajectory_prompts_town01.json"
TRAJ_OUT = Path(os.environ.get("TRAJ_EVAL_OUT", os.path.join(paths.OUT, "trajectory_eval")))

JUDGE_ENV = {"JUDGE_MODEL": os.environ.get("JUDGE_MODEL", "claude-sonnet-5")}


def run(cmd, env=None):
    e = os.environ.copy()
    e.update(JUDGE_ENV)
    e["PYTHONPATH"] = paths.SRC
    if env:
        e.update(env)
    r = subprocess.run(cmd, env=e, capture_output=True, text=True, cwd=str(ROOT))
    if r.returncode:
        print("  ! failed:", " ".join(str(c) for c in cmd[:4]), r.stderr[-600:])
    return r


def score_method(name, bundles, evaldir, workers, manifest=None):
    manifest = manifest or MANIFEST
    evaldir.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] deterministic metrics + BEV")
    run([PY, str(COMMON / "evaluate_bundles.py"), "--manifest", str(manifest),
         "--bundles", str(bundles), "--output-dir", str(evaldir),
         "--method", name])
    metrics = evaldir / "trajectory_metrics.json"
    if not metrics.exists():
        print(f"[{name}] no trajectory_metrics.json; skipping")
        return None
    print(f"[{name}] VLM judge (claude-sonnet-5, temperature 0)")
    run([PY, str(COMMON / "judge_bundles.py"), "--metrics", str(metrics),
         "--output-dir", str(evaldir / "judgments"), "--workers", str(workers)])
    print(f"[{name}] bootstrap summary")
    run([PY, str(COMMON / "summarize_method.py"), "--metrics", str(metrics),
         "--judgments", str(evaldir / "judgments"),
         "--output-dir", str(evaldir / "final")])
    s = evaldir / "final/summary.json"
    if not s.exists():
        return None
    summary = json.loads(s.read_text())
    # summarize_method.py nests the numbers under aggregates.<stratum>; the
    # cross-method table uses the all-100 stratum.
    flat = dict(summary.get("aggregates", {}).get("all_100", {}))
    flat["strata"] = {k: v for k, v in summary.get("aggregates", {}).items()
                      if k != "all_100"}
    flat["method"] = summary.get("method")
    return flat



# Failure-cause classification -------------------------------------------------
# The deliverables require separating prompts that failed for ENVIRONMENTAL
# reasons (this host's CARLA dying, a server that never came up, Blender absent)
# from prompts that failed METHODOLOGICALLY (the method itself could not realise
# the scenario). Only the latter say anything about a method's quality; the
# former measure this machine. Anything unrecognised is left "unclassified"
# rather than being quietly counted as either.
_ENVIRONMENTAL_MARKERS = (
    "time-out of",
    "failed to connect to carla",
    "waiting for the simulator",
    "segmentation fault",
    "blender",
    "server would not start",
)
_METHODOLOGICAL_MARKERS = (
    "no_valid_road",
    "failed_to_spawn",
    "unmatched road",
    "generation_failed",
    "planning",
    # TTSG route/runtime crashes: its planner returns a road or waypoint its own
    # executor cannot follow, so they are counted as methodological.
    "object has no attribute 'next'",
    "object has no attribute 'lane_id'",
)
# Deliberately NOT classified: "IndexError: list index out of range". It is the
# exact symptom produced by the defective merged graph cache on our side (a
# Town02 spawn retrieved against a graph holding only Town01 nodes), so it
# cannot be attributed to TTSG without checking the cache used for that run.


def classify_failure(text: str) -> str:
    t = (text or "").lower()
    for m in _ENVIRONMENTAL_MARKERS:
        if m in t:
            return "environmental"
    for m in _METHODOLOGICAL_MARKERS:
        if m in t:
            return "methodological"
    return "unclassified"


def failure_breakdown(method: str, out_root: Path, manifest=None) -> dict:
    """Classify each failed prompt, reading whichever status file the method writes."""
    buckets = {"environmental": [], "methodological": [], "unclassified": [],
               "unattempted": []}
    detail = {}
    attempted = set()
    if method == "ttsg":
        paths = sorted((out_root / "ttsg").glob("p*/execution_status.json"))
        for f in paths:
            d = json.loads(f.read_text())
            attempted.add(d.get("prompt_id", f.parent.name))
            if d.get("success"):
                continue
            pid = d.get("prompt_id", f.parent.name)
            reason = str(d.get("error", ""))
            buckets[classify_failure(reason)].append(pid)
            detail[pid] = reason[:200]
    else:
        paths = sorted((out_root / method / "bundles").glob("*/bundle.json"))
        for f in paths:
            d = json.loads(f.read_text())
            attempted.add(d.get("prompt_id", f.parent.name))
            if d.get("status") == "ok":
                continue
            pid = d.get("prompt_id", f.parent.name)
            reason = str(d.get("failure_reason", ""))
            # Our bundle reason is generic ("missing required output(s): ...").
            # The actual cause is in the preserved attempt log, so consult that
            # first; without one the failure stays honestly unclassified.
            attempt = out_root / method / "logs" / "attempts" / (pid + "_execute.log")
            evidence = reason
            if attempt.exists():
                tail = attempt.read_text(errors="ignore")[-4000:]
                kind = classify_failure(tail)
                if kind != "unclassified":
                    buckets[kind].append(pid)
                    detail[pid] = (reason[:80] + " || from attempt log: "
                                   + tail.strip().splitlines()[-1][:120])
                    continue
                evidence = reason + " || " + tail[-200:]
            buckets[classify_failure(evidence)].append(pid)
            detail[pid] = evidence[:200]
    all_ids = [r["prompt_id"] for r in
               json.loads((manifest or MANIFEST).read_text())["prompts"]]
    # The status files on disk cover every prompt ever run, but this breakdown must describe
    # the prompts the manifest actually scores. Without this, a subset run reports failures and
    # an attempted_count drawn from the whole suite, and success_rate_attempted becomes
    # meaningless (49 successes over 78 attempts, when only 50 were in scope).
    scope = set(all_ids)
    attempted &= scope
    for k in buckets:
        buckets[k] = [p for p in buckets[k] if p in scope]
    detail = {k: v for k, v in detail.items() if k in scope}
    buckets["unattempted"] = [p for p in all_ids if p not in attempted]
    return {"counts": {k: len(v) for k, v in buckets.items()},
            "prompt_ids": buckets, "reasons": detail,
            "attempted_count": len(attempted)}


def towns_from_bundles(method: str, out_root: Path) -> dict:
    """Realised town per prompt, read from the bundles the method actually wrote.

    Our runner logs the town it assigned in runlog.jsonl, but TTSG does not use
    that file, so its towns come from each bundle's map_name. Recording the
    realised distribution (not just the intended one) is a deliverable.
    """
    counts = {}
    if method == "ttsg":
        paths = sorted((out_root / "ttsg").glob("p*/bundle.json"))
    else:
        paths = sorted((out_root / method / "bundles").glob("*/bundle.json"))
    for f in paths:
        try:
            t = json.loads(f.read_text()).get("map_name")
        except Exception:
            continue
        if t:
            counts[t] = counts.get(t, 0) + 1
    return counts


def realized_towns(runlog):
    if not runlog.exists():
        return {}
    counts = {}
    for line in runlog.read_text().splitlines():
        try:
            row = json.loads(line)
        except Exception:
            continue
        t = row.get("town")
        if t:
            counts[t] = counts.get(t, 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=TRAJ_OUT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--methods", default="ours,ttsg")
    ap.add_argument("--manifest", type=Path, default=MANIFEST,
                    help="prompt manifest to score against")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    results = {
        "protocol": {
            "prompt_manifest": str(args.manifest),
            "prompt_count": len(manifest["prompts"]),
            "prompt_ids": (manifest.get("subset_rule")
                           or f"{manifest['prompts'][0]['prompt_id']}-"
                              f"{manifest['prompts'][-1]['prompt_id']}"),
            "samples_per_prompt": 1,
            "seed": 0,
            "simulation_steps": 300,
            "generation_model": "claude-sonnet-5",
            "generation_provider": "Anthropic Messages API (carlagen4d/anthropic_agent.py)",
            "judge_model": "claude-sonnet-5",
            "judge_temperature": 0,
            "failures_retained_in_denominator": True,
            "metrics_computed_over_successful_executions": True,
            "towns_ours_and_ttsg": sorted({p.get("town", "Town01") for p in manifest["prompts"]}),
            "carla_version_ours_ttsg": "0.9.15",
        },
        "baseline_revisions": {
            "ttsg": "155e9c148ac668a8e85d91550d9884246288ad38",
            "chatscene": "045f2781fe4e477da4a7a2e953ee1775331dd5d9",
        },
        "methods": {},
    }

    for name in args.methods.split(","):
        name = name.strip()
        # TTSG writes <root>/<prompt-id>/bundle.json; ours uses <root>/bundles/<prompt-id>/.
        bundles = args.out / name / "bundles"
        if not bundles.exists():
            bundles = args.out / name
        if not bundles.exists():
            print(f"[{name}] no bundles at {bundles}; skipping")
            continue
        summary = score_method(name, bundles, args.out / name / "evaluation",
                               args.workers, args.manifest)
        if summary is None:
            continue
        summary["realized_town_counts"] = (
            realized_towns(args.out / name / "runlog.jsonl")
            or towns_from_bundles(name, args.out))
        summary["realized_town_counts_from_bundles"] = towns_from_bundles(
            name, args.out)
        breakdown = failure_breakdown(name, args.out, args.manifest)
        summary["failure_breakdown"] = breakdown

        # summarize_method.py scores against the fixed 100-prompt denominator,
        # which is correct for a COMPLETE run (the protocol retains failures in
        # it) but wrong mid-run: a prompt that has not been attempted yet is not
        # a failure. Report attempted-based numbers alongside, and mark the
        # 100-denominator rate provisional until every prompt has been attempted.
        attempted = breakdown["attempted_count"]
        unattempted = breakdown["counts"]["unattempted"]
        succ = summary.get("success_count") or 0
        summary["attempted_count"] = attempted
        summary["unattempted_count"] = unattempted
        summary["complete"] = unattempted == 0
        summary["success_rate_attempted"] = (
            round(succ / attempted, 4) if attempted else None)
        summary["failure_count_attempted"] = max(attempted - succ, 0)
        if unattempted:
            summary["success_rate_note"] = (
                f"PROVISIONAL: {unattempted} of {len(manifest['prompts'])} "
                f"prompts have not been attempted yet and are NOT failures. "
                f"`success_rate` uses the fixed 100-prompt denominator and is "
                f"only meaningful once `complete` is true; use "
                f"`success_rate_attempted` for an interim read.")
        results["methods"][name] = summary

    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("wrote", args.out / "results.json")


if __name__ == "__main__":
    main()

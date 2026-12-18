"""Tally the DSL / compile-loop ablation on the 50-prompt subset.

    python tally.py --root $CARLAGEN4D_OUT/map_ablations/dsl_ablation
Expects <root>/A_ours, <root>/C_no_loop, <root>/B_no_dsl (run_arm.py --out-root ...), each
holding <prompt id>/result.json (+ map.xodr). Writes <root>/results.json and RESULTS.md;
tables/tab_dsl_ablation.py prints the table from results.json.

All three arms were run by the same driver, under the same 1200 s graceful budget, and are
scored on the same definition. Ours is NOT lifted from the main 250-prompt run: those runs had
no budget, and for two of the four prompt sets the driver of the day wrote a result file
carrying neither `finished` nor any token count, so two thirds of the subset could not be scored
the way the arms are.

Note what `clean` means per arm. For Ours and for no-DSL it is the agent declaring completion,
which requires a clean compile and passing routes. The single-shot arm never gets to declare
anything, so for it `clean` means its one compile produced no errors -- a weaker bar, and one
that flatters that arm rather than the others.
"""
import argparse, json, os, sys, glob, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from common import paths  # noqa: E402

SUB = json.load(open(os.path.join(HERE, 'subset50.json')))
for _it in SUB:
    _it['scope'] = _it.get('set', _it.get('scope'))
SCOPES = ['base', 'ordinary', 'novel', 'complex']
LABEL = {s: s for s in SCOPES}
ROOT = os.path.join(paths.OUT, 'map_ablations', 'dsl_ablation')





def arm_rows(arm):
    for it in SUB:
        p = os.path.join(ROOT, arm, it['id'], 'result.json')
        r = json.load(open(p)) if os.path.isfile(p) else {}
        yield it, r, os.path.isfile(os.path.join(ROOT, arm, it['id'], 'map.xodr'))


def summarise(name, rows, budget):
    rows = list(rows)
    n = len(rows)
    # base/novel prompts for Ours were produced by an older driver that writes map_result.json
    # with only {layout, ok, seconds}: no `finished`, no token or call counts. Those runs are
    # therefore NOT comparable on the clean-compile definition the arms use, and are reported
    # as incomplete rather than silently counted as failures.
    comparable = sum(1 for _, r, _ in rows if 'finished' in r)
    fin = sum(1 for _, r, _ in rows if r.get('finished'))
    mp = sum(1 for _, _, m in rows if m)
    tb = sum(1 for _, r, _ in rows if r.get('stopped_on') == 'time_budget')
    tok = [r.get('output_tokens') or 0 for _, r, _ in rows if r]
    sec = [r.get('seconds') or 0 for _, r, _ in rows if r]
    per = {}
    for sc in SCOPES:
        sel = [(i, r) for i, r, _ in rows if i['scope'] == sc]
        per[sc] = (sum(1 for _, r in sel if r.get('finished')), len(sel))
    return dict(name=name, n=n, comparable=comparable, fin=fin, mp=mp, tb=tb, budget=budget,
                tok=sum(tok) / max(len(tok), 1), sec=sum(sec) / max(len(sec), 1), per=per)


def per_run_rows():
    """Every run of every arm, flattened, so the summary can be recomputed or re-cut later."""
    out = []
    for arm, key in (("A_ours", "Ours (DSL + loop)"),
                     ("C_no_loop", "no loop (DSL, single shot)"),
                     ("B_no_dsl", "no DSL (raw OpenDRIVE, loop)")):
        for it, r, has_map in arm_rows(arm):
            out.append(dict(arm=arm, arm_label=key, prompt_id=it["id"], scope=it["scope"],
                            family=it.get("family"), finished=bool(r.get("finished")),
                            map_produced=has_map, stopped_on=r.get("stopped_on"),
                            runs=r.get("runs"), llm_calls=r.get("llm_calls"),
                            output_tokens=r.get("output_tokens"), seconds=r.get("seconds"),
                            errors=r.get("errors"), warnings=r.get("warnings"),
                            stop_reason=r.get("stop_reason")))
    return out


def save(S, rows):
    import datetime
    here = ROOT
    os.makedirs(here, exist_ok=True)
    json.dump(dict(generated=datetime.datetime.now().isoformat(timespec="seconds"),
                   budget_seconds=float(os.environ.get("ABLATION_TIME_BUDGET", "1200")), n_prompts=len(SUB), summary=S, runs=rows),
              open(os.path.join(here, "results.json"), "w"), indent=1)

    L = ["# Map-generation ablation: DSL and compile loop", "",
         f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M}. "
         f"{len(SUB)} prompts, 1200 s graceful wall-clock budget per run, three arms, "
         f"{3 * len(SUB)} runs total.", "",
         "All three arms share one driver, one budget, one model and one definition of success. "
         "Ours is re-run here rather than lifted from the main 250-prompt sweep, which had no "
         "budget and whose base/novel result files carry neither `finished` nor token counts.",
         "",
         "| arm | clean | map produced | budget stops | mean tokens | mean s | base | ordinary | novel | complex |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for x in S:
        per = "|".join(f" {x['per'][k][0]}/{x['per'][k][1]} " for k in SCOPES)
        L.append(f"| {x['name']} | {x['fin']}/{x['n']} | {x['mp']} | {x['tb']} | "
                 f"{x['tok']:.0f} | {x['sec']:.0f} |{per}|")
    L += ["",
          "## Reading the table", "",
          "- **clean** is not the same bar for every arm. For Ours and for no-DSL it means the "
          "agent *declared* completion, which requires a clean compile and passing route checks. "
          "The single-shot arm never gets to declare anything, so for it clean means its one "
          "compile reported no errors -- a weaker bar that flatters that arm.",
          "- **budget stops** are graceful: the agent stops before its next call and keeps the "
          "last map it produced, so a stopped run is not scored as producing nothing.",
          "- The subset gives each prompt set equal weight (13/13/12/12) rather than matching the "
          "full suite's proportions, because complex prompts are 5% of the suite and are exactly "
          "where a DSL and a compile loop should matter. Numbers here are therefore not "
          "comparable with the full 250-prompt evaluation.",
          "",
          "## Reproducing", "",
          "```",
          "bash run_dsl_ablation.sh               # arms A, C, B on subset50.json",
          "python tally.py --root <root>          # writes results.json and this file",
          "```", "",
          "Arms are defined in `arms.py`: arm C subclasses the real LayoutAgent so only the "
          "iteration is removed, and arm B is a separate agent that writes OpenDRIVE directly "
          "while keeping the same feedback loop.", ""]
    open(os.path.join(here, "RESULTS.md"), "w").write("\n".join(L))
    print("wrote results.json and RESULTS.md")


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT)
    ROOT = ap.parse_args().root
    S = [summarise('Ours (DSL + loop)', arm_rows('A_ours'), '1200 s'),
         summarise('no loop (DSL, single shot)', arm_rows('C_no_loop'), '1200 s'),
         summarise('no DSL (raw OpenDRIVE, loop)', arm_rows('B_no_dsl'), '1200 s')]
    hdr = (f"{'arm':30s} {'budget':>7s} {'clean':>6s} {'map':>5s} {'cap':>4s} "
           f"{'tok':>8s} {'sec':>6s}  " + '  '.join(f'{LABEL[s]:>8s}' for s in SCOPES))
    print(hdr); print('-' * len(hdr))
    for s in S:
        if s['comparable'] < s['n']:
            print(f"{s['name']:30s} {s['budget']:>7s}   -- only {s['comparable']}/{s['n']} runs "
                  f"carry comparable fields; NOT REPORTABLE as-is --")
            continue
        print(f"{s['name']:30s} {s['budget']:>7s} {s['fin']:>4d}/{s['n']:<2d} {s['mp']:>4d} "
              f"{s['tb']:>4d} {s['tok']:>8.0f} {s['sec']:>6.0f}  "
              + '  '.join(f"{s['per'][sc][0]:>4d}/{s['per'][sc][1]:<3d}" for sc in SCOPES))
    save(S, per_run_rows())


if __name__ == '__main__':
    main()

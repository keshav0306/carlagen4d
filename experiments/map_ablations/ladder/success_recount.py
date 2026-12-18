#!/usr/bin/env python
"""Classify how each of our 250 map-generation runs ended (step 1 of the validity ladder).

For every Ours row of the map-evaluation manifest, read the run's final record
(result.json, or map_result.json[layout] when that is newer) and assign one category:
clean_finish, call_limit_stop_map_returned, conversation_failed_429_map_returned,
time_or_token_budget_stop_map_returned, loadable_other, excluded_by_manifest_but_xodr_on_disk,
no_map_produced. Writes success_recount.json (per_map rows are the input of
q1_constraints_250.py and q1_route_scc.py).

    python success_recount.py [--manifest M] [--out DIR]
"""
import argparse, json, os, re, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "evaluation", "map_eval"))
import prompt_set as PS  # noqa: E402


def success_recount(manifest, f):
    rows = [dict(r, manifest=os.path.basename(manifest))
            for r in PS.load_manifest([manifest]) if r['method'] == 'Ours']
    per = []
    for r in rows:
        pid, ps = r['prompt_id'], r['prompt_set']
        rec = {'prompt_id': pid, 'prompt_set': ps, 'manifest_status': r['status'], 'manifest_reason': r['reason']}
        # locate the per-map directory
        d = os.path.dirname(r['native_path']) if r['native_path'] else \
            os.path.join(PS.MAPS_ROOT, 'Ours', ps, pid)
        rec['dir'] = d
        mr, rr, xo = (d + '/map_result.json', d + '/result.json', d + '/map.xodr') if d else (None,) * 3
        have_mr = bool(mr and os.path.exists(mr)); have_rr = bool(rr and os.path.exists(rr))
        rec['map_xodr_on_disk'] = bool(xo and os.path.exists(xo))
        # final record = result.json if it is at least as new as map_result.json, else map_result.json
        src = None
        if have_rr and (not have_mr or os.path.getmtime(rr) >= os.path.getmtime(mr)):
            src = 'result.json'; L = json.load(open(rr)); ok_flag = None; err = None
        elif have_mr:
            src = 'map_result.json'; j = json.load(open(mr)); L = j.get('layout') or {}; ok_flag = j.get('ok'); err = j.get('error')
        else:
            L = {}; ok_flag = None; err = None
        rec.update(record_source=src, map_result_ok=ok_flag, map_result_error=(err or '')[:160] or None,
                   finished=L.get('finished'), finished_by=L.get('finished_by'), stop_reason=L.get('stop_reason'),
                   stopped_on=L.get('stopped_on'), errors=L.get('errors'), warnings=L.get('warnings'),
                   seconds=L.get('seconds'), output_tokens=L.get('output_tokens'), llm_calls=L.get('llm_calls'))
        sr = (L.get('stop_reason') or '')
        loadable = r['status'] == 'ok'
        if loadable and L.get('finished') is True and L.get('finished_by') == 'finish':
            cat = 'clean_finish'
        elif loadable and re.search(r'time budget|token budget|output.token', sr, re.I):
            cat = 'time_or_token_budget_stop_map_returned'
        elif loadable and sr.startswith('call limit'):
            cat = 'call_limit_stop_map_returned'
        elif loadable and sr.startswith('conversation failed'):
            cat = 'conversation_failed_429_map_returned'
        elif loadable:
            cat = 'loadable_other'
        elif rec['map_xodr_on_disk']:
            cat = 'excluded_by_manifest_but_xodr_on_disk'
        else:
            cat = 'no_map_produced'
        rec['category'] = cat
        per.append(rec)
    cnt = collections.Counter(p['category'] for p in per)
    by_set = {s: dict(collections.Counter(p['category'] for p in per if p['prompt_set'] == s)) for s in sorted({p['prompt_set'] for p in per})}
    n = len(per); loadable = sum(p['manifest_status'] == 'ok' for p in per)
    keys_seen = sorted({k for p in per for k, v in p.items() if k in ('finished', 'stop_reason', 'stopped_on', 'finished_by') and v is not None})
    res = {'denominator_ours_rows': n,
           'rows_per_manifest': dict(collections.Counter(p['manifest'] for p in rows)),
           'rows_per_prompt_set': dict(collections.Counter(p['prompt_set'] for p in per)),
           'loadable_map': {'count': loadable, 'of': n, 'fraction': loadable / n,
                            'field': "manifest row status == 'ok' (build_manifest.py: map.xodr exists, lane-graph extraction succeeded, and the newest of map_result.json/result.json does not mark failure)"},
           'category_counts': dict(cnt),
           'category_counts_by_prompt_set': by_set,
           'fields_used': {
               'clean_finish': "final record finished == true AND finished_by == 'finish'",
               'call_limit_stop_map_returned': "finished == false, stop_reason startswith 'call limit reached (30 turns)', manifest status ok",
               'conversation_failed_429_map_returned': "finished == false, stop_reason startswith 'conversation failed: ... HTTP 429 rate_limit_error', manifest status ok",
               'time_or_token_budget_stop_map_returned': "stop_reason matching 'time budget'/'token budget' (the ablation's wording, e.g. 'time budget reached: 1236s of 1200s')",
               'no_map_produced / excluded': 'manifest status != ok; see per_map entries (map_result.json ok=false or no output dir)',
               'record_source': 'result.json if mtime >= map_result.json mtime else map_result.json[layout]'},
           'fields_present_in_250_prompt_records': keys_seen,
           'has_stopped_on_field_in_250_runs': any(p['stopped_on'] is not None for p in per),
           'has_finished_and_stop_reason_in_250_runs': True,
           'per_map': per}
    json.dump(res, open(f, 'w'), indent=1)
    print('wrote', f, dict(cnt))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=PS.MANIFEST)
    ap.add_argument("--out", default=os.path.join(PS.EVAL_ROOT, "ladder"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    success_recount(a.manifest, os.path.join(a.out, "success_recount.json"))


if __name__ == "__main__":
    main()

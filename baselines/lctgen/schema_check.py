"""Schema check for the rewired Interpreter.

Reference = cached GPT-4 output data/demo/llm_output/debug.txt (the only cached output in the
current 'Actor Vector / Map Vector' format; gpt/test_text/attr_result.txt is a legacy format that
output_formating_cot cannot parse) + the 8-D label vectors in gpt/test_text/attr_label.txt.
New = the same public test queries (attr.txt: 5, ciren.txt: 3) run through anthropic_agent (claude-sonnet-5).
"""
import sys, os, json, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lctgen_common import *

OUT = os.path.join(RESULTS, 'outputs', 'schema_check')
os.makedirs(OUT, exist_ok=True)

# --- reference (GPT-4, cached) -------------------------------------------------------------
ref_text = open('data/demo/llm_output/debug.txt').read()
ref_agents, ref_map = parse_llm(ref_text)
ref_rep = schema_report(ref_agents, ref_map)

label_txt = open('lctgen/gpt/test_text/attr_label.txt').read()
label_vecs = [eval(m) for m in re.findall(r"'V\d+': (\[[^\]]*\])", label_txt)]
label_dims = sorted({len(v) for v in label_vecs})

legacy = open('lctgen/gpt/test_text/attr_result.txt').read()
legacy_parse = output_formating_cot(legacy.split('\n\n')[0] + '\n')

# --- new (claude-sonnet-5 via anthropic_agent) ---------------------------------------------
queries = [q.strip() for q in open('lctgen/gpt/test_text/attr.txt').read().split('\n\n') if q.strip()]
queries += [q.strip() for q in open('lctgen/gpt/test_text/ciren.txt').read().split('\n\n') if q.strip()]
llm = load_llm()
rows = []
for i, q in enumerate(queries):
    tag = f'q{i:02d}'
    raw_path = os.path.join(OUT, f'{tag}_raw.txt')
    if os.path.exists(raw_path):
        raw = open(raw_path).read()
    else:
        raw = llm.forward(q)
        open(raw_path, 'w').write(raw)
    try:
        ag, mp = parse_llm(raw)
        rep = schema_report(ag, mp)
        err = ''
    except Exception as e:  # keep going; a parse failure is a finding, not a crash
        ag, mp, rep, err = [], [], {}, f'{type(e).__name__}: {e}'
    json.dump({'query': q, 'agents': ag, 'map': mp, 'schema': rep, 'error': err},
              open(os.path.join(OUT, f'{tag}_parsed.json'), 'w'), indent=1)
    rows.append((tag, q, rep, err))

# --- report -------------------------------------------------------------------------------
L = []
L.append('# Structured-representation schema check (GPT-4 cached vs claude-sonnet-5 via anthropic_agent)\n')
L.append('Parser: `lctgen.inference.utils.output_formating_cot` (unchanged). Prompt files byte-identical '
         '(md5 7ef767dc… user template, 53416951… system prompt). Values are allowed to differ; the schema must not.\n')
L.append('## Reference (cached GPT-4)\n')
L.append(f'- `data/demo/llm_output/debug.txt`: n_agents={ref_rep["n_agents"]}, agent_dims={ref_rep["agent_dims"]}, '
         f'map_dim={ref_rep["map_dim"]}, all_int={ref_rep["all_int"]}, ego_first={ref_rep["ego_first"]}, '
         f'ranges={ref_rep["ranges"]}, in_spec={ref_rep["in_spec"]}, map={ref_map}, map_in_spec={ref_rep["map_in_spec"]}')
L.append(f'- `gpt/test_text/attr_label.txt`: {len(label_vecs)} labelled actor vectors, dims={label_dims} '
         f'(pos,distance,direction,speed,action x4)')
L.append(f'- `gpt/test_text/attr_result.txt`: legacy `\'V1\': [\'pos\': …]` format without an `Actor Vector:` header; '
         f'output_formating_cot returns {legacy_parse} for it -> not usable as a reference for the current schema.\n')
L.append('## Rewired Interpreter (claude-sonnet-5, no `temperature` field -- the API rejects it for this model --, same prompts)\n')
L.append('| query | n_agents | agent dims | map dim | ints | ego first | pos | dist | dir | speed | action | actor in spec | map | map in spec | parse error |')
L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
for tag, q, rep, err in rows:
    if rep:
        r = rep['ranges']
        mp = json.load(open(os.path.join(OUT, f'{tag}_parsed.json')))['map']
        L.append(f'| {tag}: {q[:60]}… | {rep["n_agents"]} | {rep["agent_dims"]} | {rep["map_dim"]} | {rep["all_int"]} | '
                 f'{rep["ego_first"]} | {r["pos"]} | {r["distance"]} | {r["direction"]} | {r["speed"]} | {r["action"]} | '
                 f'{rep["in_spec"]} | {mp} | {rep["map_in_spec"]} | {err} |')
    else:
        L.append(f'| {tag}: {q[:60]}… | N/A | N/A | N/A | N/A | N/A | | | | | | N/A | N/A | N/A | {err} |')
ok = all(rep and rep['agent_dims'] == [ACTOR_DIM] and rep['map_dim'] == MAP_DIM and rep['all_int'] and rep['ego_first']
         and rep['in_spec'] and rep['map_in_spec'] for _, _, rep, _ in rows)
L.append('')
L.append(f'**Schema identical to reference (8-D int actor vectors with V1 = ego, 6-D int map vector, '
         f'"Actor Vector:"/"Map Vector:" headers, `\'Vk\':` / `\'Map\':` keys, spec ranges) for all {len(rows)} queries: {ok}**')
L.append('')
L.append('Generator consumption proof: see `generator_consumption.json` (written by generator_consumption.py).')
open(os.path.join(RESULTS, 'code', 'schema_check.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))

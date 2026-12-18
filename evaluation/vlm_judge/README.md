# VLM judge for generated maps

Scores each (prompt, method) map independently on five 0-5 axes: prompt adherence, topology
correctness, geometric plausibility, image/file consistency, and elevation correctness (only
when the prompt makes a vertical claim; judged from parsed file facts, never from the top-down
image). The judge sees the prompt, structured facts parsed from the map file, and the render.

| script | purpose |
|---|---|
| `judge.py` | main judge (Anthropic Messages API via `carlagen4d/anthropic_agent.py`; model `JUDGE_MODEL`, default `claude-opus-5`) |
| `judge_openai.py` | the same system prompt, facts and image sent to a second provider (OpenAI-compatible chat/completions) |
| `compare_judges.py` | per-method means of both judges on shared cells, rank orders, per-cell agreement |

Credentials come from the environment only: `ANTHROPIC_API_KEY` for `judge.py`;
`OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`) for `judge_openai.py`. Leave
`ANTHROPIC_MODEL` unset when judging (it overrides the requested model).

```
# all 250 prompts x 5 methods (manifest from evaluation/map_eval/build_manifest.py)
python judge.py --all --out $CARLAGEN4D_OUT/map_eval/vlm_judge/results_250.json

# second provider on a stratified 50-prompt subset, every method on each prompt
python judge_openai.py --model <model> --prompts-n 50 --seed 0 \
    --reference $CARLAGEN4D_OUT/map_eval/vlm_judge/results_250.json

python compare_judges.py <results_250.json> <results_openai.json>
python ../../tables/tab_cross_judge.py <results_250.json> <results_openai.json>
```

Other manifests (e.g. the map-agent ablations in `experiments/map_ablations/`) can be judged
with `--manifest <file> --methods <labels...> --all`.

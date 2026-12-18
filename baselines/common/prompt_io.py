"""Load a prompt file as a list of {"id", "prompt"} dicts.

Accepts prompts/map_eval_250.jsonl (one JSON object per line), a JSON list, or {"prompts": [...]}."""
import json


def load_prompts(path, sets=None):
    with open(path) as f:
        if path.endswith(".jsonl"):
            rows = [json.loads(line) for line in f if line.strip()]
        else:
            data = json.load(f)
            rows = data["prompts"] if isinstance(data, dict) else data
    if sets:
        rows = [r for r in rows if r.get("set") in sets]
    return rows

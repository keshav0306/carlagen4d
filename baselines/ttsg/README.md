# TTSG baseline

This directory contains the official author repository pinned to the initial
paper-era revision:

```text
repository: https://github.com/basiclab/TTSG
revision:   155e9c148ac668a8e85d91550d9884246288ad38
date:       2024-09-18
source:     upstream/
```

TTSG was the closer of the two existing baselines: it targets CARLA 0.9.15 and
provides free-text planning, structured scene output, direct CARLA execution,
and a SafeBench policy-training path. The old CARLA4DGen code only referenced
`../../TTSG/maps/town1.xodr`; that missing path did not constitute a baseline
setup.

## Environment and audit status

Use an isolated Python 3.10 environment with CARLA 0.9.15. The upstream
requirements file is not safe/reproducible as written:

- `scenic=="2.1.0b4` has an unmatched quote.
- `git+https://github.com/ymd-h/cpprb.git` is not commit-pinned.
- The pinned source used `eval` on LLM-generated literals. The local checkout
  replaces those calls with `ast.literal_eval`; this safety-only change is
  recorded in `manifest.json`.

`requirements.reviewed.txt` corrects the Scenic typo and deliberately omits the
unreviewed Git dependency. Do not run SafeBench training until the `cpprb`
dependency is reviewed and pinned. The generation path does not require
`cpprb`; its model-output parsing has been changed to `ast.literal_eval`. The
local checkout also accepts a dependency-injected chat client, allowing an
offline end-to-end planning smoke test without sending prompts to an external
API.

The pinned repository also has no root `LICENSE` file despite showing an
Apache-2.0 badge. Treat this as a research-only checkout and clarify licensing
before redistributing it with an anonymized code release.

## Generation protocol

The actual CLI flag is `--input-prompt` (the upstream README incorrectly shows
`--input_text`):

```bash
cd baselines/ttsg/upstream
python text_to_scene.py \
  --input-prompt "a vehicle cuts in front of the ego vehicle" \
  --model-name gpt-4o \
  --map-folder maps \
  --save-dir outputs/example \
  --use-cache \
  --return-ego
```

For a fair upstream generation comparison, use the same prompt set, model,
temperature policy, retry budget, and random seeds for every method. Report
planning success, CARLA spawn/execution success, physical validity, prompt
fidelity, diversity, latency, and token/API cost.

TTSG parses XODR files for retrieval but converts `townN` to a cooked CARLA
world name and calls `load_world`; it does not call
`generate_opendrive_world`. Thus arbitrary CARLA4DGen XODR files are not
plug-and-play and require an explicit adapter experiment rather than silently
substituting a map path.

CARLA 0.9.15 can crash when TTSG repeatedly cycles through towns during graph
enrichment. Run one town per server lifecycle. The local checkout also avoids
an immediate duplicate reload when the selected town is already active. The
standalone renderer accepts `--max-frames` and always cleans up actors/world
state, making bounded smoke tests and batch evaluation possible.

## SafeBench protocol

The official commands are:

```bash
python scripts/run_train.py \
  --agent_cfg=adv_text_to_scene.yaml \
  --scenario_cfg=train_agent_text_to_scene.yaml \
  --mode=train_agent \
  --scenario_id=1

python scripts/run_eval.py \
  --agent_cfg=adv_text_to_scene.yaml \
  --scenario_cfg=eval_scenic.yaml \
  --mode=eval \
  --scenario_id=1 \
  --test_epoch=-1
```

Before publishing downstream results, audit the route-ID offset in
`scripts/run_eval.py` and prove train/test route disjointness. Use identical
policy initialization, training episodes, hyperparameters, seeds, and model
selection for ChatScene, TTSG, and CARLA4DGen.

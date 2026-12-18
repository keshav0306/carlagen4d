"""Driving caption generation (ADAPT) on the generated validation clips: category accuracy (narration =
speed x direction, reasoning), the shuffled-clip gap (CIDEr against the clip's own reference minus CIDEr
against randomly reassigned references) and CIDEr, for the majority-class baseline, the released checkpoint
zero-shot and the fine-tuned model (final epoch, mean over seeds).

    python tab_q3adapt.py --runs <adapt run dir> [<adapt run dir> ...] --dataset <adapt dataset dir> [--latex]
Reads <run>/history.json (downstream/adapt/finetune.py) and the dataset's train/val COCO caption files.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

import _downstream as D

sys.path.insert(0, os.path.join(D.REPO, "downstream", "adapt"))
from categorize import categorize_narration, categorize_reasoning  # noqa: E402


def captions(dataset, split):
    with open(os.path.join(dataset, f"{split}_32frames_caption_coco_format.json")) as f:
        return json.load(f)["annotations"]


def majority(dataset):
    """Accuracy on val of always predicting the most frequent training category."""
    tr, va = captions(dataset, "train"), captions(dataset, "val")
    out = []
    for fn, field in ((categorize_narration, "action"), (categorize_reasoning, "justification")):
        top = collections.Counter(fn(a[field]) for a in tr).most_common(1)[0][0]
        out.append(sum(fn(a[field]) == top for a in va) / len(va))
    return out


def row(m):
    e = m["extra"]
    return [e["category_accuracy"]["narration"]["joint_accuracy"], e["category_accuracy"]["reasoning"]["accuracy"],
            e["shuffled_control"]["action"]["gap"]["CIDEr"], e["shuffled_control"]["justification"]["gap"]["CIDEr"],
            m["action"]["CIDEr"], m["justification"]["CIDEr"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--epoch", type=int, default=None, help="epoch to report (default: the last)")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    hs = [json.load(open(os.path.join(r, "history.json"))) for r in a.runs]
    zs = np.mean([row(h["zero_shot"]) for h in hs], axis=0)
    ft = []
    for h in hs:
        ep = h["epochs"][-1] if a.epoch is None else next(e for e in h["epochs"] if e["epoch"] == a.epoch)
        ft.append(row(ep["val_metrics"]))
    ft = np.mean(ft, axis=0)
    maj = majority(a.dataset)
    rows = [("Majority class", [f"{maj[0]:.3f}", f"{maj[1]:.3f}", "--", "--", "--", "--"]),
            ("ADAPT, zero-shot", [f"{x:.3f}" for x in zs]),
            ("+ fine-tuned on generated scenes", [f"{x:.3f}" for x in ft])]
    D.print_table(["Model", "Cat. acc. narration", "Cat. acc. reasoning", "Shuffle gap narr.", "Shuffle gap reas.",
                   "CIDEr narr.", "CIDEr reas."], rows, a.latex)
    print(f"fine-tuned: mean over {len(hs)} seed(s); validation clips: {hs[0]['zero_shot'].get('n_clips')}")


if __name__ == "__main__":
    main()

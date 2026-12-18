"""Two additions to the zero-shot-vs-fine-tuned comparison that go beyond
n-gram overlap metrics (BLEU/METEOR/ROUGE/CIDEr), requested because our
captions are template-generated: a model that memorised the template
surface forms with no regard for the actual clip would still score well on
those against our own references, so "fine-tuned >> zero-shot on CIDEr" is
close to unfalsifiable on its own.

1. Category accuracy: map predicted captions back to the finite label space
   (categorize.py) and score exact-category-match, separately for narration
   (speed x direction) and reasoning. Reports the unparseable rate too.
2. Shuffled-clip control (SPG-style): score each prediction against its OWN
   clip's reference vs a RANDOMLY REASSIGNED clip's reference (averaged over
   several derangement permutations). The gap between own-clip and
   shuffled-clip score is what distinguishes "learned to describe THIS clip"
   from "learned the template distribution" -- a generic template scores
   about as well against any reference, so a model that only learned the
   templates would show a small gap.
"""
from __future__ import annotations

import random
from collections import Counter

from categorize import categorize_narration, categorize_reasoning
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.bleu.bleu import Bleu


def category_accuracy(gt: dict, pred: dict) -> dict:
    keys = [k for k in gt if k in pred]
    n = len(keys)

    speed_correct = dir_correct = both_correct = 0
    speed_unparse = dir_unparse = 0
    reason_correct = 0
    reason_unparse = 0
    confusion = Counter()  # (gt_bucket, pred_bucket) for reasoning

    for k in keys:
        gt_s, gt_d = categorize_narration(gt[k]["action"])
        pr_s, pr_d = categorize_narration(pred[k]["action"])
        if pr_s == "unparseable":
            speed_unparse += 1
        if pr_d == "unparseable":
            dir_unparse += 1
        if gt_s == pr_s:
            speed_correct += 1
        if gt_d == pr_d:
            dir_correct += 1
        if gt_s == pr_s and gt_d == pr_d:
            both_correct += 1

        gt_r = categorize_reasoning(gt[k]["justification"])
        pr_r = categorize_reasoning(pred[k]["justification"])
        if pr_r == "unparseable":
            reason_unparse += 1
        if gt_r == pr_r:
            reason_correct += 1
        confusion[(gt_r, pr_r)] += 1

    return {
        "n": n,
        "narration": {
            "speed_accuracy": speed_correct / n, "direction_accuracy": dir_correct / n,
            "joint_accuracy": both_correct / n,
            "speed_unparseable_rate": speed_unparse / n, "direction_unparseable_rate": dir_unparse / n,
        },
        "reasoning": {
            "accuracy": reason_correct / n, "unparseable_rate": reason_unparse / n,
        },
        "reasoning_confusion": {f"{g}->{p}": c for (g, p), c in confusion.items()},
    }


def _score_pair(gt_texts: dict, pred_texts: dict) -> dict:
    """Corpus-level CIDEr + BLEU-4 for one (gt, pred) key-aligned pairing."""
    keys = list(gt_texts.keys())
    gts = {k: [gt_texts[k]] for k in keys}
    res = {k: [pred_texts[k] if pred_texts[k].strip() else "."] for k in keys}
    cider, _ = Cider().compute_score(gts, res)
    bleu, _ = Bleu(4).compute_score(gts, res)
    return {"CIDEr": cider, "BLEU-4": bleu[3]}


def shuffled_clip_control(gt: dict, pred: dict, field: str, n_perms: int = 5, seed: int = 0) -> dict:
    """own-clip score vs. avg score against a deranged (no-fixed-point)
    random reassignment of references, over n_perms permutations."""
    keys = [k for k in gt if k in pred]
    gt_texts = {k: gt[k][field] for k in keys}
    pred_texts = {k: pred[k][field] for k in keys}

    own = _score_pair(gt_texts, pred_texts)

    rng = random.Random(seed)
    shuffled_scores = []
    n = len(keys)
    for p in range(n_perms):
        perm = list(range(n))
        # derangement by repeated shuffle-and-check (n is small, ~112, fine)
        for _ in range(1000):
            rng.shuffle(perm)
            if all(perm[i] != i for i in range(n)):
                break
        shuffled_gt_texts = {keys[i]: gt_texts[keys[perm[i]]] for i in range(n)}
        shuffled_scores.append(_score_pair(shuffled_gt_texts, pred_texts))

    avg_shuffled = {
        metric: sum(s[metric] for s in shuffled_scores) / n_perms
        for metric in own
    }
    gap = {metric: own[metric] - avg_shuffled[metric] for metric in own}
    return {"own": own, "shuffled_avg": avg_shuffled, "gap": gap, "n_perms": n_perms}


def full_extra_eval(gt: dict, pred: dict) -> dict:
    return {
        "category_accuracy": category_accuracy(gt, pred),
        "shuffled_control": {
            "action": shuffled_clip_control(gt, pred, "action"),
            "justification": shuffled_clip_control(gt, pred, "justification"),
        },
    }

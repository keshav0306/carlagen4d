#!/usr/bin/env python
"""Fine-tune ADAPT on the generated-scene captioning clips (build_dataset.py) and evaluate the released
checkpoint zero-shot vs. fine-tuned on the same validation clips (generated validation maps).

Deliberately does NOT use deepspeed or apex (stubs/ keeps ADAPT's imports of them working; both need a
CUDA toolkit to build). Uses plain torch.cuda.amp instead,
with its own lean train/eval loop rather than src/tasks/run_adapt.py's
driver (which is deepspeed/apex/azureml-coupled throughout). Reuses the
repo's own dataset/tensorizer/model code verbatim -- only the driver loop
and the metric computation (via pycocoevalcap) are new.

use_sep_cap=True (matches the released checkpoint's training config): the
model generates a single 2*max_gen_length token sequence per clip, first
half = narration ("action"), second half = reasoning ("justification"),
exactly as decoded in run_adapt.py's evaluate().

Setup: clone ADAPT (see README.md) into $ADAPT_REPO with the released base model under
checkpoints/basemodel/ and bert-base-uncased under models/captioning/, and put stubs/ on PYTHONPATH:
    PYTHONPATH=downstream/adapt/stubs python finetune.py --seed 0 --run_name ft_seed0
Writes <out>/<run_name>/{history.json, zero_shot_metrics.json, predictions_*.json, qualitative_*.json,
checkpoint_epoch<k>.bin}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from easydict import EasyDict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "stubs"))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from downstream.common import splits as S  # noqa: E402
from common import paths  # noqa: E402

REPO = os.environ.get("ADAPT_REPO", os.path.join(paths.REPO, "third_party", "ADAPT"))
os.chdir(REPO)
sys.path.insert(0, REPO)

from src.layers.bert import BertTokenizer  # noqa: E402
from src.modeling.video_captioning_e2e_vid_swin_bert import VideoTransformer  # noqa: E402
from src.modeling.load_swin import get_swin_model  # noqa: E402
from src.modeling.load_bert import get_bert_model  # noqa: E402
from src.datasets.vl_dataloader import build_dataset  # noqa: E402

from pycocoevalcap.bleu.bleu import Bleu  # noqa: E402
from pycocoevalcap.meteor.meteor import Meteor  # noqa: E402
from pycocoevalcap.rouge.rouge import Rouge  # noqa: E402
from pycocoevalcap.cider.cider import Cider  # noqa: E402

from extra_eval import full_extra_eval  # noqa: E402

DATASET_ROOT = os.environ.get("ADAPT_DATASET", os.path.join(S.DOWNSTREAM_OUT, "adapt", "dataset"))
BASEMODEL_ARGS = os.path.join(REPO, "checkpoints/basemodel/log/args.json")
BASEMODEL_CKPT = os.path.join(REPO, "checkpoints/basemodel/checkpoints/model.bin")
OUT_ROOT = os.environ.get("ADAPT_RUNS", os.path.join(S.DOWNSTREAM_OUT, "adapt", "runs"))

FIXED_QUAL_N = 8


def build_args(**overrides):
    with open(BASEMODEL_ARGS) as f:
        args = EasyDict(json.load(f))
    # things update_existing_config_for_inference() would normally set
    args.model_name_or_path = "bert-base-uncased"
    args.do_lower_case = True
    args.eval_model_dir = os.path.join(REPO, "checkpoints/basemodel/checkpoints/")
    args.device = "cuda"
    args.img_feature_dim = 512
    args.max_img_seq_length = int((args.max_num_frames / 2) * (int(args.img_res) / 32) ** 2)
    args.multitask = False       # captioning only (no control-signal prediction head)
    args.use_car_sensor = False
    args.only_signal = False
    args.on_memory = False
    args.num_workers = 4
    args.debug_speed = False
    args.add_od_labels = False
    for k, v in overrides.items():
        args[k] = v
    return args


def build_tokenizer(args):
    return BertTokenizer.from_pretrained(
        os.path.join(REPO, "models/captioning/bert-base-uncased/"), do_lower_case=True
    )


def build_model(args):
    # Reuse the repo's OWN get_swin_model / get_bert_model exactly as
    # run_adapt_inference.py does, rather than reimplementing them inline
    # (parity with ADAPT's own inference path).
    #
    # Checked directly (set-diff of state_dict key names, not just the
    # missing/unexpected counts): the released checkpoint is the MULTITASK
    # checkpoint (has a full `sensor_pred_head.*` BERT-sized signal head,
    # ~198 keys, plus `expand_car_info`). With multitask=False those keys
    # are legitimately unused -- confirmed
    # the ~567 shared swin/bert/trans_encoder keys, which ARE what
    # generates captions, match by name and load correctly. This is
    # expected, not a loading bug.
    swin_model = get_swin_model(args)
    bert_model, config, tokenizer = get_bert_model(args)
    model = VideoTransformer(args, config, swin_model, bert_model)
    model.freeze_backbone(freeze=args.freeze_backbone)
    return model, tokenizer


def load_checkpoint(model, path):
    sd = torch.load(path, map_location="cpu")
    if not isinstance(sd, dict):
        sd = sd.state_dict()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return missing, unexpected


def build_loader(args, split, tokenizer, is_train, batch_size):
    yaml_path = os.path.join(DATASET_ROOT, f"{split}_32frames.yaml")
    dataset = build_dataset(args, yaml_path, tokenizer, is_train=is_train)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=is_train, num_workers=args.num_workers,
        pin_memory=True, drop_last=is_train,
    )
    return dataset, loader


def load_gt_captions(split):
    path = os.path.join(DATASET_ROOT, f"{split}_32frames_caption_coco_format.json")
    with open(path) as f:
        d = json.load(f)
    out = {}
    for a in d["annotations"]:
        out[a["image_id"]] = {"action": a["action"], "justification": a["justification"]}
    return out


@torch.no_grad()
def generate_captions(model, dataset, loader, tokenizer, args, device):
    model.eval()
    cls_id, sep_id, pad_id, mask_id, _ = tokenizer.convert_tokens_to_ids(
        [tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token, tokenizer.mask_token, "."]
    )
    sep_place = args.max_gen_length
    preds = {}
    for img_keys, batch, meta_data in loader:
        batch = tuple(t.to(device) for t in batch)
        # NOTE: eval-mode examples are a 6-tuple (no masked_ids, since there's
        # nothing to mask at test time) -- car_info is batch[5] here, not
        # batch[6] as in the 7-tuple train-mode batch used in the train loop
        # below. Mirrors run_adapt.py's evaluate() indexing exactly.
        inputs = {
            "is_decode": True,
            "input_ids": batch[0], "attention_mask": batch[1], "token_type_ids": batch[2],
            "img_feats": batch[3], "masked_pos": batch[4], "car_info": batch[5],
            "do_sample": False, "bos_token_id": cls_id, "pad_token_id": pad_id,
            "eos_token_ids": [sep_id], "mask_token_id": mask_id,
            "add_od_labels": args.add_od_labels, "od_labels_start_posid": args.max_seq_a_length,
            "max_length": args.max_gen_length * 2, "use_sep_cap": True,
            "num_beams": args.num_beams, "temperature": args.temperature, "top_k": args.top_k,
            "top_p": args.top_p, "repetition_penalty": args.repetition_penalty,
            "length_penalty": args.length_penalty, "num_return_sequences": args.num_return_sequences,
            "num_keep_best": args.num_keep_best,
        }
        outputs = model(**inputs)
        all_caps = outputs[0]  # (B, num_keep_best, max_len)
        for img_key, caps in zip(img_keys, all_caps):
            best = caps[0].tolist()
            action = tokenizer.decode(best[:sep_place], skip_special_tokens=True)
            justification = tokenizer.decode(best[sep_place:], skip_special_tokens=True)
            preds[img_key] = {"action": action, "justification": justification}
    return preds


def compute_metrics(gt: dict, pred: dict, field: str) -> dict:
    keys = [k for k in gt if k in pred]
    gts = {k: [gt[k][field]] for k in keys}
    res = {k: [pred[k][field] if pred[k][field].strip() else "."] for k in keys}
    out = {}
    bleu_scores, _ = Bleu(4).compute_score(gts, res)
    out["BLEU-4"] = bleu_scores[3]
    out["METEOR"] = Meteor().compute_score(gts, res)[0]
    out["ROUGE-L"] = Rouge().compute_score(gts, res)[0]
    out["CIDEr"] = Cider().compute_score(gts, res)[0]
    return out


def eval_split(model, dataset, loader, tokenizer, args, device, gt):
    preds = generate_captions(model, dataset, loader, tokenizer, args, device)
    metrics = {
        "action": compute_metrics(gt, preds, "action"),
        "justification": compute_metrics(gt, preds, "justification"),
        "n_clips": len(preds),
    }
    metrics["extra"] = full_extra_eval(gt, preds)
    return metrics, preds


def save_qualitative(preds, gt, fixed_keys, out_path):
    rows = []
    for k in fixed_keys:
        rows.append({
            "img_key": k,
            "gt_action": gt[k]["action"], "pred_action": preds.get(k, {}).get("action", "<missing>"),
            "gt_justification": gt[k]["justification"], "pred_justification": preds.get(k, {}).get("justification", "<missing>"),
        })
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="ft_seed0")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--eval_batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--zero_shot_only", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    cli = ap.parse_args()

    torch.manual_seed(cli.seed)
    torch.cuda.manual_seed_all(cli.seed)
    import random as _random
    _random.seed(cli.seed)

    device = torch.device("cuda")
    run_dir = os.path.join(OUT_ROOT, cli.run_name)
    os.makedirs(run_dir, exist_ok=True)

    args = build_args(
        train_yaml="", val_yaml="", per_gpu_train_batch_size=cli.batch_size,
        per_gpu_eval_batch_size=cli.eval_batch_size, learning_rate=cli.lr,
        num_train_epochs=cli.epochs,
    )
    tokenizer = build_tokenizer(args)

    val_dataset, val_loader = build_loader(args, "val", tokenizer, is_train=False, batch_size=cli.eval_batch_size)
    gt_val = load_gt_captions("val")
    fixed_keys = val_dataset.image_keys[:FIXED_QUAL_N]

    # ---------- zero-shot baseline ----------
    print("Building model + loading released checkpoint for zero-shot baseline...", flush=True)
    model, _ = build_model(args)
    missing, unexpected = load_checkpoint(model, BASEMODEL_CKPT)
    print(f"loaded basemodel checkpoint: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model.to(device)

    t0 = time.time()
    zs_metrics, zs_preds = eval_split(model, val_dataset, val_loader, tokenizer, args, device, gt_val)
    print(f"[zero-shot] {json.dumps(zs_metrics)}  ({time.time()-t0:.0f}s)", flush=True)
    with open(os.path.join(run_dir, "zero_shot_metrics.json"), "w") as f:
        json.dump(zs_metrics, f, indent=2)
    save_qualitative(zs_preds, gt_val, fixed_keys, os.path.join(run_dir, "qualitative_zero_shot.json"))
    with open(os.path.join(run_dir, "predictions_zero_shot.json"), "w") as f:
        json.dump(zs_preds, f)

    if cli.zero_shot_only:
        return

    # ---------- fine-tune ----------
    del model
    torch.cuda.empty_cache()
    model, _ = build_model(args)
    load_checkpoint(model, BASEMODEL_CKPT)
    model.to(device)

    train_dataset, train_loader = build_loader(args, "train", tokenizer, is_train=True, batch_size=cli.batch_size)

    no_decay = ["bias", "LayerNorm.bias", "LayerNorm.weight"]
    decay_params = [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)]
    no_decay_params = [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)]
    optimizer = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.01}, {"params": no_decay_params, "weight_decay": 0.0}],
        lr=cli.lr,
    )
    steps_per_epoch = max(1, len(train_loader) // cli.grad_accum)
    total_steps = steps_per_epoch * cli.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps))
    scaler = torch.cuda.amp.GradScaler()

    history = {"zero_shot": zs_metrics, "epochs": []}
    for epoch in range(1, cli.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        n_steps = 0
        optimizer.zero_grad()
        for it, (img_keys, batch, meta_data) in enumerate(train_loader):
            batch = tuple(t.to(device) for t in batch)
            inputs = {
                "input_ids": batch[0], "attention_mask": batch[1], "token_type_ids": batch[2],
                "img_feats": batch[3], "masked_pos": batch[4], "masked_ids": batch[5], "car_info": batch[6],
            }
            with torch.cuda.amp.autocast():
                outputs = model(**inputs)
                loss, logits = outputs[:2]
                if args.learn_mask_enabled:
                    loss_sparsity = outputs[-1]
                    loss = loss + loss_sparsity * args.loss_sparse_w
                loss = loss / cli.grad_accum
            scaler.scale(loss).backward()
            running_loss += loss.item() * cli.grad_accum
            n_steps += 1
            if (it + 1) % cli.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm if args.max_grad_norm > 0 else 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()
        train_time = time.time() - t0
        avg_loss = running_loss / max(1, n_steps)

        t0 = time.time()
        val_metrics, val_preds = eval_split(model, val_dataset, val_loader, tokenizer, args, device, gt_val)
        eval_time = time.time() - t0

        epoch_record = {
            "epoch": epoch, "train_loss": avg_loss, "train_time_s": train_time,
            "eval_time_s": eval_time, "val_metrics": val_metrics,
        }
        history["epochs"].append(epoch_record)
        print(f"[epoch {epoch}] loss={avg_loss:.4f} train_time={train_time:.0f}s "
              f"val={json.dumps(val_metrics)} eval_time={eval_time:.0f}s", flush=True)

        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        save_qualitative(val_preds, gt_val, fixed_keys, os.path.join(run_dir, f"qualitative_epoch{epoch}.json"))
        with open(os.path.join(run_dir, f"predictions_epoch{epoch}.json"), "w") as f:
            json.dump(val_preds, f)
        torch.save(model.state_dict(), os.path.join(run_dir, f"checkpoint_epoch{epoch}.bin"))

    print("DONE", flush=True)


if __name__ == "__main__":
    main()

# ADAPT driving-caption fine-tuning

Fine-tunes the released [ADAPT](https://github.com/jxbbb/ADAPT) checkpoint (video Swin + BERT, narration +
reasoning, separate-caption mode as released) on 32-frame clips of the generated training maps, and compares
it zero-shot vs fine-tuned on the generated validation maps. References come from the simulator's logged
state (`captioning.py`), so n-gram scores mostly reward the template phrasing; `categorize.py` +
`extra_eval.py` add category accuracy and the shuffled-clip control.

| script | what |
|---|---|
| `clips.py` | 32-frame clips (stride 16 train, 32 val) over generated routes of the split |
| `captioning.py` | narration (speed trend x direction) and reasoning (cause) from measurements |
| `build_dataset.py` | ADAPT TSV/h5/COCO/yaml dataset |
| `finetune.py --seed S --run_name NAME` | AdamW 2e-5 (wd 0.01 except bias/norm), cosine, batch 4, grad-accum 2, 6 epochs, fp16 autocast |
| `stubs/` | import stand-ins for apex / deepspeed (put on `PYTHONPATH`) |

Setup: `git clone https://github.com/jxbbb/ADAPT $ADAPT_REPO && git -C $ADAPT_REPO checkout 29d6c3ddd0c010eae0c9e69b225661dafe7a189d`,
download the released base model into `$ADAPT_REPO/checkpoints/basemodel/` and `bert-base-uncased` into
`$ADAPT_REPO/models/captioning/` as described in ADAPT's README; `pip install pycocoevalcap easydict h5py`.
`ADAPT_REPO` defaults to `third_party/ADAPT`; `ADAPT_DATASET` / `ADAPT_RUNS` override the output locations.

Table: `tables/tab_q3adapt.py --runs <runs>/ft_seed0 <runs>/ft_seed1 --dataset <dataset>`.

# Anveshak Round 1: open-world detector for remote sensing (trained from scratch)

One detector, one lineage: **Set A → (unknown mining) → Set A + unknowns (three runs) → Set B**. Every weight starts from
random initialisation. No pretrained weights of any kind are used or downloaded.

## Folder structure

```
DeezNulls_Anveshak_Round1/
├── README.md                  this file
├── predictions.csv            Round 1 test predictions (the submission)
├── anveshak_round1.pt         Round 1 checkpoint (stage 2 weights) that produces predictions.csv
├── anveshak_round1.zip        the same checkpoint, byte-identical copy (PyTorch .pt files are zip archives;
│                              kept only as a fallback if a download renames the .pt). Rename to .pt to use.
├── inference_command.txt      the exact command used to make predictions.csv
├── *.pptx                     methodology deck
└── code/
    ├── README.md              same as this file
    ├── *.py                   the scripts (see "Files" at the end)
    └── notebooks/             the runs, in order
        ├── smoke_run.ipynb
        ├── stage1a.ipynb
        ├── stage1b.ipynb
        ├── stage1c.ipynb
        ├── stage1d.ipynb
        ├── stage2e.ipynb
        └── stage3e.ipynb
```

## Where this was run: Kaggle

Everything was trained and run in **Kaggle notebooks** (2× Tesla T4), not on a local machine, so the notebooks are
written for Kaggle:
- they install `ultralytics==8.4.220` with `pip` (internet on) and write the scripts into `/kaggle/working/anveshak/`
  with `%%writefile` cells;
- they find the data by searching `/kaggle/input/` (`find_all` / `find_dir`), because Kaggle mounts datasets at
  varying paths, and read the previous stage's checkpoint from the previous notebook's output, added as an input;
- outputs (`runs/`, CSVs, the checkpoint) go to `/kaggle/working/`, and the training data is copied to `/tmp/data`
  first because reading `/kaggle/input` file by file is slow;
- they check for GPUs first and train on both T4s (DDP) when two are attached.

To run **outside Kaggle**, skip the notebooks and call the scripts directly with your own paths, as in
"Reproduce training from scratch" below. The only Kaggle default in the scripts is `train.py --project`
(`/kaggle/working/runs`); pass `--project <your folder>`.

## Reproduce the submitted CSV

```bash
pip install ultralytics==8.4.220
cd code                                   # the scripts live here
python predict.py --weights ../anveshak_round1.pt \
    --images <round1>/test/images --tiles <round1>/test/tiles.csv --classes <round1>/class_list.csv \
    --out predictions.csv --batch 1 --tta --tta4 --conf 0.001 --iou 0.6 --unk-thr 0.35 \
    --known-guard 0.1 --max-rows 1000
python <round1>/validate_predictions.py predictions.csv --tiles <round1>/test/tiles.csv --classes <round1>/class_list.csv
```

`<round1>` is the released Round 1 folder (with `test/`, `class_list.csv` and the organisers' `validate_predictions.py`).
The same command is in `inference_command.txt` next to the checkpoint (with the checkpoint path as a plain file name).
`anveshak_round1.zip` in the same folder is the identical file under a different extension, in case a download
mangles the `.pt` name; rename it to `.pt` and the command above works unchanged.
`anveshak_round1.pt` is a standard Ultralytics checkpoint: it holds the weights and the model config
(`yolov8s-p2.yaml`, 51 outputs and their class names) plus the training arguments of the last stage; the inference
settings are the command above.
Inference is deterministic: FP32, fixed cuDNN algorithms, TF32 off, one tile per batch (so a tile's result never
depends on which tiles share its batch), no time limit inside NMS (Ultralytics' default NMS time cut-off would make the
output depend on GPU speed), and a fixed tile order. Re-running the checkpoint on 150 test tiles gave identical rows
(`stage3e`, last cell).

Environment used: Kaggle, 2× Tesla T4, Python 3.13, torch 2.11.0+cu130, ultralytics 8.4.220.

## Reproduce training from scratch

**On Kaggle (how it was run):** upload Set A/B as JPEG (`convert_to_jpg.py`) and the original round 1 folder as two
Kaggle datasets, then run the notebooks in `notebooks/` in order: `smoke_run` (optional), `stage1a`, `stage1b`,
`stage1c`, `stage1d`, `stage2e`, `stage3e`. Each notebook writes the scripts it needs, finds the data under `/kaggle/input`, and
needs **GPU T4 x2** (a single P100 also works), internet on (to install ultralytics), and the previous notebook's
output added as an input.

**The same pipeline as commands** (`DATA` = folder with `dataset_A/`, `dataset_B/`, `class_list.csv` as JPEG;
`ROUND1` = the original folder with `test/`):

```bash
# 0. data
python convert_to_jpg.py ROUND1 DATA

# 1a. Set A, random init
python prepare_data.py --src DATA --split dataset_A --out work/A --val-frac 0.05
python train.py --data work/A/data.yaml --model yolov8s-p2.yaml --name stage1a --project runs \
    --hours 9.8 --batch 24 --device 0,1 --save-period 2

# 1b. mine unknowns (early = saved checkpoint closest to 35% of 1a), then continue on Set A
python mine.py --early runs/stage1a/weights/epochNN.pt --final runs/stage1a/weights/last.pt \
    --src DATA --splits dataset_A dataset_B --out cands.csv
python select_unknowns.py --cands cands.csv --src DATA --out mined_unknowns_A.csv
python prepare_data.py --src DATA --split dataset_A --out work/A1b --val-frac 0.05 --extra-labels mined_unknowns_A.csv
python train.py --data work/A1b/data.yaml --model runs/stage1a/weights/last.pt --name stage1b --project runs \
    --hours 2.5 --batch 24 --device 0,1 --lr0 0.002 --warmup 0.5
python predict.py --weights runs/stage1b/weights/last.pt --images DATA/dataset_B/images \
    --classes DATA/class_list.csv --out predB.csv --tta --unk-thr 0
python tune_unknown.py --pred predB.csv --src DATA --out-json unk_thr.json      # proxy: classes 30–39 as unknowns

# 1c. longer on Set A, same labels
python prepare_data.py --src DATA --split dataset_A --out work/A1c --val-frac 0.05 --extra-labels mined_unknowns_A.csv
python train.py --data work/A1c/data.yaml --model runs/stage1b/weights/last.pt --name stage1c --project runs \
    --hours 9.0 --batch 24 --device 0,1 --lr0 0.004 --warmup 1

# 1d. even longer on Set A, same labels
python train.py --data work/A1c/data.yaml --model runs/stage1c/weights/last.pt --name stage1d --project runs \
    --hours 8.5 --batch 24 --device 0,1 --lr0 0.003 --warmup 1

# 2. Set B: pseudo-labels + copy-paste, head-only fine-tuning
python predict.py --weights runs/stage1d/weights/last.pt --images DATA/dataset_B/images \
    --classes DATA/class_list.csv --out predB_pl.csv --tta --conf 0.1 --unk-thr <unk_thr from unk_thr.json>
python pseudo_labels.py --pred predB_pl.csv --src DATA --classes DATA/class_list.csv --out pseudo_B.csv --base-thr 0.3
python make_copypaste.py --src DATA --pseudo pseudo_B.csv --out work/data2
python prepare_data.py --src work/data2 --split dataset_B --out work/B2 --val-frac 0 --empty-keep 0.5 \
    --extra-labels work/data2/extra.csv
python train.py --data work/B2/data.yaml --model runs/stage1d/weights/last.pt --name stage2e_std --project runs \
    --hours 1.0 --batch 24 --device 0,1 --lr0 0.005 --warmup 0.3 --freeze 28

# 3. final CSV: the inference command above, with --weights runs/stage2e_std/weights/last.pt
```

Inference is exactly reproducible from the checkpoint. Re-training is not bit-exact on GPUs (multi-GPU data order and
non-deterministic CUDA kernels), so a re-run gives a checkpoint of similar quality, not an identical one.

## Architecture

```
1024×1024 tile (RGB)
   │
   ▼
Backbone  CSPDarknet (Conv + C2f blocks, SPPF)          layers 0–9
   │  feature maps at strides 4, 8, 16, 32 (P2–P5)
   ▼
Neck      PAN-FPN: top-down + bottom-up fusion           layers 10–27
   │  extended down to P2 so 10–20 px objects get a fine grid
   ▼
Head      decoupled, anchor-free Detect at P2/P3/P4/P5   layer 28
   ├─ box branch:   4 × 16-bin distributions (DFL) → l, t, r, b
   └─ class branch: 51 independent sigmoids
              0–39  Round 1 known classes
              40–49 reserved for Round 2 (silent in Round 1)
              50    unknown
   ▼
NMS (multi-label, no time limit) → output rules → CSV
```

- **Model:** YOLOv8s with an extra P2 (stride-4) level (`yolov8s-p2.yaml`), 10.6 M parameters, 36.8 GFLOPs at 640.
  Built from the YAML with random initialisation. Half the objects are under 24 px, too small for the default finest
  grid (stride 8), hence P2.
- **Loss and assignment:** CIoU + distribution focal loss for boxes, binary cross-entropy for classes, task-aligned
  label assignment (Ultralytics defaults: box 7.5, cls 0.5, dfl 1.5).
- **Why sigmoids and a real `unknown` output:** with independent sigmoids a box can score low on every known class,
  and class 50 is trained on mined boxes, so the model can say "object, but not one of the 40".
- **Input pipeline:** each 1024×1024 tile is cut into 640×640 windows at full resolution (`tile=True`, 20% overlap,
  4 windows per tile), so small objects are never downscaled. Inference runs on the full 1024 tile.
- **Training settings (all stages):** SGD (momentum 0.937, weight decay 5e-4), cosine learning-rate schedule with a
  time budget (Ultralytics `time=`), AMP, batch 24 over 2× T4, seed 0. Augmentation: mosaic, horizontal and vertical
  flips (0.5 each), scale ±25%, translation 0.1, HSV jitter; no rotation (it loosens boxes on tiny objects) and no
  mixup. Repeat-factor sampling (threshold 0.1, cap 6) for rare classes; 25% of label-free tiles kept.

| Stage | Starts from | lr0 | Time | Trainable |
|---|---|---|---|---|
| 1a | random init (`yolov8s-p2.yaml`) | 0.01 | 9.8 h | all |
| 1b | 1a `last.pt` | 0.002 | 2.5 h | all |
| 1c | 1b `last.pt` | 0.004 | 9.0 h | all |
| 1d | 1c `last.pt` | 0.003 | 8.5 h | all |
| 2 | 1d `last.pt` | 0.005 | 1.0 h | detection head only (`--freeze 28`) |

## Training pipeline (notebooks in `notebooks/`, run in order on Kaggle)

| Notebook | Stage | Data | What happens | Set A holdout mAP (base) |
|---|---|---|---|---|
| smoke_run | smoke test | 300 Set A tiles | end-to-end check, speed, validator, reproducibility | – |
| stage1a | **1a** | Set A | known classes from random init, 9.8 h, 67 epochs; repeat-factor sampling; 5% of tiles held out | 0.405 |
| stage1b | mining + **1b** | Set A | mine unlabelled unknown objects, continue 2.5 h with them labelled `unknown` | 0.436 |
| stage1c | **1c** | Set A | same labels, 9 h more (59 epochs) | 0.500 |
| stage1d | **1d** | Set A | same labels, 8.5 h more | 0.522 |
| stage2e | **2** | Set B | three head variants from 1d (table below); kept `stage2e_std`: head-only (layers 0–27 frozen), lr 0.005, 1 h; pseudo-labels + copy-paste | 0.474 (new classes 0.222 on Set B) |
| stage3e | output + final | Set A holdout (evaluation only) | fixed output rules, 4-view TTA, NMS IoU check, final CSV, reproducibility check | **0.478** |

Only the notebooks of the final chain are included. The stage 2 and output-rule experiments that led to the final
choices were run with the same scripts and different arguments; their results are summarised below.

### Unknown objects (stage 1b)
Training tiles contain unlabelled objects of unknown classes. A normal detector learns to call them background.
- **Mining:** a box counts as an unknown candidate if an *early* stage 1a checkpoint (~35% of training) detects it,
  it stays put when the tile is flipped, it doesn't overlap a label, and the *final* stage 1a checkpoint scores it
  low. The early model still fires on never-labelled objects, and the final model has learned to suppress them. If
  the final model scores a box high, the box is more likely a known object the annotators missed, so it is not
  called unknown. (`mine.py`, `select_unknowns.py`)
- **Tuning without unknown labels:** classes 30–39 exist only in Set B, so stage 1 has never seen them. On Set B
  they act as real unknowns with known boxes. We use them to choose the mining thresholds and the inference
  threshold for unknown predictions (`tune_unknown.py`).
- **Stage 1b** continues training on Set A with the mined boxes labelled class 50.

### Stage 2 experiments (all from our own checkpoints, Set B only)
| Variant | Trainable part | lr, time | Base (holdout) | New 30–39 (Set B) |
|---|---|---|---|---|
| on 1b | neck + head | 0.002, 1 h | 0.437 → 0.363 | 0.377 |
| on 1c | head only | 0.001, 0.5 h | 0.500 → 0.457 | 0.096 |
| on 1c (first submission) | head only | 0.005, 1 h | 0.500 → 0.437 | 0.211 |
| **on 1d, std (submitted)** | head only | 0.005, 1 h | 0.522 → 0.474 | 0.222 |
| on 1d, soft | head only | 0.002, 1 h | 0.522 → 0.480 | 0.192 |
| on 1d, lock | only the new-class and unknown rows of the last class conv (`--train-rows 30-39,50`) | 0.01, 1 h | 0.522 → 0.506 | 0.062 |

Variants are compared by (30 × base + 10 × new) / 40, since 30 of the 40 Round 1 classes are base classes. The lock
variant keeps the old classes almost untouched but barely learns the new ones, so std wins. The submitted variant keeps most base-class accuracy and still learns the new classes. New-class numbers are measured on
the Set B tiles used in training, so they are upper bounds.

### Few-shot classes without forgetting (stage 2, Set B only)
- **Pseudo-labels:** stage 1b labels base-class and unknown objects on Set B tiles, so Set B training does not
  teach the model that they are background (`pseudo_labels.py`).
- **Copy-paste:** few-shot objects are cut out, flipped or rotated by 90° steps, and pasted into Set B's 480 empty
  tiles, class-balanced (`make_copypaste.py`). Only Set B images are used, because the organisers confirmed that
  Set A may not be replayed in this stage.
- **Head-only training:** backbone and neck frozen (layers 0–27, BatchNorm statistics included); only the detection
  head adapts. Base-class knowledge in the features cannot be overwritten.
- Forgetting is checked by evaluating stages 1b and 2 on the Set A holdout. That is evaluation only, with no
  training on Set A.

### Output rules (`predict.py`)
- Known classes use a low threshold (0.001), because low-score extra boxes cannot lower AP. Multi-label NMS can list
  one box under more than one class.
- `unknown` uses a tuned, strict threshold, because every unknown row counts towards U-Prec.
- **Unknown vs known on the same object:** if an unknown box sits on a plausible known box (IoU ≥ 0.5, known score
  ≥ guard), the known class wins and the unknown row is dropped. With `--relabel`, the known box also takes over the
  unknown's score, so the object is pushed to its known class instead of being called unknown. This came from a
  visual check: some confident "unknown" boxes were lone objects of known classes (e.g. a single container).
- The threshold, guard and relabel settings are chosen on the labelled Set A holdout, never on test images
  (`tune_post.py`): known-class mAP after the conflict rule, the share of unknown boxes on labelled known objects, and
  the number of unknowns kept, plus a visual check of holdout crops (`view_boxes.py`). Final: unknown threshold 0.35,
  guard 0.1, relabel off. Known-class mAP is flat across settings; guard 0.1 cuts unknown boxes on labelled known
  objects from 12% to 8%, and junk boxes concentrate below a score of 0.35.
- 4-view test-time augmentation: the tile as is, flipped horizontally, vertically and both; predictions are merged
  before NMS.
- The 1,000-row cap per tile is shared fairly between classes (water-filling), not filled with the top 1,000 boxes
  by score. Dense tiles have up to 2,102 objects, mostly of two classes.

## Update after the deadline extension

**First submission (30 Nov):** chain 1a → 1b → 1c → stage 2d (head-only on Set B, from 1c), output rules from stage
3d. Set A holdout base mAP **0.429**, new classes 0.211 (on Set B training tiles), 4,425 unknown boxes on the test
tiles, 960,060 rows, validator OK, reproduction identical.

**After the deadline moved to 2 Dec**, the same lineage was improved and the Drive files were replaced:
- **Stage 1d:** 8.5 h more on Set A from 1c, same data and mined unknowns (1c was still improving).
  Holdout base mAP 0.500 → 0.522.
- **Stage 2e:** three head variants from 1d on Set B only (std = the 2d recipe, soft = lower LR, lock = only the
  new-class rows learn; table above). std kept: base 0.474, new classes 0.222.
- **Stage 3e:** same output rules as before (unknown 0.35, guard 0.1, 4-view TTA); NMS IoU 0.5 / 0.6 / 0.7 checked
  on the holdout, 0.6 kept (0.7 was only +0.003). Holdout base mAP **0.478** (+0.049 over the first submission),
  972,480 rows, validator OK, reproduction identical.

The old stage 2d checkpoint is not part of the submitted chain. Set A is still never trained on after Set B training
starts.

## Round 2 plan

- **No new layers:** outputs 40–49 already exist; Round 2 trains them, continuing from `anveshak_round1.pt`.
- **Head-only training** as in stage 2, with the learning rate found in Round 1 (0.005: new classes learn, about
  2 points of base-class forgetting; 0.001 learned almost nothing new).
- **Old classes stay labelled:** pseudo-labels from the Round 1 model on Round 2 tiles, plus replay of Round 1 data,
  which Round 2 allows.
- **More from few examples:** copy-paste into empty tiles with flips and 90° rotations.
- **Unknowns:** mined unknown boxes that overlap a Round 2 class are moved to that class, so new classes are not
  flagged unknown; the unknown threshold is re-checked on a holdout.
- The whole pipeline runs from scripts, rehearsed end to end on Set B.

## Compliance notes
- **Random initialisation:** stage 1a builds the network from `yolov8s-p2.yaml` with `pretrained=False`. Later
  stages start from **our own previous checkpoint**. In Ultralytics that needs `pretrained=True`, so the log line
  "Transferred 437/437 items from pretrained weights" refers to our own checkpoint, not external weights.
- **No weight downloads:** Ultralytics' AMP self-test downloads a pretrained model, so we disable it
  (`anv_trainer.py`). The only file Ultralytics downloads is a font (`Arial.ttf`) used for plotting.
- **One lineage:** random init → 1a → 1b → 1c → 1d (Set A only) → 2e_std (Set B only); see "Update after the
  deadline extension".
- **Data:** only the released Round 1 data. Test images are used for inference only. The Set A holdout is used to
  evaluate stage 2, never to train it.
- **Images:** Set A and Set B were converted from TIF to JPEG (quality 95) for upload size (`convert_to_jpg.py`).
  Test images stay TIF.

## Files

The notebooks are the order of steps; each one writes these scripts (`%%writefile`) and calls them. The scripts are
what each step actually does, and can be run on their own (see the commands above).

| File | What it does | Used in |
|---|---|---|
| `convert_to_jpg.py` | Set A/B images TIF → JPEG (quality 95) for a smaller upload | data preparation |
| `eda.py` | dataset statistics: class counts, box sizes, objects per tile | data analysis |
| `common.py` | shared constants (51 outputs, class ids) and helpers (finding data under `/kaggle/input`) | all stages |
| `prepare_data.py` | JSON labels → YOLO dataset, 5% holdout, repeat-factor sampling, extra (mined / pseudo) labels | all training stages |
| `anv_trainer.py` | Ultralytics trainer with the AMP self-test removed (it downloads pretrained weights); optional row lock for stage 2 (`--train-rows`, only tried as a variant) | all training stages |
| `train.py` | one training stage: from the YAML (random init) or from our previous checkpoint | 1a, 1b, 1c, 1d, 2 |
| `predict.py` | tiles → predictions CSV: flip TTA, multi-label NMS, unknown rules, fair 1,000-row cap, deterministic | every evaluation and the final CSV |
| `oe_score.py` | local OE-Score: mAP_K, U-Rec/U-Prec/U-F1, conflict rule | every holdout score |
| `mine.py` | unknown candidates: early vs final checkpoint, flip stability, overlap with labels | 1b |
| `select_unknowns.py` | mining thresholds tuned on the Set B proxy; writes unknown labels for Set A | 1b |
| `tune_unknown.py` | unknown score threshold sweep on the Set B proxy | 1b |
| `pseudo_labels.py` | stage 1 predictions on Set B → labels for old classes and unknowns | 2 |
| `make_copypaste.py` | few-shot objects pasted into Set B's empty tiles (flips, 90° rotations) | 2 |
| `tune_post.py` | sweep of unknown threshold, known guard and relabel on the Set A holdout | final output |
| `view_boxes.py` | crop grids of predicted boxes with their class scores, for visual checks | output checks |

# Stage-2 classifier experiment: report

Branch `exp/stage2-classifier`. Tables are generated from the per-model result JSONs by `ml/cls_report_tables.py`
(built on `ml/cls_report.py`); every number comes from those JSONs or from `logs/cls-train.log`. Percentages
have one decimal. Logos are trademarks used for internal testing only.

## 0. Summary

* Goal: test stage 2 of the proposed pipeline (stage 1 = class-agnostic "is branding" segmenter; stage 2 = classifier on
  uniformly scaled crops: which brand / unknown branding / not branding) in isolation, on crops cut from ground-truth boxes
  (plus jittered and partial boxes to mimic an imperfect stage 1).
* Best model: DINOv2 ViT-S/14 fine-tuned at 112 px, 4x synthetic crops + 40 rendered views per variant (`dino_i112_a0.5_x4tv40`).
  At 128 px crops, clean boxes, all sizes: brand top-1 **78.7%** (learned prototypes) / **77.6%** (rendered-reference prototypes);
  on crops with visible size >= 80 px: **81.6%** (learned) / **86.9%** (reference). Brand top-5 93.8% / 92.5%.
* Go/no-go bar (>= 90% brand top-1 on >= 80 px crops AND <= 5% look-alikes given a brand at the keep-97% threshold):
  **FAIL on accuracy** (86.9% best, learned prototypes 81.6%), **pass on look-alike rejection with learned prototypes**
  (2.7%), fail with reference prototypes (7.1%). Not met by any single mode on both parts.
* Resolution is not the main limit: accuracy is flat from 128 to 48 px (about -0.6 to -2 points), falls to 74.2% at 32 px and 63.6% at 16 px
  (learned, all sizes). Training-set coverage of variants and look-alike classes (sibling brand labels such as fios/verizon, telekom/deutsche-telekom,
  comcast/xfinity) dominates the errors.
* The decisive factor was training data: synthetic crops alone (473/765 variants seen) gave 36.5% brand top-1; adding 40 rendered views of
  every variant gave 73.0%; adding 4x synthetic crops 78.7%.
* Ad-spend weighting (alpha) and the inference tau prior had small or no effect (section 6).
* Caveat: test set is small (795 clean brand crops, 61 of 133 brands, 267 crops >= 80 px), so +-1 point differences are within noise.
  Binomial standard error at 80% with n = 267 is about 2.4 points.

## 1. Setup actually used

### Data

All crops are 128x128 uint8, cut by `ml/cls_data.py`: a square of side 1.2 x the longest box side centred on the box, from the
full-resolution frame (edge replication at borders), area-resized to 128. Per positive instance: 1 clean box, 3 jittered boxes
(each corner offset up to +-15% of the longest side) and 1 partial sub-box (60-85% of width and height at a random offset).
Unknown-branding distractors get a clean and a jittered crop. "Not branding" crops are random footage crops (kind 2) and rendered
look-alikes: text, numbers, signs (kind 3), as many of each as positives per frame. Test look-alikes use held-out fonts (20% hold-out by font file name).

| set | clips | seed / source | role |
|---|---|---|---|
| cls_train_fg_a | 150 | 9101, footage backgrounds (frames_train) | train |
| cls_train_fg_b | 150 | 9102, footage backgrounds | train |
| cls_train_proc | 100 | 9202, procedural backgrounds | train |
| cls_train_fg_c | 1200 | 9103, footage backgrounds (synthesised mid-experiment, 05:28) | train, "x4" runs only |
| cls_val_fg | 40 | 9303 | validation (2339 crops); tau selection and per-epoch monitoring |
| eval2_fg, eval2_proc, eval_curved_fg | 20, 8, 16 | existing eval sets | test (6465 crops: [3975 brand, 896 unknown, 797 footage, 797 look-alike]) |

Each synthetic clip has 4 frames at 2560x1440 and uses the 765 library templates plus 8 distractors. Training crop counts
(from the log and the result JSONs):

| training mix | brand | unknown | footage | look-alike | total | variants seen in synth clips |
|---|---|---|---|---|---|---|
| synth only (fg_a + fg_b + proc) | 14725 | 3176 | 2973 | 2971 | 23845 | 473 / 765 (designs 151/153, brands 132/133) |
| + 40 rendered views per variant (`tv40`) | 45325 | 3176 | 2973 | 2971 | 54445 | 473 / 765 synth (rendered views cover all 765) |
| + fg_c (`x4tv40`) | 89520 | 12572 | 11946 | 11954 | 125992 | 753 / 765 |

Test positives: 795 clean brand crops from 61 brands (of 133), 267 of them with visible size >= 80 px (visible size = sqrt of visible pixel count);
the jitter and partial sets have 2385 and 795 crops. Test footage backgrounds are all unseen in training (`train_bg` n = 0); eval2_proc is procedural.
The test variants are all in the 765-variant library, i.e. recognising genuinely new brands/variants was NOT tested (only 8 clean test crops are of variants not seen in synth clips, and those do appear in the rendered views).

### Run names

* `<arch>_i<N>_a<alpha>`: architecture, model input px N, spend exponent alpha. Trained on synth only (473/765 variants).
* `_tv40`: also trained on 40 rendered views of every variant (`--train-views 40`, `ml/cls_refs.py` with seed 777, 30600 crops = 765 x 40,
  added as clean positives). These are a different render from the evaluation reference views (20 per variant, default seed).
* `_x4tv40`: `_tv40` plus ~4x the synthetic crops: `cls_train_fg_c` (1200 footage-background clips) added to the training sets.
  Derived from the log: synthetic crops 23845 -> 95392 (4.0x), 125992 total. The exact launcher command for this run is not in the log; the
  suffix is interpreted from the counts and from the synthesis entry in `logs/cls-synth.log` (fg_c: 1200 clips, seed 9103).
* `_b2048`: batch size 2048 instead of 512 (12 steps/epoch instead of 47, 360 steps total). Run on mnv3 to see whether a larger batch fixes
  the low GPU utilisation (89% vs 63%, 56 s vs 79 s total training time) of the small network. It did not help accuracy (10.2% vs 17.1% brand top-1) because it takes 4x fewer steps.

### Models, loss, training

| run | arch | input px | alpha | params M (embedding net) | GFLOPs (as reported by torch FlopCounterMode) | epochs | mean train GPU util % |
|---|---|---|---|---|---|---|---|
| resnet_i64_a0.5 | resnet | 64 | 0.5 | 2.83 | 1.11 | 30 | 87 |
| mnv3_i64_a0.5 | mnv3 | 64 | 0.5 | 1.00 | 0.01 | 30 | 50 |
| mnv3_i96_a0.5 | mnv3 | 96 | 0.5 | 1.00 | 0.02 | 30 | 63 |
| mnv3_i96_a0.5_b2048 | mnv3 | 96 | 0.5 | 1.00 | 0.02 | 30 | 89 |
| dino_i112_a0 | dino | 112 | 0.0 | 22.16 | 2.87 | 30 | 92 |
| dino_i112_a0.5 | dino | 112 | 0.5 | 22.16 | 2.87 | 30 | 93 |
| dino_i112_a1 | dino | 112 | 1.0 | 22.16 | 2.87 | 30 | 93 |
| dino_i112_a0.5_tv40 | dino | 112 | 0.5 | 22.16 | 2.87 | 30 | 94 |
| dino_i112_a0.5_x4tv40 | dino | 112 | 0.5 | 22.16 | 2.87 | 30 | 91 |
| mnv3_i96_a0.5_x4tv40 | mnv3 | 96 | 0.5 | 1.00 | 0.02 | 30 | 60 |
| resnet_i64_a0.5_x4tv40 | resnet | 64 | 0.5 | 2.83 | 1.11 | 30 | 84 |

* DINOv2 ViT-S/14 (torch hub, fine-tuned; CLS + mean patch tokens -> linear 128-d), MobileNetV3-Small (ImageNet-pretrained, 576 -> 128-d),
  small ResNet from scratch (widths 32/64/128/256, 128-d).
* Embedding is L2-normalised; logits = scaled cosine (s = 16) to one learned prototype per variant (765) plus 4 "unknown branding" and 8 "not branding"
  prototypes (group logit = logsumexp over members). Design (153) and brand (133) logits are logsumexp of member variant logits; the reject classes
  are appended at every level. Loss = 0.25 CE(variant) + 0.25 CE(design) + 0.5 CE(brand), per-sample weight = (brand spend)^alpha, normalised to mean 1 over brand crops (reject crops weight 1).
* AdamW (weight decay 0.05), head LR 1e-3, pretrained backbone LR 1e-5 (dino, mnv3), 1 epoch warm-up then cosine, bf16 autocast, 30 epochs, batch 512 (except b2048). seed 0.
* Mixed resolution: every training crop is rotated (+-10 deg), colour-jittered at 128 px, then area-downscaled to a random size from
  {128, 96, 64, 48, 32, 24, 16}, blurred / JPEG-degraded with p = 0.5 each, and resized to the model input.
* Training crops live on the GPU (1.29 GB, 2.79 GB); the 125992-crop set (6.19 GB) lives in pinned host memory, which explains the lower
  GPU utilisation of the small models there. Wall times (log): dino x4tv40 about 23 min (247 steps/epoch, 91% GPU), resnet 12 min (84%), mnv3 7 min (60%).
  Dino runs have 91-94% mean GPU utilisation, resnet 84-87%, mnv3 50-63% (89% with b2048).
* Inference modes: **learned prototypes** (the trained prototype matrix) and **rendered-reference prototypes** (each variant's prototype = normalised mean
  embedding of 20 rendered views of that variant, `refs_v20.npz`; reject prototypes stay learned). The second mode is meant to allow adding brands without retraining.
  Spend prior tau adds tau * log(n_brands * share_b) to each brand's logits; tau* is chosen on the val set (grid 0 ... 2.0). Unless stated, tables use tau = 0.
* Evaluation: all numbers at the "crop size" given (the 128 px crop is area-downscaled to that size, then resized to the model input), clean boxes unless stated.

### Deviations from the plan and why

1. **First round (synth-only) overfit and failed.** `cls_train_fg_a/b/proc` contain only 473 of the 765 variants (designs 151/153, brands 132/133), so the 292
   missing variants had no training signal in their prototypes. Training loss went to 0.056 (dino) while validation brand top-1 stayed at about 23% (dino, epoch 30: 23.2%; peak 26.3% at epoch 6),
   test brand top-1 36.5% (learned) / 48.2% (reference) at 128 px. The reject classes were fine (val reject accuracy 98.8%).
2. **Rendered training views.** To cover all 765 variants, `scripts/cls_train.sh --train-views 40` renders 40 views per variant (`tv40`), +30600 clean brand crops
   (`ml/cls_refs.py`, seed 777). That raised test brand top-1 from 36.5% to 73.0% (learned).
3. **More synthetic crops (`x4tv40`)**: 1200 more footage-background clips (`cls_train_fg_c`), 4.0x the synthetic crops; 753/765 variants now seen in synth clips. Learned 78.7%.
4. **Batch 2048 run** (see above), a failed attempt to raise mnv3 GPU utilisation.
5. The plan listed alpha in {0, 0.5, 1}; this was run only on the weak synth-only dino model, not re-run on the final x4tv40 setup. Nothing else was dropped. Hyper-parameters were not tuned (single seed per run).

## 2. Main results: every model run

Test crops at 128 px, clean boxes, tau = 0. "brand@1" = all sizes; ">=80 px" = visible size >= 80. Look-alike FA (false accept), footage FA and
unknown-as-brand are measured on >= 80 px crops at the threshold on max brand probability that keeps 97% of true brand crops (>= 80 px); "brand@1 of kept" is
top-1 among those kept brand crops. Look-alike FA uses held-out fonts only. Best row marked.

| run | prototypes | brand@1 | brand@1 >=80 px | brand@5 | design@1 | variant@1 | variant@5 | look-alike FA | footage FA | unknown-as-brand | brand@1 of kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| resnet_i64_a0.5 | proto | 17.1 | 25.1 | 40.3 | 14.6 | 9.3 | 27.4 | 45.1 | 58.4 | 4.3 | 25.9 |
| resnet_i64_a0.5 | refs | 30.8 | 44.6 | 52.8 | 27.4 | 21.8 | 48.2 | 96.3 | 92.8 | 99.6 | 45.9 |
| mnv3_i64_a0.5 | proto | 9.1 | 16.1 | 28.9 | 7.7 | 3.4 | 13.3 | 65.9 | 56.4 | 38.3 | 16.6 |
| mnv3_i64_a0.5 | refs | 16.4 | 23.6 | 38.7 | 14.0 | 8.4 | 24.2 | 98.5 | 87.8 | 97.0 | 24.3 |
| mnv3_i96_a0.5 | proto | 17.1 | 24.0 | 41.4 | 15.5 | 6.5 | 20.4 | 58.4 | 55.6 | 27.8 | 24.7 |
| mnv3_i96_a0.5 | refs | 24.5 | 39.3 | 44.5 | 24.5 | 15.0 | 37.9 | 97.5 | 90.6 | 99.1 | 40.5 |
| mnv3_i96_a0.5_b2048 | proto | 10.2 | 12.0 | 34.5 | 9.4 | 3.1 | 11.6 | 71.3 | 64.5 | 40.9 | 12.4 |
| mnv3_i96_a0.5_b2048 | refs | 21.6 | 34.8 | 42.1 | 20.3 | 13.3 | 30.7 | 97.9 | 90.6 | 99.6 | 35.9 |
| dino_i112_a0 | proto | 35.6 | 46.1 | 57.7 | 33.5 | 20.8 | 36.6 | 12.7 | 16.7 | 0.0 | 47.5 |
| dino_i112_a0 | refs | 49.3 | 60.7 | 72.5 | 44.2 | 37.1 | 63.8 | 93.3 | 75.1 | 11.3 | 62.5 |
| dino_i112_a0.5 | proto | 36.5 | 50.2 | 55.7 | 34.6 | 21.9 | 35.3 | 15.4 | 22.7 | 0.9 | 51.7 |
| dino_i112_a0.5 | refs | 48.2 | 60.7 | 71.1 | 44.0 | 38.1 | 62.0 | 88.1 | 71.3 | 12.2 | 62.5 |
| dino_i112_a1 | proto | 33.7 | 47.2 | 55.7 | 33.0 | 21.4 | 35.1 | 17.5 | 24.3 | 3.0 | 48.6 |
| dino_i112_a1 | refs | 46.5 | 61.0 | 67.7 | 41.4 | 34.1 | 60.3 | 89.8 | 72.9 | 13.9 | 62.9 |
| dino_i112_a0.5_tv40 | proto | 73.0 | 78.7 | 89.7 | 70.3 | 54.1 | 85.8 | 6.4 | 4.6 | 0.0 | 81.1 |
| dino_i112_a0.5_tv40 | refs | 73.6 | 79.4 | 90.1 | 70.4 | 60.1 | 86.7 | 13.3 | 2.8 | 0.0 | 81.9 |
| dino_i112_a0.5_x4tv40 **(best)** | proto | 78.7 | 81.6 | 93.8 | 75.5 | 59.5 | 88.6 | 2.7 | 1.4 | 0.0 | 84.2 |
| dino_i112_a0.5_x4tv40 **(best)** | refs | 77.6 | 86.9 | 92.5 | 73.5 | 57.7 | 90.2 | 7.1 | 2.2 | 0.0 | 89.6 |
| mnv3_i96_a0.5_x4tv40 | proto | 47.3 | 59.9 | 66.9 | 44.8 | 35.8 | 58.7 | 42.0 | 26.5 | 4.3 | 61.8 |
| mnv3_i96_a0.5_x4tv40 | refs | 44.7 | 61.4 | 68.3 | 42.3 | 34.3 | 59.2 | 84.4 | 72.1 | 50.9 | 62.9 |
| resnet_i64_a0.5_x4tv40 | proto | 67.9 | 69.3 | 86.9 | 65.5 | 48.6 | 80.4 | 16.0 | 22.5 | 1.3 | 71.4 |
| resnet_i64_a0.5_x4tv40 | refs | 68.3 | 75.3 | 87.9 | 64.7 | 49.2 | 81.6 | 31.6 | 27.1 | 2.2 | 77.6 |


Observations:

* Best overall: `dino_i112_a0.5_x4tv40`. Learned prototypes give the best all-size brand top-1 (78.7%) and the best rejection (look-alike FA 2.7%);
  reference prototypes give the best >= 80 px accuracy (86.9%, 89.6% after the keep-97% threshold) but a worse look-alike FA (7.1%).
* Only dino reaches the 73-79% range; the from-scratch ResNet (2.8 M params, 1.1 GFLOPs at 64 px) reaches 67.9% / 68.3%; MobileNetV3-Small only 47.3% / 44.7%
  (1.0 M params, 0.02 GFLOPs at 96 px): the 1 M-parameter pretrained model underfits (final training loss 1.30 vs 0.24 for dino).
* Synth-only models: reference prototypes beat learned prototypes (e.g. dino 48.2% vs 36.5%) because the references cover the 292 variants without synth training data; but their
  rejection collapses (look-alike FA 88-98%, unknown-as-brand 11-100% for these runs); the likely cause is that reference prototypes of the untrained variants have no calibrated relation to the learned reject prototypes (not tested).
  Once all variants are trained (tv40, x4tv40) the two modes are within about 1 point for all-size accuracy.
* Variant-level accuracy is much lower than brand (59.5% variant@1 vs 78.7% brand@1, learned prototypes): many variants of a brand look alike.
* Pure single-model comparisons are at one seed and 30 epochs; differences below about 2-3 points between runs are not conclusive.

## 3. Resolution cliff

Brand top-1 (%) vs crop size (the 128 px crop is downscaled to the given size, then resized to the model input), tau = 0. Best model and runner-up among the x4tv40 runs
(from-scratch ResNet, 64 px input). "all" = all visible sizes, ">=80 px" = crops whose instance has visible size >= 80.
Clean boxes, jittered boxes (+-15%) and partial sub-boxes are shown.


**dino_i112_a0.5_x4tv40, proto prototypes** (brand top-1 %, tau = 0)

| boxes | visible size | 128 | 96 | 64 | 48 | 32 | 24 | 16 |
|---|---|---|---|---|---|---|---|---|
| clean | all | 78.7 | 76.9 | 78.4 | 78.1 | 74.2 | 70.9 | 63.6 |
| clean | >=80 px | 81.6 | 80.9 | 82.4 | 80.5 | 77.9 | 74.9 | 72.3 |
| jitter | all | 75.8 | 75.0 | 76.1 | 75.3 | 72.9 | 69.3 | 61.4 |
| jitter | >=80 px | 79.0 | 78.4 | 79.5 | 78.8 | 76.7 | 73.7 | 68.2 |
| partial | all | 74.2 | 74.3 | 74.3 | 74.8 | 73.5 | 68.6 | 63.1 |
| partial | >=80 px | 76.4 | 76.0 | 75.7 | 76.8 | 76.0 | 71.9 | 68.5 |


**dino_i112_a0.5_x4tv40, refs prototypes** (brand top-1 %, tau = 0)

| boxes | visible size | 128 | 96 | 64 | 48 | 32 | 24 | 16 |
|---|---|---|---|---|---|---|---|---|
| clean | all | 77.6 | 77.5 | 77.5 | 76.4 | 75.5 | 71.1 | 65.7 |
| clean | >=80 px | 86.9 | 85.4 | 85.0 | 83.1 | 81.6 | 77.9 | 73.4 |
| jitter | all | 75.5 | 75.4 | 76.4 | 76.0 | 73.2 | 69.7 | 61.6 |
| jitter | >=80 px | 83.5 | 83.5 | 82.8 | 82.3 | 79.0 | 77.4 | 70.5 |
| partial | all | 74.1 | 72.8 | 73.8 | 73.8 | 70.9 | 67.8 | 61.4 |
| partial | >=80 px | 82.0 | 80.1 | 80.1 | 80.5 | 77.9 | 74.9 | 71.9 |


**resnet_i64_a0.5_x4tv40, proto prototypes** (brand top-1 %, tau = 0)

| boxes | visible size | 128 | 96 | 64 | 48 | 32 | 24 | 16 |
|---|---|---|---|---|---|---|---|---|
| clean | all | 67.9 | 67.5 | 67.7 | 67.7 | 66.9 | 66.2 | 61.5 |
| clean | >=80 px | 69.3 | 69.7 | 69.3 | 70.8 | 70.0 | 68.5 | 66.3 |
| jitter | all | 65.8 | 65.6 | 65.6 | 65.8 | 64.8 | 62.9 | 56.4 |
| jitter | >=80 px | 68.3 | 68.3 | 67.8 | 68.5 | 68.0 | 66.0 | 61.2 |
| partial | all | 60.5 | 60.1 | 60.6 | 60.6 | 60.3 | 58.4 | 54.1 |
| partial | >=80 px | 67.4 | 67.8 | 66.7 | 68.2 | 67.8 | 64.8 | 62.2 |


**resnet_i64_a0.5_x4tv40, refs prototypes** (brand top-1 %, tau = 0)

| boxes | visible size | 128 | 96 | 64 | 48 | 32 | 24 | 16 |
|---|---|---|---|---|---|---|---|---|
| clean | all | 68.3 | 67.9 | 68.2 | 68.6 | 67.4 | 66.3 | 61.3 |
| clean | >=80 px | 75.3 | 74.5 | 74.9 | 73.8 | 75.3 | 74.2 | 67.0 |
| jitter | all | 65.6 | 65.7 | 65.7 | 65.9 | 64.6 | 62.3 | 56.3 |
| jitter | >=80 px | 74.0 | 73.4 | 73.9 | 73.3 | 72.3 | 69.2 | 64.2 |
| partial | all | 59.2 | 59.7 | 59.2 | 60.0 | 58.6 | 56.0 | 51.3 |
| partial | >=80 px | 71.2 | 71.9 | 71.2 | 71.5 | 70.0 | 67.8 | 62.9 |


Reading: for the best model, accuracy is flat from 128 down to 48 px (clean/all learned 78.7 -> 78.1), then drops to 74.2 at 32, 70.9 at 24 and 63.6 at 16 px
(>= 80 px subset: 72.3% at 16 px). The "cliff" is therefore below about 32 px of crop side; 64 px is an adequate working size. The runner-up shows a similar but milder
fall (67.9 -> 61.5 at 16 px) from a lower start. Jittered boxes cost about 3 points and partial boxes 4-5 points (best, learned, all sizes: 78.7 -> 75.8 -> 74.2).
Note that crop size is the size after resampling the already-extracted crop; it is not the same as the visible logo size (see section 4).

## 4. Breakdowns for the best model (`dino_i112_a0.5_x4tv40`, 128 px crops)


#### dino_i112_a0.5_x4tv40, proto prototypes, 128 px crops, tau = 0

| subset | n | brand@1 |
|---|---|---|
| visible 0-40 px (clean) | 324 | 75.3 |
| visible 40-80 px (clean) | 204 | 80.4 |
| visible 80-200 px (clean) | 180 | 78.9 |
| visible 200-inf px (clean) | 87 | 87.4 |
| surface flat (clean) | 318 | 79.9 |
| surface cylinder (clean) | 214 | 80.8 |
| surface cloth (clean) | 263 | 75.7 |
| surface flat, >=80 px (clean) | 101 | 84.2 |
| surface cylinder, >=80 px (clean) | 85 | 82.4 |
| surface cloth, >=80 px (clean) | 81 | 77.8 |
| background train_bg (clean) | 0 | - |
| background unseen_bg (clean) | 690 | 80.0 |
| background procedural (clean) | 105 | 70.5 |
| variant seen in synth training (clean) | 787 | 78.9 |
| variant unseen in synth training (clean) | 8 | 62.5 |

| eval set | boxes | n | brand@1 | brand@5 | design@1 | variant@1 | spend-wtd | n >=80 | brand@1 >=80 |
|---|---|---|---|---|---|---|---|---|---|
| all | clean | 795 | 78.7 | 93.8 | 75.5 | 59.5 | 78.6 | 267 | 81.6 |
| all | jitter | 2385 | 75.8 | 92.4 | 73.3 | 57.8 | 76.4 | 801 | 79.0 |
| all | partial | 795 | 74.2 | 91.9 | 70.7 | 55.5 | 74.5 | 267 | 76.4 |
| eval2_fg | clean | 418 | 83.0 | 96.2 | 80.6 | 67.5 | 86.3 | 131 | 83.2 |
| eval2_fg | jitter | 1254 | 79.8 | 94.6 | 78.3 | 66.5 | 83.8 | 393 | 79.4 |
| eval2_fg | partial | 418 | 78.7 | 94.5 | 76.3 | 64.1 | 81.9 | 131 | 77.1 |
| eval2_proc | clean | 105 | 70.5 | 78.1 | 69.5 | 50.5 | 68.3 | 15 | 66.7 |
| eval2_proc | jitter | 315 | 71.1 | 78.1 | 70.2 | 49.5 | 67.5 | 45 | 66.7 |
| eval2_proc | partial | 105 | 71.4 | 79.0 | 69.5 | 47.6 | 67.9 | 15 | 66.7 |
| eval_curved_fg | clean | 272 | 75.4 | 96.3 | 69.9 | 50.7 | 68.3 | 121 | 81.8 |
| eval_curved_fg | jitter | 816 | 71.4 | 94.6 | 66.9 | 47.7 | 65.9 | 363 | 80.2 |
| eval_curved_fg | partial | 272 | 68.4 | 93.0 | 62.5 | 45.2 | 63.2 | 121 | 76.9 |


#### dino_i112_a0.5_x4tv40, refs prototypes, 128 px crops, tau = 0

| subset | n | brand@1 |
|---|---|---|
| visible 0-40 px (clean) | 324 | 74.7 |
| visible 40-80 px (clean) | 204 | 70.1 |
| visible 80-200 px (clean) | 180 | 86.7 |
| visible 200-inf px (clean) | 87 | 87.4 |
| surface flat (clean) | 318 | 81.8 |
| surface cylinder (clean) | 214 | 75.7 |
| surface cloth (clean) | 263 | 74.1 |
| surface flat, >=80 px (clean) | 101 | 89.1 |
| surface cylinder, >=80 px (clean) | 85 | 90.6 |
| surface cloth, >=80 px (clean) | 81 | 80.2 |
| background train_bg (clean) | 0 | - |
| background unseen_bg (clean) | 690 | 79.1 |
| background procedural (clean) | 105 | 67.6 |
| variant seen in synth training (clean) | 787 | 77.9 |
| variant unseen in synth training (clean) | 8 | 50.0 |

| eval set | boxes | n | brand@1 | brand@5 | design@1 | variant@1 | spend-wtd | n >=80 | brand@1 >=80 |
|---|---|---|---|---|---|---|---|---|---|
| all | clean | 795 | 77.6 | 92.5 | 73.5 | 57.7 | 76.8 | 267 | 86.9 |
| all | jitter | 2385 | 75.5 | 92.2 | 71.6 | 56.6 | 74.9 | 801 | 83.5 |
| all | partial | 795 | 74.1 | 90.9 | 69.8 | 53.8 | 73.6 | 267 | 82.0 |
| eval2_fg | clean | 418 | 86.4 | 95.9 | 83.5 | 70.3 | 87.8 | 131 | 87.8 |
| eval2_fg | jitter | 1254 | 83.3 | 94.3 | 81.0 | 68.2 | 84.8 | 393 | 81.9 |
| eval2_fg | partial | 418 | 83.5 | 94.5 | 80.9 | 65.8 | 84.5 | 131 | 82.4 |
| eval2_proc | clean | 105 | 67.6 | 75.2 | 58.1 | 33.3 | 62.8 | 15 | 66.7 |
| eval2_proc | jitter | 315 | 67.9 | 75.9 | 58.4 | 33.0 | 65.1 | 45 | 66.7 |
| eval2_proc | partial | 105 | 69.5 | 75.2 | 60.0 | 35.2 | 64.1 | 15 | 66.7 |
| eval_curved_fg | clean | 272 | 68.0 | 93.8 | 64.0 | 47.8 | 61.5 | 121 | 88.4 |
| eval_curved_fg | jitter | 816 | 66.4 | 95.3 | 62.3 | 47.9 | 60.0 | 363 | 87.3 |
| eval_curved_fg | partial | 272 | 61.4 | 91.5 | 56.6 | 42.6 | 57.0 | 121 | 83.5 |


Reading:

* By visible size (learned prototypes): 75.3% for < 40 px, 80.4% for 40-80, 78.9% for 80-200, 87.4% for >= 200 px. Reference prototypes: 74.7 / 70.1 / 86.7 / 87.4;
  they are clearly better on larger logos and worse for 40-80 px.
* By surface: cloth is the hardest (75.7% / 74.1%; >= 80 px 77.8% / 80.2%); flat 79.9% / 81.8% (>= 80 px 84.2% / 89.1%); cylinder 80.8% / 75.7% (>= 80 px 82.4% / 90.6%). Subsets are 81-101 crops each at >= 80 px, so differences of a few points are noise.
* By eval set (clean, all sizes, learned): eval2_fg 83.0%, eval_curved_fg 75.4% (81.8% on >= 80 px), eval2_proc 70.5% (only 15 crops >= 80 px).
* Clean vs jitter vs partial (all sets, learned): 78.7 / 75.8 / 74.2; >= 80 px: 81.6 / 79.0 / 76.4 (reference prototypes 86.9 / 83.5 / 82.0).
* Background: all footage test backgrounds were unseen in training (80.0%, n = 690; the `train_bg` bin is empty); procedural backgrounds 70.5% (n = 105).
  A seen-vs-unseen background comparison is therefore not available. Variant seen vs unseen in synth clips: 78.9% (n = 787) vs 62.5% (n = 8, too few to conclude).

## 5. Rejection

Rejection score = max brand probability. Thresholds are chosen on the test positives to keep 99 / 97 / 95% of the true brand crops (clean boxes). "all" = all
sizes, "ge80" = visible size >= 80 px. False accept = fraction of crops of that kind whose max brand probability exceeds the threshold (i.e. would be assigned a brand).
Look-alikes use held-out fonts. Unknown-as-brand = unknown-branding distractors (clean crops).


#### dino_i112_a0.5_x4tv40, proto prototypes, 128 px crops, tau = 0

| crops | true brands kept | threshold | brand@1 of kept | look-alike FA | footage FA | unknown-as-brand |
|---|---|---|---|---|---|---|
| all | 99% | 0.033 | 79.5 | 5.8 | 8.0 | 0.4 |
| all | 97% | 0.096 | 81.2 | 3.0 | 2.8 | 0.2 |
| all | 95% | 0.138 | 82.6 | 2.8 | 1.4 | 0.0 |
| ge80 | 99% | 0.076 | 82.6 | 4.0 | 2.6 | 0.0 |
| ge80 | 97% | 0.120 | 84.2 | 2.7 | 1.4 | 0.0 |
| ge80 | 95% | 0.154 | 85.8 | 2.5 | 0.8 | 0.0 |

| crops | n brand | n look-alike | n footage | n unknown | AUROC brand vs look-alike+footage | AUROC brand vs look-alike |
|---|---|---|---|---|---|---|
| all | 795 | 797 | 797 | 448 | 0.995 | 0.994 |
| ge80 | 267 | 481 | 498 | 230 | 0.997 | 0.996 |


#### dino_i112_a0.5_x4tv40, refs prototypes, 128 px crops, tau = 0

| crops | true brands kept | threshold | brand@1 of kept | look-alike FA | footage FA | unknown-as-brand |
|---|---|---|---|---|---|---|
| all | 99% | 0.090 | 78.4 | 8.2 | 4.1 | 0.2 |
| all | 97% | 0.125 | 80.0 | 6.8 | 2.8 | 0.2 |
| all | 95% | 0.176 | 81.2 | 5.3 | 1.9 | 0.2 |
| ge80 | 99% | 0.118 | 87.9 | 7.7 | 3.0 | 0.0 |
| ge80 | 97% | 0.151 | 89.6 | 7.1 | 2.2 | 0.0 |
| ge80 | 95% | 0.212 | 90.9 | 4.8 | 1.8 | 0.0 |

| crops | n brand | n look-alike | n footage | n unknown | AUROC brand vs look-alike+footage | AUROC brand vs look-alike |
|---|---|---|---|---|---|---|
| all | 795 | 797 | 797 | 448 | 0.993 | 0.989 |
| ge80 | 267 | 481 | 498 | 230 | 0.995 | 0.992 |


Reading: AUROC brand vs not-branding (look-alikes + footage) is 0.995 (all) / 0.997 (>= 80 px) for learned prototypes and 0.993 / 0.995 for reference prototypes.
At keep-97% on >= 80 px: learned 2.7% look-alikes, 1.4% footage, 0.0% unknown assigned a brand, with brand top-1 of kept crops 84.2%; reference 7.1% / 2.2% / 0.0% with 89.6%.
On all sizes at keep-97%: learned 3.0% / 2.8% / 0.2%, reference 6.8% / 2.8% / 0.2%. Keeping 99% costs 4.0% (learned) to 7.7% (reference) look-alike false accepts on >= 80 px.
Unknown branding is almost never labelled a brand (<= 0.4% in all rows). Rejection is not the weak part; the brand identity is.
Note: the keep-97% threshold is chosen on the test positives themselves (as in the plan), so it is slightly optimistic for the real deployment, where it would be set on validation data.

## 6. Ad-spend weighting

### alpha 0 / 0.5 / 1 (synth-only training; dino 112, 128 px, clean)

Only the weak synth-only models were run for the alpha comparison (the x4tv40 setup was run with alpha 0.5 only). "spend-weighted" = brand top-1 with each
crop weighted by its brand's ad-spend share (`ml/brand_spend.tsv`).

**Synth-only training (473/765 variants), 128 px crops, clean.**

| run | prototypes | brand@1 | spend-weighted | brand@1 >=80 | spend-wtd >=80 | tau* | brand@1 @tau* | spend-wtd @tau* |
|---|---|---|---|---|---|---|---|---|
| dino_i112_a0 | proto | 35.6 | 31.4 | 46.1 | 40.5 | 1.25 | 34.1 | 34.0 |
| dino_i112_a0 | refs | 49.3 | 42.1 | 60.7 | 45.5 | 0.4 | 48.4 | 42.9 |
| dino_i112_a0.5 | proto | 36.5 | 34.4 | 50.2 | 49.5 | 1.0 | 34.8 | 34.0 |
| dino_i112_a0.5 | refs | 48.2 | 41.9 | 60.7 | 47.6 | 0.4 | 46.0 | 44.0 |
| dino_i112_a1 | proto | 33.7 | 29.7 | 47.2 | 40.2 | 1.0 | 32.8 | 31.9 |
| dino_i112_a1 | refs | 46.5 | 40.2 | 61.0 | 46.7 | 0.5 | 45.0 | 43.1 |


Reading: plain top-1 is best at alpha 0 / 0.5 (learned 35.6 / 36.5; reference 49.3 / 48.2) and lower at alpha 1 (33.7 / 46.5). Spend-weighted accuracy is highest at alpha 0.5 with learned prototypes
(34.4% vs 31.4% at alpha 0 and 29.7% at alpha 1; >= 80 px 49.5% vs 40.5% and 40.2%), but reference prototypes show no such benefit (41.9% vs 42.1% vs 40.2%).
Differences of 1-3 points at n = 795 are within noise (standard error about 1.7 points), so the data show no clear effect of alpha; alpha = 1 looks mildly harmful.
These models are far from the useful regime (36-49%), so this comparison should be repeated on the x4tv40 setup before drawing a conclusion.

### Inference spend prior tau

Test effect of the val-chosen tau* at 128 px, clean (all runs), and the val curves (spend-weighted / plain brand top-1 on the val set) for the best model, the synth-only dino baseline and dino tv40:

**dino_i112_a0.5_x4tv40, proto**: val_tau_curve (tau -> [spend-weighted, plain] brand top-1 on val), tau* = 0.8


| tau | spend-wtd % | plain % |
|---|---|---|
| 0.0 | 78.2 | 74.7 |
| 0.1 | 78.5 | 74.9 |
| 0.2 | 78.5 | 74.9 |
| 0.3 | 78.7 | 74.9 |
| 0.4 | 78.9 | 75.0 |
| 0.5 | 78.8 | 74.8 |
| 0.6 | 79.0 | 74.8 |
| 0.8 | 79.1 | 74.6 |
| 1.0 | 78.9 | 73.9 |
| 1.25 | 78.7 | 73.2 |
| 1.5 | 78.6 | 72.6 |
| 2.0 | 78.2 | 71.1 |

**dino_i112_a0.5_x4tv40, refs**: val_tau_curve (tau -> [spend-weighted, plain] brand top-1 on val), tau* = 0.8


| tau | spend-wtd % | plain % |
|---|---|---|
| 0.0 | 80.7 | 78.1 |
| 0.1 | 80.7 | 78.0 |
| 0.2 | 80.8 | 78.0 |
| 0.3 | 81.0 | 78.1 |
| 0.4 | 81.3 | 78.3 |
| 0.5 | 81.3 | 78.0 |
| 0.6 | 81.1 | 77.6 |
| 0.8 | 81.5 | 77.3 |
| 1.0 | 81.1 | 76.7 |
| 1.25 | 81.1 | 76.2 |
| 1.5 | 80.8 | 75.5 |
| 2.0 | 80.8 | 74.7 |

**dino_i112_a0.5, proto**: val_tau_curve (tau -> [spend-weighted, plain] brand top-1 on val), tau* = 1.0


| tau | spend-wtd % | plain % |
|---|---|---|
| 0.0 | 16.0 | 20.8 |
| 0.1 | 16.0 | 20.7 |
| 0.2 | 16.1 | 20.8 |
| 0.3 | 16.1 | 20.7 |
| 0.4 | 16.3 | 20.7 |
| 0.5 | 16.4 | 20.5 |
| 0.6 | 16.8 | 20.7 |
| 0.8 | 17.2 | 20.8 |
| 1.0 | 17.5 | 20.9 |
| 1.25 | 17.4 | 20.3 |
| 1.5 | 17.5 | 20.1 |
| 2.0 | 17.3 | 19.5 |

**dino_i112_a0.5, refs**: val_tau_curve (tau -> [spend-weighted, plain] brand top-1 on val), tau* = 0.4


| tau | spend-wtd % | plain % |
|---|---|---|
| 0.0 | 40.2 | 45.0 |
| 0.1 | 41.2 | 45.4 |
| 0.2 | 41.6 | 45.4 |
| 0.3 | 42.2 | 45.3 |
| 0.4 | 42.8 | 45.2 |
| 0.5 | 42.6 | 44.4 |
| 0.6 | 42.6 | 43.6 |
| 0.8 | 42.6 | 42.0 |
| 1.0 | 41.6 | 40.0 |
| 1.25 | 40.1 | 36.7 |
| 1.5 | 38.1 | 33.5 |
| 2.0 | 35.5 | 28.7 |

**dino_i112_a0.5_tv40, proto**: val_tau_curve (tau -> [spend-weighted, plain] brand top-1 on val), tau* = 1.0


| tau | spend-wtd % | plain % |
|---|---|---|
| 0.0 | 74.4 | 69.6 |
| 0.1 | 74.7 | 69.8 |
| 0.2 | 74.7 | 69.8 |
| 0.3 | 74.9 | 69.8 |
| 0.4 | 75.2 | 70.0 |
| 0.5 | 75.4 | 69.9 |
| 0.6 | 75.4 | 69.8 |
| 0.8 | 75.5 | 69.7 |
| 1.0 | 75.7 | 69.7 |
| 1.25 | 75.6 | 69.3 |
| 1.5 | 75.6 | 68.9 |
| 2.0 | 75.0 | 67.5 |

**dino_i112_a0.5_tv40, refs**: val_tau_curve (tau -> [spend-weighted, plain] brand top-1 on val), tau* = 0.5


| tau | spend-wtd % | plain % |
|---|---|---|
| 0.0 | 75.3 | 72.2 |
| 0.1 | 75.5 | 72.1 |
| 0.2 | 75.5 | 71.8 |
| 0.3 | 75.8 | 72.0 |
| 0.4 | 76.2 | 71.9 |
| 0.5 | 76.5 | 72.0 |
| 0.6 | 76.4 | 71.7 |
| 0.8 | 76.2 | 71.4 |
| 1.0 | 76.2 | 71.2 |
| 1.25 | 75.7 | 70.3 |
| 1.5 | 75.5 | 69.8 |
| 2.0 | 74.3 | 68.1 |

**Test effect of tau* (128 px, clean)**


| run | prototypes | tau* | brand@1 tau=0 | brand@1 tau* | spend-wtd tau=0 | spend-wtd tau* |
|---|---|---|---|---|---|---|
| resnet_i64_a0.5 | proto | 2.0 | 17.1 | 13.3 | 17.9 | 19.3 |
| resnet_i64_a0.5 | refs | 0.6 | 30.8 | 30.3 | 26.6 | 32.8 |
| mnv3_i64_a0.5 | proto | 0.2 | 9.1 | 8.6 | 9.2 | 9.1 |
| mnv3_i64_a0.5 | refs | 0.4 | 16.4 | 14.8 | 13.1 | 13.3 |
| mnv3_i96_a0.5 | proto | 2.0 | 17.1 | 10.1 | 17.6 | 15.9 |
| mnv3_i96_a0.5 | refs | 0.2 | 24.5 | 25.8 | 19.3 | 22.1 |
| mnv3_i96_a0.5_b2048 | proto | 1.25 | 10.2 | 8.1 | 8.3 | 12.5 |
| mnv3_i96_a0.5_b2048 | refs | 0.5 | 21.6 | 20.6 | 16.1 | 18.5 |
| dino_i112_a0 | proto | 1.25 | 35.6 | 34.1 | 31.4 | 34.0 |
| dino_i112_a0 | refs | 0.4 | 49.3 | 48.4 | 42.1 | 42.9 |
| dino_i112_a0.5 | proto | 1.0 | 36.5 | 34.8 | 34.4 | 34.0 |
| dino_i112_a0.5 | refs | 0.4 | 48.2 | 46.0 | 41.9 | 44.0 |
| dino_i112_a1 | proto | 1.0 | 33.7 | 32.8 | 29.7 | 31.9 |
| dino_i112_a1 | refs | 0.5 | 46.5 | 45.0 | 40.2 | 43.1 |
| dino_i112_a0.5_tv40 | proto | 1.0 | 73.0 | 69.9 | 73.3 | 72.1 |
| dino_i112_a0.5_tv40 | refs | 0.5 | 73.6 | 72.7 | 72.7 | 72.9 |
| dino_i112_a0.5_x4tv40 | proto | 0.8 | 78.7 | 76.7 | 78.6 | 77.8 |
| dino_i112_a0.5_x4tv40 | refs | 0.8 | 77.6 | 76.6 | 76.8 | 76.4 |
| mnv3_i96_a0.5_x4tv40 | proto | 0.4 | 47.3 | 46.7 | 47.7 | 48.2 |
| mnv3_i96_a0.5_x4tv40 | refs | 0.4 | 44.7 | 44.5 | 40.6 | 42.2 |
| resnet_i64_a0.5_x4tv40 | proto | 0.8 | 67.9 | 65.4 | 67.2 | 66.8 |
| resnet_i64_a0.5_x4tv40 | refs | 1.5 | 68.3 | 62.5 | 67.7 | 64.7 |

Reading: on validation, tau moves spend-weighted accuracy by +0.9 points for the best model (78.2% at tau = 0 -> 79.1% at tau* = 0.8, learned) while plain accuracy loses 0.1 point; on the test set
tau* = 0.8 lowers plain top-1 (78.7 -> 76.7) and spend-weighted top-1 (78.6 -> 77.8). The prior does not transfer; for the final models it does not help. It helps the weak synth-only
models on the spend-weighted measure (e.g. dino synth-only reference: 41.9 -> 44.0), where the classifier is uncertain and a prior has something to break ties with.

### Best and worst brands (best model, 128 px, clean, per-brand test crops)

The mapping from per_brand indices to brand names is recoverable: `Labels.brands` in `ml/cls_common.py` is the sorted set of library brand names, which equals
the sorted brand column of `ml/brand_spend.tsv` (133 rows asserted equal in length). Brand counts are small (5-36 crops per brand, 61 brands with test crops), so single-brand percentages are noisy.


#### proto prototypes: 61 brands with test crops; worst 15

| brand | n | correct | brand@1 % | annual spend $B |
|---|---|---|---|---|
| johnnie-walker | 10 | 0 | 0 | 1.07 |
| netflix | 8 | 0 | 0 | 3.30 |
| deutsche-telekom | 5 | 0 | 0 | 1.53 |
| lvmh | 5 | 0 | 0 | 2.60 |
| comcast | 8 | 1 | 12 | 2.23 |
| fios | 18 | 6 | 33 | 1.90 |
| jpmorgan-chase | 8 | 3 | 38 | 1.83 |
| unilever | 18 | 7 | 39 | 3.07 |
| wechat | 10 | 4 | 40 | 1.07 |
| samsung | 18 | 8 | 44 | 5.00 |
| telekom | 18 | 8 | 44 | 1.53 |
| playstation | 26 | 12 | 46 | 0.97 |
| nestle | 18 | 10 | 56 | 2.33 |
| sony | 30 | 17 | 57 | 0.97 |
| aliexpress | 7 | 4 | 57 | 7.55 |

31 brands at 100%; those with n >= 18:

| brand | n | correct | brand@1 % | annual spend $B |
|---|---|---|---|---|
| espn | 28 | 28 | 100 | 1.62 |
| tide | 20 | 20 | 100 | 3.38 |


Top-12 spend brands among those tested (proto):

| brand | n | correct | brand@1 % | annual spend $B |
|---|---|---|---|---|
| pinduoduo | 10 | 10 | 100 | 8.15 |
| aliexpress | 7 | 4 | 57 | 7.55 |
| taobao | 10 | 10 | 100 | 7.55 |
| l-oreal | 10 | 10 | 100 | 5.33 |
| progressive | 8 | 7 | 88 | 5.10 |
| samsung | 18 | 8 | 44 | 5.00 |
| tide | 20 | 20 | 100 | 3.38 |
| pampers | 8 | 8 | 100 | 3.38 |
| netflix | 8 | 0 | 0 | 3.30 |
| unilever | 18 | 7 | 39 | 3.07 |
| ab-inbev | 10 | 10 | 100 | 3.00 |
| mcdonald-s | 10 | 10 | 100 | 2.80 |


Brands below 50%: 12 of 61 (share of test crops 19.1%)


#### refs prototypes: 61 brands with test crops; worst 15

| brand | n | correct | brand@1 % | annual spend $B |
|---|---|---|---|---|
| fios | 18 | 0 | 0 | 1.90 |
| telekom | 18 | 0 | 0 | 1.53 |
| johnnie-walker | 10 | 0 | 0 | 1.07 |
| netflix | 8 | 0 | 0 | 3.30 |
| verizon | 8 | 0 | 0 | 1.90 |
| lvmh | 5 | 0 | 0 | 2.60 |
| xfinity | 8 | 1 | 12 | 2.23 |
| unilever | 18 | 4 | 22 | 3.07 |
| j-p-morgan | 16 | 4 | 25 | 1.83 |
| adidas | 18 | 7 | 39 | 1.75 |
| playstation | 26 | 14 | 54 | 0.97 |
| nestle | 18 | 10 | 56 | 2.33 |
| samsung | 18 | 10 | 56 | 5.00 |
| aliexpress | 7 | 4 | 57 | 7.55 |
| wechat | 10 | 6 | 60 | 1.07 |

35 brands at 100%; those with n >= 18:

| brand | n | correct | brand@1 % | annual spend $B |
|---|---|---|---|---|
| henkel | 36 | 36 | 100 | 0.70 |
| espn | 28 | 28 | 100 | 1.62 |
| peugeot | 28 | 28 | 100 | 0.90 |
| audi | 20 | 20 | 100 | 1.83 |
| tide | 20 | 20 | 100 | 3.38 |


Top-12 spend brands among those tested (refs):

| brand | n | correct | brand@1 % | annual spend $B |
|---|---|---|---|---|
| pinduoduo | 10 | 10 | 100 | 8.15 |
| aliexpress | 7 | 4 | 57 | 7.55 |
| taobao | 10 | 10 | 100 | 7.55 |
| l-oreal | 10 | 10 | 100 | 5.33 |
| progressive | 8 | 8 | 100 | 5.10 |
| samsung | 18 | 10 | 56 | 5.00 |
| tide | 20 | 20 | 100 | 3.38 |
| pampers | 8 | 8 | 100 | 3.38 |
| netflix | 8 | 0 | 0 | 3.30 |
| unilever | 18 | 4 | 22 | 3.07 |
| ab-inbev | 10 | 10 | 100 | 3.00 |
| mcdonald-s | 10 | 10 | 100 | 2.80 |


Brands below 50%: 10 of 61 (share of test crops 16.0%)


Reading: accuracy is bimodal: 31 (learned) / 35 (reference) of 61 tested brands are at 100%, and 12 / 10 brands below 50% account for 19.1% / 16.0% of crops. The worst brands are typically members of
brand families with near-identical logos in the library (fios/verizon, telekom/deutsche-telekom, comcast/xfinity, j-p-morgan/jpmorgan-chase, sony/playstation), plus johnnie-walker, netflix, lvmh and unilever. That the confusion is
between sibling brand labels is an inference from the names, not verified against the confusion matrix (which was not saved). There is no clear correlation between spend and accuracy: several of the highest-spend brands are perfect
(pinduoduo, taobao, l-oreal, tide, pampers, ab-inbev, mcdonald-s), while samsung (5.00 B, 44% / 56%), netflix (3.30 B, 0%), unilever (3.07 B) and aliexpress (7.55 B, 57%) are weak.

## 7. Verdict, limits and next steps

### Verdict against the proposed bar

| part | bar | result (best model, `dino_i112_a0.5_x4tv40`) | verdict |
|---|---|---|---|
| brand top-1 on crops >= 80 px | >= 90% | 86.9% reference prototypes (n = 267), 81.6% learned prototypes; 83.5-79.0% on jittered boxes | **FAIL** (3.1 points short with reference prototypes; 8.4 with learned). The 267-crop 95% interval at 86.9% is about +-4 points, so 90% is just outside it. |
| look-alikes given a brand at keep-97% threshold | <= 5% | 2.7% learned, 7.1% reference (>= 80 px; n = 481 look-alikes) | **PASS** with learned, **FAIL** with reference prototypes |
| both together, one inference mode | | learned: 81.6% / 2.7%; reference: 86.9% / 7.1% | **FAIL**: no mode meets both |

For comparison: the current keypoint pipeline gets 18.9% brand-correct recall on eval2_fg end to end. That is detection plus identification and is not directly comparable with classifying given boxes
(here eval2_fg crops: 83.0% learned / 86.4% reference all sizes). The classifier is clearly strong enough to be interesting, but the bar as set is not met. Overall: NO-GO as measured, but within reach (see below).

### What limits accuracy

1. **Training coverage.** Accuracy went 36.5% -> 73.0% -> 78.7% by adding rendered views of every variant and then 4x synthetic crops: the model was data-starved, not capacity- or resolution-limited. Final training
   loss (0.24 for dino) is still above the synth-only runs' 0.056, so it is not overfitting as in round 1, but val brand top-1 (77.5%) tracks the test result, i.e. the generalisation gap is small and the remaining error is about confusable classes and domain differences.
2. **Near-duplicate brands/variants.** Variant top-1 is 59.5% vs 78.7% brand; the worst brands are sibling labels with near-identical marks. Part of the "error" is label ambiguity that a user may accept (or that company-level labels would remove).
3. **Model size.** Pretrained DINOv2 ViT-S (22 M params) is 11 (ResNet) to 31 (MobileNet) points above the small CNNs at the same data; the 1 M-parameter MobileNetV3-Small cannot fit the 765-way task in 30 epochs (loss 1.30).
4. **Procedural backgrounds / cloth.** eval2_proc 70.5% and cloth 75.7% (all sizes) are the weakest subsets; box jitter/partial boxes cost 3-5 points.
5. **Small visible size is not the problem** (flat from 128 to 48 px crop size; < 40 px visible logos still reach 75.3%), but below 32 px accuracy falls steeply.

### Suggested next steps

* Add more training data first: more rendered views per variant (40 -> 100+) and more synthetic clips (the 4x step gave +5.7 points with learned prototypes on top of tv40); train longer than 30 epochs (loss was still falling).
  Use `cls_train_proc` / curved / cloth-heavy synth for the weak surfaces and procedural backgrounds. Re-run the alpha comparison and tau only on the final setup.
* Evaluate brand/company-level labels or a design-level target with hierarchical decoding (design@1 75.5%) in case sibling-brand confusion is acceptable.
* Test the claimed benefit of reference prototypes properly: hold out brands (not just variants) from training and compare learned vs reference prototypes on them. This experiment cannot say anything about new brands, since every test variant is in the library and in the rendered training views.
* Calibrate the reject threshold on the val set and check it on the test set (here it was chosen on the test positives); prefer learned prototypes for rejection and reference prototypes (or an ensemble) for identity if both are needed.
* Stage-1 interplay: the results used ground-truth boxes with +-15% jitter and 60-85% partial boxes. Next, run the real stage-1 segmenter and measure end-to-end brand recall on eval2_fg (the 18.9% baseline), including missed segments and merged logos.
* WGSL port: DINOv2 ViT-S at 112 px is 2.87 GFLOPs per crop (reported by FlopCounterMode; 22 M weights; attention + layernorm + GELU need new kernels) so a few hundred crops per frame would be heavy;
  the useful operating point is 48-64 px crops (flat accuracy 78.1-78.4% vs 78.7% at 128 px). The CNN alternative is easier to port (convs only), cheap (resnet-64: 1.1 GFLOPs, 2.8 M params; mnv3-96: 0.02 GFLOPs, 1 M params) but at 67.9% (resnet) and 47.3% (mnv3) needs more data/epochs to catch up;
  a distilled student from the dino teacher would be the natural next experiment. At the same data mnv3-96 is 20.6 points behind the ResNet-64 (47.3% vs 67.9%) despite the larger input, so network capacity matters more than input size.
* Missing from this experiment: confusion matrices (not saved), multiple seeds, int8/fp16 inference timings, the stage-1 segmenter, and speed benchmarks (the criterion benchmarks are the place for these; nothing here is a timing).

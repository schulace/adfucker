# Stage-2 distillation round (2026-11-17)

Goal: more training data, and a small CNN classifier taking 48x48 crops, distilled from the
DINOv2 teacher, exported for the Burn port.

## Verdict

Go/no-go bar: on >= 80 px crops, brand top-1 >= 90% and <= 5% of look-alikes given a brand at
the threshold that keeps 97% of true brand crops.

| Model | Brand top-1, >= 80 px | Look-alikes given a brand | Bar |
|---|---|---|---|
| Best student (r2t_plain_emb4, 1.58 M params) | 79.5% | 8.4% | fails both |
| New teacher (dino_r2, 22.2 M params) | 87.5% | 3.0% | fails accuracy, passes rejection |

The Burn export of the best student is done (see the last section).

## Incidents and changes during the round

- CPU rules changed three times during the round: a shared lock, then 3 pinned CPUs, then no
  rationing. Pinning is now off by default; `BM_CPUS` / `BM_THREADS` (`scripts/_cpus.sh`,
  `ml/winlimit.py`) turn it back on.
- Windows crashed twice (09:11, 12:37), both times while flushing a 6.2 GB writable memmap on
  the Windows cache disk. Packs and rendered view sets are now written sequentially with plain
  writes and an fsync every 256 MB (`ml/npy_writer.py`, used by `cls_pack.py` and
  `cls_refs.py`). r1 (6.2 GB) and r2 (15.1 GB) were then written without incident, and spot
  checks match their sources. After the crashes, 8 damaged synth clips and 1 unfinished test
  clip were found and regenerated.
- One synth process was OOM-killed in WSL while other agents' jobs held ~9 GB. It was resumed
  after removing its half-written clip.
- `onnx`, `onnxruntime` and `safetensors` were installed in the Windows ML venv for the export.
- The student runs, the teacher retrain and the `s_wide` capacity check were chosen during the
  round. `s_wide` is a new architecture in `ml/cls_common.py`.

## Data

- **New held-out test set `cls_test_fg`:** 800 clips on held-out footage (clips 0-19;
  training uses 20-47).
  - 5,880 clean brand crops covering all 133 brands (min 8 per brand, median 40), 2,037 of them
    >= 80 px.
  - 5,979 look-alikes, 5,978 footage crops, 3,062 unknown-branding crops.
  - The old test sets had 795 clean brand crops from 61 brands.
- **New training data:** `cls_train_fg_d` (1,200 clips), `cls_train_proc_b` (300 clips), and
  160 rendered views per variant (was 40).
- **Packs:** r1 = the previous round's data (125,992 crops); r2 = all six synth sets plus the
  160 views (308,187 crops, 15.1 GB, all 765 variants present in synth clips).
- **Validation set** is only 289 clean brand crops, so its numbers are noisy.

## Results

New test set, clean boxes, 48 px crops, brand top-1 (%). Look-alike false alarms at keep-97%,
>= 80 px.

| Run | Learned prototypes | Rendered-view prototypes | >= 80 px (learned) | Look-alike false alarms |
|---|---|---|---|---|
| r1_plain_kd | 67.1 | 68.4 | 72.6 | 14.4 |
| r1_plain_ctrl (no teacher) | 63.6 | 66.7 | 68.6 | 18.9 |
| r1_ds_kd | 63.0 | 65.5 | 68.9 | 17.2 |
| r1_plain_kd_e60 (60 epochs) | 66.0 | 67.6 | 71.0 | 13.6 |
| r2_plain_kd | 74.6 | 75.1 | 79.1 | 8.5 |
| r2_plain_ctrl (no teacher) | 73.1 | 74.1 | 77.0 | 11.2 |
| r2_ds_kd | 74.0 | 74.6 | 78.3 | 10.0 |
| r2t_plain_kd | 74.7 | 75.8 | 78.9 | 8.5 |
| **r2t_plain_emb4 (best)** | **75.5** | **76.4** | **79.5** | **8.4** |
| r2t_ds_emb4 | 74.3 | 75.2 | 77.9 | 9.1 |
| r2t_wide_emb4 (s_wide, 1.8x size) | 75.7 | 77.1 | 79.9 | 7.1 |
| Old teacher (dino_i112_a0.5_x4tv40) | 78.4 | 79.8 | 83.8 | 4.8 |
| New teacher dino_r2 (20 epochs on r2) | 83.8 | 83.8 | 87.5 | 3.0 |

Run names: r1_ / r2_ = trained on that pack with the old teacher; r2t_ = r2 pack with the new
teacher; kd = distillation weights 1/1; emb4 = embedding weight 4; ctrl = no teacher. All 30
epochs except where noted.

| Model | Params | GFLOPs per crop |
|---|---|---|
| s_plain | 1.58 M | 0.263 |
| s_ds | 0.85 M | 0.134 |
| s_wide | 2.80 M | 0.471 |
| DINO teacher | 22.2 M | 2.87 |

## Findings

- **Data helped most:** r1 -> r2 added 7.5 points for the plain student.
- **Distillation helps a little:** +1.5 points over the no-teacher control on r2 (+3.5 on
  r1), and fewer look-alike false alarms (8.5% vs 11.2%).
- **Embedding weight 4:** +0.8 points.
- **Did not help:** a 5.4-point better teacher (+0.1); 60 instead of 20 epochs on r1 (-1.1,
  overfits); a 1.8x larger student (+0.2, within noise).
- **What limits the student is open:** not capacity, not teacher quality, not resolution (the
  teacher gets 83.8% on the same 48 px crops). Untested candidates: the training mix (half the
  student's views are degraded to 32/24/16 px), distilling only the final embedding, training
  from scratch.
- **Crop size:** students are flat from 128 down to 32 px and lose ~4.5 points at 16 px (71.0%
  vs the teacher's 76.3%).
- **Box sensitivity (>= 80 px):** jittered boxes cost the student 2.7 points and partial boxes
  8.0; the teacher loses 1.1 and 2.5.
- **Prototype mode:** rendered-view prototypes give ~1 point better identity but twice the
  look-alike and three times the footage false alarms (AUROC 0.967 vs 0.986). Use learned
  prototypes for rejection.
- **Sibling labels:** ~20% of errors are brands that share a company or a mark
  (telekom / deutsche-telekom / t-mobile, schwarzkopf -> henkel for 87% of schwarzkopf crops,
  adidas / three-stripes, comcast / xfinity, fios / verizon, the two JPMorgan labels). Counting
  those as correct adds ~4.4 points (student ~79.9%). mcdonald-s -> netflix (17%) is a real
  colour-driven error.
- **Brand spread:** 15 brands are below 50% (8.8% of crops). Top-spend brands: amazon 98%,
  taobao 99%, alibaba-cloud 57%, garnier 40%.
- **Spend weighting:** spend-weighted accuracy is ~1 point above unweighted for every model;
  the spend prior tau doesn't help.

## Suggested next steps

- Feature-level distillation; an ImageNet-pretrained student.
- Ablate the degradation mix; a larger validation set.
- Group sibling labels (runtime classification level / custom groups).
- More partial and jittered-box training.
- Speed of s_plain vs s_ds in the Burn port (s_ds is 1.2 points worse at half the FLOPs).

## Burn export

`scripts/cls_distill.sh export --ckpt r2t_plain_emb4 --teacher dino_r2` ->
`/mnt/c/Users/schulace/brandmask-ml/cls_cache/export/r2t_plain_emb4/`:

- **`student.onnx`:** opset 17, dynamic batch. Input `image` float32 [N,3,48,48] (RGB NCHW,
  u8/255 of the area-downscaled 48 px crop). The graph does the ImageNet normalisation and the
  L2 normalisation; output `embedding` [N,128]; BatchNorm folded. Ops: Add, Clip, Constant,
  Conv, Div, Flatten, Gemm, GlobalAveragePool, Mul, ReduceSum, Relu, Sqrt, Sub (all on
  burn-onnx's supported list; the exporter checks this).
- **`student.safetensors` + `student_arch.json`:** raw fp32 weights, BatchNorm unfolded
  (eps 1e-5), layer list by tensor name.
- **`head.safetensors` + `head.json`:** prototypes [777,128] (765 variants, 4 unknown, 8
  not-branding), variant -> design and variant -> brand tables, scale 16, label names, logit
  construction, test metrics, reject threshold 0.0596 (keeps 97% of true brand crops).
- **`reference.safetensors` + `reference.json`:** 16 fixed inputs (a hash pattern, 12 brand
  crops, 3 not-branding crops) with fp32 CPU outputs (embedding, logits, brand probabilities):
  all 3 not-branding rejected, 9 of 12 brands right.
- **`teacher.safetensors` + `teacher.json`:** DINO weights only (22.25 M), not for porting.

Checks: an interpreter of the architecture JSON and the ONNX wrapper both match PyTorch to
3e-8; onnxruntime matches to 1.6e-6 relative. Watch in burn-onnx: the L2 step uses Clip with
only a minimum (swap for Max if needed); opset-17 ReduceSum takes its axes as a constant input.

## Files

- `ml/cls_export_burn.py`, `ml/npy_writer.py`, `ml/winlimit.py`, `ml/cls_distill_report.py`,
  `ml/cls_data_stats.py`; `scripts/_cpus.sh`, `scripts/cls_round2_data.sh`,
  `scripts/cls_distill.sh` (now with `export`), `scripts/_tmux.sh`.
- Checkpoints: `/mnt/c/Users/schulace/brandmask-ml/cls_cache/ckpt/`; eval results:
  `/mnt/c/Users/schulace/brandmask-ml/cls_cache/results2/`.
- Tables: `python3 ml/cls_distill_report.py SECTION --results <results2> --stats
  <results2>/data_stats.json --models ...` (SECTION: data, coverage, main, old, cliff,
  breakdown, reject, spend, perbrand, confusion, cost, training).
- Logs: `logs/cls-student.log`, `logs/cls-teacher.log`, `logs/cls-eval.log`.

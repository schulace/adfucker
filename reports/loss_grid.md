# Segmenter loss grid (2026-11-22)

Goal: maximise logos found per classifier call. Proposals are ranked by peak probability and
the top $K$ per frame are kept. Each proposal should hold **one** logo, because the stage-2
classifier was trained on single-logo crops. Pixel precision only matters as compute.

Setup: s1 from scratch, 15 epochs × 200 steps, batch 16, train `real_train_abl` (1,119 ads),
val `real_val_abl` (147 ads, 1,288 instances), 2 seeds per cell. Script: `scripts/loss_grid.sh`.
Scoring: `ml/eval_budget.py` at thresholds 0.01–0.5 and budgets $K \in \{1,2,4,8,16,\infty\}$:

- recall
- solo recall: the logo's segment is kept and holds no other logo
- merged-segment share
- segment area

## Terms

- **Size weight**, on logo pixels of instance $k$ with area $A_k$:
  $w_i=\min\!\big(8,\max(1,(6400/A_k)^{p})\big)$. A logo's total weight is $\propto A_k^{1-p}$
  until the cap.
- **L1**, BCE with `pos_weight` 2.
- **L4**, BCE plus global Tversky with $\alpha=0.3$ (FP) and $\beta=0.7$ (FN), where TP/FN are size weighted:
  $1-\frac{TP}{TP+\alpha FP+\beta FN}$.
- **L5**, focal BCE: the BCE of each pixel times $|y-\hat p|^{2}$.
- **L6**, BCE plus per-logo focal Tversky:
  $\frac1{|K|}\sum_k\big(1-TI_k\big)^{0.75}$, $TI_k=\frac{TP_k}{TP_k+\alpha FP_k+\beta FN_k}$.
  - $FP_k$ is the predicted mass on the background of logo $k$'s cell: pixels nearer to $k$ than
    to any other logo, within $0.5\sqrt{A_k}+4$ px.
  - Every logo counts once. Size weights apply to the BCE part only.
- **sep** is the U-Net separation weight, applied to background pixels:
  $1+w_0\,e^{-(d_1+d_2)^2/2\sigma^2}$ with $w_0=10$ and $\sigma=5$ px at 640×360. Here $d_1$ and $d_2$
  are the distances to the nearest and second-nearest logo.
  - Ignored gap pixels between two logos become background when $d_1\ge1.4$ and the weight is $\ge2$.
  - In val, 30% of frames have 2+ logos. In 34% of those, the nearest pair is within 10 px.

## Cells (audit: 36 candidates → 10 kept)

Sonnet audit of every loss × $p \in \{0.5, 0.75, 1\}$ × sep combination. Cells were dropped where
two terms push the same quantity twice or pull against each other, or where the rationale is weak.

| cell | reads against | why kept |
|---|---|---|
| L1 p=0.5 | — | anchor: calibrated ranking, size prior only |
| L1 p=0.75, L1 p=1 | L1 p=0.5 | exponent sweep with the loss fixed |
| L4 p=0.5 | L1 p=0.5 | does global Tversky help once size weights exist (seed 1 = `abl_size6400`) |
| L4 p=1 | L4 p=0.5 | does the $p$ trend hold under Tversky |
| L5 p=0.5 | L1 p=0.5 | hard-pixel mining vs the size prior alone |
| L6 p=0.5 | L4 p=0.5 | per-logo vs batch-global Tversky |
| L6 p=0 | L6 p=0.5 | whether per-logo averaging replaces size weights |
| L1 p=0.5 sep | L1 p=0.5 | separation, single change |
| L6 p=0.5 sep | L6 p=0.5 | separation where the loss also has a local FP term |

The following were dropped:

- **pos_weight 6:** stacks up to 48× on small positives, which double-counts size weights. Its effect
  is mostly a cut-off shift, and the runtime threshold already provides that.
- **BCE + 0.25·Tversky:** redundant, since the Tversky weight showed no effect between 0.5 and 2.
- **L4 + sep:** opposed. $\alpha=0.3$ discounts FP on the same gap pixels that sep up-weights.
- **L5 at higher $p$:** double-counts the emphasis on small and hard pixels.
- **L6 at higher $p$:** per-logo averaging already equalises logos.
- **L4 p=0.75:** interpolation.
- **$p=0$ for L1, L4 and L5:** $0\to0.5$ was a clear win earlier.

## Results

Score: solo@4 / solo@8 = share of val logos alone in one of the top-4 / top-8 segments of their frame
(best threshold per run), `ml/eval_budget.py`, 147 val ads, 1,288 logos.

### Loss grid (seed 2 trimmed to the L6 cells + the best rival after seed 1)

| cell | solo@4 | solo@8 | seeds |
|---|---|---|---|
| L6_p0.5 | 54.0% | 63.2% | 2 |
| L6_p0.5_sep | 53.6% | 63.3% | 2 |
| L6_p0 | 53.2% | 62.6% | 2 |
| L4_p1 | 48.9% | 54.5% | 2 |
| L1_p1 | 48.3% | 53.0% | 1 |
| L1_p0.5 | 47.0% | 50.6% | 1 |
| L4_p0.5 | 46.6% | 51.1% | 1 |
| L1_p0.75 | 46.6% | 50.9% | 1 |
| L5_p0.5 | 46.3% | 50.5% | 1 |
| L1_p0.5_sep | 45.4% | 49.3% | 1 |

- **Per-logo focal Tversky (L6) wins.** It leads by about 5 points at K=4 and 8–10 at K=8. The seed gap
  on solo@4 is ≤ 1 point for every reseeded cell. A paired bootstrap over val ads (seed 1) excludes zero:
  K=4 +5.1 [+2.2, +8.2], K=8 +9.4 [+6.4, +12.7].
- **The L6 variants tie.** p = 0, p = 0.5 and p = 0.5 + sep are within one seed gap of each other. Once
  logos are averaged per instance, size weights and separation weights add nothing to solo recall. Size
  weights add only plain recall (logos found inside shared or low-ranked segments).
- **Everything else sits in one 3-point band:** BCE, global Tversky, focal BCE, the p sweep, and sep on BCE.
- The selection rule (top mean solo@4) picked L6 p = 0.5 for the augmentation runs.
- L6 uses exponent 0.75 on $(1-TI_k)$. That pushes harder on nearly-segmented logos; exponents 1 and 2
  were not tested (user's call).

### Augmentations on L6 p=0.5 (15 epochs, 2 seeds each)

| augmentation | solo@4 (s1 / s2) | mean | Δ vs base | solo@8 mean | small <80 px | recall | merged |
|---|---|---|---|---|---|---|---|
| baseline (L6 p0.5) | 53.6% / 54.4% | 54.0% | +0.0% | 63.2% (+0.0%) | 36.4% | 71.0% | 2.2% |
| occlusion | 53.4% / 53.3% | 53.3% | -0.7% | 63.4% (+0.2%) | 37.0% | 65.1% | 1.7% |
| perspective | 53.6% / 53.3% | 53.5% | -0.5% | 63.2% (-0.1%) | 35.3% | 73.2% | 2.6% |
| occ + persp | 53.3% / 52.9% | 53.1% | -0.9% | 63.1% (-0.2%) | 35.5% | 72.0% | 2.6% |
| cp adjacent | 51.8% / 54.0% | 52.9% | -1.1% | 60.8% (-2.4%) | 39.0% | 73.8% | 2.9% |
| cp random | 49.8% / 51.6% | 50.7% | -3.3% | 60.9% (-2.3%) | 33.8% | 65.5% | 2.1% |
| cp adjacent shrunk | 47.0% / 49.3% | 48.1% | -5.9% | 58.5% (-4.8%) | 35.8% | 67.8% | 2.7% |
| all three | 50.2% / 51.6% | 50.9% | -3.1% | 59.8% (-3.4%) | 37.6% | 68.5% | 2.4% |

- **Occlusion and perspective are free:** within about 1 point of seed noise on solo recall.
  - occlusion gives the fewest merged segments
  - perspective gives the highest plain recall

  Both should help on real footage the val set barely covers (occluded logos, off-angle signage), so the
  recommendation is to keep them.
- **Copy-paste hurts in every variant**, by 1–6 points. Adjacent placement is least bad and has the best
  small-logo solo recall (39 %). Random placement and shrunk pastes cost the most. Likely causes: hard
  paste seams teaching a "pasted edge" cue; resampled shrunk logos not looking like real small logos;
  15 epochs being too short for harder training data.
- **All three combined** = −3.1, about the copy-paste cost.

## Checkpoints

The ablation, grid and augmentation checkpoints (and the older `s1_real*` data-scaling models) were
removed from the working tree on 2026-11-22. They are still in git history under the tag
`models-2026-11-22`. To restore one:

```bash
git checkout models-2026-11-22 -- data/real_ads/models/grid_L6_p0.5_s1.pt
```

The current segmenter is `data/real_ads/models/seg_l6_aug.pt` (`scripts/final_seg.sh`).

## Final segmenter (`seg_l6_aug.pt`, `scripts/final_seg.sh`)

The configuration:
- L6 loss
- copy-paste (adjacent placement), occlusion and perspective, each with probability 0.5
- **30 epochs × 500 steps** (5× the grid), 1 seed; the best epoch was 28

| | solo@4 | solo@8 | solo@4, logos <80 px | recall @4 | multi-logo segments @4 |
|---|---|---|---|---|---|
| L6, no augmentation, 15×200 (2 seeds) | 54.0 % | 63.2 % | 36.4 % | 71.0 % | 2.2 % |
| L6 + all three augmentations, 15×200 (2 seeds) | 50.9 % | 59.8 % | 37.6 % | 68.5 % | 2.4 % |
| **final: L6 + all three, 30×500** | **56.8 %** | **66.0 %** | **46.8 %** | 69.8 % | 2.0 % |

- **Longer training reverses the 15-epoch augmentation penalty.** The final model gains +2.8 on solo@4 and
  solo@8 over the un-augmented baseline, and **+10 points on small logos**.
- **The comparison is confounded.** The baseline was trained for only 15×200 steps. Separating "longer
  training" from "augmentation" would take a long run of the un-augmented L6, not done.
- **Operating point:** at K = 4 the best threshold is 0.2, with 3.8 segments/frame and 2,847 px mean
  segment area.

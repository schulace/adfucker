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

(filled in when the grid finishes)

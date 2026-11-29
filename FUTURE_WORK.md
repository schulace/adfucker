# Future work

Ideas set aside for later. Each one says where it applies and what was already measured.

## 1. Optical-flow tracking in run2: two runtime-switchable modes

**When:** integrating the flow study (`crates/gpu/src/flow.rs`, `crates/track`, merged in 1a4c32e) into
the full pipeline (`crates/cli` run2: `carry_frames`, `mask_hold`, `reclassify_every`).

**Idea**
- **Keep it marked.** Once a region is classified as branding, track it with optical flow until it
  leaves the frame. Blur, occlusion or a bad angle on later frames should not un-mask it. This
  replaces the periodic `--reclassify-every 15` veto, because a logo that drops out for a few frames
  is worse than an occasional over-mask.
- **Two codepaths:**
  - **region flow**
  - **region flow + carried points (+ prior)**

  Both stay as separate, runnable paths that can be switched at runtime to hit a framerate target.
  Edge-only flow was dropped.

**Measured** (`reports/flow_tracking.md`, M2):

| method | IoU @ 30 frames | time @ 4 logos |
|---|---|---|
| block matching | 0.462 | — |
| region | 0.768 | 1.3–1.5 ms |
| region + carried + prior | 0.835 | 1.7–2.2 ms |
| edges | 0.764 | — |

Scenes with 16 or more moving logos are expected to be rare.

## 2. fp16 storage, fp32 compute in the inference kernels

**When:** optimising the Rust/CubeCL inference path for speed. It is currently fp32 throughout.

**Idea**
- **Storage:** keep activations (and weights) in GPU memory as **f16**.
- **Compute:** each kernel loads f16, converts to f32 **in registers**, does all its math in f32, and
  converts back to f16 only when it writes its output.
- **Why it helps:** the segmenter is memory-bound (thin layers at full resolution), so halving the bytes
  moved per layer is the main win. Keeping the math in f32 keeps accuracy and compatibility.
- **Don't expand into GPU memory.** Expanding f16 into f32 *buffers* in GPU memory would bring the
  DRAM traffic back.
- **Host transfers are already compact:** frames go up as u8, and the mask can come back as u8.

**Compatibility**
- **WGSL:** `pack2x16float` / `unpack2x16float` are core built-ins. They store two halves per `u32` and
  need no `shader-f16` feature, so they work on every wgpu backend, including drivers that don't
  expose f16.
- **Pascal-era NVIDIA (GTX 10xx):** f16 load and convert run at full speed; only f16 *arithmetic* is
  slow there. This scheme avoids that case.
- **bf16 alternative:** the top 16 bits of an f32. Decoding is `bits << 16` and encoding is a round plus
  shift, so it works anywhere with u32 ops. It keeps the full f32 range but has less precision
  (8 mantissa bits against fp16's 11).

**Conversion details** (if hand-written instead of using the built-ins)
- **f32 → f16:**
  - re-bias the exponent (127 → 15)
  - overflow (> 65504) becomes ∞
  - small values become subnormals or 0
  - round the mantissa to nearest-even, since truncation biases toward zero
- **f16 → f32:** exact, but still needs the exponent re-bias and subnormal normalisation.

**Measured** (2026-11-22, L6 grid checkpoint, 954 val frames, fp16 autocast on MPS, which also does the
conv *math* in fp16 and is therefore stricter than storage-only):
- Probabilities differ by a mean of 3.6e-5 and a max of 0.023.
- 0.007 % of pixels flip at the 0.05 threshold.
- solo@4, solo@8 and recall are identical to fp32.

## 3. Where to learn rotation / an "up" vector

**When:** once the full pipeline (segmenter → classifier) can be trained and evaluated end to end, with
the classifier accessible again.

**Idea:** learn logo orientation somewhere in the pipeline so the classifier doesn't have to be
rotation-invariant on its own. Where it should live is an open question, to be settled by experiment:

- **(a) Classifier only.** Train it with rotation augmentation (e.g. ±20°). It costs nothing at
  inference, but the classifier spends capacity on rotation.
- **(b) Deskew from the mask.** Rotate each crop by its mask's long axis when that angle is small
  (< ~30°), and never flip. It can't produce an upside-down crop, but the angle is only known modulo
  180° (or 90° for squarish logos).
- **(b′) Deskew from a gradient-orientation histogram** (SIFT's orientation assignment, applied per
  segment instead of per keypoint). Take the magnitude-weighted circular mean of $e^{i4\varphi}$ over
  the segment's image gradients, with a Gaussian centre window. That gives the skew modulo 90°,
  ignoring polarity, and its peak strength is a confidence score.
  - **Measured** (2026-11-22, 1,280 val logo crops rotated by a random ±40°):
    - overall: median error 0.8°, 95 % within 5°
    - logos under 40 px: 3.1° median, 69 % within 5°
    - most confident half: 100 % within 5°
  - **Caveat:** it can't tell 0° from 90° or 180°. Rotate by the residual only (|θ| ≤ 45°), and for
    ambiguous or low-scoring segments send 2–4 rotated hypotheses to the classifier, the way SIFT keeps
    extra keypoints for secondary peaks.
  - **Cost:** essentially free: one fused Sobel-and-histogram kernel over segment pixels only (see §3a), and it needs no labels. It beats (b), because
    masks are often boxes while gradients see the logo itself.
- **(c) Segmenter predicts "up".** Extra output channels per pixel, (cos θ, sin θ), pooled per segment.
  The crop is rotated so "up" points up before classification. This needs orientation labels, which the
  current masks don't have. Risk: a wrong "up" (e.g. off by 180°) hands the classifier a crop it never
  saw. Mitigations:
  - fall back to (b) when the predicted angle has low confidence
  - classify at both θ and θ+180°
- **(d) Learned alignment between the stages.** A spatial-transformer-style module on the crop, trained
  end to end against classifier loss. No orientation labels are needed.
- **(e) Test-time rotation.** Classify low-confidence crops at a few angles and keep the best. This costs
  extra classifier calls on doubtful segments only.

**Measured so far** (2026-11-22, `real_val_abl`, principal axis of 673 elongated logo masks):

| deviation from level | share of logos |
|---|---|
| within 5° | 72% |
| within 15° | 83% |
| beyond 15° | ~11% (some of it vertical text) |

Real-world rotation is mostly small, so an experiment should report rotated logos as a separate bucket.

**Experiment:** compare (a), (b), (c) and (d) on end-to-end metrics:
- solo recall × classifier accuracy per call
- accuracy bucketed by logo angle
- cost per frame

Include a synthetic-rotation stress set (val crops rotated 0–180°) so failures in the rare large-angle
cases are visible.

### 3a. Flow ↔ orientation feedback (ties §1 and §3 together)

**When:** integrating flow tracking (§1) together with the gradient-histogram deskew (option b′).

**Cost of orientation is already bounded.**
- **One fused kernel, over kept-segment pixels only.** Each thread takes one pixel inside a kept
  segment's bounding box (plus a 1 px border for the 3×3 window). It reads its neighbourhood, computes the
  3×3 Sobel $g_x, g_y$, the magnitude and $4\varphi$ in registers, and adds its vote into the segment's
  bins: a workgroup-local histogram, flushed to global memory with atomics.
  - No gradient image is ever written. This is the same pattern as the LK kernel's in-window gradients in
    `crates/gpu/src/flow.rs`.
  - No full-frame pass and no FFT; direct convolution is far cheaper for a 3×3 kernel.
  - Work is proportional to kept-segment area (≤ frame pixels, usually much less), not to segment count.
- Today no Sobel or gradient image exists on the run2 GPU path. `core::raster::sobel` is CPU-only and used
  by `crates/library`.
- Rotating a crop folds into the existing crop-and-resize step at no extra cost.

The only cost that grows linearly is classifier calls, which the budget K already caps. The feedback loop
below cuts the remaining per-frame work further.

**Flow → orientation (carry the angle).**
- Estimate a segment's skew θ once, when it is first classified.
- While it is tracked, update θ from the tracker's motion model: region flow already fits a
  homography/affine per segment, and its rotation component gives Δθ each frame.
- No histogram and no re-classification are needed for tracked segments. Steady-state orientation cost
  falls to zero for everything except newly found segments.
- The carried angle also settles the 90°/180° ambiguity. Once a logo's up is fixed at classification time
  (by the classifier's best rotation hypothesis), flow keeps it consistent, including through rotations
  past 45° that the mod-90° histogram alone would fold back.

**Orientation → flow (correct the drift).**
- Flow-integrated rotation drifts, and the homography guard in `crates/track` only rejects blow-ups.
- Occasionally (every N frames, or when the track's flow confidence drops) recompute the histogram skew on
  the tracked segment.
  - If it disagrees with the carried θ mod 90° beyond a tolerance, snap the carried angle to the histogram
    estimate (keeping the carried quadrant).
  - If the histogram's peak confidence is low (blur, occlusion), trust flow.
- This is the cheap version of "re-anchor the track". The histogram is an absolute, drift-free
  measurement of skew, and flow is a smooth relative one, so they correct each other the way a
  complementary filter fuses gyro and accelerometer.

**Experiment:** on tracked val shots with synthetic rotation:
- measure angle error over time for flow-only, histogram-only and the fused estimate
- measure how often the fused estimate keeps the correct quadrant through > 45° rotations
- cost per frame against the number of tracked segments

## 4. Mixture of experts: the expert selector also decides "not branding" vs "unknown branding"

**When:** after the cheap mixture-of-experts variants (decisions 7.6) have been measured. User, 2026-11-28: go down this road later; for now see what can be had cheaply.

**Idea**
- The router (the crop router, reports/moe_format.md) gets two more outputs beside the N experts: *unknown branding* and *not branding*.
- A region the router calls either one skips the experts: unknown branding is masked, not branding is left alone. Experts run only on crops the router thinks are a known brand; each keeps one reject output as a safety net.
- The router becomes a real branding classifier, so it grows: the 0.7 to 1.6 M sizes (r24, s32), which also routed best. That costs runtime, partly paid back because most kept regions are negatives and never reach an expert.

**Why**
- Unknown branding and background make up most real regions: held-out real crops are 2,638 known-brand logos, 2,517 unknown branding and 1,982 background.
- In the current design every expert must learn to reject them. To hold compute per N constant, each expert sees only 1/N of those crops per epoch (a floor of 2,048 per class).
- Measured at N = 2 with oracle routing: known-brand top-1 57.0 to 57.3% (+0.3), but background correctly rejected 90.4 to 83.1% (a cost of 7 points).
- The router sees every crop and can learn the common cases from all their data; the experts then spend all their capacity on brand identity.

**Measured first (the cheap check):** experts trained on all the shared negatives (`--neg-frac 1`) at N = 2 and 4, to tell whether the background drop comes from the subsampling (`data/runs/moe_sweep_routable_negall`).

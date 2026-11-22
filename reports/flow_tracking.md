# GPU optical flow for tracking masked branding between frames

Question: once a region has been classified as branding, can optical flow keep its mask on the
logo until it leaves the frame (instead of re-classifying every 15 frames, or carrying a missed
mask for at most 3 frames by block matching)? How much does it cost, and is flow over the whole
segment ("region") better than flow on its boundary only ("edges")?

Machine: Apple M2, 16 GB, Metal (CubeCL kernels compiled to MSL). Code: `crates/gpu/src/flow.rs`
(kernels), `crates/track` (points, fits, tracker, eval binaries, bench). Results:
`reports/flow_tracking_eval.md` (every table, all 14
method variants).

## Method

**Flow** (`GpuFlow`): pyramidal Lucas-Kanade on points, written as CubeCL kernels.
- Pyramid: the gray frame (run2 already makes a 640-wide gray copy for block matching) unpacked
  to f32. Each further level is a 5x5 binomial blur halved, down to 4 levels (coarsest side at
  least 24 px). About +0.1 ms on top of the gray downscale.
- LK: one 64-unit cube per point. The window pixels (9x9 by default, up to 15x15) are spread over
  the units, and the 2x2 normal equations are reduced in shared memory. It runs coarse to fine,
  with up to 8 Gauss-Newton iterations per level. Each window also fits a gain and an offset, so
  fades and exposure changes do not bias the flow. Each point returns its flow, its final
  residual, and the smallest eigenvalue of its structure tensor; the eigenvalue measures texture
  and is used to reject flat or straight-edge points.
- Unit tests: sub-pixel shifts on an 8-bit texture are accurate to about 0.1 px, whole-pixel
  shifts to under 0.01 px, and shifts of up to (18, -14) px at 640x360 are recovered. Gain and
  offset changes are handled, and flat windows are flagged.

**Mask motion** (`Tracker::step`, one GPU launch and one read-back per frame for all masks):
- *region*: a grid of about 256 points over the mask's inside (or 64).
- *edges*: 64 points evenly spaced along the mask outline (`in3` = 3 px inside the outline).
- The flows of points that pass the texture and residual checks are fitted robustly (adaptive
  RANSAC, then least squares on the inliers) with translation, affine or homography. A homography
  falls back to affine when it has fewer than 12 inliers. The fit is accumulated, and the mask
  polygon from the last classification is warped by the accumulated homography. The mask is
  never re-rasterised, so re-rasterising adds no drift.
- Optional temporal state, per track:
  - `+cv`: the last step's motion is used as a prior. Fits more than 2.5 px + 30% away from it
    are rejected unless an unconstrained fit has at least 60% inliers. Otherwise the step coasts
    on the prior and is flagged untrusted.
  - `+kp`: the inlier points are carried from step to step (KLT-style). The fit uses the carried
    points when at least 12 of them tracked, and new grid points join only as inliers. An
    occluder crossing the logo then has to outvote points that already agreed with the logo's
    motion, not fresh samples.
  - A guard rejects steps that blow the mask up: perspective w outside 0.67–1.5, or the area
    more than doubles or halves in one step.
- *block* (baseline): run2's carry-forward, i.e. `GpuBlockMatcher` on the mask's box at 640 wide,
  ±12 px, integer shift. It is flagged untrusted at MAD > 20.

**Accuracy without hand labels** (`flow_eval`):
- 40 hand-masked logos, one per video, from `data/real_ads` (640x360; shortest side ≥ 16 px).
- Each becomes 30-frame sequences with known motion. Frame t is the still warped by A_t, and the
  true mask is A_t applied to the hand polygon.
- Motions:
  - translate: 1.5–6 px/frame, plus 0.6 px of shake
  - rotate: 0.6–1.5°/frame
  - scale: 1–2.5 %/frame
  - perspective: plane tilt of 0.8–1.5°/frame, up to 45°
  - combined: all four, milder
- Degradations, applied to combined:
  - blur: σ 2.2 for 3 of every 8 frames
  - noise: σ 7
  - light: gain 1 → 0.65, offset +12
  - occlusion: a textured bar 40% of the logo's width sweeps across it during frames 5–25
  - all: blur, noise, light and occlusion together
- Contexts:
  - *Camera*: the whole frame moves.
  - *Object*: only the logo plus a margin moves over a static background in which the logo was
    blurred away, so the mask boundary separates two motions.
- Scores: IoU of the tracked and true masks after 1, 5, 15 and 30 frames (scored while ≥ 30% of
  the logo is in frame), mean vertex error, and per-point flow endpoint error.

Motion is in 640x360 pixels, the resolution run2 already tracks at. Multiply by 3 for 1080p and
by 4 for 1440p (the translate case is up to 24 px/frame at 1440p).

## Accuracy

Mean IoU over the 20 scenarios (10 motion/degradation types × 2 contexts, 40 logos each):

| method | 1 frame | 5 frames | 15 frames | 30 frames | held at 30 (IoU ≥ 0.5) |
|---|---|---|---|---|---|
| block_r12 (run2 carry) | 0.975 | 0.879 | 0.662 | 0.462 | 42% |
| region256, translation fit | 0.979 | 0.895 | 0.716 | 0.507 | 45% |
| region256, affine | 0.994 | 0.974 | 0.883 | 0.789 | 85% |
| region256, homography | 0.994 | 0.970 | 0.871 | 0.768 | 81% |
| edges64, affine | 0.994 | 0.974 | 0.874 | 0.787 | 85% |
| edges64, homography | 0.991 | 0.966 | 0.856 | 0.764 | 81% |
| edges64 (3 px inset), homography | 0.992 | 0.967 | 0.858 | 0.767 | 81% |
| **region256, homography +cv +kp** | 0.994 | 0.971 | **0.913** | **0.835** | **90%** |
| region64, homography +cv +kp | 0.993 | 0.969 | 0.906 | 0.826 | — |
| edges64, homography +cv +kp | 0.991 | 0.965 | 0.891 | 0.779 | 84% |

IoU after 30 frames by scenario, averaged over the Camera and Object contexts (the two contexts
differ by at most 0.01 on average):

| scenario | block | region trans | region affine | region homog | edges affine | edges homog | region homog +cv+kp | edges homog +cv+kp |
|---|---|---|---|---|---|---|---|---|
| translate | 0.89 | **1.00** | 0.98 | 0.97 | 0.99 | 0.97 | 0.95 | 0.94 |
| rotate | 0.47 | 0.57 | 0.93 | 0.93 | 0.92 | 0.92 | **0.94** | 0.92 |
| scale | 0.34 | 0.37 | 0.95 | 0.95 | 0.94 | 0.94 | **0.96** | 0.95 |
| perspective | 0.62 | 0.79 | 0.89 | 0.96 | 0.92 | 0.96 | **0.97** | **0.97** |
| combined | 0.49 | 0.49 | **0.93** | 0.92 | 0.92 | 0.91 | 0.90 | 0.88 |
| combined + blur | 0.46 | 0.49 | **0.83** | 0.70 | 0.79 | 0.76 | 0.80 | 0.76 |
| combined + noise | 0.48 | 0.49 | **0.92** | 0.88 | **0.92** | 0.88 | 0.89 | 0.83 |
| combined + light | 0.49 | 0.49 | 0.92 | 0.91 | **0.93** | 0.91 | 0.92 | 0.89 |
| combined + occlusion | 0.20 | 0.21 | 0.31 | 0.32 | 0.31 | 0.25 | **0.61** | 0.42 |
| combined + all | 0.17 | 0.18 | 0.22 | 0.14 | 0.22 | 0.14 | **0.41** | 0.22 |

The same at 15 frames: occlusion 0.50 for block, 0.67 for region homog, **0.85** for region
+cv+kp and 0.77 for edges +cv+kp. All degradations together: 0.49 / 0.50 / **0.67** / 0.62.

Per step, the median point endpoint error is 0.04–0.1 px on clean motion, about 0.2 px with
noise, and about 0.7–2 px with everything on (`flow_tracking_eval.md`, last table). After 30
frames, the mean polygon vertex error of region homography is 0.8 px under perspective, 1 px
under scale, 2 px on combined and about 3 px under rotation. Block matching's is 24–33 px on any
motion that is not a pure translation.

What this says:
1. **Block matching only works for short carries of a translating logo.** It cannot represent
   rotation, scale or perspective: after 5 frames it is 0.88 IoU against 0.97 for flow, and
   after 30 frames 0.46 against 0.77–0.84. It is fine for run2's present use (≤ 3 frames), not
   for "track until it leaves the frame".
2. **Region vs edges, on their own: a tie on clean motion; region is more robust.**
   - Clean motion: identical to within 0.01–0.02 IoU at every horizon.
   - Blur: edges lose more, because blur destroys the boundary's texture.
   - Occlusion: edges lose more, because the occluder's strong edges cross the boundary.
   - Object context: putting the edge points 3 px inside the outline changes nothing on
     average, and points exactly on the boundary are not worse. The background-vs-logo motion
     boundary is rejected well by RANSAC.
   - With temporal state, region gains much more: 0.835 against 0.779 at 30 frames, and on
     occlusion 0.61 against 0.42.
3. **The fitted model matters more than where the points are.**
   - Translation-only flow is as poor as block matching on anything but translation.
   - Affine is the best single-frame model under blur and noise (fewer degrees of freedom).
   - Homography is needed for perspective (0.96 against 0.89).
   - With the temporal prior and carried points, homography wins overall.
4. **Occlusion is the hard case**, and it is what the product idea needs to survive.
   - Without temporal state, a textured occluder crossing a flat logo outvotes the logo's
     points, and the mask follows the occluder: about 0.3 IoU at 30 frames for every flow
     method, 0.2 for block matching.
   - Carrying inlier points plus a constant-velocity prior roughly doubles this (0.61 at 30,
     0.85 at 15), but is not solved. A 40%-wide occluder plus blur, noise and a fade still
     loses half of the tracks by 30 frames.
   - Tracking alone should not be trusted indefinitely through occlusion: the segmenter or
     classifier has to re-anchor.
5. The untrusted flags are informative: on clean motion 0–1% of steps are flagged, and 11–28%
   when everything is on, so a "lost" signal is available for dropping or re-checking a track.

**Real video** (`flow_real`, two ads downloaded, tracked and then deleted). Hand masks at one
annotated frame were tracked through every frame (25 fps) to the next annotated frame of the
same shot, and scored against its hand masks:

| clip | static (no tracking) | block | region homog | edges homog | region +cv+kp | edges +cv+kp |
|---|---|---|---|---|---|---|
| Heineken sign, camera pan, 37 frames | 0.56 | 0.97 | 0.98 | 0.96 | **0.98** | 0.87 |
| Amstel cans rotating in 3-D, 25 frames | 0.08 | 0.74 | 0.76 | **0.79** | 0.78 | 0.77 |

The Amstel cans' hand masks are axis-aligned boxes at the second frame, so IoU about 0.8 is near
the ceiling: the tracked rotated quads visibly sit on the labels. On a clean pan every method
works. On the rotating cans, block matching's box lags the rotation.

## Speed (M2, criterion `flow_bench`)

Tracking runs at 640 wide (as run2's block matching does) for both 1080p and 1440p input. Times
include point sampling, upload, the LK kernel, read-back and the CPU RANSAC fits. They are per
frame for all segments, with the GPU otherwise idle.

Per-frame preparation, shared by all segments, on the RGB frame already on the GPU:

| | 1080p | 1440p |
|---|---|---|
| gray + downscale to 640 (run2 already pays this) | 0.76 ms | 0.98 ms |
| + pyramid at 640 | 0.39–0.6 ms* | 0.56–0.8 ms* |
| + pyramid at 1280 | 0.60 ms | 0.78 ms |
| + pyramid at full resolution | 0.84 ms | 1.28 ms |

\*Measured in separate runs, which overlap. The pyramid itself is about 0.1 ms on top of the gray
downscale.

Tracking, 1440p input (segment size in input pixels; 1080p is within ±15%, all rows in
`reports/flow_tracking_bench.txt`, medians in ms):

| segments x size | block | edges64 (homog) | region256 (homog) | region256 + carried points |
|---|---|---|---|---|
| 1 x 40 | 0.28 ms | 0.54 ms | 0.69 ms | 0.76 ms |
| 1 x 120 | 0.28 | 0.41 | 0.60 | 0.78 |
| 1 x 300 | 0.28 | 0.39 | 0.56 | 0.74 |
| 4 x 40 | 0.45 | 1.37 | 1.51 | 1.71 |
| 4 x 120 | 0.44 | 1.00 | 1.44 | 2.19 |
| 4 x 300 | 0.45 | 0.77 | 1.29 | 2.08 |
| 16 x 40 | 1.06 | 6.21 | 7.65 | 8.27 |
| 16 x 120 | 1.05 | 3.18 | 6.39 | 9.38 |
| 16 x 300 | 1.05 | 2.18 | 4.61 | 7.93 |
| 32 x 40 | 1.89 | 7.99 | 9.65 | 11.29 |
| 32 x 120 | 1.78 | 6.83 | 11.73 | 17.53 |
| 32 x 300 | 1.78 | 4.71 | 8.72 | 15.50 |

LK kernel alone, upload to read-back, at 640x360: 64 points 0.34 ms, 256 points 0.51 ms, 1024
points 1.06 ms, 4096 points 3.1 ms, 16384 points 11.3 ms.

Reading the cost:
- The cost scales with the number of points, not with segment size or resolution: the pyramid
  is shared, and region points are capped.
- The fixed overhead is one launch and one read-back, about 0.3 ms.
- At 16–32 segments, roughly half the time is the GPU kernel (about 0.7 µs per point) and half
  is the CPU RANSAC fits.
- Small segments (40 px is 10 px at 640) are slower per segment. Their homographies fail and
  fall back to a second (affine) RANSAC.
- Edges costs about 0.5–0.75x of region; block matching is 3–6x cheaper.
- "Dense" flow (every pixel of a 300 px logo at 640 is about 5600 points) would be about 4 ms
  per logo. The grid gives the same fit for a fraction of that, so dense flow is not worth it.
- For scale: the frame budget at 30 fps is 33 ms, and the segmenter takes about 10 ms per 1440p
  frame on this M2.

Cheap wins if needed:
- Track only masked tracks (typically 1–8, not every segment).
- Use 128 region points: region64 +cv+kp is only 0.01 IoU behind region256.
- Run the per-segment fits in parallel with rayon.
- Use fewer LK iterations or levels at small motion.
- Overlap the read-back with the segmenter.

## Recommendation

**Use region flow (grid of about 128–256 points over the mask) with a homography fit,
temporal state (carried inlier points + constant-velocity gate) and the untrusted flag; keep
block matching only as a fallback.** Do not use boundary-only flow.
- Edges are cheaper (about 0.6x), but no more accurate on clean motion and worse under blur and
  occlusion: 0.42 against 0.61 IoU at 30 frames with occlusion.
- The boundary of a logo mask is where the logo meets other motion (background, occluders),
  and where blur removes texture first.

Expected cost at 1440p with 4 masked logos: about 2 ms per frame (with carried points), on top
of the 0.1 ms pyramid. With 16 masked logos, about 8 ms. Block matching costs 0.45 ms and 1 ms
respectively. Quality: mean IoU 0.97 after 5 frames and 0.91 after 15, against 0.88 and 0.66
for block matching. Pure translation is the one case where block matching (0.89 at 30 frames)
is close.

Flow should extend tracking, not replace detection: under occlusion, or with all degradations
together, half of the tracks are lost by 30 frames even with the temporal state. Keep the
segmenter's per-frame segments as re-anchors and the periodic re-classification as a
confirmation, but let a masked logo stay masked through segmenter misses for as long as flow
reports trusted steps.

## How it plugs into run2 (`crates/cli/src/two_stage.rs`)

1. **Per frame:** after `motion.prep` (the 640-wide `small` gray), add
   `tracker.prepare(small, true)`, which costs about 0.1 ms. Keep the previous `TrackFrame`
   where `prev_small` is kept today.
2. **Per masked track:**
   - Store the reference mask polygons (the `MaskJob`'s `polys`, and `rects` as 4-point
     polygons, at 640 scale), an accumulated `Homography`, the last step's motion (the prior)
     and a `Carried` point set.
   - Every frame, call `Tracker::step(Region{256, Homography}, prev, cur, masks, priors,
     carried)` once for all masked tracks.
3. **Matched by a segment this frame:** re-anchor. Take the new `MaskJob` from the segment
   (better shape), reset the accumulated homography and the carried points, and keep the prior.
4. **Missed by the segmenter:**
   - Warp the last job's polygons by the step's homography, scaled back to frame pixels, and
     recompute `alpha_box`. This replaces `shift_job`, which handles translation only; `exclude`
     can be warped or dropped.
   - Keep carrying while the step is `ok` and the mask is in frame. Replace `--carry-frames 3`
     with a limit on consecutive untrusted steps (for example 2) and a maximum age without any
     segment or classification (for example 2 s).
   - Keep `--carry-max-mad` as a shot-cut check on the warped mask (MAD between the warped
     reference patch and the current frame), or use the flow's inlier ratio.
5. **Re-classification:** it can become rarer for tracks that flow follows with high inlier
   ratios. This is the user's original idea, with occlusion as the reason to keep a periodic
   check.

## Not done / caveats

- Not wired into run2. No flicker or leakage measurement on `demo_long` / `eval2_fg` yet; that
  is the next step and would show the real effect.
- The motions are synthetic, from stills: no motion blur along the motion direction, no
  non-rigid motion such as cloth or 3-D rotation of cylinders, no lighting change across the
  logo. The real-video check is only two clips.
- Not tuned: LK window 9x9, 4 levels, 8 iterations; gate 2.5 px + 30%. There was no parameter
  search.
- Timings are for this M2 under Metal/MSL only. The DX12/Vulkan paths compile the same CubeCL
  kernels but were not run.

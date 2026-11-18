# Overnight log, 2026-11-17/18

Branch `two-stage` (worktree .claude/worktrees/two-stage): master + stage2-burn (Burn
classifier, classification levels, policy groups) + stage1-seg (trained segmenter) + the
two-stage runner `brandmask run2`. Everything here is committed; revert any commit freely.

## What runs now (`brandmask run2`)

Every frame: upload, stage-1 segmenter (Burn, 640x384 U-Net), segments tracked by box IoU,
stage-2 student (48 px, Burn) on new tracks and re-checks every 15 frames (majority of the
last 3 decisions), at most 16 crops per frame (new tracks first), policy per track (accepted
brand -> profile rules incl. groups; unknown branding -> profile default (mask); look-alike or
low-confidence -> left alone), mask = segment convex hull + margin cut to pixels near the
segment, GPU fill. Output identical in layout to `brandmask run` (eval/demo scripts work).

## Speed: 30 s of 1440p video (900 frames, raw Y4M input, native Windows, RTX 3080 Ti)

| Pipeline | mean | median | p90 | p99 | max |
|---|---|---|---|---|---|
| keypoint pipeline (keyframes every 5) | 73.9 ms | 31.7 | 190.7 | 466.8 | 1021.7 |
| two-stage run2 (no keyframes) | **30.1 ms** | **26.0** | 43.3 | 93.3 | 133.7 |

run2 per frame: segment 8.0, classify 9.4 (avg ~4 crops/frame), mask+fill 7.6, mask PNG write
13.4 (outside the loop; overlappable). Burn warm-up 224 s on the first Windows run (autotune
for 4 batch sizes): persistence enabled since (commit 9362e0a).

With the per-frame classification budget (16 crops, new tracks first), two repeat runs:

| run2 | mean | median | p90 | p99 | max |
|---|---|---|---|---|---|
| budget, run b | **24.1 ms** | 22.4 | 35.4 | 42.8 | 93.8 |
| budget, run c | 24.5 ms | 22.8 | 36.1 | 42.8 | 94.4 |

Per frame: segment 7.2, classify 6.9, mask.gpu 6.4, write 1.3. The p99 halved (93 -> 43 ms).

**Then: Burn fusion + im2col (stage2-burn merged), DXC, no DX12 subgroups, quiet machine:**

| run2 | mean | median | p90 | p99 | max | warm-up |
|---|---|---|---|---|---|---|
| FXC (before) | 24.1 ms | 22.4 | 35.4 | 42.8 | 93.8 | 155 s |
| **DXC, no subgroups** | **18.7 ms** | **18.0** | 25.5 | 31.2 | 76.9 | **23 s** |

Per frame: segment 6.2, mask.gpu 5.5, classify 3.0, write 4.7, decode 0.7.
Same 3233 crops classified as the FXC runs (identical decisions).

What was found on the way:
- The ~155 s warm-up was DX12 shader compilation with FXC (wgpu's fallback when no
  dxcompiler.dll is found), not autotune. Windows scripts now put the SDK's DXC (1.9.2602) next
  to the binaries and select it. CubeCL's persistent autotune cache still writes nothing
  on Windows (target/environment/default.db stays 0 bytes, no WAL; on WSL the same store holds
  18 MB), so every Windows start re-tunes. CubeCL's `minimal` autotune level gave the same
  warm-up (25 s) and frame time (18.4 ms): the remaining warm-up is kernel compilation.
- With DXC (shader model 6) wgpu exposes subgroups and CubeCL switches to subgroup kernels,
  which gave **wrong results** on DX12: stage-2 reference tests failed and the segmenter output
  changed (12.4 vs 8.4 segments/frame). GpuContext now leaves out the subgroup features on DX12
  (BRANDMASK_SUBGROUPS=1 overrides); all segment/classify reference tests pass with DXC then
  (scripts/test_windows_burn.sh).
- run2 created a GPU context and the networks per input: memory grew per clip (OOM-killed at
  9.2 GB on eval2_fg) and warm-up grew 6 -> 48 s. Models now load once per process.
- A benchmark during synthesis measured 35.7 ms (decode 10 ms, write 80 ms: disk contention).
  Benchmarks now pause the other tmux windows' WSL jobs while they hold the GPU
  (scripts/_bench_quiet.sh; the watchdog resumes anything left paused).

**Decision: no keyframes.** The segmenter runs every frame (8 ms); classification is already
per track and is now budgeted per frame, which targets the tail (p90/p99 come from bursts of
new tracks being classified in one frame).

## Accuracy on the 5 demo clips (data/synth/demo_long, 889 instances)

| | old (keypoint) | run2 | run2 + fragment merge 0.5 |
|---|---|---|---|
| recall (brand + IoU 0.3) | 40.6% | 50.3% | 41.7% |
| precision (same rule) | 91.9% | 17.4% | 27.8% |
| logo pixels left unmasked | 33.2% | 22.7% | 23.6% |
| flat >=80 px recall | 73.2% | 34.9% | 32.3% |
| flat 40-80 px | 0% | 95.2% | 95.2% |
| cylinder >=80 px | 0% | 70.8% | 75.8% |
| cloth >=80 px | 63.6% | 100% | 91.6% |

The "precision" rule (whole-logo box IoU >= 0.3 with the right brand) undercounts run2: its
segments are often fragments of a logo. Masked boxes: 79% lie >= 50% on a logo (library or
distractor), 5% partly, 16% on no logo (half of those in one clip). Fragment merging (0.5 of
height) merged neighbouring logos and lost recall and brand matches: off by default.

Video: reports/demo/before_after_v1.mp4 (input | ground truth / before | after).

## Accuracy route chosen

The stage-2 student was trained on clean crops around ground-truth logos, but in run2 it sees
the segmenter's output: fragments, loose crops, and ~3.7 false segments per frame on footage.
Route: retrain stage 2 on crops of stage-1's actual segments (logo fragments keep the logo's
brand, distractors = unknown branding, stage-1 false positives = not-branding hard negatives),
distilled from the DINO teacher as before; compare old vs new student end to end. Running as a
subagent on branch `stage2-closed-loop`.

## Other changes tonight
- master: storage fixes (frames pruned after crop extraction, packs are the single copy),
  stage-2 merged, demo comparison script.
- GPU tests fixed for NVIDIA/AMD (deterministic shape banding, rounding), merged earlier.
- Disk: C: 29 -> ~54-78 GB free after pruning ~40 GB of training frames and duplicate crops.

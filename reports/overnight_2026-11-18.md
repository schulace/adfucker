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
distilled from the DINO teacher as before; compare old vs new student end to end. Branch
`stage2-closed-loop`, merged into `two-stage`.

## Closed-loop stage 2: result (new default model data/models/stage2_cl)

Data: 2,000 synth clips + logo-free footage through stage 1 -> 54,647 segment crops (pack r3s:
~23% positive incl. fragments, ~32% unknown branding, ~45% not branding), frames deleted after
each shard was verified. Student cl_plain_emb4 (s_plain, 48 px, DINO teacher) on r2 + r3s,
30 epochs, 33 min. Clean ground-truth crops: brand top-1 @48 76.6% (old 75.5%).

Held-out segment crops (cl_test_fg, 23,630 crops; cl_test_foot, logo-free footage):

| | old r2t_plain_emb4 | new, run2 rule, t 0.3 | **new, t 0.3, branding mass 0.5** |
|---|---|---|---|
| positives masked | 82.8% | 75.3% | **89.1%** |
| positives right brand | 51.2% | 53.8% | **55.0%** |
| fragments right brand | 8.5% | 15.8% (top-1) | 15.8% |
| stage-1 false positives masked | 52.4% | 24.2% | **46.4%** |
| footage false positives masked | 53.8% | 26.7% | 55.5% |
| unknown-branding logos masked | 69.3% | 95.4% | **96.7%** |

End to end the plain new student leaked more (eval2_fg leakage 10.9 -> 19.7%; one large Pepsi
can and a Ram logo): where the old student masked a logo under a *wrong* brand, the new one says
"not branding". New rule (crates/classify, `branding_mass` in head.json, `--branding-mass`): a
decision that is not an accepted brand counts as unknown branding (masked by the default
profile) when 1 - P(not branding) >= m. m = 0.5 chosen end to end:

| run2 end to end | demo_long old | demo_long new | eval2_fg old | eval2_fg new |
|---|---|---|---|---|
| logo pixels leaked | 22.7% | 22.8% | 10.9% | 11.0% |
| recall | 50.3% | 50.4% | 41.3% | 41.6% |
| masks off any logo | 233 | 251 | 457 | **382** |
| whole logos right / wrong / unknown | 449 / 21 / 1 | 450 / **8** / 21 | 179 / 104 / 1 | 180 / **49** / 50 |

Speed with the new default (30 s video, Windows, quiet): mean 19.1 ms, median 18.7, p90 24.9,
p99 32.7, max 70.8; warm-up 25 s.

Video: /home/schulace/prog/adfucker/reports/demo/before_after_v2.mp4 (input | ground truth /
keypoint pipeline | run2 with the closed-loop stage 2). Local only (trademark logos).

So: same leakage and recall, about half the wrong-brand labels (now "unknown branding", still
masked), 16% fewer false masks on eval2_fg. m = 0.7 cut false masks further (319) but leaked
19.5% on eval2_fg. The old student stays in data/models/stage2 (`--model data/models/stage2`).

What still limits accuracy (next round):
- Stage 1 recall: small logos (< 40 px) are 0-20% recalled; flat >= 80 px 35% on demo_long
  (fragments, missed segments). That is stage 1, not stage 2.
- False masks: ~35% of masked boxes on eval2_fg lie on no logo; stage-1 false positives that
  stage 2 cannot reject. A stage-1 retrain with the r3s hard negatives, or a stricter stage-1
  threshold, is the next lever.

## Stage 1 trained longer: s1_c (branch `stage1-longer`)

s1_a stopped at 30 epochs while still improving; s1_c is the same net and data for 90 epochs
(2 h 22 min, best at epoch 86). Validation: IoU 0.67 -> 0.79, precision 0.76 -> 0.84, recall
0.86 -> 0.92, instances found >=50% 0.455 -> 0.50 (<40 px 0.20 -> 0.24, >=200 px 0.88 -> 0.96).

Stage 1 alone (instances found >= 50% of pixels):

| | eval2_fg s1_a | eval2_fg s1_c | demo_long s1_a | demo_long s1_c |
|---|---|---|---|---|
| all | 63.0% | 71.6% | 61.1% | 66.5% |
| < 40 px | 35.9% | 51.9% | 2.4% | 34.6% |
| flat >= 80 px | 93.2% | 97.4% | 53.0% | 45.5% (>=90%: 22 -> 30%) |
| cylinder | 72.2% | - | 64.2% | 93.3% |

Footage (logo-free) false segments: 3.72 -> 4.35 per frame, pixels masked 1.1 -> 2.8%. A
stricter threshold hardly helps (0.6: 4.18/frame, 0.7: 4.09, losing ~1 point of instance
recall): s1_c's false positives are confident; the threshold stays 0.5.
Merge distance (2/3/5 px) changes nothing in pixel coverage: the demo_long misses are pixels
the net does not fire on (Booking.com 12 px and Vrbo 74 px: 0% in both; the white Cadillac,
a blown-out crest on sky that looks like a synthesis artefact: 38 -> 23%).

End to end with the s1_a-trained stage2_cl (t 0.3, m 0.5):

| run2 | demo_long s1_a | demo_long s1_c | eval2_fg s1_a | eval2_fg s1_c |
|---|---|---|---|---|
| logo pixels leaked | 22.8% | **19.9%** | 11.0% | **9.2%** |
| recall | 50.4% | 49.7% | 41.6% | **45.3%** |
| small < 40 px recall | 0% | 0% | 19.9% | **33.6%** |
| flat >= 80 px recall / leak | 34.9 / 31.9% | 23.7 / 41.9% | 61.5 / 7.8% | 59.0 / **5.4%** |
| cylinder >= 80 px leak | 28.2% | **0.6%** | 23.4% | 39.5% |
| masks off any logo | 251 | 305 | 382 | 372 |
| whole logos right / wrong / unknown | 450 / 8 / 21 | 443 / 74 / 26 | 180 / 49 / 50 | 196 / 66 / 30 |

Less leakage on both sets; adopted (commit adbb51e; s1_a kept in data/models/seg_s1_a).
The regressions (more wrong-brand labels, Ram/Pfizer/AB InBev rejected by stage 2 although
stage 1 finds them) point at stage 2 having been trained on s1_a's segments: closed-loop
round c4 (same 2,000 clips, seed 9501, crops of s1_c's segments, pack r4s, student
c4_plain_emb4) is the follow-up.

## Closed-loop round c4: stage 2 retrained on s1_c's segments (new default)

Same recipe as stage2_cl (2,000 clips seed 9501 + logo-free training footage through stage 1,
now s1_c -> 47,694 training crops, pack r4s; student c4_plain_emb4 on r2 + r4s, 30 epochs,
31 min). Whole run 06:00-07:27 (data 52 min, pack 1 min, student 31 min). Model:
data/models/stage2_c4 (reject threshold 0.3, branding mass 0.4), DEFAULT_MODEL_DIR.

Held-out s1_c segment crops (c4_test_fg): positives right brand 53.0 -> 54.0%, fragments
15.3 -> 18.6%, stage-1 false positives taken for a brand 27.4 -> 25.0% (vs stage2_cl).

End to end with s1_c:

| run2 (demo_long / eval2_fg) | stage2_cl m 0.5 | c4 m 0.5 | **c4 m 0.4** | c4 m 0.6 |
|---|---|---|---|---|
| logo pixels leaked | 19.9 / 9.2% | 18.9 / 9.4% | **18.7 / 7.7%** | 19.9 / 9.5% |
| recall | 49.7 / 45.3% | 51.4 / 48.7% | 51.4 / 48.7% | 51.4 / 48.7% |
| flat >= 80 px recall | 23.7 / 59.0% | 31.3 / 70.1% | 31.3 / 70.1% | 31.3 / 70.1% |
| flat >= 80 px leaked | 41.9 / 5.4% | 39.5 / 5.5% | 38.9 / 4.9% | 41.8 / 5.6% |
| masks off any logo | 305 / 372 | 272 / 351 | 313 / 376 | 247 / 335 |
| whole logos right brand | 443 / 196 | 458 / 211 | 458 / 211 | 458 / 211 |

Reject threshold 0.4 instead of 0.3 changed nothing. m 0.4 chosen for leakage (the target);
m 0.5 is the alternative with ~10% fewer false masks (`--branding-mass 0.5`).

Against the start of the night's accuracy work (s1_a + old student, demo_long / eval2_fg):
leakage 22.7 / 10.9% -> **18.7 / 7.7%**, recall 50.3 / 41.3% -> **51.4 / 48.7%**, masks off
logos 233 / 457 -> 313 / 376.

Wrong-brand whole-logo matches stay at 77 on demo_long with every setting: 59 of them are one
ESPN track labelled kayak (s1_c now covers that logo fully; the bigger crop confuses stage 2;
still masked). On eval2_fg mostly sibling brands (henkel / schwarzkopf, deutsche-telekom /
telekom) and low-res text logos.

Speed with s1_c + c4 (30 s video, Windows, quiet): mean **19.3 ms**, median 18.9, p90 26.6,
p99 30.8, max 35.8; warm-up 25 s; 3561 crops classified (3233 before: more segments).
Per frame: segment 6.1, mask.gpu 5.9, classify 3.1, write 1.3, decode 0.6.

What still limits accuracy: stage 1 never fires on some text logos (Booking.com, Vrbo:
0% pixels in both segmenters), small logos (< 40 px) leak 45-60% end to end, and s1_c's
false positives on footage (4.35 segments/frame, confident, threshold-insensitive) cost
~30% of masks off logos on eval2_fg.

Next levers (each needs a call from you, so not started):
- Small logos are a resolution limit: stage 1 runs at 640x384, so a 12-20 px logo is 3-5 net
  pixels (synth's smallest logo is 20 px). Options: a 2x input (segment cost ~6 -> ~20 ms) or
  tiled stage 1 only where stage 1 already fires weakly.
- False positives: stage 1 has seen 28 background videos (data/footage, Wikimedia Commons,
  mostly nature). More varied logo-free footage (streets, sport, studio; same licence rules)
  for synth backgrounds and hard negatives is the most direct fix; it needs a new download
  round (scripts/fetch_test_footage.sh).

## Other changes tonight
- master: storage fixes (frames pruned after crop extraction, packs are the single copy),
  stage-2 merged, demo comparison script.
- GPU tests fixed for NVIDIA/AMD (deterministic shape banding, rounding), merged earlier.
- Disk: C: 29 -> ~54-78 GB free after pruning ~40 GB of training frames and duplicate crops.

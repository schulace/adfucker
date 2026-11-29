# Design decisions

The high-level decisions behind brandmask, with their reasons, oldest first within each area. Each entry gives:

| field | content |
|---|---|
| **When** | the date |
| **By** | **user** (your call), **user idea**, or **Claude** (proposed and done, with you agreeing or not objecting) |
| **Why** | the reasons and evidence |
| **Instead of** | the alternatives set aside |
| **Status** | in force, superseded (by which entry) or open |

**How this file is kept**
- Add an entry whenever a decision of this weight is made: an architecture, a model, a loss, a metric, a data source, a platform or library, or a policy for what gets masked.
- Supersede an entry instead of deleting it.
- Reports under `reports/` hold the full numbers; entries link to them.

**Where the history comes from**
- The WSL sessions of 2026-11-16 to 11-19 (transcripts, memory notes, reports).
- The Windows sessions of 2026-11-19 to 11-22.
- The Mac sessions of 2026-11-20 to 11-22: their user messages and decision list, copied to this machine at `C:\Users\schulace\adfucker_mac_transcript\` (kept out of git and every remote at the user's request), plus the handoff (`HANDOFF_2026-11-22.md`), commits and reports. Dates are the user's local time (UTC−5).
- The cloud session that wrote the original plan, as summarised in the first WSL handoff. Its `handoff/docs/PLAN.md` is not in the repo.

## Contents

1. [Scope and data](#1-scope-and-data)
2. [Pipeline architecture](#2-pipeline-architecture)
3. [Models and training](#3-models-and-training)
4. [Masking, tracking and policy](#4-masking-tracking-and-policy)
5. [Platform, GPU and libraries](#5-platform-gpu-and-libraries)
6. [Engineering practice](#6-engineering-practice)
7. [Open decisions](#7-open-decisions)

---

## 1. Scope and data

### 1.1 Target: mask known brand logos in video, 1440p at 30 fps
- **When:** before 2026-11-16 (cloud plan). **By:** user.
- **Why:** the product is real-time de-branding of video. 1440p30 sets the per-frame budget at 33 ms.
- **Status:** in force.
  - Masks are drawn at 1440p.
  - Detecting at lower resolution and upscaling the masks is allowed (user, 2026-11-17: remove branding "present and detectable at a much lower resolution", upscale with an edge-aware method). The segmenter runs at 640×360 for this reason.

### 1.2 Brand scope: the top ~100 companies by ad spend
- **When:** plan; list approved 2026-11-16. **By:** user.
- **What:** about 100 companies, each with its corporate logo and its 2–3 most visible consumer brands. `data/brands.csv`: 100 companies, 286 logo sets. The classifier knows 133 brands and 765 logo variants.
- **Why:** coverage of what actually appears in footage, weighted by how often brands advertise.
- **Status:** in force.

### 1.3 Test data: synthetic composites with exact masks, plus permissive footage
- **When:** plan (2026-11-16). **By:** user.
- **What:**
  - Synthetic video with logos composited onto footage, so ground-truth masks are exact.
  - Permissively licensed real footage (e.g. ExposureEngine, MIT).
  - No scraping of brand channels.
- **Why:** exact masks make metrics trustworthy; it avoided licensing problems.
- **Status:** partly superseded.
  - Synthetic data remains the main source for the classifier and the long-clip evals.
  - Movie backgrounds (1.4) and hand-masked real YouTube ads (1.5) were added at the user's request.

### 1.4 Movie backgrounds streamed from the NAS
- **When:** 2026-11-18. **By:** user.
- **What:**
  - Logos are composited over frames of the user's own movies, which stream from the Synology NAS over sshfs while training.
  - Only the overlays are stored, not the composed clips.
- **Why:**
  - Representativeness (user): "the coke logo appearing in a city scene is far more representative of most video than the porsche logo hiding in a bush".
  - Storing only overlays saves disk.
  - sshfs beat Plex HTTP, which refused parallel range requests: ~0.5 s per fetch over sshfs against ~2.9 s serially.
- **Instead of:** nature stock footage only; composing into files.
- **Status:** in force.
  - The movie-trained segmenter `s1_d` is the shipped segmenter.
  - The classifier retrained on its regions (`stage2_c5`) was kept optional; `stage2_c4` stays the default classifier.
  - Report: `reports/movie_backgrounds_2026-11-18.md`.

### 1.5 Real ads from YouTube, hand-masked by Claude subagents
- **When:** 2026-11-20 (evening). **By:** user: "grab a bunch of advertisements ... manually mask them and then use those maskings as training data".
- **What:**
  - YouTube ads downloaded with yt-dlp.
  - Frames sampled every 2 s, plus the last 3 s at 0.5 s steps (end cards carry logos).
  - Masked by Opus subagents following `data/real_ads/ANNOTATING.md`.
  - Result: 1,341 ads with masks in `data/real_ads/ann/` and the URL→mask registry in `data/real_ads/registry.tsv`.
  - Videos and frames are local only and rebuilt from the registry (`ml/real_ads.py rebuild`, `scripts/real_ads_rebuild.sh`). On 2026-11-22, 1,308 of the 1,341 came back; 33 were deleted or blocked.
- **Why:** synthetic composites don't show how branding appears organically in video (curved, glossy, embossed, tilted logos, dense sponsor boards, occlusion, motion, lighting). The segmenter needed real masks.
- **Registry, not videos** (user): keep a source URL → mask registry and delete each video after masking, to save disk. Link rot is acceptable, with the Web Archive as the fallback.
- **Instead of:**
  - Sonnet and Haiku annotators. The user asked for a three-model comparison on the same Heineken ad (commits `33a3e00`, `4a5b3be`), then chose "opus alone":

    | | Opus | Sonnet | Haiku |
    |---|---|---|---|
    | frames masked | 9 | 5 | 7 |
    | brand / ignore shapes | 17/8 | 6/10 | 10/11 |
    | tokens | 81k | 69k | 79k |

    Sonnet under-labels (real marks go to ignore). Haiku is sloppy and no cheaper. A Sonnet draft with an Opus review cost 139k tokens for about the same quality.
  - Public logo datasets (surveyed in the original plan).
- **Status:** in force. Masking is stopped (1.6).

### 1.6 Annotation policy (what counts as a logo)
- **When:** 2026-11-21 (fix passes 2–5). **By:** Claude, codified in the brief (commits `dbc69eb`, `a9afc6e`); the user didn't object.
- **What (`data/real_ads/ANNOTATING.md`):**
  - **brand:** any logo, wordmark or emblem, including vehicle badges.
  - **ignore:** slogans, URLs, legal text, brand names in plain type, unreadable marks, and mascots (unless printed as the logo graphic).
  - **not marked:** ordinary text, prices, UI icons.
  - Specific calls: adidas three stripes are brand (blurry ones ignore); occluded sponsor boards are outlined as visible; unreadable marks are ignore.
  - Occluders are cut out of the shapes.
  - Each shape carries `brand_names`, because the user asked whether the real-ad masks could also train the classifier (`ml/real_ads_cls_export.py`).
- **Why:**
  - It removes ambiguity before it reaches the loss.
  - Ignore regions are excluded from training, so the model is neither rewarded nor punished on borderline cases.
- **Status:** in force.

### 1.7 Stop hand-masking once data scaling plateaued
- **When:** 2026-11-21 (21:38 local). **By:** user: "they're not improving the targets we really care about".
- **Why:**
  - Round 21 (6,799 frames) didn't beat round 20 (5,828 frames): IoU 50.7–51.0 against 51.8, and recall curves flattened mid-training (`data/real_ads/rounds.tsv`). In total, 1,341 ads and about 11,870 shapes were masked.
  - Labelling was also capped by usage (user): start no new labelling batch past 90% of the 5-hour or weekly limit.
  - The effort moved to the loss function, which then gained 5–10 points (3.6).
- **Status:** in force.

---

## 2. Pipeline architecture

### 2.1 (Superseded) Classical computer vision
- **When:** cloud plan. **By:** user.
- **What:**
  - AKAZE/ORB features in one shared descriptor index across all brands.
  - Match clustering, then a homography, cylinder or TPS fit.
  - KLT tracking with temporal smoothing.
  - ASIFT-style affine-simulated views instead of rotated templates; edge templates for low-texture logos.
- **Why:** to avoid a heavy neural network, to run on modest hardware, and to explain matches.
- **Status:** superseded by 2.3 on 2026-11-17; code deleted 2026-11-19 (`run` retired, 2.5).
- **Lessons kept** (from `reports/autonomous_session.md` and the memory notes):
  - A cross-brand ratio test rejects nearly all true matches on flat-colour logos; k-NN voting replaced it.
  - Shape templates only match within ~±5% scale and ~±4° rotation.
  - OCR and flat-colour/sharp-edge cues added nothing; OCR was removed (user, 2026-11-17: "scrap that part").
  - The shape branch cost half the keyframe time for no correct detections and was turned off.

### 2.2 (Superseded) Keyframes plus tracking
- **When:** plan to 2026-11-17. **By:** plan.
- **What:** detect on keyframes, track in between.
- **Status:** superseded by 2.4.

### 2.3 Two-stage pipeline: a branding segmenter, then a brand classifier
- **When:** 2026-11-17. **By:** user idea.
- **What:**
  - **Stage 1 (segmenter):** a small class-agnostic U-Net marks "branding" pixels every frame.
  - **Stage 2 (classifier):** a small CNN labels each region's uniformly scaled crop as a brand, unknown branding, or not branding.
- **Why:**
  - Speed. The keypoint pipeline needed ~200 ms per keyframe, and even with every proposed per-stage speed-up (`reports/complexity.md`) it wouldn't fit the 33 ms budget.
  - Brand ID is still needed. Asked "what if we don't care which brand", the user said precision against look-alikes is required, and the per-brand allow rules (4.6) need the brand. Hence a second, more expensive network that runs only on the regions the first one found.
- **Instead of:**
  - Keyframes every 7/10/15 frames (that study was stopped as moot).
  - Pipelining the keypoint pipeline.
  - A single brand-agnostic masker.
- **Result:** 30 s of 1440p video ran at 30.1 ms mean per frame, against 73.9 ms for the keypoint pipeline with keyframes every 5 (`reports/overnight_2026-11-18.md`). Today it runs at ~18 ms per frame.
- **Status:** in force.

### 2.4 No keyframes: segment every frame
- **When:** 2026-11-18 (overnight). **By:** Claude, delegated by the user ("make a decision about whether or not we need keyframes").
- **Why:**
  - The segmenter costs ~8 ms per frame.
  - Classification is already per track (new tracks, plus periodic re-checks).
  - The frame-time tail comes from bursts of new tracks, not from segmenting.
- **Status:** in force.
  - The user later said they would rather keyframe than delay classification if smoothing is ever needed (4.5).

### 2.5 Retire the classical pipeline (`run`); only `run2` matters
- **When:** 2026-11-19. **By:** user: "it's definitely inferior so stop modifying/benching it", then "Delete it".
- **Status:** done.
  - The keypoint, shape and k-NN kernels and their commands are deleted.
  - Benches and tests cover `run2` only.

### 2.6 Input as generic as possible: raw frames in any pixel format
- **When:** 2026-11-17. **By:** user.
- **What:** frames arrive as raw buffers (any common pixel format) and are converted to RGB on the GPU, so the program can take uncompressed data straight from a video buffer or a file.
- **Status:** in force (`reports/generic_input.md`).

### 2.7 Get raw time down before pipelining
- **When:** 2026-11-16/17. **By:** user.
- **What:**
  - Minimise copies and CPU↔GPU traffic first ("the less thrashing/copying the better").
  - Pipeline stages across threads later.
  - Overlap GPU work for frame N+1 with frame N.
- **Status:** in force. The browser build now keeps two frames in flight (5.4).

---

## 3. Models and training

### 3.1 Classifier: a 48 px CNN distilled from a fine-tuned DINOv2 teacher
- **When:** 2026-11-17. **By:** user.
  - The input-size sweep (128 → 96, 64, 48, 32, 24, 16) was the user's request.
  - So was using a small pre-trained model like DINO instead of a ResNet from scratch.
  - The user then chose 48 px and distillation.
- **Why:**
  - Accuracy is flat from 128 to 48 px (−0.6 to −2 points) and falls off below: 74% at 32 px, 64% at 16 px.
  - A distilled 1.58 M-parameter student is cheap enough to run on every new region.
- **Evidence:** `reports/stage2_classifier.md`, `reports/stage2_distill.md`.
  - **Best teacher:** DINOv2 ViT-S fine-tuned at 112 px, 87.5% brand top-1 on logos ≥ 80 px.
  - **Student:** 79.5%.
  - **What drove accuracy:** training coverage (rendered views of every logo variant took 36% to 73%), not resolution.
- **Status:** in force. Retrained since on the segmenter's own regions (3.4) and on real-ad crops (3.8).

### 3.2 Classification level is a runtime option
- **When:** 2026-11-17. **By:** user.
- **What:** variant / design / brand / company / custom groups, chosen at run time; policies match any level.
- **Why:** different uses need different granularity (one Coca-Cola design versus anything from the company).
- **Status:** in force (`--level`, `data/brand_groups.toml`).

### 3.3 Classifier loss weighted by brand ad spend
- **When:** 2026-11-17. **By:** user: "I'd rather the program nail coke every time and occasionally get atlassian wrong".
- **What:** hierarchical cross-entropy over variant, design and brand, with a weight of spend^α per brand (α = 0.5).
- **Evidence:** on the synthetic test sets the effect was small or absent (`reports/stage2_classifier.md` §6).
- **Status:** in force. It's cheap to keep, and it matters more on real footage where brand frequency follows spend.

### 3.4 Closed loop: train the classifier on the segmenter's own regions
- **When:** 2026-11-18. **By:** Claude (the user had delegated "decide the best route to more accuracy").
- **What:**
  - Train on crops of the segmenter's actual output: logo fragments keep their brand, segmenter false positives become "not branding" hard negatives.
  - Distilled from the teacher as before.
- **Why:** trained only on clean crops around true logos, the classifier then sees loose crops, fragments and ~3.7 false segments per frame at run time.
- **Status:** in force.
  - Rounds `cl` and `c4`; `stage2_c4` is the default.
  - It's also the "closed loop" half of joint training (3.10).

### 3.5 Unknown branding is masked: the "branding mass" rule
- **When:** 2026-11-18. **By:** Claude, with the user agreeing.
- **What:** a crop that isn't an accepted brand is still masked when $1 - P(\text{not branding}) \ge m$, with $m = 0.4$.
- **Why:**
  - Brands outside the 133 known ones should still be masked by default.
  - $m = 0.4$ was picked for least leakage end to end (`reports/overnight_2026-11-18.md`).
- **Status:** in force.

### 3.6 Segmenter loss: per-logo focal Tversky (L6)
- **When:** 2026-11-22. **By:** user set the rules, Claude ran the grid, the user accepted the result.
- **What:**
  - Average over the logos $k$ in a batch of $(1 - TI_k)^{0.75}$, plus BCE with pos_weight 2.
  - $TI_k = TP_k / (TP_k + 0.3\,FP_k + 0.7\,FN_k)$, with $FP_k$ counted in logo $k$'s own neighbourhood.
  - Every logo counts once, whatever its size.
- **The debate before it:** Claude had suggested dropping Tversky. The user pushed back: Tversky is the only tunable knob for valuing recall over precision ("how do we steer the model into a state where it guesses logo instead of no-logo where unsure?"). The user also raised focal Tversky ($\gamma$). The resolution kept Tversky, applied per logo.
- **Grid rules** (user):
  - 2 seeds per cell; no 5-epoch cut-offs.
  - Drop size-weight exponent $p = 0$, since $p: 0 \to 0.5$ had already gained a lot.
  - Cut cells whose terms pull in opposite directions; a Sonnet subagent audited every permutation, and cells with weak rationale were skipped ("I do want the ending loss function to have some level of interpretability").
  - Seed 2 was trimmed to the L6 cells once they led.
- **Why:**
  - It beat every other loss by 5–10 points of solo recall (3.7), with seed noise ≤ 1 point.
  - Changing the BCE:Tversky weight (×0.5 / ×2) moved results only within seed noise.
  - BCE-only's higher plain recall was merged blobs.
  - Size weights and separation weights added nothing on top of L6.
- **Instead of:** global (batch) Tversky, BCE-only, focal BCE, Dice, size-weighted pixels, U-Net separation weights.
- **Evidence:** `reports/loss_grid.md`.
- **Status:** in force.

### 3.7 Metric: solo@K instead of pixel IoU
- **When:** 2026-11-22. **By:** Claude proposed it; the user agreed ("solo recall is a great statistic") and picked solo@4 for comparing grid cells.
- **What:**
  - Per frame, threshold the probability map, take connected regions, and keep the top K by peak probability (the classifier calls).
  - A logo is *solo* if one kept region holds ≥ 50% of it and no other logo.
  - Reported: solo@4 as the headline, solo@8 as the tie-break, and solo@4 for logos under 80 px.
- **Why:**
  - The classifier is called once per region and was trained on single-logo crops.
  - What matters is recall per classifier call, small logos, and one logo per region.
  - Precision only matters as compute (3.12).
  - The user's intuition: the classifier was trained on one-logo crops, so "we should _really_ avoid sending it regions with 2+ branding examples".
- **Evidence:** at threshold 0.05, K = 4, BCE-only had 84.3% recall but 43.8% solo; size-weighted 70.7% recall, 45.8% solo. BCE-only's regions were 2–3× larger and covered 16–30% of the frame.
- **Status:** in force (`ml/eval_budget.py`). End-to-end joint training is scored by masked share and brand accuracy on held-out ads (3.10).

### 3.8 Retrain the classifier on real-ad crops
- **When:** 2026-11-22. **By:** user.
- **What:**
  - The `c4` recipe, plus the hand-masked real-ad crops of the training split.
  - Real crops carry a brand only, so they get a brand-level loss only.
  - DINO teacher distillation is off for them, since the teacher never saw real ads.
  - Result: `c6r_plain_emb4.pt`.
- **Why:** with the real-ad segmenter, the synthetic-trained classifier rejected ~40% of found real logos (`data/runs/joint/sep_c4/eval.json`).
- **Evidence** (end to end, held-out ads):

  | | masked logos | small logos masked | false masks per frame |
  |---|---|---|---|
  | `c4` | 46% | 33% | 1.7 |
  | `c6r` | 68% | 54% | 2.1 |

  Synthetic accuracy is unchanged (72%).
- **Status:** in force as a checkpoint. Not yet exported as the shipped classifier.

### 3.9 Augmentations for the final real-ad segmenter
- **When:** 2026-11-22. **By:** user.
  - Picked occlusion ("hugely important and will definitely be in real world examples") and perspective warp; copy-paste followed Claude's explanation of augmentation.
  - Rejected codec artifacts (no different from noise), was 50/50 on motion blur (false positives), and doubted photometric jitter.
  - "these augmentations compose. why can't you do all of them": the combined run went first in the queue.
- **What:** `seg_l6_aug` = L6 + copy-paste (logos pasted beside existing ones) + occlusion + perspective, 30 epochs × 500 steps.
- **Result:** solo@4 56.8%, solo@8 66.0%, small-logo solo@4 46.8%.
- **Why:**
  - At 15 epochs each augmentation was neutral to slightly negative.
  - Combined and trained longer, they gave the best model.
- **Caveat:** the comparison is confounded, since the un-augmented baseline never trained 30×500. The user declined the control run: "how impactful _really_ is that 1 point of recall ... if we ask the segmentation question 30x/second".
- **Status:** in force for the real-ad segmenter. Whether to ship it is open (7.1).

### 3.10 Joint training: probability channel + closed loop, with gradient-histogram deskew between the stages
- **When:** 2026-11-22. **By:** user. Options 1 + 6 were chosen from a list of eight ways to pass the loss through both models.
- **What** (`ml/train_joint.py`):
  - The classifier gets the segmenter's probability map as a 4th input channel, cropped and rotated with the RGB. The classifier loss reaches the segmenter through it.
  - The classifier trains online on the segmenter's own top-K regions.
  - Each crop is levelled by the SIFT-style orientation estimate (3.11) before classification.
- **Why:**
  - The classifier sees only RGB pixels, so nothing connected its loss to the segmenter.
  - Option 1 is the cheapest real gradient path, a 4th channel in the existing crop kernel.
  - Option 6 keeps the classifier honest about real segmenter output.
- **Instead of** (option 4, segmenter features pooled into the classifier):
  - It adds inference time instead of saving it.
  - Its features are too coarse for small logos.
  - It ties the classifier to one segmenter's internals.
  - It needs a feature re-export and a pooling kernel.
  - The user's condition was "if it makes inference faster", and it doesn't, so it was deferred as an experiment after 1 + 6.
- **Result** (147 held-out ads, last-5-epoch means):

  | | masked logos | right brand | small logos masked | false masks per frame |
  |---|---|---|---|---|
  | joint, seed 1 | 61.4% | 42.5% | 44% | 0.20 |
  | joint, seed 2 | 61.7% | 41.9% | 44% | 0.22 |
  | closed loop only | 61.8% | 41.3% | 48% | 0.22 |
  | `c6r` alone | 68% | 30% | 54% | 2.1 |

  The gain over the separate models comes from the closed loop. Across two seeds, the probability-channel gradient adds nothing measurable.
- **Status:** experiment done; adoption open (7.3). The closed loop alone ships with no runtime change; the probability channel would need a 4-channel crop and the deskew kernel in Rust.

### 3.11 Rotation: deskew crops by a gradient-orientation histogram (option b′)
- **When:** 2026-11-22. **By:** user (FUTURE_WORK §3; "the SIFT-inspired rotation in the middle").
- **What:**
  - $\theta = \tfrac14 \arg \sum w\,|\nabla I|\,e^{i4\varphi}$ over the crop, under a Gaussian window.
  - The skew is known only modulo 90°, so the crop is rotated by the residual only, $|\theta| \le 45°$.
  - It needs no labels, and it's cheap: one fused Sobel + histogram kernel over segment pixels.
- **Instead of:**
  - (a) a rotation-invariant classifier only;
  - (b) the mask's principal axis (masks are often boxes);
  - (c) the segmenter predicting "up" (needs labels; a wrong 180° flip hurts);
  - (d) a learned spatial transformer;
  - (e) test-time rotations.
- **Evidence:**
  - Mac: median error 0.8° on rotated val crops.
  - Windows, on 400 real logos rotated in frame: 2.7° median, 64% within 5°.
  - 72% of real logos are within 5° of level anyway.
- **Status:** in use in joint training (3.10).
  - Deskew alone doesn't help a classifier not trained on deskewed crops.
  - The flow↔orientation feedback (FUTURE_WORK §3a) is not built.

### 3.12 Recall over precision; precision priced as classifier compute
- **When:** 2026-11-21. **By:** user: "in a world with infinitely fast compute precision wouldnt matter at all since wed run the classifier on every segment ... value precision in proportion to our compute capacity".
- **What:**
  - The segmenter trains for recall and good ranking.
  - Precision is set at run time by a threshold and K, the classifier calls per frame (`ml/eval_budget.py`).
- **Evidence:** at threshold 0.5 the segmenter proposes about 4.5 regions per frame, so run2's 16-call cap is rarely reached.
- **Status:** in force.

### 3.13 Judge real-ad models end to end, not against synthetic numbers
- **When:** 2026-11-21. **By:** user: don't throw out "the segmenter trained on the mac because it gives worse numbers on real footage than the one trained on windows gives on synthetic footage".
- **What:** real-footage scores and synthetic benchmark scores aren't comparable. The deciding test is segmenter + classifier end to end on real ads, such as the user's Coca-Cola ad.
- **Status:** in force. The first end-to-end runs are in 3.8 and 3.10.

### 3.14 Rotation: classifiers trained on deskewed views, teacher and student on the same view
- **When:** 2026-11-22/23. **By:** user.
- **What:**
  - Train the classifier from scratch on rotated crops, either "any" (U(0, 360°), it learns rotation itself) or "deskew" (rotated, then levelled by 3.11, so it may land 90/180/270° off upright but in the same orientation for a given logo every time). Fine-tuning an upright classifier was rejected as unfair to deskew.
  - The user: the DINO teacher must see the same view as the student ("otherwise the inputs to teacher and student aren't comparable"), so each arm gets its own teacher trained on its views (`train_classifier.py --rot`, `train_student.py --teacher-view same`).
- **Result** (1.6 M students, real-ad crops of held-out ads, each fed as trained; `data/runs/rotcls/results.md`):

  | student | upright | rotated 0–360° |
  |---|---|---|
  | upright only | 45.5% | 10.6% |
  | learned rotation | 36.5% | 35.8% |
  | deskew | 38.5% | 37.5% |

  Deskew beats learned rotation by about 2 points (one seed). Both cost about 7 points on upright logos, and most real logos are level.
- **Status:** experiment done. Which 1.6 M student to ship (upright or deskew) is open (7.5).

### 3.15 Probability channel: tested by ablation, unused
- **When:** 2026-11-23. **By:** user: "train up with the probability channel and we'll evaluate if its useful by ablating the weights at the end". It was re-tested because the first comparison (3.10) started from a classifier whose teacher never saw real ads.
- **Result** (joint training from the real-ad-aware deskew student; `data/runs/joint2/summary.md`): zeroing the channel at evaluation changes masked logos and right brands by under 1 point, level or rotated. The channel's stem weights grew to only 15% of the RGB channels'. The back-flowing gradient left segment coverage unchanged (found 80% → 84%, as without it).
- **Status:** the probability channel is not worth the 4-channel crop kernel. The closed loop (3.4) carries the gain.

### 3.16 Keep the 1.6 M student; a 2.8 M one isn't worth it
- **When:** 2026-11-23. **By:** user: "the performance boost for doubling params is just not worth it".
- **Evidence:** `s_wide` (2.8 M) on the deskew recipe: +1.8 points upright, +3.8 rotated real-ad brand top-1, at about 1.8× the classifier's GFLOPs (`data/runs/wide/`).
- **Status:** in force: `s_plain` (1.6 M).

### 3.17 Keep the brand-vs-unknown cut-off; don't trade it for brand accuracy
- **When:** 2026-11-23. **By:** Claude, after the user asked for the tuning.
- **Why:** most of the classifier's misses on real crops of known brands are "unknown branding", not a wrong brand (teacher: 30% vs 7%). Lowering the unknown score gains known-brand accuracy (teacher 58 → 70%) but names other companies' logos as one of the 133 brands 2–3× as often (9 → 45%). That is harmless for masking but would let unrelated logos through under a per-brand allow rule (4.6). `ml/reject_sweep.py`, `data/runs/reject/`.
- **Status:** in force. The fix is more real examples (3.18).

### 3.18 More real crops: hand masks carried to nearby frames by optical flow, at native resolution
- **When:** 2026-11-23. **By:** user (chosen over masking new ads for the thin brands).
- **What:** `ml/real_ads_flow_export.py`. Each masked ad is re-downloaded (≤ 720p); RAFT carries the hand masks ±2 frames (~1/6 s apart) with a forward-backward consistency check; crops are cut at native resolution (the old crops came from the 640×360 frames, 4× less detail than the runtime crops at 1440p).
- **Why:** about 4× more logo crops with natural blur, motion and occlusion, no labelling. It adds no new logo forms, so it helps robustness more than the brands with few examples.
- **Result** (1.6 M students, real-ad brand top-1 on the old 640×360 held-out crops, each fed as trained; `data/runs/flowcls/`):

  | student | upright, before → after | rotated, before → after |
  |---|---|---|
  | upright only | 45.5% → 54.6% | 10.6% → 12.4% |
  | deskew | 38.5% → 46.7% | 37.5% → 45.8% |

  The teachers gained as much (upright 59.7% → 66.6%; deskew 54.5% → 61.5% upright, 52.5% → 61.4% rotated). Other branding recognised as branding rose (deskew student 88% → 94%); background left alone fell about 1 point.
- **Status:** in force: the flow export (`data/real_ads/cls_export_flow`) replaces the 640×360 export for classifier training.

### 3.19 Ship the closed-loop classifier at not-branding bias 2
- **When:** 2026-11-23. **By:** user ("bias 2"), from Claude's operating-point sweep (`scripts/op_sweep.sh`, `data/runs/op_sweep/curves.png`).
- **What:** the closed-loop model (`data/runs/closed_hr`: deskew student trained on flow crops, closed loop on 1280×720 crops), with 2 subtracted from the not-branding logit before the decision.
- **Why:** at every false-mask rate the closed-loop model masks far more logos than the student it started from (e.g. 80.6% vs 64.4% at about 1 false mask per frame) and names the right brand far more often (45% vs 33%). Bias 0 was too conservative for recall first; bias 2 gives 77.8% of logos masked (61.4% of small ones) at 0.68 false masks per frame on the held-out ads. Recall flattens at about 84%, the segmenter's "found" rate.
- **Also measured:** training the closed loop on 1280×720 instead of 640×360 crops changed nothing (64.4% / 44% either way); evaluating with 1280×720 crops gave about +2 points of right brands.
- **Status:** integrated for demos, not shipped (2026-11-23). `head.json` `not_branding_bias` (exporter `--not-branding-bias`) makes run2 decide as the evaluation did: subtract the bias from the not-branding logit, argmax; a brand or unknown branding masks. The reject threshold and the head's branding mass are not used with it; exports without the field behave as before. The closed-loop segmenter runs only in a separate binary (`scripts/build_seg_variant.sh` -> `data/bin/brandmask-e2e.exe`); the shipped segmenter is unchanged (7.1). Demo: `scripts/e2e_demo.sh` -> `reports/demo/side_by_side_e2e_{tide,coke}.mp4`.
- **run2 settings for it:** `--seg-threshold 0.3 --model data/models/stage2_closed_hr`, and `--max-classify 64` so nothing is deferred (4.5): the evaluation's "top 8 regions per frame" has no run2 equivalent, and `--max-classify 8` deferred classification in 1052 of 1806 frames of the Tide ad (about 10 segments per frame at threshold 0.3).

---

## 4. Masking, tracking and policy

### 4.1 Masks lean towards covering: solid convex hull per logo
- **When:**
  - Rules from the plan.
  - The solid hull re-imposed by the user on 2026-11-19: "blurring the JEEP logo doesn't really do anything if i can still read JEEP just blurred".
- **What:**
  - One convex hull per logo, with a margin.
  - Pieces of one logo with the same verdict, at most 0.6× the short side apart, share one hull, so letter gaps are filled.
  - The hull is indented only where an occluder hides a part far from visible pixels.
  - Errors lean towards covering.
- **Status:** in force (`--group-gap`, `--hull-fill`).

### 4.2 Fill: mean colour + heavy blur + noise by default
- **When:** 2026-11-16. **By:** plan and Claude.
- **What:** default fill is mean colour + heavy blur + noise; pixelate, solid and inpaint are also available. A test confirms the default fill leaks no logo colour.
- **Discussion:**
  - The user asked why mask fill does raster work instead of a plain blur over the region. It does a 2D blur over the masked area; that's not a 3D reconstruction.
  - The user wants it profiled, not degraded.
- **Status:** in force. Content-aware fill is the user's next step for hardware with headroom (2026-11-19).

### 4.3 Carry masks forward instead of flickering
- **When:** 2026-11-19. **By:** user.
- **What:** information carries from frame to frame ("a giant logo in frame1 [should] also be in a very similar spot in frame2"). The user suggested optical flow.
- **History:**
  - First built as block matching: carry for up to 3 frames, plus a decision hold.
  - Superseded by 4.4.

### 4.4 Flow lock: masked logos stay masked, followed by optical flow until they leave the frame
- **When:** the study on 2026-11-21 (Mac); integrated 2026-11-22 (Windows). **By:** user.
- **What:**
  - Once a track has been masked for 3 frames, it's locked: no re-classification veto every 15 frames.
  - GPU Lucas-Kanade region flow (256 points, robust fit) moves its mask while the segmenter misses it.
  - The lock ends when the mask leaves the frame, when it's lost for 5 untrusted or covered frames, or when the accumulated motion since the last sighting turns implausible (> 2× area, > 2:1 stretch).
  - Untrusted steps hold the mask still: applying the tracker's coasted motion compounded until one mask covered the whole frame.
- **Why** (the user, 2026-11-21): "once we mark a region as branding, we should track it through the frame until it disappears, perhaps with optical flow, regardless of whether or not the region continues to meet the classifier's standard". A logo that drops out for a few frames is worse than an occasional over-mask.
- **Modes** (the user's requirement): region and region + carried points, as separate, runtime-switchable codepaths, picked to hit a framerate target ("cases with 16+ logos all moving around are almost never going to occur").
  - `--track region|region-kp|auto|block`; `auto` drops to region over `--frame-budget-ms`.
  - Edge-only flow was dropped.
- **Defaults:** `region-kp` + affine model. Affine had the best recall and mask stability and the cheapest fit on the long synthetic sets.
- **Evidence** (`reports/flow_tracking.md`, `reports/flow_run2.md`):

  | | IoU after 30 frames (synthetic motion) |
  |---|---|
  | block matching | 0.46 |
  | region flow | 0.77 |
  | region + carried points | 0.84 |

  End to end: leaked logo pixels 17.1% → 15.1%, flicker IoU 0.77 → 0.82, over-masking 0.26 → 0.32 of logo area, at ~0.7 ms per frame.
- **Status:** in force on branch `flow-lock`.

### 4.4a The flow lock locks only named brands, and re-checks
- **When:** 2026-11-23. **By:** user: "as long as we don't carry forward the 'unknown branding' label frame to frame i think we're OK ... we definitely have the compute bandwidth ... for re-checking locked segments".
- **Why:** end to end on a held-out ad (Tide), the closed-loop pipeline masked 11.9% of the frame, against 4.9% for the old pipeline. A one-change-at-a-time diagnosis (`scripts/diag_overmask.sh`) traced it to the flow lock (lock off: 4.7%); bias 0 gave 8.8%, and hull merging, the segmenter threshold and a top-8 cap barely mattered. The lock turned every false "unknown branding" verdict on clothing or skin into a mask lasting seconds. The per-frame evaluation (0.68 false masks per frame) could not see this.
- **What** (flow modes only; `--track block` unchanged):
  - only named-brand verdicts lock;
  - a track whose latest verdict is unknown branding is re-classified every frame, and that latest verdict alone decides (no majority, no mask hold);
  - locked tracks are re-checked every 5 frames while seen; 2 "not branding" verdicts in a row unlock them, and a different named brand relabels them.
- **Result** (Tide): masked area 11.9% → 7.2% of the frame, unknown-branding masks 9,283 → 2,229, the real Tide logo still covered (1,908 Tide masks, from 1,876). The user: "fixed version is a LOT better".
- **Status:** in force (`--lock-recheck 5 --lock-unlock-strikes 2 --unknown-reclassify 1`).

### 4.4b Scene cuts end every lock, detected at the flow stage by block matching
- **When:** 2026-11-27. **By:** user (the problem, and fixing it at the flow stage); Claude (the detector).
- **Problem** (the user): at a sudden scene change the flow lock kept drawing the blur where the branded content had been, for seconds, until the classifier ran again. Measured on 6 held-out ads with 81 cuts (`scripts/scenecut_stale.ts`): 36 cuts left masks of earlier tracks behind, up to the 2 s measuring window, 96% of them drawn by the flow lock. Region flow on a new shot often finds a "motion" it trusts, so the lock never counts as lost, and a segment at the old place re-anchors it.
- **What:**
  - Every step (previous tracking frame to this one, 640 px wide), an 8×4 grid of blocks is matched within ±12 px (the existing GPU block matcher, queued beside the segmenter and the flow, so no extra GPU round trip). The step's change is the mean best-match MAD.
  - A cut is a change ≥ 30 gray levels that jumped ≥ 20 over the previous step's. Shots that stay high (snow, rain, flicker) aren't cuts; the step into them is.
  - Full frames only, against the last full frame: in Chrome at the 16 ms target every other frame is flow-only, and there the check was the frame's one extra GPU round trip (flow stage +0.4–0.8 ms). A cut in a flow-only frame is caught at the next full frame, one frame late. (Skipping the check while nothing is tracked was tried first: no measurable gain, the test video almost always has a track.)
  - At a cut every track is forgotten, locks included. The frame's segments start new tracks, classified first. Full and flow-only frames alike, flow and block modes (`crates/track/src/cut.rs`, `--scene-cuts`, config.json `scene_cuts`).
- **Why this detector** (`scripts/scenecut_calib.ts`, labels from ffmpeg's scene score: ≥ 0.4 cut, < 0.1 same shot):
  - The Lucas-Kanade residual of a probe grid, and the coherence of its flows, could not tell cuts from snow, rain and fast hand-held motion: LK finds *some* matching patch in a new shot. At 2 false cuts, residual caught 19% of cuts and coherence 0%.
  - Block-matched MAD with the jump rule: tuning set 81/81 cuts, 0 false in 9,045 same-shot steps; 9 unseen ads 144/145, 0 false in 10,502.
  - Steps ffmpeg scores 0.1–0.4 that the rule calls cuts are mostly real cuts, dissolves and fades. A few are strobe lighting or a graphics overlay changing (T-Mobile, Santos): those cost re-classifying the shot's logos and lose a lock the segmenter misses in that frame.
- **Hand-mask score** (`ml/run2_e2e_eval.py`, extension operating point; 106 hand-masked frames, 157 logos on the 15 ads):

  | | logos masked | false masks per frame | false area (% of frame) | masked area |
  |---|---|---|---|---|
  | tuning ads, before → after | 85.7% → 85.7% | 1.00 → 0.73 | 2.75 → 2.07 | 4.80 → 4.12 |
  | unseen ads, before → after | 80.2% → 80.2% | 0.73 → 0.60 | 3.45 → 3.16 | 8.88 → 8.54 |

  No logo lost (right brand unchanged too), fewer false masks: the stale post-cut blur was a share of the false masks.
- **Instead of:** per-lock appearance checks against the anchor (catches slow dissolves too, but needs the anchor frame kept and one more flow launch per lock); a global intensity histogram (a new kernel; misses cuts between similar-coloured shots); lowering `track_lost` (doesn't help: the flow is trusted after a cut).
- **Status:** in force.

### 4.5 Never delay classification to smooth frame times
- **When:** 2026-11-19. **By:** user.
- **What:**
  - A frame running ~25% slower because new logos are being classified is fine.
  - The user would "much rather not have that delay in classification".
  - If frame times ever need smoothing, prefer keyframing.
- **Status:** in force.
  - **Conflict to resolve:** `run2 --max-classify 16` (default) still defers crops beyond 16 per frame (7.2).

### 4.6 Per-brand allow/deny policies
- **When:** plan. **By:** user.
- **What:** TOML profiles allow or deny by brand, variant, group, company and time range; first match wins. Example: allow Citi at a Mets home game (`profiles/mets-home.toml`). Every decision is logged as JSON lines.
- **Why:** masking is a policy choice, not all-or-nothing. This is also why brand identity is needed (2.3).
- **Status:** in force.

---

## 5. Platform, GPU and libraries

### 5.1 Rust
- **When:** plan. **By:** user.
- **Why:** native performance, and targets on macOS, Linux and Windows, x86 and ARM.
- **Status:** in force. Training is in Python/PyTorch; inference is Rust only.

### 5.2 GPU required; no OpenCV; no CPU fallback
- **When:** 2026-11-16. **By:** user.
- **What:**
  - Hard dependency on a GPU compute API (Metal, DX12, Vulkan; WebGPU in the browser). Software adapters are accepted for CI.
  - OpenCV removed: it's CPU-first, with no Metal or WebGPU path.
  - CPU vectorisation work stopped.
  - The early pure-Rust stages were deleted instead of kept as references. The user: "keeping them as a ground truth just because we wrote them early on is dumb". Truth comes from analytic kernel tests and the synthetic masks.
- **Why:**
  - Measured CPU stages took seconds per keyframe (k-NN 1.2–26 s, shape matching 4.2 s).
  - Even laptop integrated GPUs and MacBooks have the needed compute.
  - The only loss, a pure-CPU wasm build, "was already going to be shaky".
- **Status:** in force.

### 5.3 Burn for the models, CubeCL for every kernel (no hand-written WGSL)
- **When:**
  - Burn for models: 2026-11-17.
  - All kernels to CubeCL: 2026-11-19. The user: "I want it in cubecl/burn for portability's sake".
  - **By:** user.
- **Why:**
  - Burn/CubeCL's hardware-aware tuning and multiple backends make the program portable across GPUs and APIs.
  - One CubeCL client is shared by Burn and our kernels, so there are no copies between them.
  - The user accepted that the API is still evolving.
- **Instead of:** raw WGSL shaders (what the first GPU port used) or ONNX Runtime.
- **How:**
  - Pinned versions: Burn 0.22.1, CubeCL 0.11.4.
  - The runtime is named only in `crates/gpu/src/context.rs`.
  - Models are exported from PyTorch as ONNX and code-generated by burn-onnx.
- **Evidence:**
  - The port wasn't bit-exact (probability maps differ by 1 level on a few pixels), but decisions and eval metrics were identical.
  - `run2` got slightly faster (17.7 vs 18.4 ms mean).
- **Status:** in force.

### 5.3a Keep Burn and fix its Metal convolution path, instead of shipping PyTorch too
- **When:** 2026-11-21. **By:** user set the constraint: "i don't want to have to ship both backends ... pytorch models through wasm/wgpu sounds like a pain". Claude found the fix; the user accepted it.
- **Why:** 78% of GPU time went to Burn's naive direct 3×3 convolution. Under WGSL on Metal, implicit-GEMM convolutions can't use simdgroup matrix instructions; CubeCL 0.11 can emit MSL, which can.
- **Evidence:** commit `4c85039`. On the M2 at 1440p, the network alone went 11.9 → 6.9 ms (PyTorch MPS: 6.0 ms). The MSL path is Apple-only (`BRANDMASK_MSL=0` reverts to WGSL). DX12 is untouched.
- **Instead of:** shipping a PyTorch backend as well; running PyTorch models through wasm/wgpu.
- **Status:** in force.

### 5.4 One codebase for native and browser
- **When:** 2026-11-22. **By:** user: "I'm very disinterested in maintaining 2 versions of every kernel so it runs web and natively".
- **What:**
  - `crates/gpu` and `crates/segment` build for wasm32 + WebGPU with `cfg` seams only.
  - No kernel, model or post-processing code is duplicated.
  - A Chrome MV3 extension draws masks over `<video>`.
- **Measured:** 99 ms per frame on the Mac. Then, on Windows:

  | Windows Chrome | ms per frame |
  |---|---|
  | before the fixes | 256 |
  | after the fixes | 7.75 |
  | two frames in flight | 4.9 |

  Native DX12 is ~5.3–6.9 ms. The main cause was the wasm build re-running every static constructor on each JS→wasm call (`reports/web_extension.md`).
- **Instead of:** separate hand-written WGSL kernels for the web; onnxruntime-web.
- **Can't work, by design:** DRM video (Netflix etc.). YouTube video is readable.
- **Status:** in force.

### 5.5 Burn autotune is native-only
- **When:** 2026-11-22. **By:** Claude, inside the browser spike; the user didn't object.
- **Why:**
  - On wasm, a failing subgroup matmul candidate failed WebGPU validation and poisoned the device.
  - WebGPU has no cooperative-matrix convolutions anyway, so autotune has little to win there.
  - It's a target-gated feature, not a code fork (commit `bdbd743`). The proper fix is upstream: wgpu mapping `subgroups`, or CubeCL skipping plane kernels when the device lacks them.
- **Status:** in force.

### 5.6 DX12 on Windows: DXC compiler, subgroups off
- **When:** 2026-11-18. **By:** Claude (measured).
- **What:**
  - DXC is the shader compiler. Run2 got faster with it (18.4 vs 27.8 ms mean, p99 34 vs 52); FXC's Burn warm-up took ~155 s against ~35 s.
  - Subgroup features are dropped on DX12, because subgroup kernels gave wrong classifier embeddings on the RTX 3080 Ti. `BRANDMASK_SUBGROUPS` overrides this.
- **Status:** in force.

### 5.7 Work natively on Windows, not through WSL
- **When:** GPU work 2026-11-18; everything 2026-11-19. **By:** user: "move everything to windows. it's less friction".
- **Why:** WSL lost its GPU adapter mid-run (the VM restarted, killing every job), and the WSL GL→D3D12 path was fragile.
- **What:**
  - Scripts run under Git Bash and open jobs as Windows Terminal tabs.
  - One GPU job at a time, through a directory lock (`logs/gpu.lock.d`).
  - The WSL copy was deleted.
- **Status:** in force.

### 5.8 Throughput from several run2 processes, not an in-process pipeline
- **When:** 2026-11-23. **By:** user: "Drop it, use processes", after a measured attempt.
- **Why:** one run2 keeps the RTX 3080 Ti only ~56% busy at 1280×720 (~13 ms/frame).
  - A one-frame pipeline was tried: frame n+1's segmenter queued before frame n's CPU work, and mask PNGs written on a thread. It was byte-identical but only ~2% faster (15.1 → 14.8 ms/frame, GPU 56% → 57%).
  - Every read-back (optical flow, classifier, mask) waits for all queued GPU work, so the segmenter's wait just moved to the flow step. With ~4 read-backs per frame there is only 1–2 ms of CPU work to overlap.
  - Not tried: fewer read-backs per frame (flow kept on the GPU, segmenter on 2 frames per call). Uncertain gain, real work.
- **What:** batch runs use several run2 processes at once. `scripts/run2_e2e.sh` runs `E2E_PROCS` (default 3) on hardlinked shares of the videos, under one GPU lock. Real-time playback is unchanged.
- **Status:** in force. The pipeline branch was dropped.

### 5.9 One run2 engine for native and the browser extension
- **When:** 2026-11-24. **By:** user (extension/DESIGN.md, decided with the user); built by Claude.
- **What:**
  - run2's per-frame logic moved out of `crates/cli` into `crates/engine` (`Engine::frame`, a state machine over tracks and locks). Native run2 and the extension (`crates/web`) run the same code.
  - Every GPU read-back on the frame path (segmenter maps, classifier scores, optical flow, block matching) is written once, as an `async fn`; native calls it through `brandmask_gpu::block_on` (pollster, which is what CubeCL's own blocking reads do), the browser awaits it.
  - The gate: native run2's detections.jsonl and every mask PNG stay byte-identical to `data/bin/brandmask-e2e.exe` on held-out clips (`scripts/engine_parity.sh`). Passed: 3 clips, 1,970 frames, 13,310 detection lines, 0 mask PNGs differing (reports/web_extension.md §7.1).
  - GPU kernels with barriers must keep them in uniform control flow (WGSL uniformity analysis): the LK flow kernel's convergence exit made WebGPU drop the pipeline silently; its loop now runs all iterations with gated updates, natively byte-identical (§7.2).
- **Instead of:** a JS reimplementation of tracks/policy/hulls (logic twice), or a worker-based port.
- **Status:** in force.

### 5.10 Models as files at run time; operating point in config.json
- **When:** 2026-11-24. **By:** user (DESIGN.md §3.4, §6); built by Claude.
- **What:**
  - The segmenter's architecture stays the burn-onnx generated `s1` graph; its weights can be loaded from an export's `segmenter.safetensors` (PyTorch names mapped to the generated convolutions in module order, shapes checked). Native keeps the compiled-in default; `run2 --segmenter DIR` loads one at run time.
  - The classifier loads from bytes (`Classifier::from_bytes`), the same parsing as from a directory.
  - `extension/models/config.json` holds every engine setting under native run2's flag name, all required, unknown keys refused; `scripts/ext_test.sh` derives the native flags from it, so the parity test runs both sides at one operating point.
  - Weights in `extension/models/` are copies of `data/models` exports and, like those, not in git (the .json files are).
- **Status:** in force.

### 5.11 Extension rendering, activation and frame-time control
- **When:** 2026-11-24. **By:** user (DESIGN.md §3.2, §3.3, §3.5, §4); built by Claude.
- **What:**
  - Whole processed frame on a WebGPU canvas: the GPU masker fills the frame on the device (`GpuMasker::render_rgba`, a CubeCL kernel to RGBA rows) and a buffer-to-texture copy puts it on the canvas (`GpuContext::present`); no read-back. The canvas is the video's next sibling with its z-index and `pointer-events: none`.
  - Off until asked: no content script in the manifest; `activeTab` + `chrome.scripting` from the popup, a context-menu entry on videos and Alt+Shift+M. No host permissions.
  - Frame-time controller in the engine (`budget.rs`): EMA (weight 0.15) of the processed frame time, budget 4-16 crops, a quarter down when over target, +1 under 80% of it, 8 frames between changes; at 4 and still over, every other frame is flow-only (locked masks moved by flow, unlocked masked tracks held). Native: `--frame-target-ms`, off by default (output unchanged).
  - Unknown branding off is expressed in the existing profile model: default `allow` plus a last rule `mask *` (unknown branding has no brand, so only the default applies to it).
- **Status:** in force.

### 5.12a Every commit carries a benchmark
- **When:** 2026-11-27. **By:** user.
- **What:** before each commit `scripts/bench.sh` runs the engine stage by stage and end to end (criterion, `crates/engine/benches/engine_bench.rs`, extension operating point, real parity frames with a hard cut) and the rebuilt extension end to end in Chrome (`scripts/ext_test.sh perf`). Its summary (`scripts/bench_summary.ts`) goes into the commit message, headed by a hardware line in one fixed format so the same CPU and GPU always read the same: `Hardware: cpu="…" gpu="…" backend=… chrome_gpu="…"` (OS CPU name, the wgpu adapter the bench used, Chrome's WebGPU adapter).
- **Status:** in force.

### 5.12 Python through uv, its environment and caches inside the repo
- **When:** 2026-11-27. **By:** user.
- **What:**
  - `ml/pyproject.toml` + `ml/uv.lock` declare the Python dependencies: numpy, scipy and Pillow by default (the evaluations), and a `train` extra (PyTorch from the CUDA 12.8 index, safetensors, matplotlib).
  - `scripts/py` (`$PY` in `scripts/_job.sh`) runs `uv run --project ml python`.
  - The environment and the training caches live in `brandmask-ml/` at the repo root (`$ML_HOME`, gitignored), instead of `%USERPROFILE%\brandmask-ml`. `scripts/setup_ml.sh` syncs the train extra, replacing `setup_ml_windows.sh` (pip into a hand-made venv).
- **Why:** the old `%USERPROFILE%\brandmask-ml` was gone after the drive move (venv, checkpoints and crop caches); a locked, declared environment rebuilds in seconds, and keeping it beside the code means it moves with the repo.
- **Status:** in force. The training caches (`cls_cache`, `seg1_cache`) are lost and must be rebuilt (or copied back) before any training job.

---

## 6. Engineering practice

These are the user's standing rules, recorded here because they shape the design.

### 6.1 Speed benchmarks use criterion, never shell timing
- **When:** 2026-11-16. **By:** user.
- **Status:** in force. End-to-end video timings use `run2`'s per-frame log.

### 6.2 Large files are written sequentially; one disk-heavy job at a time
- **When:** 2026-11-17 and 2026-11-19. **By:** user, after crashes.
- **Why:**
  - Windows crashed twice flushing 6 GB memory-mapped files.
  - The SSD threw read errors under concurrent heavy I/O, and it can't be replaced.
- **What:**
  - `ml/npy_writer.py` (plain writes, fsync every 256 MB).
  - Atomic file writes.
  - Parallel compilation is fine.
- **Status:** in force.

### 6.3 Weights in git; old experiment checkpoints go to history
- **When:** 2026-11-22. **By:** user.
- **What:**
  - Small weights stay in the private repo; Git LFS if they're too big. No other cloud storage.
  - Superseded checkpoints are removed from the tree but kept under a tag (`models-2026-11-22`). The user: "isn't every commit of weights a checkpoint?"
- **Status:** in force.

### 6.4 Experiments: two seeds per cell, no early cut-offs, every cell justified
- **When:** 2026-11-21/22. **By:** user.
- **Status:** superseded for seeds by 6.4a; no early cut-offs and justified cells still in force. Grids are trimmed once a winner is clear.

### 6.4a One seed per cell
- **When:** 2026-11-22. **By:** user: "do u _really_ need to try different seeds? we've yet to see a seed difference be the make or break", then "drop them everywhere".
- **Evidence:** seed spread has been about 0.5 point; the effects decided on were larger, except the probability channel, which was then settled by ablation instead (3.15).
- **Status:** in force.

### 6.5 Visible progress
- **When:** 2026-11-16 and 2026-11-19. **By:** user.
- **What:**
  - Long jobs run detached and resumable, watched on the claudash dashboard (2026-11-23, user: no tmux windows or terminal tabs). `in_job_window` starts each one from a one-shot scheduled task, hidden, under `claudash relay run`, with the session variables carried so it nests under the session that started it; logs stay in `logs/`.
  - Preview images show input | output | ground truth, 4 examples.
  - A demo video after every significant step, sent in chat.
  - Models are described in plain words, not codenames.
  - A watcher on long runs: if GPU utilisation drops, investigate; keep the machine awake.
- **Status:** in force.

### 6.8 GPU lock through claudash leases
- **When:** 2026-11-23. **By:** user: claudash (a dashboard for agents and their jobs) provides hardware locks; use it to grab the GPU.
- **What:** `with_gpu_lock` (`scripts/_job.sh`) runs the command under `claudash relay lock --exclusive gpu0`: the lease is held by the lock's own relay run, which claudash renews and which releases (or cancels) the lease when it ends. It retries if the lock fails before the command starts, also takes the directory lock `logs/gpu.lock.d`, and falls back to that alone only when the dashboard is down. Whole jobs run under `claudash relay run`; trainers print their progress and metrics as `key=value` records (`ml/dash.py`), other output stays plain text (claudash records it as messages and handles nested runs).
- **History:** a first version used `relay acquire` / `renew` with a made-up holder name. A slow server made one acquire fail on the client while the request stayed queued; it was granted later to a holder that never renewed, and showed as a lost run. A lease's holder must be a real relay run.
- **Instead of:** the directory lock alone, invisible outside the scripts and left stale by crashes.
- **Status:** in force. The fallback to the directory lock alone was replaced by 6.9.

### 6.9 No silent fallback from claudash locks
- **When:** 2026-11-24. **By:** user: "on any machine if you can't get a lock on a resource from claudash, confirm with me before falling back to a project-local file-based locking scheme".
- **Why:** after reboots the claudash server came up late, and jobs could take the directory lock alone. They would then be invisible on the dashboard and not excluded by other projects' claudash leases.
- **What:** `with_gpu_lock` waits for the claudash server up to `BM_CLAUDASH_WAIT_S` (default 1800 s), with a warning every minute, then fails with status 75. The directory lock alone is used only with `BM_ALLOW_DIR_LOCK=1`, set for a job after the user says yes.
- **Status:** in force.

### 6.7 Small calls
- **nalgebra 0.33 → 0.35** (user, 2026-11-22): take the latest, accept small output changes, "as long as the mf compiles we can ship it" (commit `f3fc442`).
- **Bun preferred over Python + uv for new scripts** (user, 2026-11-22), after a side-by-side rewrite of `copy_paste_runs.sh`. Not yet applied to the repo's scripts.

### 6.6 Question the approach after repeated patches or milestones
- **When:** standing. **By:** user.
- **What:**
  - After 2–3 fixes for related symptoms, ask whether the approach is wrong.
  - Name less conventional alternatives when choosing.
  - After each milestone, ask whether it's still the right approach.
- **Status:** in force. Examples: the keypoint pipeline → two-stage (2.3), and options 1/4/6 for joint training (3.10).

---

### 6.10 Extension releases from CI on a version bump, not every push
- `.github/workflows/extension-release.yml` runs `scripts/package_extension.sh` on ubuntu (stable Rust, wasm-bindgen CLI at the Cargo.lock version, LFS weights) and publishes the zip as the GitHub release `v<version>`.
- The version is `extension/manifest.json`'s: it's the one Chrome shows and the zip is named after it. The crate version (0.1.0) isn't used.
- Triggers: a master push that bumps the manifest version, a pushed `v*` tag (must match the manifest), or a manual run (rebuilds and replaces the current version's zip). A release on every push was dropped as noise.
- No wasm-opt in CI, matching the local builds (binaryen isn't installed here either).
- Builds on the dev PC (self-hosted runner, label `brandmask-pc`, warm `target/`) when it is online, else in the cloud. A first job on ubuntu checks the runner list (needs the `RUNNER_STATUS_TOKEN` secret), because a self-hosted job would otherwise wait in the queue while the PC is off. The runner runs as the user at logon, not as a service, so it has the user's Rust, wasm-bindgen and Python.

## 7. Open decisions

### 7.1 Ship the real-ad segmenter?
- `seg_l6_aug` would replace the shipped `s1_d`, which is the user's call (it changes `run2`).
- **Evidence for:** on the user's Coca-Cola ad it covers more logos.
- **Evidence against:** it over-masks in big blobs, finds 3× the segments, and runs 35 vs 21 ms per frame at threshold 0.2.
- **Recommendation:** not until it's paired with the real-crop classifier and a top-K cap.

### 7.2 Classification budget versus no-delay
- `--max-classify 16` defers crops beyond 16 per frame, which conflicts with 4.5. Lift the cap, or keyframe.

### 7.3 Joint training adoption
- Settled by 3.19.

### 7.5 Which 1.6 M student: upright or deskew
- Upright-only is better on level logos (45.5% vs 38.5% brand top-1 on real crops); deskew holds 37.5% at any rotation, against 10.6% (3.14). Deskew also needs the Sobel + histogram kernel in Rust.
- After the flow-crop retrain (3.18): upright 54.6% upright / 12.4% rotated; deskew 46.7% upright / 45.8% rotated.

### 7.6 Mixture-of-experts classifier (cheap version ruled out)
- **When:** 2026-11-27. **By:** user idea ("10x the params in the classifier without 10x the cost").
- **What:** N experts of the 1.6 M student; the segmenter's output becomes not-branding + N expert channels, and each region runs the expert it picks (top-2 on doubt, an "other group" output for misroutes). Brands are grouped by confusability (teacher confusion), so experts handle fine distinctions and the segmenter only coarse ones. Plan: `reports/moe_plan.md`; export contract: `reports/moe_format.md`.
- **Gates:** first reproduce today's models on the rebuilt data (the caches were lost); then experts with oracle routing must beat the student clearly (≥ 5 points real brand top-1), or capacity isn't the limit and the work stops in favour of more real data (3.17); the router must keep solo@4 within 1 point and reach ≥ 95% top-2 routing.
- **Findings so far (2026-11-28):**
  - The rebuilt baseline matches the shipped models (student 55.0 vs 55.6% real brand; closed loop within noise).
  - The segmenter routes poorly (top-1 72 / 54 / 30 / 22 / 19% for N = 2 to 32) and costs 5 to 7 points of small-logo masking.
  - A cheap crop router routes better (r16 on routable groups: 77 / 66 / 61 / 57 / 49%). It is in the runtime (`RouteSource::CropRouter`) at about +3 to 4 ms of classify per frame.
  - Grouping brands by what the router confuses (routable groups, `data/moe/routable`) beats grouping by classifier confusion by 2 to 11 points top-1.
  - Oracle-routed experts at N = 2 gain +0.3 points of brand top-1 over the N = 1 control (57.0%), and reject background 7 points worse. Each expert sees only 1/N of the unknown-branding and background crops. The cheap check trains on all of them (`--neg-frac 1`).
- **Direction (user, 2026-11-28):** first see what can be had cheaply. Later, the expert selector also decides not branding vs unknown branding, with more parameters and runtime cost (FUTURE_WORK.md 4).
- **Expert sweep, oracle routing** (routable groups, rebuilt teacher and student, 20 epochs per N; held-out hand-masked crops, 707 logos; `data/runs/moe_sweep_routable/sweep.md`):
  - Brand top-1 57.0 / 57.3 / 58.1 / 60.0 / 60.4% for N = 1 / 2 / 4 / 8 / 16. N = 1 is the control: the same recipe and compute without experts.
  - Background called not branding drops 90.4 / 83.1 / 75.1 / 72.0 / 70.9%. The cause is the experts' "other group" output: it takes 9 to 23% of background crops.
  - Training every expert on all the shared negatives (`--neg-frac 1`) doesn't fix it. N = 2 and 4 scored 54.6 and 53.6% brand, with background 84.9 and 79.4%.
  - A decision-time penalty on "other group" (`ml/moe_eval.py --other-bias`) fixes it with oracle routing. N = 8 with penalty 5: 64.5% brand, background 90.7%.
- **With the real crop router** (r16, run-time decision rule: `ml/moe_route_eval.py`): brand 56.6 / 53.9 / 53.2 / 52.6% for N = 2 / 4 / 8 / 16 (penalty 0 at N = 2, 1 above). That is below the starting student (54.6%) from N = 4 up, and below the N = 1 control everywhere.
  - The router picks the right expert for 80 / 69 / 65 / 60% of logos.
  - It is unsure (r_top < 0.6) on 67 to 84% of crops from N = 4 up, so a second expert runs on most of them (1.7 to 1.85 experts per crop).
  - The penalty restores background rejection but costs brand accuracy, because misrouted logos lose their fallback.
- **Verdict (2026-11-28):** the cheap mixture of experts doesn't pay at any N: routing gives the experts' gain away, and costs about twice the classify time. It is ruled out. FUTURE_WORK.md 4 is the way back in.
  - The useful result is the N = 1 control: the shipped student trained longer with strong augmentation gains +2.4 points of brand top-1 at no runtime cost. Followed up as a ship candidate (`scripts/cls_more_aug.sh`).
  - The Rust crop-router route source stays on its branch (f6de762), unmerged.
- **Follow-up, the ship candidate (2026-11-29, `scripts/cls_more_aug.sh`, seed 1):** the rebuilt student fine-tuned 20 epochs with `--aug-strong`. A has no extra views; B adds both strong rendered view sets (`refs_train_v160s`, new `refs_train_v160s2`, 320 views per variant). Each is then put through the closed loop. Held-out ads, mean of the last 3 epochs (shipped closed_hr_kd scored by the same code in brackets):
  - A: logos masked 65.2 (64.4), right brand 46.8 (45.7), small logos 45.7 (51.9), false masks per frame 0.187 (0.202).
  - **B: logos masked 65.8, right brand 47.9, small logos 51.9, false masks per frame 0.189**: better than shipped on everything, small logos level.
  - On crops alone B looked worse than A (real brand 53.6 vs 55.9%, synthetic 71.6 vs 69.9%). The closed loop retrains on the segmenter's real regions and reverses that, so crop-level scores don't predict the end result.
  - Second seed of B (`SEED=2 VARIANTS=b`, 2026-11-29): logos masked 64.8, right brand 47.2, small logos 49.6, false masks per frame 0.166.
  - **Mean of both seeds of B against shipped:** logos masked 65.3 (+0.9), right brand 47.6 (+1.9), small logos 50.8 (−1.1), false masks per frame 0.178 (−12%). The brand and false-mask gains hold on both seeds; masked and small logos are within noise. B seed 1 is the candidate to export; the ship call is the user's.
- **Status:** closed for the cheap version.

### 7.4 fp16 storage, fp32 compute for the inference kernels
- Proposed in FUTURE_WORK §2: the segmenter is memory-bound, and fp16 didn't change solo recall.
- Not started.
- Shipped weights stay f32 (2026-11-26): if f32 helps even slightly it wins over f16; the ~4 MB f16 would save on an 18 MB zip doesn't matter. Any f16 work here is for GPU memory bandwidth (speed) only, and only if accuracy is unchanged.

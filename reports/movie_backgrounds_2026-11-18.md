# Movie backgrounds for stage 1 (2026-11-18 afternoon, branch `movie-bg`)

## Pipeline (nothing but overlays stored)

- `synth --movies LIST` writes per clip only `overlay/` (premultiplied RGBA logos + occluders)
  and the ground truth; the movie and start time go into clip.json. 1600 clips x 4 frames:
  1.5 GB (as PNG frames ~32 GB).
- The frames are composed in memory whenever a clip is used (`compose_clip`: ffmpeg seeks into
  the movie, letterbox crop, cover scale, overlay, motion blur, colour, H.264 round trip):
  seg-pack, seg-crops, segment, and `brandmask compose` (Y4M to stdout, piped into run2).
- Movies: 80 SDR, non-animation titles from the Plex library (ml/plex_movies.py), 55 train /
  24 test (one listed file returned 404 and was dropped). Read through an sshfs mount of the
  NAS share (`~/mnt/plex`, key login as shoeless): Plex's HTTP server refused concurrent range
  requests (5xx; ~2.9 s per fetch serial), sshfs serves them in parallel (~0.5 s). seg-pack of
  6,400 frames: 8.7 min.
- `bg-ignore` (real branding in the movies -> ignore labels) exists but is off: its regions
  on movie frames were false positives (a lamp, a hand, glasses, a face) that stage 2 accepts
  as known brands even at 0.6, i.e. the hard negatives this round is for.

## s1_d: s1_c's recipe + 6,400 movie-background frames (best epoch 61 of 90)

Stage 1 alone (pixel precision vs gt_sil; instances found >= 50%):

| | s1_c precision | s1_d precision | s1_c found | s1_d found | <40 px s1_c / s1_d |
|---|---|---|---|---|---|
| eval2_fg | 31.7% | **56.6%** | 71.6% | **75.3%** | 51.9 / **58.8%** |
| cls_test_fg (800 clips) | 21.3% | **53.4%** | 69.1% | **70.9%** | 40.9 / **44.3%** |
| held-out movies (s1m_val_fg) | 18.1% | **38.2%** | 65.4% | **69.6%** | 31.1 / **40.7%** |
| eval_curved_fg | 64.9% | 65.3% | 87.1% | 88.2% | - |
| eval2_proc (procedural) | 41.0% | 30.9% | 66.1% | 66.1% | 30.2 / 34.9% |
| demo_long | 28.2% | **78.3%** | 66.5% | 61.3% | 34.6 / ... |

Logo-free footage: 4.35 -> **3.30** segments/frame, pixels masked 2.83 -> **0.67%**.

End to end (run2, stage2_c4 at t 0.3 / m 0.4):

| | s1_c | s1_d |
|---|---|---|
| held-out movies: leaked / recall | 29.8 / 41.1% | 29.2 / **43.5%** |
| held-out movies: masks off any logo | 624 | **285** |
| held-out movies: small logos leaked | 63.5% | **47.8%** |
| eval2_fg: leaked / recall | 7.7 / 48.7% | **7.4** / 48.7% |
| eval2_fg: masks off any logo | 376 | **285** |
| demo_long: leaked / recall | **18.7 / 51.4%** | 32.2 / 47.8% |

demo_long (5 clips, 15 logo tracks) regresses: stage 1 covers ESPN 100 -> 59%, Tencent Video
78 -> 33%, Nike (clip 2) 78 -> 61%. A threshold of 0.3 does not recover it (31.6% leaked) and
brings back false masks on eval2_fg (373).

Speed is unchanged by construction (same network).

Next: a closed-loop stage-2 round on s1_d's segments including movie backgrounds
(data/synth/c5m_train_fg, 1000 overlay clips, ready).

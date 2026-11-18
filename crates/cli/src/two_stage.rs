//! `brandmask run2`: the two-stage pipeline. Every frame: the stage-1 segmenter finds
//! "branding" pixels (brandmask-segment), segments are matched to the previous frame's tracks
//! by box overlap, the stage-2 classifier (brandmask-classify) labels new tracks and re-checks
//! old ones every few frames, the policy decides per track, and the GPU masker fills the
//! masked segments. No keyframes and no template matching.
//!
//! Output matches `brandmask run` (masks/, frames/ or masked.mp4, detections.jsonl,
//! timing.json), so `brandmask eval` and scripts/demo_compare.sh work on it unchanged.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::mem;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use image::{GrayImage, Luma, RgbImage};

use brandmask_classify::{BurnGpu, Classifier, Decision, Label};
use brandmask_core::geom::{convex_hull, pt, BBox};
use brandmask_core::raster::dilate;
use brandmask_core::timing::{format_breakdown, StageTimer};
use brandmask_core::frame::Frame;
use brandmask_core::video::{frame_name, open_source, FfmpegSink, PngDirSink, SourceOptions, VideoSink};
use brandmask_core::warp::{Geometry, Homography, Similarity};
use brandmask_gpu::{GpuContext, GpuFill, GpuFrameOps, GpuMasker, GpuRgb, MaskJob, MaskPoly};
use brandmask_policy::log::{DetectionLog, DetectionRecord};
use brandmask_policy::{Action, Profile, Subject};
use brandmask_segment::{Segment, SegmentConfig, Segmenter};

use crate::classify::ClassifyOptions;

pub struct TwoStageOptions {
    pub fps: f64,
    pub source: SourceOptions,
    pub write_frames: bool,
    pub video_out: bool,
    pub force: bool,
    pub segment: SegmentConfig,
    pub classify: ClassifyOptions,
    /// A track is re-classified after this many frames.
    pub reclassify_every: usize,
    /// Box IoU at or above which a segment continues a track.
    pub match_iou: f64,
    /// Frames a track survives without a matching segment.
    pub max_missing: usize,
    /// Mask margin around the segment, as a fraction of its longest side (at least 4 px).
    pub margin_frac: f64,
    /// Segments closer than this fraction of their height are merged (0 = off).
    pub merge_gap_frac: f32,
    /// Most crops classified per frame: new tracks first, then the stalest re-checks; the
    /// rest wait for later frames (keeps bursts of new tracks from spiking the frame time).
    pub max_classify_per_frame: usize,
}

/// Classifications kept per track; the track's label is the majority of these.
const HISTORY: usize = 3;
/// Classifier batch sizes: each call is padded up to one of these (repeating the last box),
/// so Burn compiles and autotunes its kernels once per size (warmed up at load) instead of
/// once per new crop count. Larger requests are split.
const BATCHES: [usize; 4] = [1, 4, 16, 64];

/// Classifies `boxes` in fixed-size batches (see [`BATCHES`]).
fn classify_padded(cls: &Classifier, rgb: &GpuRgb, boxes: &[BBox]) -> Result<Vec<Decision>> {
    let mut out = Vec::with_capacity(boxes.len());
    for chunk in boxes.chunks(BATCHES[BATCHES.len() - 1]) {
        let size = *BATCHES.iter().find(|&&b| b >= chunk.len()).unwrap_or(&BATCHES[BATCHES.len() - 1]);
        let mut padded = chunk.to_vec();
        padded.resize(size, chunk[chunk.len() - 1]);
        let mut d = cls.classify(rgb, &padded)?;
        d.truncate(chunk.len());
        out.extend(d);
    }
    Ok(out)
}
const FEATHER_PX: f32 = 2.0;

struct Track {
    id: u64,
    bbox: [f32; 4],
    last_seen: usize,
    classified_at: usize,
    history: Vec<Decision>,
}

impl Track {
    /// Majority label of the recent classifications (ties: the latest), with its mean
    /// probability; accepted when most of those agreeing classifications were accepted.
    fn verdict(&self) -> Option<(Decision, f32)> {
        let mut votes: HashMap<&str, (usize, f32, usize)> = HashMap::new();
        for d in &self.history {
            let e = votes.entry(d.name.as_str()).or_default();
            e.0 += 1;
            e.1 += d.prob;
            e.2 += d.accepted as usize;
        }
        let latest = self.history.last()?;
        let (name, &(n, p, acc)) = votes.iter().max_by_key(|(name, (n, _, _))| (*n, **name == latest.name.as_str()))?;
        let mut d = self.history.iter().rev().find(|d| d.name == *name)?.clone();
        d.accepted = acc * 2 > n;
        Some((d, p / n as f32))
    }
}

/// Gap between two boxes (0 when they overlap), in frame px.
fn box_gap(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let dx = (a[0] - b[2]).max(b[0] - a[2]).max(0.0);
    let dy = (a[1] - b[3]).max(b[1] - a[3]).max(0.0);
    dx.max(dy)
}

/// Merges segments that are pieces of one logo (letters of a wordmark, parts of a symbol):
/// boxes closer than `gap_frac` of the larger box height (at least `min_gap_px`) join, as do
/// their masks. One stage-1 logo often comes out as several segments; classifying the pieces
/// separately is both slower and much less accurate than classifying the whole logo.
fn merge_fragments(segs: Vec<Segment>, gap_frac: f32, min_gap_px: f32) -> Vec<Segment> {
    let n = segs.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (&segs[i].bbox, &segs[j].bbox);
            let h = (a[3] - a[1]).max(b[3] - b[1]);
            if box_gap(a, b) <= (gap_frac * h).max(min_gap_px) {
                let (ri, rj) = (root(&mut parent, i), root(&mut parent, j));
                parent[ri.max(rj)] = ri.min(rj);
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        let r = root(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    let mut keys: Vec<usize> = groups.keys().copied().collect();
    keys.sort_unstable();
    keys.into_iter()
        .map(|k| {
            let members = &groups[&k];
            if members.len() == 1 {
                return segs[members[0]].clone();
            }
            let cells = members.iter().fold([u32::MAX, u32::MAX, 0, 0], |c, &i| {
                let s = segs[i].cells;
                [c[0].min(s[0]), c[1].min(s[1]), c[2].max(s[2]), c[3].max(s[3])]
            });
            let bbox = members.iter().fold([f32::MAX, f32::MAX, f32::MIN, f32::MIN], |c, &i| {
                let s = segs[i].bbox;
                [c[0].min(s[0]), c[1].min(s[1]), c[2].max(s[2]), c[3].max(s[3])]
            });
            let cw = (cells[2] - cells[0]) as usize;
            let mut mask = vec![0u8; cw * (cells[3] - cells[1]) as usize];
            for &i in members {
                let s = &segs[i];
                let sw = (s.cells[2] - s.cells[0]) as usize;
                for (k, &v) in s.mask.iter().enumerate() {
                    if v > 0 {
                        let (x, y) = (s.cells[0] as usize + k % sw - cells[0] as usize, s.cells[1] as usize + k / sw - cells[1] as usize);
                        mask[y * cw + x] = 255;
                    }
                }
            }
            let area_cells: u32 = members.iter().map(|&i| segs[i].area_cells).sum();
            let area_px: f64 = members.iter().map(|&i| segs[i].area_px).sum();
            let mean_prob = members.iter().map(|&i| segs[i].mean_prob * segs[i].area_cells as f32).sum::<f32>() / area_cells.max(1) as f32;
            let max_prob = members.iter().map(|&i| segs[i].max_prob).fold(0.0, f32::max);
            Segment { bbox, cells, area_cells, area_px, mean_prob, max_prob, mask }
        })
        .collect()
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f64 {
    let (ix, iy) = ((a[2].min(b[2]) - a[0].max(b[0])).max(0.0), (a[3].min(b[3]) - a[1].max(b[1])).max(0.0));
    let inter = (ix * iy) as f64;
    let area = |r: &[f32; 4]| ((r[2] - r[0]) * (r[3] - r[1])) as f64;
    inter / (area(a) + area(b) - inter).max(1e-9)
}

/// Mask job for one segment: its convex hull (frame px) grown by `margin`, cut down to the
/// pixels within `margin` of the segment's own pixels (so concave shapes stay concave).
fn segment_job(seg: &Segment, scale: [f64; 2], margin: f64, w: u32, h: u32, fill: Option<GpuFill>, seed: u32) -> Option<MaskJob> {
    let [cx0, cy0, cx1, cy1] = seg.cells;
    let cw = (cx1 - cx0) as usize;
    let mut corners = Vec::new();
    for cy in 0..(cy1 - cy0) as usize {
        for cx in 0..cw {
            if seg.mask[cy * cw + cx] == 0 {
                continue;
            }
            let (x, y) = ((cx0 as usize + cx) as f64, (cy0 as usize + cy) as f64);
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                corners.push(pt((x + dx) * scale[0], (y + dy) * scale[1]));
            }
        }
    }
    let hull = convex_hull(&corners);
    if hull.len() < 3 {
        return None;
    }
    let pad = margin.ceil() + 2.0;
    let x0 = ((seg.bbox[0] as f64 - pad).floor().max(0.0)) as u32;
    let y0 = ((seg.bbox[1] as f64 - pad).floor().max(0.0)) as u32;
    let x1 = ((seg.bbox[2] as f64 + pad).ceil().min(w as f64)) as u32;
    let y1 = ((seg.bbox[3] as f64 + pad).ceil().min(h as f64)) as u32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (rw, rh) = (x1 - x0, y1 - y0);
    // Segment pixels at frame resolution inside the ROI (nearest), grown by the margin.
    let inside = GrayImage::from_fn(rw, rh, |x, y| {
        let cx = ((x0 + x) as f64 / scale[0]).floor() as i64 - cx0 as i64;
        let cy = ((y0 + y) as f64 / scale[1]).floor() as i64 - cy0 as i64;
        let on = cx >= 0 && cy >= 0 && (cx as usize) < cw && (cy as u32) < cy1 - cy0 && seg.mask[cy as usize * cw + cx as usize] > 0;
        Luma([if on { 255 } else { 0 }])
    });
    let grown = dilate(&inside, margin);
    let exclude: Vec<u8> = grown.as_raw().iter().map(|&v| if v >= 128 { 0 } else { 255 }).collect();
    Some(MaskJob {
        roi: [x0, y0, rw, rh],
        polys: vec![MaskPoly { pts: hull.iter().map(|p| [p.x as f32, p.y as f32]).collect(), margin: margin as f32 }],
        rects: Vec::new(),
        exclude: Some(exclude),
        alpha_box: [x0, y0, x1 - 1, y1 - 1],
        fill,
        seed,
    })
}

/// Policy for one track's verdict: (masked?, brand for the log, matching rule).
fn decide(profile: &Profile, verdict: Option<&(Decision, f32)>, time_s: f64) -> (bool, String, Option<usize>) {
    let Some((d, _)) = verdict else { return (false, "unclassified".into(), None) };
    match d.label {
        Label::Group(_) if d.accepted => {
            let groups = [d.name.as_str()];
            let dec = profile.decide_subject(&Subject { brand: d.brand.as_deref(), variant: None, groups: &groups }, time_s);
            (dec.action.masks(), d.brand.clone().unwrap_or_else(|| d.name.clone()), dec.rule)
        }
        // Branding the classifier does not know: the profile's default.
        Label::UnknownBranding => {
            let dec = profile.decide_subject(&Subject { brand: None, variant: None, groups: &[] }, time_s);
            (dec.action.masks(), "unknown-branding".into(), dec.rule)
        }
        // Look-alike, or a brand guess below the reject threshold: left alone.
        _ => (false, "not-branding".into(), None),
    }
}

/// GPU context and networks for `run2`, loaded and warmed up once per process and shared by
/// every input: Burn keeps each registered device's runtime for the life of the process, so a
/// context per input leaked a few hundred MB per clip (killed by the OOM killer on eval2_fg).
pub struct TwoStageModels {
    ops: GpuFrameOps,
    segmenter: Segmenter,
    _gpu: BurnGpu,
    cls: Classifier,
    masker: GpuMasker,
    /// Wall-clock time of loading and warming up, in ms.
    pub load_ms: f64,
}

impl TwoStageModels {
    pub fn load(opts: &TwoStageOptions, log: &mut dyn FnMut(&str)) -> Result<TwoStageModels> {
        let t_load = Instant::now();
        let ctx = Arc::new(GpuContext::new()?);
        let ops = GpuFrameOps::new(ctx.clone());
        let segmenter = Segmenter::new(ctx.clone(), opts.segment.clone())?;
        let gpu = BurnGpu::new(ctx.clone())?;
        let mut cls = Classifier::load(&gpu, &opts.classify.model)?;
        cls.set_level(&opts.classify.level_config(opts.classify.level))?;
        let masker = GpuMasker::new(ctx.clone(), FEATHER_PX);
        // Warm-up: compile / autotune the networks for every batch size before any clock runs.
        let t_warm = Instant::now();
        let probe = ops.upload_rgb(&RgbImage::new(256, 256));
        let b = BBox { x0: 64.0, y0: 64.0, x1: 160.0, y1: 160.0 };
        for &n in &BATCHES {
            cls.classify(&probe, &vec![b; n])?;
        }
        segmenter.segment(&probe)?;
        log(&format!("warm-up {:.0} ms", t_warm.elapsed().as_secs_f64() * 1000.0));
        Ok(TwoStageModels { ops, segmenter, _gpu: gpu, cls, masker, load_ms: t_load.elapsed().as_secs_f64() * 1000.0 })
    }
}

pub fn run_two_stage(models: &TwoStageModels, input: &Path, out: &Path, profile: &Profile, opts: &TwoStageOptions, log: &mut dyn FnMut(&str)) -> Result<()> {
    if out.join("DONE").exists() && !opts.force {
        log(&format!("{} already done, skipping", out.display()));
        return Ok(());
    }
    fs::create_dir_all(out.join("masks"))?;
    let t_clip = Instant::now();
    let TwoStageModels { ops, segmenter, cls, masker, .. } = models;
    let mut src = open_source(input, opts.fps, &opts.source)?;
    let info = src.info();
    let (w, h) = (info.width, info.height);
    let fps = if info.fps > 0.0 { info.fps } else { opts.fps };
    let mut sink: Option<Box<dyn VideoSink>> = if !opts.write_frames {
        None
    } else if opts.video_out {
        Some(Box::new(FfmpegSink::create(&out.join("masked.mp4"), w, h, fps, 18)?))
    } else {
        Some(Box::new(PngDirSink::create(&out.join("frames"))?))
    };
    let mut dlog = DetectionLog::create(&out.join("detections.jsonl"))?;
    // Every segment with its track's verdict (masked or not), for analysis.
    let mut slog = BufWriter::new(File::create(out.join("segments.jsonl"))?);
    let timer = StageTimer::default();
    let mut tracks: Vec<Track> = Vec::new();
    let mut next_id = 1u64;
    let mut per_frame_ms = Vec::new();
    let mut frame = Frame::default();
    let mut idx = 0usize;
    let mut classified = 0usize;
    log(&format!("two-stage: {}x{}, classifier level {}, reclassify every {} frames", w, h, cls.grouping().level, opts.reclassify_every));
    loop {
        let t0 = Instant::now();
        if !timer.time("decode", || src.read_frame(&mut frame))? {
            break;
        }
        let rgb = timer.time("upload", || ops.upload_frame(&frame.view()?))?;
        let mut seg = timer.time("segment", || segmenter.segment(&rgb))?;
        if opts.merge_gap_frac > 0.0 {
            seg.segments = merge_fragments(mem::take(&mut seg.segments), opts.merge_gap_frac, 6.0);
        }
        // Match segments to tracks (greedy, best IoU first).
        let t_track = Instant::now();
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (si, s) in seg.segments.iter().enumerate() {
            for (ti, t) in tracks.iter().enumerate() {
                let o = iou(&s.bbox, &t.bbox);
                if o >= opts.match_iou {
                    pairs.push((o, si, ti));
                }
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut seg_track: Vec<Option<usize>> = vec![None; seg.segments.len()];
        let mut used = vec![false; tracks.len()];
        for (_, si, ti) in pairs {
            if seg_track[si].is_none() && !used[ti] {
                seg_track[si] = Some(ti);
                used[ti] = true;
            }
        }
        for (si, s) in seg.segments.iter().enumerate() {
            let ti = match seg_track[si] {
                Some(ti) => ti,
                None => {
                    tracks.push(Track { id: next_id, bbox: s.bbox, last_seen: idx, classified_at: usize::MAX, history: Vec::new() });
                    next_id += 1;
                    tracks.len() - 1
                }
            };
            seg_track[si] = Some(ti);
            tracks[ti].bbox = s.bbox;
            tracks[ti].last_seen = idx;
        }
        timer.add("track", t_track.elapsed().as_secs_f64() * 1000.0);
        // Classify new tracks and those due for a re-check.
        let mut due: Vec<(usize, usize)> = (0..seg.segments.len())
            .filter_map(|si| {
                let t = &tracks[seg_track[si].unwrap()];
                let age = if t.classified_at == usize::MAX { usize::MAX } else { idx - t.classified_at };
                (age >= opts.reclassify_every).then_some((age, si))
            })
            .collect();
        due.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        due.truncate(opts.max_classify_per_frame.max(1));
        let due: Vec<usize> = due.into_iter().map(|(_, si)| si).collect();
        if !due.is_empty() {
            let boxes: Vec<BBox> = due.iter().map(|&si| {
                let b = seg.segments[si].bbox;
                BBox { x0: b[0] as f64, y0: b[1] as f64, x1: b[2] as f64, y1: b[3] as f64 }
            }).collect();
            let decisions = timer.time("classify", || classify_padded(&cls, &rgb, &boxes))?;
            classified += decisions.len();
            for (&si, d) in due.iter().zip(decisions) {
                let t = &mut tracks[seg_track[si].unwrap()];
                t.history.push(d);
                if t.history.len() > HISTORY {
                    t.history.remove(0);
                }
                t.classified_at = idx;
            }
        }
        // Policy, masks, log.
        let time_s = idx as f64 / fps;
        let mut jobs = Vec::new();
        for (si, s) in seg.segments.iter().enumerate() {
            let t = &tracks[seg_track[si].unwrap()];
            let verdict = t.verdict();
            let (masked, brand, rule) = decide(profile, verdict.as_ref(), time_s);
            let margin = (opts.margin_frac * (s.bbox[2] - s.bbox[0]).max(s.bbox[3] - s.bbox[1]) as f64).max(4.0);
            let job = if masked { segment_job(s, seg.scale, margin, w, h, Some(profile.fill.gpu()), (t.id as u32) ^ (idx as u32).wrapping_mul(2654435761)) } else { None };
            let bbox = job.as_ref().map(|j| [j.alpha_box[0] as f64, j.alpha_box[1] as f64, (j.alpha_box[2] + 1) as f64, (j.alpha_box[3] + 1) as f64]);
            dlog.write(&DetectionRecord {
                frame: idx,
                time_s,
                track_id: t.id,
                brand,
                variant: String::new(),
                action: if masked { Action::Mask } else { Action::Allow },
                rule,
                score: verdict.as_ref().map_or(0.0, |v| v.1 as f64),
                inliers: 0,
                geometry: Geometry::Homography(Homography::from_similarity(&Similarity { scale: 1.0, angle: 0.0, tx: s.bbox[0] as f64, ty: s.bbox[1] as f64 })),
                hulls: Vec::new(),
                bbox: bbox.or(Some([s.bbox[0] as f64, s.bbox[1] as f64, s.bbox[2] as f64, s.bbox[3] as f64])).filter(|_| masked),
                indented: false,
                source: if t.classified_at == idx { "classify".into() } else { "track".into() },
            })?;
            serde_json::to_writer(&mut slog, &serde_json::json!({
                "frame": idx, "track": t.id, "bbox": s.bbox, "area_px": s.area_px, "mean_prob": s.mean_prob,
                "label": verdict.as_ref().map(|v| v.0.name.clone()), "prob": verdict.as_ref().map(|v| v.1),
                "accepted": verdict.as_ref().map(|v| v.0.accepted), "masked": masked,
            }))?;
            slog.write_all(b"\n")?;
            jobs.extend(job);
        }
        tracks.retain(|t| idx - t.last_seen <= opts.max_missing);
        let (mask, out_frame) = timer.time("mask.gpu", || masker.render(&rgb, &jobs, sink.is_some()))?;
        per_frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        timer.time("write", || -> Result<()> {
            mask.save(out.join("masks").join(frame_name(idx)))?;
            if let (Some(s), Some(f)) = (sink.as_mut(), out_frame.as_ref()) {
                s.write(f)?;
            }
            Ok(())
        })?;
        idx += 1;
    }
    if let Some(s) = sink {
        timer.time("write", || s.finish())?;
    }
    dlog.flush()?;
    slog.flush()?;
    let total = t_clip.elapsed().as_secs_f64() * 1000.0;
    let stages = timer.snapshot();
    let n = idx.max(1) as f64;
    fs::write(
        out.join("timing.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "frames": idx, "keyframes": 0, "frame_size": [w, h], "mode": "two-stage", "total_ms": total + models.load_ms, "load_ms": models.load_ms, "total_includes": "model load + warm-up (once per process, shared by its inputs), decode, upload, segment, classify, mask, write (wall clock)", "per_frame_ms": per_frame_ms, "classified_crops": classified, "stages": stages }))?,
    )?;
    fs::write(out.join("DONE"), b"")?;
    let loop_ms: f64 = per_frame_ms.iter().sum();
    log(&format!("{}: {} frames at {}x{}, {:.1} ms/frame in the frame loop ({:.1} ms/frame incl. model load), {} crops classified", out.display(), idx, w, h, loop_ms / n, (total + models.load_ms) / n, classified));
    log(&format!("  stage busy time per frame: {}", format_breakdown(&stages, n)));
    Ok(())
}

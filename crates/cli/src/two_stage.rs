//! `brandmask run2`: the two-stage pipeline. Every frame: the stage-1 segmenter finds
//! "branding" pixels (brandmask-segment), segments are matched to the previous frame's tracks
//! by box overlap, the stage-2 classifier (brandmask-classify) labels new tracks and re-checks
//! old ones every few frames, the policy decides per track, and the GPU masker fills the
//! masked segments. No keyframes and no template matching.
//!
//! A track masked for a few frames in a row is *locked* (flow modes, [`TrackMode`]): it stays
//! masked without re-classification, its mask follows the logo by optical flow while the
//! segmenter misses it, until it leaves the frame or the flow loses it (crate::flow_lock).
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
use brandmask_core::video::{frame_name, open_source, FfmpegSink, PngDirSink, SourceOptions, VideoSink, VideoSource};
#[cfg(doc)]
use brandmask_core::video::MemorySource;
use brandmask_core::warp::{Geometry, Homography, Similarity, Warp};
use brandmask_gpu::{GpuBlockMatcher, GpuContext, GpuFill, GpuFrameOps, GpuGray, GpuMasker, GpuRgb, MaskJob, MaskPoly};
use brandmask_track::tracker::TrackFrame;
use brandmask_track::{Carried, Tracker, TrackerConfig};
use brandmask_policy::log::{DetectionLog, DetectionRecord};
use brandmask_policy::{Action, Profile, Subject};
use brandmask_segment::{merge_fragments, Segment, SegmentConfig, Segmenter, MERGE_MIN_GAP_PX};

use crate::classify::ClassifyOptions;
use crate::flow_lock::{job_polys, plausible_acc, region_method, to_frame, warp_job, ModeSwitch, TrackMode, TrackModel};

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
    /// Masked segments with the same verdict at most this fraction of the smaller one's short
    /// side apart share one hull (pieces of one logo; 0 = one hull per segment).
    pub group_gap_frac: f64,
    /// The hull is cut where it is farther than this fraction of the logo's short side from
    /// every segment pixel (occluded parts); smaller = closer to the segment's shape.
    pub hull_fill_frac: f64,
    /// A masked track the segmenter misses keeps its mask (moved by block matching) for up to
    /// this many consecutive frames (0 = off).
    pub carry_frames: usize,
    /// Carry only when the best block match differs from the previous frame by at most this
    /// mean absolute difference (gray levels, 0-255); above it the view changed (cut, heavy
    /// motion) and the mask is dropped.
    pub carry_max_mad: f32,
    /// A track the policy masked stays masked this many frames after its decision flips.
    pub mask_hold: usize,
    /// Only tracks masked in at least this many consecutive frames are carried (stage-1 false
    /// positives come and go frame to frame; real logos are stable).
    pub carry_min_streak: usize,
    /// Most crops classified per frame: new tracks first, then the stalest re-checks; the
    /// rest wait for later frames (keeps bursts of new tracks from spiking the frame time).
    pub max_classify_per_frame: usize,
    /// Segments kept per frame: the ones with the highest peak probability; the rest are dropped this
    /// frame, not deferred (0 = all). The closed-loop operating point (decisions.md 3.19) was measured
    /// with the top 8.
    pub top_segments: usize,
    /// How masked tracks are followed between frames (flow modes lock them, see the module
    /// docs; `block` is the earlier block-matched carry).
    pub track_mode: TrackMode,
    /// Motion model of the flow paths.
    pub track_model: TrackModel,
    /// `auto` track mode: frame-time budget (ms) above which tracking drops to plain region flow.
    pub frame_budget_ms: f64,
    /// A locked track the segmenter misses is dropped after this many frames of untrusted flow
    /// (or of its mask being covered by another one) since the segmenter last saw it.
    pub track_lost: usize,
    /// Flow modes: a locked track the segmenter sees is classified again every this many frames
    /// (0 = never); `lock_unlock_strikes` "not branding" verdicts in a row unlock it, a different named
    /// brand relabels it.
    pub lock_recheck: usize,
    pub lock_unlock_strikes: usize,
    /// A track whose latest verdict is unknown branding is classified again every this many frames
    /// (it is never locked and its verdict is never carried: as it comes into focus the classifier
    /// can name the brand or reject it).
    pub unknown_reclassify: usize,
}

/// A locked track's mask: the mask of the last frame the segmenter saw it in (`anchor`), its
/// accumulated motion since (`acc`, frame px), and the flow state.
struct Lock {
    brand: String,
    anchor: MaskJob,
    anchor_frame: usize,
    acc: Homography,
    /// Frames since the segmenter last saw it with untrusted flow, or with its mask covered by
    /// another one.
    lost: usize,
    /// Last step's motion (tracking px): the prior of `region-kp`.
    prior: Option<Homography>,
    /// Points carried between steps (`region-kp`).
    carried: Carried,
    /// Re-checks in a row that said "not branding".
    strikes: usize,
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
/// Width of the gray frames block matching runs on (a quarter of 2560).
const MOTION_W: u32 = 640;
/// Block-matching search radius in those frames' pixels (x4 at 2560 wide: ±48 px per frame).
const CARRY_SEARCH_PX: u32 = 12;

/// IoU of two inclusive pixel boxes.
fn box_iou(a: &[u32; 4], b: &[u32; 4]) -> f64 {
    let ix = (a[2].min(b[2]) as i64 - a[0].max(b[0]) as i64 + 1).max(0);
    let iy = (a[3].min(b[3]) as i64 - a[1].max(b[1]) as i64 + 1).max(0);
    let area = |r: &[u32; 4]| (r[2] as i64 - r[0] as i64 + 1) * (r[3] as i64 - r[1] as i64 + 1);
    let inter = ix * iy;
    inter as f64 / (area(a) + area(b) - inter).max(1) as f64
}

/// `job` moved by (sx, sy) frame px, its ROI (and exclude mask) cropped to the frame; None when
/// nothing of it is left inside.
fn shift_job(job: &MaskJob, sx: i64, sy: i64, w: u32, h: u32) -> Option<MaskJob> {
    let [rx, ry, rw, rh] = job.roi;
    let (nx0, ny0) = (rx as i64 + sx, ry as i64 + sy);
    let (cx0, cy0) = (nx0.max(0), ny0.max(0));
    let (cx1, cy1) = ((nx0 + rw as i64).min(w as i64), (ny0 + rh as i64).min(h as i64));
    if cx1 <= cx0 || cy1 <= cy0 {
        return None;
    }
    let (cw, ch) = ((cx1 - cx0) as u32, (cy1 - cy0) as u32);
    let exclude = job.exclude.as_ref().map(|e| {
        let mut out = Vec::with_capacity((cw * ch) as usize);
        for y in 0..ch {
            let sy_ = (cy0 - ny0) as u32 + y;
            let row = (sy_ * rw) as usize;
            let sx0 = (cx0 - nx0) as usize;
            out.extend_from_slice(&e[row + sx0..row + sx0 + cw as usize]);
        }
        out
    });
    let mv = |v: u32, d: i64, lim: u32| (v as i64 + d).clamp(0, lim as i64 - 1) as u32;
    let ab = job.alpha_box;
    let alpha_box = [mv(ab[0], sx, w).max(cx0 as u32), mv(ab[1], sy, h).max(cy0 as u32), mv(ab[2], sx, w).min(cx1 as u32 - 1), mv(ab[3], sy, h).min(cy1 as u32 - 1)];
    Some(MaskJob {
        roi: [cx0 as u32, cy0 as u32, cw, ch],
        polys: job.polys.iter().map(|p| MaskPoly { pts: p.pts.iter().map(|q| [q[0] + sx as f32, q[1] + sy as f32]).collect(), margin: p.margin }).collect(),
        rects: job.rects.iter().map(|r| [r[0] + sx as f32, r[1] + sy as f32, r[2] + sx as f32, r[3] + sy as f32]).collect(),
        exclude,
        alpha_box,
        fill: job.fill,
        seed: job.seed,
    })
}

struct Track {
    id: u64,
    bbox: [f32; 4],
    last_seen: usize,
    classified_at: usize,
    history: Vec<Decision>,
    /// The track's last mask (shared by its group) and the frame it was drawn in: carried
    /// forward, moved by block matching, while the segmenter misses the logo.
    last_job: Option<MaskJob>,
    last_job_frame: usize,
    /// Last frame the policy masked this track, and the brand it masked it as (decision hold).
    last_masked: Option<(usize, String)>,
    /// Consecutive frames (up to the last masked one) the track was masked with a segment.
    masked_streak: usize,
    /// Set once the track was masked `carry_min_streak` frames in a row (flow modes).
    lock: Option<Lock>,
}

impl Track {
    /// Majority label of the recent classifications (ties: the latest), with its mean
    /// probability; accepted when most of those agreeing classifications were accepted. Without
    /// `carry_unknown` (flow modes), a latest verdict of unknown branding stands alone.
    fn verdict(&self, carry_unknown: bool) -> Option<(Decision, f32)> {
        let mut votes: HashMap<&str, (usize, f32, usize)> = HashMap::new();
        for d in &self.history {
            let e = votes.entry(d.name.as_str()).or_default();
            e.0 += 1;
            e.1 += d.prob;
            e.2 += d.accepted as usize;
        }
        let latest = self.history.last()?;
        // Unknown branding is not carried: the latest classification alone decides (the next one, with
        // the logo in better view, may name the brand or reject it).
        if !carry_unknown && matches!(latest.label, Label::UnknownBranding) {
            return Some((latest.clone(), latest.prob));
        }
        let (name, &(n, p, acc)) = votes.iter().max_by_key(|(name, (n, _, _))| (*n, **name == latest.name.as_str()))?;
        let mut d = self.history.iter().rev().find(|d| d.name == *name)?.clone();
        d.accepted = acc * 2 > n;
        Some((d, p / n as f32))
    }
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f64 {
    let (ix, iy) = ((a[2].min(b[2]) - a[0].max(b[0])).max(0.0), (a[3].min(b[3]) - a[1].max(b[1])).max(0.0));
    let inter = (ix * iy) as f64;
    let area = |r: &[f32; 4]| ((r[2] - r[0]) * (r[3] - r[1])) as f64;
    inter / (area(a) + area(b) - inter).max(1e-9)
}

/// Mask job for a group of segments (pieces of one logo, see [`group_masked`]): the convex hull
/// of all their cells (frame px) grown by `margin`, minus what lies farther than `fill` from
/// every segment pixel. With `fill` a good fraction of the logo's size, letter gaps and counters
/// are inside (a solid hull: a blurred wordmark stays unreadable), while a region hidden by an
/// occluder, far from the visible pixels, is cut out (the hull is indented there).
#[allow(clippy::too_many_arguments)]
fn group_job(segs: &[&Segment], scale: [f64; 2], margin: f64, fill: f64, w: u32, h: u32, fill_mode: Option<GpuFill>, seed: u32) -> Option<MaskJob> {
    let mut corners = Vec::new();
    let mut bb = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for seg in segs {
        let [cx0, cy0, cx1, _] = seg.cells;
        let cw = (cx1 - cx0) as usize;
        for (k, &v) in seg.mask.iter().enumerate() {
            if v == 0 {
                continue;
            }
            let (x, y) = ((cx0 as usize + k % cw) as f64, (cy0 as usize + k / cw) as f64);
            for (dx, dy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                corners.push(pt((x + dx) * scale[0], (y + dy) * scale[1]));
            }
        }
        for i in 0..2 {
            bb[i] = bb[i].min(seg.bbox[i]);
            bb[i + 2] = bb[i + 2].max(seg.bbox[i + 2]);
        }
    }
    let hull = convex_hull(&corners);
    if hull.len() < 3 {
        return None;
    }
    let pad = margin.ceil() + 2.0;
    let x0 = ((bb[0] as f64 - pad).floor().max(0.0)) as u32;
    let y0 = ((bb[1] as f64 - pad).floor().max(0.0)) as u32;
    let x1 = ((bb[2] as f64 + pad).ceil().min(w as f64)) as u32;
    let y1 = ((bb[3] as f64 + pad).ceil().min(h as f64)) as u32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (rw, rh) = (x1 - x0, y1 - y0);
    // Segment pixels at frame resolution inside the ROI (nearest), grown by `fill`.
    let mut inside = GrayImage::new(rw, rh);
    for seg in segs {
        let [cx0, cy0, cx1, cy1] = seg.cells;
        let cw = (cx1 - cx0) as usize;
        let fx0 = ((cx0 as f64 * scale[0]).floor() as i64 - x0 as i64).max(0) as u32;
        let fy0 = ((cy0 as f64 * scale[1]).floor() as i64 - y0 as i64).max(0) as u32;
        let fx1 = (((cx1 as f64 * scale[0]).ceil() as i64 - x0 as i64).max(0) as u32).min(rw);
        let fy1 = (((cy1 as f64 * scale[1]).ceil() as i64 - y0 as i64).max(0) as u32).min(rh);
        for y in fy0..fy1 {
            for x in fx0..fx1 {
                let cx = ((x0 + x) as f64 / scale[0]).floor() as i64 - cx0 as i64;
                let cy = ((y0 + y) as f64 / scale[1]).floor() as i64 - cy0 as i64;
                if cx >= 0 && cy >= 0 && (cx as usize) < cw && (cy as u32) < cy1 - cy0 && seg.mask[cy as usize * cw + cx as usize] > 0 {
                    inside.put_pixel(x, y, Luma([255]));
                }
            }
        }
    }
    let grown = dilate(&inside, fill.max(margin));
    let exclude: Vec<u8> = grown.as_raw().iter().map(|&v| if v >= 128 { 0 } else { 255 }).collect();
    Some(MaskJob {
        roi: [x0, y0, rw, rh],
        polys: vec![MaskPoly { pts: hull.iter().map(|p| [p.x as f32, p.y as f32]).collect(), margin: margin as f32 }],
        rects: Vec::new(),
        exclude: Some(exclude),
        alpha_box: [x0, y0, x1 - 1, y1 - 1],
        fill: fill_mode,
        seed,
    })
}

/// Groups of masked segments that are pieces of one logo: same verdict (`keys`, e.g. the brand,
/// or unknown branding) and boxes at most `gap_frac` x the smaller segment's short side apart
/// (letters of a wordmark the segmenter split). Grouping happens after classification and only
/// shapes the mask; it does not merge what is classified. Returns groups of indices into `boxes`.
fn group_masked(boxes: &[[f32; 4]], keys: &[Option<String>], gap_frac: f64) -> Vec<Vec<usize>> {
    let n = boxes.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], i: usize) -> usize {
        let mut r = i;
        while p[r] != r {
            r = p[r];
        }
        let mut j = i;
        while p[j] != r {
            let nx = p[j];
            p[j] = r;
            j = nx;
        }
        r
    }
    let short = |b: &[f32; 4]| (b[2] - b[0]).min(b[3] - b[1]) as f64;
    for i in 0..n {
        let Some(ki) = &keys[i] else { continue };
        for j in (i + 1)..n {
            if keys[j].as_ref() != Some(ki) {
                continue;
            }
            let (a, b) = (&boxes[i], &boxes[j]);
            let gx = (a[0].max(b[0]) - a[2].min(b[2])).max(0.0) as f64;
            let gy = (a[1].max(b[1]) - a[3].min(b[3])).max(0.0) as f64;
            if gap_frac > 0.0 && gx.max(gy) <= gap_frac * short(a).min(short(b)) {
                let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
                parent[ri] = rj;
            }
        }
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        if keys[i].is_some() {
            let r = find(&mut parent, i);
            groups.entry(r).or_default().push(i);
        }
    }
    let mut out: Vec<Vec<usize>> = groups.into_values().collect();
    out.sort();
    out
}

/// One flow step (previous frame -> this one) of every locked track: accumulates each lock's
/// motion and moves the track's box (so the segment matching sees it where it is now).
/// Tracks of one group share one mask: it is measured once.
#[allow(clippy::too_many_arguments)]
fn step_locks(tracker: &Tracker, mode: TrackMode, model: TrackModel, prev: &TrackFrame, cur: &TrackFrame, tracks: &mut [Track], f: f64, rng: &mut brandmask_core::rng::Rng) -> Result<()> {
    let kp = mode == TrackMode::RegionKp;
    // One mask per distinct (anchor, anchor frame): the first locked track owning it.
    let mut owners: Vec<usize> = Vec::new();
    let mut owner_of: Vec<Option<usize>> = vec![None; tracks.len()];
    for ti in 0..tracks.len() {
        let (Some(l), Some(_)) = (&tracks[ti].lock, &tracks[ti].last_job) else { continue };
        let k = owners.iter().position(|&o| {
            let lo = tracks[o].lock.as_ref().unwrap();
            lo.anchor_frame == l.anchor_frame && lo.anchor.roi == l.anchor.roi
        });
        owner_of[ti] = Some(match k {
            Some(k) => k,
            None => {
                owners.push(ti);
                owners.len() - 1
            }
        });
    }
    if owners.is_empty() {
        return Ok(());
    }
    // Masks in the previous frame, at tracking resolution.
    let masks: Vec<Vec<Vec<brandmask_core::geom::Pt>>> = owners
        .iter()
        .map(|&o| job_polys(tracks[o].last_job.as_ref().unwrap()).into_iter().map(|p| p.into_iter().map(|q| pt(q.x / f, q.y / f)).collect()).collect())
        .collect();
    let priors: Vec<Homography> = owners.iter().map(|&o| tracks[o].lock.as_ref().unwrap().prior.unwrap_or_else(Homography::identity)).collect();
    let mut carried: Vec<Carried> = owners.iter().map(|&o| if kp { tracks[o].lock.as_ref().unwrap().carried.clone() } else { Carried::default() }).collect();
    let steps = tracker.step(&region_method(model), prev, cur, &masks, kp.then_some(&priors[..]), if kp { Some(&mut carried[..]) } else { None }, rng)?;
    for ti in 0..tracks.len() {
        let Some(k) = owner_of[ti] else { continue };
        let r = &steps[k];
        let hf = to_frame(&r.h, f);
        let t = &mut tracks[ti];
        let l = t.lock.as_mut().unwrap();
        l.carried = if kp { carried[k].clone() } else { Carried::default() };
        if !r.ok {
            // Untrusted (occluder, blur, coasting on the prior): the mask holds still. Applying
            // a coasted motion compounds it frame after frame.
            l.lost += 1;
            continue;
        }
        let acc = hf.compose(&l.acc);
        if !plausible_acc(&acc, &l.anchor) {
            // Drifted or blown up since the segmenter last saw it: the lock ends.
            t.lock = None;
            t.last_job = None;
            continue;
        }
        l.acc = acc;
        l.prior = Some(r.h);
        // The track's own box (its segment's, not the group's), moved.
        let b = t.bbox;
        let c = [pt(b[0] as f64, b[1] as f64), pt(b[2] as f64, b[1] as f64), pt(b[0] as f64, b[3] as f64), pt(b[2] as f64, b[3] as f64)].map(|p| hf.map(&p));
        if c.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
            t.bbox = [
                c.iter().map(|p| p.x).fold(f64::INFINITY, f64::min) as f32,
                c.iter().map(|p| p.y).fold(f64::INFINITY, f64::min) as f32,
                c.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max) as f32,
                c.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max) as f32,
            ];
        }
    }
    Ok(())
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
    motion: GpuBlockMatcher,
    segmenter: Segmenter,
    _gpu: BurnGpu,
    cls: Classifier,
    masker: GpuMasker,
    tracker: Tracker,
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
        let motion = GpuBlockMatcher::new(ctx.clone());
        let tracker = Tracker::new(ctx.clone(), TrackerConfig::default());
        // Warm-up before any clock runs: compile / autotune the networks for every batch size,
        // and compile our kernels (CubeCL compiles a kernel at its first launch).
        let t_warm = Instant::now();
        ops.warm_up()?;
        motion.warm_up()?;
        masker.warm_up()?;
        tracker.warm_up()?;
        let probe = ops.upload_rgb(&RgbImage::new(256, 256));
        let b = BBox { x0: 64.0, y0: 64.0, x1: 160.0, y1: 160.0 };
        cls.warm_up_crops(&probe)?;
        for &n in &BATCHES {
            cls.classify(&probe, &vec![b; n])?;
        }
        segmenter.segment(&probe)?;
        log(&format!("warm-up {:.0} ms; crop deskew {}", t_warm.elapsed().as_secs_f64() * 1000.0, if cls.deskew().is_some() { "on" } else { "off" }));
        Ok(TwoStageModels { ops, motion, segmenter, _gpu: gpu, cls, masker, tracker, load_ms: t_load.elapsed().as_secs_f64() * 1000.0 })
    }
}

pub fn run_two_stage(models: &TwoStageModels, input: &Path, out: &Path, profile: &Profile, opts: &TwoStageOptions, log: &mut dyn FnMut(&str)) -> Result<()> {
    if out.join("DONE").exists() && !opts.force {
        log(&format!("{} already done, skipping", out.display()));
        return Ok(());
    }
    let src = open_source(input, opts.fps, &opts.source)?;
    run_two_stage_on(models, src, out, profile, opts, log)
}

/// [`run_two_stage`] on an open source (e.g. frames in memory, [`MemorySource`]).
pub fn run_two_stage_on(models: &TwoStageModels, mut src: Box<dyn VideoSource>, out: &Path, profile: &Profile, opts: &TwoStageOptions, log: &mut dyn FnMut(&str)) -> Result<()> {
    fs::create_dir_all(out.join("masks"))?;
    let t_clip = Instant::now();
    let TwoStageModels { ops, segmenter, cls, masker, tracker, .. } = models;
    let flow = opts.track_mode.uses_flow();
    let mut switch = ModeSwitch::new(opts.track_mode, opts.frame_budget_ms);
    let mut prev_tf: Option<TrackFrame> = None;
    let mut flow_rng = brandmask_core::rng::Rng::new(1);
    let mut kp_frames = 0usize;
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
    let mut prev_small: Option<GpuGray> = None;
    let mut next_id = 1u64;
    let mut per_frame_ms = Vec::new();
    let mut frame = Frame::default();
    let mut idx = 0usize;
    let mut classified = 0usize;
    let mass = cls.branding_mass().map_or("off".to_string(), |m| format!("{m}"));
    let rule = match cls.head.not_branding_bias {
        Some(b) => format!("biased argmax (not-branding bias {b})"),
        None => format!("reject threshold {}", cls.threshold()),
    };
    log(&format!("two-stage: {}x{}, classifier level {}, {rule}, branding mass {mass}, reclassify every {} frames, tracking {:?}", w, h, cls.grouping().level, opts.reclassify_every, opts.track_mode));
    loop {
        let t0 = Instant::now();
        if !timer.time("decode", || src.read_frame(&mut frame))? {
            break;
        }
        let rgb = timer.time("upload", || ops.upload_frame(&frame.view()?))?;
        // A quarter-size gray copy for block matching (carry-forward).
        let small = timer.time("motion.prep", || -> Result<GpuGray> {
            let g = ops.gray(&rgb);
            ops.downscale(&g, (w as f64 / MOTION_W as f64).max(1.0))
        })?;
        let mut seg = timer.time("segment", || segmenter.segment(&rgb))?;
        if opts.merge_gap_frac > 0.0 {
            seg.segments = merge_fragments(mem::take(&mut seg.segments), opts.merge_gap_frac, MERGE_MIN_GAP_PX);
        }
        if opts.top_segments > 0 && seg.segments.len() > opts.top_segments {
            seg.segments.sort_by(|a, b| b.max_prob.total_cmp(&a.max_prob).then(b.area_cells.cmp(&a.area_cells)));
            seg.segments.truncate(opts.top_segments);
        }
        // Flow: move every locked track's mask (and box, for matching) to this frame.
        let small_w = small.w;
        let f = w as f64 / small_w as f64;
        let mode = switch.current();
        let mut small = Some(small);
        let cur_tf = if flow {
            let t_flow = Instant::now();
            let tf = tracker.prepare(small.take().unwrap(), true);
            if let Some(prev) = &prev_tf {
                kp_frames += (mode == TrackMode::RegionKp) as usize;
                step_locks(tracker, mode, opts.track_model, prev, &tf, &mut tracks, f, &mut flow_rng)?;
            }
            timer.add("flow", t_flow.elapsed().as_secs_f64() * 1000.0);
            Some(tf)
        } else {
            None
        };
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
                    tracks.push(Track { id: next_id, bbox: s.bbox, last_seen: idx, classified_at: usize::MAX, history: Vec::new(), last_job: None, last_job_frame: 0, last_masked: None, masked_streak: 0, lock: None });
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
                if t.lock.is_some() {
                    // Locked: masked until it leaves the frame, re-checked every lock_recheck frames.
                    return (opts.lock_recheck > 0 && age >= opts.lock_recheck).then_some((age, si));
                }
                let unknown = flow && t.history.last().is_some_and(|d| matches!(d.label, Label::UnknownBranding));
                let every = if unknown { opts.unknown_reclassify.max(1) } else { opts.reclassify_every };
                (age >= every).then_some((age, si))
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
                t.classified_at = idx;
                if let Some(l) = &mut t.lock {
                    match d.label {
                        Label::NotBranding => {
                            l.strikes += 1;
                            if l.strikes >= opts.lock_unlock_strikes.max(1) {
                                // Unlocked: the track starts over from this verdict, with no hold.
                                t.lock = None;
                                t.history = vec![d];
                                t.last_masked = None;
                                t.masked_streak = 0;
                                continue;
                            }
                        }
                        Label::Group(_) if d.accepted => {
                            l.strikes = 0;
                            l.brand = d.brand.clone().unwrap_or_else(|| d.name.clone());
                        }
                        _ => l.strikes = 0,
                    }
                }
                t.history.push(d);
                if t.history.len() > HISTORY {
                    t.history.remove(0);
                }
            }
        }
        // Policy, then masks: masked pieces of one logo share one hull (group_masked, group_job).
        let time_s = idx as f64 / fps;
        let decisions: Vec<(bool, String, Option<usize>)> = seg
            .segments
            .iter()
            .enumerate()
            .map(|(si, _)| {
                let t = &tracks[seg_track[si].unwrap()];
                if let Some(l) = &t.lock {
                    return (true, l.brand.clone(), None);
                }
                let d = decide(profile, t.verdict(!flow).as_ref(), time_s);
                // Decision hold: a track masked within the last `mask_hold` frames stays masked
                // (a single reclassification flip does not make the logo pop out).
                match (&d, &t.last_masked) {
                    ((false, _, _), Some((f, brand))) if idx - f <= opts.mask_hold && (!flow || brand != "unknown-branding") => (true, brand.clone(), None),
                    _ => d,
                }
            })
            .collect();
        let keys: Vec<Option<String>> = decisions.iter().map(|(m, b, _)| m.then(|| b.clone())).collect();
        let boxes: Vec<[f32; 4]> = seg.segments.iter().map(|s| s.bbox).collect();
        let mut jobs = Vec::new();
        let mut seg_box: Vec<Option<[f64; 4]>> = vec![None; seg.segments.len()];
        for g in group_masked(&boxes, &keys, opts.group_gap_frac) {
            let members: Vec<&Segment> = g.iter().map(|&si| &seg.segments[si]).collect();
            let (mut gb0, mut gb1) = ([f32::MAX; 2], [f32::MIN; 2]);
            for m in &members {
                gb0 = [gb0[0].min(m.bbox[0]), gb0[1].min(m.bbox[1])];
                gb1 = [gb1[0].max(m.bbox[2]), gb1[1].max(m.bbox[3])];
            }
            let (gw, gh) = ((gb1[0] - gb0[0]) as f64, (gb1[1] - gb0[1]) as f64);
            let margin = (opts.margin_frac * gw.max(gh)).max(4.0);
            let fill = opts.hull_fill_frac * gw.min(gh);
            let tid = tracks[seg_track[g[0]].unwrap()].id;
            if let Some(job) = group_job(&members, seg.scale, margin, fill, w, h, Some(profile.fill.gpu()), (tid as u32) ^ (idx as u32).wrapping_mul(2654435761)) {
                let b = [job.alpha_box[0] as f64, job.alpha_box[1] as f64, (job.alpha_box[2] + 1) as f64, (job.alpha_box[3] + 1) as f64];
                for &si in &g {
                    seg_box[si] = Some(b);
                    let t = &mut tracks[seg_track[si].unwrap()];
                    t.last_job = Some(job.clone());
                    t.last_job_frame = idx;
                    if t.last_masked.as_ref().is_some_and(|(f, _)| *f + 1 == idx) {
                        t.masked_streak += 1;
                    } else if t.last_masked.as_ref().is_none_or(|(f, _)| *f != idx) {
                        t.masked_streak = 1;
                    }
                    t.last_masked = Some((idx, decisions[si].1.clone()));
                    if flow {
                        match &mut t.lock {
                            // Seen again: re-anchor on the segmenter's mask.
                            Some(l) => {
                                l.anchor = job.clone();
                                l.anchor_frame = idx;
                                l.acc = Homography::identity();
                                l.lost = 0;
                            }
                            None if t.masked_streak >= opts.carry_min_streak && decisions[si].1 != "unknown-branding" => {
                                t.lock = Some(Lock { brand: decisions[si].1.clone(), anchor: job.clone(), anchor_frame: idx, acc: Homography::identity(), lost: 0, prior: None, carried: Carried::default(), strikes: 0 });
                            }
                            None => {}
                        }
                    }
                }
                jobs.push(job);
            }
        }
        for (si, s) in seg.segments.iter().enumerate() {
            let t = &tracks[seg_track[si].unwrap()];
            let verdict = t.verdict(!flow);
            let (masked, brand, rule) = decisions[si].clone();
            let bbox = seg_box[si];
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
        }
        // Carry-forward: masked tracks the segmenter missed this frame keep their last mask,
        // moved by the block-matched motion of its box, unless the match is poor (cut, heavy
        // change) or a current mask already covers the place.
        let t_carry = Instant::now();
        let mut carry: Vec<usize> = Vec::new();
        let mut carried_rois: Vec<[u32; 4]> = Vec::new();
        if flow {
            // Locked tracks the segmenter missed: their flow-moved mask, unless lost.
            for t in tracks.iter_mut() {
                let Some(l) = &mut t.lock else { continue };
                if t.last_seen == idx || l.anchor_frame == idx {
                    continue;
                }
                let Some(job) = warp_job(&l.anchor, &l.acc, w, h) else {
                    // Left the frame.
                    t.lock = None;
                    t.last_job = None;
                    continue;
                };
                if jobs.iter().any(|j| box_iou(&j.alpha_box, &job.alpha_box) >= 0.3) {
                    l.lost += 1;
                }
                if l.lost > opts.track_lost {
                    t.lock = None;
                    t.last_job = None;
                    continue;
                }
                t.last_job = Some(job.clone());
                t.last_job_frame = idx;
                if carried_rois.contains(&job.roi) || jobs.iter().any(|j| box_iou(&j.alpha_box, &job.alpha_box) >= 0.3) {
                    continue;
                }
                carried_rois.push(job.roi);
                let b = job.alpha_box;
                dlog.write(&DetectionRecord {
                    frame: idx,
                    time_s,
                    track_id: t.id,
                    brand: l.brand.clone(),
                    variant: String::new(),
                    action: Action::Mask,
                    rule: None,
                    score: 0.0,
                    inliers: 0,
                    geometry: Geometry::Homography(l.acc),
                    hulls: Vec::new(),
                    bbox: Some([b[0] as f64, b[1] as f64, (b[2] + 1) as f64, (b[3] + 1) as f64]),
                    indented: false,
                    source: "flow".into(),
                })?;
                jobs.push(job);
            }
        }
        for (ti, t) in tracks.iter().enumerate() {
            if flow {
                break;
            }
            let Some(job) = &t.last_job else { continue };
            if t.last_seen == idx || idx - t.last_seen > opts.carry_frames || t.last_job_frame + 1 != idx || t.masked_streak < opts.carry_min_streak || carried_rois.contains(&job.roi) {
                continue;
            }
            let covered = jobs.iter().any(|j| box_iou(&j.alpha_box, &job.alpha_box) >= 0.3);
            if !covered {
                carried_rois.push(job.roi);
                carry.push(ti);
            }
        }
        if let (Some(prev), Some(small), false) = (&prev_small, &small, carry.is_empty()) {
            let boxes: Vec<[u32; 4]> = carry.iter().map(|&ti| {
                let b = tracks[ti].last_job.as_ref().unwrap().alpha_box;
                [(b[0] as f64 / f) as u32, (b[1] as f64 / f) as u32, ((b[2] + 1) as f64 / f).ceil() as u32, ((b[3] + 1) as f64 / f).ceil() as u32]
            }).collect();
            let motion = models.motion.match_boxes(prev, small, &boxes, CARRY_SEARCH_PX)?;
            for (&ti, m) in carry.iter().zip(motion) {
                let t = &mut tracks[ti];
                if m.mad > opts.carry_max_mad {
                    t.last_job = None;
                    continue;
                }
                let (sx, sy) = ((m.dx as f64 * f).round() as i64, (m.dy as f64 * f).round() as i64);
                let Some(job) = shift_job(t.last_job.as_ref().unwrap(), sx, sy, w, h) else {
                    t.last_job = None;
                    continue;
                };
                t.bbox = [t.bbox[0] + sx as f32, t.bbox[1] + sy as f32, t.bbox[2] + sx as f32, t.bbox[3] + sy as f32];
                let b = job.alpha_box;
                dlog.write(&DetectionRecord {
                    frame: idx,
                    time_s,
                    track_id: t.id,
                    brand: t.last_masked.as_ref().map_or_else(|| "carried".to_string(), |(_, b)| b.clone()),
                    variant: String::new(),
                    action: Action::Mask,
                    rule: None,
                    score: 0.0,
                    inliers: 0,
                    geometry: Geometry::Homography(Homography::from_similarity(&Similarity { scale: 1.0, angle: 0.0, tx: t.bbox[0] as f64, ty: t.bbox[1] as f64 })),
                    hulls: Vec::new(),
                    bbox: Some([b[0] as f64, b[1] as f64, (b[2] + 1) as f64, (b[3] + 1) as f64]),
                    indented: false,
                    source: "carry".into(),
                })?;
                t.last_job = Some(job.clone());
                t.last_job_frame = idx;
                jobs.push(job);
            }
        }
        timer.add("carry", t_carry.elapsed().as_secs_f64() * 1000.0);
        if flow {
            prev_tf = cur_tf;
        } else {
            prev_small = small;
        }
        tracks.retain(|t| idx - t.last_seen <= opts.max_missing || t.lock.is_some());
        let (mask, out_frame) = timer.time("mask.gpu", || masker.render(&rgb, &jobs, sink.is_some()))?;
        let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
        per_frame_ms.push(frame_ms);
        switch.frame_done(frame_ms);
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
        serde_json::to_vec_pretty(&serde_json::json!({ "frames": idx, "keyframes": 0, "frame_size": [w, h], "mode": "two-stage", "total_ms": total + models.load_ms, "load_ms": models.load_ms, "total_includes": "model load + warm-up (once per process, shared by its inputs), decode, upload, segment, classify, mask, write (wall clock)", "per_frame_ms": per_frame_ms, "classified_crops": classified, "track_mode": format!("{:?}", opts.track_mode), "region_kp_frames": kp_frames, "stages": stages }))?,
    )?;
    fs::write(out.join("DONE"), b"")?;
    let loop_ms: f64 = per_frame_ms.iter().sum();
    log(&format!("{}: {} frames at {}x{}, {:.1} ms/frame in the frame loop ({:.1} ms/frame incl. model load), {} crops classified", out.display(), idx, w, h, loop_ms / n, (total + models.load_ms) / n, classified));
    log(&format!("  stage busy time per frame: {}", format_breakdown(&stages, n)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A segment at scale 1 (net px = frame px) from a `w`x`h` grid at (`x0`, `y0`).
    fn seg(x0: u32, y0: u32, w: u32, h: u32, on: impl Fn(u32, u32) -> bool) -> Segment {
        let mask: Vec<u8> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| if on(x, y) { 255 } else { 0 }).collect();
        let n = mask.iter().filter(|v| **v > 0).count() as u32;
        Segment { bbox: [x0 as f32, y0 as f32, (x0 + w) as f32, (y0 + h) as f32], cells: [x0, y0, x0 + w, y0 + h], area_cells: n, area_px: n as f64, mean_prob: 0.9, max_prob: 0.9, mask }
    }

    #[test]
    fn letters_with_one_verdict_group_others_do_not() {
        let b = |x: f32| [x, 0.0, x + 10.0, 20.0];
        let boxes = [b(0.0), b(12.0), b(24.0), b(36.0), b(300.0), b(48.0), b(60.0)];
        let k = |s: &str| Some(s.to_string());
        let keys = [k("jeep"), k("jeep"), k("jeep"), k("jeep"), k("jeep"), k("ford"), None];
        let g = group_masked(&boxes, &keys, 0.6);
        assert!(g.contains(&vec![0, 1, 2, 3]), "{g:?}");
        assert!(g.contains(&vec![4]) && g.contains(&vec![5]), "{g:?}");
        assert!(!g.iter().any(|x| x.contains(&6)), "unmasked segments are not grouped");
        assert_eq!(group_masked(&boxes, &keys, 0.0).len(), 6, "gap 0: one hull per masked segment");
    }

    fn excluded(job: &MaskJob, x: u32, y: u32) -> bool {
        let [x0, y0, rw, _] = job.roi;
        job.exclude.as_ref().unwrap()[((y - y0) * rw + (x - x0)) as usize] > 0
    }

    #[test]
    fn shifted_jobs_move_and_crop_at_the_frame_edge() {
        let job = MaskJob {
            roi: [10, 10, 4, 3],
            polys: vec![MaskPoly { pts: vec![[10.0, 10.0], [14.0, 10.0], [14.0, 13.0]], margin: 1.0 }],
            rects: Vec::new(),
            exclude: Some((0..12).collect()),
            alpha_box: [10, 10, 13, 12],
            fill: None,
            seed: 7,
        };
        let j = shift_job(&job, 5, -2, 100, 100).unwrap();
        assert_eq!(j.roi, [15, 8, 4, 3]);
        assert_eq!(j.alpha_box, [15, 8, 18, 10]);
        assert_eq!(j.polys[0].pts[1], [19.0, 8.0]);
        assert_eq!(j.exclude.as_deref(), Some(&(0..12).collect::<Vec<u8>>()[..]));
        // 2 px past the left edge: the first two columns of the ROI are cut off.
        let j = shift_job(&job, -12, 0, 100, 100).unwrap();
        assert_eq!(j.roi, [0, 10, 2, 3]);
        assert_eq!(j.exclude.as_deref(), Some(&[2u8, 3, 6, 7, 10, 11][..]));
        assert!(shift_job(&job, -20, 0, 100, 100).is_none());
    }

    #[test]
    fn hull_is_solid_between_letters_and_indented_where_hidden() {
        // Four letter strokes 4 px wide, 6 px apart: the gaps are filled.
        let letters: Vec<Segment> = (0..4).map(|i| seg(20 + 10 * i, 20, 4, 30, |_, _| true)).collect();
        let refs: Vec<&Segment> = letters.iter().collect();
        let job = group_job(&refs, [1.0, 1.0], 2.0, 0.35 * 30.0, 200, 200, None, 1).unwrap();
        for x in [26, 35, 45] {
            assert!(!excluded(&job, x, 35), "gap at x {x} cut out");
        }
        // With the old behaviour (fill = margin) the gaps are cut out.
        let hug = group_job(&refs, [1.0, 1.0], 2.0, 0.0, 200, 200, None, 1).unwrap();
        assert!(excluded(&hug, 27, 35));
        // An L of visible pixels (left column + top row of a 60x60 logo, the rest hidden): the
        // hull spans the square, the hidden corner far from visible pixels is cut out.
        let l = seg(20, 20, 60, 60, |x, y| x < 8 || y < 8);
        let job = group_job(&[&l], [1.0, 1.0], 2.0, 0.35 * 60.0, 200, 200, None, 1).unwrap();
        assert!(!excluded(&job, 35, 35), "near the visible part: masked");
        assert!(excluded(&job, 70, 70), "hidden corner: indented");
    }
}

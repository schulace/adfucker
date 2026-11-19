//! `brandmask seg-crops`: stage-2 crops of what stage 1 actually outputs (closed loop).
//!
//! Runs the stage-1 segmenter (and [`merge_fragments`] when `--merge-gap` > 0; keep it equal to
//! run2's `--merge-gap`, default 0 = off) exactly as `brandmask run2` does over synth clips (and
//! logo-free footage), and writes per clip one shard of 128x128 crops of every
//! segment, labelled from ground truth, in the format of ml/cls_data.py (`<out>/<set>/
//! clip_NNNN.npz`, read by ml/cls_pack.py / cls_common.load_shards).
//!
//! Crop rule (ml/cls_data.py `crop_square`): a square of side 1.2 x the longest box side,
//! centred on the segment's box, edge-replicated outside the frame, resized to 128 px the way
//! PIL does it there (box filter when shrinking, bilinear when enlarging).
//!
//! Labels (gt_inst / labels.jsonl / gt_dist; frame pixels of the segment = its net cells at
//! full resolution):
//! - positive (kind 0, variant index) when the segment covers >= 50% of one library
//!   instance's visible pixels, or >= 50% of the segment lies on it (fragments of a logo keep
//!   the logo's brand); among several such instances the one with the largest overlap;
//! - unknown branding (kind 1) when the same holds for a distractor (gt_dist pixels inside the
//!   distractor's box; clips synthesised before gt_dist existed use the box minus instance
//!   pixels instead);
//! - not branding (kind 2) otherwise: stage-1 false positives, the hard negatives.
//!
//! Shard fields: those of ml/cls_data.py (`jit` = 3 marks a segment box, `font_split` = -1),
//! plus `source` (1 = stage-1 segment), `seg_cov` (fraction of the labelled instance's visible
//! pixels inside the segment; for not-branding segments the largest over all instances and
//! distractors), `seg_frac` (fraction of the segment on it, same rule) and `seg_prob` (the
//! segment's mean stage-1 probability), and `seg_box` [N, 4] (the segment's box in frame px; not
//! packed).
//!
//! `--footage NAME=DIR`: DIR holds clip dirs of PNG frames without logos; every segment there is
//! not branding. With `--prune`, a training clip's image dirs are deleted once its shard is
//! written and verified (clip.json, labels.jsonl and DONE stay, plus PRUNED); `:test` sets and
//! footage are never pruned.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::mem;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, ensure, Context, Result};
use image::{GrayImage, RgbImage};
use rayon::prelude::*;
use serde::Deserialize;

use brandmask_core::video::frame_name;
use brandmask_eval::clip_dirs;
use brandmask_gpu::{GpuContext, GpuFrameOps};
use brandmask_segment::{merge_fragments, Segment, SegmentConfig, Segmenter, MERGE_MIN_GAP_PX};
use brandmask_synth::scene::SurfaceKind;
use brandmask_synth::{clip_frames, clip_has_images, read_labels, FrameLabels};

use crate::bg_ignore::ignore_mask;

use crate::npz::{member_sizes, npy_size, NpzWriter};
use crate::seg_pack::prune_clip;

/// Crop side in the shards.
const OUT: usize = 128;
/// Overlap (either way) at which a segment takes an instance's / distractor's label.
const LABEL_OVERLAP: f64 = 0.5;
const KIND_POS: i8 = 0;
const KIND_UNK: i8 = 1;
const KIND_NOT: i8 = 2;
/// `jit` value of segment-box crops (cls_data.py: 0 clean, 1 jittered, 2 partial).
const JIT_SEGMENT: i8 = 3;
const SOURCE_SEGMENT: i8 = 1;

pub struct SegCropOptions {
    pub segment: SegmentConfig,
    pub merge_gap_frac: f32,
    pub library: PathBuf,
    pub frames_train: PathBuf,
    pub footage_every: usize,
    pub max_clips: usize,
    pub prune: bool,
}

#[derive(Deserialize)]
struct LibraryIndex {
    variants: Vec<String>,
}

// ---------------------------------------------------------------- crops (PIL-compatible resize)

/// PIL `precompute_coeffs` for one axis: per output pixel, the first input pixel and the
/// normalised weights (box filter when shrinking, bilinear when enlarging).
fn resize_coeffs(in_size: usize, out_size: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = in_size as f64 / out_size as f64;
    let shrink = scale > 1.0;
    let filterscale = scale.max(1.0);
    let support = if shrink { 0.5 } else { 1.0 } * filterscale;
    let filter = |x: f64| -> f64 {
        if shrink {
            if x > -0.5 && x <= 0.5 { 1.0 } else { 0.0 }
        } else {
            let a = x.abs();
            if a < 1.0 { 1.0 - a } else { 0.0 }
        }
    };
    (0..out_size)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            // C casts truncate toward zero
            let xmin = ((center - support + 0.5).trunc() as i64).max(0) as usize;
            let xmax = ((center + support + 0.5).trunc() as i64).min(in_size as i64).max(xmin as i64) as usize;
            let mut w: Vec<f64> = (xmin..xmax).map(|x| filter((x as f64 - center + 0.5) / filterscale)).collect();
            let sum: f64 = w.iter().sum();
            if sum != 0.0 {
                w.iter_mut().for_each(|v| *v /= sum);
            }
            (xmin, w)
        })
        .collect()
}

fn clip8(v: f64) -> u8 {
    (v + 0.5).floor().clamp(0.0, 255.0) as u8
}

/// Square RGB `src` (side `s`, row-major) -> OUT x OUT, horizontal pass then vertical (as PIL).
fn resize_square(src: &[u8], s: usize) -> Vec<u8> {
    if s == OUT {
        return src.to_vec();
    }
    let cx = resize_coeffs(s, OUT);
    let mut tmp = vec![0u8; s * OUT * 3];
    for y in 0..s {
        let row = &src[y * s * 3..(y + 1) * s * 3];
        for (x, (x0, w)) in cx.iter().enumerate() {
            for c in 0..3 {
                let v: f64 = w.iter().enumerate().map(|(k, wk)| wk * row[(x0 + k) * 3 + c] as f64).sum();
                tmp[(y * OUT + x) * 3 + c] = clip8(v);
            }
        }
    }
    let mut out = vec![0u8; OUT * OUT * 3];
    for (y, (y0, w)) in cx.iter().enumerate() {
        for x in 0..OUT {
            for c in 0..3 {
                let v: f64 = w.iter().enumerate().map(|(k, wk)| wk * tmp[((y0 + k) * OUT + x) * 3 + c] as f64).sum();
                out[(y * OUT + x) * 3 + c] = clip8(v);
            }
        }
    }
    out
}

/// The 128 px crop of box `b` (frame px) and the crop side in frame px.
fn crop_square(frame: &RgbImage, b: [f32; 4]) -> (Vec<u8>, f32) {
    let (x0, y0, x1, y1) = (b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64);
    let side = (1.2 * (x1 - x0).max(y1 - y0)).max(2.0);
    let s = (side.round_ties_even() as i64).max(2);
    let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let ax = (cx - s as f64 / 2.0).round_ties_even() as i64;
    let ay = (cy - s as f64 / 2.0).round_ties_even() as i64;
    let (w, h) = (frame.width() as i64, frame.height() as i64);
    let raw = frame.as_raw();
    let su = s as usize;
    let mut sub = vec![0u8; su * su * 3];
    for y in 0..su {
        let fy = (ay + y as i64).clamp(0, h - 1) as usize;
        for x in 0..su {
            let fx = (ax + x as i64).clamp(0, w - 1) as usize;
            let i = (fy * w as usize + fx) * 3;
            sub[(y * su + x) * 3..(y * su + x) * 3 + 3].copy_from_slice(&raw[i..i + 3]);
        }
    }
    (resize_square(&sub, su), s as f32)
}

// ---------------------------------------------------------------- labels

struct Label {
    kind: i8,
    variant: i16,
    surface: i8,
    inst: i16,
    vis: f32,
    occ: f32,
    cov: f32,
    frac: f32,
}

struct Row {
    crop: Vec<u8>,
    bbox: [f32; 4],
    side: f32,
    frame: usize,
    prob: f32,
    label: Label,
}

/// One shard's columns (cls_common.FIELDS + the segment fields).
#[derive(Default)]
struct Shard {
    crops: Vec<u8>,
    kind: Vec<i8>,
    jit: Vec<i8>,
    variant: Vec<i16>,
    surface: Vec<i8>,
    vis: Vec<f32>,
    occ: Vec<f32>,
    side: Vec<f32>,
    frame: Vec<i16>,
    inst: Vec<i16>,
    font_split: Vec<i8>,
    bg: Vec<i8>,
    source: Vec<i8>,
    seg_cov: Vec<f32>,
    seg_frac: Vec<f32>,
    seg_prob: Vec<f32>,
    seg_box: Vec<f32>,
}

impl Shard {
    fn len(&self) -> usize {
        self.kind.len()
    }

    fn push(&mut self, r: Row, bg: i8) {
        self.crops.extend(r.crop);
        self.kind.push(r.label.kind);
        self.jit.push(JIT_SEGMENT);
        self.variant.push(r.label.variant);
        self.surface.push(r.label.surface);
        self.vis.push(r.label.vis);
        self.occ.push(r.label.occ);
        self.side.push(r.side);
        self.frame.push(r.frame as i16);
        self.inst.push(r.label.inst);
        self.font_split.push(-1);
        self.bg.push(bg);
        self.source.push(SOURCE_SEGMENT);
        self.seg_cov.push(r.label.cov);
        self.seg_frac.push(r.label.frac);
        self.seg_prob.push(r.prob);
        self.seg_box.extend(r.bbox);
    }

    /// Writes `path` via a temporary file.
    fn write(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("tmp.npz");
        let mut z = NpzWriter::create(&tmp)?;
        z.bytes("crops", &[self.len(), OUT, OUT, 3], &self.crops)?;
        z.column("kind", &self.kind)?;
        z.column("jit", &self.jit)?;
        z.column("variant", &self.variant)?;
        z.column("surface", &self.surface)?;
        z.column("vis", &self.vis)?;
        z.column("occ", &self.occ)?;
        z.column("side", &self.side)?;
        z.column("frame", &self.frame)?;
        z.column("inst", &self.inst)?;
        z.column("font_split", &self.font_split)?;
        z.column("bg", &self.bg)?;
        z.column("source", &self.source)?;
        z.column("seg_cov", &self.seg_cov)?;
        z.column("seg_frac", &self.seg_frac)?;
        z.column("seg_prob", &self.seg_prob)?;
        z.array("seg_box", &[self.len(), 4], &self.seg_box)?;
        z.finish()?;
        fs::rename(&tmp, path)?;
        Ok(())
    }
}

/// Checks a written shard: every member is there with the size its row count implies.
fn verify_shard(path: &Path, n: usize) -> Result<()> {
    let sizes: HashMap<String, u64> = member_sizes(path)?.into_iter().collect();
    let expect = [("crops", npy_size("|u1", &[n, OUT, OUT, 3], 1)), ("kind", npy_size("|i1", &[n], 1)), ("variant", npy_size("<i2", &[n], 2)), ("seg_frac", npy_size("<f4", &[n], 4))];
    for (name, size) in expect {
        ensure!(sizes.get(name) == Some(&size), "{}: member {name} has {:?} bytes, expected {size}", path.display(), sizes.get(name));
    }
    ensure!(sizes.len() == 17, "{}: {} members", path.display(), sizes.len());
    Ok(())
}

/// Ground truth of one synth frame.
struct GtFrame {
    labels: FrameLabels,
    inst: GrayImage,
    dist: Option<GrayImage>,
    /// Visible pixels per instance id.
    inst_px: Vec<u64>,
    /// Distractor pixels inside each distractor box.
    dist_px: Vec<u64>,
}

fn in_box(b: &[f64; 4], x: u32, y: u32) -> bool {
    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
    px >= b[0] && px < b[2] && py >= b[1] && py < b[3]
}

/// Is frame pixel (x, y) a distractor pixel (of any distractor)?
fn is_dist(gt: &GtFrame, x: u32, y: u32) -> bool {
    match &gt.dist {
        Some(d) => d.get_pixel(x, y)[0] > 0,
        // no gt_dist (older clips): box pixels that are not on a library instance
        None => gt.inst.get_pixel(x, y)[0] == 0,
    }
}

impl GtFrame {
    fn new(labels: FrameLabels, inst: GrayImage, dist: Option<GrayImage>) -> GtFrame {
        let mut inst_px = vec![0u64; 256];
        for p in inst.as_raw() {
            inst_px[*p as usize] += 1;
        }
        let mut gt = GtFrame { labels, inst, dist, inst_px, dist_px: Vec::new() };
        let (w, h) = (gt.inst.width(), gt.inst.height());
        gt.dist_px = gt.labels.distractors.iter().map(|b| {
            let mut n = 0;
            for y in (b[1].floor().max(0.0) as u32)..(b[3].ceil().min(h as f64) as u32) {
                for x in (b[0].floor().max(0.0) as u32)..(b[2].ceil().min(w as f64) as u32) {
                    if in_box(b, x, y) && is_dist(&gt, x, y) {
                        n += 1;
                    }
                }
            }
            n
        }).collect();
        gt
    }
}

fn surface_code(s: SurfaceKind) -> i8 {
    match s {
        SurfaceKind::Flat => 0,
        SurfaceKind::Cylinder => 1,
        SurfaceKind::Cloth => 2,
    }
}

/// Frame pixel range [a, b) of net cell index `c` at `scale` frame px per cell.
fn cell_span(c: u32, scale: f64, limit: u32) -> (u32, u32) {
    (((c as f64 * scale).round() as u32).min(limit), (((c + 1) as f64 * scale).round() as u32).min(limit))
}

/// Share of `b`'s pixels (frame px) that are real background branding (bg-ignore).
fn ignore_frac(ignore: &GrayImage, b: [f32; 4]) -> f64 {
    let (w, h) = (ignore.width(), ignore.height());
    let (x0, y0) = ((b[0].floor().max(0.0) as u32).min(w), (b[1].floor().max(0.0) as u32).min(h));
    let (x1, y1) = ((b[2].ceil().max(0.0) as u32).min(w), (b[3].ceil().max(0.0) as u32).min(h));
    let (mut on, mut n) = (0u64, 0u64);
    for y in y0..y1 {
        for x in x0..x1 {
            n += 1;
            on += (ignore.get_pixel(x, y)[0] > 0) as u64;
        }
    }
    on as f64 / n.max(1) as f64
}

/// A "not branding" segment this much on real background branding is left out (bg-ignore).
const IGNORE_SKIP_FRAC: f64 = 0.3;

fn not_branding(seg: &Segment) -> Label {
    let b = seg.bbox;
    let vis = (((b[2] - b[0]) * (b[3] - b[1])).max(1.0)).sqrt();
    Label { kind: KIND_NOT, variant: -1, surface: -1, inst: -1, vis, occ: 0.0, cov: 0.0, frac: 0.0 }
}

/// Label of `seg` from the frame's ground truth (see the module docs).
fn label_segment(seg: &Segment, scale: [f64; 2], gt: &GtFrame, variant_idx: &HashMap<String, i16>) -> Result<Label> {
    let (w, h) = (gt.inst.width(), gt.inst.height());
    let mut on_inst = vec![0u64; 256];
    let mut on_dist = vec![0u64; gt.labels.distractors.len()];
    let mut seg_px = 0u64;
    let cw = (seg.cells[2] - seg.cells[0]) as usize;
    for (k, &m) in seg.mask.iter().enumerate() {
        if m == 0 {
            continue;
        }
        let (cx, cy) = (seg.cells[0] + (k % cw) as u32, seg.cells[1] + (k / cw) as u32);
        let (x0, x1) = cell_span(cx, scale[0], w);
        let (y0, y1) = cell_span(cy, scale[1], h);
        for y in y0..y1 {
            for x in x0..x1 {
                seg_px += 1;
                on_inst[gt.inst.get_pixel(x, y)[0] as usize] += 1;
                for (d, b) in gt.labels.distractors.iter().enumerate() {
                    if in_box(b, x, y) && is_dist(gt, x, y) {
                        on_dist[d] += 1;
                    }
                }
            }
        }
    }
    let mut label = not_branding(seg);
    if seg_px == 0 {
        return Ok(label);
    }
    let ratio = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    // (overlap px, cov, frac) of the best qualifying instance / distractor
    let mut best_inst: Option<(u64, f64, f64, usize)> = None;
    let (mut max_cov, mut max_frac) = (0.0f64, 0.0f64);
    for (li, l) in gt.labels.instances.iter().enumerate() {
        let n = on_inst[l.inst as usize];
        let (cov, frac) = (ratio(n, gt.inst_px[l.inst as usize]), ratio(n, seg_px));
        max_cov = max_cov.max(cov);
        max_frac = max_frac.max(frac);
        if (cov >= LABEL_OVERLAP || frac >= LABEL_OVERLAP) && best_inst.is_none_or(|b| n > b.0) {
            best_inst = Some((n, cov, frac, li));
        }
    }
    if let Some((_, cov, frac, li)) = best_inst {
        let l = &gt.labels.instances[li];
        let key = format!("{}/{}", l.brand, l.variant);
        let variant = *variant_idx.get(&key).with_context(|| format!("variant {key} not in the library"))?;
        return Ok(Label {
            kind: KIND_POS,
            variant,
            surface: surface_code(l.surface),
            inst: l.inst as i16,
            vis: (gt.inst_px[l.inst as usize] as f64).sqrt() as f32,
            occ: l.occluded_frac as f32,
            cov: cov as f32,
            frac: frac as f32,
        });
    }
    let mut best_dist: Option<(u64, f64, f64)> = None;
    for (d, &n) in on_dist.iter().enumerate() {
        let (cov, frac) = (ratio(n, gt.dist_px[d]), ratio(n, seg_px));
        max_cov = max_cov.max(cov);
        max_frac = max_frac.max(frac);
        if (cov >= LABEL_OVERLAP || frac >= LABEL_OVERLAP) && best_dist.is_none_or(|b| n > b.0) {
            best_dist = Some((n, cov, frac));
        }
    }
    if let Some((_, cov, frac)) = best_dist {
        label.kind = KIND_UNK;
        label.cov = cov as f32;
        label.frac = frac as f32;
        return Ok(label);
    }
    label.cov = max_cov as f32;
    label.frac = max_frac as f32;
    Ok(label)
}

// ---------------------------------------------------------------- driver

struct Stage1 {
    ops: GpuFrameOps,
    seg: Segmenter,
    merge_gap_frac: f32,
}

impl Stage1 {
    /// The segments run2 would classify, and the frame px per net cell.
    fn segments(&self, img: &RgbImage) -> Result<(Vec<Segment>, [f64; 2])> {
        let rgb = self.ops.upload_rgb(img);
        let mut o = self.seg.segment(&rgb)?;
        if self.merge_gap_frac > 0.0 {
            o.segments = merge_fragments(mem::take(&mut o.segments), self.merge_gap_frac, MERGE_MIN_GAP_PX);
        }
        Ok((o.segments, o.scale))
    }
}

/// 1 = footage background used in training, 0 = other footage, 2 = procedural, -1 = unknown
/// (cls_data.py `bg_flag`).
fn bg_flag(clip: &Path, frames_train: &HashSet<String>) -> i8 {
    let Ok(text) = fs::read_to_string(clip.join("clip.json")) else { return -1 };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return -1 };
    let bg = v.get("background").and_then(|b| b.as_str()).unwrap_or("");
    if let Some(p) = bg.strip_prefix("frames:") {
        let name = Path::new(p).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        return if frames_train.contains(&name) { 1 } else { 0 };
    }
    if bg.starts_with("procedural") {
        return 2;
    }
    if bg.starts_with("movie:") {
        // The movie list's name says the split (movies_train / movies_test).
        let list = v.get("movie").and_then(|m| m.get("list")).and_then(|l| l.as_str()).unwrap_or("");
        return if list.contains("train") { 1 } else { 0 };
    }
    -1
}

fn shard_counts(s: &Shard) -> [usize; 3] {
    let mut c = [0; 3];
    for k in &s.kind {
        c[*k as usize] += 1;
    }
    c
}

fn synth_clip(st: &Stage1, clip: &Path, bg: i8, variant_idx: &HashMap<String, i16>) -> Result<Shard> {
    let labels = read_labels(clip)?;
    let n = labels.iter().map(|l| l.frame + 1).max().unwrap_or(0);
    let mut frames: Vec<Option<RgbImage>> = clip_frames(clip, n)?.into_iter().map(Some).collect();
    let mut shard = Shard::default();
    for chunk in labels.chunks(4) {
        let picked: Vec<RgbImage> = chunk.iter().map(|l| frames[l.frame].take().ok_or_else(|| anyhow!("{}: frame {} labelled twice", clip.display(), l.frame))).collect::<Result<_>>()?;
        let loaded: Vec<(RgbImage, GtFrame, Option<GrayImage>)> = chunk
            .par_iter()
            .zip(picked)
            .map(|(l, rgb)| -> Result<_> {
                let name = frame_name(l.frame);
                let inst = image::open(clip.join("gt_inst").join(&name))?.to_luma8();
                let dp = clip.join("gt_dist").join(&name);
                let dist = if dp.exists() { Some(image::open(dp)?.to_luma8()) } else { None };
                Ok((rgb, GtFrame::new(l.clone(), inst, dist), ignore_mask(clip, l.frame)?))
            })
            .collect::<Result<_>>()?;
        let mut segs = Vec::new();
        for (rgb, _, _) in &loaded {
            segs.push(st.segments(rgb)?);
        }
        let rows: Vec<Vec<Row>> = loaded
            .par_iter()
            .zip(&segs)
            .map(|((rgb, gt, ignore), (ss, scale))| {
                ss.iter()
                    .filter_map(|s| -> Option<Result<Row>> {
                        let label = match label_segment(s, *scale, gt, variant_idx) {
                            Ok(l) => l,
                            Err(e) => return Some(Err(e)),
                        };
                        if label.kind == KIND_NOT && ignore.as_ref().is_some_and(|m| ignore_frac(m, s.bbox) >= IGNORE_SKIP_FRAC) {
                            return None;
                        }
                        let (crop, side) = crop_square(rgb, s.bbox);
                        Some(Ok(Row { crop, bbox: s.bbox, side, frame: gt.labels.frame, prob: s.mean_prob, label }))
                    })
                    .collect::<Result<Vec<Row>>>()
            })
            .collect::<Result<_>>()?;
        for r in rows.into_iter().flatten() {
            shard.push(r, bg);
        }
    }
    Ok(shard)
}

fn footage_clip(st: &Stage1, frames: &[PathBuf], every: usize, bg: i8) -> Result<Shard> {
    let mut shard = Shard::default();
    let picked: Vec<(usize, &PathBuf)> = frames.iter().enumerate().filter(|(i, _)| i % every.max(1) == 0).collect();
    for chunk in picked.chunks(4) {
        let imgs: Vec<RgbImage> = chunk.par_iter().map(|(_, p)| Ok(image::open(p).with_context(|| format!("reading {}", p.display()))?.to_rgb8())).collect::<Result<_>>()?;
        let mut segs = Vec::new();
        for img in &imgs {
            segs.push(st.segments(img)?.0);
        }
        let rows: Vec<Vec<Row>> = imgs
            .par_iter()
            .zip(&segs)
            .zip(chunk)
            .map(|((img, ss), (fi, _))| {
                ss.iter()
                    .map(|s| {
                        let (crop, side) = crop_square(img, s.bbox);
                        Row { crop, bbox: s.bbox, side, frame: *fi, prob: s.mean_prob, label: not_branding(s) }
                    })
                    .collect()
            })
            .collect();
        for r in rows.into_iter().flatten() {
            shard.push(r, bg);
        }
    }
    Ok(shard)
}

fn png_frames(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map(|e| e == "png").unwrap_or(false)).collect();
    v.sort();
    Ok(v)
}

fn sub_dirs(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect();
    v.sort();
    Ok(v)
}

pub fn cmd_seg_crops(out: &Path, sets: &[String], footage: &[String], opts: &SegCropOptions, log: &mut dyn FnMut(&str)) -> Result<()> {
    let lib: LibraryIndex = serde_json::from_slice(&fs::read(opts.library.join("library.json")).with_context(|| format!("reading {}/library.json", opts.library.display()))?)?;
    let variant_idx: HashMap<String, i16> = lib.variants.iter().enumerate().map(|(i, v)| (v.clone(), i as i16)).collect();
    let frames_train: HashSet<String> = sub_dirs(&opts.frames_train)?.iter().filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).collect();
    let ctx = Arc::new(GpuContext::new()?);
    let st = Stage1 { ops: GpuFrameOps::new(ctx.clone()), seg: Segmenter::new(ctx.clone(), opts.segment.clone())?, merge_gap_frac: opts.merge_gap_frac };
    log(&format!("seg-crops on {}: {:?}, merge gap {}; {} variants, {} training backgrounds", ctx.describe(), opts.segment, opts.merge_gap_frac, lib.variants.len(), frames_train.len()));
    st.segments(&RgbImage::new(2560, 1440))?; // warm-up
    let t0 = Instant::now();
    // (set name, clip number, shard path, job)
    enum Job {
        Synth { clip: PathBuf, test: bool },
        Footage { frames: Vec<PathBuf>, bg: i8 },
    }
    let mut jobs: Vec<(String, usize, PathBuf, Job)> = Vec::new();
    for s in sets {
        let Some((name, rest)) = s.split_once('=') else { bail!("--sets entries are NAME=DIR[:test], got {s}") };
        let (root, test) = match rest.strip_suffix(":test") {
            Some(r) => (r, true),
            None => (rest, false),
        };
        fs::create_dir_all(out.join(name))?;
        let mut clips = clip_dirs(Path::new(root))?;
        if opts.max_clips > 0 {
            clips.truncate(opts.max_clips);
        }
        for c in clips {
            let num: usize = c.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("clip_")).and_then(|n| n.parse().ok()).with_context(|| format!("clip number of {}", c.display()))?;
            jobs.push((name.to_string(), num, out.join(name).join(format!("clip_{num:04}.npz")), Job::Synth { clip: c, test }));
        }
    }
    for s in footage {
        let Some((name, root)) = s.split_once('=') else { bail!("--footage entries are NAME=DIR, got {s}") };
        fs::create_dir_all(out.join(name))?;
        let mut dirs = sub_dirs(Path::new(root))?;
        if opts.max_clips > 0 {
            dirs.truncate(opts.max_clips);
        }
        for (i, d) in dirs.iter().enumerate() {
            let dname = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let bg = if frames_train.contains(&dname) { 1 } else { 0 };
            jobs.push((name.to_string(), i, out.join(name).join(format!("clip_{i:04}.npz")), Job::Footage { frames: png_frames(d)?, bg }));
        }
    }
    let n_jobs = jobs.len();
    let mut totals: HashMap<String, [usize; 3]> = HashMap::new();
    let (mut done, mut skipped, mut freed) = (0usize, 0usize, 0u64);
    for (k, (name, num, shard_path, job)) in jobs.into_iter().enumerate() {
        if shard_path.exists() {
            skipped += 1;
            continue;
        }
        let t = Instant::now();
        let (shard, prune_dir) = match &job {
            Job::Synth { clip, test } => {
                if !clip.join("DONE").exists() {
                    log(&format!("{name}/clip_{num:04}: not finished (no DONE), skipped"));
                    continue;
                }
                if !clip_has_images(clip) {
                    bail!("{} has no frames or overlay (pruned?) and no shard {}", clip.display(), shard_path.display());
                }
                let s = synth_clip(&st, clip, bg_flag(clip, &frames_train), &variant_idx)?;
                (s, (opts.prune && !test).then(|| clip.clone()))
            }
            Job::Footage { frames, bg } => (footage_clip(&st, frames, opts.footage_every, *bg)?, None),
        };
        shard.write(&shard_path)?;
        verify_shard(&shard_path, shard.len())?;
        let c = shard_counts(&shard);
        let e = totals.entry(name.clone()).or_default();
        for i in 0..3 {
            e[i] += c[i];
        }
        let mut note = String::new();
        if let Some(dir) = prune_dir {
            let f = prune_clip(&dir)?;
            freed += f;
            note = format!(", frames pruned ({:.0} MB)", f as f64 / 1e6);
        }
        done += 1;
        log(&format!("[{k}/{n_jobs}] {name}/clip_{num:04}: {} crops (pos {}, unknown {}, not branding {}) {:.0} ms{note}", shard.len(), c[0], c[1], c[2], t.elapsed().as_secs_f64() * 1000.0));
    }
    for (name, c) in &totals {
        log(&format!("{name}: pos {}, unknown {}, not branding {} (this run)", c[0], c[1], c[2]));
    }
    log(&format!("seg-crops done: {done} shards written, {skipped} already there, {:.1} GB of frames pruned, {:.0} s", freed as f64 / 1e9, t0.elapsed().as_secs_f64()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_weights_match_pil_shapes() {
        // shrink 256 -> 128: each output pixel averages exactly 2 input pixels
        let c = resize_coeffs(256, 128);
        assert_eq!(c[5].0, 10);
        assert_eq!(c[5].1, vec![0.5, 0.5]);
        // identity-like enlarge 64 -> 128: bilinear, weights sum to 1
        for (_, w) in resize_coeffs(64, 128) {
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        // a constant image stays constant
        let src = vec![77u8; 200 * 200 * 3];
        assert!(resize_square(&src, 200).iter().all(|v| *v == 77));
    }

    #[test]
    fn crop_replicates_edges() {
        let mut img = RgbImage::new(100, 50);
        for (x, _, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([x as u8, 0, 0]);
        }
        // box at the left edge: the crop's left part repeats column 0
        let (crop, side) = crop_square(&img, [0.0, 10.0, 40.0, 30.0]);
        assert_eq!(side, 48.0);
        assert_eq!(crop.len(), OUT * OUT * 3);
        assert_eq!(crop[(64 * OUT) * 3], 0);
    }
}

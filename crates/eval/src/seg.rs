//! `brandmask seg-eval`: full-resolution branding masks (stage-1 segmenter, or any run's
//! `masks/`) against synth ground truth, as a class-agnostic segmentation:
//!
//! - pixels: precision / recall / IoU of the mask against the visible library-logo silhouette
//!   (gt_sil). Distractor logos (unknown branding) are not false positives: their pixels
//!   (gt_dist) or, for sets without gt_dist, their boxes are left out of the false-positive
//!   count; with gt_dist their coverage is reported separately.
//! - instances: a library logo is found when >= 50 % (and >= 90 %) of its visible pixels are
//!   in the mask, by size (sqrt of bbox area: <40, 40-80, 80-200, >=200 px) and surface.
//! - footage mode (`--footage`, no ground truth: logo-free frames): segments per frame (from
//!   segments.jsonl) and masked pixel share.
//!
//! Prediction layout: `<pred>/<clip>/masks/NNNNNN.png` (missing = empty mask), and
//! `<pred>/<clip>/segments.jsonl` for footage mode.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use image::GrayImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use brandmask_core::video::frame_name;
use brandmask_synth::read_labels;
use brandmask_synth::scene::SurfaceKind;

use crate::{clip_dirs, size_bucket};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PixAcc {
    pub tp: u64,
    pub fp: u64,
    pub fn_: u64,
    /// distractor pixels (gt_dist) in the mask / total
    pub dist_hit: u64,
    pub dist_px: u64,
    pub frames: usize,
}

impl PixAcc {
    fn add(&mut self, o: &PixAcc) {
        self.tp += o.tp;
        self.fp += o.fp;
        self.fn_ += o.fn_;
        self.dist_hit += o.dist_hit;
        self.dist_px += o.dist_px;
        self.frames += o.frames;
    }
    pub fn precision(&self) -> Option<f64> {
        (self.tp + self.fp > 0).then(|| self.tp as f64 / (self.tp + self.fp) as f64)
    }
    pub fn recall(&self) -> Option<f64> {
        (self.tp + self.fn_ > 0).then(|| self.tp as f64 / (self.tp + self.fn_) as f64)
    }
    pub fn iou(&self) -> Option<f64> {
        (self.tp + self.fp + self.fn_ > 0).then(|| self.tp as f64 / (self.tp + self.fp + self.fn_) as f64)
    }
    pub fn dist_recall(&self) -> Option<f64> {
        (self.dist_px > 0).then(|| self.dist_hit as f64 / self.dist_px as f64)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct InstAcc {
    pub n: usize,
    pub found50: usize,
    pub found90: usize,
    pub cover_sum: f64,
}

impl InstAcc {
    fn push(&mut self, cover: f64) {
        self.n += 1;
        self.found50 += (cover >= 0.5) as usize;
        self.found90 += (cover >= 0.9) as usize;
        self.cover_sum += cover;
    }
    fn add(&mut self, o: &InstAcc) {
        self.n += o.n;
        self.found50 += o.found50;
        self.found90 += o.found90;
        self.cover_sum += o.cover_sum;
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SegReport {
    pub clips: usize,
    pub pixels: PixAcc,
    /// rows: "all", size buckets, surfaces, "flat >=80px"
    pub instances: BTreeMap<String, InstAcc>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FootageReport {
    pub clips: usize,
    pub frames: usize,
    pub segments: usize,
    pub frames_with_segments: usize,
    pub masked_px: u64,
    pub total_px: u64,
    /// segments by size bucket (sqrt of segment area, full-frame px)
    pub by_size: BTreeMap<String, usize>,
}

fn load_gray(p: &Path) -> Result<GrayImage> {
    Ok(image::open(p).with_context(|| format!("reading {}", p.display()))?.to_luma8())
}

fn surface_name(s: SurfaceKind) -> &'static str {
    match s {
        SurfaceKind::Flat => "flat",
        SurfaceKind::Cylinder => "cylinder",
        SurfaceKind::Cloth => "cloth",
    }
}

fn eval_clip(gt: &Path, pred: &Path) -> Result<SegReport> {
    let labels = read_labels(gt)?;
    let mut rep = SegReport { clips: 1, ..Default::default() };
    for fl in &labels {
        let name = frame_name(fl.frame);
        let sil = load_gray(&gt.join("gt_sil").join(&name))?;
        let inst = load_gray(&gt.join("gt_inst").join(&name))?;
        let (w, h) = sil.dimensions();
        let dist_path = gt.join("gt_dist").join(&name);
        let dist = if dist_path.exists() { Some(load_gray(&dist_path)?) } else { None };
        let mut ignore = vec![false; (w * h) as usize];
        match &dist {
            Some(d) => {
                for (i, v) in d.as_raw().iter().enumerate() {
                    ignore[i] = *v > 0;
                }
            }
            None => {
                for b in &fl.distractors {
                    let (x0, y0) = (b[0].max(0.0) as u32, b[1].max(0.0) as u32);
                    let (x1, y1) = ((b[2].ceil() as u32).min(w), (b[3].ceil() as u32).min(h));
                    for y in y0..y1 {
                        for x in x0..x1 {
                            ignore[(y * w + x) as usize] = true;
                        }
                    }
                }
            }
        }
        let pp = pred.join("masks").join(&name);
        let pm = if pp.exists() { load_gray(&pp)? } else { GrayImage::new(w, h) };
        anyhow::ensure!(pm.dimensions() == (w, h), "{}: mask {:?} vs ground truth {:?}", pp.display(), pm.dimensions(), (w, h));
        let mut px = PixAcc { frames: 1, ..Default::default() };
        let mut inst_hit = [0u64; 256];
        let mut inst_tot = [0u64; 256];
        for i in 0..(w * h) as usize {
            let p = pm.as_raw()[i] >= 128;
            let s = sil.as_raw()[i] > 0;
            if s {
                let k = inst.as_raw()[i] as usize;
                inst_tot[k] += 1;
                if p {
                    inst_hit[k] += 1;
                    px.tp += 1;
                } else {
                    px.fn_ += 1;
                }
            } else if p && !ignore[i] {
                px.fp += 1;
            }
            if let Some(d) = &dist {
                if d.as_raw()[i] > 0 && !s {
                    px.dist_px += 1;
                    px.dist_hit += p as u64;
                }
            }
        }
        rep.pixels.add(&px);
        for l in &fl.instances {
            let k = l.inst as usize;
            if inst_tot[k] == 0 {
                continue;
            }
            let cover = inst_hit[k] as f64 / inst_tot[k] as f64;
            let mut rows = vec!["all".to_string(), format!("size {}", size_bucket(l.size_px)), format!("surface {}", surface_name(l.surface))];
            if l.surface == SurfaceKind::Flat && l.size_px >= 80.0 && l.occluded_frac <= 0.10 {
                rows.push("flat >=80px".into());
            }
            for r in rows {
                rep.instances.entry(r).or_default().push(cover);
            }
        }
    }
    Ok(rep)
}

pub fn evaluate_segmentation(gt_root: &Path, pred_root: &Path) -> Result<SegReport> {
    let clips: Vec<PathBuf> = clip_dirs(gt_root)?.into_iter().filter(|c| c.join("DONE").exists()).collect();
    let reps: Vec<Result<SegReport>> = clips.par_iter().map(|c| eval_clip(c, &pred_root.join(c.file_name().unwrap()))).collect();
    let mut out = SegReport::default();
    for r in reps {
        let r = r?;
        out.clips += 1;
        out.pixels.add(&r.pixels);
        for (k, a) in &r.instances {
            out.instances.entry(k.clone()).or_default().add(a);
        }
    }
    Ok(out)
}

#[derive(Deserialize)]
struct SegLine {
    #[allow(dead_code)]
    frame: usize,
    segments: Vec<SegLineSeg>,
}

#[derive(Deserialize)]
struct SegLineSeg {
    area_px: f64,
}

/// Footage mode: every `<pred>/<clip>/` with segments.jsonl.
pub fn evaluate_footage(pred_root: &Path) -> Result<FootageReport> {
    let mut clips: Vec<PathBuf> = fs::read_dir(pred_root)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("segments.jsonl").exists()).collect();
    clips.sort();
    let reps: Vec<Result<FootageReport>> = clips
        .par_iter()
        .map(|c| -> Result<FootageReport> {
            let mut r = FootageReport { clips: 1, ..Default::default() };
            for line in fs::read_to_string(c.join("segments.jsonl"))?.lines().filter(|l| !l.trim().is_empty()) {
                let l: SegLine = serde_json::from_str(line)?;
                r.frames += 1;
                r.segments += l.segments.len();
                r.frames_with_segments += !l.segments.is_empty() as usize;
                for s in &l.segments {
                    *r.by_size.entry(size_bucket(s.area_px.sqrt()).to_string()).or_default() += 1;
                }
            }
            if let Ok(rd) = fs::read_dir(c.join("masks")) {
                for e in rd.filter_map(|e| e.ok()) {
                    let m = load_gray(&e.path())?;
                    r.masked_px += m.as_raw().iter().filter(|v| **v >= 128).count() as u64;
                    r.total_px += m.as_raw().len() as u64;
                }
            }
            Ok(r)
        })
        .collect();
    let mut out = FootageReport::default();
    for r in reps {
        let r = r?;
        out.clips += r.clips;
        out.frames += r.frames;
        out.segments += r.segments;
        out.frames_with_segments += r.frames_with_segments;
        out.masked_px += r.masked_px;
        out.total_px += r.total_px;
        for (k, v) in r.by_size {
            *out.by_size.entry(k).or_default() += v;
        }
    }
    Ok(out)
}

fn pct(v: Option<f64>) -> String {
    v.map(|x| format!("{:.1}%", 100.0 * x)).unwrap_or_else(|| "-".into())
}

impl SegReport {
    pub fn markdown(&self, title: &str) -> String {
        let mut s = String::new();
        let p = &self.pixels;
        let _ = writeln!(s, "### {title}\n\n{} clips, {} frames. Pixels vs gt_sil: precision {}, recall {}, IoU {}; distractor coverage {}\n", self.clips, p.frames, pct(p.precision()), pct(p.recall()), pct(p.iou()), pct(p.dist_recall()));
        let _ = writeln!(s, "| instances | n | found >=50% | found >=90% | mean cover |");
        let _ = writeln!(s, "|---|---:|---:|---:|---:|");
        let order = ["all", "size <40", "size 40-80", "size 80-200", "size >=200", "flat >=80px", "surface flat", "surface cylinder", "surface cloth"];
        for k in order {
            if let Some(a) = self.instances.get(k) {
                let f = |n: usize| pct((a.n > 0).then(|| n as f64 / a.n as f64));
                let _ = writeln!(s, "| {k} | {} | {} | {} | {} |", a.n, f(a.found50), f(a.found90), pct((a.n > 0).then(|| a.cover_sum / a.n as f64)));
            }
        }
        s.push('\n');
        s
    }
}

impl FootageReport {
    pub fn markdown(&self, title: &str) -> String {
        let mut s = String::new();
        let per = |n: usize| if self.frames > 0 { n as f64 / self.frames as f64 } else { 0.0 };
        let _ = writeln!(s, "### {title}\n\n{} clips, {} frames: {:.3} segments/frame, {:.1}% of frames with any segment, {:.3}% of pixels masked. Segments by size: {}\n",
            self.clips, self.frames, per(self.segments), 100.0 * per(self.frames_with_segments), if self.total_px > 0 { 100.0 * self.masked_px as f64 / self.total_px as f64 } else { 0.0 },
            ["<40", "40-80", "80-200", ">=200"].iter().map(|k| format!("{k}: {}", self.by_size.get(*k).copied().unwrap_or(0))).collect::<Vec<_>>().join(", "));
        s
    }
}

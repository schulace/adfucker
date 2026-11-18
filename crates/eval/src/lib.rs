//! `brandmask eval`: compares a run against synth ground truth.
//!
//! Expected prediction layout (written by `brandmask run`):
//! `<pred>/clip_NNNN/{masks/NNNNNN.png, detections.jsonl, timing.json}`.
//!
//! Metrics (PLAN.md Step 2):
//! - recall / precision per brand and per size bucket (instance-frames, bbox IoU match);
//! - leakage = uncovered visible-silhouette px / visible-silhouette px (the key metric);
//! - over-coverage = predicted px outside the rule mask / rule-mask px, and mask IoU vs the
//!   rule mask, both inside each instance's neighbourhood;
//! - flicker = 1 - IoU of consecutive predicted masks after GT motion compensation;
//! - ms/frame from timing.json.

pub mod preview;
pub mod seg;

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use image::GrayImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use brandmask_core::geom::{pt, BBox, Pt};
use brandmask_core::video::frame_name;
use brandmask_core::warp::{Homography, Warp};
use brandmask_policy::log::{read_log, DetectionRecord};
use brandmask_synth::scene::SurfaceKind;
use brandmask_synth::{read_labels, InstanceLabel};

#[derive(Clone, Debug)]
pub struct EvalConfig {
    pub iou_match: f64,
    pub previews: usize,
    /// Instance neighbourhood for over-coverage / IoU: GT bbox grown by this fraction.
    pub roi_expand: f64,
}

impl Default for EvalConfig {
    fn default() -> Self {
        EvalConfig { iou_match: 0.3, previews: 4, roi_expand: 0.25 }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Acc {
    pub tp: usize,
    pub fn_: usize,
    pub fp: usize,
    pub sil_px: u64,
    pub leaked_px: u64,
    pub rule_px: u64,
    pub over_px: u64,
    pub inter_px: u64,
    pub union_px: u64,
    pub flicker_iou_sum: f64,
    pub flicker_n: usize,
}

impl Acc {
    fn add(&mut self, o: &Acc) {
        self.tp += o.tp;
        self.fn_ += o.fn_;
        self.fp += o.fp;
        self.sil_px += o.sil_px;
        self.leaked_px += o.leaked_px;
        self.rule_px += o.rule_px;
        self.over_px += o.over_px;
        self.inter_px += o.inter_px;
        self.union_px += o.union_px;
        self.flicker_iou_sum += o.flicker_iou_sum;
        self.flicker_n += o.flicker_n;
    }
    pub fn recall(&self) -> Option<f64> {
        let n = self.tp + self.fn_;
        (n > 0).then(|| self.tp as f64 / n as f64)
    }
    pub fn precision(&self) -> Option<f64> {
        let n = self.tp + self.fp;
        (n > 0).then(|| self.tp as f64 / n as f64)
    }
    pub fn leakage(&self) -> Option<f64> {
        (self.sil_px > 0).then(|| self.leaked_px as f64 / self.sil_px as f64)
    }
    pub fn over_coverage(&self) -> Option<f64> {
        (self.rule_px > 0).then(|| self.over_px as f64 / self.rule_px as f64)
    }
    pub fn iou(&self) -> Option<f64> {
        (self.union_px > 0).then(|| self.inter_px as f64 / self.union_px as f64)
    }
    pub fn flicker(&self) -> Option<f64> {
        (self.flicker_n > 0).then(|| 1.0 - self.flicker_iou_sum / self.flicker_n as f64)
    }
}

/// Report rows (PLAN.md Verification: flat >= 80 px is the target row; curved, occluded and
/// small logos reported separately).
/// Per transformation type too: flat (homography), cylinder, cloth (thin-plate spline), each
/// overall and as its own >= 80 px unoccluded target row.
pub fn row_names() -> Vec<&'static str> {
    vec![
        "all",
        "flat >=80px",
        "flat 40-80px",
        "small <40px",
        "curved",
        "occluded >10%",
        "flat (all)",
        "cylinder (all)",
        "cloth (all)",
        "cylinder >=80px",
        "cloth >=80px",
    ]
}

fn rows_for(l: &InstanceLabel) -> Vec<&'static str> {
    let mut v = vec!["all"];
    let occ = l.occluded_frac > 0.10;
    let flat = l.surface == SurfaceKind::Flat;
    if flat && !occ && l.size_px >= 80.0 {
        v.push("flat >=80px");
    }
    if flat && !occ && l.size_px >= 40.0 && l.size_px < 80.0 {
        v.push("flat 40-80px");
    }
    if l.size_px < 40.0 {
        v.push("small <40px");
    }
    if !flat {
        v.push("curved");
    }
    if occ {
        v.push("occluded >10%");
    }
    let (kind, big) = match l.surface {
        SurfaceKind::Flat => ("flat (all)", None),
        SurfaceKind::Cylinder => ("cylinder (all)", Some("cylinder >=80px")),
        SurfaceKind::Cloth => ("cloth (all)", Some("cloth >=80px")),
    };
    v.push(kind);
    if let Some(b) = big {
        if !occ && l.size_px >= 80.0 {
            v.push(b);
        }
    }
    v
}

pub fn size_bucket(s: f64) -> &'static str {
    if s < 40.0 {
        "<40"
    } else if s < 80.0 {
        "40-80"
    } else if s < 200.0 {
        "80-200"
    } else {
        ">=200"
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Timing {
    pub frames: usize,
    pub total_ms: f64,
    #[serde(default)]
    pub per_frame_ms: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
struct ClipStats {
    rows: BTreeMap<String, Acc>,
    buckets: BTreeMap<String, Acc>,
    brands: BTreeMap<String, Acc>,
    frames: Vec<FrameScore>,
    timing: Option<Timing>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrameScore {
    pub clip: String,
    pub frame: usize,
    pub sil_px: u64,
    pub leaked_px: u64,
}

fn record_bbox(r: &DetectionRecord) -> Option<BBox> {
    if let Some(b) = r.bbox {
        return Some(BBox { x0: b[0], y0: b[1], x1: b[2], y1: b[3] });
    }
    let pts: Vec<Pt> = r.hulls.iter().flatten().map(|p| pt(p[0], p[1])).collect();
    BBox::of(&pts)
}

fn load_gray(p: &Path) -> Result<GrayImage> {
    Ok(image::open(p).with_context(|| format!("reading {}", p.display()))?.to_luma8())
}

fn roi_of(l: &InstanceLabel, expand: f64, w: u32, h: u32) -> (u32, u32, u32, u32) {
    let b = BBox { x0: l.bbox[0], y0: l.bbox[1], x1: l.bbox[2], y1: l.bbox[3] };
    let m = expand * b.width().max(b.height()) + 4.0;
    let e = b.expand(m);
    (e.x0.max(0.0) as u32, e.y0.max(0.0) as u32, (e.x1.ceil() as u32).min(w), (e.y1.ceil() as u32).min(h))
}

fn rel_homography(prev: &InstanceLabel, cur: &InstanceLabel) -> Option<Homography> {
    let [w, h] = cur.template_wh;
    let a = prev.geometry.approx_homography(w, h)?;
    let b = cur.geometry.approx_homography(w, h)?;
    Some(b.compose(&a.inverse()?))
}

fn eval_clip(gt_clip: &Path, pred_clip: &Path, cfg: &EvalConfig) -> Result<ClipStats> {
    let clip = gt_clip.file_name().unwrap().to_string_lossy().into_owned();
    let labels = read_labels(gt_clip)?;
    let records = if pred_clip.join("detections.jsonl").exists() { read_log(&pred_clip.join("detections.jsonl"))? } else { Vec::new() };
    let mut by_frame: HashMap<usize, Vec<&DetectionRecord>> = HashMap::new();
    for r in &records {
        by_frame.entry(r.frame).or_default().push(r);
    }
    let timing: Option<Timing> = fs::read(pred_clip.join("timing.json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
    let mut st = ClipStats { timing, ..Default::default() };
    let mut prev_pred: Option<(GrayImage, Vec<InstanceLabel>)> = None;
    for fl in &labels {
        let name = frame_name(fl.frame);
        let sil = load_gray(&gt_clip.join("gt_sil").join(&name))?;
        let rule = load_gray(&gt_clip.join("gt_rule").join(&name))?;
        let inst = load_gray(&gt_clip.join("gt_inst").join(&name))?;
        let pred_path = pred_clip.join("masks").join(&name);
        let pred = if pred_path.exists() { load_gray(&pred_path)? } else { GrayImage::new(sil.width(), sil.height()) };
        let (w, h) = sil.dimensions();
        let recs = by_frame.get(&fl.frame).cloned().unwrap_or_default();
        let mut rec_used = vec![false; recs.len()];
        let mut fs_leak = (0u64, 0u64);
        for l in &fl.instances {
            let mut a = Acc::default();
            // Detection (instance-level).
            let gb = BBox { x0: l.bbox[0], y0: l.bbox[1], x1: l.bbox[2], y1: l.bbox[3] };
            let hit = recs.iter().enumerate().find(|(i, r)| !rec_used[*i] && r.brand == l.brand && record_bbox(r).map(|b| b.iou(&gb) >= cfg.iou_match).unwrap_or(false));
            match hit {
                Some((i, _)) => {
                    rec_used[i] = true;
                    a.tp = 1;
                }
                None => a.fn_ = 1,
            }
            // Pixels: leakage over this instance's visible silhouette.
            let (x0, y0, x1, y1) = roi_of(l, cfg.roi_expand, w, h);
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = pred.get_pixel(x, y)[0] >= 128;
                    let r = rule.get_pixel(x, y)[0] >= 128;
                    if inst.get_pixel(x, y)[0] == l.inst && sil.get_pixel(x, y)[0] > 0 {
                        a.sil_px += 1;
                        if !p {
                            a.leaked_px += 1;
                        }
                    }
                    if r {
                        a.rule_px += 1;
                    }
                    if p && !r {
                        a.over_px += 1;
                    }
                    if p && r {
                        a.inter_px += 1;
                    }
                    if p || r {
                        a.union_px += 1;
                    }
                }
            }
            // Flicker: previous prediction warped by the true motion vs current prediction.
            if let Some((pp, plabels)) = &prev_pred {
                if let Some(pl) = plabels.iter().find(|q| q.inst == l.inst) {
                    if let Some(rel) = rel_homography(pl, l).and_then(|r| r.inverse()) {
                        let (mut i_, mut u_) = (0u64, 0u64);
                        for y in y0..y1 {
                            for x in x0..x1 {
                                let q = rel.map(&pt(x as f64 + 0.5, y as f64 + 0.5));
                                let pv = q.x >= 0.0 && q.y >= 0.0 && (q.x as u32) < w && (q.y as u32) < h && pp.get_pixel(q.x as u32, q.y as u32)[0] >= 128;
                                let cv = pred.get_pixel(x, y)[0] >= 128;
                                if pv && cv {
                                    i_ += 1;
                                }
                                if pv || cv {
                                    u_ += 1;
                                }
                            }
                        }
                        if u_ > 0 {
                            a.flicker_iou_sum += i_ as f64 / u_ as f64;
                            a.flicker_n += 1;
                        }
                    }
                }
            }
            fs_leak.0 += a.sil_px;
            fs_leak.1 += a.leaked_px;
            for row in rows_for(l) {
                st.rows.entry(row.to_string()).or_default().add(&a);
            }
            st.buckets.entry(size_bucket(l.size_px).to_string()).or_default().add(&a);
            st.brands.entry(l.brand.clone()).or_default().add(&a);
        }
        // Unmatched detections are false positives (distractors, wrong brand, ghosts).
        for (i, r) in recs.iter().enumerate() {
            if rec_used[i] {
                continue;
            }
            let fp = Acc { fp: 1, ..Default::default() };
            st.rows.entry("all".into()).or_default().add(&fp);
            let s = record_bbox(r).map(|b| (b.width() * b.height()).max(0.0).sqrt()).unwrap_or(0.0);
            st.buckets.entry(size_bucket(s).to_string()).or_default().add(&fp);
            st.brands.entry(r.brand.clone()).or_default().add(&fp);
        }
        if fs_leak.0 > 0 {
            st.frames.push(FrameScore { clip: clip.clone(), frame: fl.frame, sil_px: fs_leak.0, leaked_px: fs_leak.1 });
        }
        prev_pred = Some((pred, fl.instances.clone()));
    }
    Ok(st)
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Report {
    pub clips: usize,
    pub rows: BTreeMap<String, Acc>,
    pub buckets: BTreeMap<String, Acc>,
    pub brands: BTreeMap<String, Acc>,
    pub ms_per_frame: Option<f64>,
    pub worst_frames: Vec<FrameScore>,
}

fn pct(v: Option<f64>) -> String {
    v.map(|x| format!("{:.2}%", 100.0 * x)).unwrap_or_else(|| "-".into())
}

fn table(title: &str, rows: &[(String, &Acc)]) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "### {title}\n");
    let _ = writeln!(s, "| row | n | recall | precision | leakage | over-cov | IoU(rule) | flicker |");
    let _ = writeln!(s, "|---|---:|---:|---:|---:|---:|---:|---:|");
    for (name, a) in rows {
        let _ = writeln!(s, "| {} | {} | {} | {} | {} | {} | {} | {} |", name, a.tp + a.fn_, pct(a.recall()), pct(a.precision()), pct(a.leakage()), pct(a.over_coverage()), pct(a.iou()), pct(a.flicker()));
    }
    s.push('\n');
    s
}

impl Report {
    pub fn markdown(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "## brandmask eval\n\n{} clips. ms/frame: {}\n", self.clips, self.ms_per_frame.map(|m| format!("{m:.1}")).unwrap_or_else(|| "-".into()));
        let rows: Vec<(String, &Acc)> = row_names().into_iter().filter_map(|r| self.rows.get(r).map(|a| (r.to_string(), a))).collect();
        s += &table("Rows (target: flat >=80px recall >= 90%, leakage < 1%)", &rows);
        let order = ["<40", "40-80", "80-200", ">=200"];
        let b: Vec<(String, &Acc)> = order.iter().filter_map(|k| self.buckets.get(*k).map(|a| (k.to_string(), a))).collect();
        s += &table("By size (sqrt of bbox area, px)", &b);
        let br: Vec<(String, &Acc)> = self.brands.iter().map(|(k, a)| (k.clone(), a)).collect();
        s += &table("By brand", &br);
        s
    }
}

pub fn clip_dirs(root: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = fs::read_dir(root)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir() && p.file_name().map(|n| n.to_string_lossy().starts_with("clip_")).unwrap_or(false)).collect();
    v.sort();
    Ok(v)
}

pub fn evaluate(gt_root: &Path, pred_root: &Path, out: &Path, cfg: &EvalConfig) -> Result<Report> {
    let clips: Vec<PathBuf> = clip_dirs(gt_root)?.into_iter().filter(|c| c.join("DONE").exists()).collect();
    let stats: Vec<Result<ClipStats>> = clips.par_iter().map(|c| eval_clip(c, &pred_root.join(c.file_name().unwrap()), cfg)).collect();
    let mut rep = Report { clips: clips.len(), ..Default::default() };
    let (mut ms, mut nf) = (0.0, 0usize);
    let mut frames = Vec::new();
    for s in stats {
        let s = s?;
        for (k, a) in &s.rows {
            rep.rows.entry(k.clone()).or_default().add(a);
        }
        for (k, a) in &s.buckets {
            rep.buckets.entry(k.clone()).or_default().add(a);
        }
        for (k, a) in &s.brands {
            rep.brands.entry(k.clone()).or_default().add(a);
        }
        if let Some(t) = s.timing {
            ms += t.total_ms;
            nf += t.frames;
        }
        frames.extend(s.frames);
    }
    rep.ms_per_frame = (nf > 0).then(|| ms / nf as f64);
    frames.sort_by(|a, b| (b.leaked_px as f64 / b.sil_px as f64).partial_cmp(&(a.leaked_px as f64 / a.sil_px as f64)).unwrap().then(b.sil_px.cmp(&a.sil_px)));
    rep.worst_frames = frames.iter().take(20).cloned().collect();
    fs::create_dir_all(out)?;
    fs::write(out.join("metrics.json"), serde_json::to_vec_pretty(&rep)?)?;
    fs::write(out.join("metrics.md"), rep.markdown())?;
    preview::write_previews(gt_root, pred_root, &out.join("previews"), &frames, cfg.previews)?;
    Ok(rep)
}

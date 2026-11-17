//! Still-image detector: features -> shared index (k-NN votes) -> per-variant Hough
//! clusters -> homography / cylinder / TPS fit -> NMS. Plus the shape matcher for
//! low-texture variants, and a half-res + rolling native tile schedule for big frames.

use std::collections::HashMap;
use std::env;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use image::{GrayImage, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use brandmask_core::features::{BinaryDescriptors, FeatureExtractor, Features};
use brandmask_core::geom::{convex_hull, pt, BBox, Pt};
use brandmask_core::ids::VariantId;
use brandmask_core::raster::{erode, mask_bbox, sobel};
use brandmask_core::timing::StageTimer;
use brandmask_core::warp::{Geometry, Homography, Similarity, Warp};
use brandmask_gpu::{GpuContext, GpuFrameOps, GpuGray, GpuRgb, GpuShapeMatcher, ShapeConfig};
use brandmask_library::build::feature_gray;
use brandmask_library::{EdgeTemplate, Library, Route};

use crate::fit::{fit_geometry, template_info, FitConfig, TemplateInfo};
use crate::hough::{hough_clusters, merge_overlapping, Correspondence, HoughConfig};
use crate::index::SharedIndex;
use crate::preprocess::{downscale, gpu_pyramid, TileScheduler};
use crate::calibration::ScoreCalibration;
use crate::edge_probe::EdgeProbe;
use crate::palette::PaletteProbe;
use crate::proposal::ProposalModel;
use crate::trace::{CandidateTrace, ClusterTrace, KeyframeTrace, RegionTrace};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectionSource {
    Keypoint,
    Shape,
}

#[derive(Clone, Debug)]
pub struct Detection {
    pub variant: usize,
    pub id: VariantId,
    pub geometry: Geometry,
    /// (template, frame) inlier pairs: KLT seeds and occlusion "logo" seeds.
    pub inliers: Vec<(Pt, Pt)>,
    pub coverage: f64,
    /// Ranking score (NMS, tracker association): the branch's raw score, or the calibrated
    /// probability of being correct when a [`ScoreCalibration`] is set.
    pub score: f64,
    pub source: DetectionSource,
    /// Raw evidence the calibration reads: keypoint = (inlier count, coverage), shape =
    /// (edge-match score, verification score); [2] = colour-palette fit (R^2, see
    /// [`PaletteProbe`]); [3] = sharp-outline fraction (see [`EdgeProbe`]). [2] and [3] are
    /// NaN without the host frame.
    pub evidence: [f64; 4],
}

impl Detection {
    pub fn frame_bbox(&self, info: &TemplateInfo) -> Option<BBox> {
        let poly = self.geometry.warp_polygon(&info.hull, 4.0);
        BBox::of(&poly)
    }
}

#[derive(Clone, Debug)]
pub struct DetectorConfig {
    /// A neighbour votes when its distance is at most `vote_slack` x the query's best
    /// distance. Flat-colour logos share most local patches across brands, so a feature
    /// cannot pick the brand on its own (a cross-brand ratio test rejects nearly every
    /// true match); it votes for every close variant and Hough + the fit decide.
    pub vote_slack: f32,
    pub max_distance: u32,
    /// Neighbours fetched per query; each distinct variant group among them can get a vote.
    pub knn: usize,
    pub hough: HoughConfig,
    /// Merge a variant's Hough clusters that share matches before fitting (bent logos).
    pub merge_clusters: bool,
    pub fit: FitConfig,
    pub clahe: bool,
    pub clahe_tiles: u32,
    pub clahe_clip: f32,
    pub enable_shape: bool,
    pub shape: ShapeConfig,
    /// Shape matching runs once per frame on an image pyramid: the frame downscaled to at
    /// most this side, then `shape_level_step` smaller per level down to the template size.
    pub shape_base_side: u32,
    pub shape_level_step: f64,
    /// Shape candidates verified per frame, and the dense-verification acceptance level.
    pub shape_max_candidates: usize,
    /// At most this many candidates (any variant) within one logo radius of each other, so
    /// one cluttered spot cannot use up the whole candidate budget.
    pub shape_cands_per_site: usize,
    pub shape_verify: f64,
    /// Verification slack as a fraction of the logo's side (at least 1 px): how far an edge
    /// may sit from the rigid pose (non-rigid warps).
    pub shape_verify_slack: f64,
    pub nms_iou: f64,
    /// Proposal gating (when a model is set): cells with probability >= this, grown by
    /// `proposal_dilate` cells, form the regions the matchers run on.
    pub proposal_thresh: f32,
    pub proposal_dilate: u32,
    /// With a score calibration: detections less likely than this to be correct are dropped.
    pub min_confidence: f64,
    /// Keypoint regions are downscaled by at least this factor before feature extraction
    /// (1 = native). Trades the smallest detectable logo for extraction / matching time.
    pub region_scale: f64,
    /// Frames wider than this are processed at half resolution plus one native tile.
    pub multiscale_above: u32,
    pub tile: u32,
    pub tile_overlap: u32,
}

impl DetectorConfig {
    /// Override one setting by name (`key=value`, for ablation runs).
    pub fn set(&mut self, kv: &str) -> Result<()> {
        let (k, v) = kv.split_once('=').ok_or_else(|| anyhow!("--set expects key=value, got '{kv}'"))?;
        let f = || v.parse::<f64>().map_err(|e| anyhow!("{k}: {e}"));
        match k {
            "precheck_frac" => self.fit.precheck_frac = f()?,
            "shape_verify_slack" => self.shape_verify_slack = f()?,
            "shape_verify" => self.shape_verify = f()?,
            "proposal_thresh" => self.proposal_thresh = f()? as f32,
            "vote_slack" => self.vote_slack = f()? as f32,
            "max_distance" => self.max_distance = f()? as u32,
            "min_inliers" => self.fit.min_inliers = f()? as usize,
            "enable_shape" => self.enable_shape = v == "true" || v == "1",
            "clahe" => self.clahe = v == "true" || v == "1",
            "merge_clusters" => self.merge_clusters = v == "true" || v == "1",
            "loc_bin_frac" => self.hough.loc_bin_frac = f()?,
            "region_scale" => self.region_scale = f()?.max(1.0),
            _ => bail!("unknown setting {k:?} (precheck_frac, shape_verify_slack, shape_verify, proposal_thresh, vote_slack, max_distance, min_inliers, enable_shape, clahe, merge_clusters, loc_bin_frac, region_scale)"),
        }
        Ok(())
    }
}

impl Default for DetectorConfig {
    fn default() -> Self {
        DetectorConfig {
            vote_slack: 1.25,
            max_distance: 80,
            knn: 12,
            hough: HoughConfig::default(),
            merge_clusters: true,
            fit: FitConfig::default(),
            clahe: true,
            clahe_tiles: 8,
            clahe_clip: 3.0,
            enable_shape: false,
            shape: ShapeConfig::default(),
            shape_base_side: 1920,
            shape_level_step: 1.19,
            shape_max_candidates: 100,
            shape_cands_per_site: 3,
            shape_verify: 0.7,
            shape_verify_slack: 0.04,
            nms_iou: 0.4,
            proposal_thresh: 0.5,
            proposal_dilate: 1,
            min_confidence: 0.0,
            region_scale: 1.0,
            multiscale_above: 1920,
            tile: 1024,
            tile_overlap: 160,
        }
    }
}

pub struct VariantModel {
    pub id: VariantId,
    pub info: TemplateInfo,
    pub route: Route,
    pub edges: Vec<EdgeTemplate>,
    /// Canonical template composited over mid-grey (shape verification).
    pub gray: GrayImage,
    pub silhouette: GrayImage,
    /// Colour-palette sample points (see [`PaletteProbe`]).
    pub palette: PaletteProbe,
    /// Silhouette-outline profiles (see [`EdgeProbe`]).
    pub edge: EdgeProbe,
}

/// Angle codes per half turn in [`ShapeVerifyView::cells`] (orientation mod 180 degrees).
const ANGLE_CODES: f64 = 32766.0;
/// [`ShapeVerifyView::cells`] flag: the pixel lies inside the eroded silhouette.
const SIL_BIT: u16 = 1 << 15;

/// Gradient orientation mod pi as 1..=ANGLE_CODES (0 is reserved for "weak gradient").
fn encode_angle(gx: f32, gy: f32) -> u16 {
    let a = (gy.atan2(gx) as f64).rem_euclid(PI);
    1 + ((a / PI * ANGLE_CODES) as u16).min(ANGLE_CODES as u16 - 1)
}

fn decode_angle(code: u16) -> f64 {
    ((code & !SIL_BIT) as f64 - 0.5) / ANGLE_CODES * PI
}

/// The template side of [`verify_shape`] at one template scale. It depends only on the
/// variant and the scale, so the detector builds one per (shape variant, template scale)
/// up front instead of re-rendering the artwork for every candidate.
pub struct ShapeVerifyView {
    /// Template scale (template px per canonical px) this view was rendered at.
    pub scale: f64,
    /// Rendered px per canonical px (`scale` after integer resizing).
    k: f64,
    w: u32,
    h: u32,
    /// Strong template edges (rendered px) and their gradient angle, at most ~400.
    pts: Vec<(u32, u32, f32)>,
    /// Per rendered px: [`SIL_BIT`] when inside the eroded silhouette, low bits 0 for a
    /// gradient weaker than mag_thresh / 2, else the [`encode_angle`] code.
    cells: Vec<u16>,
}

impl ShapeVerifyView {
    pub fn new(gray: &GrayImage, silhouette: &GrayImage, scale: f64, mag_thresh: f32) -> ShapeVerifyView {
        let s = scale.max(1e-6);
        let small = if s < 1.0 { downscale(gray, 1.0 / s) } else { gray.clone() };
        let k = small.width() as f64 / gray.width() as f64;
        let (w, h) = small.dimensions();
        let (tx, ty) = sobel(&small);
        let mut pts = Vec::new();
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let i = (y * w + x) as usize;
                if (tx[i] * tx[i] + ty[i] * ty[i]).sqrt() >= mag_thresh {
                    pts.push((x, y, ty[i].atan2(tx[i])));
                }
            }
        }
        let step = (pts.len() / 400).max(1);
        let pts = pts.into_iter().step_by(step).collect();
        let sil_small = if s < 1.0 { downscale(silhouette, 1.0 / s) } else { silhouette.clone() };
        let sil_in = erode(&sil_small, 2.0);
        let cells = (0..(w * h) as usize)
            .map(|i| {
                let ori = if (tx[i] * tx[i] + ty[i] * ty[i]).sqrt() >= 0.5 * mag_thresh { encode_angle(tx[i], ty[i]) } else { 0 };
                ori | if sil_in.as_raw()[i] >= 128 { SIL_BIT } else { 0 }
            })
            .collect();
        ShapeVerifyView { scale, k, w, h, pts, cells }
    }

    pub fn bytes(&self) -> usize {
        self.cells.len() * 2 + self.pts.len() * 12
    }
}

/// Dense check of a shape-matcher hypothesis: strong canonical edges, rendered at the
/// detected scale and rotated into the image, must meet image gradients of the same
/// orientation (within one 22.5-degree bin, 1 px slack). Returns the agreeing fraction.
/// `canonical`: the variant's canonical size (px); `view` is at the hypothesis' scale.
/// `slack`: how far (image px) a template edge point may land from its rigid position and
/// still count, so mild non-rigid warps (cloth, cylinders) verify; the reverse check gets the
/// same slack in template cells.
#[allow(clippy::too_many_arguments)]
fn verify_shape(view: &ShapeVerifyView, canonical: (u32, u32), sim: &Similarity, gx: &[f32], gy: &[f32], w: u32, h: u32, mag_thresh: f32, slack: i64) -> f64 {
    if view.pts.len() < 12 {
        return 0.0;
    }
    let k = view.k;
    let (mut ok, mut n) = (0usize, 0usize);
    for &(x, y, a) in &view.pts {
        let c = pt((x as f64 + 0.5) / k, (y as f64 + 0.5) / k);
        let f = sim.map(&c);
        let (fx, fy) = (f.x.round() as i64, f.y.round() as i64);
        if fx < 1 || fy < 1 || fx >= w as i64 - 1 || fy >= h as i64 - 1 {
            continue;
        }
        n += 1;
        let want = a as f64 + sim.angle;
        'nb: for dy in -slack..=slack {
            for dx in -slack..=slack {
                let (xx, yy) = (fx + dx, fy + dy);
                if xx < 0 || yy < 0 || xx >= w as i64 || yy >= h as i64 {
                    continue;
                }
                let i = (yy * w as i64 + xx) as usize;
                if (gx[i] * gx[i] + gy[i] * gy[i]).sqrt() < 0.5 * mag_thresh {
                    continue;
                }
                let mut d = (gy[i].atan2(gx[i]) as f64 - want).rem_euclid(PI);
                if d > PI / 2.0 {
                    d = PI - d;
                }
                if d < PI / 8.0 {
                    ok += 1;
                    break 'nb;
                }
            }
        }
    }
    if n < 12 {
        return 0.0;
    }
    let recall = ok as f64 / n as f64;
    // Reverse check: strong image edges that fall inside the (eroded) silhouette must be
    // explained by a template edge of the same orientation. Clutter that happens to
    // contain the template's edges fails here.
    let Some(inv) = Homography::from_similarity(sim).inverse() else { return 0.0 };
    let (cw, ch) = (canonical.0 as f64, canonical.1 as f64);
    let poly: Vec<Pt> = [pt(0.0, 0.0), pt(cw, 0.0), pt(cw, ch), pt(0.0, ch)].iter().map(|p| sim.map(p)).collect();
    let Some(bb) = BBox::of(&poly) else { return 0.0 };
    let (sw, sh) = (view.w as i64, view.h as i64);
    // Slack in template cells: view px per image px is k / scale.
    let cslack = ((slack as f64 * k / sim.scale).ceil() as i64).max(1);
    let (mut explained, mut m) = (0usize, 0usize);
    for fy in (bb.y0.max(1.0) as i64)..(bb.y1.min(h as f64 - 2.0) as i64) {
        for fx in (bb.x0.max(1.0) as i64)..(bb.x1.min(w as f64 - 2.0) as i64) {
            let i = (fy * w as i64 + fx) as usize;
            if (gx[i] * gx[i] + gy[i] * gy[i]).sqrt() < mag_thresh {
                continue;
            }
            let c = inv.map(&pt(fx as f64 + 0.5, fy as f64 + 0.5));
            let (u, v) = ((c.x * k) as i64, (c.y * k) as i64);
            if u < 1 || v < 1 || u >= sw - 1 || v >= sh - 1 || view.cells[(v * sw + u) as usize] & SIL_BIT == 0 {
                continue;
            }
            m += 1;
            let want = gy[i].atan2(gx[i]) as f64 - sim.angle;
            'nb: for dy in -cslack..=cslack {
                for dx in -cslack..=cslack {
                    let (uu, vv) = (u + dx, v + dy);
                    if uu < 0 || vv < 0 || uu >= sw || vv >= sh {
                        continue;
                    }
                    let code = view.cells[(vv * sw + uu) as usize] & !SIL_BIT;
                    if code == 0 {
                        continue;
                    }
                    let mut d = (decode_angle(code) - want).rem_euclid(PI);
                    if d > PI / 2.0 {
                        d = PI - d;
                    }
                    if d < PI / 8.0 {
                        explained += 1;
                        break 'nb;
                    }
                }
            }
        }
    }
    let precision = if m < 8 { 1.0 } else { explained as f64 / m as f64 };
    recall.min(precision)
}

/// Silhouette convex hull in template px (pixel corners).
pub fn silhouette_hull(sil: &GrayImage) -> Vec<Pt> {
    let mut pts = Vec::new();
    let (w, h) = sil.dimensions();
    for y in 0..h {
        let mut first = None;
        let mut last = None;
        for x in 0..w {
            if sil.get_pixel(x, y)[0] >= 128 {
                first.get_or_insert(x);
                last = Some(x);
            }
        }
        if let (Some(a), Some(b)) = (first, last) {
            pts.extend_from_slice(&[pt(a as f64, y as f64), pt(a as f64, y as f64 + 1.0), pt(b as f64 + 1.0, y as f64), pt(b as f64 + 1.0, y as f64 + 1.0)]);
        }
    }
    if pts.is_empty() {
        if let Some((x0, y0, x1, y1)) = mask_bbox(sil, 1) {
            return vec![pt(x0 as f64, y0 as f64), pt(x1 as f64 + 1.0, y0 as f64), pt(x1 as f64 + 1.0, y1 as f64 + 1.0), pt(x0 as f64, y1 as f64 + 1.0)];
        }
        return vec![pt(0.0, 0.0), pt(w as f64, 0.0), pt(w as f64, h as f64), pt(0.0, h as f64)];
    }
    convex_hull(&pts)
}

/// Map a geometry from image coordinates (`p_img`) to frame coordinates
/// `p_frame = offset + scale * p_img`.
pub fn transform_geometry(g: &Geometry, scale: f64, ox: f64, oy: f64) -> Geometry {
    let t = Homography { h: [scale, 0.0, ox, 0.0, scale, oy, 0.0, 0.0, 1.0] };
    match g {
        Geometry::Homography(h) => Geometry::Homography(t.compose(h)),
        Geometry::Cylinder(c) => {
            let mut c2 = *c;
            c2.post = t.compose(&c.post);
            Geometry::Cylinder(c2)
        }
        Geometry::Tps(tp) => {
            let mut t2 = tp.clone();
            for v in t2.ax.iter_mut().chain(t2.ay.iter_mut()).chain(t2.wx.iter_mut()).chain(t2.wy.iter_mut()) {
                *v *= scale;
            }
            t2.ax[0] += ox;
            t2.ay[0] += oy;
            Geometry::Tps(t2)
        }
    }
}

/// A frame rectangle and the factor it is processed at (frame px per image px).
#[derive(Clone, Copy, Debug)]
struct RegionSpec {
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    scale: f64,
}

pub struct Detector {
    pub cfg: DetectorConfig,
    pub models: Vec<VariantModel>,
    /// Generated variants (mono, inverted, ...) vote for their source variant: they share
    /// its canonical coordinates.
    pub group: Vec<usize>,
    extractor: Box<dyn FeatureExtractor>,
    index: Option<SharedIndex>,
    /// GPU shape matcher over every shape-routed variant's edge templates.
    shape: Option<GpuShapeMatcher>,
    /// Verification views per shape-routed model index, one per template scale.
    shape_verify: HashMap<usize, Vec<ShapeVerifyView>>,
    tiles: Option<TileScheduler>,
    proposal: Option<ProposalModel>,
    calibration: Option<ScoreCalibration>,
    /// When enabled: the current keyframe's host-side intermediates (see [`KeyframeTrace`]).
    trace: Mutex<Option<KeyframeTrace>>,
    frame_ops: GpuFrameOps,
    /// Per-stage wall time (detect.*), read and reset by the runner.
    pub timer: StageTimer,
}

impl Detector {
    pub fn new(lib: &Library, extractor: Box<dyn FeatureExtractor>, cfg: DetectorConfig, gpu: Arc<GpuContext>) -> Result<Detector> {
        let models: Vec<VariantModel> = lib
            .entries
            .iter()
            .map(|e| VariantModel {
                id: e.template.id.clone(),
                info: template_info(e.template.width(), e.template.height(), silhouette_hull(&e.template.silhouette)),
                route: e.info.texture.route,
                edges: e.edges.clone(),
                gray: feature_gray(&e.template.rgba),
                silhouette: e.template.silhouette.clone(),
                palette: PaletteProbe::new(&e.template.rgba, &e.template.silhouette, 0xC0_10_u64 ^ e.template.id.to_string().len() as u64),
                edge: EdgeProbe::new(&e.template.silhouette, 0xED_6E_u64 ^ e.template.id.to_string().len() as u64),
            })
            .collect();
        let group = lib
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| match &e.meta.generated_from {
                Some(src) => lib.entries.iter().position(|o| o.template.id.brand == e.template.id.brand && &o.template.id.variant == src).unwrap_or(i),
                None => i,
            })
            .collect();
        let shape_templates: Vec<(usize, &[EdgeTemplate])> =
            models.iter().enumerate().filter(|(_, m): &(usize, &VariantModel)| m.route == Route::Shape && !m.edges.is_empty()).map(|(i, m)| (i, m.edges.as_slice())).collect();
        let shape = if cfg.enable_shape && !shape_templates.is_empty() { Some(GpuShapeMatcher::new(gpu.clone(), &shape_templates, cfg.shape.clone())?) } else { None };
        let shape_verify: HashMap<usize, Vec<ShapeVerifyView>> = if shape.is_some() {
            shape_templates
                .par_iter()
                .map(|&(i, edges)| {
                    let mut scales: Vec<f64> = edges.iter().map(|t| t.scale).collect();
                    scales.sort_by(f64::total_cmp);
                    scales.dedup();
                    let m = &models[i];
                    (i, scales.into_iter().map(|sc| ShapeVerifyView::new(&m.gray, &m.silhouette, sc, cfg.shape.mag_thresh)).collect())
                })
                .collect()
        } else {
            HashMap::new()
        };
        let frame_ops = GpuFrameOps::new(gpu.clone());
        let index = SharedIndex::build(lib, gpu)?;
        if let Some(ix) = &index {
            if ix.extractor != extractor.name() {
                bail!("library was built with '{}' but the detector uses '{}'; rebuild the library", ix.extractor, extractor.name());
            }
        }
        Ok(Detector { cfg, models, group, extractor, index, shape, shape_verify, tiles: None, proposal: None, calibration: None, trace: Mutex::new(None), frame_ops, timer: StageTimer::default() })
    }

    pub fn has_keypoint_index(&self) -> bool {
        self.index.is_some()
    }

    /// Keypoint detections on several images (crops / scales of one frame) with a single
    /// k-NN call: every call scans the whole library index, so regions share one scan.
    /// Each entry is (image, frame px per image px, x offset, y offset).
    fn keypoint_detections(&self, imgs: &[(GrayImage, f64, f64, f64)]) -> Result<Vec<Detection>> {
        let Some(index) = &self.index else { return Ok(Vec::new()) };
        let feats: Vec<Features> = self.timer.time("detect.extract", || imgs.par_iter().map(|(img, ..)| self.extractor.extract(img, None)).collect::<Result<_>>())?;
        let mut all = BinaryDescriptors::new(feats.first().map_or(32, |f| f.descriptors.bytes_per));
        for f in &feats {
            all.extend(&f.descriptors);
        }
        self.record(|t| {
            for ((img, scale, ox, oy), f) in imgs.iter().zip(&feats) {
                let keypoints = f.keypoints.iter().map(|k| (k.x, k.y, k.size)).collect();
                t.regions.push(RegionTrace { img: img.clone(), scale: *scale, ox: *ox, oy: *oy, keypoints });
            }
        });
        let knn = self.timer.time("detect.match", || index.matcher.knn(&all, self.cfg.knn))?;
        let mut out = Vec::new();
        let mut start = 0;
        for ((img, scale, ox, oy), f) in imgs.iter().zip(&feats) {
            let n = f.keypoints.len();
            let mut dets = self.vote_and_fit(index, img, f, &knn[start..start + n]);
            start += n;
            if *scale != 1.0 || *ox != 0.0 || *oy != 0.0 {
                for d in &mut dets {
                    d.geometry = transform_geometry(&d.geometry, *scale, *ox, *oy);
                    for (_, p) in &mut d.inliers {
                        *p = pt(ox + scale * p.x, oy + scale * p.y);
                    }
                }
            }
            out.extend(dets);
        }
        self.record(|t| t.keypoint_dets.extend(out.iter().cloned()));
        Ok(out)
    }

    /// k-NN votes -> per-variant Hough clusters -> geometric fits, in `img` coordinates.
    fn vote_and_fit(&self, index: &SharedIndex, img: &GrayImage, feats: &Features, knn: &[Vec<(usize, u32)>]) -> Vec<Detection> {
        let t_fit = Instant::now();
        let debug = env::var_os("BRANDMASK_DEBUG").is_some();
        let mut per_variant: HashMap<usize, Vec<Correspondence>> = HashMap::new();
        let mut votes = 0usize;
        let mut voted: Vec<usize> = Vec::with_capacity(self.cfg.knn);
        for (qi, nn) in knn.iter().enumerate() {
            let Some(&(_, d1)) = nn.first() else { continue };
            if debug {
                let k = &feats.keypoints[qi];
                let names: Vec<String> = nn.iter().take(4).map(|&(i, d)| format!("{}:{}", self.models[index.entries[i].variant].id, d)).collect();
                eprintln!("[nn] {:.1} {:.1} {:.1} {}", k.x, k.y, k.size, names.join(" "));
            }
            let limit = ((d1 as f32 * self.cfg.vote_slack) as u32).min(self.cfg.max_distance);
            let k = &feats.keypoints[qi];
            voted.clear();
            // Neighbours come sorted by distance, so the first hit per group is its best.
            for &(i, d) in nn.iter().take_while(|&&(_, d)| d <= limit) {
                let e = &index.entries[i];
                let group = self.group[e.variant];
                if voted.contains(&group) {
                    continue;
                }
                voted.push(group);
                votes += 1;
                per_variant.entry(group).or_default().push(Correspondence {
                    variant: group,
                    tpl: pt(e.kp.x as f64, e.kp.y as f64),
                    frame: pt(k.x as f64, k.y as f64),
                    tpl_size: e.kp.size as f64,
                    tpl_angle: e.kp.angle as f64,
                    frame_size: k.size as f64,
                    frame_angle: k.angle as f64,
                    distance: d,
                });
            }
        }
        if debug {
            eprintln!("[detect] {}x{}: {} features, {} index entries, {} votes over {} variant groups", img.width(), img.height(), feats.keypoints.len(), index.entries.len(), votes, per_variant.len());
        }
        self.record(|t| {
            for (v, corrs) in &per_variant {
                let name = self.models[*v].id.to_string();
                match t.votes.iter_mut().find(|(n, _)| *n == name) {
                    Some(e) => e.1 += corrs.len(),
                    None => t.votes.push((name, corrs.len())),
                }
            }
            t.votes.sort_by(|a, b| b.1.cmp(&a.1));
        });
        let mut variants: Vec<usize> = per_variant.keys().copied().collect();
        variants.sort_unstable();
        let min_inliers = self.cfg.fit.min_inliers;
        let out: Vec<Detection> = variants
            .par_iter()
            .flat_map_iter(|&v| {
                let corrs = &per_variant[&v];
                let info = &self.models[v].info;
                let all_t: Vec<Pt> = corrs.iter().map(|c| c.tpl).collect();
                let all_f: Vec<Pt> = corrs.iter().map(|c| c.frame).collect();
                // A cluster smaller than min_inliers can never yield an accepted fit.
                let clusters: Vec<Vec<usize>> = if corrs.len() < min_inliers {
                    Vec::new()
                } else {
                    let cl = hough_clusters(corrs, info.centre, info.w.max(info.h), &self.cfg.hough);
                    let cl = if self.cfg.merge_clusters { merge_overlapping(cl) } else { cl };
                    cl.into_iter().filter(|c| c.len() >= min_inliers).collect()
                };
                if debug && !clusters.is_empty() {
                    eprintln!("[detect]   {}: {} matches, clusters {:?}", self.models[v].id, corrs.len(), clusters.iter().map(|c| c.len()).collect::<Vec<_>>());
                }
                let mut dets = Vec::new();
                for cluster in clusters {
                    let t: Vec<Pt> = cluster.iter().map(|&i| all_t[i]).collect();
                    let f: Vec<Pt> = cluster.iter().map(|&i| all_f[i]).collect();
                    let fit = fit_geometry(&t, &f, info, &self.cfg.fit);
                    self.record(|tr| tr.clusters.push(ClusterTrace { variant: self.models[v].id.to_string(), size: cluster.len(), fit: fit.as_ref().map(|f| (f.geometry.kind_name().to_string(), f.inliers.len(), f.coverage)) }));
                    if debug {
                        eprintln!("[detect]     {} cluster {} -> {:?}", self.models[v].id, cluster.len(), fit.as_ref().map(|f| (f.geometry.kind_name(), f.inliers.len(), (f.coverage * 100.0).round())));
                    }
                    let Some(fit) = fit else { continue };
                    // Re-collect inliers from all of this variant's matches.
                    let thr2 = (self.cfg.fit.ransac.thresh * 1.5).powi(2);
                    let inl: Vec<(Pt, Pt)> = (0..all_t.len()).filter(|&i| (fit.geometry.map(&all_t[i]) - all_f[i]).norm_squared() < thr2).map(|i| (all_t[i], all_f[i])).collect();
                    let score = inl.len() as f64 * (0.5 + 0.5 * fit.coverage);
                    let evidence = [inl.len() as f64, fit.coverage, f64::NAN, f64::NAN];
                    dets.push(Detection { variant: v, id: self.models[v].id.clone(), geometry: fit.geometry, inliers: inl, coverage: fit.coverage, score, source: DetectionSource::Keypoint, evidence });
                }
                dets
            })
            .collect();
        self.timer.add("detect.cluster_fit", t_fit.elapsed().as_secs_f64() * 1000.0);
        out
    }

    /// Shape matcher over the whole frame: one pyramid, one GPU call for all levels, then
    /// dense verification of the best candidates on the level each was found at.
    /// Shape detections on frame rectangles (x0, y0, w, h) of the GPU-resident `gray`: each
    /// rectangle's pyramid is built on the GPU (area downscale to `base_ds`, CLAHE, then
    /// `shape_level_step` per level) and all levels go to the matcher in one call. Only
    /// levels holding candidates are read back, for verification.
    fn shape_detections(&self, gray: &GpuGray, rects: &[(u32, u32, u32, u32)], base_ds: f64) -> Result<Vec<Detection>> {
        let Some(matcher) = &self.shape else { return Ok(Vec::new()) };
        let ops = &self.frame_ops;
        let min_side = self.models.iter().flat_map(|m| m.edges.first()).map(|t| (t.scale * t.canonical_w.max(t.canonical_h)).ceil() as u32).min().unwrap_or(1);
        // (level, frame px per level px, x offset, y offset) for every level of every rect.
        let levels: Vec<(GpuGray, f64, f64, f64)> = self.timer.time("detect.shape.pyramid", || -> Result<_> {
            let mut enc = ops.encoder();
            let mut levels = Vec::new();
            for &(x0, y0, w, h) in rects {
                let (bw, bh) = (((w as f64 / base_ds).round() as u32).max(1), ((h as f64 / base_ds).round() as u32).max(1));
                let base = ops.resample(&mut enc, gray, x0, y0, w, h, bw, bh)?;
                for lv in gpu_pyramid(ops, &mut enc, base, self.cfg.shape_level_step, min_side)? {
                    let scale = w as f64 / lv.w as f64;
                    levels.push((lv, scale, x0 as f64, y0 as f64));
                }
            }
            ops.submit(enc);
            Ok(levels)
        })?;
        let refs: Vec<&GpuGray> = levels.iter().map(|(g, ..)| g).collect();
        let matches = self.timer.time("detect.shape.match", || matcher.match_pyramid_gpu(&refs))?;
        self.record(|t| t.shape_hits += matches.len());
        let t_verify = Instant::now();
        // Coarse NMS per variant (in frame px, across levels) before dense verification.
        struct Cand {
            level: usize,
            variant: usize,
            template: usize,
            x: f64,
            y: f64,
            fx: f64,
            fy: f64,
            score: f32,
        }
        // Kept candidates bucketed on a coarse frame grid, so the "how many near this one"
        // test only scans the cells within reach.
        const CELL: f64 = 32.0;
        let mut cands: Vec<Cand> = Vec::new();
        let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        for (level, m) in matches {
            if cands.len() >= self.cfg.shape_max_candidates {
                break;
            }
            let t = &self.models[m.variant].edges[m.template];
            let (_, sc, ox, oy) = levels[level];
            let r = 0.4 * sc * t.scale * t.canonical_w.max(t.canonical_h);
            let (fx, fy) = (ox + m.x * sc, oy + m.y * sc);
            let (cx, cy, reach) = ((fx / CELL).floor() as i64, (fy / CELL).floor() as i64, (r / CELL).ceil() as i64);
            let (mut near, mut same) = (0usize, false);
            for gy in cy - reach..=cy + reach {
                for gx in cx - reach..=cx + reach {
                    for &i in grid.get(&(gx, gy)).map(Vec::as_slice).unwrap_or(&[]) {
                        let c = &cands[i];
                        if (c.fx - fx).powi(2) + (c.fy - fy).powi(2) < r * r {
                            near += 1;
                            same |= c.variant == m.variant;
                        }
                    }
                }
            }
            if same || near >= self.cfg.shape_cands_per_site {
                continue;
            }
            grid.entry((cx, cy)).or_default().push(cands.len());
            cands.push(Cand { level, variant: m.variant, template: m.template, x: m.x, y: m.y, fx, fy, score: m.score });
        }
        let debug = env::var_os("BRANDMASK_DEBUG").is_some();
        if debug {
            eprintln!("[shape] {} levels, {} candidates", levels.len(), cands.len());
        }
        let mut used: Vec<usize> = cands.iter().map(|c| c.level).collect();
        used.sort_unstable();
        used.dedup();
        // Read back only the levels that hold candidates; gradients for verification.
        let hosts: HashMap<usize, GrayImage> = used.iter().map(|&l| ops.read_gray(&levels[l].0).map(|g| (l, g))).collect::<Result<_>>()?;
        let grads: HashMap<usize, (Vec<f32>, Vec<f32>)> = hosts.par_iter().map(|(&l, g)| (l, sobel(g))).collect();
        self.record(|t| {
            let mut ls: Vec<&usize> = hosts.keys().collect();
            ls.sort();
            for &l in ls {
                t.shape_levels.push((l, hosts[&l].clone(), levels[l].1, levels[l].2, levels[l].3));
            }
        });
        let out: Vec<Detection> = cands
            .par_iter()
            .filter_map(|c| {
                let v = c.variant;
                let (_, lv_scale, ox, oy) = levels[c.level];
                let img = &hosts[&c.level];
                let (gx, gy) = &grads[&c.level];
                let t_sim = self.models[v].edges[c.template].to_frame(c.x, c.y);
                let view = self.shape_verify.get(&v).and_then(|vs| vs.iter().min_by(|a, b| (a.scale - t_sim.scale).abs().total_cmp(&(b.scale - t_sim.scale).abs())))?;
                let side = t_sim.scale * self.models[v].gray.width().max(self.models[v].gray.height()) as f64;
                let slack = ((self.cfg.shape_verify_slack * side).round() as i64).max(1);
                let ver = verify_shape(view, self.models[v].gray.dimensions(), &t_sim, gx, gy, img.width(), img.height(), self.cfg.shape.mag_thresh, slack);
                if debug {
                    let t = &self.models[v].edges[c.template];
                    eprintln!("[shape] L{} {} rot {} score {:.2} verify {:.2} at frame ({:.0}, {:.0}) side {:.0}", c.level, self.models[v].id, t.rot_deg, c.score, ver, c.fx, c.fy, lv_scale * t.scale * t.canonical_w.max(t.canonical_h));
                }
                self.record(|t| {
                    let tpl = &self.models[v].edges[c.template];
                    t.candidates.push(CandidateTrace { level: c.level, variant: self.models[v].id.to_string(), rot_deg: tpl.rot_deg, score: c.score, verify: ver, passed: ver >= self.cfg.shape_verify, frame_xy: (c.fx, c.fy), side: lv_scale * tpl.scale * tpl.canonical_w.max(tpl.canonical_h) });
                });
                if ver < self.cfg.shape_verify {
                    return None;
                }
                let g = transform_geometry(&Geometry::Homography(Homography::from_similarity(&t_sim)), lv_scale, ox, oy);
                Some(Detection { variant: v, id: self.models[v].id.clone(), geometry: g, inliers: Vec::new(), coverage: 1.0, score: c.score as f64 * ver * 40.0, source: DetectionSource::Shape, evidence: [c.score as f64, ver, f64::NAN, f64::NAN] })
            })
            .collect();
        self.timer.add("detect.shape.verify", t_verify.elapsed().as_secs_f64() * 1000.0);
        self.record(|t| {
            t.shape_dets.extend(out.iter().cloned());
            t.candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        });
        Ok(out)
    }

    /// Puts both branches on one scale before they are compared: each detection gets its
    /// colour-palette and sharp-outline evidence from the host frame; with a calibration, its score becomes its
    /// probability of being correct, and detections below `min_confidence` are dropped.
    /// `host_scale`: host-frame px per detection px (the detector may run on a downscaled frame).
    fn normalise(&self, mut dets: Vec<Detection>, host: Option<&RgbImage>, host_scale: f64) -> Vec<Detection> {
        if let Some(frame) = host {
            dets.par_iter_mut().for_each(|d| {
                let m = &self.models[d.variant];
                d.evidence[2] = m.palette.score(&d.geometry, frame, host_scale);
                d.evidence[3] = m.edge.score(&d.geometry, frame, host_scale);
            });
        }
        let Some(cal) = &self.calibration else { return dets };
        dets.into_iter()
            .filter_map(|mut d| {
                d.score = cal.prob(&d);
                (d.score >= self.cfg.min_confidence).then_some(d)
            })
            .collect()
    }

    /// Runs `f` on the trace when tracing is enabled (never copies anything off the GPU).
    fn record(&self, f: impl FnOnce(&mut KeyframeTrace)) {
        if let Some(t) = self.trace.lock().expect("trace lock").as_mut() {
            f(t);
        }
    }

    /// Start recording the next keyframe's intermediates ([`Detector::take_trace`]).
    pub fn enable_trace(&mut self) {
        *self.trace.get_mut().expect("trace lock") = Some(KeyframeTrace::default());
    }

    /// The recorded trace (tracing stops).
    pub fn take_trace(&mut self) -> Option<KeyframeTrace> {
        self.trace.get_mut().expect("trace lock").take()
    }

    /// Set the per-branch score calibration (see [`ScoreCalibration`]).
    pub fn set_calibration(&mut self, cal: ScoreCalibration) {
        self.calibration = Some(cal);
    }

    /// Greedy NMS after [`Detector::normalise`]: same brand and IoU > nms_iou -> keep the
    /// higher score.
    fn nms(&self, dets: Vec<Detection>, host: Option<&RgbImage>, host_scale: f64) -> Vec<Detection> {
        let mut dets = self.normalise(dets, host, host_scale);
        dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        let mut kept: Vec<(Detection, BBox)> = Vec::new();
        for d in dets {
            let Some(bb) = d.frame_bbox(&self.models[d.variant].info) else { continue };
            if kept.iter().any(|(k, kb)| k.id.brand == d.id.brand && kb.iou(&bb) > self.cfg.nms_iou) {
                continue;
            }
            kept.push((d, bb));
        }
        let out: Vec<Detection> = kept.into_iter().map(|(d, _)| d).collect();
        self.record(|t| t.merged = out.clone());
        out
    }

    /// Keypoint detections on frame regions of the GPU-resident, already equalised frame
    /// `eq` ([`Detector::equalise`]): each region is cropped and area-downscaled by its
    /// `scale` on the GPU, read back for feature extraction, and all regions share one k-NN
    /// call.
    fn keypoint_regions(&self, gray: &GpuGray, specs: &[RegionSpec]) -> Result<Vec<Detection>> {
        if self.index.is_none() || specs.is_empty() {
            return Ok(Vec::new());
        }
        let ops = &self.frame_ops;
        let imgs: Vec<(GrayImage, f64, f64, f64)> = self.timer.time("detect.prep", || -> Result<_> {
            let mut enc = ops.encoder();
            let mut gpu = Vec::new();
            for r in specs {
                let (dw, dh) = (((r.w as f64 / r.scale).round() as u32).max(1), ((r.h as f64 / r.scale).round() as u32).max(1));
                let img = ops.resample(&mut enc, gray, r.x0, r.y0, r.w, r.h, dw, dh)?;
                gpu.push((img, r.w as f64 / dw as f64, r.x0 as f64, r.y0 as f64));
            }
            ops.submit(enc);
            gpu.into_iter().map(|(g, s, x, y)| ops.read_gray(&g).map(|h| (h, s, x, y))).collect()
        })?;
        self.keypoint_detections(&imgs)
    }

    fn shape_regions(&self, gray: &GpuGray, rects: &[(u32, u32, u32, u32)]) -> Result<Vec<Detection>> {
        if !self.cfg.enable_shape || rects.is_empty() {
            return Ok(Vec::new());
        }
        let ds = (gray.w.max(gray.h) as f64 / self.cfg.shape_base_side as f64).max(1.0);
        self.timer.time("detect.shape", || self.shape_detections(gray, rects, ds))
    }

    /// The frame contrast-equalised (CLAHE over the whole frame) once per keyframe, on the
    /// GPU. Every region is cropped from this, so where a region's edges fall never changes
    /// the pixels the matchers see.
    fn equalise(&self, gray: &GpuGray) -> GpuGray {
        if !self.cfg.clahe {
            let mut enc = self.frame_ops.encoder();
            let copy = self.frame_ops.crop(&mut enc, gray, 0, 0, gray.w, gray.h).expect("whole-frame crop");
            self.frame_ops.submit(enc);
            return copy;
        }
        self.timer.time("detect.clahe", || {
            let mut enc = self.frame_ops.encoder();
            let eq = self.frame_ops.clahe(&mut enc, gray, self.cfg.clahe_tiles, self.cfg.clahe_clip);
            self.frame_ops.submit(enc);
            eq
        })
    }

    /// Gate keyframe detection with a branding-region proposal model (see [`ProposalModel`]).
    pub fn set_proposal(&mut self, model: ProposalModel) {
        self.proposal = Some(model);
    }

    /// The GPU frame kernels (upload a frame once, derive everything on the GPU).
    pub fn frame_ops(&self) -> &GpuFrameOps {
        &self.frame_ops
    }

    /// Single pass at native resolution (still images, small frames).
    /// `host`: the decoded RGB frame, for colour evidence (optional).
    pub fn detect(&self, gray: &GrayImage, host: Option<&RgbImage>) -> Result<Vec<Detection>> {
        let g = self.equalise(&self.frame_ops.upload_gray(gray));
        let (w, h) = (g.w, g.h);
        let mut d = self.keypoint_regions(&g, &[RegionSpec { x0: 0, y0: 0, w, h, scale: 1.0 }])?;
        d.extend(self.shape_regions(&g, &[(0, 0, w, h)])?);
        Ok(self.nms(d, host, host.map_or(1.0, |f| f.width() as f64 / w as f64)))
    }

    /// [`Detector::detect_frame`] on a host gray frame (uploaded first; no proposal gate, no
    /// colour evidence).
    pub fn detect_keyframe(&mut self, gray: &GrayImage) -> Result<Vec<Detection>> {
        let g = self.frame_ops.upload_gray(gray);
        self.detect_frame(None, &g, None)
    }

    /// Video keyframe on a GPU-resident frame. With a proposal model and the RGB frame,
    /// keypoints and shapes only run inside the proposed regions (big regions' keypoints at
    /// half resolution). Otherwise frames wider than `multiscale_above` run keypoints at half
    /// resolution plus the next native tile, and shapes over the whole frame.
    pub fn detect_frame(&mut self, rgb: Option<&GpuRgb>, gray: &GpuGray, host: Option<&RgbImage>) -> Result<Vec<Detection>> {
        let (w, h) = (gray.w, gray.h);
        let eq = self.equalise(gray);
        let gray = &eq;
        let host_scale = host.map_or(1.0, |f| f.width() as f64 / w as f64);
        if let (Some(proposal), Some(rgb)) = (&self.proposal, rgb) {
            let heat = self.timer.time("detect.proposal", || proposal.heatmap(&self.frame_ops, rgb))?;
            // Regions come in RGB-frame px; the gray frame may be smaller (work resolution).
            let k = w as f64 / rgb.w as f64;
            let rects: Vec<(u32, u32, u32, u32)> = heat
                .regions(self.cfg.proposal_thresh, self.cfg.proposal_dilate, rgb.w, rgb.h)
                .iter()
                .filter_map(|r| {
                    let (x0, y0) = (((r.x0 * k).floor() as u32).min(w - 1), ((r.y0 * k).floor() as u32).min(h - 1));
                    let (x1, y1) = (((r.x1 * k).ceil() as u32).min(w), ((r.y1 * k).ceil() as u32).min(h));
                    (x1 > x0 && y1 > y0).then_some((x0, y0, x1 - x0, y1 - y0))
                })
                .collect();
            self.record(|t| {
                t.proposal = Some(heat.clone());
                t.rects = rects.clone();
            });
            let specs: Vec<RegionSpec> = rects.iter().map(|&(x0, y0, rw, rh)| RegionSpec { x0, y0, w: rw, h: rh, scale: (if rw.max(rh) > self.cfg.tile { 2.0f64 } else { 1.0 }).max(self.cfg.region_scale) }).collect();
            let mut dets = self.keypoint_regions(gray, &specs)?;
            dets.extend(self.shape_regions(gray, &rects)?);
            return Ok(self.nms(dets, host, host_scale));
        }
        let mut specs = vec![RegionSpec { x0: 0, y0: 0, w, h, scale: self.cfg.region_scale }];
        if w > self.cfg.multiscale_above {
            let (tile, overlap) = (self.cfg.tile, self.cfg.tile_overlap);
            let t = self.tiles.get_or_insert_with(|| TileScheduler::new(w, h, tile, overlap)).next_tile();
            specs = vec![RegionSpec { x0: 0, y0: 0, w, h, scale: 2.0f64.max(self.cfg.region_scale) }, RegionSpec { x0: t.x0, y0: t.y0, w: t.w, h: t.h, scale: self.cfg.region_scale }];
        }
        let mut dets = self.keypoint_regions(gray, &specs)?;
        dets.extend(self.shape_regions(gray, &[(0, 0, w, h)])?);
        Ok(self.nms(dets, host, host_scale))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    /// Dark "L" on mid-grey, 200x160 canonical px, and its silhouette.
    fn l_mark() -> (GrayImage, GrayImage) {
        let inside = |x: u32, y: u32| (40..80).contains(&x) && (20..140).contains(&y) || (40..160).contains(&x) && (100..140).contains(&y);
        let gray = GrayImage::from_fn(200, 160, |x, y| Luma([if inside(x, y) { 20 } else { 128 }]));
        let sil = GrayImage::from_fn(200, 160, |x, y| Luma([if inside(x, y) { 255 } else { 0 }]));
        (gray, sil)
    }

    /// Renders `gray` into a w x h mid-grey frame at `sim` (canonical -> frame), nearest sample.
    fn render(gray: &GrayImage, sim: &Similarity, w: u32, h: u32) -> GrayImage {
        let inv = Homography::from_similarity(sim).inverse().unwrap();
        GrayImage::from_fn(w, h, |x, y| {
            let c = inv.map(&pt(x as f64 + 0.5, y as f64 + 0.5));
            let (u, v) = (c.x.floor() as i64, c.y.floor() as i64);
            let v = if u < 0 || v < 0 || u >= gray.width() as i64 || v >= gray.height() as i64 { 128 } else { gray.get_pixel(u as u32, v as u32)[0] };
            Luma([v])
        })
    }

    #[test]
    fn verify_accepts_the_true_pose_and_rejects_shifted_or_wrong_scale_poses() {
        let (gray, sil) = l_mark();
        let mag = ShapeConfig::default().mag_thresh;
        let truth = Similarity { scale: 0.5, angle: 30f64.to_radians(), tx: 180.0, ty: 60.0 };
        let frame = render(&gray, &truth, 400, 300);
        let (gx, gy) = sobel(&frame);
        let view = ShapeVerifyView::new(&gray, &sil, 0.5, mag);
        let score = |sim: &Similarity, view: &ShapeVerifyView| verify_shape(view, gray.dimensions(), sim, &gx, &gy, 400, 300, mag, 1);

        let at_truth = score(&truth, &view);
        assert!(at_truth > 0.9, "true pose scored {at_truth}");
        let shifted = Similarity { tx: truth.tx + 25.0, ..truth };
        assert!(score(&shifted, &view) < 0.5, "pose shifted 25 px scored {}", score(&shifted, &view));
        let rotated = Similarity { angle: truth.angle + 45f64.to_radians(), ..truth };
        assert!(score(&rotated, &view) < 0.5, "pose rotated 45 deg scored {}", score(&rotated, &view));
        let big = Similarity { scale: 0.8, ..truth };
        let big_view = ShapeVerifyView::new(&gray, &sil, 0.8, mag);
        assert!(score(&big, &big_view) < 0.5, "pose at 1.6x the true scale scored {}", score(&big, &big_view));
    }

    #[test]
    fn slack_verifies_a_cloth_like_warp_but_not_a_shifted_pose() {
        // The L rendered through a sinusoidal displacement (amplitude 4 px on a ~100 px logo,
        // like cloth): rigid +-1 px verification fails, 4% slack passes; a 25 px shift fails
        // either way.
        let (gray, sil) = l_mark();
        let mag = ShapeConfig::default().mag_thresh;
        let truth = Similarity { scale: 0.6, angle: 0.2, tx: 150.0, ty: 60.0 };
        let inv = Homography::from_similarity(&truth).inverse().unwrap();
        let frame = GrayImage::from_fn(400, 300, |x, y| {
            let (xf, yf) = (x as f64 + 0.5 + 4.0 * (y as f64 / 9.0).sin(), y as f64 + 0.5 + 4.0 * (x as f64 / 11.0).cos());
            let c = inv.map(&pt(xf, yf));
            let (u, v) = (c.x.floor() as i64, c.y.floor() as i64);
            Luma([if u < 0 || v < 0 || u >= gray.width() as i64 || v >= gray.height() as i64 { 128 } else { gray.get_pixel(u as u32, v as u32)[0] }])
        });
        let (gx, gy) = sobel(&frame);
        let view = ShapeVerifyView::new(&gray, &sil, 0.6, mag);
        let side = 0.6 * 200.0;
        let slack = (0.04f64 * side).round() as i64;
        let score = |sim: &Similarity, s: i64| verify_shape(&view, gray.dimensions(), sim, &gx, &gy, 400, 300, mag, s);
        assert!(score(&truth, 1) < 0.7, "rigid verification should fail: {}", score(&truth, 1));
        assert!(score(&truth, slack) >= 0.7, "slack verification should pass: {}", score(&truth, slack));
        let shifted = Similarity { tx: truth.tx + 25.0, ..truth };
        assert!(score(&shifted, slack) < 0.5, "shifted pose with slack: {}", score(&shifted, slack));
    }

    #[test]
    fn angle_codes_round_trip_mod_pi() {
        for deg in [0.0f64, 10.0, 89.9, 90.0, 135.0, 179.9, -45.0, 200.0] {
            let a = deg.to_radians();
            let code = encode_angle(a.cos() as f32, a.sin() as f32);
            assert!((1..=ANGLE_CODES as u16).contains(&code), "{deg}: code {code}");
            let mut d = (decode_angle(code | SIL_BIT) - a).rem_euclid(PI);
            if d > PI / 2.0 {
                d = PI - d;
            }
            assert!(d < 1e-3, "{deg} deg decoded {d} rad away");
        }
    }
}

#[cfg(test)]
mod probes {
    use std::fs;

    use super::*;

    /// Best brute-force score per pyramid level of one library variant's edge templates on one
    /// frame. `BM_PROBE_FRAME=... BM_PROBE_VARIANT=data/library_bench/t-mobile/primary cargo
    /// test -p brandmask-detect --release probe_variant_on_frame -- --ignored --nocapture`
    #[test]
    #[ignore = "measurement probe on real data"]
    fn probe_variant_on_frame() {
        let (Ok(frame), Ok(variant)) = (env::var("BM_PROBE_FRAME"), env::var("BM_PROBE_VARIANT")) else { return };
        let edges: Vec<EdgeTemplate> = serde_json::from_slice(&fs::read(format!("{variant}/edges.json")).unwrap()).unwrap();
        let gray = image::open(&frame).unwrap().to_luma8();
        let cfg = DetectorConfig::default();
        let ds = (gray.width().max(gray.height()) as f64 / cfg.shape_base_side as f64).max(1.0);
        let ctx = Arc::new(GpuContext::new().unwrap());
        let ops = GpuFrameOps::new(ctx);
        let mut enc = ops.encoder();
        let g = ops.upload_gray(&gray);
        let small = ops.downscale(&mut enc, &g, ds).unwrap();
        let base = if env::var_os("BM_PROBE_NOCLAHE").is_some() { small } else { ops.clahe(&mut enc, &small, cfg.clahe_tiles, cfg.clahe_clip) };
        let gpu_levels = gpu_pyramid(&ops, &mut enc, base, cfg.shape_level_step, 64).unwrap();
        ops.submit(enc);
        let levels: Vec<GrayImage> = gpu_levels.iter().map(|l| ops.read_gray(l).unwrap()).collect();
        for free_bits in env::var("BM_PROBE_BITS").map(|s| s.split(",").map(|b| b.parse().unwrap()).collect::<Vec<u32>>()).unwrap_or(vec![4, 8]) {
            let m = GpuShapeMatcher::new(Arc::new(GpuContext::new().unwrap()), &[(0, &edges)], ShapeConfig { threshold: 0.4, free_bits, ..cfg.shape.clone() }).unwrap();
            let found = m.match_pyramid(&levels).unwrap();
            for l in 0..levels.len() {
                if let Some((_, b)) = found.iter().find(|(lv, _)| *lv == l) {
                    let sc = gray.width() as f64 / levels[l].width() as f64;
                    eprintln!("free_bits {free_bits} L{l}: best {:.2} rot {} at frame ({:.0}, {:.0})", b.score, edges[b.template].rot_deg, b.x * sc, b.y * sc);
                }
            }
        }
    }
}

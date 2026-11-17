//! Shape matcher for low-texture logos on the GPU: orientation bits -> T x T spreading ->
//! LINE-2D-style scoring of every rotated edge template at every stride-th position of every
//! image-pyramid level.
//!
//! A template only scores above threshold within a few percent of its own scale, so the
//! templates have one fixed size and scale is covered by the pyramid instead (the caller
//! builds the levels). Templates are packed and uploaded once ([`GpuShapeMatcher::new`]); each
//! frame uploads the levels and reads back all hits above threshold in one go.

use std::mem;
use std::sync::Arc;

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};
use image::GrayImage;

use brandmask_library::EdgeTemplate;

use crate::context::GpuContext;
use crate::frame::GpuGray;

#[derive(Clone, Debug)]
pub struct ShapeConfig {
    /// Minimum Sobel gradient magnitude for an orientation bit.
    pub mag_thresh: f32,
    /// Spreading neighbourhood T (also the anchor stride).
    pub spread: u32,
    /// Fraction of the maximum score a match must reach.
    pub threshold: f32,
    /// Templates with fewer features are skipped.
    pub min_features: usize,
    /// Spread pixels with up to this many orientation bits count fully; beyond it a match is
    /// worth less, down to 1 / (9 - free_bits) at all 8 bits (texture/noise matches anything).
    pub free_bits: u32,
    /// Hits kept per score band (16 bands; 16 bytes per hit).
    pub band_cap: u32,
}

impl Default for ShapeConfig {
    fn default() -> Self {
        ShapeConfig { mag_thresh: 60.0, spread: 8, threshold: 0.65, min_features: 16, free_bits: 4, band_cap: 1 << 16 }
    }
}

impl ShapeConfig {
    /// Best per-feature score in shape_match.wgsl (exact orientation on a clean pixel).
    fn max_feature_score(&self) -> f32 {
        10.0 * (9 - self.free_bits.min(8)) as f32
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ShapeMatch {
    pub variant: usize,
    /// Index into that variant's edge templates.
    pub template: usize,
    /// Anchor position (image px).
    pub x: f64,
    pub y: f64,
    /// Score / maximum score, 0..=1.
    pub score: f32,
}

/// Score bands of the hit buffer (threshold..1), and the most hits returned per call: the
/// best bands first, so a flood of weak hits (cluttered texture) cannot crowd out the best.
const HIT_BANDS: u32 = 16;
const HIT_KEEP: usize = 1 << 18;
/// Most re-runs with the bands zoomed into the top of the score range (see
/// [`GpuShapeMatcher::match_levels`]).
const MAX_ZOOMS: usize = 6;
/// Pyramid levels are tagged in the top 8 bits of a hit's template word.
const MAX_LEVELS: usize = 256;
const MAX_TEMPLATES: usize = 1 << 24;
/// Templates per queue submission. Bounds how long one submission runs: Windows resets the
/// device (TDR) past ~2 s, and the whole template set takes ~4.4 s on a 2-CU desktop iGPU.
const TEMPLATES_PER_SUBMIT: usize = 2048;
const FEATURE_OFFSET: i32 = 2048;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImageParams {
    w: u32,
    h: u32,
    mag_thresh: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpreadParams {
    w: u32,
    h: u32,
    t: u32,
    vertical: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatchParams {
    w: u32,
    h: u32,
    stride: u32,
    gw: u32,
    gh: u32,
    template_base: u32,
    cap: u32,
    level: u32,
    free_bits: u32,
    bands: u32,
    threshold: f32,
    band_lo: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackedTemplate {
    offset: u32,
    count: u32,
    need: u32,
    _pad: u32,
}

pub struct GpuShapeMatcher {
    ctx: Arc<GpuContext>,
    cfg: ShapeConfig,
    /// (variant, template index, feature count) per packed template.
    jobs: Vec<(usize, usize, u32)>,
    templates: wgpu::Buffer,
    features: wgpu::Buffer,
    orient: wgpu::ComputePipeline,
    spread: wgpu::ComputePipeline,
    matcher: wgpu::ComputePipeline,
}

fn pack_feature(dx: i16, dy: i16, bin: u8) -> Result<u32> {
    let (x, y) = (dx as i32 + FEATURE_OFFSET, dy as i32 + FEATURE_OFFSET);
    if !(0..4096).contains(&x) || !(0..4096).contains(&y) || bin > 7 {
        bail!("edge feature ({dx}, {dy}, bin {bin}) out of packable range");
    }
    Ok(x as u32 | (y as u32) << 12 | (bin as u32) << 24)
}

/// 8-bit gray packed 4 pixels per little-endian word.
fn pack_gray(img: &GrayImage) -> Vec<u32> {
    img.as_raw().chunks(4).map(|c| c.iter().enumerate().fold(0u32, |w, (i, &b)| w | (b as u32) << (8 * i))).collect()
}

impl GpuShapeMatcher {
    /// `templates` = (variant, that variant's edge templates).
    pub fn new(ctx: Arc<GpuContext>, templates: &[(usize, &[EdgeTemplate])], cfg: ShapeConfig) -> Result<GpuShapeMatcher> {
        let mut jobs = Vec::new();
        let mut packed = Vec::new();
        let mut feats = Vec::new();
        let mut max_features = 1usize;
        for (variant, ts) in templates {
            for (ti, t) in ts.iter().enumerate() {
                if t.features.len() < cfg.min_features {
                    continue;
                }
                let count = t.features.len();
                max_features = max_features.max(count);
                let need = (cfg.threshold * cfg.max_feature_score() * count as f32).ceil() as u32;
                packed.push(PackedTemplate { offset: feats.len() as u32, count: count as u32, need, _pad: 0 });
                for f in &t.features {
                    feats.push(pack_feature(f.dx, f.dy, f.bin)?);
                }
                jobs.push((*variant, ti, count as u32));
            }
        }
        if max_features * 4 > ctx.limits.max_compute_workgroup_storage_size as usize {
            bail!("a template has {max_features} features; the workgroup tile holds {}", ctx.limits.max_compute_workgroup_storage_size / 4);
        }
        let orient = ctx.pipeline("orient", include_str!("shaders/orient.wgsl"));
        let spread = ctx.pipeline("spread", include_str!("shaders/spread.wgsl"));
        let matcher = ctx.pipeline("shape-match", &include_str!("shaders/shape_match.wgsl").replace("{{MAX_FEATURES}}", &max_features.to_string()));
        let templates = ctx.storage_init("shape-templates", &packed);
        let features = ctx.storage_init("shape-features", &feats);
        Ok(GpuShapeMatcher { ctx, cfg, jobs, templates, features, orient, spread, matcher })
    }

    pub fn template_count(&self) -> usize {
        self.jobs.len()
    }

    /// Records orient + two spread passes over a packed gray buffer (4 px per word); returns
    /// (raw bits, spread bits) buffers.
    fn encode_maps(&self, enc: &mut wgpu::CommandEncoder, gray: &wgpu::Buffer, w: u32, h: u32) -> (wgpu::Buffer, wgpu::Buffer, Vec<wgpu::Buffer>) {
        let ctx = &self.ctx;
        let n = (w * h) as u64;
        let bits = ctx.storage_rw("orient-bits", n * 4);
        let tmp = ctx.storage_rw("spread-tmp", n * 4);
        let spread = ctx.storage_rw("spread-bits", n * 4);
        let ip = ctx.uniform("orient-params", &ImageParams { w, h, mag_thresh: self.cfg.mag_thresh, _pad: 0 });
        let sh = ctx.uniform("spread-h", &SpreadParams { w, h, t: self.cfg.spread, vertical: 0 });
        let sv = ctx.uniform("spread-v", &SpreadParams { w, h, t: self.cfg.spread, vertical: 1 });
        let (gx, gy) = (w.div_ceil(16), h.div_ceil(16));
        let passes = [(&self.orient, ctx.bind_group(&self.orient, &[&ip, gray, &bits])), (&self.spread, ctx.bind_group(&self.spread, &[&sh, &bits, &tmp])), (&self.spread, ctx.bind_group(&self.spread, &[&sv, &tmp, &spread]))];
        for (pipe, bg) in &passes {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("shape-maps"), timestamp_writes: None });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        (bits, spread, vec![tmp, ip, sh, sv])
    }

    /// Orientation bits before and after spreading (row-major, one u32 per pixel).
    pub fn orientation_maps(&self, img: &GrayImage) -> Result<(Vec<u32>, Vec<u32>)> {
        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("orientation-maps") });
        let gray = self.ctx.storage_init("gray", &pack_gray(img));
        let (bits, spread, _keep) = self.encode_maps(&mut enc, &gray, img.width(), img.height());
        self.ctx.queue.submit([enc.finish()]);
        let n = (img.width() * img.height()) as usize;
        Ok((self.ctx.read_back(&bits, n)?, self.ctx.read_back(&spread, n)?))
    }

    /// All template placements scoring >= threshold on one image, best first.
    pub fn match_image(&self, img: &GrayImage) -> Result<Vec<ShapeMatch>> {
        Ok(self.match_pyramid(&[img.clone()])?.into_iter().map(|(_, m)| m).collect())
    }

    /// [`GpuShapeMatcher::match_pyramid_gpu`] on host images (uploaded first).
    pub fn match_pyramid(&self, levels: &[GrayImage]) -> Result<Vec<(usize, ShapeMatch)>> {
        let up: Vec<(wgpu::Buffer, u32, u32)> = levels.iter().map(|l| (self.ctx.storage_init("gray", &pack_gray(l)), l.width(), l.height())).collect();
        let refs: Vec<(&wgpu::Buffer, u32, u32)> = up.iter().map(|(b, w, h)| (b, *w, *h)).collect();
        self.match_levels(&refs)
    }

    /// All template placements scoring >= threshold on every GPU-resident level, as
    /// (level, match), best first (ties: template, level, y, x). Positions are in that
    /// level's pixels.
    pub fn match_pyramid_gpu(&self, levels: &[&GpuGray]) -> Result<Vec<(usize, ShapeMatch)>> {
        let refs: Vec<(&wgpu::Buffer, u32, u32)> = levels.iter().map(|g| (&g.buf, g.w, g.h)).collect();
        self.match_levels(&refs)
    }

    /// One matching pass over all levels with the score bands spanning `band_lo`..1. Returns
    /// the raw hits of the best bands (until HIT_KEEP) and, if one of those bands overflowed,
    /// its lower edge (as a score fraction).
    fn run_pass(&self, levels: &[(&wgpu::Buffer, u32, u32)], band_lo: f32) -> Result<(Vec<[u32; 4]>, Option<f32>)> {
        let ctx = &self.ctx;
        let stride = self.cfg.spread.max(1);
        let per_submit = TEMPLATES_PER_SUBMIT.min(ctx.limits.max_compute_workgroups_per_dimension as usize);
        let new_encoder = || ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("shape-match") });
        let mut enc = new_encoder();
        let cap = self.cfg.band_cap.max(1);
        let counter = ctx.storage_rw("shape-band-counters", HIT_BANDS as u64 * 4);
        let hits = ctx.storage_rw("shape-hits", HIT_BANDS as u64 * cap as u64 * 16);
        enc.clear_buffer(&counter, 0, None);
        let mut keep = Vec::new();
        // Placements recorded since the last submit; a submit is cut once a full template
        // chunk's worth over the largest level is queued (bounds per-submit time for TDR).
        let budget = per_submit as u64 * levels.iter().map(|&(_, w, h)| (w.div_ceil(stride) * h.div_ceil(stride)) as u64).max().unwrap_or(0);
        let mut queued = 0u64;
        for (level, &(gray, w, h)) in levels.iter().enumerate() {
            if w == 0 || h == 0 {
                continue;
            }
            let (gw, gh) = (w.div_ceil(stride), h.div_ceil(stride));
            let (_bits, spread, maps) = self.encode_maps(&mut enc, gray, w, h);
            for base in (0..self.jobs.len()).step_by(per_submit) {
                let count = per_submit.min(self.jobs.len() - base);
                let work = count as u64 * (gw * gh) as u64;
                if queued > 0 && queued + work > budget {
                    let done = mem::replace(&mut enc, new_encoder());
                    ctx.queue.submit([done.finish()]);
                    queued = 0;
                }
                queued += work;
                let p = ctx.uniform("shape-params", &MatchParams { w, h, stride, gw, gh, template_base: base as u32, cap, level: level as u32, free_bits: self.cfg.free_bits.min(8), bands: HIT_BANDS, threshold: self.cfg.threshold, band_lo });
                let bg = ctx.bind_group(&self.matcher, &[&p, &spread, &self.templates, &self.features, &counter, &hits]);
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("shape-match"), timestamp_writes: None });
                    pass.set_pipeline(&self.matcher);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(gw.div_ceil(8), gh.div_ceil(8), count as u32);
                }
                keep.push(p);
            }
            keep.push(spread);
            keep.extend(maps);
        }
        ctx.queue.submit([enc.finish()]);
        // Best bands first until HIT_KEEP hits; the first kept band that overflowed would
        // lose an arbitrary (GPU-scheduling dependent) subset of its hits.
        let counts: Vec<u32> = ctx.read_back(&counter, HIT_BANDS as usize)?;
        let mut raw: Vec<[u32; 4]> = Vec::new();
        let width = (1.0 - band_lo) / HIT_BANDS as f32;
        for b in (0..HIT_BANDS as usize).rev() {
            if raw.len() >= HIT_KEEP {
                break;
            }
            let n = counts[b].min(cap) as usize;
            raw.extend(ctx.read_back_at::<[u32; 4]>(&hits, b * cap as usize, n)?);
            if counts[b] > cap {
                return Ok((raw, Some(band_lo + b as f32 * width)));
            }
        }
        Ok((raw, None))
    }

    /// Levels as (packed gray buffer, width, height). Returns the best-scoring placements:
    /// when a band that would be returned overflows its buffer, the pass is re-run with the
    /// bands zoomed into the range from that band's lower edge up, so the hits kept never
    /// depend on the order GPU threads happened to write them (only exact score ties can).
    fn match_levels(&self, levels: &[(&wgpu::Buffer, u32, u32)]) -> Result<Vec<(usize, ShapeMatch)>> {
        if levels.len() > MAX_LEVELS || self.jobs.len() > MAX_TEMPLATES {
            bail!("{} pyramid levels / {} templates exceed the hit encoding ({MAX_LEVELS} / {MAX_TEMPLATES})", levels.len(), self.jobs.len());
        }
        if self.jobs.is_empty() {
            return Ok(Vec::new());
        }
        let mut band_lo = self.cfg.threshold;
        let mut zooms = 0;
        let raw = loop {
            let (raw, overflow) = self.run_pass(levels, band_lo)?;
            match overflow {
                Some(edge) if zooms < MAX_ZOOMS && edge > band_lo => {
                    band_lo = edge;
                    zooms += 1;
                }
                Some(edge) => {
                    eprintln!("warning: shape matcher band from score {edge:.4} still overflows after {zooms} zooms (ties); kept {} hits", raw.len());
                    break raw;
                }
                None => break raw,
            }
        };
        let mut out: Vec<(usize, usize, ShapeMatch)> = raw
            .iter()
            .map(|&[tl, x, y, s]| {
                let (t, level) = ((tl & 0xff_ffff) as usize, (tl >> 24) as usize);
                let (variant, template, count) = self.jobs[t];
                (t, level, ShapeMatch { variant, template, x: x as f64, y: y as f64, score: s as f32 / (self.cfg.max_feature_score() * count as f32) })
            })
            .collect();
        out.sort_by(|(ta, la, a), (tb, lb, b)| b.score.total_cmp(&a.score).then(ta.cmp(tb)).then(la.cmp(lb)).then(a.y.total_cmp(&b.y)).then(a.x.total_cmp(&b.x)));
        Ok(out.into_iter().map(|(_, l, m)| (l, m)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::geom::pt;
    use brandmask_core::warp::{Homography, Warp};
    use brandmask_library::edges::{build_edge_templates, EdgeConfig};
    use image::Luma;

    fn ctx() -> Arc<GpuContext> {
        Arc::new(GpuContext::new().expect("GPU adapter"))
    }

    /// No templates, spread T = 4 (the map tests below spell out the T = 4 window).
    fn empty_matcher() -> GpuShapeMatcher {
        GpuShapeMatcher::new(ctx(), &[], ShapeConfig { spread: 4, ..Default::default() }).unwrap()
    }

    #[test]
    fn vertical_step_edge_sets_bin_0_and_spreads_over_t() {
        // Dark | light at x = 50. Sobel gx is nonzero only at x = 49, 50 (gy = 0 everywhere,
        // rows are identical), so bit 0 (angle 0) is set exactly there; after spreading with
        // T = 4 (window [x-2, x+1]) it covers x = 48..=51... and 52 sees 50 via x-2.
        let img = GrayImage::from_fn(100, 20, |x, _| Luma([if x < 50 { 30 } else { 128 }]));
        let (bits, spread) = empty_matcher().orientation_maps(&img).unwrap();
        for y in 0..20usize {
            for x in 0..100usize {
                let want = if x == 49 || x == 50 { 1 } else { 0 };
                assert_eq!(bits[y * 100 + x], want, "raw bit at ({x}, {y})");
                let want_s = if (48..=52).contains(&x) { 1 } else { 0 };
                assert_eq!(spread[y * 100 + x], want_s, "spread bit at ({x}, {y})");
            }
        }
    }

    #[test]
    fn horizontal_and_diagonal_edges_get_bins_4_and_2() {
        // Horizontal edge: gradient along +y -> angle pi/2 -> bin 4.
        let horiz = GrayImage::from_fn(40, 40, |_, y| Luma([if y < 20 { 200 } else { 20 }]));
        let (bits, _) = empty_matcher().orientation_maps(&horiz).unwrap();
        assert_eq!(bits[19 * 40 + 10], 1 << 4);
        assert_eq!(bits[5 * 40 + 10], 0);
        // Ramp 6x + 9y: Sobel gives gx = 48, gy = 72 (magnitude ~87 > 60), angle ~56.3 deg,
        // mid-way through bin 2 ([45, 67.5) deg). (Angles exactly on a bin edge may round
        // either way in f32; the matcher's neighbouring-bin score absorbs that.)
        let diag = GrayImage::from_fn(40, 40, |x, y| Luma([(6 * x + 9 * y).min(255) as u8]));
        let (bits, _) = empty_matcher().orientation_maps(&diag).unwrap();
        assert_eq!(bits[5 * 40 + 5], 1 << 2);
    }

    #[test]
    fn finds_rotated_flat_shape_at_its_rendered_pose() {
        // "Logo": an L-shaped dark mark on grey (very little texture).
        let mark = |u: f64, v: f64| (u >= 0.0 && v >= 0.0) && ((u < 40.0 && v < 110.0) || (v > 80.0 && v < 110.0 && u < 100.0));
        let tpl = GrayImage::from_fn(120, 120, |x, y| Luma([if mark(x as f64, y as f64) { 30 } else { 128 }]));
        let cfg = EdgeConfig { scales: vec![0.5], rot_step_deg: 15.0, base_side: 120.0, ..Default::default() };
        let ts = build_edge_templates(&tpl, &cfg);
        // Scene: the mark at half size, rotated 30 degrees, anchored at (152, 100).
        let t30 = ts.iter().find(|t| t.rot_deg == 30.0).expect("a 30 degree template");
        let inv = Homography::from_similarity(&t30.to_frame(152.0, 100.0)).inverse().unwrap();
        let scene = GrayImage::from_fn(300, 220, |x, y| {
            let p = inv.map(&pt(x as f64, y as f64));
            Luma([if mark(p.x, p.y) { 30 } else { 128 }])
        });
        let m = GpuShapeMatcher::new(ctx(), &[(7, &ts)], ShapeConfig::default()).unwrap();
        assert_eq!(m.template_count(), ts.iter().filter(|t| t.features.len() >= 16).count());
        let found = m.match_image(&scene).unwrap();
        let best = found.first().expect("match");
        assert_eq!(best.variant, 7);
        assert!((best.x - 152.0).abs() <= 4.0 && (best.y - 100.0).abs() <= 4.0, "{best:?}");
        assert!((ts[best.template].rot_deg - 30.0).abs() <= 15.0, "{best:?}");
        assert!(found.windows(2).all(|w| w[0].score >= w[1].score));
        // A blank scene yields nothing.
        assert!(m.match_image(&GrayImage::from_pixel(300, 220, Luma([128]))).unwrap().is_empty());
    }
    #[test]
    fn pyramid_match_reports_the_level_where_the_size_fits() {
        // Level 0 shows the mark at twice the template size, level 1 at the template size:
        // only level 1 may match, at the planted anchor (on the stride-8 grid).
        let mark = |u: f64, v: f64| (u >= 0.0 && v >= 0.0) && ((u < 40.0 && v < 110.0) || (v > 80.0 && v < 110.0 && u < 100.0));
        let tpl = GrayImage::from_fn(120, 120, |x, y| Luma([if mark(x as f64, y as f64) { 30 } else { 128 }]));
        let ts = build_edge_templates(&tpl, &EdgeConfig { max_rot_deg: 0.0, ..Default::default() });
        let scene = |k: f64, w: u32, h: u32| {
            let mut sim = ts[0].to_frame(80.0 * k, 72.0 * k);
            sim.scale *= k;
            let inv = Homography::from_similarity(&sim).inverse().unwrap();
            GrayImage::from_fn(w, h, |x, y| {
                let p = inv.map(&pt(x as f64, y as f64));
                Luma([if mark(p.x, p.y) { 30 } else { 128 }])
            })
        };
        let levels = [scene(2.0, 320, 288), scene(1.0, 160, 144)];
        let m = GpuShapeMatcher::new(ctx(), &[(3, &ts)], ShapeConfig::default()).unwrap();
        let found = m.match_pyramid(&levels).unwrap();
        let (level, best) = found.first().expect("a match");
        assert_eq!((*level, best.variant, best.x, best.y), (1, 3, 80.0, 72.0), "{found:?}");
        assert!(found.iter().all(|(l, _)| *l == 1), "level 0 (2x too big) must not match: {found:?}");
    }

    #[test]
    fn fine_clutter_matches_nothing_but_the_true_mark_still_does() {
        // Left half: a field of 3x3 dots every 6 px (every orientation within T px).
        // Right half: the mark at the template size, anchored at (240, 72).
        let mark = |u: f64, v: f64| (u >= 0.0 && v >= 0.0) && ((u < 40.0 && v < 110.0) || (v > 80.0 && v < 110.0 && u < 100.0));
        let tpl = GrayImage::from_fn(120, 120, |x, y| Luma([if mark(x as f64, y as f64) { 30 } else { 128 }]));
        let ts = build_edge_templates(&tpl, &EdgeConfig { max_rot_deg: 0.0, ..Default::default() });
        let inv = Homography::from_similarity(&ts[0].to_frame(240.0, 72.0)).inverse().unwrap();
        let scene = GrayImage::from_fn(320, 144, |x, y| {
            if x < 150 {
                return Luma([if x % 6 < 3 && y % 6 < 3 { 30 } else { 128 }]);
            }
            let p = inv.map(&pt(x as f64, y as f64));
            Luma([if mark(p.x, p.y) { 30 } else { 128 }])
        });
        let in_dots = |m: &ShapeMatch| m.x < 150.0;
        let loose = GpuShapeMatcher::new(ctx(), &[(0, &ts)], ShapeConfig { free_bits: 8, ..Default::default() }).unwrap();
        assert!(loose.match_image(&scene).unwrap().iter().any(in_dots), "without the clutter test the dots match");
        let m = GpuShapeMatcher::new(ctx(), &[(0, &ts)], ShapeConfig::default()).unwrap();
        let found = m.match_image(&scene).unwrap();
        assert!(!found.iter().any(in_dots), "{found:?}");
        let best = found.first().expect("the mark");
        assert_eq!((best.x, best.y), (240.0, 72.0));
    }

    #[test]
    fn hit_overflow_keeps_the_best_scoring_hits() {
        // Low threshold over a striped background: hundreds of hits for only 16 bands x 8
        // slots. The planted mark must still be returned.
        let mark = |u: f64, v: f64| (u >= 0.0 && v >= 0.0) && ((u < 40.0 && v < 110.0) || (v > 80.0 && v < 110.0 && u < 100.0));
        let tpl = GrayImage::from_fn(120, 120, |x, y| Luma([if mark(x as f64, y as f64) { 30 } else { 128 }]));
        let ts = build_edge_templates(&tpl, &EdgeConfig { max_rot_deg: 0.0, ..Default::default() });
        let inv = Homography::from_similarity(&ts[0].to_frame(240.0, 72.0)).inverse().unwrap();
        let scene = GrayImage::from_fn(320, 200, |x, y| {
            let p = inv.map(&pt(x as f64, y as f64));
            if mark(p.x, p.y) {
                return Luma([30]);
            }
            Luma([if x < 150 && (x / 5 + y / 7) % 2 == 0 { 90 } else { 128 }])
        });
        let cfg = ShapeConfig { threshold: 0.15, band_cap: 8, ..Default::default() };
        let m = GpuShapeMatcher::new(ctx(), &[(0, &ts)], cfg).unwrap();
        let found = m.match_image(&scene).unwrap();
        assert!(found.len() <= 16 * 8);
        // With the production clutter weighting the stripes score below the mark. The best band
        // overflows its 8 slots, so the matcher re-runs with the bands zoomed into the top of
        // the score range until the kept hits fit: the mark (the best score) must survive on
        // every GPU, whatever order its threads write hits in.
        let best = found.first().expect("hits").score;
        let planted = found.iter().find(|m| (m.x, m.y) == (240.0, 72.0)).expect("planted mark kept despite the overflow");
        assert_eq!(planted.score, best);
        assert!(found.windows(2).all(|w| w[0].score >= w[1].score));
    }

    #[test]
    #[ignore = "measurement probe: prints the score vs scale / rotation error"]
    fn probe_scale_and_rotation_tolerance() {
        let mark = |u: f64, v: f64| (u >= 0.0 && v >= 0.0) && ((u < 40.0 && v < 110.0) || (v > 80.0 && v < 110.0 && u < 100.0));
        let tpl = GrayImage::from_fn(120, 120, |x, y| Luma([if mark(x as f64, y as f64) { 30 } else { 128 }]));
        for (side, spread) in [(64.0, 4), (64.0, 8), (128.0, 4)] {
            let cfg = EdgeConfig { scales: vec![1.0], rot_step_deg: 15.0, max_rot_deg: 0.0, base_side: side, ..Default::default() };
            let ts = build_edge_templates(&tpl, &cfg);
            let m = GpuShapeMatcher::new(ctx(), &[(0, &ts)], ShapeConfig { threshold: 0.2, spread, ..Default::default() }).unwrap();
            for ds in [1.0, 1.05, 1.1, 1.15, 1.2, 0.9, 0.85] {
                let mut row = String::new();
                for rot in [0.0f64, 3.0, 5.0, 7.5, 10.0] {
                    let mut sim = ts[0].to_frame(150.0, 150.0);
                    sim.scale *= ds;
                    sim.angle += rot.to_radians();
                    let inv = Homography::from_similarity(&sim).inverse().unwrap();
                    let scene = GrayImage::from_fn(400, 400, |x, y| {
                        let p = inv.map(&pt(x as f64, y as f64));
                        Luma([if mark(p.x, p.y) { 30 } else { 128 }])
                    });
                    let best = m.match_image(&scene).unwrap().first().map(|b| b.score).unwrap_or(0.0);
                    row += &format!(" rot{rot:>4}:{best:.2}");
                }
                eprintln!("side {side} spread {spread} scale x{ds:.2}:{row}");
            }
        }
    }
}

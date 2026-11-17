//! Step 3.4: occlusion indent.
//!
//! Visibility evidence inside the hull compares the frame against the warped template:
//! colour after a per-region gain/bias correction, and gradient orientation. Matched
//! keypoints seed "logo"; dense mismatch seeds "occluder". A segmenter separates the two.
//! We only cut the occluder out when it covers > 10% of the hull *and* is confident;
//! otherwise the whole hull stays covered. Hysteresis stops indents flickering.

use std::collections::VecDeque;

use image::{GrayImage, Luma, RgbImage};

use brandmask_core::raster::{blur_f32, connected_components, count_on, dilate, erode};
use brandmask_core::render::WarpedLayer;

use crate::region::RegionGeometry;

/// Per-pixel mismatch in [0, 1] over the region ROI; NaN where we have no evidence
/// (outside the hull core).
pub struct Evidence {
    pub x0: i64,
    pub y0: i64,
    pub w: u32,
    pub h: u32,
    pub mismatch: Vec<f32>,
}

fn luma(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

fn median(v: &mut [f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Robust per-channel linear fit frame ≈ g * template + b. Starts from g = 1 with a median
/// offset, then iteratively refits on pixels within 2.5x the median residual, so up to
/// ~half the logo can be occluded without dragging the colour model.
fn fit_gain_bias(pairs: &[([f32; 3], [f32; 3])]) -> [(f32, f32); 3] {
    let mut out = [(1.0f32, 0.0f32); 3];
    if pairs.is_empty() {
        return out;
    }
    for c in 0..3 {
        let mut diffs: Vec<f32> = pairs.iter().map(|(t, f)| f[c] - t[c]).collect();
        let (mut g, mut b) = (1.0f32, median(&mut diffs));
        for _iter in 0..6 {
            let mut res: Vec<f32> = pairs.iter().map(|(t, f)| (f[c] - (g * t[c] + b)).abs()).collect();
            let thr = (2.5 * median(&mut res.clone())).max(12.0);
            let inl: Vec<usize> = (0..pairs.len()).filter(|&i| res[i] < thr).collect();
            res.clear();
            if inl.len() < 3 {
                break;
            }
            let n = inl.len() as f32;
            let mt = inl.iter().map(|&i| pairs[i].0[c]).sum::<f32>() / n;
            let mf = inl.iter().map(|&i| pairs[i].1[c]).sum::<f32>() / n;
            let vt = inl.iter().map(|&i| (pairs[i].0[c] - mt).powi(2)).sum::<f32>() / n;
            let cov = inl.iter().map(|&i| (pairs[i].0[c] - mt) * (pairs[i].1[c] - mf)).sum::<f32>() / n;
            g = if vt > 25.0 { (cov / vt).clamp(0.0, 3.0) } else { g };
            b = mf - g * mt;
        }
        out[c] = (g, b);
    }
    out
}

fn gradient(gray: &[f32], w: usize, h: usize, x: usize, y: usize) -> (f32, f32) {
    let at = |xx: i64, yy: i64| gray[(yy.clamp(0, h as i64 - 1) as usize) * w + xx.clamp(0, w as i64 - 1) as usize];
    let (xi, yi) = (x as i64, y as i64);
    let gx = at(xi + 1, yi) - at(xi - 1, yi);
    let gy = at(xi, yi + 1) - at(xi, yi - 1);
    (gx, gy)
}

/// Compute mismatch evidence over the region's ROI given its hull `core` (see
/// [`RegionGeometry::core`]) and the template rendered through the same geometry (`layer`,
/// e.g. from `brandmask_core::render::render_warped`).
pub fn compute_evidence(frame: &RgbImage, geom: &RegionGeometry, core: &GrayImage, layer: &WarpedLayer) -> Evidence {
    let (x0, y0, w, h) = geom.roi;
    let (x0, y0) = (x0 as i64, y0 as i64);
    let n = (w * h) as usize;
    let mut tpl = vec![[0f32; 4]; n];
    let mut frm = vec![[0f32; 3]; n];
    for ly in 0..h {
        for lx in 0..w {
            let (x, y) = (x0 + lx as i64, y0 + ly as i64);
            let i = (ly * w + lx) as usize;
            let p = frame.get_pixel(x as u32, y as u32);
            frm[i] = [p[0] as f32, p[1] as f32, p[2] as f32];
            let (tx, ty) = (x - layer.x0, y - layer.y0);
            if tx >= 0 && ty >= 0 && tx < layer.w as i64 && ty < layer.h as i64 {
                let s = layer.rgba[(ty as u32 * layer.w + tx as u32) as usize];
                let a = s[3] / 255.0;
                tpl[i] = if a > 1e-3 { [s[0] / a, s[1] / a, s[2] / a, a] } else { [0.0; 4] };
            }
        }
    }
    let in_core = |i: usize| core.as_raw()[i] >= 128;
    // Logo pixels: colour model through gain/bias.
    let pairs: Vec<([f32; 3], [f32; 3])> = (0..n).filter(|&i| in_core(i) && tpl[i][3] > 0.9).map(|i| ([tpl[i][0], tpl[i][1], tpl[i][2]], frm[i])).collect();
    let gb = fit_gain_bias(&pairs);
    // Carrier pixels (inside hull, outside silhouette): median colour.
    let mut carrier: Vec<[f32; 3]> = (0..n).filter(|&i| in_core(i) && tpl[i][3] < 0.1).map(|i| frm[i]).collect();
    let carrier_med = if carrier.is_empty() {
        None
    } else {
        let mut med = [0f32; 3];
        for c in 0..3 {
            carrier.sort_by(|a, b| a[c].partial_cmp(&b[c]).unwrap());
            med[c] = carrier[carrier.len() / 2][c];
        }
        Some(med)
    };
    let tgray: Vec<f32> = tpl.iter().map(|t| luma([t[0] * t[3], t[1] * t[3], t[2] * t[3]])).collect();
    let fgray: Vec<f32> = frm.iter().map(|f| luma(*f)).collect();
    let (wu, hu) = (w as usize, h as usize);
    let mut mm = vec![f32::NAN; n];
    for ly in 0..hu {
        for lx in 0..wu {
            let i = ly * wu + lx;
            if !in_core(i) {
                continue;
            }
            let t = tpl[i];
            let f = frm[i];
            let mut m = if t[3] > 0.5 {
                let mut r2 = 0.0;
                for c in 0..3 {
                    let pred = gb[c].0 * t[c] + gb[c].1;
                    r2 += (f[c] - pred).powi(2);
                }
                (r2.sqrt() / 80.0).min(1.0)
            } else if let Some(med) = carrier_med {
                let r2: f32 = (0..3).map(|c| (f[c] - med[c]).powi(2)).sum();
                (r2.sqrt() / 80.0).min(1.0)
            } else {
                0.0
            };
            let (tgx, tgy) = gradient(&tgray, wu, hu, lx, ly);
            let (fgx, fgy) = gradient(&fgray, wu, hu, lx, ly);
            let tm = (tgx * tgx + tgy * tgy).sqrt();
            let fm = (fgx * fgx + fgy * fgy).sqrt();
            if tm > 40.0 {
                // Template edge expected here: frame must have a similarly oriented edge.
                let gm = if fm < 0.25 * tm { 1.0 } else { 1.0 - ((tgx * fgx + tgy * fgy) / (tm * fm)).abs() };
                m = m.max(0.8 * gm);
            }
            mm[i] = m;
        }
    }
    // Light smoothing, NaNs treated as 0 then restored.
    let filled: Vec<f32> = mm.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
    let sm = blur_f32(&filled, wu, hu, 1);
    for i in 0..n {
        if !mm[i].is_nan() {
            mm[i] = sm[i].max(0.0).min(1.0);
        }
    }
    Evidence { x0, y0, w, h, mismatch: mm }
}

#[derive(Clone, Debug)]
pub struct OccluderEstimate {
    /// 255 = occluder, ROI coordinates of the evidence.
    pub mask: GrayImage,
    /// Mean mismatch inside the occluder mask (0..1).
    pub confidence: f32,
}

pub trait OcclusionSegmenter {
    /// `logo_seeds` are absolute frame coordinates of well-matched keypoints.
    fn segment(&self, ev: &Evidence, logo_seeds: &[(i64, i64)]) -> Option<OccluderEstimate>;
}

/// Pure-Rust fallback: hysteresis threshold + region growing + morphological opening.
/// Components touching a logo seed are rejected.
#[derive(Clone, Debug)]
pub struct HysteresisSegmenter {
    pub hi: f32,
    pub lo: f32,
    pub open_radius: f64,
}

impl Default for HysteresisSegmenter {
    fn default() -> Self {
        HysteresisSegmenter { hi: 0.7, lo: 0.4, open_radius: 1.5 }
    }
}

impl OcclusionSegmenter for HysteresisSegmenter {
    fn segment(&self, ev: &Evidence, logo_seeds: &[(i64, i64)]) -> Option<OccluderEstimate> {
        let (w, h) = (ev.w as i64, ev.h as i64);
        let mut grown = GrayImage::new(ev.w, ev.h);
        let mut q = VecDeque::new();
        for (i, &m) in ev.mismatch.iter().enumerate() {
            if m >= self.hi {
                let (x, y) = (i as i64 % w, i as i64 / w);
                grown.put_pixel(x as u32, y as u32, Luma([255]));
                q.push_back((x, y));
            }
        }
        while let Some((x, y)) = q.pop_front() {
            for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= w || ny >= h {
                    continue;
                }
                let m = ev.mismatch[(ny * w + nx) as usize];
                if m >= self.lo && grown.get_pixel(nx as u32, ny as u32)[0] == 0 {
                    grown.put_pixel(nx as u32, ny as u32, Luma([255]));
                    q.push_back((nx, ny));
                }
            }
        }
        let opened = dilate(&erode(&grown, self.open_radius), self.open_radius);
        // Remove components containing a matched logo point.
        let (labels, comps) = connected_components(&opened, 128);
        let mut reject = vec![false; comps.len() + 1];
        for &(sx, sy) in logo_seeds {
            let (lx, ly) = (sx - ev.x0, sy - ev.y0);
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let (x, y) = (lx + dx, ly + dy);
                    if x >= 0 && y >= 0 && x < w && y < h {
                        reject[labels[(y * w + x) as usize] as usize] = true;
                    }
                }
            }
        }
        reject[0] = true;
        let mask = GrayImage::from_fn(ev.w, ev.h, |x, y| {
            let l = labels[(y as i64 * w + x as i64) as usize] as usize;
            Luma([if !reject[l] { 255 } else { 0 }])
        });
        let on: Vec<f32> = mask.as_raw().iter().zip(&ev.mismatch).filter(|(m, _)| **m >= 128).map(|(_, v)| if v.is_nan() { 0.0 } else { *v }).collect();
        if on.is_empty() {
            return None;
        }
        let confidence = on.iter().sum::<f32>() / on.len() as f32;
        Some(OccluderEstimate { mask, confidence })
    }
}

#[derive(Clone, Debug)]
pub struct IndentConfig {
    /// Start indenting when occluder > min_frac of hull area with confidence >= min_conf ...
    pub min_frac: f64,
    pub min_conf: f32,
    /// ... and keep indenting while above these looser thresholds.
    pub keep_frac: f64,
    pub keep_conf: f32,
    /// Consecutive qualifying frames needed to switch on / failing frames to switch off.
    pub on_frames: u32,
    pub off_frames: u32,
}

impl Default for IndentConfig {
    fn default() -> Self {
        IndentConfig { min_frac: 0.10, min_conf: 0.6, keep_frac: 0.07, keep_conf: 0.5, on_frames: 2, off_frames: 2 }
    }
}

impl IndentConfig {
    /// Still images: no history, indent on the first qualifying frame.
    pub fn still_image() -> Self {
        IndentConfig { on_frames: 1, off_frames: 1, ..Default::default() }
    }
}

#[derive(Clone, Debug, Default)]
pub struct IndentState {
    pub active: bool,
    streak: u32,
}

impl IndentState {
    /// Feed this frame's occluder fraction/confidence; returns whether to indent now.
    pub fn update(&mut self, frac: f64, conf: f32, cfg: &IndentConfig) -> bool {
        let strict = frac > cfg.min_frac && conf >= cfg.min_conf;
        let loose = frac > cfg.keep_frac && conf >= cfg.keep_conf;
        if !self.active {
            self.streak = if strict { self.streak + 1 } else { 0 };
            if self.streak >= cfg.on_frames {
                self.active = true;
                self.streak = 0;
            }
        } else {
            self.streak = if loose { 0 } else { self.streak + 1 };
            if self.streak >= cfg.off_frames {
                self.active = false;
                self.streak = 0;
            }
        }
        self.active && loose
    }
}

/// Decide the indent; returns the part of the region's ROI to cut out (255), if indenting.
/// The occluder is eroded by the margin first so the visible logo keeps its margin.
pub fn indent_exclusion(geom: &RegionGeometry, core: &GrayImage, occ: &OccluderEstimate, state: &mut IndentState, cfg: &IndentConfig) -> Option<GrayImage> {
    let core_area = count_on(core, 128).max(1);
    let inside = occ.mask.as_raw().iter().zip(core.as_raw()).filter(|(o, c)| **o >= 128 && **c >= 128).count();
    let frac = inside as f64 / core_area as f64;
    if !state.update(frac, occ.confidence, cfg) {
        return None;
    }
    let shrunk = erode(&occ.mask, geom.margin_px);
    (count_on(&shrunk, 128) > 0).then_some(shrunk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::render::{render_warped, TemplatePyramid};
    use brandmask_core::warp::{Homography, Similarity};
    use image::{Rgb, Rgba, RgbaImage};

    use crate::hull::{template_hulls, HullConfig};
    use crate::region::{region_geometry, RegionConfig};

    fn checker_template() -> RgbaImage {
        RgbaImage::from_fn(80, 40, |x, y| {
            if ((x / 8) + (y / 8)) % 2 == 0 {
                Rgba([200, 30, 30, 255])
            } else {
                Rgba([250, 220, 40, 255])
            }
        })
    }

    fn setup(occluder: Option<(u32, u32, u32, u32)>) -> (RgbImage, RegionGeometry, GrayImage, WarpedLayer) {
        let tpl = checker_template();
        let sil = GrayImage::from_fn(80, 40, |_, _| Luma([255]));
        let hulls = template_hulls(&sil, &HullConfig::default(), None);
        let h = Homography::from_similarity(&Similarity { scale: 2.0, angle: 0.0, tx: 40.0, ty: 40.0 });
        let pyr = TemplatePyramid::new(&tpl);
        let layer = render_warped(&pyr, &h, 320, 200, 4.0).unwrap();
        let mut frame = RgbImage::from_pixel(320, 200, Rgb([90, 90, 90]));
        layer.composite_over(&mut frame, None);
        if let Some((x0, y0, x1, y1)) = occluder {
            for y in y0..y1 {
                for x in x0..x1 {
                    frame.put_pixel(x, y, Rgb([20, 120, 220]));
                }
            }
        }
        let geom = region_geometry(&hulls, &h, 320, 200, &RegionConfig::default()).unwrap();
        let core = geom.core();
        (frame, geom, core, layer)
    }

    #[test]
    fn no_occluder_means_no_indent() {
        let (frame, geom, core, layer) = setup(None);
        let ev = compute_evidence(&frame, &geom, &core, &layer);
        let seg = HysteresisSegmenter::default();
        let mut st = IndentState::default();
        let cut = seg.segment(&ev, &[]).and_then(|o| indent_exclusion(&geom, &core, &o, &mut st, &IndentConfig::still_image()));
        assert!(cut.is_none());
    }

    #[test]
    fn large_confident_occluder_is_indented_small_one_is_not() {
        // Logo covers x 40..200, y 40..120. Occluder over the right 40% of it.
        let (frame, geom, core, layer) = setup(Some((136, 30, 230, 130)));
        let ev = compute_evidence(&frame, &geom, &core, &layer);
        let seeds = vec![(60, 60), (100, 100)];
        let occ = HysteresisSegmenter::default().segment(&ev, &seeds).expect("occluder found");
        let mut st = IndentState::default();
        let cut = indent_exclusion(&geom, &core, &occ, &mut st, &IndentConfig::still_image()).expect("indented");
        let (x0, y0) = (geom.roi.0, geom.roi.1);
        let at = |x: u32, y: u32| cut.get_pixel(x - x0, y - y0)[0];
        // Deep inside the occluder is cut out; the visible logo part (and its margin) is not.
        assert_eq!(at(190, 80), 255);
        assert_eq!(at(60, 60), 0);
        assert_eq!(at(130, 80), 0);

        // A 5%-of-hull occluder: covered, not indented.
        let (frame, geom, core, layer) = setup(Some((60, 60, 72, 72)));
        let ev = compute_evidence(&frame, &geom, &core, &layer);
        if let Some(o) = HysteresisSegmenter::default().segment(&ev, &[]) {
            let mut st = IndentState::default();
            assert!(indent_exclusion(&geom, &core, &o, &mut st, &IndentConfig::still_image()).is_none());
        }
    }

    #[test]
    fn hysteresis_needs_consecutive_frames() {
        let cfg = IndentConfig::default();
        let mut st = IndentState::default();
        assert!(!st.update(0.3, 0.9, &cfg));
        assert!(st.update(0.3, 0.9, &cfg));
        // Dips slightly below the start threshold but above keep -> stays on.
        assert!(st.update(0.08, 0.55, &cfg));
        assert!(!st.update(0.0, 0.0, &cfg));
        assert!(!st.update(0.0, 0.0, &cfg));
        assert!(!st.active);
    }
}


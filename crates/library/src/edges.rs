//! Rotated + scaled gradient-orientation templates (LINE-2D style) for low-texture
//! variants only. Each template is a sparse set of strong-gradient points with a
//! quantised orientation (8 bins over 0..180 degrees, so contrast polarity is ignored).

use std::f64::consts::PI;

use image::{GrayImage, Luma};
use serde::{Deserialize, Serialize};

use brandmask_core::geom::pt;
use brandmask_core::raster::{bilinear_f32, sobel};
use brandmask_core::warp::{Affine2, Similarity, Warp};

pub const ORI_BINS: u8 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EdgeFeature {
    /// Offset from the template anchor (canonical centre mapped into this template).
    pub dx: i16,
    pub dy: i16,
    pub bin: u8,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EdgeTemplate {
    pub rot_deg: f64,
    pub scale: f64,
    /// Template pixel size of the canonical artwork this was built from.
    pub canonical_w: f64,
    pub canonical_h: f64,
    pub features: Vec<EdgeFeature>,
}

impl EdgeTemplate {
    /// Canonical -> frame similarity when this template matches with its anchor at (ax, ay).
    pub fn to_frame(&self, ax: f64, ay: f64) -> Similarity {
        let a = self.rot_deg * PI / 180.0;
        let c = pt(0.5 * self.canonical_w, 0.5 * self.canonical_h);
        let (s, cs) = a.sin_cos();
        let sc = self.scale;
        Similarity { scale: sc, angle: a, tx: ax - sc * (cs * c.x - s * c.y), ty: ay - sc * (s * c.x + cs * c.y) }
    }
}

#[derive(Clone, Debug)]
pub struct EdgeConfig {
    pub rot_step_deg: f64,
    /// Rotations cover [-max_rot_deg, +max_rot_deg] in `rot_step_deg` steps; 180 or more
    /// means the full circle.
    pub max_rot_deg: f64,
    /// Scales relative to `base_side`. One is enough: the detector covers scale with an
    /// image pyramid (a template only matches within ~±10% of its own size).
    pub scales: Vec<f64>,
    /// Longest side of the template at scale 1.0, px.
    pub base_side: f64,
    pub max_features: usize,
    pub min_spacing: f64,
    pub min_mag: f32,
}

impl Default for EdgeConfig {
    fn default() -> Self {
        EdgeConfig { rot_step_deg: 10.0, max_rot_deg: 90.0, scales: vec![1.0], base_side: 64.0, max_features: 64, min_spacing: 3.0, min_mag: 60.0 }
    }
}

pub fn quantise(gx: f32, gy: f32) -> u8 {
    let mut a = gy.atan2(gx) as f64;
    if a < 0.0 {
        a += PI;
    }
    if a >= PI {
        a -= PI;
    }
    ((a / PI * ORI_BINS as f64) as u8).min(ORI_BINS - 1)
}

fn build_one(gray: &[f32], sw: usize, sh: usize, rot_deg: f64, scale_px: f64, cfg: &EdgeConfig) -> EdgeTemplate {
    // Canonical -> template: scale to `scale_px` per canonical px, rotate about the centre.
    let c = pt(0.5 * sw as f64, 0.5 * sh as f64);
    let a = rot_deg * PI / 180.0;
    let fwd = Affine2::rotation(a).then_after(&Affine2::scale(scale_px, scale_px)).then_after(&Affine2::translation(-c.x, -c.y));
    let inv = fwd.inverse().unwrap();
    let r = 0.5 * ((sw * sw + sh * sh) as f64).sqrt() * scale_px;
    let half = r.ceil() as i64 + 2;
    let size = (2 * half + 1) as u32;
    let img = GrayImage::from_fn(size, size, |x, y| {
        let p = inv.map(&pt(x as f64 - half as f64, y as f64 - half as f64));
        let v = if p.x < 0.0 || p.y < 0.0 || p.x > sw as f64 - 1.0 || p.y > sh as f64 - 1.0 { 128.0 } else { bilinear_f32(gray, sw, sh, p.x, p.y) };
        Luma([v.round().clamp(0.0, 255.0) as u8])
    });
    let (gx, gy) = sobel(&img);
    let mut cands: Vec<(f32, i64, i64, u8)> = Vec::new();
    for y in 1..size as i64 - 1 {
        for x in 1..size as i64 - 1 {
            let i = (y * size as i64 + x) as usize;
            let m = (gx[i] * gx[i] + gy[i] * gy[i]).sqrt();
            if m >= cfg.min_mag {
                cands.push((m, x - half, y - half, quantise(gx[i], gy[i])));
            }
        }
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut feats: Vec<EdgeFeature> = Vec::new();
    let sp2 = cfg.min_spacing * cfg.min_spacing;
    for (_, x, y, bin) in cands {
        if feats.len() >= cfg.max_features {
            break;
        }
        if feats.iter().all(|f| ((f.dx as i64 - x).pow(2) + (f.dy as i64 - y).pow(2)) as f64 >= sp2) {
            feats.push(EdgeFeature { dx: x as i16, dy: y as i16, bin });
        }
    }
    EdgeTemplate { rot_deg, scale: scale_px, canonical_w: sw as f64, canonical_h: sh as f64, features: feats }
}

/// In-plane rotations (degrees) the templates are built at.
pub fn rotations(cfg: &EdgeConfig) -> Vec<f64> {
    let step = cfg.rot_step_deg;
    if cfg.max_rot_deg >= 180.0 {
        let n = (360.0 / step).round() as i64;
        (0..n).map(|i| i as f64 * step).collect()
    } else {
        let n = (cfg.max_rot_deg / step + 1e-9).floor() as i64;
        (-n..=n).map(|i| i as f64 * step).collect()
    }
}

/// `gray`: canonical template composited over mid-grey.
pub fn build_edge_templates(gray: &GrayImage, cfg: &EdgeConfig) -> Vec<EdgeTemplate> {
    let (sw, sh) = (gray.width() as usize, gray.height() as usize);
    let g: Vec<f32> = gray.as_raw().iter().map(|&v| v as f32).collect();
    let base = cfg.base_side / sw.max(sh) as f64;
    let rots = rotations(cfg);
    let mut out = Vec::new();
    for &s in &cfg.scales {
        for &r in &rots {
            out.push(build_one(&g, sw, sh, r, base * s, cfg));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_for_each_rotation_and_scale() {
        let g = GrayImage::from_fn(100, 50, |x, y| Luma([if (20..80).contains(&x) && (10..40).contains(&y) { 20 } else { 128 }]));
        let cfg = EdgeConfig { scales: vec![1.0, 0.5], ..Default::default() };
        let t = build_edge_templates(&g, &cfg);
        let rots = rotations(&cfg);
        assert_eq!(rots.len(), 19, "default: -90..=90 in 10 degree steps");
        assert_eq!((rots[0], rots[9], rots[18]), (-90.0, 0.0, 90.0));
        assert_eq!(t.len(), rots.len() * 2);
        let full = rotations(&EdgeConfig { max_rot_deg: 180.0, ..Default::default() });
        assert_eq!(full.len(), 36, "full circle has no duplicate at 360");
        assert!(t[0].features.len() >= 16);
        assert_eq!(quantise(1.0, 0.0), 0);
        assert_eq!(quantise(0.0, 1.0), 4);
        assert_eq!(quantise(-1.0, 0.0), 0);
    }
}

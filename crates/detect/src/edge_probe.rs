//! Edge evidence for a detection. Logos usually meet their surroundings in a harsh, sharp
//! step: two flat colours with a one- or two-pixel transition. Per variant, [`EdgeProbe`]
//! picks points on the template's silhouette boundary with their outward normals;
//! [`EdgeProbe::score`] maps them through a detection's geometry into the (host-side,
//! already decoded) frame, reads a short colour profile across the boundary at each, and
//! returns the fraction of points where the profile holds a sharp step between flat flanks.
//! The step may sit a few px off the mapped point (fit error, cloth), so each profile is
//! searched for its strongest step. A pose landed on natural clutter mostly finds soft
//! ramps or texture there; a true logo finds its outline.

use image::{imageops, GrayImage, RgbImage};

use brandmask_core::geom::{pt, Pt};
use brandmask_core::rng::Rng;
use brandmask_core::warp::Warp;
use brandmask_gpu::frame::{CUE_RAMP, CUE_T_FLAT, CUE_T_STEP};

/// Templates are analysed at this longest side.
const PROBE_SIDE: u32 = 128;
const MAX_POINTS: usize = 64;
/// Profiles are sampled every `max(1, frame width / PROFILE_WIDTH)` frame px, so the cue
/// means the same at any frame resolution (and matches the proposal net's cue image).
pub const PROFILE_WIDTH: f64 = 1280.0;
/// Half-length of the step search along the normal, in profile samples.
const SEARCH: i32 = 3;
/// Colour change (L-inf over RGB) that counts as a step / still counts as flat, and the
/// share of a step that may be left over on the two inner samples (most of the step must
/// happen within the centre +-1 sample). Same as the proposal net's logo cues.
const T_STEP: f64 = CUE_T_STEP as f64;
const T_FLAT: f64 = CUE_T_FLAT as f64;
const RAMP: f64 = CUE_RAMP as f64;
/// Fewest in-frame profiles for a score.
const MIN_PROFILES: usize = 12;

/// Boundary points (canonical template px) and outward unit normals.
#[derive(Clone, Debug, Default)]
pub struct EdgeProbe {
    pub points: Vec<(Pt, Pt)>,
    /// Canonical px per probe px (the normal step used to map normals through a warp).
    step: f64,
}

fn linf(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max)
}

impl EdgeProbe {
    pub fn new(silhouette: &GrayImage, seed: u64) -> EdgeProbe {
        let (w, h) = silhouette.dimensions();
        let k = PROBE_SIDE as f64 / w.max(h) as f64;
        let (sw, sh) = (((w as f64 * k).round() as u32).max(1), ((h as f64 * k).round() as u32).max(1));
        let sil = imageops::resize(silhouette, sw, sh, imageops::FilterType::Triangle);
        let at = |x: i64, y: i64| -> f64 {
            if x < 0 || y < 0 || x >= sw as i64 || y >= sh as i64 {
                0.0
            } else {
                sil.get_pixel(x as u32, y as u32)[0] as f64
            }
        };
        let inside = |x: i64, y: i64| at(x, y) >= 128.0;
        let mut cands = Vec::new();
        for y in 0..sh as i64 {
            for x in 0..sw as i64 {
                if !inside(x, y) || (inside(x - 1, y) && inside(x + 1, y) && inside(x, y - 1) && inside(x, y + 1)) {
                    continue;
                }
                // Outward normal: minus the gradient of the silhouette over a 5x5 window.
                let (mut gx, mut gy) = (0.0, 0.0);
                for d in -2..=2i64 {
                    for e in 1..=2i64 {
                        gx += at(x + e, y + d) - at(x - e, y + d);
                        gy += at(x + d, y + e) - at(x + d, y - e);
                    }
                }
                let n = (gx * gx + gy * gy).sqrt();
                if n > 1e-6 {
                    cands.push((pt((x as f64 + 0.5) / k, (y as f64 + 0.5) / k), pt(-gx / n, -gy / n)));
                }
            }
        }
        let mut rng = Rng::new(seed);
        for i in 0..MAX_POINTS.min(cands.len()) {
            let j = i + rng.below(cands.len() - i);
            cands.swap(i, j);
        }
        cands.truncate(MAX_POINTS);
        EdgeProbe { points: cands, step: 1.0 / k }
    }

    /// Fraction of boundary profiles with a sharp step, through `warp` (output in units of
    /// 1 / `scale` frame px). NaN when too few profiles fall inside the frame.
    pub fn score(&self, warp: &dyn Warp, frame: &RgbImage, scale: f64) -> f64 {
        let (w, h) = (frame.width() as f64, frame.height() as f64);
        let ds = (w / PROFILE_WIDTH).max(1.0);
        let reach = (SEARCH + 3) as f64 * ds;
        let (mut valid, mut sharp) = (0usize, 0usize);
        for &(p, n) in &self.points {
            let f = warp.map(&p) * scale;
            let g = warp.map(&pt(p.x + n.x * self.step, p.y + n.y * self.step)) * scale;
            let (dx, dy) = (g.x - f.x, g.y - f.y);
            let len = (dx * dx + dy * dy).sqrt();
            if !(len > 1e-6) {
                continue;
            }
            let (ux, uy) = (dx / len * ds, dy / len * ds);
            let inb = |x: f64, y: f64| x >= 0.0 && y >= 0.0 && x < w - 1.0 && y < h - 1.0;
            if !inb(f.x - ux / ds * reach, f.y - uy / ds * reach) || !inb(f.x + ux / ds * reach, f.y + uy / ds * reach) {
                continue;
            }
            let r = SEARCH + 3;
            let prof: Vec<[f64; 3]> = (-r..=r).map(|t| bilinear_rgb(frame, f.x + ux * t as f64, f.y + uy * t as f64)).collect();
            let c = |t: i32| prof[(t + r) as usize];
            // A sharp step gives the same contrast at several centres; of the centres close
            // to the strongest contrast, take the one with the least transition outside +-1.
            let con = |t: i32| linf(c(t - 2), c(t + 2));
            let top = (-SEARCH..=SEARCH).map(con).fold(0.0, f64::max);
            let spill = |t: i32| linf(c(t - 1), c(t - 2)) + linf(c(t + 1), c(t + 2));
            let best = (-SEARCH..=SEARCH).filter(|&t| con(t) >= 0.8 * top).min_by(|&a, &b| spill(a).total_cmp(&spill(b))).unwrap();
            valid += 1;
            if is_sharp_step(&[c(best - 3), c(best - 2), c(best - 1), c(best), c(best + 1), c(best + 2), c(best + 3)]) {
                sharp += 1;
            }
        }
        if valid < MIN_PROFILES {
            return f64::NAN;
        }
        sharp as f64 / valid as f64
    }
}

/// A 7-sample profile centred on the candidate step: strong step between the samples 2 either
/// side of the centre, flat flanks, and the transition complete within the centre +-1.
pub fn is_sharp_step(c: &[[f64; 3]; 7]) -> bool {
    let (a, b) = (c[1], c[5]);
    let con = linf(a, b);
    con >= T_STEP && linf(c[0], a) < T_FLAT && linf(c[6], b) < T_FLAT && linf(c[2], a) + linf(c[4], b) < RAMP * con
}

fn bilinear_rgb(img: &RgbImage, x: f64, y: f64) -> [f64; 3] {
    let (x0, y0) = (x.floor() as u32, y.floor() as u32);
    let (fx, fy) = (x - x0 as f64, y - y0 as f64);
    let p = |xx: u32, yy: u32| img.get_pixel(xx, yy).0;
    let (a, b, c, d) = (p(x0, y0), p(x0 + 1, y0), p(x0, y0 + 1), p(x0 + 1, y0 + 1));
    let mut out = [0.0; 3];
    for k in 0..3 {
        out[k] = (a[k] as f64 * (1.0 - fx) + b[k] as f64 * fx) * (1.0 - fy) + (c[k] as f64 * (1.0 - fx) + d[k] as f64 * fx) * fy;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::warp::{Homography, Similarity};
    use image::{Luma, Rgb};

    /// Disc silhouette, radius 60 in a 160x160 template.
    fn disc() -> GrayImage {
        GrayImage::from_fn(160, 160, |x, y| {
            let (dx, dy) = (x as f64 + 0.5 - 80.0, y as f64 + 0.5 - 80.0);
            Luma([if dx * dx + dy * dy <= 60.0 * 60.0 { 255 } else { 0 }])
        })
    }

    /// Frame with the disc (template px * pose) drawn by `inside(distance outside the
    /// outline, frame px)` -> colour.
    fn frame(pose: &Homography, colour: impl Fn(f64) -> Rgb<u8>) -> RgbImage {
        let inv = pose.inverse().unwrap();
        let s = 1.5;
        RgbImage::from_fn(640, 400, |x, y| {
            let c = inv.map(&pt(x as f64 + 0.5, y as f64 + 0.5));
            let r = ((c.x - 80.0).powi(2) + (c.y - 80.0).powi(2)).sqrt();
            colour((r - 60.0) * s)
        })
    }

    #[test]
    fn sharp_outline_scores_high_soft_ramp_and_clutter_low() {
        let probe = EdgeProbe::new(&disc(), 3);
        assert!(probe.points.len() >= 32);
        // Normals point away from the centre.
        for (p, n) in &probe.points {
            assert!((p.x - 80.0) * n.x + (p.y - 80.0) * n.y > 0.0, "inward normal at {p:?}");
        }
        let pose = Homography::from_similarity(&Similarity { scale: 1.5, angle: 0.2, tx: 200.0, ty: 80.0 });
        let sharp = frame(&pose, |d| if d < 0.0 { Rgb([230, 30, 40]) } else { Rgb([90, 110, 100]) });
        let s = probe.score(&pose, &sharp, 1.0);
        assert!(s > 0.9, "sharp outline {s}");
        // Misplaced by 3 px: the step search still finds it.
        let off = Homography::from_similarity(&Similarity { scale: 1.5, angle: 0.2, tx: 203.0, ty: 80.0 });
        assert!(probe.score(&off, &sharp, 1.0) > 0.8, "3 px off {}", probe.score(&off, &sharp, 1.0));
        // Same contrast spread over a 12 px ramp: not sharp.
        let soft = frame(&pose, |d| {
            let t = ((d + 6.0) / 12.0).clamp(0.0, 1.0);
            let mix = |a: f64, b: f64| (a * (1.0 - t) + b * t).round() as u8;
            Rgb([mix(230.0, 90.0), mix(30.0, 110.0), mix(40.0, 100.0)])
        });
        assert!(probe.score(&pose, &soft, 1.0) < 0.2, "soft ramp {}", probe.score(&pose, &soft, 1.0));
        // Texture: hash noise everywhere.
        let noise = RgbImage::from_fn(640, 400, |x, y| {
            let v = ((x.wrapping_mul(2654435761) ^ y.wrapping_mul(40503)) >> 7 & 255) as u8;
            Rgb([v, v / 2 + 40, 255 - v])
        });
        assert!(probe.score(&pose, &noise, 1.0) < 0.2, "noise {}", probe.score(&pose, &noise, 1.0));
        // Off-frame: no evidence.
        let away = Homography::from_similarity(&Similarity { scale: 1.5, angle: 0.0, tx: -900.0, ty: 0.0 });
        assert!(probe.score(&away, &sharp, 1.0).is_nan());
    }
}

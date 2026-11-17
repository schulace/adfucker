//! Pure-Rust "ORB-lite": FAST-9 corners on a scale pyramid, Harris ranking with grid
//! bucketing, intensity-centroid orientation and steered BRIEF (256 bits).
//!
//! The only extractor until feature extraction moves to the GPU.

use std::f32::consts::PI;

use anyhow::Result;
use image::GrayImage;
use rayon::prelude::*;

use brandmask_core::features::{BinaryDescriptors, FeatureExtractor, Features, KeyPoint};
use brandmask_core::raster::blur_gray;
use brandmask_core::rng::Rng;

use crate::preprocess::downscale;

const PATCH: i32 = 31;
const HALF: i32 = 15;
const BORDER: i32 = 22;

const CIRCLE: [(i32, i32); 16] = [
    (0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
    (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3),
];

#[derive(Clone, Debug)]
pub struct OrbConfig {
    pub n_features: usize,
    pub n_levels: usize,
    pub scale_factor: f64,
    pub fast_threshold: i32,
    /// Grid cell size (level px) for spreading keypoints.
    pub cell: u32,
    pub per_cell: usize,
}

impl Default for OrbConfig {
    fn default() -> Self {
        OrbConfig { n_features: 3000, n_levels: 6, scale_factor: 1.25, fast_threshold: 18, cell: 24, per_cell: 4 }
    }
}

pub struct OrbLite {
    pub cfg: OrbConfig,
    pattern: Vec<[i8; 4]>,
}

fn build_pattern() -> Vec<[i8; 4]> {
    // Fixed seed: descriptors must be identical across runs and machines.
    let mut rng = Rng::new(0x0B5E_ED00_0000_0001);
    let sigma = PATCH as f64 / 5.0;
    let sample = |rng: &mut Rng| -> i8 { (rng.normal() * sigma).round().clamp(-(HALF as f64), HALF as f64) as i8 };
    (0..256).map(|_| [sample(&mut rng), sample(&mut rng), sample(&mut rng), sample(&mut rng)]).collect()
}

fn fast_score(img: &GrayImage, x: i32, y: i32, t: i32) -> Option<i32> {
    let w = img.width() as usize;
    let raw = img.as_raw();
    let p = raw[y as usize * w + x as usize] as i32;
    let at = |k: usize| raw[(y + CIRCLE[k].1) as usize * w + (x + CIRCLE[k].0) as usize] as i32;
    // Any 9-arc contains at least two of the compass points.
    let compass = [at(0), at(4), at(8), at(12)];
    let bright = compass.iter().filter(|&&v| v > p + t).count();
    let dark = compass.iter().filter(|&&v| v < p - t).count();
    if bright < 2 && dark < 2 {
        return None;
    }
    let mut state = [0i8; 16];
    for (k, s) in state.iter_mut().enumerate() {
        let v = at(k);
        *s = if v > p + t { 1 } else if v < p - t { -1 } else { 0 };
    }
    for want in [1i8, -1] {
        let mut run = 0;
        for k in 0..32 {
            if state[k % 16] == want {
                run += 1;
                if run >= 9 {
                    let score: i32 = (0..16).map(|k| ((at(k) - p).abs() - t).max(0)).sum();
                    return Some(score);
                }
            } else {
                run = 0;
            }
        }
    }
    None
}

fn harris(img: &GrayImage, x: i32, y: i32) -> f32 {
    let w = img.width() as usize;
    let raw = img.as_raw();
    let at = |xx: i32, yy: i32| raw[yy as usize * w + xx as usize] as f32;
    let (mut a, mut b, mut c) = (0f32, 0f32, 0f32);
    for dy in -3..=3 {
        for dx in -3..=3 {
            let (xx, yy) = (x + dx, y + dy);
            let gx = at(xx + 1, yy) - at(xx - 1, yy);
            let gy = at(xx, yy + 1) - at(xx, yy - 1);
            a += gx * gx;
            b += gx * gy;
            c += gy * gy;
        }
    }
    a * c - b * b - 0.04 * (a + c) * (a + c)
}

fn orientation(img: &GrayImage, x: i32, y: i32) -> f32 {
    let w = img.width() as usize;
    let raw = img.as_raw();
    let (mut m01, mut m10) = (0f32, 0f32);
    for dy in -HALF..=HALF {
        for dx in -HALF..=HALF {
            if dx * dx + dy * dy > HALF * HALF {
                continue;
            }
            let v = raw[(y + dy) as usize * w + (x + dx) as usize] as f32;
            m10 += dx as f32 * v;
            m01 += dy as f32 * v;
        }
    }
    m01.atan2(m10)
}

struct Level {
    img: GrayImage,
    smooth: GrayImage,
    scale: f64,
}

impl OrbLite {
    pub fn new(cfg: OrbConfig) -> Self {
        OrbLite { cfg, pattern: build_pattern() }
    }

    fn describe(&self, smooth: &GrayImage, x: i32, y: i32, angle: f32) -> [u8; 32] {
        let w = smooth.width() as usize;
        let raw = smooth.as_raw();
        let (s, c) = angle.sin_cos();
        let rot = |px: i8, py: i8| -> (i32, i32) {
            let (fx, fy) = (px as f32, py as f32);
            ((c * fx - s * fy).round() as i32, (s * fx + c * fy).round() as i32)
        };
        let mut d = [0u8; 32];
        for (i, p) in self.pattern.iter().enumerate() {
            let (ax, ay) = rot(p[0], p[1]);
            let (bx, by) = rot(p[2], p[3]);
            let va = raw[(y + ay) as usize * w + (x + ax) as usize];
            let vb = raw[(y + by) as usize * w + (x + bx) as usize];
            if va < vb {
                d[i / 8] |= 1 << (i % 8);
            }
        }
        d
    }

    fn level_keypoints(&self, lv: &Level, li: usize, budget: usize, mask: Option<&GrayImage>) -> Vec<(KeyPoint, [u8; 32])> {
        let (w, h) = (lv.img.width() as i32, lv.img.height() as i32);
        if w <= 2 * BORDER || h <= 2 * BORDER || budget == 0 {
            return Vec::new();
        }
        let in_mask = |x: i32, y: i32| -> bool {
            match mask {
                None => true,
                Some(m) => {
                    let mx = ((x as f64 + 0.5) * lv.scale) as u32;
                    let my = ((y as f64 + 0.5) * lv.scale) as u32;
                    mx < m.width() && my < m.height() && m.get_pixel(mx, my)[0] > 0
                }
            }
        };
        let mut scores = vec![0i32; (w * h) as usize];
        let rows: Vec<Vec<(i32, i32)>> = (BORDER..h - BORDER)
            .into_par_iter()
            .map(|y| {
                let mut r = Vec::new();
                for x in BORDER..w - BORDER {
                    if let Some(s) = fast_score(&lv.img, x, y, self.cfg.fast_threshold) {
                        r.push((x, s));
                    }
                }
                r
            })
            .collect();
        for (k, r) in rows.iter().enumerate() {
            let y = BORDER + k as i32;
            for &(x, s) in r {
                scores[(y * w + x) as usize] = s;
            }
        }
        let mut cands: Vec<(f32, i32, i32)> = Vec::new();
        for (k, r) in rows.iter().enumerate() {
            let y = BORDER + k as i32;
            for &(x, s) in r {
                let mut is_max = true;
                'n: for dy in -1..=1 {
                    for dx in -1..=1 {
                        if (dx != 0 || dy != 0) && scores[((y + dy) * w + x + dx) as usize] > s {
                            is_max = false;
                            break 'n;
                        }
                    }
                }
                if is_max && in_mask(x, y) {
                    cands.push((harris(&lv.img, x, y), x, y));
                }
            }
        }
        cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        // Grid bucketing for spatial spread.
        let cell = self.cfg.cell as i32;
        let gw = (w + cell - 1) / cell;
        let mut per = vec![0usize; (gw * ((h + cell - 1) / cell)) as usize];
        let mut keep = Vec::new();
        for (r, x, y) in cands {
            if keep.len() >= budget {
                break;
            }
            let ci = ((y / cell) * gw + x / cell) as usize;
            if per[ci] >= self.cfg.per_cell {
                continue;
            }
            per[ci] += 1;
            keep.push((r, x, y));
        }
        keep.into_iter()
            .map(|(r, x, y)| {
                let angle = orientation(&lv.smooth, x, y);
                let d = self.describe(&lv.smooth, x, y, angle);
                let kp = KeyPoint {
                    x: ((x as f64 + 0.5) * lv.scale - 0.5) as f32,
                    y: ((y as f64 + 0.5) * lv.scale - 0.5) as f32,
                    size: (PATCH as f64 * lv.scale) as f32,
                    angle,
                    response: r,
                    octave: li as i32,
                };
                (kp, d)
            })
            .collect()
    }
}

impl Default for OrbLite {
    fn default() -> Self {
        OrbLite::new(OrbConfig::default())
    }
}

impl FeatureExtractor for OrbLite {
    fn name(&self) -> &str {
        "orb-lite"
    }

    fn extract(&self, img: &GrayImage, mask: Option<&GrayImage>) -> Result<Features> {
        let mut levels = Vec::new();
        for li in 0..self.cfg.n_levels {
            let scale = self.cfg.scale_factor.powi(li as i32);
            let im = if li == 0 { img.clone() } else { downscale(img, scale) };
            if im.width() as i32 <= 2 * BORDER + 4 || im.height() as i32 <= 2 * BORDER + 4 {
                break;
            }
            let smooth = blur_gray(&im, 1);
            levels.push(Level { img: im, smooth, scale });
        }
        // Budget per level proportional to its area (geometric series like ORB).
        let f = 1.0 / (self.cfg.scale_factor * self.cfg.scale_factor);
        let norm: f64 = (0..levels.len()).map(|i| f.powi(i as i32)).sum();
        let per_level: Vec<(KeyPoint, [u8; 32])> = levels
            .par_iter()
            .enumerate()
            .flat_map(|(li, lv)| {
                let budget = ((self.cfg.n_features as f64) * f.powi(li as i32) / norm).ceil() as usize;
                self.level_keypoints(lv, li, budget, mask)
            })
            .collect();
        let mut out = Features { keypoints: Vec::with_capacity(per_level.len()), descriptors: BinaryDescriptors::new(32) };
        for (kp, d) in per_level {
            out.keypoints.push(kp);
            out.descriptors.push(&d);
        }
        Ok(out)
    }
}

/// Wrap an angle to (-PI, PI].
pub fn wrap_angle(a: f32) -> f32 {
    let mut x = a % (2.0 * PI);
    if x <= -PI {
        x += 2.0 * PI;
    }
    if x > PI {
        x -= 2.0 * PI;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::features::hamming;
    use image::Luma;

    fn blobs(w: u32, h: u32, seed: u64) -> GrayImage {
        let mut rng = Rng::new(seed);
        let mut img = GrayImage::from_pixel(w, h, Luma([120]));
        for _ in 0..60 {
            let (cx, cy) = (rng.range(0.0, w as f64), rng.range(0.0, h as f64));
            let (rw, rh) = (rng.range(4.0, 20.0), rng.range(4.0, 20.0));
            let v = rng.below(256) as u8;
            for y in 0..h {
                for x in 0..w {
                    if ((x as f64 - cx) / rw).abs() < 1.0 && ((y as f64 - cy) / rh).abs() < 1.0 {
                        img.put_pixel(x, y, Luma([v]));
                    }
                }
            }
        }
        img
    }

    #[test]
    fn finds_features_and_rotated_copy_matches() {
        let img = blobs(240, 240, 3);
        let orb = OrbLite::default();
        let f = orb.extract(&img, None).unwrap();
        assert!(f.keypoints.len() > 50, "{}", f.keypoints.len());
        // 90 degree rotation: exact pixel permutation.
        let rot = image::imageops::rotate90(&img);
        let g = orb.extract(&rot, None).unwrap();
        let mut good = 0;
        let mut total = 0;
        for (i, k) in f.keypoints.iter().enumerate().filter(|(_, k)| k.octave == 0) {
            // rotate90: (x, y) -> (h - 1 - y, x)
            let (ex, ey) = (239.0 - k.y, k.x);
            if let Some((j, _)) = g.keypoints.iter().enumerate().find(|(_, q)| q.octave == 0 && (q.x - ex).abs() < 1.0 && (q.y - ey).abs() < 1.0) {
                total += 1;
                if hamming(f.descriptors.get(i), g.descriptors.get(j)) < 64 {
                    good += 1;
                }
            }
        }
        assert!(total > 10 && good as f64 / total as f64 > 0.7, "{good}/{total}");
    }
}

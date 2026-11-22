//! Sequences with known motion from one still frame and one mask polygon: frame t is the
//! source warped by a homography A_t (closed form in t, A_0 = identity), so the true mask at t
//! is A_t applied to the polygon.
//!
//! - Motion: translation, rotation, scale, perspective (a plane tilting about an axis through
//!   the mask's centre), or all four together. Rotation, scale and tilt are about the mask's
//!   centre.
//! - Context: `Camera` moves the whole frame; `Object` moves only the logo and a margin around
//!   it over a static background (the logo's original place filled with a heavy blur of the
//!   frame), so the mask's boundary separates two motions.
//! - Degradations: blur bursts, sensor noise, a brightness/contrast ramp, and a textured
//!   occluder sweeping across the logo (up to ~40% of its width covered).

use brandmask_core::geom::{pt, Pt};
use brandmask_core::rng::Rng;
use brandmask_core::warp::{Homography, Warp};
use image::{GrayImage, Luma};
use nalgebra::Matrix3;
use rayon::prelude::*;

use crate::points::{bounds, dist_to_polys, inside};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionKind {
    Translate,
    Rotate,
    Scale,
    Perspective,
    Combined,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Context {
    Camera,
    Object,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Degrade {
    pub blur: bool,
    pub noise: bool,
    pub light: bool,
    pub occlude: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Scenario {
    pub motion: MotionKind,
    pub context: Context,
    pub degrade: Degrade,
}

impl Scenario {
    pub fn name(&self) -> String {
        let m = match self.motion {
            MotionKind::Translate => "translate",
            MotionKind::Rotate => "rotate",
            MotionKind::Scale => "scale",
            MotionKind::Perspective => "perspective",
            MotionKind::Combined => "combined",
        };
        let d = self.degrade;
        let mut s = m.to_string();
        if d.blur && d.noise && d.light && d.occlude {
            s += "+all";
        } else {
            for (on, n) in [(d.blur, "+blur"), (d.noise, "+noise"), (d.light, "+light"), (d.occlude, "+occlusion")] {
                if on {
                    s += n;
                }
            }
        }
        s
    }
}

/// Per-case motion parameters (drawn once per case).
#[derive(Clone, Debug)]
pub struct MotionParams {
    pub centre: Pt,
    /// Pixels per frame.
    pub vel: Pt,
    /// Radians per frame.
    pub rot: f64,
    /// Log scale per frame.
    pub log_scale: f64,
    /// Tilt radians per frame, about the vertical (0) or horizontal (1) axis.
    pub tilt: f64,
    pub tilt_axis: u8,
    /// Distance of the tilting plane from the camera (pixels).
    pub depth: f64,
    /// Per-frame position jitter (camera shake), not accumulated.
    pub jitter: Vec<Pt>,
}

impl MotionParams {
    /// Parameters for `kind` for a mask with this bounding box in a `w` x `h` frame.
    pub fn draw(kind: MotionKind, b: [f64; 4], w: u32, h: u32, frames: usize, rng: &mut Rng) -> MotionParams {
        let centre = pt(0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]));
        let size = (b[2] - b[0]).max(b[3] - b[1]).max(8.0);
        let deg = std::f64::consts::PI / 180.0;
        let sign = |rng: &mut Rng| if rng.chance(0.5) { 1.0 } else { -1.0 };
        // Head roughly towards the frame centre so the mask stays in view longer.
        let vel = |rng: &mut Rng, lo: f64, hi: f64| {
            let to = (pt(w as f64 / 2.0, h as f64 / 2.0) - centre).y.atan2((pt(w as f64 / 2.0, h as f64 / 2.0) - centre).x);
            let a = to + rng.range(-1.0, 1.0);
            let s = rng.range(lo, hi);
            pt(s * a.cos(), s * a.sin())
        };
        let mut p = MotionParams { centre, vel: pt(0.0, 0.0), rot: 0.0, log_scale: 0.0, tilt: 0.0, tilt_axis: 0, depth: 2.5 * size, jitter: Vec::new() };
        match kind {
            MotionKind::Translate => p.vel = vel(rng, 1.5, 6.0),
            MotionKind::Rotate => {
                p.vel = vel(rng, 0.0, 1.0);
                p.rot = sign(rng) * rng.range(0.6, 1.5) * deg;
            }
            MotionKind::Scale => {
                p.vel = vel(rng, 0.0, 1.0);
                let s = if size < 40.0 { 1.0 } else { sign(rng) };
                p.log_scale = s * rng.range(0.01, 0.025);
            }
            MotionKind::Perspective => {
                p.vel = vel(rng, 0.0, 1.0);
                p.tilt = rng.range(0.8, 1.5) * deg;
                p.tilt_axis = rng.below(2) as u8;
            }
            MotionKind::Combined => {
                p.vel = vel(rng, 1.0, 4.0);
                p.rot = sign(rng) * rng.range(0.3, 0.8) * deg;
                p.log_scale = sign(rng) * rng.range(0.005, 0.015);
                p.tilt = rng.range(0.4, 0.8) * deg;
                p.tilt_axis = rng.below(2) as u8;
            }
        }
        let shake = if kind == MotionKind::Translate || kind == MotionKind::Combined { 0.6 } else { 0.0 };
        p.jitter = (0..=frames).map(|t| if t == 0 { pt(0.0, 0.0) } else { pt(shake * rng.normal(), shake * rng.normal()) }).collect();
        p
    }

    /// A_t: source (frame 0) pixels -> frame t pixels.
    pub fn at(&self, t: usize) -> Homography {
        let tf = t as f64;
        let c = self.centre;
        let j = self.jitter.get(t).copied().unwrap_or(pt(0.0, 0.0));
        let shift = |x: f64, y: f64| Matrix3::new(1.0, 0.0, x, 0.0, 1.0, y, 0.0, 0.0, 1.0);
        let (s, co) = (self.rot * tf).sin_cos();
        let k = (self.log_scale * tf).exp();
        let rs = Matrix3::new(k * co, -k * s, 0.0, k * s, k * co, 0.0, 0.0, 0.0, 1.0);
        let th = self.tilt * tf;
        let z = self.depth;
        let tilt = if self.tilt_axis == 0 {
            Matrix3::new(th.cos(), 0.0, 0.0, 0.0, 1.0, 0.0, th.sin() / z, 0.0, 1.0)
        } else {
            Matrix3::new(1.0, 0.0, 0.0, 0.0, th.cos(), 0.0, 0.0, th.sin() / z, 1.0)
        };
        let m = shift(c.x + self.vel.x * tf + j.x, c.y + self.vel.y * tf + j.y) * rs * tilt * shift(-c.x, -c.y);
        Homography::from_matrix(&m)
    }
}

/// A gray f32 image.
#[derive(Clone)]
pub struct GrayF {
    pub w: u32,
    pub h: u32,
    pub v: Vec<f32>,
}

impl GrayF {
    pub fn from_gray(g: &GrayImage) -> GrayF {
        GrayF { w: g.width(), h: g.height(), v: g.as_raw().iter().map(|&b| b as f32).collect() }
    }

    /// Bilinear sample with mirrored borders.
    pub fn sample(&self, x: f64, y: f64) -> f32 {
        let refl = |v: f64, n: u32| {
            let m = n as f64 - 1.0;
            let mut v = v;
            for _ in 0..4 {
                if v < 0.0 {
                    v = -v;
                }
                if v > m {
                    v = 2.0 * m - v;
                }
            }
            v.clamp(0.0, m)
        };
        let (x, y) = (refl(x, self.w), refl(y, self.h));
        let (x0, y0) = (x.floor() as usize, y.floor() as usize);
        let (x1, y1) = ((x0 + 1).min(self.w as usize - 1), (y0 + 1).min(self.h as usize - 1));
        let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
        let w = self.w as usize;
        let a = self.v[y0 * w + x0] * (1.0 - fx) + self.v[y0 * w + x1] * fx;
        let b = self.v[y1 * w + x0] * (1.0 - fx) + self.v[y1 * w + x1] * fx;
        a * (1.0 - fy) + b * fy
    }

    /// Separable Gaussian blur.
    pub fn blur(&self, sigma: f64) -> GrayF {
        if sigma <= 0.0 {
            return self.clone();
        }
        let r = (3.0 * sigma).ceil() as i64;
        let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32).collect();
        let ks: f32 = k.iter().sum();
        let (w, h) = (self.w as i64, self.h as i64);
        let pass = |src: &[f32], horiz: bool| -> Vec<f32> {
            (0..h * w)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let mut acc = 0.0;
                    for (j, kv) in k.iter().enumerate() {
                        let d = j as i64 - r;
                        let (sx, sy) = if horiz { ((x + d).clamp(0, w - 1), y) } else { (x, (y + d).clamp(0, h - 1)) };
                        acc += kv * src[(sy * w + sx) as usize];
                    }
                    acc / ks
                })
                .collect()
        };
        let a = pass(&self.v, true);
        GrayF { w: self.w, h: self.h, v: pass(&a, false) }
    }

    pub fn to_gray(&self) -> GrayImage {
        GrayImage::from_raw(self.w, self.h, self.v.iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect()).unwrap()
    }
}

/// The still frame and mask a sequence is made from.
pub struct Source {
    pub img: GrayF,
    pub poly: Vec<Pt>,
    /// Object context: the moving layer's alpha (the mask grown by a margin, feathered) and
    /// the static background (the frame with the logo's place blurred away).
    alpha: GrayF,
    bg: GrayF,
}

impl Source {
    pub fn new(img: GrayF, poly: Vec<Pt>) -> Source {
        let b = bounds(std::slice::from_ref(&poly)).unwrap_or([0.0; 4]);
        let margin = 4.0 + 0.25 * (b[2] - b[0]).min(b[3] - b[1]);
        let (w, h) = (img.w, img.h);
        let polys = [poly.clone()];
        let mut hard = GrayF { w, h, v: vec![0.0; (w * h) as usize] };
        let r = margin.ceil() as i64;
        for y in (b[1] as i64 - r).max(0)..(b[3] as i64 + r + 1).min(h as i64) {
            for x in (b[0] as i64 - r).max(0)..(b[2] as i64 + r + 1).min(w as i64) {
                let p = pt(x as f64 + 0.5, y as f64 + 0.5);
                if inside(&polys, &p) || dist_to_polys(&polys, &p) <= margin {
                    hard.v[(y as u32 * w + x as u32) as usize] = 1.0;
                }
            }
        }
        let alpha = hard.blur(1.5);
        // Background: the logo's place (grown more) filled with a heavy blur of the frame.
        let fill = img.blur(12.0);
        let wide = hard.blur(4.0);
        let bg = GrayF { w, h, v: img.v.iter().zip(&fill.v).zip(&wide.v).map(|((a, f), m)| { let m = (m * 2.0).min(1.0); a * (1.0 - m) + f * m }).collect() };
        Source { img, poly, alpha, bg }
    }

    /// The true mask polygon at frame t.
    pub fn truth(&self, p: &MotionParams, t: usize) -> Vec<Pt> {
        let a = p.at(t);
        self.poly.iter().map(|q| a.map(q)).collect()
    }

    /// Frame t of `sc` with motion `p`; `seed` drives the noise.
    pub fn render(&self, sc: &Scenario, p: &MotionParams, t: usize, frames: usize, seed: u64) -> GrayImage {
        let (w, h) = (self.img.w, self.img.h);
        let inv = p.at(t).inverse().expect("invertible motion");
        let d = sc.degrade;
        // Occluder: a textured bar sweeping across the true box between frames 5 and 25.
        let tb = bounds(&[self.truth(p, t)]).unwrap_or([0.0; 4]);
        let occ = (d.occlude && (5..=25).contains(&t)).then(|| {
            let ow = 0.4 * (tb[2] - tb[0]);
            let oh = 1.3 * (tb[3] - tb[1]);
            let f = (t - 5) as f64 / 20.0;
            let x0 = tb[0] - ow + f * (tb[2] - tb[0] + ow);
            let y0 = 0.5 * (tb[1] + tb[3]) - 0.5 * oh;
            [x0, y0, x0 + ow, y0 + oh]
        });
        let (gain, offset) = if d.light { (1.0 - 0.35 * t as f32 / frames as f32, 12.0 * t as f32 / frames as f32) } else { (1.0, 0.0) };
        let v: Vec<f32> = (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as f64, (i / w) as f64);
                let s = inv.map(&pt(x, y));
                let mut v = match sc.context {
                    Context::Camera => self.img.sample(s.x, s.y),
                    Context::Object => {
                        let a = self.alpha.sample(s.x, s.y);
                        a * self.img.sample(s.x, s.y) + (1.0 - a) * self.bg.v[i as usize]
                    }
                };
                if let Some(o) = occ {
                    if x >= o[0] && x < o[2] && y >= o[1] && y < o[3] {
                        // Texture from elsewhere in the frame, moving with the bar.
                        v = self.img.sample(x - o[0] + 0.5 * w as f64, y - o[1] + 0.3 * h as f64);
                    }
                }
                v * gain + offset
            })
            .collect();
        let mut img = GrayF { w, h, v };
        if d.blur && (3..=5).contains(&(t % 8)) {
            img = img.blur(2.2);
        }
        if d.noise {
            let mut rng = Rng::derive(seed, t as u64);
            for v in &mut img.v {
                *v += 7.0 * rng.normal() as f32;
            }
        }
        img.to_gray()
    }
}

/// Rasterises polygons (even-odd, pixel centres) into a w x h mask of 0/255.
pub fn raster(polys: &[Vec<Pt>], w: u32, h: u32) -> GrayImage {
    let mut m = GrayImage::new(w, h);
    for p in polys {
        brandmask_core::raster::fill_polygon(&mut m, p, (0.0, 0.0), 255);
    }
    m
}

/// IoU of two 0/255 masks (1 when both are empty).
pub fn mask_iou(a: &GrayImage, b: &GrayImage) -> f64 {
    let (mut i, mut u) = (0u64, 0u64);
    for (x, y) in a.as_raw().iter().zip(b.as_raw()) {
        let (x, y) = (*x > 127, *y > 127);
        i += (x && y) as u64;
        u += (x || y) as u64;
    }
    if u == 0 {
        1.0
    } else {
        i as f64 / u as f64
    }
}

/// Pixels of a 0/255 mask that are set.
pub fn mask_area(m: &GrayImage) -> u64 {
    m.as_raw().iter().filter(|&&v| v > 127).count() as u64
}

/// A flat gray image (tests).
pub fn flat(w: u32, h: u32, v: u8) -> GrayImage {
    GrayImage::from_pixel(w, h, Luma([v]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_t_is_the_source_moved_by_a_t() {
        let g = GrayImage::from_fn(160, 90, |x, y| Luma([((x * 7 + y * 13) % 200) as u8 + 20]));
        let poly = vec![pt(60.0, 30.0), pt(100.0, 30.0), pt(100.0, 60.0), pt(60.0, 60.0)];
        let src = Source::new(GrayF::from_gray(&g), poly.clone());
        let mut rng = Rng::new(1);
        let p = MotionParams::draw(MotionKind::Combined, [60.0, 30.0, 100.0, 60.0], 160, 90, 10, &mut rng);
        assert!(p.at(0).h.iter().zip(Homography::identity().h).all(|(a, b)| (a - b).abs() < 1e-12));
        let sc = Scenario { motion: MotionKind::Combined, context: Context::Camera, degrade: Degrade::default() };
        let f0 = src.render(&sc, &p, 0, 10, 0);
        assert_eq!(f0, g);
        // A pixel inside the mask at frame 6 shows the source pixel A_6^-1 maps it back to.
        let a6 = p.at(6);
        let q = a6.map(&pt(80.0, 45.0));
        let f6 = src.render(&sc, &p, 6, 10, 0);
        let got = f6.get_pixel(q.x.round() as u32, q.y.round() as u32)[0] as f32;
        let back = a6.inverse().unwrap().map(&pt(q.x.round(), q.y.round()));
        let want = GrayF::from_gray(&g).sample(back.x, back.y);
        assert!((got - want).abs() <= 1.0, "{got} vs {want}");
        // IoU sanity.
        let m = raster(std::slice::from_ref(&poly), 160, 90);
        assert_eq!(mask_area(&m), 40 * 30);
        assert_eq!(mask_iou(&m, &m), 1.0);
        assert!(mask_iou(&m, &raster(&[src.truth(&p, 6)], 160, 90)) < 1.0);
    }
}

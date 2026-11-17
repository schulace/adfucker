//! Pyramidal Lucas-Kanade point tracker (pure Rust) with forward-backward validation.

use image::GrayImage;
use rayon::prelude::*;

use brandmask_core::geom::{pt, Pt};
use brandmask_core::raster::bilinear_f32;

pub trait PointTracker: Send {
    /// Track `pts` from `prev` to `next`; None = lost.
    fn track(&mut self, prev: &GrayImage, next: &GrayImage, pts: &[Pt]) -> Vec<Option<Pt>>;
}

pub struct FloatImage {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f32>,
}

impl FloatImage {
    fn at(&self, x: f64, y: f64) -> f32 {
        bilinear_f32(&self.data, self.w, self.h, x, y)
    }
}

fn half(img: &FloatImage) -> FloatImage {
    let w = (img.w / 2).max(1);
    let h = (img.h / 2).max(1);
    let mut data = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (x0, y0) = (2 * x, 2 * y);
            let (x1, y1) = ((2 * x + 1).min(img.w - 1), (2 * y + 1).min(img.h - 1));
            data[y * w + x] = 0.25 * (img.data[y0 * img.w + x0] + img.data[y0 * img.w + x1] + img.data[y1 * img.w + x0] + img.data[y1 * img.w + x1]);
        }
    }
    FloatImage { w, h, data }
}

pub fn pyramid(img: &GrayImage, levels: usize) -> Vec<FloatImage> {
    let base = FloatImage { w: img.width() as usize, h: img.height() as usize, data: img.as_raw().iter().map(|&v| v as f32).collect() };
    let mut out = vec![base];
    while out.len() < levels && out.last().unwrap().w > 16 && out.last().unwrap().h > 16 {
        let next = half(out.last().unwrap());
        out.push(next);
    }
    out
}

#[derive(Clone, Debug)]
pub struct LkConfig {
    pub half_win: i32,
    pub levels: usize,
    pub iters: usize,
    pub eps: f64,
    pub min_eig: f64,
    pub fb_thresh: f64,
}

impl Default for LkConfig {
    fn default() -> Self {
        LkConfig { half_win: 7, levels: 4, iters: 20, eps: 0.02, min_eig: 1e-3, fb_thresh: 1.0 }
    }
}

fn lk_point(pi: &[FloatImage], pj: &[FloatImage], p: Pt, cfg: &LkConfig) -> Option<Pt> {
    let mut g = pt(0.0, 0.0);
    let hw = cfg.half_win;
    let n = ((2 * hw + 1) * (2 * hw + 1)) as f64;
    for l in (0..pi.len()).rev() {
        let s = 1.0 / (1u64 << l) as f64;
        let (i, j) = (&pi[l], &pj[l]);
        let c = pt(p.x * s, p.y * s);
        if c.x < 1.0 || c.y < 1.0 || c.x > i.w as f64 - 2.0 || c.y > i.h as f64 - 2.0 {
            return None;
        }
        let mut patch = Vec::with_capacity(n as usize);
        let (mut gxx, mut gxy, mut gyy) = (0f64, 0f64, 0f64);
        for dy in -hw..=hw {
            for dx in -hw..=hw {
                let (x, y) = (c.x + dx as f64, c.y + dy as f64);
                let ix = 0.5 * (i.at(x + 1.0, y) - i.at(x - 1.0, y)) as f64;
                let iy = 0.5 * (i.at(x, y + 1.0) - i.at(x, y - 1.0)) as f64;
                gxx += ix * ix;
                gxy += ix * iy;
                gyy += iy * iy;
                patch.push((i.at(x, y), ix, iy));
            }
        }
        let det = gxx * gyy - gxy * gxy;
        let min_eig = 0.5 * (gxx + gyy - ((gxx - gyy).powi(2) + 4.0 * gxy * gxy).sqrt()) / n;
        if det.abs() < 1e-9 || min_eig < cfg.min_eig * 255.0 * 255.0 / 1000.0 {
            return None;
        }
        let mut v = pt(0.0, 0.0);
        for _ in 0..cfg.iters {
            let (mut bx, mut by) = (0f64, 0f64);
            let mut k = 0;
            for dy in -hw..=hw {
                for dx in -hw..=hw {
                    let (iv, ix, iy) = patch[k];
                    k += 1;
                    let jv = j.at(c.x + dx as f64 + g.x + v.x, c.y + dy as f64 + g.y + v.y);
                    let diff = (iv - jv) as f64;
                    bx += diff * ix;
                    by += diff * iy;
                }
            }
            let dx = (gyy * bx - gxy * by) / det;
            let dy = (gxx * by - gxy * bx) / det;
            v = pt(v.x + dx, v.y + dy);
            if dx * dx + dy * dy < cfg.eps * cfg.eps {
                break;
            }
        }
        g = if l > 0 { pt(2.0 * (g.x + v.x), 2.0 * (g.y + v.y)) } else { pt(g.x + v.x, g.y + v.y) };
    }
    let q = pt(p.x + g.x, p.y + g.y);
    let (w, h) = (pj[0].w as f64, pj[0].h as f64);
    (q.x >= 0.0 && q.y >= 0.0 && q.x < w && q.y < h && q.x.is_finite()).then_some(q)
}

pub struct PyramidalLk {
    pub cfg: LkConfig,
}

impl Default for PyramidalLk {
    fn default() -> Self {
        PyramidalLk { cfg: LkConfig::default() }
    }
}

impl PointTracker for PyramidalLk {
    fn track(&mut self, prev: &GrayImage, next: &GrayImage, pts: &[Pt]) -> Vec<Option<Pt>> {
        let pi = pyramid(prev, self.cfg.levels);
        let pj = pyramid(next, self.cfg.levels);
        let cfg = &self.cfg;
        pts.par_iter()
            .map(|&p| {
                let q = lk_point(&pi, &pj, p, cfg)?;
                let back = lk_point(&pj, &pi, q, cfg)?;
                ((back - p).norm() <= cfg.fb_thresh).then_some(q)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::rng::Rng;
    use image::Luma;

    fn texture(w: u32, h: u32, dx: f64, dy: f64) -> GrayImage {
        // Smooth random texture, sampled with a sub-pixel shift.
        let mut rng = Rng::new(4);
        let waves: Vec<(f64, f64, f64, f64)> = (0..12).map(|_| (rng.range(0.03, 0.15), rng.range(0.03, 0.15), rng.range(0.0, 6.28), rng.range(10.0, 25.0))).collect();
        GrayImage::from_fn(w, h, |x, y| {
            let (u, v) = (x as f64 - dx, y as f64 - dy);
            let s: f64 = waves.iter().map(|(a, b, ph, amp)| amp * (a * u + b * v + ph).sin() * (b * u - a * v).cos()).sum();
            Luma([(128.0 + s).clamp(0.0, 255.0) as u8])
        })
    }

    #[test]
    fn tracks_translation() {
        let a = texture(200, 160, 0.0, 0.0);
        let b = texture(200, 160, 6.4, -3.3);
        let pts = vec![pt(60.0, 60.0), pt(100.0, 80.0), pt(140.0, 100.0)];
        let mut lk = PyramidalLk::default();
        let out = lk.track(&a, &b, &pts);
        let mut ok = 0;
        for (p, q) in pts.iter().zip(out) {
            if let Some(q) = q {
                assert!((q.x - p.x - 6.4).abs() < 0.3 && (q.y - p.y + 3.3).abs() < 0.3, "{p:?} -> {q:?}");
                ok += 1;
            }
        }
        assert!(ok >= 2);
    }
}

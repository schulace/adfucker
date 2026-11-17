//! Binary/alpha mask and image primitives used by mask, synth and eval.
//!
//! Masks are `image::GrayImage` (0 = off, 255 = fully on; intermediate = feathered alpha).

use std::collections::VecDeque;

use image::{GrayImage, Luma, Rgb, RgbImage, RgbaImage};
use rayon::prelude::*;

use crate::geom::{BBox, Pt};

/// A mask covering only a region of interest of a larger frame.
#[derive(Clone, Debug)]
pub struct RoiMask {
    pub x0: i64,
    pub y0: i64,
    pub alpha: GrayImage,
}

impl RoiMask {
    pub fn empty() -> Self {
        RoiMask { x0: 0, y0: 0, alpha: GrayImage::new(0, 0) }
    }
    pub fn is_empty(&self) -> bool {
        self.alpha.width() == 0 || self.alpha.height() == 0
    }
    /// Alpha at absolute frame coords (0 outside).
    pub fn at(&self, x: i64, y: i64) -> u8 {
        let lx = x - self.x0;
        let ly = y - self.y0;
        if lx < 0 || ly < 0 || lx >= self.alpha.width() as i64 || ly >= self.alpha.height() as i64 {
            0
        } else {
            self.alpha.get_pixel(lx as u32, ly as u32)[0]
        }
    }
    /// Max-composite into a full-frame mask.
    pub fn paint_max(&self, dst: &mut GrayImage) {
        for (lx, ly, p) in self.alpha.enumerate_pixels() {
            let x = self.x0 + lx as i64;
            let y = self.y0 + ly as i64;
            if x >= 0 && y >= 0 && x < dst.width() as i64 && y < dst.height() as i64 {
                let d = dst.get_pixel_mut(x as u32, y as u32);
                d[0] = d[0].max(p[0]);
            }
        }
    }
    pub fn count_on(&self, thresh: u8) -> usize {
        count_on(&self.alpha, thresh)
    }
}

pub fn count_on(m: &GrayImage, thresh: u8) -> usize {
    m.as_raw().iter().filter(|&&v| v >= thresh).count()
}

/// Tight bounding box (inclusive pixel coords) of pixels >= thresh.
pub fn mask_bbox(m: &GrayImage, thresh: u8) -> Option<(u32, u32, u32, u32)> {
    let (w, h) = m.dimensions();
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if m.get_pixel(x, y)[0] >= thresh {
                any = true;
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    any.then_some((x0, y0, x1, y1))
}

/// Scanline fill (even-odd) of a polygon given in the mask's own pixel coordinates,
/// sampled at pixel centres. `offset` is subtracted from the polygon first.
pub fn fill_polygon(m: &mut GrayImage, poly: &[Pt], offset: (f64, f64), value: u8) {
    let n = poly.len();
    if n < 3 {
        return;
    }
    let (w, h) = m.dimensions();
    let pts: Vec<(f64, f64)> = poly.iter().map(|p| (p.x - offset.0, p.y - offset.1)).collect();
    let ymin = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min).floor().max(0.0) as i64;
    let ymax = pts.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max).ceil().min(h as f64 - 1.0) as i64;
    let mut xs: Vec<f64> = Vec::new();
    for y in ymin..=ymax {
        let yc = y as f64 + 0.5;
        xs.clear();
        for i in 0..n {
            let (x0, y0) = pts[i];
            let (x1, y1) = pts[(i + 1) % n];
            if (y0 <= yc && y1 > yc) || (y1 <= yc && y0 > yc) {
                xs.push(x0 + (yc - y0) / (y1 - y0) * (x1 - x0));
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for pair in xs.chunks(2) {
            if pair.len() < 2 {
                break;
            }
            let xa = (pair[0] - 0.5).ceil().max(0.0) as i64;
            let xb = (pair[1] - 0.5).floor().min(w as f64 - 1.0) as i64;
            for x in xa..=xb {
                m.put_pixel(x as u32, y as u32, Luma([value]));
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Component {
    pub label: u32,
    pub area: usize,
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

/// 8-connected components of pixels >= thresh. Labels are 1-based; 0 = background.
pub fn connected_components(m: &GrayImage, thresh: u8) -> (Vec<u32>, Vec<Component>) {
    let (w, h) = m.dimensions();
    let (wi, hi) = (w as i64, h as i64);
    let mut labels = vec![0u32; (w * h) as usize];
    let mut comps = Vec::new();
    let mut queue = VecDeque::new();
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if labels[idx] != 0 || m.get_pixel(x, y)[0] < thresh {
                continue;
            }
            let label = comps.len() as u32 + 1;
            let mut c = Component { label, area: 0, x0: x, y0: y, x1: x, y1: y };
            labels[idx] = label;
            queue.push_back((x as i64, y as i64));
            while let Some((cx, cy)) = queue.pop_front() {
                c.area += 1;
                c.x0 = c.x0.min(cx as u32);
                c.y0 = c.y0.min(cy as u32);
                c.x1 = c.x1.max(cx as u32);
                c.y1 = c.y1.max(cy as u32);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let nx = cx + dx;
                        let ny = cy + dy;
                        if nx < 0 || ny < 0 || nx >= wi || ny >= hi {
                            continue;
                        }
                        let nidx = (ny * wi + nx) as usize;
                        if labels[nidx] == 0 && m.get_pixel(nx as u32, ny as u32)[0] >= thresh {
                            labels[nidx] = label;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
            comps.push(c);
        }
    }
    (labels, comps)
}

const EDT_INF: f32 = 1e20;

fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = -EDT_INF;
    z[1] = EDT_INF;
    for q in 1..n {
        loop {
            let p = v[k];
            let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * q as f32 - 2.0 * p as f32);
            if s <= z[k] && k > 0 {
                k -= 1;
                continue;
            }
            if s <= z[k] {
                // k == 0: replace
                v[0] = q;
                z[0] = -EDT_INF;
                z[1] = EDT_INF;
                break;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = EDT_INF;
            break;
        }
    }
    k = 0;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let p = v[k];
        let dq = q as f32 - p as f32;
        d[q] = dq * dq + f[p];
    }
}

/// Squared Euclidean distance from each pixel to the nearest pixel >= thresh
/// (Felzenszwalb & Huttenlocher). Pixels that are on get 0.
pub fn edt_sq(m: &GrayImage, thresh: u8) -> Vec<f32> {
    let (w, h) = (m.width() as usize, m.height() as usize);
    let mut g = vec![EDT_INF; w * h];
    for (i, p) in m.as_raw().iter().enumerate() {
        if *p >= thresh {
            g[i] = 0.0;
        }
    }
    let n = w.max(h);
    let mut f = vec![0f32; n];
    let mut d = vec![0f32; n];
    let mut v = vec![0usize; n];
    let mut z = vec![0f32; n + 1];
    for x in 0..w {
        for y in 0..h {
            f[y] = g[y * w + x];
        }
        edt_1d(&f[..h], &mut d[..h], &mut v[..h], &mut z[..h + 1]);
        for y in 0..h {
            g[y * w + x] = d[y];
        }
    }
    for y in 0..h {
        f[..w].copy_from_slice(&g[y * w..(y + 1) * w]);
        edt_1d(&f[..w], &mut d[..w], &mut v[..w], &mut z[..w + 1]);
        g[y * w..(y + 1) * w].copy_from_slice(&d[..w]);
    }
    g
}

/// Euclidean dilation by radius r (pixels within distance <= r of an on pixel).
pub fn dilate(m: &GrayImage, r: f64) -> GrayImage {
    let d = edt_sq(m, 128);
    let r2 = (r * r) as f32 + 1e-3;
    GrayImage::from_fn(m.width(), m.height(), |x, y| {
        Luma([if d[(y * m.width() + x) as usize] <= r2 { 255 } else { 0 }])
    })
}

/// Euclidean erosion by radius r.
pub fn erode(m: &GrayImage, r: f64) -> GrayImage {
    let inv = invert(m);
    let grown = dilate(&inv, r);
    invert(&grown)
}

pub fn invert(m: &GrayImage) -> GrayImage {
    GrayImage::from_fn(m.width(), m.height(), |x, y| Luma([255 - m.get_pixel(x, y)[0]]))
}

/// Binary mask -> alpha with a linear ramp *outside* the mask over `feather` px.
/// The inside stays at 255 so feathering never reduces coverage of the mask itself.
pub fn feather_outward(m: &GrayImage, feather: f64) -> GrayImage {
    if feather <= 0.0 {
        return m.clone();
    }
    let d = edt_sq(m, 128);
    GrayImage::from_fn(m.width(), m.height(), |x, y| {
        let dist = (d[(y * m.width() + x) as usize] as f64).sqrt();
        let a = if dist <= 0.0 { 1.0 } else { (1.0 - dist / (feather + 1.0)).max(0.0) };
        Luma([(a * 255.0).round() as u8])
    })
}

pub fn union_max(a: &mut GrayImage, b: &GrayImage) {
    for (pa, pb) in a.pixels_mut().zip(b.pixels()) {
        pa[0] = pa[0].max(pb[0]);
    }
}

/// a & !b, binary at 128.
pub fn subtract(a: &GrayImage, b: &GrayImage) -> GrayImage {
    GrayImage::from_fn(a.width(), a.height(), |x, y| {
        let on = a.get_pixel(x, y)[0] >= 128 && b.get_pixel(x, y)[0] < 128;
        Luma([if on { 255 } else { 0 }])
    })
}

/// Columns per parallel stripe of the vertical box pass (running sums stay in cache).
const STRIPE: usize = 64;

fn box_blur_channel(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return src.to_vec();
    }
    let norm = (2 * r + 1) as f32;
    // Horizontal running sums, one row per task.
    let mut tmp = vec![0f32; w * h];
    tmp.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(dst, row)| {
        let ext = |i: i64| row[i.clamp(0, w as i64 - 1) as usize];
        let mut acc = 0f32;
        for i in -(r as i64)..=(r as i64) {
            acc += ext(i);
        }
        for (x, d) in dst.iter_mut().enumerate() {
            *d = acc / norm;
            acc += ext(x as i64 + r as i64 + 1) - ext(x as i64 - r as i64);
        }
    });
    // Vertical running sums per column (same order as a column-at-a-time pass), one stripe
    // of columns per task, then scattered back.
    let stripes: Vec<(usize, Vec<f32>)> = (0..w.div_ceil(STRIPE))
        .into_par_iter()
        .map(|s| {
            let (x0, x1) = (s * STRIPE, ((s + 1) * STRIPE).min(w));
            let sw = x1 - x0;
            let ext = |i: i64, x: usize| tmp[i.clamp(0, h as i64 - 1) as usize * w + x];
            let mut acc: Vec<f32> = (x0..x1).map(|x| (-(r as i64)..=(r as i64)).fold(0f32, |a, i| a + ext(i, x))).collect();
            let mut out = vec![0f32; sw * h];
            for y in 0..h {
                for (k, x) in (x0..x1).enumerate() {
                    out[y * sw + k] = acc[k] / norm;
                    acc[k] += ext(y as i64 + r as i64 + 1, x) - ext(y as i64 - r as i64, x);
                }
            }
            (x0, out)
        })
        .collect();
    let mut out = vec![0f32; w * h];
    for (x0, stripe) in stripes {
        let sw = stripe.len() / h.max(1);
        for y in 0..h {
            out[y * w + x0..y * w + x0 + sw].copy_from_slice(&stripe[y * sw..(y + 1) * sw]);
        }
    }
    out
}

/// Approximate Gaussian: three box passes, sigma ≈ r * sqrt(... ) — good enough for degradations.
pub fn blur_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let a = box_blur_channel(src, w, h, radius);
    let b = box_blur_channel(&a, w, h, radius);
    box_blur_channel(&b, w, h, radius)
}

pub fn blur_rgb(img: &RgbImage, radius: usize) -> RgbImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut chans: Vec<Vec<f32>> = (0..3).map(|_| Vec::with_capacity(w * h)).collect();
    for p in img.pixels() {
        for c in 0..3 {
            chans[c].push(p[c] as f32);
        }
    }
    let blurred: Vec<Vec<f32>> = chans.iter().map(|ch| blur_f32(ch, w, h, radius)).collect();
    RgbImage::from_fn(img.width(), img.height(), |x, y| {
        let i = y as usize * w + x as usize;
        Rgb([
            blurred[0][i].round().clamp(0.0, 255.0) as u8,
            blurred[1][i].round().clamp(0.0, 255.0) as u8,
            blurred[2][i].round().clamp(0.0, 255.0) as u8,
        ])
    })
}

pub fn blur_gray(img: &GrayImage, radius: usize) -> GrayImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let src: Vec<f32> = img.as_raw().par_iter().map(|&v| v as f32).collect();
    let b = blur_f32(&src, w, h, radius);
    let raw: Vec<u8> = b.par_iter().map(|v| v.round().clamp(0.0, 255.0) as u8).collect();
    GrayImage::from_raw(img.width(), img.height(), raw).expect("w x h buffer")
}

pub fn to_gray(img: &RgbImage) -> GrayImage {
    let raw: Vec<u8> = img
        .as_raw()
        .par_chunks(3)
        .map(|p| {
            let l = 0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32;
            l.round().clamp(0.0, 255.0) as u8
        })
        .collect();
    GrayImage::from_raw(img.width(), img.height(), raw).expect("w x h buffer")
}

/// Flatten RGBA over a solid background colour.
pub fn rgba_over(img: &RgbaImage, bg: [u8; 3]) -> RgbImage {
    RgbImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y);
        let a = p[3] as f32 / 255.0;
        Rgb([
            (p[0] as f32 * a + bg[0] as f32 * (1.0 - a)).round() as u8,
            (p[1] as f32 * a + bg[1] as f32 * (1.0 - a)).round() as u8,
            (p[2] as f32 * a + bg[2] as f32 * (1.0 - a)).round() as u8,
        ])
    })
}

/// Bilinear sample of a single-channel f32 image; edges clamped.
pub fn bilinear_f32(data: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    let xf = x.clamp(0.0, (w - 1) as f64);
    let yf = y.clamp(0.0, (h - 1) as f64);
    let x0 = xf.floor() as usize;
    let y0 = yf.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (xf - x0 as f64) as f32;
    let fy = (yf - y0 as f64) as f32;
    let a = data[y0 * w + x0] * (1.0 - fx) + data[y0 * w + x1] * fx;
    let b = data[y1 * w + x0] * (1.0 - fx) + data[y1 * w + x1] * fx;
    a * (1.0 - fy) + b * fy
}

/// Bilinear sample of premultiplied RGBA (returns premultiplied, 0..255). Outside = transparent.
pub fn sample_rgba_premul(img: &RgbaImage, x: f64, y: f64) -> [f32; 4] {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let xf = x - 0.5;
    let yf = y - 0.5;
    let x0 = xf.floor() as i64;
    let y0 = yf.floor() as i64;
    let fx = (xf - x0 as f64) as f32;
    let fy = (yf - y0 as f64) as f32;
    let mut out = [0f32; 4];
    for (dx, dy, wgt) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
        let xx = x0 + dx;
        let yy = y0 + dy;
        if xx < 0 || yy < 0 || xx >= w || yy >= h || wgt == 0.0 {
            continue;
        }
        let p = img.get_pixel(xx as u32, yy as u32);
        let a = p[3] as f32 / 255.0;
        out[0] += p[0] as f32 * a * wgt;
        out[1] += p[1] as f32 * a * wgt;
        out[2] += p[2] as f32 * a * wgt;
        out[3] += p[3] as f32 * wgt;
    }
    out
}

/// 2x box downsample of RGBA (premultiplied averaging).
pub fn downsample_rgba(img: &RgbaImage) -> RgbaImage {
    let w = (img.width() / 2).max(1);
    let h = (img.height() / 2).max(1);
    RgbaImage::from_fn(w, h, |x, y| {
        let mut acc = [0f32; 4];
        for dy in 0..2 {
            for dx in 0..2 {
                let sx = (2 * x + dx).min(img.width() - 1);
                let sy = (2 * y + dy).min(img.height() - 1);
                let p = img.get_pixel(sx, sy);
                let a = p[3] as f32 / 255.0;
                acc[0] += p[0] as f32 * a;
                acc[1] += p[1] as f32 * a;
                acc[2] += p[2] as f32 * a;
                acc[3] += p[3] as f32;
            }
        }
        let a = acc[3] / 4.0;
        let un = if a > 0.0 { 255.0 / a } else { 0.0 };
        image::Rgba([
            (acc[0] / 4.0 * un).round().clamp(0.0, 255.0) as u8,
            (acc[1] / 4.0 * un).round().clamp(0.0, 255.0) as u8,
            (acc[2] / 4.0 * un).round().clamp(0.0, 255.0) as u8,
            a.round().clamp(0.0, 255.0) as u8,
        ])
    })
}

/// Pixel-space bbox -> integer ROI clipped to the frame.
pub fn clip_bbox(b: &BBox, w: u32, h: u32) -> Option<(u32, u32, u32, u32)> {
    let x0 = b.x0.floor().max(0.0) as i64;
    let y0 = b.y0.floor().max(0.0) as i64;
    let x1 = (b.x1.ceil() as i64).min(w as i64 - 1);
    let y1 = (b.y1.ceil() as i64).min(h as i64 - 1);
    if x1 < x0 || y1 < y0 {
        return None;
    }
    Some((x0 as u32, y0 as u32, x1 as u32, y1 as u32))
}

/// Sobel gradients of a grayscale image (f32, edges clamped).
pub fn sobel(img: &GrayImage) -> (Vec<f32>, Vec<f32>) {
    let (w, h) = (img.width() as i64, img.height() as i64);
    let raw = img.as_raw();
    let at = |x: i64, y: i64| raw[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize] as f32;
    let mut gx = vec![0f32; (w * h) as usize];
    let mut gy = vec![0f32; (w * h) as usize];
    gx.par_chunks_mut(w as usize).zip(gy.par_chunks_mut(w as usize)).enumerate().for_each(|(y, (rx, ry))| {
        let y = y as i64;
        for x in 0..w {
            rx[x as usize] = (at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1)) - (at(x - 1, y - 1) + 2.0 * at(x - 1, y) + at(x - 1, y + 1));
            ry[x as usize] = (at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1)) - (at(x - 1, y - 1) + 2.0 * at(x, y - 1) + at(x + 1, y - 1));
        }
    });
    (gx, gy)
}

/// Resize RGBA with simple area/bilinear sampling (premultiplied); used for template
/// normalisation and thumbnails.
pub fn resize_rgba(img: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    let mut src = img.clone();
    while src.width() / 2 >= w.max(1) && src.height() / 2 >= h.max(1) {
        src = downsample_rgba(&src);
    }
    let sx = src.width() as f64 / w.max(1) as f64;
    let sy = src.height() as f64 / h.max(1) as f64;
    RgbaImage::from_fn(w.max(1), h.max(1), |x, y| {
        let s = sample_rgba_premul(&src, (x as f64 + 0.5) * sx, (y as f64 + 0.5) * sy);
        let a = s[3];
        let un = if a > 0.0 { 255.0 / a } else { 0.0 };
        image::Rgba([
            (s[0] * un).round().clamp(0.0, 255.0) as u8,
            (s[1] * un).round().clamp(0.0, 255.0) as u8,
            (s[2] * un).round().clamp(0.0, 255.0) as u8,
            a.round().clamp(0.0, 255.0) as u8,
        ])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::pt;

    #[test]
    fn polygon_fill_area() {
        let mut m = GrayImage::new(20, 20);
        fill_polygon(&mut m, &[pt(2.0, 2.0), pt(12.0, 2.0), pt(12.0, 7.0), pt(2.0, 7.0)], (0.0, 0.0), 255);
        assert_eq!(count_on(&m, 128), 50);
    }

    #[test]
    fn edt_and_dilate() {
        let mut m = GrayImage::new(21, 21);
        m.put_pixel(10, 10, Luma([255]));
        let d = edt_sq(&m, 128);
        assert_eq!(d[10 * 21 + 13], 9.0);
        assert_eq!(d[13 * 21 + 14], 25.0);
        let dl = dilate(&m, 3.0);
        // disc of radius 3: 29 lattice points
        assert_eq!(count_on(&dl, 128), 29);
        let er = erode(&dl, 1.0);
        assert!(count_on(&er, 128) < 29 && count_on(&er, 128) > 0);
    }

    #[test]
    fn components_count() {
        let mut m = GrayImage::new(10, 10);
        m.put_pixel(1, 1, Luma([255]));
        m.put_pixel(2, 2, Luma([255])); // diagonal -> same 8-component
        m.put_pixel(7, 7, Luma([255]));
        let (_, comps) = connected_components(&m, 128);
        assert_eq!(comps.len(), 2);
    }
}

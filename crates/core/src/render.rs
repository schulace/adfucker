//! Forward-warp a template through any [`Warp`] by rasterising a fine triangle mesh.
//!
//! Works for non-invertible models (cylinder, TPS) because we only need the forward map:
//! each mesh triangle is affine-interpolated in frame space. A mip pyramid of the
//! template avoids aliasing when logos are shrunk to ~20 px.

use image::{GrayImage, Luma, RgbImage, RgbaImage};

use crate::geom::{pt, BBox, Pt};
use crate::raster::{downsample_rgba, sample_rgba_premul, RoiMask};
use crate::warp::Warp;

pub struct TemplatePyramid {
    pub levels: Vec<RgbaImage>,
}

impl TemplatePyramid {
    pub fn new(img: &RgbaImage) -> Self {
        let mut levels = vec![img.clone()];
        while levels.last().map(|l| l.width().min(l.height()) > 8).unwrap_or(false) && levels.len() < 10 {
            let next = downsample_rgba(levels.last().unwrap());
            levels.push(next);
        }
        TemplatePyramid { levels }
    }
    pub fn width(&self) -> u32 {
        self.levels[0].width()
    }
    pub fn height(&self) -> u32 {
        self.levels[0].height()
    }
}

/// Premultiplied RGBA layer (0..255 floats) covering a frame ROI.
pub struct WarpedLayer {
    pub x0: i64,
    pub y0: i64,
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<[f32; 4]>,
}

impl WarpedLayer {
    pub fn alpha_at(&self, x: i64, y: i64) -> f32 {
        let lx = x - self.x0;
        let ly = y - self.y0;
        if lx < 0 || ly < 0 || lx >= self.w as i64 || ly >= self.h as i64 {
            0.0
        } else {
            self.rgba[(ly as u32 * self.w + lx as u32) as usize][3]
        }
    }

    /// Binary mask of pixels whose coverage >= `thresh` (0..1).
    pub fn alpha_mask(&self, thresh: f32) -> RoiMask {
        let t = thresh * 255.0;
        let alpha = GrayImage::from_fn(self.w, self.h, |x, y| {
            Luma([if self.rgba[(y * self.w + x) as usize][3] >= t { 255 } else { 0 }])
        });
        RoiMask { x0: self.x0, y0: self.y0, alpha }
    }

    /// Porter-Duff "over" into an RGB frame, optionally modulated per pixel by `keep`
    /// (0 = drop logo pixel there, e.g. under an occluder).
    pub fn composite_over(&self, dst: &mut RgbImage, keep: Option<&dyn Fn(i64, i64) -> f32>) {
        for ly in 0..self.h {
            for lx in 0..self.w {
                let s = self.rgba[(ly * self.w + lx) as usize];
                if s[3] <= 0.0 {
                    continue;
                }
                let x = self.x0 + lx as i64;
                let y = self.y0 + ly as i64;
                if x < 0 || y < 0 || x >= dst.width() as i64 || y >= dst.height() as i64 {
                    continue;
                }
                let k = keep.map(|f| f(x, y)).unwrap_or(1.0);
                if k <= 0.0 {
                    continue;
                }
                let a = s[3] / 255.0 * k;
                let d = dst.get_pixel_mut(x as u32, y as u32);
                for c in 0..3 {
                    let v = s[c] * k + d[c] as f32 * (1.0 - a);
                    d[c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

fn tri_area(a: &Pt, b: &Pt, c: &Pt) -> f64 {
    0.5 * ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y))
}

struct MeshTri {
    f: [Pt; 3],
    t: [Pt; 3],
}

fn raster_tri(tri: &MeshTri, pyr: &TemplatePyramid, layer: &mut WarpedLayer) {
    let area_f = tri_area(&tri.f[0], &tri.f[1], &tri.f[2]);
    if area_f.abs() < 1e-9 {
        return;
    }
    let area_t = tri_area(&tri.t[0], &tri.t[1], &tri.t[2]).abs();
    let lvl_f = 0.5 * (area_t / area_f.abs()).max(1e-9).log2();
    let lvl = (lvl_f.max(0.0).floor() as usize).min(pyr.levels.len() - 1);
    let scale = 1.0 / (1u64 << lvl) as f64;
    let img = &pyr.levels[lvl];
    let Some(bb) = BBox::of(&tri.f) else { return };
    let x0 = (bb.x0.floor() as i64).max(layer.x0);
    let y0 = (bb.y0.floor() as i64).max(layer.y0);
    let x1 = (bb.x1.ceil() as i64).min(layer.x0 + layer.w as i64 - 1);
    let y1 = (bb.y1.ceil() as i64).min(layer.y0 + layer.h as i64 - 1);
    let eps = -1e-7;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let p = pt(x as f64 + 0.5, y as f64 + 0.5);
            let w0 = tri_area(&tri.f[1], &tri.f[2], &p) / area_f;
            let w1 = tri_area(&tri.f[2], &tri.f[0], &p) / area_f;
            let w2 = 1.0 - w0 - w1;
            if w0 < eps || w1 < eps || w2 < eps {
                continue;
            }
            let u = w0 * tri.t[0].x + w1 * tri.t[1].x + w2 * tri.t[2].x;
            let v = w0 * tri.t[0].y + w1 * tri.t[1].y + w2 * tri.t[2].y;
            let s = sample_rgba_premul(img, u * scale, v * scale);
            let idx = ((y - layer.y0) as u32 * layer.w + (x - layer.x0) as u32) as usize;
            layer.rgba[idx] = s;
        }
    }
}

/// Render `pyr` through `warp` into a frame of `frame_w`x`frame_h`. `max_cell_px` bounds the
/// mesh cell size in the frame (smaller = more exact for curved warps).
pub fn render_warped(pyr: &TemplatePyramid, warp: &dyn Warp, frame_w: u32, frame_h: u32, max_cell_px: f64) -> Option<WarpedLayer> {
    let tw = pyr.width() as f64;
    let th = pyr.height() as f64;
    let coarse: Vec<Pt> = crate::warp::grid_points(tw, th, 9).iter().map(|p| warp.map(p)).collect();
    let bb = BBox::of(&coarse)?;
    let extent = bb.width().max(bb.height());
    if !extent.is_finite() || extent > 1e6 {
        return None;
    }
    let n = ((extent / max_cell_px.max(1.0)).ceil() as usize).clamp(4, 256);
    let nx = n;
    let ny = n;
    let mut grid_t = Vec::with_capacity((nx + 1) * (ny + 1));
    let mut grid_f = Vec::with_capacity((nx + 1) * (ny + 1));
    for j in 0..=ny {
        for i in 0..=nx {
            let t = pt(tw * i as f64 / nx as f64, th * j as f64 / ny as f64);
            grid_f.push(warp.map(&t));
            grid_t.push(t);
        }
    }
    let fb = BBox::of(&grid_f)?;
    let x0 = (fb.x0.floor() as i64 - 1).max(0);
    let y0 = (fb.y0.floor() as i64 - 1).max(0);
    let x1 = (fb.x1.ceil() as i64 + 1).min(frame_w as i64 - 1);
    let y1 = (fb.y1.ceil() as i64 + 1).min(frame_h as i64 - 1);
    if x1 < x0 || y1 < y0 {
        return None;
    }
    let w = (x1 - x0 + 1) as u32;
    let h = (y1 - y0 + 1) as u32;
    let mut layer = WarpedLayer { x0, y0, w, h, rgba: vec![[0.0; 4]; (w * h) as usize] };
    let at = |i: usize, j: usize| j * (nx + 1) + i;
    for j in 0..ny {
        for i in 0..nx {
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            raster_tri(&MeshTri { f: [grid_f[a], grid_f[b], grid_f[c]], t: [grid_t[a], grid_t[b], grid_t[c]] }, pyr, &mut layer);
            raster_tri(&MeshTri { f: [grid_f[a], grid_f[c], grid_f[d]], t: [grid_t[a], grid_t[c], grid_t[d]] }, pyr, &mut layer);
        }
    }
    Some(layer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::warp::{Homography, Similarity};
    use image::Rgba;

    #[test]
    fn render_scaled_square_has_expected_coverage() {
        let tpl = RgbaImage::from_pixel(40, 40, Rgba([255, 0, 0, 255]));
        let pyr = TemplatePyramid::new(&tpl);
        let s = Similarity { scale: 0.5, angle: 0.0, tx: 10.0, ty: 10.0 };
        let layer = render_warped(&pyr, &Homography::from_similarity(&s), 100, 100, 4.0).unwrap();
        let m = layer.alpha_mask(0.5);
        let n = m.count_on(128);
        assert!((n as i64 - 400).abs() <= 40, "coverage {n}");
        let mut frame = RgbImage::new(100, 100);
        layer.composite_over(&mut frame, None);
        assert_eq!(frame.get_pixel(20, 20)[0], 255);
    }
}

//! GPU crop extraction for the stage-2 classifier, straight into a Burn-allocated input
//! tensor (no copies, no host round trip).
//!
//! Crop rule (as the training crops, ml/cls_data.py `crop_square` / `crop_at`): a square of
//! side 1.2 x the box's longest side, centred on the box, from the full-resolution frame,
//! edge-replicated where it leaves the frame; its side and top-left corner are rounded to
//! whole pixels (Python `round`: half to even). The square is then area-resampled to the
//! model's input side in one step (training crops went through 128 px first; see the
//! parity numbers in the tests).
//!
//! Deskew (decisions.md 3.11 / 3.14; for students trained on deskewed views, `input.deskew` in
//! `student_arch.json`): each crop's skew is measured on the GPU with the gradient-orientation
//! histogram the training used (ml/cls_common.py `crop_skew`): the square area-resampled to a
//! `side` x `side` grey crop, 3x3 Sobel / 8 with zero padding, a Gaussian window (sigma = `sigma` x
//! side), theta = atan2(sum w |g| sin 4 phi, sum w |g| cos 4 phi) / 4, or 0 where the peak strength
//! |sum w |g| e^{i4phi}| / sum w |g| is under `min_strength`. The crop is then resampled at
//! centre + R(theta) u (`crop_rot`: bilinear, edge-replicated, supersampled about once per frame
//! pixel), so it comes out level up to a multiple of 90 deg, as training's `rotate_crops` made it.
//! The angle never leaves the GPU.

use std::sync::Arc;

use anyhow::{ensure, Result};
use cubecl::prelude::*;
use cubecl::server::Handle;
use serde::Deserialize;

use brandmask_core::geom::BBox;
use brandmask_gpu::{GpuContext, GpuRgb};

use crate::burn_gpu::BurnGpu;
use crate::model::CropBatch;

/// Side of the crop square relative to the box's longest side.
pub const CROP_CONTEXT: f64 = 1.2;

/// Crop deskew settings (see the module docs); the training values are the defaults.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct Deskew {
    /// Side of the grey crop the skew is measured on.
    #[serde(default = "Deskew::default_side")]
    pub side: u32,
    /// Gaussian window sigma, as a fraction of that side.
    #[serde(default = "Deskew::default_sigma")]
    pub sigma: f32,
    /// Skews with a weaker histogram peak are taken as 0.
    #[serde(default = "Deskew::default_min_strength")]
    pub min_strength: f32,
}

impl Deskew {
    fn default_side() -> u32 {
        64
    }
    fn default_sigma() -> f32 {
        0.35
    }
    fn default_min_strength() -> f32 {
        0.15
    }
}

impl Default for Deskew {
    fn default() -> Self {
        Deskew { side: Deskew::default_side(), sigma: Deskew::default_sigma(), min_strength: Deskew::default_min_strength() }
    }
}

/// Units per cube of the skew kernel (one cube per crop).
const SKEW_UNITS: u32 = 256;

/// A square crop in frame pixels: top-left corner (may lie outside the frame) and side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropSquare {
    pub x: i32,
    pub y: i32,
    pub side: u32,
}

/// `squares` as the kernels read them: x, y, side per square.
fn squares_words(squares: &[CropSquare]) -> Vec<i32> {
    squares.iter().flat_map(|q| [q.x, q.y, q.side as i32]).collect()
}

/// The crop square of `b` (see the module docs).
pub fn crop_square(b: &BBox) -> CropSquare {
    let side = (CROP_CONTEXT * b.width().max(b.height())).max(2.0);
    let s = side.round_ties_even().max(2.0);
    let (cx, cy) = ((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0);
    CropSquare { x: (cx - s / 2.0).round_ties_even() as i32, y: (cy - s / 2.0).round_ties_even() as i32, side: s as u32 }
}

mod kernel {
    use cubecl::prelude::*;

    use brandmask_gpu::frame::kernel::byte_at;

    /// Square frame crops -> `side` x `side` planar RGB floats (one NCHW crop after another),
    /// area resampled: each output pixel is the mean of the crop pixels it covers, with
    /// fractional weights at its edges (PIL Image.BOX). Crop pixels outside the frame repeat
    /// the nearest edge pixel. Value = byte * scale. One unit per output pixel (x, y) and crop
    /// (z). `squares`: top-left x, y (frame px, may be negative) and side per crop.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn crop_area(rgb: &[u32], squares: &[i32], dst: &mut [f32], fw: u32, fh: u32, side: u32, n: u32, scale: f32) {
        let ox = ABSOLUTE_POS_X;
        let oy = ABSOLUTE_POS_Y;
        let k = ABSOLUTE_POS_Z;
        if ox >= side || oy >= side || k >= n {
            terminate!();
        }
        let sq_x = squares[(3 * k) as usize];
        let sq_y = squares[(3 * k + 1) as usize];
        let s = u32::cast_from(squares[(3 * k + 2) as usize]);
        let step = f32::cast_from(s) / f32::cast_from(side);
        let ax = f32::cast_from(ox) * step;
        let bx = f32::cast_from(ox + 1) * step;
        let ay = f32::cast_from(oy) * step;
        let by = f32::cast_from(oy + 1) * step;
        let mut r = 0.0f32;
        let mut g = 0.0f32;
        let mut b = 0.0f32;
        let y_last = u32::min(u32::cast_from(f32::ceil(by)), s);
        let x_last = u32::min(u32::cast_from(f32::ceil(bx)), s);
        for y in u32::cast_from(f32::floor(ay))..y_last {
            let wy = f32::min(by, f32::cast_from(y + 1)) - f32::max(ay, f32::cast_from(y));
            let fy = u32::cast_from(i32::clamp(sq_y + i32::cast_from(y), 0, i32::cast_from(fh) - 1));
            for x in u32::cast_from(f32::floor(ax))..x_last {
                let w = wy * (f32::min(bx, f32::cast_from(x + 1)) - f32::max(ax, f32::cast_from(x)));
                let fx = u32::cast_from(i32::clamp(sq_x + i32::cast_from(x), 0, i32::cast_from(fw) - 1));
                let o = 3 * (fy * fw + fx);
                r += w * f32::cast_from(byte_at(rgb, o));
                g += w * f32::cast_from(byte_at(rgb, o + 1));
                b += w * f32::cast_from(byte_at(rgb, o + 2));
            }
        }
        let f = scale / (step * step);
        let plane = side * side;
        let i = 3 * k * plane + oy * side + ox;
        dst[i as usize] = r * f;
        dst[(i + plane) as usize] = g * f;
        dst[(i + 2 * plane) as usize] = b * f;
    }

    /// Grey value (mean of the 3 planes) of crop `base` at (x, y); 0 outside (conv2d zero padding).
    #[cube]
    fn grey_at(crops: &[f32], base: u32, plane: u32, s: u32, x: i32, y: i32) -> f32 {
        let si = i32::cast_from(s);
        let mut v = 0.0f32;
        if x >= 0 && y >= 0 && x < si && y < si {
            let o = base + u32::cast_from(y) * s + u32::cast_from(x);
            v = (crops[o as usize] + crops[(o + plane) as usize] + crops[(o + 2 * plane) as usize]) / 3.0f32;
        }
        v
    }

    /// Skew of each crop of `crops` ([n, 3, s, s], values in 0..1) -> `angles` (radians,
    /// |theta| <= pi / 4; 0 under `min_strength`). One cube of 256 units per crop: each unit
    /// takes every 256th pixel, then a shared-memory tree sum of the three accumulators.
    #[cube(launch)]
    pub fn crop_skew(crops: &[f32], angles: &mut [f32], s: u32, sigma: f32, min_strength: f32) {
        let li = UNIT_POS;
        let k = CUBE_POS_X;
        let plane = s * s;
        let base = 3 * k * plane;
        let inv_s = 1.0f32 / f32::cast_from(s);
        let two_s2 = 2.0f32 * sigma * sigma;
        let mut zc = 0.0f32;
        let mut zs = 0.0f32;
        let mut wsum = 0.0f32;
        let mut p = li;
        while p < plane {
            let x = i32::cast_from(p % s);
            let y = i32::cast_from(p / s);
            let tl = grey_at(crops, base, plane, s, x - 1, y - 1);
            let tc = grey_at(crops, base, plane, s, x, y - 1);
            let tr = grey_at(crops, base, plane, s, x + 1, y - 1);
            let ml = grey_at(crops, base, plane, s, x - 1, y);
            let mr = grey_at(crops, base, plane, s, x + 1, y);
            let bl = grey_at(crops, base, plane, s, x - 1, y + 1);
            let bc = grey_at(crops, base, plane, s, x, y + 1);
            let br = grey_at(crops, base, plane, s, x + 1, y + 1);
            let gx = (tr - tl + 2.0f32 * (mr - ml) + br - bl) * 0.125f32;
            let gy = (bl + 2.0f32 * bc + br - tl - 2.0f32 * tc - tr) * 0.125f32;
            let m2 = gx * gx + gy * gy;
            if m2 > 0.0f32 {
                let m = f32::sqrt(m2);
                let u = (f32::cast_from(x) + 0.5f32) * inv_s - 0.5f32;
                let v = (f32::cast_from(y) + 0.5f32) * inv_s - 0.5f32;
                let w = f32::exp(-(u * u + v * v) / two_s2) * m;
                // cos / sin of 4 phi from the gradient direction by double angles (no trig per pixel)
                let c = gx / m;
                let sn = gy / m;
                let c2 = c * c - sn * sn;
                let s2 = 2.0f32 * c * sn;
                zc += w * (c2 * c2 - s2 * s2);
                zs += w * (2.0f32 * s2 * c2);
                wsum += w;
            }
            p += 256;
        }
        let mut s_c = Shared::<[f32]>::new_slice(256usize);
        let mut s_s = Shared::<[f32]>::new_slice(256usize);
        let mut s_w = Shared::<[f32]>::new_slice(256usize);
        s_c[li as usize] = zc;
        s_s[li as usize] = zs;
        s_w[li as usize] = wsum;
        sync_cube();
        let mut h = 128u32;
        while h > 0 {
            if li < h {
                s_c[li as usize] += s_c[(li + h) as usize];
                s_s[li as usize] += s_s[(li + h) as usize];
                s_w[li as usize] += s_w[(li + h) as usize];
            }
            sync_cube();
            h >>= 1;
        }
        if li == 0 {
            let strength = f32::sqrt(s_c[0] * s_c[0] + s_s[0] * s_s[0]) / f32::max(s_w[0], 1e-8f32);
            let theta = f32::atan2(s_s[0], s_c[0]) * 0.25f32;
            angles[k as usize] = if strength >= min_strength { theta } else { 0.0f32 };
        }
    }

    /// Bilinear sample (pixel-centre coordinates, edge pixels repeated) of channel `ch`.
    #[cube]
    fn bilinear(rgb: &[u32], fw: u32, fh: u32, x: f32, y: f32, ch: u32) -> f32 {
        let xm = f32::cast_from(fw - 1);
        let ym = f32::cast_from(fh - 1);
        let xc = f32::clamp(x, 0.0f32, xm);
        let yc = f32::clamp(y, 0.0f32, ym);
        let x0 = u32::cast_from(f32::floor(xc));
        let y0 = u32::cast_from(f32::floor(yc));
        let x1 = u32::min(x0 + 1, fw - 1);
        let y1 = u32::min(y0 + 1, fh - 1);
        let ax = xc - f32::cast_from(x0);
        let ay = yc - f32::cast_from(y0);
        let p00 = f32::cast_from(byte_at(rgb, 3 * (y0 * fw + x0) + ch));
        let p10 = f32::cast_from(byte_at(rgb, 3 * (y0 * fw + x1) + ch));
        let p01 = f32::cast_from(byte_at(rgb, 3 * (y1 * fw + x0) + ch));
        let p11 = f32::cast_from(byte_at(rgb, 3 * (y1 * fw + x1) + ch));
        let top = p00 + ax * (p10 - p00);
        let bot = p01 + ax * (p11 - p01);
        top + ay * (bot - top)
    }

    /// Square crops rotated by `angles` -> `side` x `side` planar RGB floats: output pixel u
    /// (relative to the square's centre) samples the frame at centre + R(theta) u, image
    /// coordinates (y down), as training's affine_grid rotation. Each output pixel averages
    /// ss x ss bilinear samples spread over its footprint (ss = ceil(square / side), 1..8: about
    /// one sample per frame pixel). Value = byte * scale.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn crop_rot(rgb: &[u32], squares: &[i32], angles: &[f32], dst: &mut [f32], fw: u32, fh: u32, side: u32, n: u32, scale: f32) {
        let ox = ABSOLUTE_POS_X;
        let oy = ABSOLUTE_POS_Y;
        let k = ABSOLUTE_POS_Z;
        if ox >= side || oy >= side || k >= n {
            terminate!();
        }
        let s = f32::cast_from(squares[(3 * k + 2) as usize]);
        let cx = f32::cast_from(squares[(3 * k) as usize]) + 0.5f32 * s;
        let cy = f32::cast_from(squares[(3 * k + 1) as usize]) + 0.5f32 * s;
        let th = angles[k as usize];
        let c = f32::cos(th);
        let sn = f32::sin(th);
        let step = s / f32::cast_from(side);
        let ss = u32::clamp(u32::cast_from(f32::ceil(step)), 1, 8);
        let inv = 1.0f32 / f32::cast_from(ss);
        let mut r = 0.0f32;
        let mut g = 0.0f32;
        let mut b = 0.0f32;
        for j in 0..ss {
            let v = (f32::cast_from(oy) + (f32::cast_from(j) + 0.5f32) * inv) * step - 0.5f32 * s;
            for i in 0..ss {
                let u = (f32::cast_from(ox) + (f32::cast_from(i) + 0.5f32) * inv) * step - 0.5f32 * s;
                // frame position, then to pixel-centre coordinates
                let px = cx + c * u - sn * v - 0.5f32;
                let py = cy + sn * u + c * v - 0.5f32;
                r += bilinear(rgb, fw, fh, px, py, 0);
                g += bilinear(rgb, fw, fh, px, py, 1);
                b += bilinear(rgb, fw, fh, px, py, 2);
            }
        }
        let f = scale * inv * inv;
        let plane = side * side;
        let i = 3 * k * plane + oy * side + ox;
        dst[i as usize] = r * f;
        dst[(i + plane) as usize] = g * f;
        dst[(i + 2 * plane) as usize] = b * f;
    }
}

/// Writes area-resampled crops of a GPU frame into Burn tensors.
pub struct GpuCropper {
    gpu: BurnGpu,
}

impl GpuCropper {
    pub fn new(gpu: &BurnGpu) -> GpuCropper {
        GpuCropper { gpu: gpu.clone() }
    }

    fn ctx(&self) -> &Arc<GpuContext> {
        &self.gpu.ctx
    }

    /// Crops of `boxes` (frame px) at `side` x `side`, values u8 / 255.
    pub fn crops(&self, frame: &GpuRgb, boxes: &[BBox], side: usize) -> Result<CropBatch> {
        let squares: Vec<CropSquare> = boxes.iter().map(crop_square).collect();
        self.crops_at(frame, &squares, side)
    }

    /// Crops of explicit squares (see [`crop_square`]).
    pub fn crops_at(&self, frame: &GpuRgb, squares: &[CropSquare], side: usize) -> Result<CropBatch> {
        let n = squares.len();
        ensure!(n > 0, "no crops");
        ensure!(n <= u16::MAX as usize, "{n} crops in one batch (max {})", u16::MAX);
        ensure!(side > 0 && squares.iter().all(|q| q.side > 0), "empty crop");
        let out = self.gpu.empty([n, 3, side, side]);
        let sq: Vec<i32> = squares.iter().flat_map(|q| [q.x, q.y, q.side as i32]).collect();
        let ctx = self.ctx();
        let squares_buf = ctx.upload(&sq);
        let (dst, len) = self.gpu.buffer(&out)?;
        let g = (side as u32).div_ceil(8);
        kernel::crop_area::launch(
            &ctx.client,
            CubeCount::Static(g, g, n as u32),
            CubeDim::new_3d(8, 8, 1),
            ctx.arg(&frame.buf, frame.words() as usize),
            ctx.arg(&squares_buf, sq.len()),
            ctx.arg(&dst, len),
            frame.w,
            frame.h,
            side as u32,
            n as u32,
            1.0 / 255.0,
        );
        Ok(CropBatch { t: out })
    }

    /// Crops of `boxes` deskewed (see the module docs) at `side` x `side`, values u8 / 255.
    pub fn crops_deskewed(&self, frame: &GpuRgb, boxes: &[BBox], side: usize, d: &Deskew) -> Result<CropBatch> {
        let squares: Vec<CropSquare> = boxes.iter().map(crop_square).collect();
        // one upload of the squares for both kernels (a buffer write splits CubeCL's submission)
        let squares_buf = self.ctx().upload(&squares_words(&squares));
        let angles = self.skew_of(frame, &squares_buf, squares.len(), d)?;
        self.crops_rotated_of(frame, &squares, &squares_buf, &angles, side)
    }

    /// Skew of each square (GPU buffer of one f32 per square, radians).
    pub fn skew(&self, frame: &GpuRgb, squares: &[CropSquare], d: &Deskew) -> Result<Handle> {
        let squares_buf = self.ctx().upload(&squares_words(squares));
        self.skew_of(frame, &squares_buf, squares.len(), d)
    }

    /// [`GpuCropper::skew`] of `n` squares already uploaded ([`squares_words`]).
    fn skew_of(&self, frame: &GpuRgb, squares_buf: &Handle, n: usize, d: &Deskew) -> Result<Handle> {
        ensure!(n > 0 && n <= u16::MAX as usize, "{n} crops");
        ensure!(d.side >= 3, "deskew side {}", d.side);
        let ctx = self.ctx();
        let s = d.side;
        let grey_len = 3 * n * (s * s) as usize;
        let grey = ctx.alloc((4 * grey_len) as u64);
        let sq_len = 3 * n;
        let g = s.div_ceil(8);
        kernel::crop_area::launch(
            &ctx.client,
            CubeCount::Static(g, g, n as u32),
            CubeDim::new_3d(8, 8, 1),
            ctx.arg(&frame.buf, frame.words() as usize),
            ctx.arg(squares_buf, sq_len),
            ctx.arg(&grey, grey_len),
            frame.w,
            frame.h,
            s,
            n as u32,
            1.0 / 255.0,
        );
        let angles = ctx.alloc((4 * n) as u64);
        kernel::crop_skew::launch(
            &ctx.client,
            CubeCount::Static(n as u32, 1, 1),
            CubeDim::new_1d(SKEW_UNITS),
            ctx.arg(&grey, grey_len),
            ctx.arg(&angles, n),
            s,
            d.sigma,
            d.min_strength,
        );
        Ok(angles)
    }

    /// Crops of `squares`, each rotated by its angle in `angles` (GPU, one f32 radian per square).
    pub fn crops_rotated(&self, frame: &GpuRgb, squares: &[CropSquare], angles: &Handle, side: usize) -> Result<CropBatch> {
        let squares_buf = self.ctx().upload(&squares_words(squares));
        self.crops_rotated_of(frame, squares, &squares_buf, angles, side)
    }

    /// [`GpuCropper::crops_rotated`] with `squares` already uploaded as `squares_buf`.
    fn crops_rotated_of(&self, frame: &GpuRgb, squares: &[CropSquare], squares_buf: &Handle, angles: &Handle, side: usize) -> Result<CropBatch> {
        let n = squares.len();
        ensure!(n > 0 && n <= u16::MAX as usize, "{n} crops");
        ensure!(side > 0 && squares.iter().all(|q| q.side > 0), "empty crop");
        let out = self.gpu.empty([n, 3, side, side]);
        let sq_len = 3 * n;
        let ctx = self.ctx();
        let (dst, len) = self.gpu.buffer(&out)?;
        let g = (side as u32).div_ceil(8);
        kernel::crop_rot::launch(
            &ctx.client,
            CubeCount::Static(g, g, n as u32),
            CubeDim::new_3d(8, 8, 1),
            ctx.arg(&frame.buf, frame.words() as usize),
            ctx.arg(squares_buf, sq_len),
            ctx.arg(angles, n),
            ctx.arg(&dst, len),
            frame.w,
            frame.h,
            side as u32,
            n as u32,
            1.0 / 255.0,
        );
        Ok(CropBatch { t: out })
    }

    /// Compiles the deskew kernels (CubeCL compiles at first launch). Blocking.
    pub fn warm_up_deskew(&self, frame: &GpuRgb) -> Result<()> {
        let b = BBox { x0: 1.0, y0: 1.0, x1: 9.0, y1: 9.0 };
        self.crops_deskewed(frame, &[b], 8, &Deskew::default())?.to_vec()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    use brandmask_gpu::GpuFrameOps;

    fn setup() -> (BurnGpu, GpuFrameOps, GpuCropper) {
        let ctx = Arc::new(GpuContext::new().expect("GPU adapter"));
        let gpu = BurnGpu::new(ctx.clone()).expect("Burn on our device");
        let cropper = GpuCropper::new(&gpu);
        (gpu, GpuFrameOps::new(ctx), cropper)
    }

    fn bbox(x0: f64, y0: f64, x1: f64, y1: f64) -> BBox {
        BBox { x0, y0, x1, y1 }
    }

    /// Value of channel `c` at (x, y) of crop `k` in an NCHW batch of side `s`.
    fn at(v: &[f32], s: usize, k: usize, c: usize, x: usize, y: usize) -> f32 {
        v[((k * 3 + c) * s + y) * s + x]
    }

    #[test]
    fn crop_square_follows_the_training_rule() {
        // 100 x 50 box at (10, 20): side 120, centre (60, 45) -> corner (0, -15).
        assert_eq!(crop_square(&bbox(10.0, 20.0, 110.0, 70.0)), CropSquare { x: 0, y: -15, side: 120 });
        // Python round() is half to even: corner -0.5 -> 0, 0.5 -> 0, 1.5 -> 2.
        assert_eq!(crop_square(&bbox(0.0, 0.0, 5.0, 1.0)).side, 6);
        assert_eq!(crop_square(&bbox(0.0, 0.0, 1.0, 1.0)), CropSquare { x: 0, y: 0, side: 2 });
        assert_eq!(crop_square(&bbox(1.0, 1.0, 2.0, 2.0)), CropSquare { x: 0, y: 0, side: 2 });
        assert_eq!(crop_square(&bbox(2.0, 2.0, 3.0, 3.0)), CropSquare { x: 2, y: 2, side: 2 });
        // Degenerate box: side clamps to 2.
        assert_eq!(crop_square(&bbox(5.0, 5.0, 5.0, 5.0)).side, 2);
    }

    #[test]
    fn constant_frame_gives_constant_crops_everywhere_including_borders() {
        let (_gpu, ops, cropper) = setup();
        let img = RgbImage::from_pixel(64, 40, Rgb([200, 100, 7]));
        let frame = ops.upload_rgb(&img);
        // Inside, over the left/top edges, larger than the whole frame, tiny (upsampled).
        let boxes = [bbox(10.0, 10.0, 30.0, 25.0), bbox(-20.0, -5.0, 15.0, 20.0), bbox(-50.0, -50.0, 120.0, 90.0), bbox(60.0, 37.0, 63.0, 39.0)];
        let v = cropper.crops(&frame, &boxes, 48).unwrap().to_vec().unwrap();
        assert_eq!(v.len(), 4 * 3 * 48 * 48);
        for (i, x) in v.iter().enumerate() {
            let want = [200.0, 100.0, 7.0][(i / (48 * 48)) % 3] / 255.0;
            assert!((x - want).abs() < 1e-5, "value {i}: {x} vs {want}");
        }
    }

    #[test]
    fn integer_downscale_averages_blocks_and_edges_replicate() {
        let (_gpu, ops, cropper) = setup();
        // Column 0 red, the rest blue; 96 px crop with its left half off the frame, side 48:
        // each output pixel averages 2x2 crop pixels.
        let img = RgbImage::from_fn(200, 120, |x, _| if x == 0 { Rgb([255, 0, 0]) } else { Rgb([0, 0, 255]) });
        let frame = ops.upload_rgb(&img);
        let sq = CropSquare { x: -48, y: 10, side: 96 };
        let v = cropper.crops_at(&frame, &[sq], 48).unwrap().to_vec().unwrap();
        for ox in 0..48 {
            // Crop columns 2 ox, 2 ox + 1 -> frame columns max(0, 2 ox - 48 (+1)).
            let red = [2 * ox, 2 * ox + 1].iter().filter(|&&cx| cx <= 48).count() as f32 / 2.0;
            for oy in [0, 23, 47] {
                assert!((at(&v, 48, 0, 0, ox, oy) - red).abs() < 1e-6, "red at {ox}");
                assert!((at(&v, 48, 0, 2, ox, oy) - (1.0 - red)).abs() < 1e-6, "blue at {ox}");
                assert_eq!(at(&v, 48, 0, 1, ox, oy), 0.0);
            }
        }
    }

    #[test]
    fn fractional_downscale_uses_box_weights() {
        let (_gpu, ops, cropper) = setup();
        // Pixel value 3 x (column) in all channels; a 72 px crop to 48: output pixel ox covers
        // crop columns [1.5 ox, 1.5 ox + 1.5).
        let img = RgbImage::from_fn(100, 80, |x, _| {
            let v = (3 * x) as u8;
            Rgb([v, v, v])
        });
        let frame = ops.upload_rgb(&img);
        let sq = CropSquare { x: 5, y: 3, side: 72 };
        let v = cropper.crops_at(&frame, &[sq], 48).unwrap().to_vec().unwrap();
        for ox in 0..48 {
            let (a, b) = (1.5 * ox as f64, 1.5 * (ox + 1) as f64);
            let mut acc = 0.0;
            for cx in a.floor() as i32..b.ceil() as i32 {
                let w = b.min(cx as f64 + 1.0) - a.max(cx as f64);
                acc += w * 3.0 * (5 + cx) as f64;
            }
            let want = (acc / 1.5 / 255.0) as f32;
            for c in 0..3 {
                assert!((at(&v, 48, 0, c, ox, 17) - want).abs() < 1e-5, "ox {ox}: {} vs {want}", at(&v, 48, 0, c, ox, 17));
            }
        }
    }

    #[test]
    fn crops_preserve_the_mean_of_their_square_and_batch_in_order() {
        let (_gpu, ops, cropper) = setup();
        let img = RgbImage::from_fn(300, 200, |x, y| {
            let h = x.wrapping_mul(2654435761) ^ y.wrapping_mul(40503);
            Rgb([(h >> 7) as u8, (h >> 15) as u8, (x + y) as u8])
        });
        let frame = ops.upload_rgb(&img);
        // Inside the frame, sides not multiples of 48 (area resampling preserves the mean).
        let squares = [CropSquare { x: 3, y: 7, side: 131 }, CropSquare { x: 150, y: 20, side: 49 }, CropSquare { x: 100, y: 100, side: 97 }];
        let v = cropper.crops_at(&frame, &squares, 48).unwrap().to_vec().unwrap();
        for (k, q) in squares.iter().enumerate() {
            for c in 0..3 {
                let mut sum = 0.0f64;
                for y in q.y..q.y + q.side as i32 {
                    for x in q.x..q.x + q.side as i32 {
                        sum += img.get_pixel(x as u32, y as u32)[c] as f64;
                    }
                }
                let want = sum / (q.side as f64 * q.side as f64) / 255.0;
                let got: f64 = (0..48 * 48).map(|i| at(&v, 48, k, c, i % 48, i / 48) as f64).sum::<f64>() / (48.0 * 48.0);
                assert!((got - want).abs() < 1e-4, "crop {k} channel {c}: mean {got} vs {want}");
            }
        }
    }

    /// An image whose content is `f` rotated by `deg` (image coordinates, y down) about the centre:
    /// pixel p shows f(R(-deg) (p - c)).
    fn rotated(w: u32, h: u32, deg: f64, f: impl Fn(f64, f64) -> u8) -> RgbImage {
        let (s, c) = (-deg.to_radians()).sin_cos();
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        RgbImage::from_fn(w, h, |x, y| {
            let (px, py) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
            let v = f(c * px - s * py, s * px + c * py);
            Rgb([v, v, v])
        })
    }

    fn wrap90(d: f64) -> f64 {
        (d + 45.0).rem_euclid(90.0) - 45.0
    }

    #[test]
    fn skew_measures_the_rotation_of_rotated_content() {
        let (_gpu, ops, cropper) = setup();
        let d = Deskew::default();
        let checker = |u: f64, v: f64| if ((u / 10.0).floor() + (v / 10.0).floor()).rem_euclid(2.0) == 0.0 { 220 } else { 40 };
        for deg in [0.0, 12.0, -20.0, 33.0, 80.0] {
            let frame = ops.upload_rgb(&rotated(240, 240, deg, checker));
            let sq = [crop_square(&bbox(70.0, 70.0, 170.0, 170.0))];
            let h = cropper.skew(&frame, &sq, &d).unwrap();
            let theta = cropper.ctx().read::<f32>(&h, 1).unwrap()[0] as f64;
            let err = wrap90(theta.to_degrees() - deg);
            assert!(err.abs() < 1.5, "content at {deg} deg: skew {:.2} deg (off by {err:.2})", theta.to_degrees());
        }
        // a flat crop has no orientation: 0
        let flat = ops.upload_rgb(&RgbImage::from_pixel(64, 64, Rgb([90, 90, 90])));
        let h = cropper.skew(&flat, &[CropSquare { x: 8, y: 8, side: 40 }], &d).unwrap();
        assert_eq!(cropper.ctx().read::<f32>(&h, 1).unwrap()[0], 0.0);
    }

    #[test]
    fn deskewed_crops_of_rotated_content_match_the_upright_crop() {
        let (gpu, ops, cropper) = setup();
        // bars of unequal widths plus a vertical bar on the left: no rotational symmetry
        let logo = |u: f64, v: f64| {
            let bars = (-30.0..30.0).contains(&u) && ((-20.0..-12.0).contains(&v) || (-4.0..2.0).contains(&v) || (8.0..18.0).contains(&v));
            let post = (-40.0..-33.0).contains(&u) && (-22.0..20.0).contains(&v);
            if bars || post { 230 } else { 25 }
        };
        let b = bbox(70.0, 75.0, 170.0, 165.0);
        let d = Deskew::default();
        let side = 48;
        let zero = gpu.ctx.upload(&[0.0f32]);
        let up = cropper.crops_rotated(&ops.upload_rgb(&rotated(240, 240, 0.0, logo)), &[crop_square(&b)], &zero, side).unwrap().to_vec().unwrap();
        let tilted = ops.upload_rgb(&rotated(240, 240, 25.0, logo));
        let deskewed = cropper.crops_deskewed(&tilted, &[b], side, &d).unwrap().to_vec().unwrap();
        let plain = cropper.crops(&tilted, &[b], side).unwrap().to_vec().unwrap();
        let mad = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
        let (m_desk, m_plain) = (mad(&deskewed, &up), mad(&plain, &up));
        assert!(m_desk < 0.05, "deskewed crop differs from the upright one by {m_desk:.3}");
        assert!(m_plain > 3.0 * m_desk, "without deskew {m_plain:.3}, with {m_desk:.3}");
    }

    #[test]
    fn rotated_crops_at_zero_angle_match_area_crops() {
        let (gpu, ops, cropper) = setup();
        let img = RgbImage::from_fn(160, 120, |x, y| {
            let v = |a: f64| (128.0 + 90.0 * a.sin()).round() as u8;
            Rgb([v(x as f64 * 0.07 + y as f64 * 0.02), v(y as f64 * 0.09), v((x + y) as f64 * 0.05)])
        });
        let frame = ops.upload_rgb(&img);
        let squares = [CropSquare { x: 10, y: 12, side: 96 }, CropSquare { x: -6, y: 70, side: 60 }, CropSquare { x: 120, y: 20, side: 30 }];
        let zero = gpu.ctx.upload(&[0.0f32; 3]);
        let rot = cropper.crops_rotated(&frame, &squares, &zero, 48).unwrap().to_vec().unwrap();
        let area = cropper.crops_at(&frame, &squares, 48).unwrap().to_vec().unwrap();
        let worst = rot.iter().zip(&area).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 0.03, "rotated crop at 0 deg vs area crop: max difference {worst:.4}");
    }
}

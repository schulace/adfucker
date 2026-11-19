//! GPU crop extraction for the stage-2 classifier, straight into a Burn-allocated input
//! tensor (no copies, no host round trip).
//!
//! Crop rule (as the training crops, ml/cls_data.py `crop_square` / `crop_at`): a square of
//! side 1.2 x the box's longest side, centred on the box, from the full-resolution frame,
//! edge-replicated where it leaves the frame; its side and top-left corner are rounded to
//! whole pixels (Python `round`: half to even). The square is then area-resampled to the
//! model's input side in one step (training crops went through 128 px first; see the
//! parity numbers in the tests).

use std::sync::Arc;

use anyhow::{ensure, Result};
use cubecl::prelude::*;

use brandmask_core::geom::BBox;
use brandmask_gpu::{GpuContext, GpuRgb};

use crate::burn_gpu::BurnGpu;
use crate::model::CropBatch;

/// Side of the crop square relative to the box's longest side.
pub const CROP_CONTEXT: f64 = 1.2;

/// A square crop in frame pixels: top-left corner (may lie outside the frame) and side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropSquare {
    pub x: i32,
    pub y: i32,
    pub side: u32,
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
}

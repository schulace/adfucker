//! Motion of boxes between consecutive frames by block matching on the GPU
//! (shaders/block_match.wgsl): for each box, the shift within ±radius pixels that minimises the
//! mean absolute difference between the box in the previous frame and the shifted box in the
//! current one. Run on small gray frames (e.g. a quarter of 2560x1440), this is the per-object
//! "optical flow" run2 needs to carry a mask over frames where the segmenter misses a logo.

use std::sync::Arc;

use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};

use crate::context::GpuContext;
use crate::frame::GpuGray;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    radius: u32,
    grid: u32,
}

/// Best shift of one box: `dx`, `dy` in the matched frames' pixels; `mad` the mean absolute
/// difference (0..255) at that shift, `mad_zero` at no shift.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoxMotion {
    pub dx: i32,
    pub dy: i32,
    pub mad: f32,
    pub mad_zero: f32,
}

pub struct GpuBlockMatcher {
    ctx: Arc<GpuContext>,
    pipe: wgpu::ComputePipeline,
}

/// Samples per box side.
const GRID: u32 = 24;

impl GpuBlockMatcher {
    pub fn new(ctx: Arc<GpuContext>) -> GpuBlockMatcher {
        GpuBlockMatcher { pipe: ctx.pipeline("block-match", include_str!("shaders/block_match.wgsl")), ctx }
    }

    /// Motion of each `boxes` entry ([x0, y0, x1, y1), pixels of `prev`) from `prev` to `cur`.
    /// Shifts with fewer than half of the samples inside the frame are not considered.
    pub fn match_boxes(&self, prev: &GpuGray, cur: &GpuGray, boxes: &[[u32; 4]], radius: u32) -> Result<Vec<BoxMotion>> {
        ensure!(prev.w == cur.w && prev.h == cur.h, "block matching needs frames of one size ({}x{} vs {}x{})", prev.w, prev.h, cur.w, cur.h);
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        let side = 2 * radius + 1;
        let shifts = (side * side) as usize;
        let clamped: Vec<[u32; 4]> = boxes.iter().map(|b| [b[0].min(prev.w - 1), b[1].min(prev.h - 1), b[2].clamp(b[0] + 1, prev.w), b[3].clamp(b[1] + 1, prev.h)]).collect();
        let p = self.ctx.uniform("block-match-params", &Params { w: prev.w, h: prev.h, radius, grid: GRID });
        let bx = self.ctx.storage_init("block-match-boxes", &clamped);
        let out = self.ctx.storage_rw("block-match-out", (boxes.len() * shifts * 8) as u64);
        let bg = self.ctx.bind_group(&self.pipe, &[&p, &prev.buf, &cur.buf, &bx, &out]);
        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("block-match") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("block-match"), timestamp_writes: None });
            pass.set_pipeline(&self.pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(side * side, boxes.len() as u32, 1);
        }
        self.ctx.queue.submit([enc.finish()]);
        let sums: Vec<[f32; 2]> = self.ctx.read_back(&out, boxes.len() * shifts)?;
        let full = (GRID * GRID) as f32;
        Ok(sums
            .chunks(shifts)
            .map(|s| {
                let zero = s[(radius * side + radius) as usize];
                let mad_zero = zero[0] / zero[1].max(1.0);
                let mut best = BoxMotion { dx: 0, dy: 0, mad: mad_zero, mad_zero };
                for (k, v) in s.iter().enumerate() {
                    if v[1] < full * 0.5 {
                        continue;
                    }
                    let mad = v[0] / v[1];
                    // ties: the smaller shift wins
                    let (dx, dy) = ((k as u32 % side) as i32 - radius as i32, (k as u32 / side) as i32 - radius as i32);
                    if mad < best.mad - 1e-3 || (mad <= best.mad + 1e-3 && dx * dx + dy * dy < best.dx * best.dx + best.dy * best.dy) {
                        best = BoxMotion { dx, dy, mad, mad_zero };
                    }
                }
                best
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::GpuFrameOps;
    use image::{GrayImage, Luma};

    /// Smooth random texture (sums of a few sines with hashed phases).
    fn texture(w: u32, h: u32, ox: i32, oy: i32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            let (x, y) = ((x as i32 - ox) as f32, (y as i32 - oy) as f32);
            let v = 128.0 + 40.0 * (x * 0.21 + 1.3).sin() * (y * 0.17 + 0.4).cos() + 35.0 * (x * 0.07 - y * 0.11 + 2.1).sin() + 25.0 * ((x + 2.0 * y) * 0.31).sin();
            Luma([v.clamp(0.0, 255.0) as u8])
        })
    }

    #[test]
    fn finds_the_shift_of_a_moved_texture_and_reports_a_mismatch() {
        let ctx = Arc::new(GpuContext::new().unwrap());
        let ops = GpuFrameOps::new(ctx.clone());
        let m = GpuBlockMatcher::new(ctx);
        let (w, h) = (160, 90);
        let prev = ops.upload_gray(&texture(w, h, 0, 0));
        let cur = ops.upload_gray(&texture(w, h, 5, -3));
        let r = m.match_boxes(&prev, &cur, &[[40, 30, 90, 70], [100, 20, 150, 60]], 8).unwrap();
        for b in &r {
            assert_eq!((b.dx, b.dy), (5, -3), "{b:?}");
            assert!(b.mad < 1.0 && b.mad_zero > 10.0, "{b:?}");
        }
        // Unrelated content: the best match stays poor.
        let other = ops.upload_gray(&GrayImage::from_fn(w, h, |x, y| Luma([((x * 37 + y * 91) % 255) as u8])));
        let r = m.match_boxes(&prev, &other, &[[40, 30, 90, 70]], 8).unwrap();
        assert!(r[0].mad > 15.0, "{:?}", r[0]);
    }
}

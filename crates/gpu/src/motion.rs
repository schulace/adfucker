//! Motion of boxes between consecutive frames by block matching on the GPU
//! ([`kernel::block_match`]): for each box, the shift within ±radius pixels that minimises the
//! mean absolute difference between the box in the previous frame and the shifted box in the
//! current one. Run on small gray frames (e.g. a quarter of 2560x1440), this is the per-object
//! "optical flow" run2 needs to carry a mask over frames where the segmenter misses a logo.

use std::sync::Arc;

use anyhow::{ensure, Result};
use cubecl::prelude::*;

use crate::context::GpuContext;
use crate::frame::GpuGray;

/// Units per cube of [`kernel::block_match`] (the reduction below assumes 64).
const UNITS: u32 = 64;

mod kernel {
    use cubecl::prelude::*;

    use crate::frame::kernel::byte_at;

    /// One cube per (shift, box): the sum of |prev(p) - cur(p + shift)| over a grid x grid
    /// sample of the box's pixels in `prev`, and the number of samples whose shifted position
    /// is inside the frame. Shifts cover [-radius, radius]^2, index = (dy + r) (2r + 1) + dx + r.
    /// `boxes`: x0, y0, x1, y1 (exclusive) per box; `out`: (sum, samples) per (box, shift).
    #[cube(launch)]
    pub fn block_match(prev: &[u32], cur: &[u32], boxes: &[u32], out: &mut [f32], w: u32, h: u32, radius: u32, grid: u32) {
        let li = UNIT_POS;
        let side = 2 * radius + 1;
        let shift = CUBE_POS_X;
        let b = CUBE_POS_Y;
        let dx = i32::cast_from(shift % side) - i32::cast_from(radius);
        let dy = i32::cast_from(shift / side) - i32::cast_from(radius);
        let bx0 = boxes[(4 * b) as usize];
        let by0 = boxes[(4 * b + 1) as usize];
        let bw = u32::max(boxes[(4 * b + 2) as usize] - bx0, 1);
        let bh = u32::max(boxes[(4 * b + 3) as usize] - by0, 1);
        let mut sum = 0.0f32;
        let mut n = 0.0f32;
        let mut k = li;
        while k < grid * grid {
            let sx = u32::min(bx0 + (k % grid) * bw / grid, w - 1);
            let sy = u32::min(by0 + (k / grid) * bh / grid, h - 1);
            let tx = i32::cast_from(sx) + dx;
            let ty = i32::cast_from(sy) + dy;
            if tx >= 0 && ty >= 0 && tx < i32::cast_from(w) && ty < i32::cast_from(h) {
                let a = f32::cast_from(byte_at(prev, sy * w + sx));
                let c = f32::cast_from(byte_at(cur, u32::cast_from(ty) * w + u32::cast_from(tx)));
                sum += f32::abs(a - c);
                n += 1.0;
            }
            k += 64;
        }
        let mut s_sum = Shared::<[f32]>::new_slice(64usize);
        let mut s_n = Shared::<[f32]>::new_slice(64usize);
        s_sum[li as usize] = sum;
        s_n[li as usize] = n;
        sync_cube();
        let mut s = 32u32;
        while s > 0 {
            if li < s {
                s_sum[li as usize] += s_sum[(li + s) as usize];
                s_n[li as usize] += s_n[(li + s) as usize];
            }
            sync_cube();
            s >>= 1;
        }
        if li == 0 {
            let o = 2 * (b * side * side + shift);
            out[o as usize] = s_sum[0];
            out[(o + 1) as usize] = s_n[0];
        }
    }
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
}

/// Samples per box side.
const GRID: u32 = 24;

impl GpuBlockMatcher {
    pub fn new(ctx: Arc<GpuContext>) -> GpuBlockMatcher {
        GpuBlockMatcher { ctx }
    }

    /// Compiles the block-matching kernel. Blocking.
    #[cfg(not(target_family = "wasm"))]
    pub fn warm_up(&self) -> Result<()> {
        let g = GpuGray { w: 32, h: 32, buf: self.ctx.upload_bytes(&[0u8; 32 * 32]) };
        self.match_boxes(&g, &g, &[[4, 4, 20, 20]], 2)?;
        Ok(())
    }

    /// Motion of each `boxes` entry ([x0, y0, x1, y1), pixels of `prev`) from `prev` to `cur`.
    /// Shifts with fewer than half of the samples inside the frame are not considered.
    #[cfg(not(target_family = "wasm"))]
    pub fn match_boxes(&self, prev: &GpuGray, cur: &GpuGray, boxes: &[[u32; 4]], radius: u32) -> Result<Vec<BoxMotion>> {
        crate::block_on(self.match_boxes_async(prev, cur, boxes, radius))
    }

    /// [`GpuBlockMatcher::match_boxes`] without blocking the thread (the one implementation).
    pub async fn match_boxes_async(&self, prev: &GpuGray, cur: &GpuGray, boxes: &[[u32; 4]], radius: u32) -> Result<Vec<BoxMotion>> {
        ensure!(prev.w == cur.w && prev.h == cur.h, "block matching needs frames of one size ({}x{} vs {}x{})", prev.w, prev.h, cur.w, cur.h);
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        let side = 2 * radius + 1;
        let shifts = (side * side) as usize;
        let clamped: Vec<[u32; 4]> = boxes.iter().map(|b| [b[0].min(prev.w - 1), b[1].min(prev.h - 1), b[2].clamp(b[0] + 1, prev.w), b[3].clamp(b[1] + 1, prev.h)]).collect();
        let flat: Vec<u32> = clamped.iter().flatten().copied().collect();
        let bx = self.ctx.upload(&flat);
        let n_out = boxes.len() * shifts * 2;
        let out = self.ctx.alloc(n_out as u64 * 4);
        let c = &self.ctx;
        kernel::block_match::launch(
            &c.client,
            CubeCount::Static(side * side, boxes.len() as u32, 1),
            CubeDim::new_1d(UNITS),
            c.arg(&prev.buf, prev.words() as usize),
            c.arg(&cur.buf, cur.words() as usize),
            c.arg(&bx, flat.len()),
            c.arg(&out, n_out),
            prev.w,
            prev.h,
            radius,
            GRID,
        );
        let raw: Vec<f32> = c.read_async(&out, n_out).await?;
        let sums: Vec<[f32; 2]> = raw.chunks_exact(2).map(|v| [v[0], v[1]]).collect();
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

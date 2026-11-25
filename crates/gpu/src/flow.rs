//! Sparse optical flow on the GPU: pyramidal Lucas-Kanade (Bouguet's formulation) for a list of
//! points, for tracking a masked region between frames by the motion of points inside it or on
//! its boundary (fit a motion model to the flows on the host, then warp the mask).
//!
//! - [`GpuFlow::pyramid`]: a gray frame -> an f32 image pyramid in one buffer (level 0 the
//!   frame, each next level 5x5-binomial-blurred and halved, [`kernel::pyr_down`]). Built once
//!   per frame and reused as `prev` for the next one.
//! - [`GpuFlow::track`]: the displacement of each point from `prev` to `cur`
//!   ([`kernel::lk_track`]). One cube of 64 units per point; the window's pixels are spread over
//!   the units (up to 4 each, so windows up to 15x15) and the 2x2 normal equations are reduced
//!   in shared memory. Coarse to fine over the levels, a few Gauss-Newton iterations per level.
//!   Each window also fits a gain and offset (J = alpha (I - mean I) + mean J, alpha from the
//!   windows' spreads), so brightness and contrast changes between the frames do not bias the
//!   flow.
//!
//! Per point the result has the flow, the final mean absolute residual (gray levels) and the
//! smallest eigenvalue of the structure tensor (texture: near 0 on flat areas and along
//! straight edges, where the flow is unreliable).

use std::sync::Arc;

use anyhow::{ensure, Result};
use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::context::GpuContext;
use crate::frame::GpuGray;

/// Units per cube of [`kernel::lk_track`] (the reductions assume 64).
const UNITS: u32 = 64;
/// Window pixels per unit, so windows of at most `UNITS * SLOTS` pixels (radius <= 7).
const SLOTS: u32 = 4;
/// Floats per point in [`kernel::lk_track`]'s output.
const OUT: usize = 5;
/// Most cubes per grid dimension (wgpu's default limit).
const MAX_DIM: u32 = 65535;

pub mod kernel {
    use cubecl::prelude::*;

    use crate::frame::kernel::byte_at;

    use super::{SLOTS, UNITS};

    /// Unpacks a packed u8 gray image into level 0 of the pyramid. One unit per pixel.
    #[cube(launch)]
    pub fn gray_to_f32(gray: &[u32], pyr: &mut [f32], n: u32) {
        let i = ABSOLUTE_POS as u32;
        if i >= n {
            terminate!();
        }
        pyr[i as usize] = f32::cast_from(byte_at(gray, i));
    }

    /// Next pyramid level: `dw` x `dh` at `dst` from the `sw` x `sh` level at `src` of the same
    /// buffer, 5x5 binomial (1 4 6 4 1)^2 / 256 at (2x, 2y), clamped at the borders. One unit
    /// per output pixel.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn pyr_down(pyr: &mut [f32], src: u32, sw: u32, sh: u32, dst: u32, dw: u32, dh: u32) {
        let i = ABSOLUTE_POS as u32;
        if i >= dw * dh {
            terminate!();
        }
        let x = i32::cast_from(2 * (i % dw));
        let y = i32::cast_from(2 * (i / dw));
        let mut acc = 0.0f32;
        for j in 0..5i32 {
            let wy = binomial(j);
            let yy = u32::cast_from(i32::clamp(y + j - 2, 0, i32::cast_from(sh) - 1));
            let mut row = 0.0f32;
            for k in 0..5i32 {
                let xx = u32::cast_from(i32::clamp(x + k - 2, 0, i32::cast_from(sw) - 1));
                row += binomial(k) * pyr[(src + yy * sw + xx) as usize];
            }
            acc += wy * row;
        }
        pyr[(dst + i) as usize] = acc / 256.0;
    }

    #[cube]
    fn binomial(k: i32) -> f32 {
        let d = i32::abs(k - 2);
        let mut w = 6.0f32;
        if d == 1 {
            w = 4.0;
        } else if d == 2 {
            w = 1.0;
        }
        w
    }

    /// Bilinear sample of the `w` x `h` level at `off`, coordinates clamped to the image.
    #[cube]
    fn bil(img: &[f32], off: u32, w: u32, h: u32, x: f32, y: f32) -> f32 {
        let cx = f32::clamp(x, 0.0, f32::cast_from(w - 1));
        let cy = f32::clamp(y, 0.0, f32::cast_from(h - 1));
        let x0 = u32::cast_from(f32::floor(cx));
        let y0 = u32::cast_from(f32::floor(cy));
        let x1 = u32::min(x0 + 1, w - 1);
        let y1 = u32::min(y0 + 1, h - 1);
        let fx = cx - f32::cast_from(x0);
        let fy = cy - f32::cast_from(y0);
        let a = img[(off + y0 * w + x0) as usize];
        let b = img[(off + y0 * w + x1) as usize];
        let c = img[(off + y1 * w + x0) as usize];
        let d = img[(off + y1 * w + x1) as usize];
        (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy
    }

    /// Sums `a`, `b`, `c`, `d` over the cube's units (64); every unit gets the totals in
    /// `red[0]`, `red[64]`, `red[128]`, `red[192]` until the next call.
    #[cube]
    fn reduce4(red: &mut Shared<[f32]>, li: u32, a: f32, b: f32, c: f32, d: f32) {
        sync_cube();
        red[li as usize] = a;
        red[(li + 64) as usize] = b;
        red[(li + 128) as usize] = c;
        red[(li + 192) as usize] = d;
        sync_cube();
        let mut s = 32u32;
        while s > 0 {
            if li < s {
                red[li as usize] += red[(li + s) as usize];
                red[(li + 64) as usize] += red[(li + 64 + s) as usize];
                red[(li + 128) as usize] += red[(li + 128 + s) as usize];
                red[(li + 192) as usize] += red[(li + 192 + s) as usize];
            }
            sync_cube();
            s >>= 1;
        }
    }

    /// Pyramidal Lucas-Kanade, one cube (64 units) per point.
    ///
    /// `dims`: (w, h, offset) per level of both pyramids. `pts`: x, y (level-0 pixels of
    /// `prev`) and an initial guess gx, gy of the displacement per point. `out`: dx, dy, mean
    /// |residual| at the end, smallest structure-tensor eigenvalue (per window pixel, level
    /// 0), status (1 tracked, 0 lost: flat window or left the frame) per point.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn lk_track(prev: &[f32], cur: &[f32], dims: &[u32], pts: &[f32], out: &mut [f32], n: u32, levels: u32, radius: u32, iters: u32, eps: f32) {
        let li = UNIT_POS;
        let p = CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X;
        if p >= n {
            terminate!();
        }
        let mut red = Shared::<[f32]>::new_slice(256usize);
        let side = 2 * radius + 1;
        let wn = side * side;
        let x0 = pts[(4 * p) as usize];
        let y0 = pts[(4 * p + 1) as usize];
        let top = f32::cast_from(1u32 << (levels - 1));
        let mut gx = pts[(4 * p + 2) as usize] / top;
        let mut gy = pts[(4 * p + 3) as usize] / top;
        let mut status = 1.0f32;
        let mut err = 0.0f32;
        let mut min_eig = 0.0f32;
        let mut alpha = 1.0f32;
        let mut mu_j = 0.0f32;
        let mut ival = Array::<f32>::new(4usize);
        let mut ixv = Array::<f32>::new(4usize);
        let mut iyv = Array::<f32>::new(4usize);
        let mut qxv = Array::<f32>::new(4usize);
        let mut qyv = Array::<f32>::new(4usize);
        let mut lv = levels;
        while lv > 0 {
            lv -= 1;
            let w = dims[(3 * lv) as usize];
            let h = dims[(3 * lv + 1) as usize];
            let off = dims[(3 * lv + 2) as usize];
            let sc = 1.0 / f32::cast_from(1u32 << lv);
            let ux = x0 * sc;
            let uy = y0 * sc;
            // The template window in `prev`: values and central-difference gradients.
            let mut a11 = 0.0f32;
            let mut a12 = 0.0f32;
            let mut a22 = 0.0f32;
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            let mut si = 0.0f32;
            let mut sii = 0.0f32;
            let mut six = 0.0f32;
            let mut siy = 0.0f32;
            #[unroll]
            for s in 0..SLOTS {
                let k = li + s * UNITS;
                let mut iv = 0.0f32;
                let mut ix = 0.0f32;
                let mut iy = 0.0f32;
                let mut qx = 0.0f32;
                let mut qy = 0.0f32;
                if k < wn {
                    qx = ux + f32::cast_from(k % side) - f32::cast_from(radius);
                    qy = uy + f32::cast_from(k / side) - f32::cast_from(radius);
                    iv = bil(prev, off, w, h, qx, qy);
                    ix = 0.5 * (bil(prev, off, w, h, qx + 1.0, qy) - bil(prev, off, w, h, qx - 1.0, qy));
                    iy = 0.5 * (bil(prev, off, w, h, qx, qy + 1.0) - bil(prev, off, w, h, qx, qy - 1.0));
                }
                ival[s as usize] = iv;
                ixv[s as usize] = ix;
                iyv[s as usize] = iy;
                qxv[s as usize] = qx;
                qyv[s as usize] = qy;
                a11 += ix * ix;
                a12 += ix * iy;
                a22 += iy * iy;
                sx += ix;
                sy += iy;
                si += iv;
                sii += iv * iv;
                six += iv * ix;
                siy += iv * iy;
            }
            let fw = f32::cast_from(wn);
            reduce4(&mut red, li, a11, a12, a22, sx);
            let s11 = red[0];
            let s12 = red[64];
            let s22 = red[128];
            let mx = red[192] / fw;
            reduce4(&mut red, li, sy, si, sii, six);
            let my = red[0] / fw;
            let mu_i = red[64] / fw;
            let var_i = f32::max(red[128] / fw - mu_i * mu_i, 0.0);
            let px = red[192] - fw * mx * mu_i;
            reduce4(&mut red, li, siy, 0.0, 0.0, 0.0);
            let py = red[0] - fw * my * mu_i;
            // Photometric model J(x + v) = alpha (I(x) - mean I) + mean J per window: alpha
            // (contrast) from the windows' spreads, the offset eliminated by centring, so the
            // normal equations use centred gradients and b = (alpha P - Q) / alpha with
            // P = sum (grad - mean grad) I, Q = sum (grad - mean grad) J.
            let g11 = s11 - fw * mx * mx;
            let g12 = s12 - fw * mx * my;
            let g22 = s22 - fw * my * my;
            let det = g11 * g22 - g12 * g12;
            let tr = g11 + g22;
            let eig = 0.5 * (tr - f32::sqrt(f32::max((g11 - g22) * (g11 - g22) + 4.0 * g12 * g12, 0.0)));
            if lv == 0 {
                min_eig = eig / fw;
            }
            let mut vx = 0.0f32;
            let mut vy = 0.0f32;
            // Every unit of the cube runs every barrier: the loop always runs `iters` times and
            // the window test / convergence only gate the updates (same results as stopping:
            // a converged or flat window changes nothing further). WebGPU (Tint) rejects
            // barriers under a branch on shared-memory values (WGSL uniformity analysis).
            let good = det > 1e-6 * tr * tr + 1e-9;
            let mut live = good;
            {
                let mut it = 0u32;
                while it < iters {
                    let mut sjx = 0.0f32;
                    let mut sjy = 0.0f32;
                    let mut sj = 0.0f32;
                    let mut sjj = 0.0f32;
                    #[unroll]
                    for s in 0..SLOTS {
                        let k = li + s * UNITS;
                        if k < wn {
                            let j = bil(cur, off, w, h, qxv[s as usize] + gx + vx, qyv[s as usize] + gy + vy);
                            sjx += j * ixv[s as usize];
                            sjy += j * iyv[s as usize];
                            sj += j;
                            sjj += j * j;
                        }
                    }
                    reduce4(&mut red, li, sjx, sjy, sj, sjj);
                    if live {
                        mu_j = red[128] / fw;
                        let var_j = f32::max(red[192] / fw - mu_j * mu_j, 0.0);
                        alpha = 1.0;
                        if var_i > 1e-3 {
                            alpha = f32::clamp(f32::sqrt(var_j / var_i), 0.25, 4.0);
                        }
                        let c1 = (alpha * px - (red[0] - mx * red[128])) / alpha;
                        let c2 = (alpha * py - (red[64] - my * red[128])) / alpha;
                        let ex = (g22 * c1 - g12 * c2) / det;
                        let ey = (g11 * c2 - g12 * c1) / det;
                        vx += ex;
                        vy += ey;
                        if ex * ex + ey * ey < eps * eps {
                            live = false;
                        }
                    }
                    it += 1;
                }
                if lv == 0 {
                    // Final mean |residual| under the photometric model.
                    let mut sa = 0.0f32;
                    #[unroll]
                    for s in 0..SLOTS {
                        let k = li + s * UNITS;
                        if k < wn {
                            let j = bil(cur, off, w, h, qxv[s as usize] + gx + vx, qyv[s as usize] + gy + vy);
                            sa += f32::abs(alpha * (ival[s as usize] - mu_i) - (j - mu_j));
                        }
                    }
                    reduce4(&mut red, li, sa, 0.0, 0.0, 0.0);
                    if good {
                        err = red[0] / fw;
                    }
                }
            }
            if !good {
                status = 0.0;
            }
            if lv > 0 {
                gx = 2.0 * (gx + vx);
                gy = 2.0 * (gy + vy);
            } else {
                gx += vx;
                gy += vy;
            }
        }
        let w0 = f32::cast_from(dims[0]);
        let h0 = f32::cast_from(dims[1]);
        let ex = x0 + gx;
        let ey = y0 + gy;
        if ex < 0.0 || ey < 0.0 || ex > w0 - 1.0 || ey > h0 - 1.0 {
            status = 0.0;
        }
        if li == 0 {
            let o = 5 * p;
            out[o as usize] = gx;
            out[(o + 1) as usize] = gy;
            out[(o + 2) as usize] = err;
            out[(o + 3) as usize] = min_eig;
            out[(o + 4) as usize] = status;
        }
    }
}

/// Lucas-Kanade parameters.
#[derive(Clone, Debug)]
pub struct FlowConfig {
    /// Most pyramid levels (fewer when the coarsest would be under [`FlowConfig::min_level_px`]).
    pub levels: u32,
    /// Coarsest level's smaller side is at least this many pixels.
    pub min_level_px: u32,
    /// Window half-size (window = 2 radius + 1 squared), at most 7.
    pub radius: u32,
    /// Most Gauss-Newton iterations per level.
    pub iters: u32,
    /// Stop iterating at a level when the update is shorter than this (level pixels).
    pub eps: f32,
}

impl Default for FlowConfig {
    fn default() -> Self {
        FlowConfig { levels: 4, min_level_px: 24, radius: 4, iters: 8, eps: 0.03 }
    }
}

/// An f32 image pyramid on the GPU, all levels in one buffer.
pub struct GpuPyramid {
    /// (w, h, offset in floats) per level, level 0 first.
    pub levels: Vec<[u32; 3]>,
    pub buf: Handle,
    dims: Handle,
    len: usize,
}

impl GpuPyramid {
    pub fn w(&self) -> u32 {
        self.levels[0][0]
    }
    pub fn h(&self) -> u32 {
        self.levels[0][1]
    }
}

/// One point's flow from `prev` to `cur` (level-0 pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointFlow {
    pub dx: f32,
    pub dy: f32,
    /// Mean absolute residual over the window at the end (gray levels).
    pub err: f32,
    /// Smallest eigenvalue of the window's structure tensor per pixel (squared gray levels per
    /// pixel^2): texture; under ~1 the flow is unreliable.
    pub min_eig: f32,
    /// Tracked (false: flat window, or the point left the frame).
    pub ok: bool,
}

pub struct GpuFlow {
    ctx: Arc<GpuContext>,
    pub cfg: FlowConfig,
}

impl GpuFlow {
    pub fn new(ctx: Arc<GpuContext>, cfg: FlowConfig) -> GpuFlow {
        GpuFlow { ctx, cfg }
    }

    /// Compiles the kernels. Blocking.
    #[cfg(not(target_family = "wasm"))]
    pub fn warm_up(&self) -> Result<()> {
        let g = GpuGray { w: 64, h: 64, buf: self.ctx.upload_bytes(&[0u8; 64 * 64]) };
        let p = self.pyramid(&g);
        self.track(&p, &p, &[[32.0, 32.0]])?;
        Ok(())
    }

    /// The pyramid of `gray` (kernels queued, no wait).
    pub fn pyramid(&self, gray: &GpuGray) -> GpuPyramid {
        let mut levels = vec![[gray.w, gray.h, 0u32]];
        let mut len = gray.w as usize * gray.h as usize;
        while (levels.len() as u32) < self.cfg.levels.max(1) {
            let [w, h, _] = levels[levels.len() - 1];
            let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
            if nw.min(nh) < self.cfg.min_level_px {
                break;
            }
            levels.push([nw, nh, len as u32]);
            len += nw as usize * nh as usize;
        }
        let c = &self.ctx;
        let buf = c.alloc(len as u64 * 4);
        let n = gray.w * gray.h;
        let dim = CubeDim::new_1d(256);
        let count = |units: u32| cubecl::calculate_cube_count_elemwise(&c.client, units as usize, dim);
        kernel::gray_to_f32::launch(&c.client, count(n), dim, c.arg(&gray.buf, gray.words() as usize), c.arg(&buf, len), n);
        for k in 1..levels.len() {
            let [sw, sh, so] = levels[k - 1];
            let [dw, dh, d] = levels[k];
            kernel::pyr_down::launch(&c.client, count(dw * dh), dim, c.arg(&buf, len), so, sw, sh, d, dw, dh);
        }
        let flat: Vec<u32> = levels.iter().flatten().copied().collect();
        let dims = c.upload(&flat);
        GpuPyramid { levels, buf, dims, len }
    }

    /// Flow of each point (level-0 pixels of `prev`) from `prev` to `cur`, starting from no
    /// motion. Blocking (reads the results back).
    #[cfg(not(target_family = "wasm"))]
    pub fn track(&self, prev: &GpuPyramid, cur: &GpuPyramid, pts: &[[f32; 2]]) -> Result<Vec<PointFlow>> {
        crate::block_on(self.track_async(prev, cur, pts))
    }

    /// [`GpuFlow::track`] without blocking the thread.
    pub async fn track_async(&self, prev: &GpuPyramid, cur: &GpuPyramid, pts: &[[f32; 2]]) -> Result<Vec<PointFlow>> {
        let guess: Vec<[f32; 4]> = pts.iter().map(|p| [p[0], p[1], 0.0, 0.0]).collect();
        self.track_from_async(prev, cur, &guess).await
    }

    /// [`GpuFlow::track`] with an initial displacement per point: `[x, y, gx, gy]`.
    #[cfg(not(target_family = "wasm"))]
    pub fn track_from(&self, prev: &GpuPyramid, cur: &GpuPyramid, pts: &[[f32; 4]]) -> Result<Vec<PointFlow>> {
        crate::block_on(self.track_from_async(prev, cur, pts))
    }

    /// [`GpuFlow::track_from`] without blocking the thread (the one implementation).
    pub async fn track_from_async(&self, prev: &GpuPyramid, cur: &GpuPyramid, pts: &[[f32; 4]]) -> Result<Vec<PointFlow>> {
        ensure!(prev.levels == cur.levels, "flow needs pyramids of one shape");
        ensure!(self.cfg.radius >= 1 && (2 * self.cfg.radius + 1).pow(2) <= UNITS * SLOTS, "window radius {} not in 1..=7", self.cfg.radius);
        if pts.is_empty() {
            return Ok(Vec::new());
        }
        let c = &self.ctx;
        let n = pts.len() as u32;
        let flat: Vec<f32> = pts.iter().flatten().copied().collect();
        let pb = c.upload(&flat);
        let n_out = pts.len() * OUT;
        let out = c.alloc(n_out as u64 * 4);
        let (cx, cy) = (n.min(MAX_DIM), n.div_ceil(MAX_DIM));
        kernel::lk_track::launch(
            &c.client,
            CubeCount::Static(cx, cy, 1),
            CubeDim::new_1d(UNITS),
            c.arg(&prev.buf, prev.len),
            c.arg(&cur.buf, cur.len),
            c.arg(&prev.dims, 3 * prev.levels.len()),
            c.arg(&pb, flat.len()),
            c.arg(&out, n_out),
            n,
            prev.levels.len() as u32,
            self.cfg.radius,
            self.cfg.iters,
            self.cfg.eps,
        );
        let raw: Vec<f32> = c.read_async(&out, n_out).await?;
        Ok(raw.as_chunks::<OUT>().0.iter().map(|v| PointFlow { dx: v[0], dy: v[1], err: v[2], min_eig: v[3], ok: v[4] > 0.5 }).collect())
    }

    /// Reads a pyramid level back (tests, debugging).
    pub fn read_level(&self, p: &GpuPyramid, level: usize) -> Result<Vec<f32>> {
        let [w, h, off] = p.levels[level];
        let all: Vec<f32> = self.ctx.read(&p.buf, p.len)?;
        Ok(all[off as usize..off as usize + (w * h) as usize].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::GpuFrameOps;
    use image::{GrayImage, Luma};

    /// Smooth random texture, sampled at (x - ox, y - oy) (sub-pixel shifts allowed).
    fn texture(w: u32, h: u32, ox: f32, oy: f32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            let (x, y) = (x as f32 - ox, y as f32 - oy);
            let v = 128.0 + 40.0 * (x * 0.21 + 1.3).sin() * (y * 0.17 + 0.4).cos() + 35.0 * (x * 0.07 - y * 0.11 + 2.1).sin() + 25.0 * ((x + 2.0 * y) * 0.31).sin();
            Luma([v.clamp(0.0, 255.0).round() as u8])
        })
    }

    fn setup() -> (Arc<GpuContext>, GpuFrameOps, GpuFlow) {
        let ctx = Arc::new(GpuContext::new().unwrap());
        (ctx.clone(), GpuFrameOps::new(ctx.clone()), GpuFlow::new(ctx, FlowConfig::default()))
    }

    #[test]
    fn pyramid_levels_halve_and_keep_a_constant_image() {
        let (_, ops, flow) = setup();
        let g = ops.upload_gray(&GrayImage::from_pixel(101, 60, Luma([77])));
        let p = flow.pyramid(&g);
        assert_eq!(p.levels.iter().map(|l| (l[0], l[1])).collect::<Vec<_>>(), vec![(101, 60), (51, 30)]);
        for l in 0..p.levels.len() {
            assert!(flow.read_level(&p, l).unwrap().iter().all(|&v| (v - 77.0).abs() < 1e-3));
        }
    }

    #[test]
    fn tracks_sub_pixel_and_large_shifts() {
        let (_, ops, flow) = setup();
        let (w, h) = (640, 360);
        let prev = flow.pyramid(&ops.upload_gray(&texture(w, h, 0.0, 0.0)));
        assert_eq!(prev.levels.len(), 4);
        let pts: Vec<[f32; 2]> = (0..20).map(|i| [260.0 + 10.0 * (i % 5) as f32, 150.0 + 15.0 * (i / 5) as f32]).collect();
        for (sx, sy) in [(0.4f32, -0.3f32), (3.0, 2.0), (-11.5, 7.25), (18.0, -14.0)] {
            let cur = flow.pyramid(&ops.upload_gray(&texture(w, h, sx, sy)));
            let r = flow.track(&prev, &cur, &pts).unwrap();
            // Sub-pixel shifts of this 8-bit texture with ~9 px periods carry ~0.1 px of
            // interpolation error; whole-pixel shifts are near exact.
            let mean = r.iter().map(|f| ((f.dx - sx).powi(2) + (f.dy - sy).powi(2)).sqrt()).sum::<f32>() / r.len() as f32;
            assert!(mean < 0.15, "shift ({sx}, {sy}): mean error {mean}");
            for f in &r {
                assert!(f.ok, "{f:?}");
                assert!((f.dx - sx).abs() < 0.3 && (f.dy - sy).abs() < 0.3, "shift ({sx}, {sy}): {f:?}");
                assert!(f.min_eig > 1.0, "{f:?}");
            }
        }
    }

    #[test]
    fn ignores_brightness_and_contrast_changes_and_flags_flat_windows() {
        let (_, ops, flow) = setup();
        let (w, h) = (640, 360);
        let a = texture(w, h, 0.0, 0.0);
        let shifted = texture(w, h, 2.5, -1.5);
        let b = GrayImage::from_fn(w, h, |x, y| Luma([(shifted.get_pixel(x, y)[0] as f32 * 0.9 + 20.0).min(255.0) as u8]));
        let r = flow.track(&flow.pyramid(&ops.upload_gray(&a)), &flow.pyramid(&ops.upload_gray(&b)), &[[300.0, 160.0], [280.0, 150.0]]).unwrap();
        for f in &r {
            assert!((f.dx - 2.5).abs() < 0.3 && (f.dy + 1.5).abs() < 0.3, "{f:?}");
        }
        let flat = flow.pyramid(&ops.upload_gray(&GrayImage::from_pixel(w, h, Luma([90]))));
        let r = flow.track(&flat, &flat, &[[100.0, 60.0]]).unwrap();
        assert!(!r[0].ok, "{:?}", r[0]);
        // Many points (more cubes than one grid dimension holds is covered by the 2-D grid).
        let pts: Vec<[f32; 2]> = (0..3000).map(|i| [20.0 + (i % 160) as f32, 20.0 + (i / 160) as f32 * 4.0]).collect();
        let p = flow.pyramid(&ops.upload_gray(&a));
        let r = flow.track(&p, &p, &pts).unwrap();
        assert_eq!(r.len(), 3000);
        assert!(r.iter().all(|f| f.dx.abs() < 0.01 && f.dy.abs() < 0.01));
    }
}

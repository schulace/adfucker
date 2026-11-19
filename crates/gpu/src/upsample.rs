//! Edge-aware, coverage-preserving upsampling of a low-resolution mask alpha to the frame's
//! resolution, guided by the full-resolution RGB frame.
//!
//! Detection, tracking and region drawing can run at a working resolution (e.g. 640x360 or
//! 1280x720); this turns the low-res alpha into a full-res alpha in three GPU passes (no host
//! round trips):
//!
//! 1. [`kernel::prep`] (per low-res cell): the cell's area-average guide colour, and a flag for
//!    "the 5x5 cells around this one have one alpha value".
//! 2. [`kernel::edge`] (per full-res pixel): flagged cells are copied (almost the whole frame).
//!    In the band around the low-res boundary:
//!    - *base*: bilinear over the pixel's cell between corner values that are each the max of
//!      the 4 cells sharing the corner. Fully covered cells stay 255; a step gets a smooth,
//!      monotone one-cell ramp outwards (where the guide has no edge, this is the output).
//!    - *snap*: a two-colour model of the 5x5 window (tent-weighted inside / outside mean
//!      colours, weighted by the cell alphas). Where the populations are clearly separated
//!      (contrast and Fisher ratio), the pixel's alpha is its position between the two colours
//!      (nearest-mean, = linear coverage on an anti-aliased edge), blended with base by that
//!      confidence. This moves the boundary onto the guide's real edge, inward or outward.
//!    - *cap*: snapping reaches at most one cell past the low-res mask (ramping out over the
//!      next), so colour-alike background further out is not swallowed.
//!    - *floor*: 255 wherever the pixel overlaps a fully covered low-res cell: a pixel whose
//!      parent cell was inside the mask is never uncovered.
//! 3. [`kernel::grow`] (optional, default 1 px): max filter, so the anti-aliased edge pixels
//!    the snap left partly covered become fully covered (errors fall on covering too much).
//!
//! Any scale factor works (integer or not, different in x and y); the low-res alpha must not
//! be larger than the guide.

use std::sync::Arc;

use anyhow::{bail, Result};
use cubecl::prelude::*;

use crate::context::GpuContext;
use crate::frame::{GpuGray, GpuRgb};

#[derive(Clone, Debug)]
pub struct UpsampleConfig {
    /// Euclidean RGB distance (0..441) between the window's inside and outside mean colours
    /// where snapping starts, and where it is at full strength.
    pub contrast: [f32; 2],
    /// Fisher ratio sep^2 / (var_in + var_out + noise^2) where snapping starts / is full. Low
    /// when either side is itself multi-coloured (texture, or an edge inside the mask), which
    /// keeps the conservative base there.
    pub fisher: [f32; 2],
    /// Expected per-pixel colour noise (Euclidean RGB) in the Fisher ratio.
    pub noise: f32,
    /// Final full-res max-filter radius (0 = none).
    pub grow_px: u32,
}

impl Default for UpsampleConfig {
    fn default() -> Self {
        UpsampleConfig { contrast: [16.0, 32.0], fisher: [1.5, 4.0], noise: 8.0, grow_px: 1 }
    }
}

/// The kernels (CubeCL); see the module docs for what each step does.
mod kernel {
    use cubecl::prelude::*;

    use crate::frame::kernel::byte_at;

    /// Snap window reach (cells) of the tent weights.
    const REACH: f32 = 2.5;

    #[cube]
    fn low_at(low: &[u32], lw: u32, lh: u32, x: i32, y: i32) -> u32 {
        let cx = u32::cast_from(i32::clamp(x, 0, i32::cast_from(lw) - 1));
        let cy = u32::cast_from(i32::clamp(y, 0, i32::cast_from(lh) - 1));
        byte_at(low, cy * lw + cx)
    }

    /// Step 1, one unit per low-res cell (2-D): the cell's area-average guide colour (bits
    /// 0..23) and bit 24 = its 5x5 neighbourhood (clamped) has one alpha value.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn prep(guide: &[u32], low: &[u32], cells: &mut [u32], gw: u32, gh: u32, lw: u32, lh: u32, fx: f32, fy: f32) {
        let gx = ABSOLUTE_POS_X;
        let gy = ABSOLUTE_POS_Y;
        if gx >= lw || gy >= lh {
            terminate!();
        }
        let ax = f32::cast_from(gx) * fx;
        let bx = f32::min(f32::cast_from(gx + 1) * fx, f32::cast_from(gw));
        let ay = f32::cast_from(gy) * fy;
        let by = f32::min(f32::cast_from(gy + 1) * fy, f32::cast_from(gh));
        let x_first = u32::min(u32::cast_from(f32::floor(ax)), gw - 1);
        let x_last = u32::max(u32::min(u32::cast_from(f32::ceil(bx)), gw), x_first + 1);
        let y_first = u32::min(u32::cast_from(f32::floor(ay)), gh - 1);
        let y_last = u32::max(u32::min(u32::cast_from(f32::ceil(by)), gh), y_first + 1);
        let mut r = 0.0f32;
        let mut g = 0.0f32;
        let mut b = 0.0f32;
        let mut area = 0.0f32;
        for y in y_first..y_last {
            let wy = f32::max(f32::min(by, f32::cast_from(y + 1)) - f32::max(ay, f32::cast_from(y)), 0.0);
            for x in x_first..x_last {
                let w = wy * f32::max(f32::min(bx, f32::cast_from(x + 1)) - f32::max(ax, f32::cast_from(x)), 0.0);
                let k = 3 * (y * gw + x);
                r += w * f32::cast_from(byte_at(guide, k));
                g += w * f32::cast_from(byte_at(guide, k + 1));
                b += w * f32::cast_from(byte_at(guide, k + 2));
                area += w;
            }
        }
        let den = f32::max(area, 0.000001);
        let cr = u32::cast_from(f32::clamp(f32::floor(r / den + 0.5), 0.0, 255.0));
        let cg = u32::cast_from(f32::clamp(f32::floor(g / den + 0.5), 0.0, 255.0));
        let cb = u32::cast_from(f32::clamp(f32::floor(b / den + 0.5), 0.0, 255.0));
        let x = i32::cast_from(gx);
        let y = i32::cast_from(gy);
        let a0 = low_at(low, lw, lh, x, y);
        let mut same = 1u32;
        for dy in -2..3i32 {
            for dx in -2..3i32 {
                if low_at(low, lw, lh, x + dx, y + dy) != a0 {
                    same = 0;
                }
            }
        }
        cells[(gy * lw + gx) as usize] = cr | (cg << 8) | (cb << 16) | (same << 24);
    }

    /// Step 2 parameters.
    #[derive(CubeLaunch, CubeType)]
    pub struct EdgeParams {
        pub gw: u32,
        pub gh: u32,
        pub lw: u32,
        pub lh: u32,
        /// cells per guide px
        pub sx: f32,
        pub sy: f32,
        pub noise2: f32,
        pub contrast_lo: f32,
        pub contrast_hi: f32,
        pub fisher_lo: f32,
        pub fisher_hi: f32,
    }

    #[cube]
    fn cell_index(p: &EdgeParams, x: i32, y: i32) -> u32 {
        let cx = u32::cast_from(i32::clamp(x, 0, i32::cast_from(p.lw) - 1));
        let cy = u32::cast_from(i32::clamp(y, 0, i32::cast_from(p.lh) - 1));
        cy * p.lw + cx
    }

    /// WGSL / HLSL mix (lerp): x + t (y - x).
    #[cube]
    fn mix(x: f32, y: f32, t: f32) -> f32 {
        x + t * (y - x)
    }

    #[cube]
    fn bilerp(c00: f32, c10: f32, c01: f32, c11: f32, fx: f32, fy: f32) -> f32 {
        mix(mix(c00, c10, fx), mix(c01, c11, fx), fy)
    }

    /// Hermite smoothstep: t = clamp((x - lo) / (hi - lo)), t^2 (3 - 2t).
    #[cube]
    fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
        let t = f32::clamp((x - lo) / (hi - lo), 0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    #[cube]
    fn dist3(ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32) -> f32 {
        let dx = ax - bx;
        let dy = ay - by;
        let dz = az - bz;
        f32::sqrt(dx * dx + dy * dy + dz * dz)
    }

    /// The upsampled alpha (0..255) of full-res pixel (px, py).
    #[cube]
    fn pixel(guide: &[u32], low: &[u32], cells: &[u32], p: &EdgeParams, px: u32, py: u32) -> u32 {
        let ux = (f32::cast_from(px) + 0.5) * p.sx;
        let uy = (f32::cast_from(py) + 0.5) * p.sy;
        let kx = i32::cast_from(u32::min(u32::cast_from(f32::floor(ux)), p.lw - 1));
        let ky = i32::cast_from(u32::min(u32::cast_from(f32::floor(uy)), p.lh - 1));
        let ki = cell_index(p, kx, ky);
        if (cells[ki as usize] & (1u32 << 24)) != 0 {
            byte_at(low, ki)
        } else {
            let fx = f32::clamp(ux - f32::cast_from(kx), 0.0, 1.0);
            let fy = f32::clamp(uy - f32::cast_from(ky), 0.0, 1.0);
            // The 5x5 alphas and the window's two-colour model.
            let mut a = Array::<f32>::new(25usize);
            let mut w_in = 0.0f32;
            let mut w_out = 0.0f32;
            let mut si_r = 0.0f32;
            let mut si_g = 0.0f32;
            let mut si_b = 0.0f32;
            let mut so_r = 0.0f32;
            let mut so_g = 0.0f32;
            let mut so_b = 0.0f32;
            let mut q_in = 0.0f32;
            let mut q_out = 0.0f32;
            for j in 0..5i32 {
                let wy = f32::max(0.0, 1.0 - f32::abs(f32::cast_from(j - 2) + 0.5 - fy) / REACH);
                for i in 0..5i32 {
                    let ci = cell_index(p, kx + i - 2, ky + j - 2);
                    let v = f32::cast_from(byte_at(low, ci)) / 255.0;
                    a[(j * 5 + i) as usize] = v;
                    let w = wy * f32::max(0.0, 1.0 - f32::abs(f32::cast_from(i - 2) + 0.5 - fx) / REACH);
                    // Partial cells (feather, area coverage) count less towards either side.
                    let wi = w * f32::clamp(2.0 * v - 1.0, 0.0, 1.0);
                    let wo = w * f32::clamp(1.0 - 2.0 * v, 0.0, 1.0);
                    let cv = cells[ci as usize];
                    let cr = f32::cast_from(cv & 0xff);
                    let cg = f32::cast_from((cv >> 8) & 0xff);
                    let cb = f32::cast_from((cv >> 16) & 0xff);
                    let cc = cr * cr + cg * cg + cb * cb;
                    w_in += wi;
                    w_out += wo;
                    si_r += wi * cr;
                    si_g += wi * cg;
                    si_b += wi * cb;
                    so_r += wo * cr;
                    so_g += wo * cg;
                    so_b += wo * cb;
                    q_in += wi * cc;
                    q_out += wo * cc;
                }
            }
            // Corner maxima: base over the 2x2 cells sharing each corner of cell k, cap 4x4.
            let mut base_c = Array::<f32>::new(4usize);
            let mut cap_c = Array::<f32>::new(4usize);
            for cy in 0..2i32 {
                for cx in 0..2i32 {
                    let mut b = 0.0f32;
                    let mut c = 0.0f32;
                    for dy in cy - 2..cy + 2 {
                        for dx in cx - 2..cx + 2 {
                            let v = a[((dy + 2) * 5 + dx + 2) as usize];
                            c = f32::max(c, v);
                            if dx >= cx - 1 && dx <= cx && dy >= cy - 1 && dy <= cy {
                                b = f32::max(b, v);
                            }
                        }
                    }
                    base_c[(cy * 2 + cx) as usize] = b;
                    cap_c[(cy * 2 + cx) as usize] = c;
                }
            }
            let base = bilerp(base_c[0], base_c[1], base_c[2], base_c[3], fx, fy);
            let cap = bilerp(cap_c[0], cap_c[1], cap_c[2], cap_c[3], fx, fy);
            // Floor: any fully covered cell under the pixel's footprint.
            let x0 = i32::clamp(i32::cast_from(f32::floor(f32::cast_from(px) * p.sx)) - kx, -2, 2);
            let x1 = i32::clamp(i32::cast_from(f32::ceil(f32::cast_from(px + 1) * p.sx)) - 1 - kx, x0, 2);
            let y0 = i32::clamp(i32::cast_from(f32::floor(f32::cast_from(py) * p.sy)) - ky, -2, 2);
            let y1 = i32::clamp(i32::cast_from(f32::ceil(f32::cast_from(py + 1) * p.sy)) - 1 - ky, y0, 2);
            let mut floor_v = 0.0f32;
            for dy in y0..y1 + 1 {
                for dx in x0..x1 + 1 {
                    if a[((dy + 2) * 5 + dx + 2) as usize] > 0.999 {
                        floor_v = 1.0;
                    }
                }
            }
            let mut v = base;
            if w_in > 0.001 && w_out > 0.001 {
                let mi_r = si_r / w_in;
                let mi_g = si_g / w_in;
                let mi_b = si_b / w_in;
                let mo_r = so_r / w_out;
                let mo_g = so_g / w_out;
                let mo_b = so_b / w_out;
                let var_in = f32::max(q_in / w_in - (mi_r * mi_r + mi_g * mi_g + mi_b * mi_b), 0.0);
                let var_out = f32::max(q_out / w_out - (mo_r * mo_r + mo_g * mo_g + mo_b * mo_b), 0.0);
                let sep = dist3(mi_r, mi_g, mi_b, mo_r, mo_g, mo_b);
                let fisher = sep * sep / (var_in + var_out + p.noise2);
                let conf = smoothstep(p.contrast_lo, p.contrast_hi, sep) * smoothstep(p.fisher_lo, p.fisher_hi, fisher);
                if conf > 0.0 {
                    let g = 3 * (py * p.gw + px);
                    let c_r = f32::cast_from(byte_at(guide, g));
                    let c_g = f32::cast_from(byte_at(guide, g + 1));
                    let c_b = f32::cast_from(byte_at(guide, g + 2));
                    let t = f32::clamp(0.5 + 0.5 * (dist3(c_r, c_g, c_b, mo_r, mo_g, mo_b) - dist3(c_r, c_g, c_b, mi_r, mi_g, mi_b)) / sep, 0.0, 1.0);
                    v = mix(base, t, conf);
                }
            }
            v = f32::max(f32::min(v, cap), floor_v);
            u32::cast_from(f32::clamp(f32::floor(v * 255.0 + 0.5), 0.0, 255.0))
        }
    }

    /// Step 2, one unit per output word (4 packed px).
    #[cube(launch)]
    pub fn edge(guide: &[u32], low: &[u32], cells: &[u32], dst: &mut [u32], p: &EdgeParams) {
        let word = ABSOLUTE_POS as u32;
        let n = p.gw * p.gh;
        if word * 4 >= n {
            terminate!();
        }
        let mut out = 0u32;
        for j in 0..4u32 {
            let q = word * 4 + j;
            if q < n {
                out |= pixel(guide, low, cells, p, q % p.gw, q / p.gw) << (8 * j);
            }
        }
        dst[word as usize] = out;
    }

    /// Step 3: max filter over the (2r + 1)^2 neighbourhood (clamped) of a packed alpha. One
    /// unit per output word.
    #[cube(launch)]
    pub fn grow(src: &[u32], dst: &mut [u32], w: u32, h: u32, r: i32) {
        let word = ABSOLUTE_POS as u32;
        let n = w * h;
        if word * 4 >= n {
            terminate!();
        }
        let mut out = 0u32;
        for j in 0..4u32 {
            let q = word * 4 + j;
            if q < n {
                let x = i32::cast_from(q % w);
                let y = i32::cast_from(q / w);
                let mut m = 0u32;
                for dy in -r..r + 1 {
                    for dx in -r..r + 1 {
                        m = u32::max(m, low_at(src, w, h, x + dx, y + dy));
                    }
                }
                out |= m << (8 * j);
            }
        }
        dst[word as usize] = out;
    }
}

/// Units per cube of the per-word kernels.
const UNITS: u32 = 256;

/// Edge-aware low-res -> full-res mask alpha upsampler (see the module docs).
pub struct GpuMaskUpsampler {
    ctx: Arc<GpuContext>,
    cfg: UpsampleConfig,
}

impl GpuMaskUpsampler {
    pub fn new(ctx: Arc<GpuContext>, cfg: UpsampleConfig) -> GpuMaskUpsampler {
        GpuMaskUpsampler { cfg, ctx }
    }

    pub fn config(&self) -> &UpsampleConfig {
        &self.cfg
    }

    fn grid1(&self, units: u64) -> (CubeCount, CubeDim) {
        let dim = CubeDim::new_1d(UNITS);
        (cubecl::calculate_cube_count_elemwise(&self.ctx.client, units as usize, dim), dim)
    }

    /// Queues the upsampling of `low` (alpha 0..255, any size up to the guide's) to the
    /// guide's resolution; returns the full-res alpha.
    pub fn upsample(&self, guide: &GpuRgb, low: &GpuGray) -> Result<GpuGray> {
        let (gw, gh, lw, lh) = (guide.w, guide.h, low.w, low.h);
        if lw == 0 || lh == 0 || lw > gw || lh > gh {
            bail!("upsample: low-res alpha {lw}x{lh} for a {gw}x{gh} guide");
        }
        let ctx = &self.ctx;
        let n_cells = lw as u64 * lh as u64;
        let cells = ctx.alloc(n_cells * 4);
        kernel::prep::launch(
            &ctx.client,
            CubeCount::Static(lw.div_ceil(16), lh.div_ceil(16), 1),
            CubeDim::new_2d(16, 16),
            ctx.arg(&guide.buf, guide.words() as usize),
            ctx.arg(&low.buf, low.words() as usize),
            ctx.arg(&cells, n_cells as usize),
            gw,
            gh,
            lw,
            lh,
            gw as f32 / lw as f32,
            gh as f32 / lh as f32,
        );
        let words = (gw as u64 * gh as u64).div_ceil(4);
        let c = &self.cfg;
        let params = kernel::EdgeParamsLaunch::new(
            gw,
            gh,
            lw,
            lh,
            lw as f32 / gw as f32,
            lh as f32 / gh as f32,
            c.noise * c.noise,
            c.contrast[0],
            c.contrast[1].max(c.contrast[0] + 1e-3),
            c.fisher[0],
            c.fisher[1].max(c.fisher[0] + 1e-3),
        );
        let edge = GpuGray { w: gw, h: gh, buf: ctx.alloc(words * 4) };
        let (count, dim) = self.grid1(words);
        kernel::edge::launch(&ctx.client, count.clone(), dim, ctx.arg(&guide.buf, guide.words() as usize), ctx.arg(&low.buf, low.words() as usize), ctx.arg(&cells, n_cells as usize), ctx.arg(&edge.buf, words as usize), params);
        if c.grow_px == 0 {
            return Ok(edge);
        }
        let out = GpuGray { w: gw, h: gh, buf: ctx.alloc(words * 4) };
        kernel::grow::launch(&ctx.client, count, dim, ctx.arg(&edge.buf, words as usize), ctx.arg(&out.buf, words as usize), gw, gh, c.grow_px as i32);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::GpuFrameOps;
    use image::{GrayImage, Luma, Rgb, RgbImage};

    const IN: [f32; 3] = [200.0, 40.0, 30.0];
    const OUT: [f32; 3] = [40.0, 90.0, 160.0];

    struct Rig {
        ops: GpuFrameOps,
    }

    impl Rig {
        fn new() -> Rig {
            Rig { ops: GpuFrameOps::new(Arc::new(GpuContext::new().expect("GPU adapter"))) }
        }

        fn run(&self, cfg: UpsampleConfig, guide: &RgbImage, low: &GrayImage) -> GrayImage {
            let up = GpuMaskUpsampler::new(self.ops.ctx().clone(), cfg);
            let g = self.ops.upload_rgb(guide);
            let l = self.ops.upload_gray(low);
            let out = up.upsample(&g, &l).unwrap();
            self.ops.read_gray(&out).unwrap()
        }
    }

    fn cfg(grow_px: u32) -> UpsampleConfig {
        UpsampleConfig { grow_px, ..Default::default() }
    }

    /// Fraction of the unit pixel at (x, y) inside `inside(u, v)`, by 16x16 supersampling
    /// (exact for the axis-aligned edges used, to 1/16, and close for diagonal ones).
    fn coverage(x0: f64, y0: f64, w: f64, h: f64, inside: &dyn Fn(f64, f64) -> bool) -> f64 {
        let n = 16;
        let mut c = 0;
        for j in 0..n {
            for i in 0..n {
                if inside(x0 + (i as f64 + 0.5) / n as f64 * w, y0 + (j as f64 + 0.5) / n as f64 * h) {
                    c += 1;
                }
            }
        }
        c as f64 / (n * n) as f64
    }

    /// Two flat colours, anti-aliased by area at the region boundary.
    fn guide(w: u32, h: u32, inside: &dyn Fn(f64, f64) -> bool) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let f = coverage(x as f64, y as f64, 1.0, 1.0, inside) as f32;
            Rgb([0, 1, 2].map(|k| (IN[k] * f + OUT[k] * (1.0 - f)).round() as u8))
        })
    }

    /// The region's exact area coverage of each low-res cell (cell = scale x scale full px).
    fn low_coverage(lw: u32, lh: u32, sx: f64, sy: f64, inside: &dyn Fn(f64, f64) -> bool) -> GrayImage {
        GrayImage::from_fn(lw, lh, |x, y| Luma([(coverage(x as f64 * sx, y as f64 * sy, sx, sy, inside) * 255.0).round() as u8]))
    }

    /// Every full-res pixel overlapping a fully covered low-res cell is 255.
    fn assert_interior_kept(low: &GrayImage, out: &GrayImage, sx: f64, sy: f64) {
        for (x, y, p) in out.enumerate_pixels() {
            let cx0 = (x as f64 / sx).floor() as u32;
            let cx1 = (((x + 1) as f64 / sx).ceil() as u32 - 1).min(low.width() - 1);
            let cy0 = (y as f64 / sy).floor() as u32;
            let cy1 = (((y + 1) as f64 / sy).ceil() as u32 - 1).min(low.height() - 1);
            let full = (cy0..=cy1).any(|cy| (cx0..=cx1).any(|cx| low.get_pixel(cx, cy)[0] == 255));
            if full {
                assert_eq!(p[0], 255, "({x}, {y}) overlaps a fully covered cell");
            }
        }
    }

    /// Where along row `y` the alpha crosses 128 (linear between pixel centres), scanning
    /// from the left; None if it never does.
    fn crossing(out: &GrayImage, y: u32) -> Option<f64> {
        (1..out.width()).find_map(|x| {
            let (a, b) = (out.get_pixel(x - 1, y)[0] as f64, out.get_pixel(x, y)[0] as f64);
            (a >= 128.0 && b < 128.0).then(|| x as f64 - 0.5 + (a - 128.0) / (a - b))
        })
    }

    #[test]
    fn vertical_edge_snaps_to_the_guide_at_integer_and_fractional_scales() {
        let rig = Rig::new();
        // (full w, low w, edge x): 2x, 4x, 2.25x (full px per cell), edge mid-cell.
        for (gw, lw, e) in [(96u32, 48u32, 41.3f64), (96, 24, 50.6), (144, 64, 61.7), (144, 64, 58.1)] {
            let (gh, lh) = (gw / 2, lw / 2);
            let (sx, sy) = (gw as f64 / lw as f64, gh as f64 / lh as f64);
            let inside = move |u: f64, _: f64| u < e;
            let g = guide(gw, gh, &inside);
            let low = low_coverage(lw, lh, sx, sy, &inside);
            let out = rig.run(cfg(0), &g, &low);
            assert_interior_kept(&low, &out, sx, sy);
            for y in 0..gh {
                let c = crossing(&out, y).expect("a boundary");
                assert!((c - e).abs() <= 1.0, "scale {sx}: row {y} boundary at {c:.2}, edge at {e}");
                for x in 0..gw {
                    let a = out.get_pixel(x, y)[0];
                    if (x + 1) as f64 <= e {
                        assert!(a >= 250, "scale {sx}: ({x}, {y}) inside = {a}");
                    } else if x as f64 >= e + 1.0 {
                        assert!(a <= 8, "scale {sx}: ({x}, {y}) outside = {a}");
                    }
                }
            }
            // With the default 1 px grow the partly covered edge pixel is fully covered and
            // nothing beyond the next pixel is.
            let grown = rig.run(cfg(1), &g, &low);
            assert_interior_kept(&low, &grown, sx, sy);
            for y in 0..gh {
                for x in 0..gw {
                    let a = grown.get_pixel(x, y)[0];
                    if (x as f64) < e {
                        assert_eq!(a, 255, "scale {sx}: ({x}, {y}) partly inside, grown");
                    } else if x as f64 >= e + 2.0 {
                        assert!(a <= 8, "scale {sx}: ({x}, {y}) outside, grown = {a}");
                    }
                }
            }
        }
    }

    #[test]
    fn diagonal_edge_snaps_within_a_pixel() {
        let rig = Rig::new();
        // Half-plane below the line through (20, 10) with slope 0.37 ... mask is the left side:
        // signed distance d = (n . p - c), inside where d < 0.
        let (nx, ny) = (0.93f64, -0.37f64);
        let norm = (nx * nx + ny * ny).sqrt();
        let (nx, ny) = (nx / norm, ny / norm);
        let c = nx * 70.2 + ny * 40.0;
        let dist = move |u: f64, v: f64| nx * u + ny * v - c;
        let inside = move |u: f64, v: f64| dist(u, v) < 0.0;
        for (gw, gh, lw, lh) in [(160u32, 90u32, 40u32, 20u32), (144, 81, 64, 36)] {
            let (sx, sy) = (gw as f64 / lw as f64, gh as f64 / lh as f64);
            let g = guide(gw, gh, &inside);
            let low = low_coverage(lw, lh, sx, sy, &inside);
            let out = rig.run(cfg(0), &g, &low);
            assert_interior_kept(&low, &out, sx, sy);
            for (x, y, p) in out.enumerate_pixels() {
                let d = dist(x as f64 + 0.5, y as f64 + 0.5);
                if d < -1.0 {
                    assert!(p[0] >= 250, "{gw}x{gh}<-{lw}x{lh}: ({x}, {y}) {d:.2} inside = {}", p[0]);
                } else if d > 1.0 {
                    assert!(p[0] <= 8, "{gw}x{gh}<-{lw}x{lh}: ({x}, {y}) {d:.2} outside = {}", p[0]);
                }
            }
        }
    }

    #[test]
    fn flat_guide_gives_a_smooth_monotone_outward_ramp() {
        let rig = Rig::new();
        // Hard low-res step (cells x < 10 solid) on a flat guide: 255 over the solid cells,
        // then a ramp over one cell outwards with no jumps, then 0.
        for (gw, lw) in [(64u32, 32u32), (96, 24), (117, 52)] {
            let (gh, lh) = (16u32, 8u32);
            let s = gw as f64 / lw as f64;
            let g = RgbImage::from_pixel(gw, gh, Rgb([90, 100, 110]));
            let low = GrayImage::from_fn(lw, lh, |x, _| Luma([if x < 10 { 255 } else { 0 }]));
            let out = rig.run(cfg(0), &g, &low);
            let edge = 10.0 * s;
            for y in 0..gh {
                let row: Vec<u8> = (0..gw).map(|x| out.get_pixel(x, y)[0]).collect();
                assert!(row.windows(2).all(|p| p[1] <= p[0]), "scale {s}: not monotone {row:?}");
                for (x, &a) in row.iter().enumerate() {
                    let xc = x as f64 + 0.5;
                    if xc < edge {
                        assert_eq!(a, 255, "scale {s}: x = {x}");
                    } else if xc > edge + s {
                        assert_eq!(a, 0, "scale {s}: x = {x}");
                    } else {
                        // Linear 255 -> 0 across the cell past the edge (bilinear of corners).
                        let want = 255.0 * (1.0 - (xc - edge) / s);
                        assert!((a as f64 - want).abs() <= 2.0, "scale {s}: x = {x}: {a} vs {want:.1}");
                    }
                }
                let steps = row.windows(2).map(|p| p[0] as f64 - p[1] as f64).fold(0.0, f64::max);
                assert!(steps <= 255.0 / s + 3.0, "scale {s}: step {steps} in {row:?}");
            }
        }
    }

    #[test]
    fn strong_guide_edges_inside_the_mask_never_uncover_it() {
        let rig = Rig::new();
        // Low-res mask: a solid 6x6-cell block with a 50% ring; the guide has a strong edge
        // through the middle of the block and pseudo-random speckle everywhere.
        let (gw, gh, lw, lh) = (90u32, 90u32, 40u32, 40u32);
        let mut seed = 12345u32;
        let g = RgbImage::from_fn(gw, gh, |x, _| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = (seed >> 24) as u8 / 4;
            if x < 40 { Rgb([250 - n, 10 + n, 10]) } else { Rgb([10, 10 + n, 250 - n]) }
        });
        let low = GrayImage::from_fn(lw, lh, |x, y| {
            let inner = (14..20).contains(&x) && (14..20).contains(&y);
            let ring = (13..21).contains(&x) && (13..21).contains(&y);
            Luma([if inner { 255 } else if ring { 128 } else { 0 }])
        });
        let (sx, sy) = (gw as f64 / lw as f64, gh as f64 / lh as f64);
        for grow in [0, 1] {
            let out = rig.run(cfg(grow), &g, &low);
            assert_interior_kept(&low, &out, sx, sy);
            // Far from the mask stays clear.
            assert_eq!(out.get_pixel(5, 5)[0], 0);
            assert_eq!(out.get_pixel(85, 85)[0], 0);
        }
    }

    #[test]
    fn snap_follows_the_edge_under_a_hard_or_feathered_low_res_mask() {
        let rig = Rig::new();
        // The low-res mask as GpuMasker draws it at 4x down: cells whose centre is inside are
        // solid, then an outward feather of 0.6, 0.2 (or none). With the edge at 41.8 the
        // boundary cell [40, 44) is 45% inside but clear in the low-res mask.
        let (gw, gh, lw, lh) = (96u32, 32u32, 24u32, 8u32);
        let e = 41.8;
        let g = guide(gw, gh, &|u: f64, _: f64| u < e);
        for feather in [[0u8, 0], [153, 51]] {
            let low = GrayImage::from_fn(lw, lh, |x, _| {
                Luma([match x {
                    0..=9 => 255,
                    10 => feather[0],
                    11 => feather[1],
                    _ => 0,
                }])
            });
            for grow in [0, 1] {
                let out = rig.run(cfg(grow), &g, &low);
                assert_interior_kept(&low, &out, 4.0, 4.0);
                for y in 0..gh {
                    let c = crossing(&out, y).expect("a boundary");
                    assert!(c >= e - 1.0 && c <= e + 1.0 + grow as f64, "feather {feather:?} grow {grow}: row {y} boundary at {c:.2}");
                    for x in 0..gw {
                        let a = out.get_pixel(x, y)[0];
                        if grow == 1 && (x as f64) < e {
                            assert_eq!(a, 255, "feather {feather:?}: ({x}, {y})");
                        } else if x as f64 >= e + 1.0 + grow as f64 {
                            assert!(a <= 8, "feather {feather:?} grow {grow}: ({x}, {y}) = {a}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_a_low_res_alpha_larger_than_the_guide() {
        let rig = Rig::new();
        let up = GpuMaskUpsampler::new(rig.ops.ctx().clone(), UpsampleConfig::default());
        let g = rig.ops.upload_rgb(&RgbImage::new(8, 8));
        let l = rig.ops.upload_gray(&GrayImage::new(9, 4));
        assert!(up.upsample(&g, &l).is_err());
    }
}

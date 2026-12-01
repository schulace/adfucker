//! Masks and fills on the GPU-resident frame (PLAN.md Step 3.2-3.6): per object, the region
//! alpha comes straight from the hull polygons (pixel-centre inside test, distance to each
//! polygon within its margin, minimum-size rectangles, the occlusion indent's exclusion,
//! outward feather); alphas are max-composited into the frame mask; masked objects are
//! filled in place (surround-mean heavy blur + noise, pixelate, solid, inpaint). One
//! download of the mask and, if wanted, the filled frame per frame.

use std::sync::Arc;

use anyhow::{bail, Result};
use cubecl::prelude::*;
use cubecl::server::Handle;
use image::{GrayImage, RgbImage};

use crate::context::GpuContext;
use crate::frame::GpuRgb;

/// Hull polygon (frame px) and the margin its region extends beyond it.
#[derive(Clone, Debug)]
pub struct MaskPoly {
    pub pts: Vec<[f32; 2]>,
    pub margin: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GpuFill {
    /// Masked pixels take the surrounding mean colour, the patch is box-blurred three times
    /// with radius max(3, radius_frac x patch shorter side), and Gaussian noise is added.
    BlurMean { radius_frac: f32, noise: f32 },
    Pixelate { block_frac: f32 },
    Solid { rgb: [u8; 3] },
    /// Diffusion from the boundary; regions over `max_area_px` use the default blur.
    Inpaint { max_area_px: u64 },
}

/// One tracked object's mask.
#[derive(Clone, Debug)]
pub struct MaskJob {
    /// Region of interest x0, y0, w, h (frame px, inside the frame).
    pub roi: [u32; 4],
    pub polys: Vec<MaskPoly>,
    /// Rectangles x0, y0, x1, y1 (frame px) that are always solid (minimum size).
    pub rects: Vec<[f32; 4]>,
    /// ROI-sized, non-zero = cut out of the solid region (occlusion indent).
    pub exclude: Option<Vec<u8>>,
    /// Expected bounding box (x0, y0, x1, y1 inclusive, frame px) of the alpha; the fill
    /// patch is this plus a ring of surroundings.
    pub alpha_box: [u32; 4],
    /// None: the object is kept (not masked, not filled).
    pub fill: Option<GpuFill>,
    pub seed: u32,
}

/// The kernels (CubeCL). 2-D kernels run one unit per pixel of a `w` x `h` area, with
/// `ABSOLUTE_POS_X` / `ABSOLUTE_POS_Y` the pixel (16 x 16 units per cube). Patch buffers hold
/// 4 f32 per pixel (r, g, b, unused).
mod kernel {
    use cubecl::prelude::*;

    use crate::frame::kernel::byte_at;

    /// `buf[0..n] = value`.
    #[cube(launch)]
    pub fn fill_u32(buf: &mut [u32], value: u32, n: u32) {
        let i = ABSOLUTE_POS as u32;
        if i < n {
            buf[i as usize] = value;
        }
    }

    #[cube]
    fn seg_dist2(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
        let abx = bx - ax;
        let aby = by - ay;
        let l2 = abx * abx + aby * aby;
        let mut t = 0.0f32;
        if l2 > 0.0 {
            t = f32::clamp(((px - ax) * abx + (py - ay) * aby) / l2, 0.0, 1.0);
        }
        let dx = px - (ax + t * abx);
        let dy = py - (ay + t * aby);
        dx * dx + dy * dy
    }

    /// Region step 1, per ROI pixel: bit 0 = solid (inside a hull polygon, within its margin,
    /// or inside a minimum-size rectangle, and not excluded by the occlusion indent), bit 1 =
    /// core (inside a hull polygon). Pixel centres; polygons and rectangles in frame px.
    /// `polys`: (offset, count) per polygon, `margins` its margin; `verts`: x, y; `rects`:
    /// x0, y0, x1, y1.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn region(polys: &[u32], margins: &[f32], verts: &[f32], rects: &[f32], excl: &[u32], bits: &mut [u32], x0: u32, y0: u32, w: u32, h: u32, n_polys: u32, n_rects: u32, has_excl: u32) {
        let gx = ABSOLUTE_POS_X;
        let gy = ABSOLUTE_POS_Y;
        if gx >= w || gy >= h {
            terminate!();
        }
        let px = f32::cast_from(x0 + gx) + 0.5;
        let py = f32::cast_from(y0 + gy) + 0.5;
        let mut solid = false;
        let mut core = false;
        for k in 0..n_polys {
            let offset = polys[(2 * k) as usize];
            let count = polys[(2 * k + 1) as usize];
            let margin = margins[k as usize];
            let mut inside = false;
            let mut best = 3.4e38f32;
            for i in 0..count {
                let a = offset + i;
                let b = offset + (i + 1) % count;
                let ax = verts[(2 * a) as usize];
                let ay = verts[(2 * a + 1) as usize];
                let bx = verts[(2 * b) as usize];
                let by = verts[(2 * b + 1) as usize];
                if (ay <= py && by > py) || (by <= py && ay > py) {
                    let xi = ax + (py - ay) / (by - ay) * (bx - ax);
                    if xi <= px {
                        inside = !inside;
                    }
                }
                best = f32::min(best, seg_dist2(px, py, ax, ay, bx, by));
            }
            if inside {
                core = true;
                solid = true;
            } else if best <= margin * margin + 0.001 {
                solid = true;
            }
        }
        for r in 0..n_rects {
            let q = 4 * r;
            if px >= rects[q as usize] && px < rects[(q + 2) as usize] && py >= rects[(q + 1) as usize] && py < rects[(q + 3) as usize] {
                solid = true;
            }
        }
        let i = gy * w + gx;
        if has_excl != 0 && excl[i as usize] != 0 {
            solid = false;
        }
        let mut v = 0u32;
        if solid {
            v = 1;
        }
        if core {
            v |= 2;
        }
        bits[i as usize] = v;
    }

    /// Region step 2: alpha = 255 on solid pixels, else max(0, 1 - d / (feather + 1)) over the
    /// distance d to the nearest solid pixel centre (outward feather only), * 255 rounded.
    #[cube(launch)]
    pub fn alpha(bits: &[u32], alpha: &mut [u32], w: u32, h: u32, feather: f32) {
        let gx = ABSOLUTE_POS_X;
        let gy = ABSOLUTE_POS_Y;
        if gx >= w || gy >= h {
            terminate!();
        }
        let i = gy * w + gx;
        if (bits[i as usize] & 1) != 0 {
            alpha[i as usize] = 255;
        } else {
            let reach = feather + 1.0;
            let r = i32::cast_from(f32::ceil(reach));
            let mut best = 3.4e38f32;
            let wi = i32::cast_from(w);
            let hi = i32::cast_from(h);
            for dy in -r..r + 1 {
                for dx in -r..r + 1 {
                    let x = i32::cast_from(gx) + dx;
                    let y = i32::cast_from(gy) + dy;
                    if x >= 0 && y >= 0 && x < wi && y < hi {
                        if (bits[(u32::cast_from(y) * w + u32::cast_from(x)) as usize] & 1) != 0 {
                            best = f32::min(best, f32::cast_from(dx * dx + dy * dy));
                        }
                    }
                }
            }
            let a = f32::max(0.0, 1.0 - f32::sqrt(best) / reach);
            alpha[i as usize] = u32::cast_from(f32::floor(a * 255.0 + 0.5));
        }
    }

    /// Max-composites one object's ROI alpha into the full-frame mask (one u32 per pixel).
    #[cube(launch)]
    pub fn composite(alpha: &[u32], frame_mask: &[Atomic<u32>], x0: u32, y0: u32, w: u32, h: u32, frame_w: u32) {
        let gx = ABSOLUTE_POS_X;
        let gy = ABSOLUTE_POS_Y;
        if gx >= w || gy >= h {
            terminate!();
        }
        let a = alpha[(gy * w + gx) as usize];
        if a != 0 {
            frame_mask[((y0 + gy) * frame_w + x0 + gx) as usize].fetch_max(a);
        }
    }

    /// RGB bytes -> one u32 per pixel (r | g << 8 | b << 16): the working frame the fills
    /// write into (one word per pixel: no write races).
    #[cube(launch)]
    pub fn unpack(rgb: &[u32], px: &mut [u32], n: u32) {
        let i = ABSOLUTE_POS as u32;
        if i >= n {
            terminate!();
        }
        px[i as usize] = byte_at(rgb, 3 * i) | (byte_at(rgb, 3 * i + 1) << 8) | (byte_at(rgb, 3 * i + 2) << 16);
    }

    /// Working frame -> RGB bytes packed in words (mode 0), or a one-u32-per-pixel mask
    /// (0..255) -> 8-bit gray packed in words (mode 1). One unit per output word.
    #[cube(launch)]
    pub fn pack(px: &[u32], out: &mut [u32], n_bytes: u32, mode: u32) {
        let word = ABSOLUTE_POS as u32;
        if word * 4 >= n_bytes {
            terminate!();
        }
        let mut v = 0u32;
        for j in 0..4u32 {
            let k = word * 4 + j;
            if k < n_bytes {
                let b = if mode == 0 { (px[(k / 3) as usize] >> ((k % 3) * 8)) & 0xff } else { u32::min(px[k as usize], 255) };
                v |= b << (8 * j);
            }
        }
        out[word as usize] = v;
    }

    /// Working frame (one u32 per pixel, R | G << 8 | B << 16) -> opaque RGBA8 rows of
    /// `stride` words (a texture copy's row pitch). One unit per pixel.
    #[cube(launch)]
    pub fn to_rgba(px: &[u32], out: &mut [u32], w: u32, h: u32, stride: u32) {
        let x = ABSOLUTE_POS_X;
        let y = ABSOLUTE_POS_Y;
        if x >= w || y >= h {
            terminate!();
        }
        out[(y * stride + x) as usize] = px[(y * w + x) as usize] | 0xff000000u32;
    }

    /// Patch + ROI geometry of the fill kernels (frame px).
    #[derive(CubeLaunch, CubeType)]
    pub struct Patch {
        pub px0: u32,
        pub py0: u32,
        pub pw: u32,
        pub ph: u32,
        pub rx0: u32,
        pub ry0: u32,
        pub rw: u32,
        pub rh: u32,
        pub frame_w: u32,
    }

    #[cube]
    fn alpha_at(alpha: &[u32], p: &Patch, fx: u32, fy: u32) -> u32 {
        let mut a = 0u32;
        if fx >= p.rx0 && fy >= p.ry0 && fx < p.rx0 + p.rw && fy < p.ry0 + p.rh {
            a = alpha[((fy - p.ry0) * p.rw + fx - p.rx0) as usize];
        }
        a
    }

    /// Fill step 1: sum the colour of the patch pixels outside the mask -> sums = (r, g, b, n).
    #[cube(launch)]
    pub fn fill_mean(frame: &[u32], alpha: &[u32], sums: &[Atomic<u32>], p: &Patch) {
        let gx = ABSOLUTE_POS_X;
        let gy = ABSOLUTE_POS_Y;
        if gx >= p.pw || gy >= p.ph {
            terminate!();
        }
        let fx = p.px0 + gx;
        let fy = p.py0 + gy;
        if alpha_at(alpha, p, fx, fy) == 0 {
            let c = frame[(fy * p.frame_w + fx) as usize];
            sums[0].fetch_add(c & 0xff);
            sums[1].fetch_add((c >> 8) & 0xff);
            sums[2].fetch_add((c >> 16) & 0xff);
            sums[3].fetch_add(1u32);
        }
    }

    /// Fill step 2: the patch buffer the blur / inpaint works on: the surrounding mean colour
    /// on masked pixels (so the logo's own colours cannot leak), the frame elsewhere. mode 1
    /// (pixelate): the mean of each `block` x `block` block of the frame.
    #[cube(launch)]
    pub fn fill_init(frame: &[u32], alpha: &[u32], sums: &[u32], buf: &mut [f32], p: &Patch, mode: u32, block: u32) {
        let gx = ABSOLUTE_POS_X;
        let gy = ABSOLUTE_POS_Y;
        if gx >= p.pw || gy >= p.ph {
            terminate!();
        }
        let i = 4 * (gy * p.pw + gx);
        if mode == 1 {
            let bx = gx / block * block;
            let by = gy / block * block;
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut n = 0.0f32;
            for y in by..u32::min(by + block, p.ph) {
                for x in bx..u32::min(bx + block, p.pw) {
                    let c = frame[((p.py0 + y) * p.frame_w + p.px0 + x) as usize];
                    r += f32::cast_from(c & 0xff);
                    g += f32::cast_from((c >> 8) & 0xff);
                    b += f32::cast_from((c >> 16) & 0xff);
                    n += 1.0;
                }
            }
            buf[i as usize] = r / n;
            buf[(i + 1) as usize] = g / n;
            buf[(i + 2) as usize] = b / n;
            buf[(i + 3) as usize] = 0.0;
        } else {
            let fx = p.px0 + gx;
            let fy = p.py0 + gy;
            if alpha_at(alpha, p, fx, fy) != 0 {
                if sums[3] == 0 {
                    buf[i as usize] = 128.0;
                    buf[(i + 1) as usize] = 128.0;
                    buf[(i + 2) as usize] = 128.0;
                } else {
                    let n = f32::cast_from(sums[3]);
                    buf[i as usize] = f32::cast_from(sums[0]) / n;
                    buf[(i + 1) as usize] = f32::cast_from(sums[1]) / n;
                    buf[(i + 2) as usize] = f32::cast_from(sums[2]) / n;
                }
            } else {
                let c = frame[(fy * p.frame_w + fx) as usize];
                buf[i as usize] = f32::cast_from(c & 0xff);
                buf[(i + 1) as usize] = f32::cast_from((c >> 8) & 0xff);
                buf[(i + 2) as usize] = f32::cast_from((c >> 16) & 0xff);
            }
            buf[(i + 3) as usize] = 0.0;
        }
    }

    /// Patch-buffer index (first of 4 f32) of position `k` (clamped to the line) on `line`.
    #[cube]
    fn line_at(line: u32, k: i32, n: u32, w: u32, vertical: u32) -> u32 {
        let kk = u32::cast_from(i32::clamp(k, 0, i32::cast_from(n) - 1));
        let idx = if vertical == 0 { line * w + kk } else { kk * w + line };
        4 * idx
    }

    /// One box-blur pass (running sum, radius r, edges clamped) along rows (vertical = 0, one
    /// unit per row) or columns (vertical = 1, one per column).
    #[cube(launch)]
    pub fn box_pass(src: &[f32], dst: &mut [f32], w: u32, h: u32, r: u32, vertical: u32) {
        let line = ABSOLUTE_POS as u32;
        let mut n = w;
        let mut lines = h;
        if vertical != 0 {
            n = h;
            lines = w;
        }
        if line >= lines {
            terminate!();
        }
        let ri = i32::cast_from(r);
        let norm = f32::cast_from(2 * ri + 1);
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for i in -ri..ri + 1 {
            let s = line_at(line, i, n, w, vertical);
            a0 += src[s as usize];
            a1 += src[(s + 1) as usize];
            a2 += src[(s + 2) as usize];
            a3 += src[(s + 3) as usize];
        }
        for k in 0..n {
            let d = line_at(line, i32::cast_from(k), n, w, vertical);
            dst[d as usize] = a0 / norm;
            dst[(d + 1) as usize] = a1 / norm;
            dst[(d + 2) as usize] = a2 / norm;
            dst[(d + 3) as usize] = a3 / norm;
            let add = line_at(line, i32::cast_from(k) + ri + 1, n, w, vertical);
            let sub = line_at(line, i32::cast_from(k) - ri, n, w, vertical);
            a0 += src[add as usize] - src[sub as usize];
            a1 += src[(add + 1) as usize] - src[(sub + 1) as usize];
            a2 += src[(add + 2) as usize] - src[(sub + 2) as usize];
            a3 += src[(add + 3) as usize] - src[(sub + 3) as usize];
        }
    }

    /// One Jacobi diffusion step over the patch: masked pixels take the mean of their
    /// 4-neighbours (inside the patch), others keep their value.
    #[cube(launch)]
    pub fn inpaint_step(alpha: &[u32], src: &[f32], dst: &mut [f32], p: &Patch) {
        let gx = ABSOLUTE_POS_X;
        let gy = ABSOLUTE_POS_Y;
        if gx >= p.pw || gy >= p.ph {
            terminate!();
        }
        let i = gy * p.pw + gx;
        let a = alpha_at(alpha, p, p.px0 + gx, p.py0 + gy);
        for c in 0..4u32 {
            let o = (4 * i + c) as usize;
            if a == 0 {
                dst[o] = src[o];
            } else {
                let mut acc = 0.0f32;
                let mut k = 0.0f32;
                if gx > 0 {
                    acc += src[(4 * (i - 1) + c) as usize];
                    k += 1.0;
                }
                if gx + 1 < p.pw {
                    acc += src[(4 * (i + 1) + c) as usize];
                    k += 1.0;
                }
                if gy > 0 {
                    acc += src[(4 * (i - p.pw) + c) as usize];
                    k += 1.0;
                }
                if gy + 1 < p.ph {
                    acc += src[(4 * (i + p.pw) + c) as usize];
                    k += 1.0;
                }
                dst[o] = acc / k;
            }
        }
    }

    #[cube]
    fn hash(x: u32) -> u32 {
        let mut h = x;
        h ^= h >> 16;
        h *= 0x7feb352d;
        h ^= h >> 15;
        h *= 0x846ca68b;
        h ^= h >> 16;
        h
    }

    #[cube]
    fn gauss(seed: u32, i: u32) -> f32 {
        let a = hash(seed ^ hash(2 * i));
        let b = hash(seed ^ hash(2 * i + 1));
        let u1 = (f32::cast_from(a >> 8) + 1.0f32) / 16777217.0f32;
        let u2 = f32::cast_from(b >> 8) / 16777216.0f32;
        let r = (-2.0f32 * u1.ln()).sqrt();
        r * (6.2831853f32 * u2).cos()
    }

    /// Fill, last step: blend the fill colour into the working frame by alpha:
    /// out = round(fill * a + frame * (1 - a)). mode 0: fill = buffer + N(0, noise) (same
    /// noise for the 3 channels, hashed from seed and pixel); mode 1: fill = buffer; mode 2:
    /// solid rgb.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn fill_blend(alpha: &[u32], buf: &[f32], frame: &mut [u32], p: &Patch, mode: u32, seed: u32, solid: u32, noise: f32) {
        let gx = ABSOLUTE_POS_X;
        let gy = ABSOLUTE_POS_Y;
        if gx >= p.pw || gy >= p.ph {
            terminate!();
        }
        let fx = p.px0 + gx;
        let fy = p.py0 + gy;
        if fx >= p.rx0 && fy >= p.ry0 && fx < p.rx0 + p.rw && fy < p.ry0 + p.rh {
            let a = f32::cast_from(alpha[((fy - p.ry0) * p.rw + fx - p.rx0) as usize]) / 255.0;
            if a > 0.0 {
                let i = gy * p.pw + gx;
                let mut r = buf[(4 * i) as usize];
                let mut g = buf[(4 * i + 1) as usize];
                let mut b = buf[(4 * i + 2) as usize];
                if mode == 0 {
                    let n = gauss(seed, i) * noise;
                    r += n;
                    g += n;
                    b += n;
                } else if mode == 2 {
                    r = f32::cast_from(solid & 0xff);
                    g = f32::cast_from((solid >> 8) & 0xff);
                    b = f32::cast_from((solid >> 16) & 0xff);
                }
                let fi = (fy * p.frame_w + fx) as usize;
                let c = frame[fi];
                let or = u32::cast_from(f32::clamp(f32::floor(r * a + f32::cast_from(c & 0xff) * (1.0 - a) + 0.5), 0.0, 255.0));
                let og = u32::cast_from(f32::clamp(f32::floor(g * a + f32::cast_from((c >> 8) & 0xff) * (1.0 - a) + 0.5), 0.0, 255.0));
                let ob = u32::cast_from(f32::clamp(f32::floor(b * a + f32::cast_from((c >> 16) & 0xff) * (1.0 - a) + 0.5), 0.0, 255.0));
                frame[fi] = or | (og << 8) | (ob << 16);
            }
        }
    }
}

/// Units per cube side of the 2-D kernels.
const TILE: u32 = 16;
/// Units per cube of the 1-D kernels.
const UNITS: u32 = 256;

pub struct GpuMasker {
    ctx: Arc<GpuContext>,
    feather_px: f32,
}

impl GpuMasker {
    pub fn new(ctx: Arc<GpuContext>, feather_px: f32) -> GpuMasker {
        GpuMasker { ctx, feather_px }
    }

    /// Cube count and dim for a `w` x `h` 2-D kernel.
    fn grid2(w: u32, h: u32) -> (CubeCount, CubeDim) {
        (CubeCount::Static(w.div_ceil(TILE), h.div_ceil(TILE), 1), CubeDim::new_2d(TILE, TILE))
    }

    /// Cube count and dim for `units` units of a 1-D kernel.
    fn grid1(&self, units: u64) -> (CubeCount, CubeDim) {
        let dim = CubeDim::new_1d(UNITS);
        (cubecl::calculate_cube_count_elemwise(&self.ctx.client, units as usize, dim), dim)
    }

    /// `n` zeroed u32s.
    fn zeros(&self, n: u64) -> Handle {
        let h = self.ctx.alloc(n * 4);
        let (count, dim) = self.grid1(n);
        kernel::fill_u32::launch(&self.ctx.client, count, dim, self.ctx.arg(&h, n as usize), 0, n as u32);
        h
    }

    /// Queues region + feather for `job`: the ROI-sized alpha, one u32 per pixel.
    fn region(&self, job: &MaskJob) -> Result<Handle> {
        let [x0, y0, w, h] = job.roi;
        if w == 0 || h == 0 {
            bail!("mask job with an empty ROI");
        }
        let n = w as u64 * h as u64;
        let mut polys: Vec<u32> = Vec::new();
        let mut margins: Vec<f32> = Vec::new();
        let mut verts: Vec<f32> = Vec::new();
        for p in job.polys.iter().filter(|p| p.pts.len() >= 3) {
            polys.extend([(verts.len() / 2) as u32, p.pts.len() as u32]);
            margins.push(p.margin);
            verts.extend(p.pts.iter().flatten());
        }
        let excl: Vec<u32> = match &job.exclude {
            Some(e) if e.len() as u64 == n => e.iter().map(|&v| v as u32).collect(),
            Some(e) => bail!("exclusion mask has {} px, ROI {w}x{h}", e.len()),
            None => Vec::new(),
        };
        let rects: Vec<f32> = job.rects.iter().flatten().copied().collect();
        let c = &self.ctx;
        let n_polys = margins.len() as u32;
        // Empty arrays still get one element (the counts say none is used).
        let (polys_h, margins_h, verts_h, rects_h, excl_h) = (c.upload(&polys), c.upload(&margins), c.upload(&verts), c.upload(&rects), c.upload(&excl));
        let bits = c.alloc(n * 4);
        let (count, dim) = Self::grid2(w, h);
        kernel::region::launch(
            &c.client,
            count.clone(),
            dim,
            c.arg(&polys_h, polys.len().max(1)),
            c.arg(&margins_h, margins.len().max(1)),
            c.arg(&verts_h, verts.len().max(1)),
            c.arg(&rects_h, rects.len().max(1)),
            c.arg(&excl_h, excl.len().max(1)),
            c.arg(&bits, n as usize),
            x0,
            y0,
            w,
            h,
            n_polys,
            job.rects.len() as u32,
            job.exclude.is_some() as u32,
        );
        let alpha = c.alloc(n * 4);
        kernel::alpha::launch(&c.client, count, dim, c.arg(&bits, n as usize), c.arg(&alpha, n as usize), w, h, self.feather_px);
        Ok(alpha)
    }

    /// One object's ROI alpha, read back (tests, previews).
    pub fn region_alpha(&self, job: &MaskJob) -> Result<GrayImage> {
        let alpha = self.region(job)?;
        let [_, _, w, h] = job.roi;
        let a: Vec<u32> = self.ctx.read(&alpha, (w * h) as usize)?;
        Ok(GrayImage::from_raw(w, h, a.iter().map(|&v| v.min(255) as u8).collect()).expect("w x h"))
    }

    /// Fill patch: the alpha box plus a ring of surroundings, clipped to the frame.
    fn patch(job: &MaskJob, frame_w: u32, frame_h: u32) -> [u32; 4] {
        let ring = (job.roi[2].min(job.roi[3]) / 6).clamp(3, 32);
        let [ax0, ay0, ax1, ay1] = job.alpha_box;
        let (x0, y0) = (ax0.saturating_sub(ring), ay0.saturating_sub(ring));
        let (x1, y1) = ((ax1 + ring).min(frame_w - 1), (ay1 + ring).min(frame_h - 1));
        [x0, y0, x1.saturating_sub(x0) + 1, y1.saturating_sub(y0) + 1]
    }

    /// Queues the fill of one object into the working frame (one u32 per pixel).
    #[allow(clippy::too_many_arguments)]
    fn fill(&self, job: &MaskJob, fill: GpuFill, alpha: &Handle, frame_px: &Handle, frame_w: u32, frame_h: u32) -> Result<()> {
        let c = &self.ctx;
        let [px0, py0, pw, ph] = Self::patch(job, frame_w, frame_h);
        let [rx0, ry0, rw, rh] = job.roi;
        let n = pw as u64 * ph as u64;
        let n_frame = frame_w as usize * frame_h as usize;
        let n_alpha = (rw * rh) as usize;
        let (count, dim) = Self::grid2(pw, ph);
        let patch = || kernel::PatchLaunch::new(px0, py0, pw, ph, rx0, ry0, rw, rh, frame_w);
        // Inpaint falls back to the default blur over max_area_px (needs the alpha area).
        let fill = match fill {
            GpuFill::Inpaint { max_area_px } => {
                let a: Vec<u32> = c.read(alpha, n_alpha)?;
                if a.iter().filter(|&&v| v > 0).count() as u64 <= max_area_px {
                    fill
                } else {
                    GpuFill::BlurMean { radius_frac: 0.25, noise: 6.0 }
                }
            }
            f => f,
        };
        let buf = c.alloc(n * 16);
        let (mode_init, block) = match fill {
            GpuFill::Pixelate { block_frac } => (1, ((block_frac * pw.min(ph) as f32) as u32).max(4)),
            _ => (0, 1),
        };
        let sums = self.zeros(4);
        if mode_init == 0 {
            kernel::fill_mean::launch(&c.client, count.clone(), dim, c.arg(frame_px, n_frame), c.arg(alpha, n_alpha), c.arg(&sums, 4), patch());
        }
        kernel::fill_init::launch(&c.client, count.clone(), dim, c.arg(frame_px, n_frame), c.arg(alpha, n_alpha), c.arg(&sums, 4), c.arg(&buf, 4 * n as usize), patch(), mode_init, block);
        let (blend_mode, noise, solid, out) = match fill {
            GpuFill::BlurMean { radius_frac, noise } => {
                let r = ((radius_frac * pw.min(ph) as f32) as u32).max(3);
                let tmp = c.alloc(n * 16);
                for _ in 0..3 {
                    for (vertical, (src, dst)) in [(0u32, (&buf, &tmp)), (1, (&tmp, &buf))] {
                        let lines = if vertical == 0 { ph } else { pw };
                        // One unit per line, and a patch has only ~30-300 lines: small cubes spread
                        // those few long serial units over more compute units (256 would put a
                        // 200-line patch on one CU). 64 is the smallest size that fills an AMD
                        // wave64 / two NVIDIA warps. Larger sizes are valid (guarded), just slower.
                        kernel::box_pass::launch(&c.client, CubeCount::Static(lines.div_ceil(64), 1, 1), CubeDim::new_1d(64), c.arg(src, 4 * n as usize), c.arg(dst, 4 * n as usize), pw, ph, r, vertical);
                    }
                }
                (0, noise, 0, buf)
            }
            GpuFill::Pixelate { .. } => (1, 0.0, 0, buf),
            GpuFill::Solid { rgb } => (2, 0.0, rgb[0] as u32 | (rgb[1] as u32) << 8 | (rgb[2] as u32) << 16, buf),
            GpuFill::Inpaint { .. } => {
                let tmp = c.alloc(n * 16);
                let iters = pw.max(ph).clamp(20, 200);
                for i in 0..iters {
                    let (src, dst) = if i % 2 == 0 { (&buf, &tmp) } else { (&tmp, &buf) };
                    kernel::inpaint_step::launch(&c.client, count.clone(), dim, c.arg(alpha, n_alpha), c.arg(src, 4 * n as usize), c.arg(dst, 4 * n as usize), patch());
                }
                // The last step wrote `tmp` when the count is odd.
                (1, 0.0, 0, if iters % 2 == 1 { tmp } else { buf })
            }
        };
        kernel::fill_blend::launch(&c.client, count, dim, c.arg(alpha, n_alpha), c.arg(&out, 4 * n as usize), c.arg(frame_px, n_frame), patch(), blend_mode, job.seed, solid, noise);
        Ok(())
    }

    /// Compiles every mask and fill kernel (one small job per fill mode). Blocking.
    pub fn warm_up(&self) -> Result<()> {
        let (w, h) = (64u32, 64u32);
        let frame = GpuRgb { w, h, buf: self.ctx.upload_bytes(&vec![100u8; (3 * w * h) as usize]) };
        let poly = MaskPoly { pts: vec![[20.0, 20.0], [40.0, 20.0], [40.0, 40.0], [20.0, 40.0]], margin: 2.0 };
        let fills = [GpuFill::BlurMean { radius_frac: 0.25, noise: 6.0 }, GpuFill::Pixelate { block_frac: 0.2 }, GpuFill::Solid { rgb: [0, 0, 0] }, GpuFill::Inpaint { max_area_px: 1 << 20 }];
        let jobs: Vec<MaskJob> = fills
            .iter()
            .map(|&f| MaskJob { roi: [10, 10, 40, 40], polys: vec![poly.clone()], rects: vec![[22.0, 22.0, 30.0, 30.0]], exclude: Some(vec![0; 1600]), alpha_box: [18, 18, 42, 42], fill: Some(f), seed: 1 })
            .collect();
        self.render(&frame, &jobs, true)?;
        Ok(())
    }

    /// Masks (and fills, where `fill` is set) every job on `frame`; returns the full-frame
    /// mask and, if `want_frame`, the filled frame. Jobs are filled in order, each seeing the
    /// previous fills. Jobs without a fill are kept: not masked, not filled.
    pub fn render(&self, frame: &GpuRgb, jobs: &[MaskJob], want_frame: bool) -> Result<(GrayImage, Option<RgbImage>)> {
        self.run(frame.w, frame.h, Some(frame), jobs, want_frame)
    }

    /// The full-frame mask of every job (fills ignored, every job masked): ground truth and
    /// previews.
    pub fn masks_only(&self, w: u32, h: u32, jobs: &[MaskJob]) -> Result<GrayImage> {
        Ok(self.run(w, h, None, jobs, false)?.0)
    }

    /// [`GpuMasker::render`] without any read-back (the browser): the filled frame as RGBA8
    /// rows of `stride` bytes (`4 w` rounded up to 256, opaque alpha), ready for a
    /// buffer-to-texture copy (see `GpuContext::present`). Returns the buffer and the stride.
    pub fn render_rgba(&self, frame: &GpuRgb, jobs: &[MaskJob]) -> Result<(Handle, u32)> {
        let (w, h) = (frame.w, frame.h);
        let (_, px) = self.queue(w, h, Some(frame), jobs)?;
        let px = px.expect("a frame was given");
        let c = &self.ctx;
        let stride = (4 * w).next_multiple_of(256);
        let out = c.alloc(stride as u64 * h as u64);
        let (count, dim) = Self::grid2(w, h);
        let n = w as usize * h as usize;
        kernel::to_rgba::launch(&c.client, count, dim, c.arg(&px, n), c.arg(&out, (stride / 4 * h) as usize), w, h, stride / 4);
        Ok((out, stride))
    }

    /// Queues the masks (and fills) of `jobs`: the full-frame mask (one u32 per pixel) and,
    /// with a frame, the filled working frame (one u32 per pixel).
    fn queue(&self, w: u32, h: u32, frame: Option<&GpuRgb>, jobs: &[MaskJob]) -> Result<(Handle, Option<Handle>)> {
        let c = &self.ctx;
        let n = w as u64 * h as u64;
        let frame_px = frame.map(|f| {
            let px = c.alloc(n * 4);
            let (count, dim) = self.grid1(n);
            kernel::unpack::launch(&c.client, count, dim, c.arg(&f.buf, f.words() as usize), c.arg(&px, n as usize), n as u32);
            px
        });
        let mask = self.zeros(n);
        for job in jobs {
            if frame.is_some() && job.fill.is_none() {
                continue;
            }
            let [x0, y0, rw, rh] = job.roi;
            if x0 + rw > w || y0 + rh > h {
                bail!("mask ROI {:?} outside the {w}x{h} frame", job.roi);
            }
            let alpha = self.region(job)?;
            let (count, dim) = Self::grid2(rw, rh);
            kernel::composite::launch(&c.client, count, dim, c.arg(&alpha, (rw * rh) as usize), c.arg(&mask, n as usize), x0, y0, rw, rh, w);
            let (Some(px), Some(fill)) = (&frame_px, job.fill) else { continue };
            self.fill(job, fill, &alpha, px, w, h)?;
        }
        Ok((mask, frame_px))
    }

    fn run(&self, w: u32, h: u32, frame: Option<&GpuRgb>, jobs: &[MaskJob], want_frame: bool) -> Result<(GrayImage, Option<RgbImage>)> {
        let c = &self.ctx;
        let n = w as u64 * h as u64;
        let (mask, frame_px) = self.queue(w, h, frame, jobs)?;
        let mask_words = n.div_ceil(4);
        let mask_u8 = c.alloc(mask_words * 4);
        let (count, dim) = self.grid1(mask_words);
        kernel::pack::launch(&c.client, count, dim, c.arg(&mask, n as usize), c.arg(&mask_u8, mask_words as usize), n as u32, 1);
        let rgb_out = match (&frame_px, want_frame) {
            (Some(px), true) => {
                let words = (3 * n).div_ceil(4);
                let out = c.alloc(words * 4);
                let (count, dim) = self.grid1(words);
                kernel::pack::launch(&c.client, count, dim, c.arg(px, n as usize), c.arg(&out, words as usize), (3 * n) as u32, 0);
                Some(out)
            }
            _ => None,
        };
        let raw: Vec<u8> = c.read(&mask_u8, n as usize)?;
        let mask_img = GrayImage::from_raw(w, h, raw).expect("w x h");
        let frame_img = match rgb_out {
            Some(buf) => Some(RgbImage::from_raw(w, h, c.read(&buf, 3 * n as usize)?).expect("w x h x 3")),
            None => None,
        };
        Ok((mask_img, frame_img))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::GpuFrameOps;
    use image::Rgb;

    fn ctx() -> Arc<GpuContext> {
        Arc::new(GpuContext::new().expect("GPU adapter"))
    }

    /// Axis-aligned square [x0, x0 + s) x [y0, y0 + s) with `margin`.
    fn square(x0: f32, y0: f32, s: f32, margin: f32) -> MaskPoly {
        MaskPoly { pts: vec![[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]], margin }
    }

    fn job(roi: [u32; 4], polys: Vec<MaskPoly>, fill: Option<GpuFill>) -> MaskJob {
        let [x0, y0, w, h] = roi;
        MaskJob { roi, polys, rects: Vec::new(), exclude: None, alpha_box: [x0, y0, x0 + w - 1, y0 + h - 1], fill, seed: 1 }
    }

    #[test]
    fn region_margin_and_outward_feather() {
        // 200 px square at (100, 100), margin 12, feather 1.5 (ramp over 2.5 px).
        let m = GpuMasker::new(ctx(), 1.5);
        let j = job([60, 60, 300, 300], vec![square(100.0, 100.0, 200.0, 12.0)], None);
        let a = m.region_alpha(&j).unwrap();
        let at = |x: u32, y: u32| a.get_pixel(x - 60, y - 60)[0];
        assert_eq!(at(150, 150), 255, "inside");
        // Pixel centre 11.5 px left of the edge is within the margin; 16.5 px is outside the
        // margin and the feather.
        assert_eq!(at(100 - 12, 200), 255);
        assert_eq!(at(100 - 17, 200), 0);
        // Solid ends at x = 88 (centre 11.5 px out); 1 and 2 px past it: 1 - d / 2.5.
        assert_eq!(at(100 - 13, 200), (0.6f32 * 255.0).round() as u8);
        assert_eq!(at(100 - 14, 200), (0.2f32 * 255.0).round() as u8);
    }

    #[test]
    fn min_size_rects_and_exclusion() {
        let m = GpuMasker::new(ctx(), 1.5);
        // A tiny polygon plus an 8x8 rect; exclusion removes the rect's left half.
        let mut j = job([0, 0, 20, 20], vec![square(9.0, 9.0, 0.5, 0.0)], None);
        j.rects = vec![[5.0, 5.0, 13.0, 13.0]];
        let a = m.region_alpha(&j).unwrap();
        assert!((5..13).all(|y| (5..13).all(|x| a.get_pixel(x, y)[0] == 255)));
        let mut ex = vec![0u8; 400];
        for y in 0..20 {
            for x in 0..9 {
                ex[y * 20 + x] = 255;
            }
        }
        j.exclude = Some(ex);
        let a = m.region_alpha(&j).unwrap();
        // Columns < 9 are cut out; they only keep the outward feather of what is left
        // (solid from x = 9): 1 px away -> 0.6, 3 px away -> 0.
        assert_eq!(a.get_pixel(10, 8)[0], 255);
        assert_eq!(a.get_pixel(8, 8)[0], (0.6f32 * 255.0).round() as u8);
        assert_eq!(a.get_pixel(6, 8)[0], 0);
    }

    #[test]
    fn fills_replace_the_logo_without_leaking_its_colour() {
        // Grey frame with a red 40x40 logo at (40, 40); region covers it with margin 5.
        let mut img = RgbImage::from_pixel(120, 120, Rgb([100, 110, 120]));
        for y in 40..80 {
            for x in 40..80 {
                img.put_pixel(x, y, Rgb([250, 0, 0]));
            }
        }
        let c = ctx();
        let ops = GpuFrameOps::new(c.clone());
        let m = GpuMasker::new(c, 1.5);
        let frame = ops.upload_rgb(&img);
        let roi = [25, 25, 70, 70];
        for fill in [GpuFill::BlurMean { radius_frac: 0.25, noise: 0.0 }, GpuFill::Inpaint { max_area_px: 100_000 }, GpuFill::Pixelate { block_frac: 0.08 }, GpuFill::Solid { rgb: [0, 0, 0] }] {
            let mut j = job(roi, vec![square(40.0, 40.0, 40.0, 5.0)], Some(fill));
            j.alpha_box = [33, 33, 86, 86];
            let (mask, out) = m.render(&frame, &[j], true).unwrap();
            let out = out.unwrap();
            assert_eq!(mask.get_pixel(60, 60)[0], 255);
            assert_eq!(mask.get_pixel(5, 5)[0], 0);
            assert_eq!(out.get_pixel(5, 5), &Rgb([100, 110, 120]), "{fill:?}: outside unchanged");
            let p = out.get_pixel(60, 60);
            match fill {
                // Surround-only fills: exactly the background colour (no noise).
                GpuFill::BlurMean { .. } | GpuFill::Inpaint { .. } => assert_eq!(p, &Rgb([100, 110, 120]), "{fill:?}"),
                GpuFill::Solid { .. } => assert_eq!(p, &Rgb([0, 0, 0])),
                // Pixelate averages the frame itself (documented colour leak): blocky output.
                GpuFill::Pixelate { .. } => {
                    let mut colours: Vec<[u8; 3]> = (30..90).flat_map(|y| (30..90).map(move |x| (x, y))).map(|(x, y)| out.get_pixel(x, y).0).collect();
                    colours.sort();
                    colours.dedup();
                    assert!(colours.len() < 120, "{} distinct colours", colours.len());
                }
            }
        }
    }

    #[test]
    fn masks_composite_by_max_and_kept_objects_are_untouched() {
        let c = ctx();
        let ops = GpuFrameOps::new(c.clone());
        let m = GpuMasker::new(c, 1.5);
        let img = RgbImage::from_pixel(64, 32, Rgb([10, 20, 30]));
        let frame = ops.upload_rgb(&img);
        let a = job([0, 0, 32, 32], vec![square(4.0, 4.0, 10.0, 2.0)], Some(GpuFill::Solid { rgb: [200, 200, 200] }));
        let b = job([16, 0, 48, 32], vec![square(12.0, 4.0, 30.0, 2.0)], Some(GpuFill::Solid { rgb: [200, 200, 200] }));
        let kept = job([0, 0, 64, 32], vec![square(50.0, 20.0, 8.0, 2.0)], None);
        let (mask, out) = m.render(&frame, &[a, b, kept], true).unwrap();
        let out = out.unwrap();
        assert_eq!(mask.get_pixel(13, 8)[0], 255, "overlap of a and b");
        assert_eq!(mask.get_pixel(54, 24)[0], 0, "kept object is not masked");
        assert_eq!(out.get_pixel(54, 24), &Rgb([10, 20, 30]));
        assert_eq!(out.get_pixel(30, 8), &Rgb([200, 200, 200]));
    }
}

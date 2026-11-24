//! GPU-resident frames: the RGB frame is uploaded once, and grayscale, area downscales and the
//! segmenter's input are derived on the GPU without host round trips. Gray images stay packed 4
//! pixels per u32 word, and are only read back where a CPU stage still needs them.
//!
//! Raw frames in any [`PixelFormat`] (`upload_frame`) are uploaded as their planes' raw bytes
//! (stride and all) and converted to the packed RGB layout in one kernel ([`kernel::convert`]);
//! tightly packed RGB8 is copied straight in.
//!
//! The kernels are CubeCL kernels on the context's client; launches are queued in order with
//! everything else on that client (Burn's work included) and need no explicit submission.

use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use cubecl::prelude::*;
use cubecl::server::Handle;
use image::{GrayImage, RgbImage};

use brandmask_core::frame::{FrameRef, PixelFormat, YuvColor, YuvRange};

use crate::context::GpuContext;

/// An RGB frame on the GPU (3 bytes per pixel, packed in u32 words).
pub struct GpuRgb {
    pub w: u32,
    pub h: u32,
    pub buf: Handle,
}

/// An 8-bit gray image on the GPU, 4 pixels per u32 word over the flat pixel index.
pub struct GpuGray {
    pub w: u32,
    pub h: u32,
    pub buf: Handle,
}

impl GpuGray {
    pub fn words(&self) -> u64 {
        (self.w as u64 * self.h as u64).div_ceil(4)
    }
}

impl GpuRgb {
    pub fn words(&self) -> u64 {
        (3 * self.w as u64 * self.h as u64).div_ceil(4)
    }
}

/// The kernels (CubeCL). Byte `k` of a packed buffer is bits `8 (k & 3)` of word `k >> 2`.
pub mod kernel {
    use cubecl::prelude::*;

    #[cube]
    pub fn byte_at(buf: &[u32], k: u32) -> u32 {
        (buf[(k >> 2) as usize] >> ((k & 3) * 8)) & 0xff
    }

    #[cube]
    pub fn to8(v: f32) -> u32 {
        u32::cast_from(f32::clamp(f32::floor(v + 0.5), 0.0, 255.0))
    }

    /// RGB -> gray packed 4 px per word: round(0.299 R + 0.587 G + 0.114 B). One unit per
    /// output word.
    #[cube(launch)]
    pub fn rgb_gray(rgb: &[u32], gray: &mut [u32], n: u32) {
        let word = ABSOLUTE_POS as u32;
        if word * 4 >= n {
            terminate!();
        }
        let mut out = 0u32;
        for j in 0..4u32 {
            let p = word * 4 + j;
            if p < n {
                let l = 0.299 * f32::cast_from(byte_at(rgb, 3 * p)) + 0.587 * f32::cast_from(byte_at(rgb, 3 * p + 1)) + 0.114 * f32::cast_from(byte_at(rgb, 3 * p + 2));
                out |= to8(l) << (8 * j);
            }
        }
        gray[word as usize] = out;
    }

    /// Area-average resample (fractional box weights, like PIL's Image.BOX) of the `sw` x `sh`
    /// crop at (x0, y0) of a packed gray image to `dw` x `dh`, packed. A 1:1 box is an exact
    /// copy. One unit per output word.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn gray_box(src: &[u32], dst: &mut [u32], src_w: u32, x0: u32, y0: u32, sw: u32, sh: u32, dw: u32, dh: u32) {
        let word = ABSOLUTE_POS as u32;
        let n = dw * dh;
        if word * 4 >= n {
            terminate!();
        }
        let sx = f32::cast_from(sw) / f32::cast_from(dw);
        let sy = f32::cast_from(sh) / f32::cast_from(dh);
        let mut out = 0u32;
        for j in 0..4u32 {
            let p = word * 4 + j;
            if p < n {
                let ox = p % dw;
                let oy = p / dw;
                let ax = f32::cast_from(ox) * sx;
                let bx = f32::cast_from(ox + 1) * sx;
                let ay = f32::cast_from(oy) * sy;
                let by = f32::cast_from(oy + 1) * sy;
                let x_first = u32::cast_from(f32::floor(ax));
                let x_last = u32::min(u32::cast_from(f32::ceil(bx)), sw);
                let y_first = u32::cast_from(f32::floor(ay));
                let y_last = u32::min(u32::cast_from(f32::ceil(by)), sh);
                let mut acc = 0.0f32;
                for y in y_first..y_last {
                    let wy = f32::min(by, f32::cast_from(y + 1)) - f32::max(ay, f32::cast_from(y));
                    let mut row = 0.0f32;
                    for x in x_first..x_last {
                        let i = (y0 + y) * src_w + x0 + x;
                        row += (f32::min(bx, f32::cast_from(x + 1)) - f32::max(ax, f32::cast_from(x))) * f32::cast_from(byte_at(src, i));
                    }
                    acc += wy * row;
                }
                // Round half up; division may be off by a few ULP, so an exact .5 can come out
                // a hair below (it did on AMD): the 1e-4 nudge makes ties round up everywhere.
                let v = u32::cast_from(f32::clamp(f32::floor(acc / (sx * sy) + 0.5 + 0.0001), 0.0, 255.0));
                out |= v << (8 * j);
            }
        }
        dst[word as usize] = out;
    }

    /// RGB frame -> planar f32 (CHW) `pw` x `ph` per plane: the frame area-averaged to
    /// `dw` x `dh` (fractional box weights), each value * scale + shift; rows and columns past
    /// `dw` x `dh` are 0. One unit per output pixel.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn rgb_box_chw(rgb: &[u32], dst: &mut [f32], sw: u32, sh: u32, dw: u32, dh: u32, pw: u32, ph: u32, scale: f32, shift: f32) {
        let i = ABSOLUTE_POS as u32;
        let n = pw * ph;
        if i >= n {
            terminate!();
        }
        let ox = i % pw;
        let oy = i / pw;
        let mut r = 0.0f32;
        let mut g = 0.0f32;
        let mut b = 0.0f32;
        if ox < dw && oy < dh {
            let sx = f32::cast_from(sw) / f32::cast_from(dw);
            let sy = f32::cast_from(sh) / f32::cast_from(dh);
            let ax = f32::cast_from(ox) * sx;
            let bx = f32::cast_from(ox + 1) * sx;
            let ay = f32::cast_from(oy) * sy;
            let by = f32::cast_from(oy + 1) * sy;
            let y_last = u32::min(u32::cast_from(f32::ceil(by)), sh);
            let x_last = u32::min(u32::cast_from(f32::ceil(bx)), sw);
            for y in u32::cast_from(f32::floor(ay))..y_last {
                let wy = f32::min(by, f32::cast_from(y + 1)) - f32::max(ay, f32::cast_from(y));
                for x in u32::cast_from(f32::floor(ax))..x_last {
                    let wgt = wy * (f32::min(bx, f32::cast_from(x + 1)) - f32::max(ax, f32::cast_from(x)));
                    let k = 3 * (y * sw + x);
                    r += wgt * f32::cast_from(byte_at(rgb, k));
                    g += wgt * f32::cast_from(byte_at(rgb, k + 1));
                    b += wgt * f32::cast_from(byte_at(rgb, k + 2));
                }
            }
            let area = sx * sy;
            r = (r / area) * scale + shift;
            g = (g / area) * scale + shift;
            b = (b / area) * scale + shift;
        }
        dst[i as usize] = r;
        dst[(n + i) as usize] = g;
        dst[(2 * n + i) as usize] = b;
    }

    /// Frame layout and colour constants of [`convert`].
    #[derive(CubeLaunch, CubeType)]
    pub struct ConvertParams {
        pub w: u32,
        pub n: u32,
        pub words: u32,
        /// 0 packed RGB-ish (`bpp` bytes per pixel, R at `r_idx`, G at 1, B at `b_idx`),
        /// 1 gray, 2 NV12, 3 planar YUV with chroma subsampled 2^sx x 2^sy.
        pub kind: u32,
        pub bpp: u32,
        pub r_idx: u32,
        pub b_idx: u32,
        pub sx: u32,
        pub sy: u32,
        pub off0: u32,
        pub off1: u32,
        pub off2: u32,
        pub s0: u32,
        pub s1: u32,
        pub s2: u32,
        pub y_off: f32,
        pub y_scale: f32,
        pub c_scale: f32,
        pub rv: f32,
        pub gu: f32,
        pub gv: f32,
        pub bu: f32,
    }

    /// Channel `ch` (0 R, 1 G, 2 B) of the YUV pixel (y, u, v): R = Y' + rv Cr,
    /// G = Y' - gu Cb - gv Cr, B = Y' + bu Cb with Y' = (Y - y_off) y_scale,
    /// Cb = (U - 128) c_scale, Cr = (V - 128) c_scale.
    #[cube]
    fn yuv_ch(p: &ConvertParams, y: u32, u: u32, v: u32, ch: u32) -> u32 {
        let l = (f32::cast_from(y) - p.y_off) * p.y_scale;
        let cb = (f32::cast_from(u) - 128.0) * p.c_scale;
        let cr = (f32::cast_from(v) - 128.0) * p.c_scale;
        if ch == 0 {
            to8(l + p.rv * cr)
        } else if ch == 1 {
            to8(l - p.gu * cb - p.gv * cr)
        } else {
            to8(l + p.bu * cb)
        }
    }

    /// Channel `ch` of pixel `px` (chroma nearest-neighbour).
    #[cube]
    fn pixel_ch(src: &[u32], p: &ConvertParams, px: u32, ch: u32) -> u32 {
        let x = px % p.w;
        let y = px / p.w;
        if p.kind == 0 {
            let b = p.off0 + y * p.s0 + x * p.bpp;
            let idx = if ch == 0 {
                p.r_idx
            } else if ch == 2 {
                p.b_idx
            } else {
                1u32
            };
            byte_at(src, b + idx)
        } else if p.kind == 1 {
            byte_at(src, p.off0 + y * p.s0 + x)
        } else if p.kind == 2 {
            let c = p.off1 + (y >> 1) * p.s1 + (x >> 1) * 2;
            yuv_ch(p, byte_at(src, p.off0 + y * p.s0 + x), byte_at(src, c), byte_at(src, c + 1), ch)
        } else {
            let cx = x >> p.sx;
            let cy = y >> p.sy;
            yuv_ch(p, byte_at(src, p.off0 + y * p.s0 + x), byte_at(src, p.off1 + cy * p.s1 + cx), byte_at(src, p.off2 + cy * p.s2 + cx), ch)
        }
    }

    /// Raw frame -> packed RGB. One unit per 4 pixels = 3 output words, so every word is
    /// written by exactly one unit (bytes past the last pixel are 0).
    #[cube(launch)]
    pub fn convert(src: &[u32], rgb: &mut [u32], p: &ConvertParams) {
        let q = ABSOLUTE_POS as u32;
        let p0 = q * 4;
        if p0 >= p.n {
            terminate!();
        }
        for k in 0..3u32 {
            let wi = 3 * q + k;
            if wi < p.words {
                let mut word = 0u32;
                for b in 0..4u32 {
                    // output byte 4k + b = channel (4k + b) % 3 of pixel p0 + (4k + b) / 3
                    let byte = 4 * k + b;
                    let px = p0 + byte / 3;
                    if px < p.n {
                        word |= pixel_ch(src, p, px, byte % 3) << (8 * b);
                    }
                }
                rgb[wi as usize] = word;
            }
        }
    }
}

/// The converter's coefficients for `color` (0..255 units).
fn yuv_coefficients(color: YuvColor) -> [f32; 7] {
    let (kr, kb) = color.matrix.kr_kb();
    let kg = 1.0 - kr - kb;
    let (y_off, y_scale, c_scale) = match color.range {
        YuvRange::Limited => (16.0, 255.0 / 219.0, 255.0 / 224.0),
        YuvRange::Full => (0.0, 1.0, 1.0),
    };
    [y_off as f32, y_scale as f32, c_scale as f32, (2.0 * (1.0 - kr)) as f32, (2.0 * kb * (1.0 - kb) / kg) as f32, (2.0 * kr * (1.0 - kr) / kg) as f32, (2.0 * (1.0 - kb)) as f32]
}

/// Bytes of plane `i` the converter reads: full strides, then the last row's pixel bytes.
fn plane_extent(f: &FrameRef, i: usize) -> usize {
    let (row, rows) = f.format().plane_size(i, f.width(), f.height());
    f.planes()[i].stride * (rows - 1) + row
}

/// Units per cube of the 1-D kernels.
const CUBE_UNITS: u32 = 256;

/// The frame kernels on one context.
pub struct GpuFrameOps {
    ctx: Arc<GpuContext>,
}

impl GpuFrameOps {
    pub fn new(ctx: Arc<GpuContext>) -> GpuFrameOps {
        GpuFrameOps { ctx }
    }

    pub fn ctx(&self) -> &Arc<GpuContext> {
        &self.ctx
    }

    /// Cube count and dim for `units` units of a 1-D kernel (`ABSOLUTE_POS` = unit index).
    pub(crate) fn grid(&self, units: u64) -> (CubeCount, CubeDim) {
        let dim = CubeDim::new_1d(CUBE_UNITS);
        (cubecl::calculate_cube_count_elemwise(&self.ctx.client, units as usize, dim), dim)
    }

    /// Uploads the frame (the only host -> GPU copy of a frame's pixels).
    pub fn upload_rgb(&self, img: &RgbImage) -> GpuRgb {
        GpuRgb { w: img.width(), h: img.height(), buf: self.ctx.upload_bytes(img.as_raw()) }
    }

    /// Uploads a raw frame in any [`PixelFormat`] and converts it to RGB on the GPU. Tightly
    /// packed RGB8 is uploaded as is (no kernel). Every other layout -- padded or odd strides,
    /// BGR, alpha, gray, NV12, I420, I444 -- uploads each plane's bytes as they are (from the
    /// first row to the end of the last row's pixels, at a 4-byte aligned offset in one
    /// buffer) and one kernel unpacks them; YUV uses the frame's matrix and range.
    pub fn upload_frame(&self, f: &FrameRef) -> Result<GpuRgb> {
        let (w, h) = (f.width(), f.height());
        let n = w as u64 * h as u64;
        ensure!(3 * n <= u32::MAX as u64, "{w}x{h} RGB frame too large");
        if f.is_tight_rgb8() {
            return Ok(GpuRgb { w, h, buf: self.ctx.upload_bytes(f.planes()[0].data) });
        }
        let mut off = [0u32; 3];
        let mut stride = [0u32; 3];
        let mut raw: Vec<u8> = Vec::new();
        for (i, plane) in f.planes().iter().enumerate() {
            off[i] = raw.len() as u32;
            stride[i] = plane.stride as u32;
            raw.extend_from_slice(&plane.data[..plane_extent(f, i)]);
            raw.resize(raw.len().next_multiple_of(4), 0);
        }
        ensure!(raw.len() as u64 <= u32::MAX as u64, "{w}x{h} {} frame too large", f.format());
        let src = self.ctx.upload_bytes(&raw);
        Ok(self.convert(&src, raw.len().div_ceil(4), w, h, f.format(), f.color(), off, stride))
    }

    /// Browser only: a frame the browser holds (a `<video>`'s current frame, a `VideoFrame`, an
    /// `ImageBitmap`, a canvas) as a GPU RGB frame, the pixels never passing through the CPU
    /// ([`GpuContext::upload_external`], then the RGBA convert kernel of
    /// [`GpuFrameOps::upload_frame`]). The source must be readable (not cross-origin tainted).
    #[cfg(target_family = "wasm")]
    pub fn upload_external(&self, source: wgpu::ExternalImageSource) -> Result<GpuRgb> {
        let (src, (w, h), stride) = self.ctx.upload_external(source)?;
        ensure!(3 * w as u64 * h as u64 <= u32::MAX as u64, "{w}x{h} RGB frame too large");
        let words = (stride as usize * h as usize).div_ceil(4);
        Ok(self.convert(&src, words, w, h, PixelFormat::Rgba8, YuvColor::BT709_LIMITED, [0; 3], [stride, 0, 0]))
    }

    /// The convert kernel: `src` (`src_words` words) holds the planes of a `w` x `h` frame in
    /// `format` at byte offsets `off` with row strides `stride` -> packed RGB.
    #[allow(clippy::too_many_arguments)]
    fn convert(&self, src: &Handle, src_words: usize, w: u32, h: u32, format: PixelFormat, color: YuvColor, off: [u32; 3], stride: [u32; 3]) -> GpuRgb {
        let n = w as u64 * h as u64;
        let (kind, bpp, r_idx, b_idx, sx, sy) = match format {
            PixelFormat::Rgb8 => (0, 3, 0, 2, 0, 0),
            PixelFormat::Bgr8 => (0, 3, 2, 0, 0, 0),
            PixelFormat::Rgba8 => (0, 4, 0, 2, 0, 0),
            PixelFormat::Bgra8 => (0, 4, 2, 0, 0, 0),
            PixelFormat::Gray8 => (1, 1, 0, 0, 0, 0),
            PixelFormat::Nv12 => (2, 1, 0, 0, 1, 1),
            PixelFormat::I420 => (3, 1, 0, 0, 1, 1),
            PixelFormat::I444 => (3, 1, 0, 0, 0, 0),
        };
        let words = (3 * n).div_ceil(4);
        let [y_off, y_scale, c_scale, rv, gu, gv, bu] = yuv_coefficients(color);
        let out = GpuRgb { w, h, buf: self.ctx.alloc(words * 4) };
        let (count, dim) = self.grid(n.div_ceil(4));
        let params = kernel::ConvertParamsLaunch::new(
            w, n as u32, words as u32, kind, bpp, r_idx, b_idx, sx, sy, off[0], off[1], off[2], stride[0], stride[1], stride[2], y_off, y_scale, c_scale, rv, gu, gv, bu,
        );
        kernel::convert::launch(&self.ctx.client, count, dim, self.ctx.arg(src, src_words), self.ctx.arg(&out.buf, words as usize), params);
        out
    }

    /// Reads the RGB frame back to the host (blocking). One `3 w h`-byte download: 11 MB at
    /// 2560x1440.
    pub fn read_rgb(&self, rgb: &GpuRgb) -> Result<RgbImage> {
        let raw: Vec<u8> = self.ctx.read(&rgb.buf, 3 * rgb.w as usize * rgb.h as usize)?;
        Ok(RgbImage::from_raw(rgb.w, rgb.h, raw).expect("3 w h bytes"))
    }

    /// Uploads a host gray image (tests, and CPU-produced images).
    pub fn upload_gray(&self, img: &GrayImage) -> GpuGray {
        GpuGray { w: img.width(), h: img.height(), buf: self.ctx.upload_bytes(img.as_raw()) }
    }

    /// round(0.299 R + 0.587 G + 0.114 B).
    pub fn gray(&self, rgb: &GpuRgb) -> GpuGray {
        let n = rgb.w * rgb.h;
        let out = GpuGray { w: rgb.w, h: rgb.h, buf: self.ctx.alloc((n as u64).div_ceil(4) * 4) };
        let (count, dim) = self.grid(out.words());
        kernel::rgb_gray::launch(&self.ctx.client, count, dim, self.ctx.arg(&rgb.buf, rgb.words() as usize), self.ctx.arg(&out.buf, out.words() as usize), n);
        out
    }

    /// Area-average resample of the `sw` x `sh` crop at (x0, y0) of `src` to `dw` x `dh`
    /// (an exact copy when the sizes match).
    #[allow(clippy::too_many_arguments)]
    pub fn resample(&self, src: &GpuGray, x0: u32, y0: u32, sw: u32, sh: u32, dw: u32, dh: u32) -> Result<GpuGray> {
        if sw == 0 || sh == 0 || dw == 0 || dh == 0 || x0 + sw > src.w || y0 + sh > src.h {
            bail!("resample: crop {sw}x{sh} at ({x0}, {y0}) of {}x{} to {dw}x{dh}", src.w, src.h);
        }
        let out = GpuGray { w: dw, h: dh, buf: self.ctx.alloc((dw as u64 * dh as u64).div_ceil(4) * 4) };
        let (count, dim) = self.grid(out.words());
        kernel::gray_box::launch(&self.ctx.client, count, dim, self.ctx.arg(&src.buf, src.words() as usize), self.ctx.arg(&out.buf, out.words() as usize), src.w, x0, y0, sw, sh, dw, dh);
        Ok(out)
    }

    /// Whole image area-downscaled by `factor` (>= 1; output size rounded like the CPU path).
    pub fn downscale(&self, src: &GpuGray, factor: f64) -> Result<GpuGray> {
        let dw = ((src.w as f64 / factor.max(1.0)).round() as u32).max(1);
        let dh = ((src.h as f64 / factor.max(1.0)).round() as u32).max(1);
        self.resample(src, 0, 0, src.w, src.h, dw, dh)
    }

    /// The frame area-averaged to `dw` x `dh` into `pw` x `ph` planes of `dst` (planar f32
    /// CHW, `value * scale + shift`, zero past `dw` x `dh`). `dst` holds at least
    /// `3 pw ph` f32s.
    #[allow(clippy::too_many_arguments)]
    pub fn rgb_chw_into(&self, rgb: &GpuRgb, dst: &Handle, dw: u32, dh: u32, pw: u32, ph: u32, scale: f32, shift: f32) {
        let n = pw as u64 * ph as u64;
        let (count, dim) = self.grid(n);
        kernel::rgb_box_chw::launch(&self.ctx.client, count, dim, self.ctx.arg(&rgb.buf, rgb.words() as usize), self.ctx.arg(dst, 3 * n as usize), rgb.w, rgb.h, dw, dh, pw, ph, scale, shift);
    }

    /// The frame area-averaged to `dw` x `dh`, as planar f32 (CHW) `value * scale + shift`.
    pub fn rgb_chw(&self, rgb: &GpuRgb, dw: u32, dh: u32, scale: f32, shift: f32) -> Handle {
        let out = self.ctx.alloc(3 * dw as u64 * dh as u64 * 4);
        self.rgb_chw_into(rgb, &out, dw, dh, dw, dh, scale, shift);
        out
    }

    /// Compiles every frame kernel (CubeCL compiles a kernel at its first launch; sizes and
    /// formats are runtime parameters, so one small launch each covers all frames). Blocking.
    pub fn warm_up(&self) -> Result<()> {
        let f = brandmask_core::frame::Frame::from_vec(8, 8, PixelFormat::I444, vec![128; 3 * 64], &[8, 8, 8])?;
        let rgb = self.upload_frame(&f.view()?)?;
        let g = self.gray(&rgb);
        let s = self.downscale(&g, 2.0)?;
        self.rgb_chw(&rgb, 4, 4, 1.0, 0.0);
        self.read_gray(&s)?;
        Ok(())
    }

    /// Reads a gray image back to the host (blocking).
    pub fn read_gray(&self, g: &GpuGray) -> Result<GrayImage> {
        let raw: Vec<u8> = self.ctx.read(&g.buf, (g.w * g.h) as usize)?;
        Ok(GrayImage::from_raw(g.w, g.h, raw).expect("w x h buffer"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};
    use brandmask_core::frame::{Frame, Plane, YuvMatrix};

    fn ops() -> GpuFrameOps {
        GpuFrameOps::new(Arc::new(GpuContext::new().expect("GPU adapter")))
    }

    /// Known colours as 8-bit Y, U, V from the BT.601 / BT.709 definitions (Y = Kr R +
    /// Kg G + Kb B, Cb = (B - Y) / (2 (1 - Kb)), Cr = (R - Y) / (2 (1 - Kr)); limited: Y
    /// 16 + 219 Y, U/V 128 + 224 C; full: 255 Y, 128 + 255 C; rounded, clamped to 0..255),
    /// the RGB they stand for, and the tolerance: exact for neutrals, 2 levels for saturated colours (the
    /// 8-bit rounding of Y, U, V moves the decoded value by up to ~1.5).
    type Known = (&'static str, [u8; 3], [u8; 3], u8);
    const NEUTRALS_LIMITED: [Known; 3] = [("black", [16, 128, 128], [0, 0, 0], 0), ("white", [235, 128, 128], [255, 255, 255], 0), ("grey", [126, 128, 128], [128, 128, 128], 0)];
    const NEUTRALS_FULL: [Known; 3] = [("black", [0, 128, 128], [0, 0, 0], 0), ("white", [255, 128, 128], [255, 255, 255], 0), ("grey", [128, 128, 128], [128, 128, 128], 0)];
    const BT601_LIMITED: [Known; 6] = [
        ("red", [81, 90, 240], [255, 0, 0], 2),
        ("green", [145, 54, 34], [0, 255, 0], 2),
        ("blue", [41, 240, 110], [0, 0, 255], 2),
        ("cyan", [170, 166, 16], [0, 255, 255], 2),
        ("magenta", [106, 202, 222], [255, 0, 255], 2),
        ("yellow", [210, 16, 146], [255, 255, 0], 2),
    ];
    const BT601_FULL: [Known; 6] = [
        ("red", [76, 85, 255], [255, 0, 0], 2),
        ("green", [150, 44, 21], [0, 255, 0], 2),
        ("blue", [29, 255, 107], [0, 0, 255], 2),
        ("cyan", [179, 171, 0], [0, 255, 255], 2),
        ("magenta", [105, 212, 235], [255, 0, 255], 2),
        ("yellow", [226, 0, 149], [255, 255, 0], 2),
    ];
    const BT709_LIMITED: [Known; 6] = [
        ("red", [63, 102, 240], [255, 0, 0], 2),
        ("green", [173, 42, 26], [0, 255, 0], 2),
        ("blue", [32, 240, 118], [0, 0, 255], 2),
        ("cyan", [188, 154, 16], [0, 255, 255], 2),
        ("magenta", [78, 214, 230], [255, 0, 255], 2),
        ("yellow", [219, 16, 138], [255, 255, 0], 2),
    ];
    const BT709_FULL: [Known; 6] = [
        ("red", [54, 99, 255], [255, 0, 0], 2),
        ("green", [182, 30, 12], [0, 255, 0], 2),
        ("blue", [18, 255, 116], [0, 0, 255], 2),
        ("cyan", [201, 157, 0], [0, 255, 255], 2),
        ("magenta", [73, 226, 244], [255, 0, 255], 2),
        ("yellow", [237, 0, 140], [255, 255, 0], 2),
    ];

    /// Lays `yuv(x, y)` out as `format` with plane strides `strides` (test data layout only:
    /// 4:2:0 chroma is taken from each 2x2 block's top-left pixel).
    fn yuv_frame(w: u32, h: u32, format: PixelFormat, strides: &[usize], yuv: impl Fn(u32, u32) -> [u8; 3]) -> Frame {
        let rows: Vec<usize> = (0..format.planes()).map(|i| format.plane_size(i, w, h).1).collect();
        let len: usize = strides.iter().zip(&rows).map(|(s, r)| s * r).sum();
        // Fill padding with junk the converter must skip.
        let mut f = Frame::from_vec(w, h, format, vec![0xA5; len], strides).unwrap();
        let (s0, s1) = (strides[0], strides.get(1).copied().unwrap_or(0));
        let sub = if format.is_420() { 2 } else { 1 };
        {
            let (y_plane, _) = f.plane_mut(0);
            for y in 0..h {
                for x in 0..w {
                    y_plane[y as usize * s0 + x as usize] = yuv(x, y)[0];
                }
            }
        }
        let (cw, ch) = (w / sub, h / sub);
        for cy in 0..ch {
            for cx in 0..cw {
                let [_, u, v] = yuv(cx * sub, cy * sub);
                let (cx, cy) = (cx as usize, cy as usize);
                if format == PixelFormat::Nv12 {
                    let (uv, _) = f.plane_mut(1);
                    uv[cy * s1 + 2 * cx] = u;
                    uv[cy * s1 + 2 * cx + 1] = v;
                } else {
                    f.plane_mut(1).0[cy * s1 + cx] = u;
                    let s2 = strides[2];
                    f.plane_mut(2).0[cy * s2 + cx] = v;
                }
            }
        }
        f
    }

    fn assert_rgb(got: &RgbImage, want: impl Fn(u32, u32) -> ([u8; 3], u8, String)) {
        for (x, y, p) in got.enumerate_pixels() {
            let (w, tol, what) = want(x, y);
            let ok = (0..3).all(|k| p[k].abs_diff(w[k]) <= tol);
            assert!(ok, "{what} at ({x}, {y}): got {:?}, want {w:?} +-{tol}", p.0);
        }
    }

    #[test]
    fn upload_frame_converts_known_yuv_colours_every_format_both_ranges() {
        let o = ops();
        let sets: [(YuvColor, Vec<Known>); 4] = [
            (YuvColor::BT601_LIMITED, NEUTRALS_LIMITED.iter().chain(&BT601_LIMITED).copied().collect()),
            (YuvColor { matrix: YuvMatrix::Bt601, range: YuvRange::Full }, NEUTRALS_FULL.iter().chain(&BT601_FULL).copied().collect()),
            (YuvColor::BT709_LIMITED, NEUTRALS_LIMITED.iter().chain(&BT709_LIMITED).copied().collect()),
            (YuvColor { matrix: YuvMatrix::Bt709, range: YuvRange::Full }, NEUTRALS_FULL.iter().chain(&BT709_FULL).copied().collect()),
        ];
        for (color, known) in &sets {
            // One 2x2 block per colour along x, two block rows (second row reversed): 18x4.
            let (w, h) = (2 * known.len() as u32, 4);
            let at = |x: u32, y: u32| {
                let b = (x / 2) as usize;
                if y < 2 { known[b] } else { known[known.len() - 1 - b] }
            };
            for format in [PixelFormat::Nv12, PixelFormat::I420, PixelFormat::I444] {
                let (cw, _) = format.plane_size(1, w, h);
                // Tight, then padded with odd row pitches (and plane sizes not multiples of 4).
                let layouts: [Vec<usize>; 2] = match format.planes() {
                    2 => [vec![w as usize, cw], vec![w as usize + 3, cw + 5]],
                    _ => [vec![w as usize, cw, cw], vec![w as usize + 1, cw + 3, cw + 7]],
                };
                for strides in &layouts {
                    let mut f = yuv_frame(w, h, format, strides, |x, y| at(x, y).1);
                    f.color = *color;
                    let rgb = o.upload_frame(&f.view().unwrap()).unwrap();
                    let got = o.read_rgb(&rgb).unwrap();
                    assert_rgb(&got, |x, y| {
                        let (name, _, want, tol) = at(x, y);
                        (want, tol, format!("{name} {format} {color:?} strides {strides:?}"))
                    });
                }
            }
        }
    }

    #[test]
    fn upload_frame_packed_formats_with_padded_and_odd_strides_are_exact() {
        let o = ops();
        // 5x3: 15 px, not a multiple of 4 (ragged last output word).
        let (w, h) = (5u32, 3u32);
        let img = RgbImage::from_fn(w, h, |x, y| Rgb([(40 * x + 3) as u8, (70 * y + 11) as u8, (x * y * 13 + 200) as u8]));
        for format in [PixelFormat::Rgb8, PixelFormat::Bgr8, PixelFormat::Rgba8, PixelFormat::Bgra8, PixelFormat::Gray8] {
            let bpp = format.packed_bpp().unwrap();
            for stride in [w as usize * bpp, w as usize * bpp + 1, w as usize * bpp + 6] {
                let mut data = vec![0x5Au8; stride * h as usize];
                for (x, y, p) in img.enumerate_pixels() {
                    let px = &mut data[y as usize * stride + x as usize * bpp..][..bpp];
                    match format {
                        PixelFormat::Rgb8 => px.copy_from_slice(&p.0),
                        PixelFormat::Bgr8 => px.copy_from_slice(&[p[2], p[1], p[0]]),
                        PixelFormat::Rgba8 => px.copy_from_slice(&[p[0], p[1], p[2], 77]),
                        PixelFormat::Bgra8 => px.copy_from_slice(&[p[2], p[1], p[0], 77]),
                        _ => px[0] = p[0],
                    }
                }
                // Drop the last row's padding: only its pixel bytes need to exist.
                data.truncate(stride * (h as usize - 1) + w as usize * bpp);
                let f = FrameRef::new(w, h, format, &[Plane { data: &data, stride }]).unwrap();
                assert_eq!(f.is_tight_rgb8(), format == PixelFormat::Rgb8 && stride == 15);
                let got = o.read_rgb(&o.upload_frame(&f).unwrap()).unwrap();
                let want = |x, y| {
                    let p = img.get_pixel(x, y).0;
                    (if format == PixelFormat::Gray8 { [p[0]; 3] } else { p }, 0, format!("{format} stride {stride}"))
                };
                assert_rgb(&got, want);
            }
        }
        // The uploaded frame feeds the rest of the pipeline like upload_rgb's.
        let tight = Frame::from_rgb_image(img.clone());
        let a = o.upload_frame(&tight.view().unwrap()).unwrap();
        let b = o.upload_rgb(&img);
        let ga = o.gray(&a);
        let gb = o.gray(&b);
        assert_eq!(o.read_gray(&ga).unwrap(), o.read_gray(&gb).unwrap());
    }

    #[test]
    fn gray_of_primaries_and_odd_sizes() {
        // 3x3 (9 px: not a multiple of 4) of known colours.
        let cols = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [0, 0, 0], [10, 20, 30], [100, 100, 100], [255, 128, 0], [1, 2, 3]];
        let img = RgbImage::from_fn(3, 3, |x, y| Rgb(cols[(y * 3 + x) as usize]));
        let o = ops();
        let rgb = o.upload_rgb(&img);
        let g = o.gray(&rgb);
        let got = o.read_gray(&g).unwrap();
        // round(0.299 R + 0.587 G + 0.114 B)
        let want = [76u8, 150, 29, 255, 0, 18, 100, 151, 2];
        assert_eq!(got.as_raw().as_slice(), &want);
    }

    #[test]
    fn resample_box_averages_crops_and_copies() {
        // 6x4, pixel = 10 x + y.
        let img = GrayImage::from_fn(6, 4, |x, y| Luma([(10 * x + y) as u8]));
        let o = ops();
        let src = o.upload_gray(&img);
        // 2x2 blocks: mean of (10x + y) over the block.
        let half = o.downscale(&src, 2.0).unwrap();
        let got = o.read_gray(&half).unwrap();
        assert_eq!((got.width(), got.height()), (3, 2));
        for (x, y, p) in got.enumerate_pixels() {
            let mean = 10.0 * (2 * x) as f64 + 5.0 + (2 * y) as f64 + 0.5;
            assert_eq!(p[0], mean.round() as u8, "({x}, {y})");
        }
        // Same-size copy of the 3x2 block at (2, 1).
        let c = o.resample(&src, 2, 1, 3, 2, 3, 2).unwrap();
        let got = o.read_gray(&c).unwrap();
        assert_eq!(got.as_raw().as_slice(), &[21u8, 31, 41, 22, 32, 42]);
        // Fractional: 3x1 -> 2x1 = [(v0 + v1/2) / 1.5, (v1/2 + v2) / 1.5] for 30, 60, 90.
        let row = o.upload_gray(&GrayImage::from_fn(3, 1, |x, _| Luma([[30, 60, 90][x as usize]])));
        let r = o.resample(&row, 0, 0, 3, 1, 2, 1).unwrap();
        assert_eq!(o.read_gray(&r).unwrap().as_raw().as_slice(), &[40u8, 80]);
        assert!(o.resample(&src, 4, 0, 3, 1, 3, 1).is_err());
    }

    #[test]
    fn rgb_chw_averages_and_normalises_per_channel() {
        // 4x2 frame: left half (10, 20, 30), right half (50, 60, 70) -> 2x1 output.
        let img = RgbImage::from_fn(4, 2, |x, _| if x < 2 { Rgb([10, 20, 30]) } else { Rgb([50, 60, 70]) });
        let o = ops();
        let rgb = o.upload_rgb(&img);
        let buf = o.rgb_chw(&rgb, 2, 1, 0.5, -1.0);
        let v: Vec<f32> = o.ctx.read(&buf, 6).unwrap();
        assert_eq!(v, vec![4.0, 24.0, 9.0, 29.0, 14.0, 34.0]);
    }
}

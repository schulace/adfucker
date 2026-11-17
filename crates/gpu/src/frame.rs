//! GPU-resident frames: the RGB frame is uploaded once, and grayscale, area downscales, crops,
//! CLAHE and the proposal net's input are derived on the GPU without host round trips. Gray
//! images stay packed 4 pixels per u32 word (the layout the shape kernels read), and are only
//! read back where a CPU stage still needs them.
//!
//! Raw frames in any [`PixelFormat`] (`upload_frame`) are uploaded as their planes' raw bytes
//! (stride and all) and converted to the packed RGB layout in one kernel
//! (shaders/frame_convert.wgsl); tightly packed RGB8 is copied straight in.

use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use bytemuck::{Pod, Zeroable};
use image::{GrayImage, RgbImage};

use brandmask_core::frame::{FrameRef, PixelFormat, YuvColor, YuvRange};

use crate::context::GpuContext;

/// Workgroup size of the per-word kernels; the dispatch is folded into 2-D past this many
/// groups per dimension.
const WORDS_PER_GROUP: u32 = 256;
const MAX_GROUPS_X: u32 = 65535;

/// An RGB frame on the GPU (3 bytes per pixel, packed in u32 words).
pub struct GpuRgb {
    pub w: u32,
    pub h: u32,
    pub buf: wgpu::Buffer,
}

/// An 8-bit gray image on the GPU, 4 pixels per u32 word over the flat pixel index.
pub struct GpuGray {
    pub w: u32,
    pub h: u32,
    pub buf: wgpu::Buffer,
}

impl GpuGray {
    pub fn words(&self) -> u64 {
        (self.w as u64 * self.h as u64).div_ceil(4)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GrayParams {
    n: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BoxParams {
    src_w: u32,
    x0: u32,
    y0: u32,
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ClaheParams {
    w: u32,
    h: u32,
    tiles: u32,
    clip_limit: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ChwParams {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    scale: f32,
    shift: f32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CueParams {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    sub: u32,
    offset: u32,
    scale: f32,
    shift: f32,
    t_flat: f32,
    t_step: f32,
    ramp: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvertParams {
    w: u32,
    n: u32,
    words: u32,
    kind: u32,
    bpp: u32,
    r_idx: u32,
    b_idx: u32,
    sx: u32,
    sy: u32,
    off: [u32; 3],
    stride: [u32; 3],
    _pad: u32,
    y_off: f32,
    y_scale: f32,
    c_scale: f32,
    rv: f32,
    gu: f32,
    gv: f32,
    bu: f32,
    _pad2: f32,
}

/// The converter's coefficients for `color` (0..255 units; see shaders/frame_convert.wgsl).
fn yuv_coefficients(p: &mut ConvertParams, color: YuvColor) {
    let (kr, kb) = color.matrix.kr_kb();
    let kg = 1.0 - kr - kb;
    let (y_off, y_scale, c_scale) = match color.range {
        YuvRange::Limited => (16.0, 255.0 / 219.0, 255.0 / 224.0),
        YuvRange::Full => (0.0, 1.0, 1.0),
    };
    p.y_off = y_off as f32;
    p.y_scale = y_scale as f32;
    p.c_scale = c_scale as f32;
    p.rv = (2.0 * (1.0 - kr)) as f32;
    p.bu = (2.0 * (1.0 - kb)) as f32;
    p.gu = (2.0 * kb * (1.0 - kb) / kg) as f32;
    p.gv = (2.0 * kr * (1.0 - kr) / kg) as f32;
}

/// Bytes of plane `i` the converter reads: full strides, then the last row's pixel bytes.
fn plane_extent(f: &FrameRef, i: usize) -> usize {
    let (row, rows) = f.format().plane_size(i, f.width(), f.height());
    f.planes()[i].stride * (rows - 1) + row
}

/// Logo cues (see shaders/logo_cues.wgsl): each net-input pixel covers CUE_SUB x CUE_SUB px
/// of the cue image (1280x720 for the f8 proposal net, whatever the frame size).
pub const CUE_SUB: u32 = 4;
/// L-inf RGB change that still counts as flat / that counts as a step; share of a step that
/// may spill past the centre +-1 px. The detector's outline evidence uses the same values.
pub const CUE_T_FLAT: f32 = 16.0;
pub const CUE_T_STEP: f32 = 40.0;
pub const CUE_RAMP: f32 = 0.3;
/// Number of cue planes.
pub const CUE_PLANES: u32 = 3;

/// Pipelines for the frame kernels; every op records into the caller's encoder, so a whole
/// chain (gray -> crop -> CLAHE -> pyramid ...) is one submission.
pub struct GpuFrameOps {
    ctx: Arc<GpuContext>,
    gray: wgpu::ComputePipeline,
    resample: wgpu::ComputePipeline,
    clahe_lut: wgpu::ComputePipeline,
    clahe_apply: wgpu::ComputePipeline,
    chw: wgpu::ComputePipeline,
    cues: wgpu::ComputePipeline,
    convert: wgpu::ComputePipeline,
}

fn word_groups(words: u64) -> (u32, u32) {
    let groups = words.div_ceil(WORDS_PER_GROUP as u64) as u32;
    (groups.min(MAX_GROUPS_X), groups.div_ceil(MAX_GROUPS_X).max(1))
}

impl GpuFrameOps {
    pub fn new(ctx: Arc<GpuContext>) -> GpuFrameOps {
        GpuFrameOps {
            gray: ctx.pipeline("rgb-gray", include_str!("shaders/rgb_gray.wgsl")),
            resample: ctx.pipeline("gray-box", include_str!("shaders/gray_box.wgsl")),
            clahe_lut: ctx.pipeline("clahe-lut", include_str!("shaders/clahe_lut.wgsl")),
            clahe_apply: ctx.pipeline("clahe-apply", include_str!("shaders/clahe_apply.wgsl")),
            chw: ctx.pipeline("rgb-box-chw", include_str!("shaders/rgb_box_chw.wgsl")),
            cues: ctx.pipeline("logo-cues", include_str!("shaders/logo_cues.wgsl")),
            convert: ctx.pipeline("frame-convert", include_str!("shaders/frame_convert.wgsl")),
            ctx,
        }
    }

    pub fn ctx(&self) -> &Arc<GpuContext> {
        &self.ctx
    }

    pub fn encoder(&self) -> wgpu::CommandEncoder {
        self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame-ops") })
    }

    pub fn submit(&self, enc: wgpu::CommandEncoder) {
        self.ctx.queue.submit([enc.finish()]);
    }

    fn dispatch(&self, enc: &mut wgpu::CommandEncoder, pipe: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer], groups: (u32, u32)) {
        let bg = self.ctx.bind_group(pipe, buffers);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("frame-op"), timestamp_writes: None });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }

    /// Queues `bytes` into `buf` at `offset` (a multiple of 4): writes must be multiples of
    /// wgpu::COPY_BUFFER_ALIGNMENT, so a ragged tail goes in a zero-padded word.
    fn write_padded(&self, buf: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        let whole = bytes.len() / 4 * 4;
        if whole > 0 {
            self.ctx.queue.write_buffer(buf, offset, &bytes[..whole]);
        }
        if whole < bytes.len() {
            let mut tail = [0u8; 4];
            tail[..bytes.len() - whole].copy_from_slice(&bytes[whole..]);
            self.ctx.queue.write_buffer(buf, offset + whole as u64, &tail);
        }
    }

    /// Uploads the frame (the only host -> GPU copy of a frame's pixels).
    pub fn upload_rgb(&self, img: &RgbImage) -> GpuRgb {
        let raw = img.as_raw();
        let buf = self.ctx.storage_rw("frame-rgb", raw.len() as u64);
        self.write_padded(&buf, 0, raw);
        GpuRgb { w: img.width(), h: img.height(), buf }
    }

    /// Uploads a raw frame in any [`PixelFormat`] and converts it to RGB on the GPU (one
    /// submission). See [`GpuFrameOps::upload_frame_into`].
    pub fn upload_frame(&self, f: &FrameRef) -> Result<GpuRgb> {
        let mut enc = self.encoder();
        let rgb = self.upload_frame_into(&mut enc, f)?;
        self.submit(enc);
        Ok(rgb)
    }

    /// Uploads a raw frame (the only host -> GPU copy of its pixels) and records its
    /// conversion to RGB into `enc`. Tightly packed RGB8 is written straight into the RGB
    /// buffer (no kernel). Every other layout -- padded or odd strides, BGR, alpha, gray,
    /// NV12, I420, I444 -- uploads each plane's bytes as they are (from the first row to the
    /// end of the last row's pixels, at a 4-byte aligned offset in one buffer) and one
    /// kernel unpacks them; YUV uses the frame's matrix and range.
    pub fn upload_frame_into(&self, enc: &mut wgpu::CommandEncoder, f: &FrameRef) -> Result<GpuRgb> {
        let (w, h) = (f.width(), f.height());
        let n = w as u64 * h as u64;
        ensure!(3 * n <= self.ctx.limits.max_storage_buffer_binding_size, "{w}x{h} RGB frame exceeds the storage binding limit");
        if f.is_tight_rgb8() {
            let buf = self.ctx.storage_rw("frame-rgb", 3 * n);
            self.write_padded(&buf, 0, f.planes()[0].data);
            return Ok(GpuRgb { w, h, buf });
        }
        let mut off = [0u32; 3];
        let mut stride = [0u32; 3];
        let mut total = 0u64;
        for (i, plane) in f.planes().iter().enumerate() {
            off[i] = total as u32;
            stride[i] = plane.stride as u32;
            total += (plane_extent(f, i) as u64).next_multiple_of(4);
        }
        ensure!(total <= self.ctx.limits.max_storage_buffer_binding_size, "{w}x{h} {} frame ({total} bytes with strides) exceeds the storage binding limit", f.format());
        let src = self.ctx.storage_rw("frame-raw", total);
        for (i, plane) in f.planes().iter().enumerate() {
            self.write_padded(&src, off[i] as u64, &plane.data[..plane_extent(f, i)]);
        }
        let (kind, bpp, r_idx, b_idx, sx, sy) = match f.format() {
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
        let mut p = ConvertParams { w, n: n as u32, words: words as u32, kind, bpp, r_idx, b_idx, sx, sy, off, stride, ..Zeroable::zeroed() };
        yuv_coefficients(&mut p, f.color());
        let params = self.ctx.uniform("convert-params", &p);
        let out = GpuRgb { w, h, buf: self.ctx.storage_rw("frame-rgb", 3 * n) };
        self.dispatch(enc, &self.convert, &[&params, &src, &out.buf], word_groups(n.div_ceil(4)));
        Ok(out)
    }

    /// Reads the RGB frame back to the host (submits nothing itself; earlier work must be
    /// submitted first). One `3 w h`-byte download: 11 MB at 2560x1440.
    pub fn read_rgb(&self, rgb: &GpuRgb) -> Result<RgbImage> {
        let raw: Vec<u8> = self.ctx.read_back(&rgb.buf, 3 * rgb.w as usize * rgb.h as usize)?;
        Ok(RgbImage::from_raw(rgb.w, rgb.h, raw).expect("3 w h bytes"))
    }

    /// Uploads a host gray image (tests, and CPU-produced images).
    pub fn upload_gray(&self, img: &GrayImage) -> GpuGray {
        let raw = img.as_raw();
        let buf = self.ctx.storage_rw("gray", (raw.len() as u64).div_ceil(4) * 4);
        self.write_padded(&buf, 0, raw);
        GpuGray { w: img.width(), h: img.height(), buf }
    }

    /// round(0.299 R + 0.587 G + 0.114 B).
    pub fn gray(&self, enc: &mut wgpu::CommandEncoder, rgb: &GpuRgb) -> GpuGray {
        let n = rgb.w * rgb.h;
        let out = GpuGray { w: rgb.w, h: rgb.h, buf: self.ctx.storage_rw("gray", (n as u64).div_ceil(4) * 4) };
        let p = self.ctx.uniform("gray-params", &GrayParams { n, _pad: [0; 3] });
        self.dispatch(enc, &self.gray, &[&p, &rgb.buf, &out.buf], word_groups(out.words()));
        out
    }

    /// Area-average resample of the `sw` x `sh` crop at (x0, y0) of `src` to `dw` x `dh`
    /// (an exact copy when the sizes match).
    pub fn resample(&self, enc: &mut wgpu::CommandEncoder, src: &GpuGray, x0: u32, y0: u32, sw: u32, sh: u32, dw: u32, dh: u32) -> Result<GpuGray> {
        if sw == 0 || sh == 0 || dw == 0 || dh == 0 || x0 + sw > src.w || y0 + sh > src.h {
            bail!("resample: crop {sw}x{sh} at ({x0}, {y0}) of {}x{} to {dw}x{dh}", src.w, src.h);
        }
        let out = GpuGray { w: dw, h: dh, buf: self.ctx.storage_rw("gray-resampled", (dw as u64 * dh as u64).div_ceil(4) * 4) };
        let p = self.ctx.uniform("box-params", &BoxParams { src_w: src.w, x0, y0, sw, sh, dw, dh, _pad: 0 });
        self.dispatch(enc, &self.resample, &[&p, &src.buf, &out.buf], word_groups(out.words()));
        Ok(out)
    }

    /// Whole image area-downscaled by `factor` (>= 1; output size rounded like the CPU path).
    pub fn downscale(&self, enc: &mut wgpu::CommandEncoder, src: &GpuGray, factor: f64) -> Result<GpuGray> {
        let dw = ((src.w as f64 / factor.max(1.0)).round() as u32).max(1);
        let dh = ((src.h as f64 / factor.max(1.0)).round() as u32).max(1);
        self.resample(enc, src, 0, 0, src.w, src.h, dw, dh)
    }

    /// Crop copy.
    pub fn crop(&self, enc: &mut wgpu::CommandEncoder, src: &GpuGray, x0: u32, y0: u32, w: u32, h: u32) -> Result<GpuGray> {
        self.resample(enc, src, x0, y0, w, h, w, h)
    }

    /// Contrast-limited adaptive histogram equalisation (tiles x tiles, bilinear LUT blend).
    pub fn clahe(&self, enc: &mut wgpu::CommandEncoder, src: &GpuGray, tiles: u32, clip_limit: f32) -> GpuGray {
        let tiles = tiles.max(1);
        let luts = self.ctx.storage_rw("clahe-luts", tiles as u64 * tiles as u64 * 256 * 4);
        let p = self.ctx.uniform("clahe-params", &ClaheParams { w: src.w, h: src.h, tiles, clip_limit });
        self.dispatch(enc, &self.clahe_lut, &[&p, &src.buf, &luts], (tiles, tiles));
        let out = GpuGray { w: src.w, h: src.h, buf: self.ctx.storage_rw("clahe", src.words() * 4) };
        self.dispatch(enc, &self.clahe_apply, &[&p, &src.buf, &luts, &out.buf], word_groups(out.words()));
        out
    }

    /// The frame area-averaged to `dw` x `dh`, as planar f32 (CHW) `value * scale + shift`.
    pub fn rgb_chw(&self, enc: &mut wgpu::CommandEncoder, rgb: &GpuRgb, dw: u32, dh: u32, scale: f32, shift: f32) -> wgpu::Buffer {
        self.net_input(enc, rgb, dw, dh, scale, shift, false)
    }

    /// The proposal net's input: the RGB planes of [`GpuFrameOps::rgb_chw`], followed by the
    /// [`CUE_PLANES`] logo-cue planes of [`GpuFrameOps::logo_cues`] when `cues` is set.
    pub fn net_input(&self, enc: &mut wgpu::CommandEncoder, rgb: &GpuRgb, dw: u32, dh: u32, scale: f32, shift: f32, cues: bool) -> wgpu::Buffer {
        let plane = dw as u64 * dh as u64;
        let planes = 3 + if cues { CUE_PLANES as u64 } else { 0 };
        let out = self.ctx.storage_rw("net-input", planes * plane * 4);
        let p = self.ctx.uniform("chw-params", &ChwParams { sw: rgb.w, sh: rgb.h, dw, dh, scale, shift, _pad: [0; 2] });
        self.dispatch(enc, &self.chw, &[&p, &rgb.buf, &out], (dw.div_ceil(16), dh.div_ceil(16)));
        if cues {
            self.cues_into(enc, rgb, &out, 3 * plane as u32, dw, dh, scale, shift);
        }
        out
    }

    /// Logo-cue planes only (flat fraction, sharp-step fraction, chroma of flat pixels; each
    /// 0..255 `* scale + shift`), planar f32, `dw` x `dh` (see shaders/logo_cues.wgsl).
    pub fn logo_cues(&self, enc: &mut wgpu::CommandEncoder, rgb: &GpuRgb, dw: u32, dh: u32, scale: f32, shift: f32) -> wgpu::Buffer {
        let out = self.ctx.storage_rw("logo-cues", CUE_PLANES as u64 * dw as u64 * dh as u64 * 4);
        self.cues_into(enc, rgb, &out, 0, dw, dh, scale, shift);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn cues_into(&self, enc: &mut wgpu::CommandEncoder, rgb: &GpuRgb, dst: &wgpu::Buffer, offset: u32, dw: u32, dh: u32, scale: f32, shift: f32) {
        let p = self.ctx.uniform("cue-params", &CueParams { sw: rgb.w, sh: rgb.h, dw, dh, sub: CUE_SUB, offset, scale, shift, t_flat: CUE_T_FLAT, t_step: CUE_T_STEP, ramp: CUE_RAMP, _pad: 0 });
        self.dispatch(enc, &self.cues, &[&p, &rgb.buf, dst], (dw.div_ceil(16), dh.div_ceil(16)));
    }

    /// Reads a gray image back to the host (submits nothing itself; earlier work must be
    /// submitted first).
    pub fn read_gray(&self, g: &GpuGray) -> Result<GrayImage> {
        let words: Vec<u32> = self.ctx.read_back(&g.buf, g.words() as usize)?;
        let mut raw: Vec<u8> = bytemuck::cast_slice(&words).to_vec();
        raw.truncate((g.w * g.h) as usize);
        Ok(GrayImage::from_raw(g.w, g.h, raw).expect("w x h buffer"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    fn ops() -> GpuFrameOps {
        GpuFrameOps::new(Arc::new(GpuContext::new().expect("GPU adapter")))
    }

    fn run<T>(o: &GpuFrameOps, f: impl FnOnce(&mut wgpu::CommandEncoder) -> T) -> T {
        let mut enc = o.encoder();
        let r = f(&mut enc);
        o.submit(enc);
        r
    }

    /// Cue planes of `img` (dw x dh net pixels, raw 0..255) as [plane][y][x].
    fn cues(o: &GpuFrameOps, img: &RgbImage, dw: u32, dh: u32) -> Vec<Vec<Vec<f32>>> {
        let rgb = o.upload_rgb(img);
        let buf = run(o, |e| o.logo_cues(e, &rgb, dw, dh, 1.0, 0.0));
        let v: Vec<f32> = o.ctx().read_back(&buf, (CUE_PLANES * dw * dh) as usize).unwrap();
        (0..CUE_PLANES as usize).map(|c| (0..dh as usize).map(|y| v[c * (dw * dh) as usize + y * dw as usize..][..dw as usize].to_vec()).collect()).collect()
    }

    #[test]
    fn logo_cues_find_flat_colour_and_sharp_steps_not_ramps_or_texture() {
        let o = ops();
        let (red, grey) = ([230u8, 30, 40], [100u8, 100, 100]);
        // 128x64 = the cue image of a 32x16 net input: red | grey, sharp step between x 63 / 64.
        let sharp = RgbImage::from_fn(128, 64, |x, _| Rgb(if x < 64 { red } else { grey }));
        let c = cues(&o, &sharp, 32, 16);
        // Away from the step: all flat, no steps, chroma of the flat colour.
        assert_eq!((c[0][8][2], c[1][8][2], c[2][8][2]), (255.0, 0.0, 200.0));
        assert_eq!((c[0][8][28], c[1][8][28], c[2][8][28]), (255.0, 0.0, 0.0));
        // The two blocks at the step: one step column of 4 (x 63 and 64), the rest flat.
        for bx in [15, 16] {
            assert_eq!((c[0][8][bx], c[1][8][bx]), (191.0, 64.0), "block {bx}");
        }
        assert_eq!(c[1][8][14], 0.0);
        assert_eq!(c[1][8][17], 0.0);
        // The same contrast as a 12 px ramp: no sharp steps anywhere.
        let ramp = RgbImage::from_fn(128, 64, |x, _| {
            let t = ((x as f64 - 58.0) / 12.0).clamp(0.0, 1.0);
            Rgb([0, 1, 2].map(|k| (red[k] as f64 * (1.0 - t) + grey[k] as f64 * t).round() as u8))
        });
        let r = cues(&o, &ramp, 32, 16);
        assert!(r[1].iter().flatten().all(|&v| v == 0.0), "steps on a ramp: {:?}", r[1][8]);
        // Texture (hash noise): hardly any flat pixels or clean steps.
        let noise = RgbImage::from_fn(128, 64, |x, y| {
            let v = ((x.wrapping_mul(2654435761) ^ y.wrapping_mul(40503)) >> 7 & 255) as u8;
            Rgb([v, v / 2 + 40, 255 - v])
        });
        let n = cues(&o, &noise, 32, 16);
        let mean = |p: &Vec<Vec<f32>>| p.iter().flatten().sum::<f32>() / (32.0 * 16.0);
        assert!(mean(&n[0]) < 20.0 && mean(&n[1]) < 20.0, "noise: flat {} steps {}", mean(&n[0]), mean(&n[1]));
        // A 2x larger frame of the same picture gives the same cues (cue image is fixed size).
        let big = RgbImage::from_fn(256, 128, |x, y| *sharp.get_pixel(x / 2, y / 2));
        assert_eq!(cues(&o, &big, 32, 16), c);
        // Net input: RGB planes then the cue planes, all * scale + shift.
        let rgb = o.upload_rgb(&sharp);
        let buf = run(&o, |e| o.net_input(e, &rgb, 32, 16, 0.5, -1.0, true));
        let v: Vec<f32> = o.ctx().read_back(&buf, (6 * 32 * 16) as usize).unwrap();
        let at = |plane: usize, x: usize, y: usize| v[plane * 512 + y * 32 + x];
        assert_eq!(at(0, 2, 8), 230.0 * 0.5 - 1.0);
        assert_eq!(at(3, 2, 8), 255.0 * 0.5 - 1.0);
        assert_eq!(at(4, 15, 8), 64.0 * 0.5 - 1.0);
        assert_eq!(at(5, 2, 8), 200.0 * 0.5 - 1.0);
    }

    use brandmask_core::frame::{Frame, Plane, YuvMatrix};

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
        let ga = run(&o, |e| o.gray(e, &a));
        let gb = run(&o, |e| o.gray(e, &b));
        assert_eq!(o.read_gray(&ga).unwrap(), o.read_gray(&gb).unwrap());
    }

    #[test]
    fn gray_of_primaries_and_odd_sizes() {
        // 3x3 (9 px: not a multiple of 4) of known colours.
        let cols = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [0, 0, 0], [10, 20, 30], [100, 100, 100], [255, 128, 0], [1, 2, 3]];
        let img = RgbImage::from_fn(3, 3, |x, y| Rgb(cols[(y * 3 + x) as usize]));
        let o = ops();
        let rgb = o.upload_rgb(&img);
        let g = run(&o, |e| o.gray(e, &rgb));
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
        let half = run(&o, |e| o.downscale(e, &src, 2.0).unwrap());
        let got = o.read_gray(&half).unwrap();
        assert_eq!((got.width(), got.height()), (3, 2));
        for (x, y, p) in got.enumerate_pixels() {
            let mean = 10.0 * (2 * x) as f64 + 5.0 + (2 * y) as f64 + 0.5;
            assert_eq!(p[0], mean.round() as u8, "({x}, {y})");
        }
        // Crop copy of the 3x2 block at (2, 1).
        let c = run(&o, |e| o.crop(e, &src, 2, 1, 3, 2).unwrap());
        let got = o.read_gray(&c).unwrap();
        assert_eq!(got.as_raw().as_slice(), &[21u8, 31, 41, 22, 32, 42]);
        // Fractional: 3x1 -> 2x1 = [(v0 + v1/2) / 1.5, (v1/2 + v2) / 1.5] for 30, 60, 90.
        let row = o.upload_gray(&GrayImage::from_fn(3, 1, |x, _| Luma([[30, 60, 90][x as usize]])));
        let r = run(&o, |e| o.resample(e, &row, 0, 0, 3, 1, 2, 1).unwrap());
        assert_eq!(o.read_gray(&r).unwrap().as_raw().as_slice(), &[40u8, 80]);
        assert!(run(&o, |e| o.crop(e, &src, 4, 0, 3, 1)).is_err());
    }

    #[test]
    fn clahe_equalises_a_ramp_and_maps_constants_consistently() {
        let o = ops();
        // One tile, every value once, no clipping: cdf(v) = v + 1 -> round((v + 1) / 256 * 255).
        let ramp = o.upload_gray(&GrayImage::from_fn(256, 1, |x, _| Luma([x as u8])));
        let r = run(&o, |e| o.clahe(e, &ramp, 1, 1000.0));
        let got = o.read_gray(&r).unwrap();
        for (x, _, p) in got.enumerate_pixels() {
            assert_eq!(p[0], (((x + 1) as f64 / 256.0) * 255.0).round() as u8, "v = {x}");
        }
        // Constant 100 over 4x4 tiles of 8x8 px, clip 3: limit = max(3 * 64 / 256, 1) = 1,
        // excess 63 -> add 0 per bin; cdf(100) = 1 -> round(1/64 * 255) = 4 everywhere.
        let flat = o.upload_gray(&GrayImage::from_pixel(32, 32, Luma([100])));
        let r = run(&o, |e| o.clahe(e, &flat, 4, 3.0));
        assert!(o.read_gray(&r).unwrap().pixels().all(|p| p[0] == 4));
    }

    #[test]
    fn rgb_chw_averages_and_normalises_per_channel() {
        // 4x2 frame: left half (10, 20, 30), right half (50, 60, 70) -> 2x1 output.
        let img = RgbImage::from_fn(4, 2, |x, _| if x < 2 { Rgb([10, 20, 30]) } else { Rgb([50, 60, 70]) });
        let o = ops();
        let rgb = o.upload_rgb(&img);
        let buf = run(&o, |e| o.rgb_chw(e, &rgb, 2, 1, 0.5, -1.0));
        let v: Vec<f32> = o.ctx.read_back(&buf, 6).unwrap();
        assert_eq!(v, vec![4.0, 24.0, 9.0, 29.0, 14.0, 34.0]);
    }
}

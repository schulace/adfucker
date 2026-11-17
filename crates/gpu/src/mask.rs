//! Masks and fills on the GPU-resident frame (PLAN.md Step 3.2-3.6): per object, the region
//! alpha comes straight from the hull polygons (pixel-centre inside test, distance to each
//! polygon within its margin, minimum-size rectangles, the occlusion indent's exclusion,
//! outward feather); alphas are max-composited into the frame mask; masked objects are
//! filled in place (surround-mean heavy blur + noise, pixelate, solid, inpaint). One
//! download of the mask and, if wanted, the filled frame per frame.

use std::mem;
use std::sync::Arc;

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};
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

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RegionParams {
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    n_polys: u32,
    n_rects: u32,
    has_excl: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PolyEntry {
    offset: u32,
    count: u32,
    margin: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AlphaParams {
    w: u32,
    h: u32,
    feather: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeParams {
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    frame_w: u32,
    _pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackParams {
    n: u32,
    mode: u32,
    _pad: [u32; 2],
}

/// Patch + ROI geometry shared by the fill kernels (layout of fill_mean / fill_init /
/// inpaint_step / fill_blend's first fields).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FillParams {
    px0: u32,
    py0: u32,
    pw: u32,
    ph: u32,
    rx0: u32,
    ry0: u32,
    rw: u32,
    rh: u32,
    frame_w: u32,
    mode: u32,
    block: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InpaintParams {
    pw: u32,
    ph: u32,
    px0: u32,
    py0: u32,
    rx0: u32,
    ry0: u32,
    rw: u32,
    rh: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BoxParams {
    w: u32,
    h: u32,
    r: u32,
    vertical: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlendParams {
    px0: u32,
    py0: u32,
    pw: u32,
    ph: u32,
    rx0: u32,
    ry0: u32,
    rw: u32,
    rh: u32,
    frame_w: u32,
    mode: u32,
    seed: u32,
    solid: u32,
    noise: f32,
    _pad: [u32; 3],
}

/// Per-pixel kernels with a 1-D workgroup of 256 fold past this many groups into y.
const MAX_GROUPS_X: u32 = 65535;

fn linear_groups(n: u64) -> (u32, u32) {
    let groups = n.div_ceil(256) as u32;
    (groups.min(MAX_GROUPS_X), groups.div_ceil(MAX_GROUPS_X).max(1))
}

pub struct GpuMasker {
    ctx: Arc<GpuContext>,
    feather_px: f32,
    region: wgpu::ComputePipeline,
    alpha: wgpu::ComputePipeline,
    composite: wgpu::ComputePipeline,
    unpack: wgpu::ComputePipeline,
    pack: wgpu::ComputePipeline,
    mean: wgpu::ComputePipeline,
    init: wgpu::ComputePipeline,
    box_pass: wgpu::ComputePipeline,
    inpaint: wgpu::ComputePipeline,
    blend: wgpu::ComputePipeline,
}

/// The ROI-sized GPU buffers of one object's region.
struct RegionBufs {
    alpha: wgpu::Buffer,
}

impl GpuMasker {
    pub fn new(ctx: Arc<GpuContext>, feather_px: f32) -> GpuMasker {
        let p = |label: &str, src: &str| ctx.pipeline(label, src);
        GpuMasker {
            region: p("mask-region", include_str!("shaders/mask_region.wgsl")),
            alpha: p("mask-alpha", include_str!("shaders/mask_alpha.wgsl")),
            composite: p("mask-composite", include_str!("shaders/mask_composite.wgsl")),
            unpack: p("frame-unpack", include_str!("shaders/frame_unpack.wgsl")),
            pack: p("frame-pack", include_str!("shaders/frame_pack.wgsl")),
            mean: p("fill-mean", include_str!("shaders/fill_mean.wgsl")),
            init: p("fill-init", include_str!("shaders/fill_init.wgsl")),
            box_pass: p("box-pass", include_str!("shaders/box_pass.wgsl")),
            inpaint: p("inpaint-step", include_str!("shaders/inpaint_step.wgsl")),
            blend: p("fill-blend", include_str!("shaders/fill_blend.wgsl")),
            feather_px,
            ctx,
        }
    }

    fn dispatch(&self, enc: &mut wgpu::CommandEncoder, pipe: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer], groups: (u32, u32)) {
        let bg = self.ctx.bind_group(pipe, buffers);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("mask"), timestamp_writes: None });
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }

    /// Records region + feather for `job` (ROI-sized alpha, one u32 per pixel).
    fn encode_region(&self, enc: &mut wgpu::CommandEncoder, job: &MaskJob) -> Result<RegionBufs> {
        let [x0, y0, w, h] = job.roi;
        if w == 0 || h == 0 {
            bail!("mask job with an empty ROI");
        }
        let n = w as u64 * h as u64;
        let mut entries = Vec::new();
        let mut verts: Vec<[f32; 2]> = Vec::new();
        for p in job.polys.iter().filter(|p| p.pts.len() >= 3) {
            entries.push(PolyEntry { offset: verts.len() as u32, count: p.pts.len() as u32, margin: p.margin, _pad: 0 });
            verts.extend(&p.pts);
        }
        let excl: Vec<u32> = match &job.exclude {
            Some(e) if e.len() as u64 == n => e.iter().map(|&v| v as u32).collect(),
            Some(e) => bail!("exclusion mask has {} px, ROI {w}x{h}", e.len()),
            None => Vec::new(),
        };
        let ctx = &self.ctx;
        let n_polys = entries.len() as u32;
        let params = ctx.uniform("region-params", &RegionParams { x0, y0, w, h, n_polys, n_rects: job.rects.len() as u32, has_excl: job.exclude.is_some() as u32, _pad: 0 });
        // Empty arrays still need one element's worth of binding (counts say 0 are used).
        if entries.is_empty() {
            entries.push(PolyEntry { offset: 0, count: 0, margin: 0.0, _pad: 0 });
        }
        if verts.is_empty() {
            verts.push([0.0; 2]);
        }
        let rect_list: Vec<[f32; 4]> = if job.rects.is_empty() { vec![[0.0; 4]] } else { job.rects.clone() };
        let polys = ctx.storage_init("region-polys", &entries);
        let verts = ctx.storage_init("region-verts", &verts);
        let rects = ctx.storage_init("region-rects", &rect_list);
        let excl = ctx.storage_init("region-excl", &excl);
        let bits = ctx.storage_rw("region-bits", n * 4);
        let groups = (w.div_ceil(16), h.div_ceil(16));
        self.dispatch(enc, &self.region, &[&params, &polys, &verts, &rects, &excl, &bits], groups);
        let alpha = ctx.storage_rw("region-alpha", n * 4);
        let ap = ctx.uniform("alpha-params", &AlphaParams { w, h, feather: self.feather_px, _pad: 0 });
        self.dispatch(enc, &self.alpha, &[&ap, &bits, &alpha], groups);
        Ok(RegionBufs { alpha })
    }

    /// One object's ROI alpha, read back (tests, previews).
    pub fn region_alpha(&self, job: &MaskJob) -> Result<GrayImage> {
        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("mask-region") });
        let r = self.encode_region(&mut enc, job)?;
        self.ctx.queue.submit([enc.finish()]);
        let [_, _, w, h] = job.roi;
        let a: Vec<u32> = self.ctx.read_back(&r.alpha, (w * h) as usize)?;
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

    /// Records the fill of one object into the working frame (one u32 per pixel).
    fn encode_fill(&self, enc: &mut wgpu::CommandEncoder, job: &MaskJob, fill: GpuFill, alpha: &wgpu::Buffer, frame_px: &wgpu::Buffer, frame_w: u32, frame_h: u32) -> Result<()> {
        let ctx = &self.ctx;
        let [px0, py0, pw, ph] = Self::patch(job, frame_w, frame_h);
        let [rx0, ry0, rw, rh] = job.roi;
        let n = pw as u64 * ph as u64;
        let groups = (pw.div_ceil(16), ph.div_ceil(16));
        // Inpaint falls back to the default blur over max_area_px (needs the alpha area).
        let fill = match fill {
            GpuFill::Inpaint { max_area_px } => {
                let a: Vec<u32> = ctx.read_back(alpha, (rw * rh) as usize)?;
                if a.iter().filter(|&&v| v > 0).count() as u64 <= max_area_px {
                    fill
                } else {
                    GpuFill::BlurMean { radius_frac: 0.25, noise: 6.0 }
                }
            }
            f => f,
        };
        let buf = ctx.storage_rw("fill-buf", n * 16);
        let (mode_init, block) = match fill {
            GpuFill::Pixelate { block_frac } => (1, ((block_frac * pw.min(ph) as f32) as u32).max(4)),
            _ => (0, 1),
        };
        let fp = ctx.uniform("fill-params", &FillParams { px0, py0, pw, ph, rx0, ry0, rw, rh, frame_w, mode: mode_init, block, _pad: 0 });
        let sums = ctx.storage_rw("fill-sums", 16);
        if mode_init == 0 {
            self.dispatch(enc, &self.mean, &[&fp, frame_px, alpha, &sums], groups);
        }
        self.dispatch(enc, &self.init, &[&fp, frame_px, alpha, &sums, &buf], groups);
        let (blend_mode, noise, solid) = match fill {
            GpuFill::BlurMean { radius_frac, noise } => {
                let r = ((radius_frac * pw.min(ph) as f32) as u32).max(3);
                let tmp = ctx.storage_rw("fill-tmp", n * 16);
                for _ in 0..3 {
                    for (vertical, (src, dst)) in [(0u32, (&buf, &tmp)), (1, (&tmp, &buf))] {
                        let lines = if vertical == 0 { ph } else { pw };
                        let bp = ctx.uniform("box-params", &BoxParams { w: pw, h: ph, r, vertical });
                        self.dispatch(enc, &self.box_pass, &[&bp, src, dst], (lines.div_ceil(64), 1));
                    }
                }
                (0, noise, 0)
            }
            GpuFill::Pixelate { .. } => (1, 0.0, 0),
            GpuFill::Solid { rgb } => (2, 0.0, rgb[0] as u32 | (rgb[1] as u32) << 8 | (rgb[2] as u32) << 16),
            GpuFill::Inpaint { .. } => {
                let tmp = ctx.storage_rw("fill-tmp", n * 16);
                let ip = ctx.uniform("inpaint-params", &InpaintParams { pw, ph, px0, py0, rx0, ry0, rw, rh });
                let iters = pw.max(ph).clamp(20, 200);
                for i in 0..iters {
                    let (src, dst) = if i % 2 == 0 { (&buf, &tmp) } else { (&tmp, &buf) };
                    self.dispatch(enc, &self.inpaint, &[&ip, alpha, src, dst], groups);
                }
                if iters % 2 == 1 {
                    enc.copy_buffer_to_buffer(&tmp, 0, &buf, 0, n * 16);
                }
                (1, 0.0, 0)
            }
        };
        let bp = ctx.uniform("blend-params", &BlendParams { px0, py0, pw, ph, rx0, ry0, rw, rh, frame_w, mode: blend_mode, seed: job.seed, solid, noise, _pad: [0; 3] });
        self.dispatch(enc, &self.blend, &[&bp, alpha, &buf, frame_px], groups);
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

    fn run(&self, w: u32, h: u32, frame: Option<&GpuRgb>, jobs: &[MaskJob], want_frame: bool) -> Result<(GrayImage, Option<RgbImage>)> {
        let ctx = &self.ctx;
        let n = w as u64 * h as u64;
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("masks") });
        let frame_px = frame.map(|f| {
            let px = ctx.storage_rw("frame-px", n * 4);
            let up = ctx.uniform("unpack-params", &PackParams { n: n as u32, mode: 0, _pad: [0; 2] });
            self.dispatch(&mut enc, &self.unpack, &[&up, &f.buf, &px], linear_groups(n));
            px
        });
        let mask = ctx.storage_rw("frame-mask", n * 4);
        for job in jobs {
            if frame.is_some() && job.fill.is_none() {
                continue;
            }
            let [x0, y0, rw, rh] = job.roi;
            if x0 + rw > w || y0 + rh > h {
                bail!("mask ROI {:?} outside the {w}x{h} frame", job.roi);
            }
            let r = self.encode_region(&mut enc, job)?;
            let cp = ctx.uniform("composite-params", &CompositeParams { x0, y0, w: rw, h: rh, frame_w: w, _pad: [0; 3] });
            self.dispatch(&mut enc, &self.composite, &[&cp, &r.alpha, &mask], (rw.div_ceil(16), rh.div_ceil(16)));
            let (Some(px), Some(fill)) = (&frame_px, job.fill) else { continue };
            // Inpaint's area check reads the alpha back: submit what is recorded so far.
            if matches!(fill, GpuFill::Inpaint { .. }) {
                let done = mem::replace(&mut enc, ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("masks") }));
                ctx.queue.submit([done.finish()]);
            }
            self.encode_fill(&mut enc, job, fill, &r.alpha, px, w, h)?;
        }
        let mask_u8 = ctx.storage_rw("mask-u8", n.div_ceil(4) * 4);
        let mp = ctx.uniform("pack-mask", &PackParams { n: n as u32, mode: 1, _pad: [0; 2] });
        self.dispatch(&mut enc, &self.pack, &[&mp, &mask, &mask_u8], linear_groups(n.div_ceil(4)));
        let rgb_out = match (&frame_px, want_frame) {
            (Some(px), true) => {
                let out = ctx.storage_rw("frame-rgb-out", (3 * n).div_ceil(4) * 4);
                let pp = ctx.uniform("pack-rgb", &PackParams { n: (3 * n) as u32, mode: 0, _pad: [0; 2] });
                self.dispatch(&mut enc, &self.pack, &[&pp, px, &out], linear_groups((3 * n).div_ceil(4)));
                Some(out)
            }
            _ => None,
        };
        ctx.queue.submit([enc.finish()]);
        let words: Vec<u32> = ctx.read_back(&mask_u8, n.div_ceil(4) as usize)?;
        let mut raw: Vec<u8> = bytemuck::cast_slice(&words).to_vec();
        raw.truncate(n as usize);
        let mask_img = GrayImage::from_raw(w, h, raw).expect("w x h");
        let frame_img = match rgb_out {
            Some(buf) => {
                let words: Vec<u32> = ctx.read_back(&buf, (3 * n).div_ceil(4) as usize)?;
                let mut raw: Vec<u8> = bytemuck::cast_slice(&words).to_vec();
                raw.truncate(3 * n as usize);
                Some(RgbImage::from_raw(w, h, raw).expect("w x h x 3"))
            }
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

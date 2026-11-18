//! Stage-1 segmenter: per-pixel "this is branding" probability for every frame, class-agnostic
//! and tuned for recall (look-alike text and signs may fire; stage 2 rejects them).
//!
//! Per frame, all on the GPU until the small maps are read back:
//! 1. `seg_input.wgsl`: the GPU-resident RGB frame is area-downscaled to 640 px wide (640x360
//!    for 16:9) and normalised (u8 / 255 - 0.5) straight into the net's input tensor
//!    (zero-padded to 640x384; no host round trip).
//! 2. The net ([`SegNet`]; Burn, see [`burn_net`]): a small U-Net (ml/seg_model.py), output
//!    sigmoid probability at input resolution (1/4 of 2560x1440).
//! 3. `seg_post.wgsl`: probability -> packed 8-bit probability map + thresholded mask.
//! 4. Read back (2 x 230 KB), connected components on the CPU ([`segments`]): segments with
//!    full-frame bounding boxes, plus the kept-segment mask at net resolution for the
//!    edge-aware upsampler (brandmask_gpu::GpuMaskUpsampler).

pub mod burn_net;
pub mod net;
pub mod segments;

use std::sync::Arc;

use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};
use image::GrayImage;

use brandmask_gpu::{GpuContext, GpuRgb};

pub use burn_net::BurnSegNet;
pub use net::{NetBuffer, NetInput, SegNet};
pub use segments::{find_segments, merge_fragments, Segment, SegmentConfig, MERGE_MIN_GAP_PX};

/// Width of the net's frame region (the frame is scaled to this width).
pub const NET_FRAME_W: u32 = 640;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InputParams {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    pw: u32,
    ph: u32,
    scale: f32,
    shift: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PostParams {
    w: u32,
    h: u32,
    pw: u32,
    nw: u32,
    threshold: f32,
    _pad: [u32; 3],
}

/// Net-resolution maps and segments of one frame.
pub struct SegOutput {
    /// Probability * 255 at net resolution (640x360 for 16:9).
    pub prob: GrayImage,
    /// Thresholded probability (255 = branding), before segment filtering.
    pub raw_mask: GrayImage,
    /// Pixels of the kept segments (255); the low-res alpha for the mask upsampler.
    pub mask: GrayImage,
    pub segments: Vec<Segment>,
    /// Frame pixels per net pixel (x, y).
    pub scale: [f64; 2],
}

pub struct Segmenter {
    ctx: Arc<GpuContext>,
    net: Box<dyn SegNet>,
    input: wgpu::ComputePipeline,
    post: wgpu::ComputePipeline,
    pub cfg: SegmentConfig,
}

impl Segmenter {
    /// The segmenter with the built-in (embedded) Burn model on `ctx`'s device.
    pub fn new(ctx: Arc<GpuContext>, cfg: SegmentConfig) -> Result<Segmenter> {
        let net = BurnSegNet::new(&ctx)?;
        Ok(Segmenter::with_net(ctx, Box::new(net), cfg))
    }

    pub fn with_net(ctx: Arc<GpuContext>, net: Box<dyn SegNet>, cfg: SegmentConfig) -> Segmenter {
        Segmenter {
            input: ctx.pipeline("seg-input", include_str!("shaders/seg_input.wgsl")),
            post: ctx.pipeline("seg-post", include_str!("shaders/seg_post.wgsl")),
            ctx,
            net,
            cfg,
        }
    }

    pub fn ctx(&self) -> &Arc<GpuContext> {
        &self.ctx
    }

    /// Net-resolution size of a `w` x `h` frame: 640 wide, height by the aspect ratio (at most
    /// the net's input height).
    pub fn net_dims(&self, w: u32, h: u32) -> (u32, u32) {
        let (_, ph) = self.net.size();
        (NET_FRAME_W, ((NET_FRAME_W as f64 * h as f64 / w as f64).round() as u32).clamp(1, ph))
    }

    /// Fills a fresh net input from `rgb` (one submission).
    pub fn prepare_input(&self, rgb: &GpuRgb) -> Result<NetInput> {
        let (pw, ph) = self.net.size();
        let (dw, dh) = self.net_dims(rgb.w, rgb.h);
        let input = self.net.new_input()?;
        let align = self.ctx.device.limits().min_storage_buffer_offset_alignment as u64;
        ensure!(input.buffer.offset % align == 0, "net input at offset {} (storage binding alignment {align})", input.buffer.offset);
        let p = self.ctx.uniform("seg-input-params", &InputParams { sw: rgb.w, sh: rgb.h, dw, dh, pw, ph, scale: 1.0 / 255.0, shift: -0.5 });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("seg-input"),
            layout: &self.input.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: rgb.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: input.buffer.binding() },
            ],
        });
        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("seg-input") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("seg-input"), timestamp_writes: None });
            pass.set_pipeline(&self.input);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(pw.div_ceil(16), ph.div_ceil(16), 1);
        }
        self.ctx.queue.submit([enc.finish()]);
        Ok(input)
    }

    /// The net's input values for `rgb` (blocking; for tests).
    pub fn input_values(&self, rgb: &GpuRgb) -> Result<Vec<f32>> {
        let input = self.prepare_input(rgb)?;
        self.net.read_input(&input)
    }

    /// Runs input, net and post-processing kernels; returns the packed maps buffer (`nw` words
    /// of probability, then `nw` words of mask; see shaders/seg_post.wgsl), net dims and nw.
    pub fn infer(&self, rgb: &GpuRgb) -> Result<(wgpu::Buffer, (u32, u32), u32)> {
        let (pw, _) = self.net.size();
        let (w, h) = self.net_dims(rgb.w, rgb.h);
        let input = self.prepare_input(rgb)?;
        let out = self.net.run(input)?;
        let nw = (w * h).div_ceil(4);
        let maps = self.ctx.storage_rw("seg-maps", 2 * nw as u64 * 4);
        let p = self.ctx.uniform("seg-post-params", &PostParams { w, h, pw, nw, threshold: self.cfg.threshold, _pad: [0; 3] });
        let bg = self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("seg-post"),
            layout: &self.post.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: p.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out.binding() },
                wgpu::BindGroupEntry { binding: 2, resource: maps.as_entire_binding() },
            ],
        });
        let mut enc = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("seg-post") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("seg-post"), timestamp_writes: None });
            pass.set_pipeline(&self.post);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(nw.div_ceil(256), 1, 1);
        }
        self.ctx.queue.submit([enc.finish()]);
        drop(out);
        Ok((maps, (w, h), nw))
    }

    /// Probability map and thresholded mask at net resolution (blocking read-back).
    pub fn maps(&self, rgb: &GpuRgb) -> Result<(GrayImage, GrayImage)> {
        let (buf, (w, h), nw) = self.infer(rgb)?;
        let words: Vec<u32> = self.ctx.read_back(&buf, 2 * nw as usize)?;
        let bytes: &[u8] = bytemuck::cast_slice(&words);
        let n = (w * h) as usize;
        let prob = GrayImage::from_raw(w, h, bytes[..n].to_vec()).expect("prob map size");
        let mask = GrayImage::from_raw(w, h, bytes[nw as usize * 4..nw as usize * 4 + n].to_vec()).expect("mask size");
        Ok((prob, mask))
    }

    /// Maps and segments of one frame.
    pub fn segment(&self, rgb: &GpuRgb) -> Result<SegOutput> {
        let (prob, raw_mask) = self.maps(rgb)?;
        let scale = [rgb.w as f64 / prob.width() as f64, rgb.h as f64 / prob.height() as f64];
        let (segments, mask) = find_segments(&raw_mask, &prob, scale, &self.cfg);
        Ok(SegOutput { prob, raw_mask, mask, segments, scale })
    }
}

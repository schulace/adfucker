//! Stage-1 segmenter: per-pixel "this is branding" probability for every frame, class-agnostic
//! and tuned for recall (look-alike text and signs may fire; stage 2 rejects them).
//!
//! Per frame, all on the GPU until the small maps are read back:
//! 1. The GPU-resident RGB frame is area-downscaled to 640 px wide (640x360 for 16:9) and
//!    normalised (u8 / 255 - 0.5) straight into the net's input tensor (zero-padded to 640x384;
//!    no host round trip; brandmask_gpu::GpuFrameOps::rgb_chw_into).
//! 2. The net ([`SegNet`]; Burn, see [`burn_net`]): a small U-Net (ml/seg_model.py), output
//!    sigmoid probability at input resolution (1/4 of 2560x1440).
//! 3. [`kernel::post`]: probability -> packed 8-bit probability map + thresholded mask.
//! 4. Read back (2 x 230 KB), connected components on the CPU ([`segments`]): segments with
//!    full-frame bounding boxes, plus the kept-segment mask at net resolution for the
//!    edge-aware upsampler (brandmask_gpu::GpuMaskUpsampler).

pub mod burn_net;
pub mod net;
pub mod segments;

use std::sync::Arc;

use anyhow::Result;
use cubecl::prelude::*;
use cubecl::server::Handle;
use image::GrayImage;

use brandmask_gpu::{GpuContext, GpuFrameOps, GpuRgb};

pub use burn_net::BurnSegNet;
pub use net::{NetBuffer, NetInput, SegNet};
pub use segments::{find_segments, merge_fragments, segments_mask, top_by_peak, Segment, SegmentConfig, MERGE_MIN_GAP_PX};

/// Width of the net's frame region (the frame is scaled to this width).
pub const NET_FRAME_W: u32 = 640;

/// The post-processing kernel (CubeCL).
mod kernel {
    use cubecl::prelude::*;

    /// Net output (f32 probability, `pw` columns per row) -> two packed 8-bit maps over the
    /// frame's `w` x `h` net pixels, 4 px per u32 word (the GpuGray layout): words [0, nw) the
    /// probability (round(p * 255)), words [nw, 2 nw) the mask (255 where p >= threshold). One
    /// unit per word.
    #[cube(launch)]
    pub fn post(prob: &[f32], dst: &mut [u32], w: u32, h: u32, pw: u32, nw: u32, threshold: f32) {
        let word = ABSOLUTE_POS as u32;
        if word >= nw {
            terminate!();
        }
        let mut pv = 0u32;
        let mut mv = 0u32;
        let n = w * h;
        for k in 0..4u32 {
            let i = word * 4 + k;
            if i < n {
                let y = i / w;
                let x = i - y * w;
                let p = f32::clamp(prob[(y * pw + x) as usize], 0.0, 1.0);
                pv |= u32::cast_from(f32::round(p * 255.0)) << (8 * k);
                if p >= threshold {
                    mv |= 255u32 << (8 * k);
                }
            }
        }
        dst[word as usize] = pv;
        dst[(nw + word) as usize] = mv;
    }
}

/// The packed maps of [`Segmenter::infer`] (2 `nw` words) -> probability and mask images.
pub fn unpack_maps(words: &[u32], (w, h): (u32, u32), nw: u32) -> (GrayImage, GrayImage) {
    let bytes: &[u8] = bytemuck::cast_slice(words);
    let n = (w * h) as usize;
    let prob = GrayImage::from_raw(w, h, bytes[..n].to_vec()).expect("prob map size");
    let mask = GrayImage::from_raw(w, h, bytes[nw as usize * 4..nw as usize * 4 + n].to_vec()).expect("mask size");
    (prob, mask)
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
    ops: GpuFrameOps,
    net: Box<dyn SegNet>,
    pub cfg: SegmentConfig,
}

impl Segmenter {
    /// The segmenter with the built-in (embedded) Burn model on `ctx`'s device.
    pub fn new(ctx: Arc<GpuContext>, cfg: SegmentConfig) -> Result<Segmenter> {
        let net = BurnSegNet::new(&ctx)?;
        Ok(Segmenter::with_net(ctx, Box::new(net), cfg))
    }

    /// The segmenter with an exported model's weights loaded at run time
    /// ([`BurnSegNet::from_export`]: `segmenter.safetensors` bytes, `segmenter.json` text).
    pub fn from_export(ctx: Arc<GpuContext>, safetensors: &[u8], meta_json: &str, cfg: SegmentConfig) -> Result<Segmenter> {
        let net = BurnSegNet::from_export(&ctx, safetensors, meta_json)?;
        Ok(Segmenter::with_net(ctx, Box::new(net), cfg))
    }

    pub fn with_net(ctx: Arc<GpuContext>, net: Box<dyn SegNet>, cfg: SegmentConfig) -> Segmenter {
        Segmenter { ops: GpuFrameOps::new(ctx.clone()), ctx, net, cfg }
    }

    pub fn ctx(&self) -> &Arc<GpuContext> {
        &self.ctx
    }

    /// The net's convolutions on brandmask's own kernel (on) or the framework's (off); see
    /// [`SegNet::set_kernel_conv`]. Returns whether the kernel is in use.
    pub fn set_kernel_conv(&self, on: bool) -> bool {
        self.net.set_kernel_conv(on)
    }

    /// Net-resolution size of a `w` x `h` frame: 640 wide, height by the aspect ratio (at most
    /// the net's input height).
    pub fn net_dims(&self, w: u32, h: u32) -> (u32, u32) {
        let (_, ph) = self.net.size();
        (NET_FRAME_W, ((NET_FRAME_W as f64 * h as f64 / w as f64).round() as u32).clamp(1, ph))
    }

    /// Fills a fresh net input from `rgb`.
    pub fn prepare_input(&self, rgb: &GpuRgb) -> Result<NetInput> {
        let (pw, ph) = self.net.size();
        let (dw, dh) = self.net_dims(rgb.w, rgb.h);
        let input = self.net.new_input()?;
        self.ops.rgb_chw_into(rgb, &input.buffer.handle, dw, dh, pw, ph, 1.0 / 255.0, -0.5);
        Ok(input)
    }

    /// The net's input values for `rgb` (blocking; for tests).
    pub fn input_values(&self, rgb: &GpuRgb) -> Result<Vec<f32>> {
        let input = self.prepare_input(rgb)?;
        self.net.read_input(&input)
    }

    /// Queues input, net and post-processing kernels; returns the packed maps buffer (`nw`
    /// words of probability, then `nw` words of mask; see [`kernel::post`]), net dims and nw.
    pub fn infer(&self, rgb: &GpuRgb) -> Result<(Handle, (u32, u32), u32)> {
        let (pw, _) = self.net.size();
        let (w, h) = self.net_dims(rgb.w, rgb.h);
        let input = self.prepare_input(rgb)?;
        let out = self.net.run(input)?;
        let nw = (w * h).div_ceil(4);
        let maps = self.ctx.alloc(2 * nw as u64 * 4);
        let dim = CubeDim::new_1d(256);
        let count = cubecl::calculate_cube_count_elemwise(&self.ctx.client, nw as usize, dim);
        kernel::post::launch(&self.ctx.client, count, dim, self.ctx.arg(&out.handle, out.len), self.ctx.arg(&maps, 2 * nw as usize), w, h, pw, nw, self.cfg.threshold);
        drop(out);
        Ok((maps, (w, h), nw))
    }

    /// Probability map and thresholded mask at net resolution (blocking read-back).
    pub fn maps(&self, rgb: &GpuRgb) -> Result<(GrayImage, GrayImage)> {
        let (buf, dims, nw) = self.infer(rgb)?;
        let words: Vec<u32> = self.ctx.read(&buf, 2 * nw as usize)?;
        Ok(unpack_maps(&words, dims, nw))
    }

    /// [`Segmenter::maps`] without blocking the thread (wasm: the browser's event loop).
    pub async fn maps_async(&self, rgb: &GpuRgb) -> Result<(GrayImage, GrayImage)> {
        let (buf, dims, nw) = self.infer(rgb)?;
        let words: Vec<u32> = self.ctx.read_async(&buf, 2 * nw as usize).await?;
        Ok(unpack_maps(&words, dims, nw))
    }

    /// Maps and segments of one frame.
    pub fn segment(&self, rgb: &GpuRgb) -> Result<SegOutput> {
        let (prob, raw_mask) = self.maps(rgb)?;
        Ok(self.segments_of(rgb.w, rgb.h, prob, raw_mask))
    }

    /// [`Segmenter::segment`] without blocking the thread.
    pub async fn segment_async(&self, rgb: &GpuRgb) -> Result<SegOutput> {
        let (prob, raw_mask) = self.maps_async(rgb).await?;
        Ok(self.segments_of(rgb.w, rgb.h, prob, raw_mask))
    }

    /// Segments (CPU) of a `w` x `h` frame's maps.
    pub fn segments_of(&self, w: u32, h: u32, prob: GrayImage, raw_mask: GrayImage) -> SegOutput {
        let scale = [w as f64 / prob.width() as f64, h as f64 / prob.height() as f64];
        let (segments, mask) = find_segments(&raw_mask, &prob, scale, &self.cfg);
        SegOutput { prob, raw_mask, mask, segments, scale }
    }
}

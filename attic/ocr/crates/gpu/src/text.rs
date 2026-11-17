//! Text branch kernels: a batched conv net with per-axis kernel/stride/dilation/padding
//! (`shaders/text_conv.wgsl`; the text-region map net and the CTC line recogniser of
//! `ml/train_text.py`), and rectified gray text-line crops sampled straight from the
//! GPU-resident RGB frame (`shaders/text_crop.wgsl`).

use std::mem;
use std::sync::Arc;

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};

use crate::context::GpuContext;
use crate::frame::GpuRgb;

/// One convolution layer; `weight` is `[cout][cin][kh][kw]` (PyTorch layout).
#[derive(Clone, Debug)]
pub struct TextConv {
    pub cin: u32,
    pub cout: u32,
    pub kh: u32,
    pub kw: u32,
    pub sh: u32,
    pub sw: u32,
    pub dh: u32,
    pub dw: u32,
    pub ph: u32,
    pub pw: u32,
    pub relu: bool,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl TextConv {
    fn out_w(&self, n: u32) -> u32 {
        (n + 2 * self.pw).saturating_sub(self.dw * (self.kw - 1) + 1) / self.sw + 1
    }

    fn out_h(&self, n: u32) -> u32 {
        (n + 2 * self.ph).saturating_sub(self.dh * (self.kh - 1) + 1) / self.sh + 1
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvParams {
    n: u32,
    cin: u32,
    cout: u32,
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    dh: u32,
    dw: u32,
    ph: u32,
    pw: u32,
    relu: u32,
}

struct GpuLayer {
    layer: TextConv,
    weight: wgpu::Buffer,
    bias: wgpu::Buffer,
}

/// Largest activation tensor one run may allocate (WebGPU's default storage binding limit is
/// 128 MiB); callers split bigger batches with [`GpuTextNet::max_batch`].
pub const MAX_ACTIVATION_BYTES: u64 = 96 << 20;

pub struct GpuTextNet {
    ctx: Arc<GpuContext>,
    layers: Vec<GpuLayer>,
    conv: wgpu::ComputePipeline,
}

impl GpuTextNet {
    pub fn new(ctx: Arc<GpuContext>, layers: &[TextConv]) -> Result<GpuTextNet> {
        if layers.is_empty() {
            bail!("text net has no layers");
        }
        for (i, l) in layers.iter().enumerate() {
            if l.kh == 0 || l.kw == 0 || l.sh == 0 || l.sw == 0 || l.dh == 0 || l.dw == 0 {
                bail!("layer {i}: kernel, stride and dilation must be >= 1");
            }
            if l.weight.len() != (l.cout * l.cin * l.kh * l.kw) as usize || l.bias.len() != l.cout as usize {
                bail!("layer {i}: {} weights / {} biases for cout {} cin {} kernel {}x{}", l.weight.len(), l.bias.len(), l.cout, l.cin, l.kh, l.kw);
            }
            if i > 0 && layers[i - 1].cout != l.cin {
                bail!("layer {i}: cin {} but the previous layer has cout {}", l.cin, layers[i - 1].cout);
            }
        }
        let conv = ctx.pipeline("text-conv", include_str!("shaders/text_conv.wgsl"));
        let layers = layers
            .iter()
            .map(|l| GpuLayer { weight: ctx.storage_init("text-conv-weight", &l.weight), bias: ctx.storage_init("text-conv-bias", &l.bias), layer: l.clone() })
            .collect();
        Ok(GpuTextNet { ctx, layers, conv })
    }

    pub fn input_channels(&self) -> u32 {
        self.layers[0].layer.cin
    }

    /// Output (channels, width, height) for an input of `w` x `h`.
    pub fn output_dims(&self, w: u32, h: u32) -> (u32, u32, u32) {
        let (w, h) = self.layers.iter().fold((w, h), |(w, h), l| (l.layer.out_w(w), l.layer.out_h(h)));
        (self.layers[self.layers.len() - 1].layer.cout, w, h)
    }

    /// Images of `w` x `h` per run that keep every activation under [`MAX_ACTIVATION_BYTES`]
    /// (and the dispatch z dimension under 65535).
    pub fn max_batch(&self, w: u32, h: u32) -> u32 {
        let (mut cw, mut ch) = (w, h);
        let mut worst = self.input_channels() as u64 * w as u64 * h as u64 * 4;
        let mut widest = 1;
        for gl in &self.layers {
            (cw, ch) = (gl.layer.out_w(cw), gl.layer.out_h(ch));
            worst = worst.max(gl.layer.cout as u64 * cw as u64 * ch as u64 * 4);
            widest = widest.max(gl.layer.cout);
        }
        ((MAX_ACTIVATION_BYTES / worst.max(1)) as u32).min(65535 / widest).max(1)
    }

    /// Runs the net on a host NCHW f32 batch of `n` images of `w` x `h`; returns the NCHW
    /// output and its (w, h).
    pub fn run(&self, input: &[f32], n: u32, w: u32, h: u32) -> Result<(Vec<f32>, u32, u32)> {
        if input.len() != (n * self.input_channels() * w * h) as usize {
            bail!("input has {} values, expected {n} x {} x {w} x {h}", input.len(), self.input_channels());
        }
        self.run_buffer(&self.ctx.storage_init("text-conv-input", input), n, w, h)
    }

    /// Runs the net on a GPU-resident NCHW f32 batch (work recorded earlier on the queue is
    /// ordered before it).
    pub fn run_buffer(&self, input: &wgpu::Buffer, n: u32, w: u32, h: u32) -> Result<(Vec<f32>, u32, u32)> {
        if n == 0 {
            bail!("empty batch");
        }
        if n > self.max_batch(w, h) {
            bail!("batch of {n} {w}x{h} images exceeds max_batch {}", self.max_batch(w, h));
        }
        let ctx = &self.ctx;
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("text-net") });
        let mut cur: Option<wgpu::Buffer> = None;
        let (mut cw, mut ch) = (w, h);
        let mut keep = Vec::new();
        for gl in &self.layers {
            let l = &gl.layer;
            let (ow, oh) = (l.out_w(cw), l.out_h(ch));
            let out = ctx.storage_rw("text-conv-out", (n * l.cout * ow * oh) as u64 * 4);
            let p = ctx.uniform(
                "text-conv-params",
                &ConvParams { n, cin: l.cin, cout: l.cout, in_w: cw, in_h: ch, out_w: ow, out_h: oh, kh: l.kh, kw: l.kw, sh: l.sh, sw: l.sw, dh: l.dh, dw: l.dw, ph: l.ph, pw: l.pw, relu: l.relu as u32 },
            );
            let src = cur.as_ref().unwrap_or(input);
            let bg = ctx.bind_group(&self.conv, &[&p, src, &gl.weight, &gl.bias, &out]);
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("text-conv"), timestamp_writes: None });
                pass.set_pipeline(&self.conv);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(ow.div_ceil(8), oh.div_ceil(8), n * l.cout);
            }
            keep.push(p);
            if let Some(prev) = mem::replace(&mut cur, Some(out)) {
                keep.push(prev);
            }
            (cw, ch) = (ow, oh);
        }
        ctx.queue.submit([enc.finish()]);
        let cout = self.layers[self.layers.len() - 1].layer.cout;
        let out = cur.expect("at least one layer");
        Ok((ctx.read_back(&out, (n * cout * cw * ch) as usize)?, cw, ch))
    }
}

/// One text-line crop: frame px `origin + d * a + n * b` for a in [0, length), b in
/// [0, line_h), resampled to `width` x the cropper's height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropSpec {
    pub origin: [f32; 2],
    pub d: [f32; 2],
    pub n: [f32; 2],
    pub length: f32,
    pub line_h: f32,
    pub width: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CropParams {
    frame_w: u32,
    frame_h: u32,
    n: u32,
    height: u32,
    max_w: u32,
    scale: f32,
    shift: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CropGpu {
    ox: f32,
    oy: f32,
    dx: f32,
    dy: f32,
    nx: f32,
    ny: f32,
    step_u: f32,
    step_v: f32,
    width: u32,
    nsx: u32,
    nsy: u32,
    _pad: u32,
}

/// Samples per crop px along one axis: enough to cover a source step of `step` px (up to 4).
fn supersamples(step: f32) -> u32 {
    (step.ceil() as u32).clamp(1, 4)
}

pub struct GpuTextCropper {
    ctx: Arc<GpuContext>,
    pipe: wgpu::ComputePipeline,
}

impl GpuTextCropper {
    pub fn new(ctx: Arc<GpuContext>) -> GpuTextCropper {
        GpuTextCropper { pipe: ctx.pipeline("text-crop", include_str!("shaders/text_crop.wgsl")), ctx }
    }

    /// Records the crops of `frame` into a `[specs.len()][1][height][max_w]` f32 tensor
    /// (`gray * scale + shift`, 0 past each crop's width); returns it and max_w.
    pub fn crops(&self, enc: &mut wgpu::CommandEncoder, frame: &GpuRgb, specs: &[CropSpec], height: u32, scale: f32, shift: f32) -> Result<(wgpu::Buffer, u32)> {
        if specs.is_empty() || height == 0 || specs.iter().any(|s| s.width == 0) {
            bail!("crops: need >= 1 crop of non-zero size");
        }
        let max_w = specs.iter().map(|s| s.width).max().unwrap_or(1);
        let gpu: Vec<CropGpu> = specs
            .iter()
            .map(|s| {
                let (step_u, step_v) = (s.length / s.width as f32, s.line_h / height as f32);
                CropGpu {
                    ox: s.origin[0],
                    oy: s.origin[1],
                    dx: s.d[0],
                    dy: s.d[1],
                    nx: s.n[0],
                    ny: s.n[1],
                    step_u,
                    step_v,
                    width: s.width,
                    nsx: supersamples(step_u),
                    nsy: supersamples(step_v),
                    _pad: 0,
                }
            })
            .collect();
        let n = specs.len() as u32;
        let out = self.ctx.storage_rw("text-crops", (n * height * max_w) as u64 * 4);
        let p = self.ctx.uniform("text-crop-params", &CropParams { frame_w: frame.w, frame_h: frame.h, n, height, max_w, scale, shift, _pad: 0 });
        let cb = self.ctx.storage_init("text-crop-specs", &gpu);
        let bg = self.ctx.bind_group(&self.pipe, &[&p, &frame.buf, &cb, &out]);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("text-crop"), timestamp_writes: None });
        pass.set_pipeline(&self.pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(max_w.div_ceil(16), height.div_ceil(4), n);
        drop(pass);
        Ok((out, max_w))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::GpuFrameOps;
    use image::{Rgb, RgbImage};

    fn ctx() -> Arc<GpuContext> {
        Arc::new(GpuContext::new().expect("GPU adapter"))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(cin: u32, cout: u32, kh: u32, kw: u32, s: (u32, u32), d: (u32, u32), p: (u32, u32), relu: bool, weight: Vec<f32>, bias: Vec<f32>) -> TextConv {
        TextConv { cin, cout, kh, kw, sh: s.0, sw: s.1, dh: d.0, dw: d.1, ph: p.0, pw: p.1, relu, weight, bias }
    }

    #[test]
    fn column_kernel_collapses_height_per_image() {
        // 2 images of 3x4 (w x h), image i pixel (x, y) = 100 i + 10 y + x. A 4x1 kernel of
        // ones, no padding: out (x) = sum_y = 400 i + 60 + 4 x; bias 0.5.
        let input: Vec<f32> = (0..2).flat_map(|i| (0..4).flat_map(move |y| (0..3).map(move |x| (100 * i + 10 * y + x) as f32))).collect();
        let net = GpuTextNet::new(ctx(), &[conv(1, 1, 4, 1, (1, 1), (1, 1), (0, 0), false, vec![1.0; 4], vec![0.5])]).unwrap();
        assert_eq!(net.output_dims(3, 4), (1, 3, 1));
        let (out, w, h) = net.run(&input, 2, 3, 4).unwrap();
        assert_eq!((w, h), (3, 1));
        for i in 0..2 {
            for x in 0..3 {
                assert_eq!(out[i * 3 + x], (400 * i + 60 + 4 * x) as f32 + 0.5, "image {i} x {x}");
            }
        }
    }

    #[test]
    fn anisotropic_stride_padding_dilation_and_channels() {
        // 1 image, 2 channels of 6x4, channel c pixel (x, y) = 100 c + 10 y + x.
        let input: Vec<f32> = (0..2).flat_map(|c| (0..4).flat_map(move |y| (0..6).map(move |x| (100 * c + 10 * y + x) as f32))).collect();
        // kernel 1x3 (kh 1, kw 3), stride (2, 1), dilation (1, 2), padding (0, 2):
        // out (ox, oy) reads row 2 oy, columns ox - 2, ox, ox + 2.
        // out 0: channel 1, right tap only -> pixel (ox + 2, 2 oy) of channel 1 (0 past the edge).
        // out 1: -(channel 0 centre tap) + 3, ReLU.
        let mut w = vec![0.0f32; 2 * 2 * 3];
        w[3 + 2] = 1.0; // [out 0][in 1][0][2]
        w[2 * 3 + 1] = -1.0; // [out 1][in 0][0][1]
        let net = GpuTextNet::new(ctx(), &[conv(2, 2, 1, 3, (2, 1), (1, 2), (0, 2), true, w, vec![0.0, 3.0])]).unwrap();
        let (out, ow, oh) = net.run(&input, 1, 6, 4).unwrap();
        assert_eq!((ow, oh), (6, 2));
        for oy in 0..2usize {
            for ox in 0..6usize {
                let want0 = if ox + 2 < 6 { (100 + 20 * oy + ox + 2) as f32 } else { 0.0 };
                assert_eq!(out[oy * 6 + ox], want0, "out 0 at ({ox}, {oy})");
                let want1 = (3.0 - (20 * oy + ox) as f32).max(0.0);
                assert_eq!(out[12 + oy * 6 + ox], want1, "out 1 at ({ox}, {oy})");
            }
        }
    }

    #[test]
    fn batches_are_independent_and_shapes_are_checked() {
        // 3x3 box with zero padding on two constant images (1 and 2): corners 4 v, edges 6 v,
        // centre 9 v; a second 1x1 layer doubles.
        let input: Vec<f32> = [1.0f32, 2.0].iter().flat_map(|&v| [v; 9]).collect();
        let net = GpuTextNet::new(ctx(), &[conv(1, 1, 3, 3, (1, 1), (1, 1), (1, 1), false, vec![1.0; 9], vec![0.0]), conv(1, 1, 1, 1, (1, 1), (1, 1), (0, 0), false, vec![2.0], vec![0.0])]).unwrap();
        let (out, _, _) = net.run(&input, 2, 3, 3).unwrap();
        let unit = [4.0, 6.0, 4.0, 6.0, 9.0, 6.0, 4.0, 6.0, 4.0];
        for i in 0..2 {
            for k in 0..9 {
                assert_eq!(out[i * 9 + k], 2.0 * (i + 1) as f32 * unit[k]);
            }
        }
        assert!(net.run(&input, 3, 3, 3).is_err());
        assert!(GpuTextNet::new(ctx(), &[conv(1, 2, 3, 1, (1, 1), (1, 1), (0, 0), false, vec![0.0; 3], vec![0.0; 2])]).is_err());
        assert!(net.max_batch(64, 32) >= 1);
    }

    #[test]
    fn crops_sample_linear_ramps_exactly() {
        // Frame 40x30, R = G = B = 4 x + 2 (sampled at pixel centres): bilinear reproduces the
        // linear function inside the frame, so gray(px, py) = 4 (px - 0.5) + 2 = 4 px.
        let o = GpuFrameOps::new(ctx());
        let img = RgbImage::from_fn(40, 30, |x, _| {
            let v = (4 * x + 2).min(255) as u8;
            Rgb([v, v, v])
        });
        let frame = o.upload_rgb(&img);
        let cropper = GpuTextCropper::new(o.ctx().clone());
        // Crop 0: axis-aligned, 8 px long from x = 10, 1 crop px per frame px (1 sample):
        // crop px cx samples px = 10 + cx + 0.5 -> 4 px. Height 4 over 2 frame px: rows
        // don't matter (ramp in x only).
        // Crop 1: rotated 90 degrees (d = +y, n = -x), so gray is constant along a and
        // varies along b: px = 30 - b, b = (cy + 0.5) * 0.5.
        // Crop 2: same as 0 but width 4 over length 8 -> 2 x 2 samples per px, mean = centre.
        let specs = [
            CropSpec { origin: [10.0, 5.0], d: [1.0, 0.0], n: [0.0, 1.0], length: 8.0, line_h: 4.0, width: 8 },
            CropSpec { origin: [30.0, 5.0], d: [0.0, 1.0], n: [-1.0, 0.0], length: 8.0, line_h: 2.0, width: 8 },
            CropSpec { origin: [10.0, 5.0], d: [1.0, 0.0], n: [0.0, 1.0], length: 8.0, line_h: 4.0, width: 4 },
        ];
        let mut enc = o.encoder();
        let (buf, max_w) = cropper.crops(&mut enc, &frame, &specs, 4, 1.0, -1.0).unwrap();
        o.submit(enc);
        assert_eq!(max_w, 8);
        let v: Vec<f32> = o.ctx().read_back(&buf, 3 * 4 * 8).unwrap();
        let at = |i: usize, cy: usize, cx: usize| v[(i * 4 + cy) * 8 + cx];
        for cy in 0..4 {
            for cx in 0..8 {
                let want0 = 4.0 * (10.0 + cx as f32 + 0.5) - 1.0;
                assert!((at(0, cy, cx) - want0).abs() < 1e-3, "crop 0 ({cx}, {cy}): {} vs {want0}", at(0, cy, cx));
                let want1 = 4.0 * (30.0 - (cy as f32 + 0.5) * 0.5) - 1.0;
                assert!((at(1, cy, cx) - want1).abs() < 1e-3, "crop 1 ({cx}, {cy}): {} vs {want1}", at(1, cy, cx));
                if cx < 4 {
                    let want2 = 4.0 * (10.0 + 2.0 * cx as f32 + 1.0) - 1.0;
                    assert!((at(2, cy, cx) - want2).abs() < 1e-3, "crop 2 ({cx}, {cy}): {} vs {want2}", at(2, cy, cx));
                } else {
                    assert_eq!(at(2, cy, cx), 0.0, "crop 2 padding ({cx}, {cy})");
                }
            }
        }
    }

    #[test]
    fn crops_clamp_to_the_frame_edge_and_convert_colour_to_gray() {
        // Constant colour (200, 100, 50): gray = 59.8 + 58.7 + 5.7 = 124.2 everywhere,
        // including samples far outside the frame (clamp to edge).
        let o = GpuFrameOps::new(ctx());
        let frame = o.upload_rgb(&RgbImage::from_pixel(5, 3, Rgb([200, 100, 50])));
        let cropper = GpuTextCropper::new(o.ctx().clone());
        let spec = CropSpec { origin: [-20.0, -10.0], d: [0.6, 0.8], n: [-0.8, 0.6], length: 60.0, line_h: 30.0, width: 6 };
        let mut enc = o.encoder();
        let (buf, _) = cropper.crops(&mut enc, &frame, &[spec], 3, 0.5, 1.0).unwrap();
        o.submit(enc);
        let v: Vec<f32> = o.ctx().read_back(&buf, 18).unwrap();
        assert!(v.iter().all(|&g| (g - (124.2 * 0.5 + 1.0)).abs() < 1e-3), "{v:?}");
    }
}

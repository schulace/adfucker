//! Branding-region proposal net on the GPU: a small stack of 2-D convolutions (CHW, f32,
//! zero padding, optional ReLU) over a heavily downscaled RGB frame, producing one logit per
//! coarse cell of the native frame. The weights come from `ml/train_proposal.py` (loaded by
//! brandmask-detect); each layer is one dispatch of `shaders/conv2d.wgsl`.

use std::mem;
use std::sync::Arc;

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};

use crate::context::GpuContext;

/// One convolution layer; `weight` is `[cout][cin][k][k]` (PyTorch layout).
#[derive(Clone, Debug)]
pub struct ConvLayer {
    pub cin: u32,
    pub cout: u32,
    pub k: u32,
    pub stride: u32,
    pub dilation: u32,
    pub pad: u32,
    pub relu: bool,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl ConvLayer {
    fn out_dim(&self, n: u32) -> u32 {
        (n + 2 * self.pad - self.dilation * (self.k - 1) - 1) / self.stride + 1
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ConvParams {
    cin: u32,
    cout: u32,
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    k: u32,
    stride: u32,
    dilation: u32,
    pad: u32,
    relu: u32,
    _pad: u32,
}

/// Layer weights uploaded once.
struct GpuLayer {
    layer: ConvLayer,
    weight: wgpu::Buffer,
    bias: wgpu::Buffer,
}

pub struct GpuConvNet {
    ctx: Arc<GpuContext>,
    layers: Vec<GpuLayer>,
    conv: wgpu::ComputePipeline,
}

impl GpuConvNet {
    pub fn new(ctx: Arc<GpuContext>, layers: &[ConvLayer]) -> Result<GpuConvNet> {
        if layers.is_empty() {
            bail!("conv net has no layers");
        }
        for (i, l) in layers.iter().enumerate() {
            if l.k == 0 || l.stride == 0 || l.dilation == 0 {
                bail!("layer {i}: k, stride and dilation must be >= 1");
            }
            if l.weight.len() != (l.cout * l.cin * l.k * l.k) as usize || l.bias.len() != l.cout as usize {
                bail!("layer {i}: {} weights / {} biases for cout {} cin {} k {}", l.weight.len(), l.bias.len(), l.cout, l.cin, l.k);
            }
            if i > 0 && layers[i - 1].cout != l.cin {
                bail!("layer {i}: cin {} but the previous layer has cout {}", l.cin, layers[i - 1].cout);
            }
        }
        let conv = ctx.pipeline("conv2d", include_str!("shaders/conv2d.wgsl"));
        let layers = layers
            .iter()
            .map(|l| GpuLayer { weight: ctx.storage_init("conv-weight", &l.weight), bias: ctx.storage_init("conv-bias", &l.bias), layer: l.clone() })
            .collect();
        Ok(GpuConvNet { ctx, layers, conv })
    }

    /// Output (channels, width, height) for an input of `w` x `h`.
    pub fn output_dims(&self, w: u32, h: u32) -> (u32, u32, u32) {
        let (w, h) = self.layers.iter().fold((w, h), |(w, h), l| (l.layer.out_dim(w), l.layer.out_dim(h)));
        (self.layers[self.layers.len() - 1].layer.cout, w, h)
    }

    /// Runs the net on a host CHW f32 input of `w` x `h`; returns the CHW output and its (w, h).
    pub fn run(&self, input: &[f32], w: u32, h: u32) -> Result<(Vec<f32>, u32, u32)> {
        let cin = self.layers[0].layer.cin;
        if input.len() != (cin * w * h) as usize {
            bail!("input has {} values, expected {cin} x {w} x {h}", input.len());
        }
        self.run_buffer(self.ctx.storage_init("conv-input", input), w, h)
    }

    /// Runs the net on a GPU-resident CHW f32 input of `w` x `h` (work recorded earlier on
    /// the queue is ordered before it).
    pub fn run_buffer(&self, input: wgpu::Buffer, w: u32, h: u32) -> Result<(Vec<f32>, u32, u32)> {
        let ctx = &self.ctx;
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("conv-net") });
        let mut cur = input;
        let (mut cw, mut ch) = (w, h);
        let mut keep = Vec::new();
        for gl in &self.layers {
            let l = &gl.layer;
            let (ow, oh) = (l.out_dim(cw), l.out_dim(ch));
            let out = ctx.storage_rw("conv-out", (l.cout * ow * oh) as u64 * 4);
            let p = ctx.uniform(
                "conv-params",
                &ConvParams { cin: l.cin, cout: l.cout, in_w: cw, in_h: ch, out_w: ow, out_h: oh, k: l.k, stride: l.stride, dilation: l.dilation, pad: l.pad, relu: l.relu as u32, _pad: 0 },
            );
            let bg = ctx.bind_group(&self.conv, &[&p, &cur, &gl.weight, &gl.bias, &out]);
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("conv2d"), timestamp_writes: None });
                pass.set_pipeline(&self.conv);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(ow.div_ceil(8), oh.div_ceil(8), l.cout);
            }
            keep.push(p);
            keep.push(mem::replace(&mut cur, out));
            (cw, ch) = (ow, oh);
        }
        ctx.queue.submit([enc.finish()]);
        let cout = self.layers[self.layers.len() - 1].layer.cout;
        Ok((ctx.read_back(&cur, (cout * cw * ch) as usize)?, cw, ch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> Arc<GpuContext> {
        Arc::new(GpuContext::new().expect("GPU adapter"))
    }

    fn layer(cin: u32, cout: u32, k: u32, stride: u32, dilation: u32, pad: u32, relu: bool, weight: Vec<f32>, bias: Vec<f32>) -> ConvLayer {
        ConvLayer { cin, cout, k, stride, dilation, pad, relu, weight, bias }
    }

    #[test]
    fn box_kernel_sums_neighbours_with_zero_padding() {
        // 3x3 ones on a constant 2.0 image (5x4): interior 18, edges 12, corners 8; +1 bias.
        let net = GpuConvNet::new(ctx(), &[layer(1, 1, 3, 1, 1, 1, false, vec![1.0; 9], vec![1.0])]).unwrap();
        let (out, w, h) = net.run(&[2.0; 20], 5, 4).unwrap();
        assert_eq!((w, h), (5, 4));
        for y in 0..4 {
            for x in 0..5 {
                let nx = if x == 0 || x == 4 { 2.0 } else { 3.0 };
                let ny = if y == 0 || y == 3 { 2.0 } else { 3.0 };
                assert_eq!(out[y * 5 + x], 2.0 * nx * ny + 1.0, "({x}, {y})");
            }
        }
    }

    #[test]
    fn stride_dilation_channels_and_relu() {
        // Input: 2 channels of 8x8, channel c pixel (x, y) = 100c + 10y + x.
        let input: Vec<f32> = (0..2).flat_map(|c| (0..8).flat_map(move |y| (0..8).map(move |x| (100 * c + 10 * y + x) as f32))).collect();
        // Out 0: channel 1 tap at kernel (0, 0) only -> pixel (x - 2, y - 2) with dilation 2,
        // pad 2, stride 2. Out 1: minus channel 0 at the centre tap, through ReLU -> 0.
        let mut w = vec![0.0f32; 2 * 2 * 9];
        w[9] = 1.0; // [out 0][in 1][0][0]
        w[2 * 9 + 4] = -1.0; // [out 1][in 0][1][1]
        let net = GpuConvNet::new(ctx(), &[layer(2, 2, 3, 2, 2, 2, true, w, vec![0.0, 0.5])]).unwrap();
        let (out, ow, oh) = net.run(&input, 8, 8).unwrap();
        assert_eq!((ow, oh), (4, 4));
        assert_eq!(net.output_dims(8, 8), (2, 4, 4));
        for oy in 0..4i32 {
            for ox in 0..4i32 {
                let (sx, sy) = (2 * ox - 2, 2 * oy - 2);
                let want = if sx >= 0 && sy >= 0 { (100 + 10 * sy + sx) as f32 } else { 0.0 };
                assert_eq!(out[(oy * 4 + ox) as usize], want, "out 0 at ({ox}, {oy})");
                let centre = (10 * 2 * oy + 2 * ox) as f32;
                assert_eq!(out[16 + (oy * 4 + ox) as usize], (0.5 - centre).max(0.0), "out 1 at ({ox}, {oy})");
            }
        }
    }

    #[test]
    fn layers_chain_and_bad_shapes_are_rejected() {
        // 1x1 conv doubling, then 1x1 conv adding 3: f(v) = 2v + 3.
        let net = GpuConvNet::new(ctx(), &[layer(1, 1, 1, 1, 1, 0, false, vec![2.0], vec![0.0]), layer(1, 1, 1, 1, 1, 0, false, vec![1.0], vec![3.0])]).unwrap();
        let (out, _, _) = net.run(&[1.0, -4.0, 0.25], 3, 1).unwrap();
        assert_eq!(out, vec![5.0, -5.0, 3.5]);
        assert!(GpuConvNet::new(ctx(), &[layer(1, 2, 3, 1, 1, 1, false, vec![0.0; 9], vec![0.0; 2])]).is_err());
        assert!(GpuConvNet::new(ctx(), &[layer(1, 1, 1, 1, 1, 0, false, vec![1.0], vec![0.0]), layer(2, 1, 1, 1, 1, 0, false, vec![1.0; 2], vec![0.0])]).is_err());
    }
}

//! [`SegNet`] on Burn (=0.22.1, wgpu backend) running on our own wgpu device. The model code is
//! generated at build time by burn-onnx from model/segmenter.onnx (see build.rs), weights
//! embedded. The only module that names Burn / CubeCL types.

use anyhow::{anyhow, ensure, Result};
use burn::backend::wgpu::CubeBackend;
use burn::backend::Wgpu;
use burn::module::{Module, ModuleMapper, Param};
use burn::tensor::{Device, Tensor};
use cubecl::prelude::*;

use brandmask_gpu::GpuContext;

use crate::net::{NetBuffer, NetInput, SegNet};

#[allow(clippy::all, unused)]
mod model {
    include!(concat!(env!("OUT_DIR"), "/model/segmenter.rs"));
}

/// Input / output plane size of the exported model (ml/seg_export.py).
pub const NET_W: u32 = 640;
pub const NET_H: u32 = 384;

pub struct BurnSegNet {
    model: model::Model,
    device: Device,
}

/// The buffer of a Burn tensor, with the tensor itself as the pin. Resolving executes (queues)
/// the fused ops that produce `t`, ahead of anything we launch on the client afterwards.
fn tensor_buffer<const D: usize>(t: &Tensor<D>) -> Result<NetBuffer> {
    let fused = t.clone().try_into_primitive::<Wgpu>().map_err(|e| anyhow!("burn tensor is not a wgpu tensor: {e:?}"))?;
    let prim = fused.client.clone().resolve_tensor_float::<CubeBackend>(fused);
    let len: usize = t.dims().iter().product();
    // The allocation may be padded past the elements (small tensors, e.g. conv weights).
    ensure!(prim.is_contiguous() && prim.handle.size() as usize >= len * size_of::<f32>(), "burn tensor is not contiguous (shape {:?}, strides {:?}, {} bytes)", prim.meta.shape(), prim.meta.strides(), prim.handle.size());
    Ok(NetBuffer::new(prim.handle.clone(), len, Box::new(t.clone())))
}

/// OIHW -> OHWI copy of a conv weight (`c` input channels, `hw` kernel taps). One unit per
/// destination element.
#[cube(launch)]
fn oihw_to_ohwi(src: &[f32], dst: &mut [f32], c: u32, hw: u32, n: u32) {
    let j = ABSOLUTE_POS as u32;
    if j >= n {
        terminate!();
    }
    let per_out = c * hw;
    let o = j / per_out;
    let r = j - o * per_out;
    let p = r / c;
    let ci = r - p * c;
    dst[j as usize] = src[(o * per_out + ci * hw + p) as usize];
}

/// Stores every conv weight channels-last (OHWI memory behind the same OIHW logical view).
///
/// Burn's CubeCL convolutions run on NHWC: each call permutes input and weight to channels-last
/// and copies whichever is not contiguous that way. Activations stay channels-last from one conv
/// to the next, but the weights were exported OIHW, so every conv re-copied its weight every
/// frame (25 extra kernel launches per frame). Laid out OHWI once at load, the permute is a
/// free view. Same values, same logical shape: only the strides differ.
struct ChannelsLastWeights<'a> {
    ctx: &'a GpuContext,
    err: Option<anyhow::Error>,
}

impl ChannelsLastWeights<'_> {
    fn relayout<const D: usize>(&self, t: Tensor<D>) -> Result<Tensor<D>> {
        let dims = t.dims();
        let (o, c, kh, kw) = (dims[0], dims[1], dims[2], dims[3]);
        let src = tensor_buffer(&t)?;
        let mut ohwi = dims;
        ohwi[1..].copy_from_slice(&[kh, kw, c]);
        let dst_t = Tensor::<D>::empty(ohwi, &t.device());
        let dst = tensor_buffer(&dst_t)?;
        let n = o * c * kh * kw;
        ensure!(src.len == n && dst.len == n, "conv weight buffers of {} / {} f32s, want {n}", src.len, dst.len);
        let dim = CubeDim::new_1d(256);
        let count = cubecl::calculate_cube_count_elemwise(&self.ctx.client, n, dim);
        oihw_to_ohwi::launch(&self.ctx.client, count, dim, self.ctx.arg(&src.handle, n), self.ctx.arg(&dst.handle, n), c as u32, (kh * kw) as u32, n as u32);
        let mut axes = [0usize; D];
        axes[..4].copy_from_slice(&[0, 3, 1, 2]);
        Ok(dst_t.permute(axes))
    }
}

impl ModuleMapper for ChannelsLastWeights<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        // 4-D float parameters of this net are exactly its conv weights (biases are 1-D).
        if D != 4 || self.err.is_some() {
            return param;
        }
        param.map(|t| match self.relayout(t.clone()) {
            Ok(t) => t,
            Err(e) => {
                self.err = Some(e);
                t
            }
        })
    }
}

impl BurnSegNet {
    /// Burn on the context's runtime device (one client and queue with our kernels).
    pub fn new(ctx: &GpuContext) -> Result<BurnSegNet> {
        let device = Device::from(ctx.cube_device.clone());
        let mut relayout = ChannelsLastWeights { ctx, err: None };
        let model = model::Model::from_embedded(&device).map(&mut relayout);
        if let Some(e) = relayout.err {
            return Err(e.context("laying out conv weights channels-last"));
        }
        Ok(BurnSegNet { model, device })
    }
}

impl SegNet for BurnSegNet {
    fn size(&self) -> (u32, u32) {
        (NET_W, NET_H)
    }

    fn new_input(&self) -> Result<NetInput> {
        let t = Tensor::<4>::empty([1, 3, NET_H as usize, NET_W as usize], &self.device);
        let buffer = tensor_buffer(&t)?;
        ensure!(buffer.len >= 3 * NET_W as usize * NET_H as usize, "input buffer too small ({} f32s)", buffer.len);
        Ok(NetInput { buffer, tensor: Box::new(t) })
    }

    fn run(&self, input: NetInput) -> Result<NetBuffer> {
        let NetInput { buffer, tensor } = input;
        drop(buffer);
        let x = *tensor.downcast::<Tensor<4>>().map_err(|_| anyhow!("input tensor of another net"))?;
        let y = self.model.forward(x);
        let dims = y.dims();
        ensure!(dims == [1, 1, NET_H as usize, NET_W as usize], "unexpected output shape {dims:?}");
        tensor_buffer(&y)
    }

    fn read_input(&self, input: &NetInput) -> Result<Vec<f32>> {
        let t = input.tensor.downcast_ref::<Tensor<4>>().ok_or_else(|| anyhow!("input tensor of another net"))?;
        t.clone().into_data().try_to_vec::<f32>().map_err(|e| anyhow!("{e:?}"))
    }
}

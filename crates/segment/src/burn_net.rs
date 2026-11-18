//! [`SegNet`] on Burn (=0.22.1, wgpu backend) running on our own wgpu device. The model code is
//! generated at build time by burn-onnx from model/segmenter.onnx (see build.rs), weights
//! embedded. The only module that names Burn / CubeCL types.

use anyhow::{anyhow, ensure, Result};
use burn::backend::wgpu::{init_device, CubeBackend, RuntimeOptions, WgpuSetup};
use burn::backend::Wgpu;
use burn::tensor::{Device, Tensor};
use cubecl_wgpu::{AutoCompiler, WgpuServer};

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

/// Buffer range of a Burn tensor, with the tensor itself and the managed resource as the pin.
/// Flushes Burn's queued work first, so our later submissions see its results.
fn tensor_buffer(t: &Tensor<4>) -> Result<NetBuffer> {
    // Burn runs with op fusion (see Cargo.toml): resolving executes the fused ops that produce `t`.
    let fused = t.clone().try_into_primitive::<Wgpu>().map_err(|e| anyhow!("burn tensor is not a wgpu tensor: {e:?}"))?;
    let prim = fused.client.clone().resolve_tensor_float::<CubeBackend>(fused);
    ensure!(prim.is_contiguous() && prim.is_contiguous_buffer(), "burn tensor is not contiguous");
    let client = prim.client.clone();
    client.flush().map_err(|e| anyhow!("burn flush: {e:?}"))?;
    let res = client.get_resource::<WgpuServer<AutoCompiler>>(prim.handle.clone()).map_err(|e| anyhow!("burn get_resource: {e:?}"))?;
    let (buffer, offset, size) = {
        let r = res.resource();
        (r.buffer.clone(), r.offset, r.size)
    };
    Ok(NetBuffer::new(buffer, offset, size, Box::new((res, t.clone()))))
}

impl BurnSegNet {
    /// Burn on the context's device and queue (one shared queue: submission order is the
    /// execution order between Burn's work and ours).
    pub fn new(ctx: &GpuContext) -> Result<BurnSegNet> {
        let setup = WgpuSetup { instance: ctx.instance.clone(), adapter: ctx.adapter.clone(), device: ctx.device.clone(), queue: ctx.queue.clone(), backend: ctx.info.backend };
        let device = Device::from(init_device(setup, RuntimeOptions::default()));
        let model = model::Model::from_embedded(&device);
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
        ensure!(buffer.size >= 3 * NET_W as u64 * NET_H as u64 * 4, "input buffer too small ({} bytes)", buffer.size);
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

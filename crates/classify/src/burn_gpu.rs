//! Burn on our wgpu device, and zero-copy access from our kernels to Burn tensors.
//!
//! Everything that names Burn's or CubeCL's runtime types lives here, so Burn API churn
//! stays in this file (plus the model code in `student.rs`, which uses Burn's tensor ops).
//!
//! Interop rules (one device, one queue): Burn's pending work is flushed before our pass
//! over one of its buffers is submitted, and the buffer stays pinned (Burn cannot reuse or
//! move it) until our submission is queued. Work Burn records afterwards is submitted after
//! ours, so it sees what our kernel wrote.

use std::sync::Arc;

use anyhow::{anyhow, ensure, Result};
#[cfg(feature = "fusion")]
use burn::backend::wgpu::CubeBackend;
use burn::backend::wgpu::{try_init_device, AutoCompiler, CubeTensor, RuntimeOptions, WgpuSetup};
use burn::backend::Wgpu;
use burn::tensor::{DType, Device, Tensor, TensorData};
use cubecl_wgpu::WgpuServer;

use brandmask_gpu::{wgpu, GpuContext};

/// The CubeCL tensor behind `t` (with fusion: after executing the ops that produce it).
#[cfg(not(feature = "fusion"))]
fn cube_tensor<const D: usize>(t: Tensor<D>) -> Result<CubeTensor> {
    t.try_into_primitive::<Wgpu>().map_err(|e| anyhow!("Burn tensor is not a wgpu tensor: {e:?}"))
}

#[cfg(feature = "fusion")]
fn cube_tensor<const D: usize>(t: Tensor<D>) -> Result<CubeTensor> {
    let f = t.try_into_primitive::<Wgpu>().map_err(|e| anyhow!("Burn tensor is not a wgpu tensor: {e:?}"))?;
    let client = f.client.clone();
    Ok(client.resolve_tensor_float::<CubeBackend>(f))
}

/// Burn's wgpu runtime registered on our [`GpuContext`]'s device and queue. Create one per
/// context and clone it (registering the same device twice would start a second runtime).
#[derive(Clone)]
pub struct BurnGpu {
    pub ctx: Arc<GpuContext>,
    pub device: Device,
}

impl BurnGpu {
    pub fn new(ctx: Arc<GpuContext>) -> Result<BurnGpu> {
        let setup = WgpuSetup { instance: ctx.instance.clone(), adapter: ctx.adapter.clone(), device: ctx.device.clone(), queue: ctx.queue.clone(), backend: ctx.info.backend };
        let dev = try_init_device(setup, RuntimeOptions::default()).map_err(|e| anyhow!("registering the wgpu device with Burn: {e:?}"))?;
        Ok(BurnGpu { ctx, device: Device::from(dev) })
    }

    /// f32 tensor from host data (weights, test inputs).
    pub fn tensor<const D: usize>(&self, data: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
        Tensor::<D>::from_data(TensorData::new(data, shape), &self.device)
    }

    /// Uninitialised f32 tensor (to be filled by one of our kernels).
    pub fn empty<const D: usize>(&self, shape: [usize; D]) -> Tensor<D> {
        Tensor::<D>::empty(shape, &self.device)
    }

    /// Runs `f` with a binding of `t`'s GPU memory (exactly its `numel` f32s, at its
    /// sub-allocation offset). `f` records and submits work on `ctx.queue`; Burn's pending
    /// work is flushed first, and the allocation stays pinned until `f` returns.
    /// `t` must be contiguous with standard strides (fresh `empty`/`zeros` tensors are).
    pub fn with_binding<const D: usize, R>(&self, t: &Tensor<D>, f: impl FnOnce(wgpu::BindingResource<'_>) -> R) -> Result<R> {
        let numel: usize = t.dims().iter().product();
        let prim = cube_tensor(t.clone())?;
        ensure!(prim.dtype == DType::F32 && prim.is_contiguous(), "Burn tensor of shape {:?} ({:?}) is not contiguous f32", t.dims(), prim.dtype);
        let client = prim.client.clone();
        client.flush().map_err(|e| anyhow!("flushing Burn: {e:?}"))?;
        let res = client.get_resource::<WgpuServer<AutoCompiler>>(prim.handle.clone()).map_err(|e| anyhow!("Burn tensor resource: {e:?}"))?;
        let r = res.resource();
        let bytes = (numel * size_of::<f32>()) as u64;
        ensure!(r.size >= bytes, "Burn resource holds {} bytes, tensor needs {bytes}", r.size);
        let binding = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &r.buffer, offset: r.offset, size: wgpu::BufferSize::new(bytes) });
        let out = f(binding);
        drop(res);
        Ok(out)
    }
}

/// Host copy of an f32 tensor (blocking readback).
pub fn to_vec<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    t.into_data().try_to_vec::<f32>().map_err(|e| anyhow!("reading back a Burn tensor: {e:?}"))
}

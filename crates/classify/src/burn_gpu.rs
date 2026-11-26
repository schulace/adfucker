//! Burn on our GPU device, and zero-copy access from our kernels to Burn tensors.
//!
//! Everything that names Burn's or CubeCL's runtime types lives here, so Burn API churn
//! stays in this file (plus the model code in `student.rs`, which uses Burn's tensor ops).
//!
//! Interop (one CubeCL client for Burn and our kernels): launches run in the order they are
//! queued, so a kernel launched after Burn resolved a tensor sees its values, and Burn work
//! queued after our kernel sees what it wrote.

use std::sync::Arc;

use anyhow::{anyhow, ensure, Result};
use burn::backend::wgpu::{CubeBackend, CubeTensor};
use burn::backend::Wgpu;
use burn::tensor::{DType, Device, Tensor, TensorData};
use cubecl::server::Handle;

use brandmask_gpu::GpuContext;

/// The CubeCL tensor behind `t`, after executing the fused ops that produce it.
fn cube_tensor<const D: usize>(t: Tensor<D>) -> Result<CubeTensor> {
    let f = t.try_into_primitive::<Wgpu>().map_err(|e| anyhow!("Burn tensor is not a wgpu tensor: {e:?}"))?;
    let client = f.client.clone();
    Ok(client.resolve_tensor_float::<CubeBackend>(f))
}

/// Burn on our [`GpuContext`]'s runtime device (same client and queue as our kernels).
#[derive(Clone)]
pub struct BurnGpu {
    pub ctx: Arc<GpuContext>,
    pub device: Device,
}

impl BurnGpu {
    pub fn new(ctx: Arc<GpuContext>) -> Result<BurnGpu> {
        // The runtime is registered once, by GpuContext; Burn runs on that same device.
        let device = Device::from(ctx.cube_device.clone());
        Ok(BurnGpu { ctx, device })
    }

    /// f32 tensor from host data (weights, test inputs).
    pub fn tensor<const D: usize>(&self, data: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
        Tensor::<D>::from_data(TensorData::new(data, shape), &self.device)
    }

    /// Uninitialised f32 tensor (to be filled by one of our kernels).
    pub fn empty<const D: usize>(&self, shape: [usize; D]) -> Tensor<D> {
        Tensor::<D>::empty(shape, &self.device)
    }

    /// The buffer behind `t` and its element count, for our kernels to read or write. Resolving
    /// queues the fused ops that produce `t` ahead of anything launched afterwards (one client).
    /// `t` must be contiguous with standard strides (fresh `empty`/`zeros` tensors are) and
    /// stay alive while the handle is used.
    pub fn buffer<const D: usize>(&self, t: &Tensor<D>) -> Result<(Handle, usize)> {
        let numel: usize = t.dims().iter().product();
        let prim = cube_tensor(t.clone())?;
        ensure!(prim.dtype == DType::F32 && prim.is_contiguous(), "Burn tensor of shape {:?} ({:?}) is not contiguous f32", t.dims(), prim.dtype);
        Ok((prim.handle.clone(), numel))
    }
}

impl BurnGpu {
    /// `act(conv(x, weight) + bias + residual)` with our NCHW kernel ([`brandmask_gpu::conv`]);
    /// `weight` in [`brandmask_gpu::conv::weights_for_kernel`] order.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(&self, x: &Tensor<4>, weight: &Handle, bias: &Handle, residual: Option<&Tensor<4>>, cout: usize, k: usize, stride: usize, pad: usize, dilation: usize, act: brandmask_gpu::conv::Act) -> Result<Tensor<4>> {
        use brandmask_gpu::conv::{conv2d, Conv2d};
        let [n, cin, h, w] = x.dims();
        let c = Conv2d::new(n, cin, h, w, cout, k, stride, pad, dilation, act);
        let (ho, wo) = c.out_size();
        let out = self.empty([n, cout, ho as usize, wo as usize]);
        let (src, _) = self.buffer(x)?;
        let (dst, _) = self.buffer(&out)?;
        let res = match residual {
            Some(r) => {
                ensure!(r.dims() == out.dims(), "residual {:?} for a conv output {:?}", r.dims(), out.dims());
                Some(self.buffer(r)?.0)
            }
            None => None,
        };
        conv2d(&self.ctx, &c, &src, weight, bias, res.as_ref(), &dst);
        Ok(out)
    }
}

/// Host copy of an f32 tensor (blocking readback).
pub fn to_vec<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    t.into_data().try_to_vec::<f32>().map_err(|e| anyhow!("reading back a Burn tensor: {e:?}"))
}

/// [`to_vec`] without blocking the thread (the browser's event loop).
pub async fn to_vec_async<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    let t0 = brandmask_gpu::profile::start();
    let data = t.into_data_async().await.map_err(|e| anyhow!("reading back a Burn tensor: {e:?}"))?;
    brandmask_gpu::profile::record("read", t0);
    data.try_to_vec::<f32>().map_err(|e| anyhow!("reading back a Burn tensor: {e:?}"))
}

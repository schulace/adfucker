//! Device setup and small buffer helpers shared by every kernel.
//!
//! One wgpu device serves our kernels and Burn (the stage-2 classifier, brandmask-classify).
//! The device is created with the adapter's limits and features: Burn's runtime reads the
//! *adapter's* features and limits (SHADER_FLOAT32_ATOMIC for reductions, workgroup sizes up
//! to the adapter's maximum) and relies on the device having them. Our own kernels are
//! written against [`GpuContext::limits`], the WebGPU baseline (`Limits::defaults()`), and
//! use no optional features, so every kernel here also runs under a browser's WebGPU.

use std::env;
use std::sync::mpsc;

use anyhow::{anyhow, Context, Result};
use bytemuck::Pod;
use wgpu::util::DeviceExt;

pub struct GpuContext {
    /// Kept (with `adapter`) so another runtime (Burn) can be set up on this same device.
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    /// The limits our kernels are written against: the WebGPU baseline. The device itself
    /// has the adapter's limits (`device.limits()`).
    pub limits: wgpu::Limits,
}

/// Features requested on the shared device: everything the adapter offers except
/// MAPPABLE_PRIMARY_BUFFERS (slow on discrete GPUs), as Burn's own device setup does.
/// On DX12 the subgroup features are left out too, so Burn/CubeCL pick kernels without subgroup
/// (plane) operations: with DXC (shader model 6, which exposes subgroups) those kernels gave
/// wrong stage-2 embeddings on an RTX 3080 Ti while the subgroup-free ones match PyTorch.
/// BRANDMASK_SUBGROUPS=1 keeps them on DX12; BRANDMASK_SUBGROUPS=0 drops them on every backend.
fn device_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let mut drop = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS | wgpu::Features::all_experimental_mask();
    let subgroups = match env::var("BRANDMASK_SUBGROUPS").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => adapter.get_info().backend != wgpu::Backend::Dx12,
    };
    if !subgroups {
        drop |= wgpu::Features::SUBGROUP | wgpu::Features::SUBGROUP_BARRIER | wgpu::Features::SUBGROUP_VERTEX;
    }
    adapter.features().difference(drop)
}

impl GpuContext {
    /// Blocking constructor for native callers.
    pub fn new() -> Result<GpuContext> {
        pollster::block_on(GpuContext::new_async())
    }

    /// Adapter choice: `WGPU_ADAPTER_NAME` (case-insensitive substring of the adapter name)
    /// wins; otherwise `WGPU_POWER_PREF` (`high`/`low`), defaulting to high performance.
    /// `WGPU_BACKEND` limits the backends searched. A software adapter (lavapipe, WARP) is
    /// accepted, with a warning: fine for tests and headless batch jobs, not for real time.
    pub async fn new_async() -> Result<GpuContext> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = match env::var("WGPU_ADAPTER_NAME") {
            Ok(want) => {
                let want = want.to_lowercase();
                let adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
                let names: Vec<String> = adapters.iter().map(|a| format!("{} ({:?})", a.get_info().name, a.get_info().backend)).collect();
                adapters
                    .into_iter()
                    .find(|a| a.get_info().name.to_lowercase().contains(&want))
                    .ok_or_else(|| anyhow!("WGPU_ADAPTER_NAME={want:?} matches no adapter; available: {}", names.join(", ")))?
            }
            Err(_) => {
                let power_preference = wgpu::PowerPreference::from_env().unwrap_or(wgpu::PowerPreference::HighPerformance);
                instance
                    .request_adapter(&wgpu::RequestAdapterOptions { power_preference, ..Default::default() })
                    .await
                    .context("no GPU adapter found (brandmask requires Metal, DX12, Vulkan or WebGPU)")?
            }
        };
        let info = adapter.get_info();
        let limits = wgpu::Limits::defaults();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor { label: Some("brandmask"), required_features: device_features(&adapter), required_limits: adapter.limits(), ..Default::default() })
            .await
            .with_context(|| format!("creating a device on {} ({:?})", info.name, info.backend))?;
        let name = info.name.clone();
        device.set_device_lost_callback(move |reason, msg| {
            if reason != wgpu::DeviceLostReason::Destroyed {
                eprintln!("error: GPU device '{name}' lost ({reason:?}): {msg} (a submission too long for the OS watchdog, or a driver reset)");
            }
        });
        if info.device_type == wgpu::DeviceType::Cpu {
            eprintln!("warning: GPU adapter '{}' is a software rasteriser; expect far-from-real-time speed", info.name);
        }
        Ok(GpuContext { instance, adapter, device, queue, info, limits })
    }

    pub fn describe(&self) -> String {
        format!("{} ({:?}, {:?})", self.info.name, self.info.backend, self.info.device_type)
    }

    pub fn pipeline(&self, label: &str, wgsl: &str) -> wgpu::ComputePipeline {
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    /// Read-only (to shaders) storage buffer initialised from `data`. Empty data gets one
    /// zero word, since zero-sized bindings are invalid.
    pub fn storage_init<T: Pod>(&self, label: &str, data: &[T]) -> wgpu::Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        let pad = [0u8; 4];
        let contents = if bytes.is_empty() { &pad[..] } else { bytes };
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC })
    }

    /// Zeroed read-write storage buffer that can be copied out.
    pub fn storage_rw(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.max(4).next_multiple_of(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn uniform<T: Pod>(&self, label: &str, value: &T) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: bytemuck::bytes_of(value), usage: wgpu::BufferUsages::UNIFORM })
    }

    pub fn bind_group(&self, pipeline: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &entries })
    }

    /// Copy `count` elements of `T` from the start of `src` back to the host (blocking).
    pub fn read_back<T: Pod>(&self, src: &wgpu::Buffer, count: usize) -> Result<Vec<T>> {
        self.read_back_at(src, 0, count)
    }

    /// Copy `count` elements of `T` starting at element `offset` of `src` back to the host
    /// (blocking).
    ///
    /// Safe to call from several threads at once: each waits for its own copy's submission
    /// only (not for work other threads submitted after it), and its map callback may be
    /// fired by another thread's poll, which the blocking `recv` covers.
    pub fn read_back_at<T: Pod>(&self, src: &wgpu::Buffer, offset: usize, count: usize) -> Result<Vec<T>> {
        let bytes = (count * size_of::<T>()) as u64;
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let size = bytes.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("readback"), size, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
        enc.copy_buffer_to_buffer(src, (offset * size_of::<T>()) as u64, &staging, 0, size);
        let index = self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None }).map_err(|e| anyhow!("device poll: {e}"))?;
        rx.recv().context("map callback dropped")?.map_err(|e| anyhow!("map failed: {e}"))?;
        let out = {
            let view = slice.get_mapped_range().map_err(|e| anyhow!("mapped range: {e:?}"))?;
            bytemuck::cast_slice::<u8, T>(&view[..bytes as usize]).to_vec()
        };
        staging.unmap();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_device_with_webgpu_baseline_limits() {
        let ctx = GpuContext::new().expect("GPU adapter");
        eprintln!("adapter: {}", ctx.describe());
        assert_eq!(ctx.limits.max_storage_buffer_binding_size, 128 << 20);
        // The device carries the adapter's features (Burn needs them) and at least the baseline limits.
        assert_eq!(ctx.device.features(), device_features(&ctx.adapter));
        assert!(ctx.device.limits().max_storage_buffer_binding_size >= ctx.limits.max_storage_buffer_binding_size);
        let buf = ctx.storage_init("t", &[1u32, 2, 3, 4]);
        assert_eq!(ctx.read_back::<u32>(&buf, 4).unwrap(), vec![1, 2, 3, 4]);
    }
}

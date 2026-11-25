//! Device setup and small buffer helpers shared by every kernel.
//!
//! One device serves our kernels and Burn (the segmenter and the stage-2 classifier). Our
//! kernels are CubeCL kernels launched on [`GpuContext::client`], the same CubeCL client Burn
//! runs on ([`GpuContext::cube_device`]), so both share one queue and run in launch order.
//! Buffers are CubeCL [`Handle`]s.
//!
//! The runtime is named only here ([`Rt`], [`GpuContext::new`], the frame upload fast path):
//! kernels, launches and buffers are runtime-agnostic, so another CubeCL runtime (CUDA, HIP,
//! Metal, Vulkan) is a change to this file. Today it is wgpu (DX12 / Vulkan / Metal), set up on a device we create ourselves
//! with the adapter's limits and features: Burn reads the *adapter's* features and limits and
//! relies on the device having them.

use std::env;

use anyhow::{anyhow, Context, Result};
use bytemuck::Pod;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{init_device, AutoCompiler, RuntimeOptions, WgpuDevice, WgpuResource, WgpuRuntime, WgpuServer, WgpuSetup};
use cubecl_runtime::runtime::Runtime;

/// The CubeCL runtime our kernels and Burn run on.
pub type Rt = WgpuRuntime;
/// The runtime's device id (also Burn's device).
pub type RtDevice = WgpuDevice;

pub struct GpuContext {
    /// Adapter name, backend and type (for logs).
    info: String,
    /// CubeCL client of the runtime on our device (shared with Burn).
    pub client: Client,
    /// The runtime's device: build Burn's device from this (registered once, here).
    pub cube_device: RtDevice,
    /// The device's queue, for [`GpuContext::upload_bytes`]'s fast path (wgpu only).
    queue: wgpu::Queue,
    /// Browser only: the device and the staging texture of [`GpuContext::upload_external`].
    #[cfg(target_family = "wasm")]
    device: wgpu::Device,
    #[cfg(target_family = "wasm")]
    external: std::sync::Mutex<Option<wgpu::Texture>>,
    /// Browser only: the instance, for canvas surfaces ([`GpuContext::canvas_surface`]).
    #[cfg(target_family = "wasm")]
    instance: wgpu::Instance,
}

/// A canvas the processed frames are shown on ([`GpuContext::present`]), configured for the
/// frame size on first use and whenever it changes.
#[cfg(target_family = "wasm")]
pub struct CanvasSurface {
    surface: wgpu::Surface<'static>,
    size: (u32, u32),
}

/// Uploads at least this large take the queue's write path (see [`GpuContext::upload_bytes`]).
const FAST_UPLOAD_BYTES: usize = 1 << 20;

/// Features requested on the shared device: everything the adapter offers except
/// MAPPABLE_PRIMARY_BUFFERS (slow on discrete GPUs), as Burn's own device setup does.
/// On DX12 the subgroup features are left out too, so Burn/CubeCL pick kernels without subgroup
/// (plane) operations: with DXC (shader model 6, which exposes subgroups) those kernels gave
/// wrong stage-2 embeddings on an RTX 3080 Ti while the subgroup-free ones match PyTorch.
/// BRANDMASK_SUBGROUPS=1 keeps them on DX12; BRANDMASK_SUBGROUPS=0 drops them on every backend.
///
/// On Metal the experimental PASSTHROUGH_SHADERS feature is kept (see [`metal_msl`]).
fn device_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let mut experimental = wgpu::Features::all_experimental_mask();
    if metal_msl(adapter) {
        experimental.remove(wgpu::Features::PASSTHROUGH_SHADERS);
    }
    let mut drop = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS | experimental;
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

/// Metal adapters run CubeCL's MSL compiler (cubecl `metal` feature, enabled for Apple targets in
/// Cargo.toml) instead of WGSL: MSL exposes simdgroup matrices, so Burn's implicit-GEMM
/// convolutions (CMMA tiles) can run; under WGSL every 3x3 convolution falls back to the naive
/// direct kernel (about half the segmenter's speed on an M2). MSL kernels are passthrough
/// shaders, an experimental wgpu feature the device must be created with.
/// BRANDMASK_MSL=0 keeps Metal on WGSL.
fn metal_msl(adapter: &wgpu::Adapter) -> bool {
    cfg!(target_vendor = "apple")
        && adapter.get_info().backend == wgpu::Backend::Metal
        && adapter.features().contains(wgpu::Features::PASSTHROUGH_SHADERS)
        && env::var("BRANDMASK_MSL").as_deref() != Ok("0")
}

impl GpuContext {
    /// Blocking constructor for native callers (browsers forbid blocking: use
    /// [`GpuContext::new_async`] on wasm).
    #[cfg(not(target_family = "wasm"))]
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
        let experimental_features = if metal_msl(&adapter) {
            // SAFETY: only passthrough (MSL) shaders are used from the experimental set, as
            // CubeCL's own Metal device setup does.
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("brandmask"),
                required_features: device_features(&adapter),
                required_limits: adapter.limits(),
                experimental_features,
                ..Default::default()
            })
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
        let describe = format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type);
        #[cfg(target_family = "wasm")]
        let web_device = device.clone();
        #[cfg(target_family = "wasm")]
        let web_instance = instance.clone();
        let cube_device = init_device(WgpuSetup { instance, adapter, device, queue: queue.clone(), backend: info.backend }, RuntimeOptions::default());
        let client = Rt::client(&cube_device);
        Ok(GpuContext {
            info: describe,
            client,
            cube_device,
            queue,
            #[cfg(target_family = "wasm")]
            device: web_device,
            #[cfg(target_family = "wasm")]
            external: std::sync::Mutex::new(None),
            #[cfg(target_family = "wasm")]
            instance: web_instance,
        })
    }

    pub fn describe(&self) -> String {
        self.info.clone()
    }

    /// Uninitialised device buffer of at least `bytes` (4-byte multiple, at least 4).
    pub fn alloc(&self, bytes: u64) -> Handle {
        self.client.empty(bytes.max(4).next_multiple_of(4) as usize)
    }

    /// Device buffer initialised from `data` (one zero word if empty).
    pub fn upload<T: Pod>(&self, data: &[T]) -> Handle {
        self.upload_bytes(bytemuck::cast_slice(data))
    }

    /// Device buffer holding `bytes`, zero-padded to a whole number of u32 words (the kernels
    /// read packed bytes as words).
    ///
    /// Large uploads (frames) go through wgpu's queue: CubeCL's own upload path costs ~4 ms per
    /// 11 MB frame on the host (a staging copy per call), the queue's write ~0.4 ms. CubeCL's
    /// queued work is flushed first: a queue write runs before any command buffer submitted
    /// after it, so a recycled allocation's previous readers must already be submitted.
    pub fn upload_bytes(&self, bytes: &[u8]) -> Handle {
        let padded = bytes.len().next_multiple_of(4).max(4);
        if bytes.len() >= FAST_UPLOAD_BYTES {
            if let Ok(h) = self.upload_queued(bytes, padded) {
                return h;
            }
        }
        if bytes.len() == padded {
            return self.client.create_from_slice(bytes);
        }
        let mut v = bytes.to_vec();
        v.resize(padded, 0);
        self.client.create_from_slice(&v)
    }

    /// [`GpuContext::upload_bytes`]'s fast path: a fresh allocation written by the wgpu queue.
    fn upload_queued(&self, bytes: &[u8], padded: usize) -> Result<Handle> {
        let h = self.alloc(padded as u64);
        self.client.flush().map_err(|e| anyhow!("flushing the GPU queue: {e:?}"))?;
        let res = self.client.get_resource::<WgpuServer<AutoCompiler>>(h.clone()).map_err(|e| anyhow!("GPU buffer resource: {e:?}"))?;
        let r: &WgpuResource = res.resource();
        let whole = bytes.len() / 4 * 4;
        self.queue.write_buffer(&r.buffer, r.offset, &bytes[..whole]);
        if whole < bytes.len() {
            let mut tail = [0u8; 4];
            tail[..bytes.len() - whole].copy_from_slice(&bytes[whole..]);
            self.queue.write_buffer(&r.buffer, r.offset + whole as u64, &tail);
        }
        Ok(h)
    }

    /// Browser only: copies an image the browser holds (a `<video>`'s current frame, a
    /// `VideoFrame`, an `ImageBitmap`, a canvas) into a new device buffer as RGBA8 rows of
    /// `stride` bytes (`4 w` rounded up to 256), without the pixels passing through the CPU
    /// (WebGPU `copyExternalImageToTexture` into a reused texture, then a texture-to-buffer
    /// copy). Returns the buffer, (w, h) and the row stride. Same ordering contract as
    /// [`GpuContext::upload_bytes`]'s queue path.
    ///
    /// The source must be readable: a cross-origin (tainted) or not yet decoded source makes
    /// the browser throw, which aborts the module. Check it before (e.g. `getImageData` once).
    #[cfg(target_family = "wasm")]
    pub fn upload_external(&self, source: wgpu::ExternalImageSource) -> Result<(Handle, (u32, u32), u32)> {
        let (w, h) = (source.width(), source.height());
        anyhow::ensure!(w > 0 && h > 0, "external image has no pixels ({w}x{h})");
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let mut cached = self.external.lock().map_err(|_| anyhow!("external texture lock poisoned"))?;
        let texture = match cached.as_ref() {
            Some(t) if t.width() == w && t.height() == h => t.clone(),
            _ => {
                let t = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("brandmask external image"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    // copyExternalImageToTexture needs RENDER_ATTACHMENT on the destination.
                    usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                });
                *cached = Some(t.clone());
                t
            }
        };
        drop(cached);
        let stride = (4 * w).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let handle = self.alloc(stride as u64 * h as u64);
        // Earlier readers of a recycled allocation must be submitted before our copy.
        self.client.flush().map_err(|e| anyhow!("flushing the GPU queue: {e:?}"))?;
        let res = self.client.get_resource::<WgpuServer<AutoCompiler>>(handle.clone()).map_err(|e| anyhow!("GPU buffer resource: {e:?}"))?;
        let r: &WgpuResource = res.resource();
        self.queue.copy_external_image_to_texture(
            &wgpu::CopyExternalImageSourceInfo { source, origin: wgpu::Origin2d::ZERO, flip_y: false },
            wgpu::CopyExternalImageDestInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
                color_space: wgpu::PredefinedColorSpace::Srgb,
                premultiplied_alpha: false,
            },
            size,
        );
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("brandmask external image") });
        enc.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &r.buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: r.offset, bytes_per_row: Some(stride), rows_per_image: Some(h) },
            },
            size,
        );
        self.queue.submit([enc.finish()]);
        Ok((handle, (w, h), stride))
    }

    /// Browser only: a WebGPU surface on a canvas of the page, on this device.
    #[cfg(target_family = "wasm")]
    pub fn canvas_surface(&self, target: wgpu::SurfaceTarget<'static>) -> Result<CanvasSurface> {
        let surface = self.instance.create_surface(target).map_err(|e| anyhow!("WebGPU canvas context: {e}"))?;
        Ok(CanvasSurface { surface, size: (0, 0) })
    }

    /// Browser only: shows `w` x `h` RGBA8 rows of `stride` bytes (`buf`, e.g.
    /// `GpuMasker::render_rgba`) on the canvas: a buffer-to-texture copy into the canvas's
    /// current texture, after everything queued so far. The canvas element must be `w` x `h`.
    #[cfg(target_family = "wasm")]
    pub fn present(&self, canvas: &mut CanvasSurface, buf: &Handle, w: u32, h: u32, stride: u32) -> Result<()> {
        if canvas.size != (w, h) {
            canvas.surface.configure(
                &self.device,
                &wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    width: w,
                    height: h,
                    present_mode: wgpu::PresentMode::Fifo,
                    desired_maximum_frame_latency: 2,
                    alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                    view_formats: vec![],
                    color_space: wgpu::SurfaceColorSpace::Auto,
                },
            );
            canvas.size = (w, h);
        }
        let frame = match canvas.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            _ => anyhow::bail!("the canvas has no texture to draw into"),
        };
        // Our kernels writing `buf` must be submitted before the copy.
        self.client.flush().map_err(|e| anyhow!("flushing the GPU queue: {e:?}"))?;
        let res = self.client.get_resource::<WgpuServer<AutoCompiler>>(buf.clone()).map_err(|e| anyhow!("GPU buffer resource: {e:?}"))?;
        let r: &WgpuResource = res.resource();
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("brandmask present") });
        enc.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo { buffer: &r.buffer, layout: wgpu::TexelCopyBufferLayout { offset: r.offset, bytes_per_row: Some(stride), rows_per_image: Some(h) } },
            frame.texture.as_image_copy(),
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        self.queue.present(frame);
        Ok(())
    }

    /// Browser only: destroys the device (turning masking off frees the GPU; every later call
    /// on this context fails).
    #[cfg(target_family = "wasm")]
    pub fn destroy(&self) {
        self.device.destroy();
    }

    /// Kernel argument for `len` elements of `h`. `len` must not exceed the buffer.
    pub fn arg(&self, h: &Handle, len: usize) -> BufferArg {
        // SAFETY: callers pass lengths of buffers they allocated with at least that many elements.
        unsafe { BufferArg::from_raw_parts(h.clone(), len) }
    }

    /// Queues a write of `data` over `h` (ordered with the kernels on the client). Write the
    /// whole buffer: bytes of `h` past `data` are not preserved.
    pub fn write<T: Pod>(&self, h: &Handle, data: &[T]) {
        self.client.write(h, cubecl_common::bytes::Bytes::from_bytes_vec(bytemuck::cast_slice(data).to_vec()));
    }

    /// Blocks until everything queued on the client has run (benchmarks; native only).
    #[cfg(not(target_family = "wasm"))]
    pub fn sync(&self) -> Result<()> {
        pollster::block_on(self.client.sync()).map_err(|e| anyhow!("GPU sync: {e:?}"))
    }

    /// The first `count` elements of `T` of `h` (blocking; waits for the work writing it).
    /// Blocking reads fail on wasm (CubeCL cannot block there): use [`GpuContext::read_async`].
    pub fn read<T: Pod>(&self, h: &Handle, count: usize) -> Result<Vec<T>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = self.client.read_one(h.clone()).map_err(|e| anyhow!("reading a GPU buffer: {e:?}"))?;
        first_elements(&bytes, count)
    }

    /// [`GpuContext::read`] without blocking the thread (the browser's event loop).
    pub async fn read_async<T: Pod>(&self, h: &Handle, count: usize) -> Result<Vec<T>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let t = crate::profile::start();
        let mut all = self.client.read_async(vec![h.clone()]).await.map_err(|e| anyhow!("reading a GPU buffer: {e:?}"))?;
        crate::profile::record("read", t);
        first_elements(&all.remove(0), count)
    }
}

/// The first `count` elements of `T` of a read-back buffer.
fn first_elements<T: Pod>(bytes: &[u8], count: usize) -> Result<Vec<T>> {
    let n = count * size_of::<T>();
    anyhow::ensure!(bytes.len() >= n, "GPU buffer holds {} bytes, {n} requested", bytes.len());
    Ok(bytemuck::pod_collect_to_vec(&bytes[..n]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_round_trip_through_the_device() {
        let ctx = GpuContext::new().expect("GPU adapter");
        eprintln!("adapter: {}", ctx.describe());
        let buf = ctx.upload(&[1u32, 2, 3, 4]);
        assert_eq!(ctx.read::<u32>(&buf, 4).unwrap(), vec![1, 2, 3, 4]);
        // Ragged byte uploads are zero-padded to whole words.
        let b = ctx.upload_bytes(&[9u8, 8, 7]);
        assert_eq!(ctx.read::<u32>(&b, 1).unwrap(), vec![0x0007_0809]);
        ctx.write(&buf, &[5u32, 6, 7, 8]);
        assert_eq!(ctx.read::<u32>(&buf, 4).unwrap(), vec![5, 6, 7, 8]);
        // Frame-sized uploads take the queue path; they must read back exactly too.
        let big: Vec<u8> = (0..(FAST_UPLOAD_BYTES + 3)).map(|i| (i * 7 % 251) as u8).collect();
        let h = ctx.upload_bytes(&big);
        let back: Vec<u8> = ctx.read(&h, big.len()).unwrap();
        assert!(back == big, "queued upload differs");
    }
}


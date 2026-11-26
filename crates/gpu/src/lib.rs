//! GPU compute for brandmask: CubeCL kernels on one device shared with Burn (see [`context`]).
//! The kernels are runtime-agnostic and use no optional features.
//!
//! - [`conv`]: NCHW 2-D convolution (bias, ReLU fused) for the networks' Burn graphs.
//! - [`frame`]: GPU-resident frames: gray, area downscale, segmenter training input.
//! - [`mask`]: per-object mask regions, compositing and fills on the GPU frame.
//! - [`flow`]: pyramidal Lucas-Kanade optical flow of points (mask tracking).
//! - [`motion`]: block matching of boxes between frames (carry-forward of masks).
//! - [`upsample`]: edge-aware, coverage-preserving low-res -> full-res mask alpha upsampling.

pub mod context;
pub mod conv;
pub mod flow;
pub mod frame;
pub mod mask;
pub mod motion;
pub mod profile;
pub mod upsample;

pub use context::GpuContext;
#[cfg(target_family = "wasm")]
pub use context::CanvasSurface;
/// The CubeCL our kernels use (buffer handles, launch types).
pub use cubecl;
pub use flow::{FlowConfig, GpuFlow, GpuPyramid, PointFlow};
pub use frame::{GpuFrameOps, GpuGray, GpuRgb};
pub use mask::{GpuFill, GpuMasker, MaskJob, MaskPoly};
pub use motion::{BoxMotion, GpuBlockMatcher};
pub use upsample::{GpuMaskUpsampler, UpsampleConfig};

/// Runs a future to completion on this thread (native only: browsers forbid blocking). The
/// GPU read-backs are written once, as `async fn`s; their blocking variants are this around
/// them, which is what CubeCL's own blocking reads do (`read_sync` of `read_async`).
#[cfg(not(target_family = "wasm"))]
pub fn block_on<F: std::future::Future>(f: F) -> F::Output {
    pollster::block_on(f)
}

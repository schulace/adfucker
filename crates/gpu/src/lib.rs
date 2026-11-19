//! GPU compute for brandmask (wgpu + WGSL; our kernels use WebGPU baseline limits and no optional features).
//!
//! - [`frame`]: GPU-resident frames: gray, area downscale, crop, CLAHE, proposal input.
//! - [`mask`]: per-object mask regions, compositing and fills on the GPU frame.
//! - [`knn`]: brute-force Hamming k-NN of frame descriptors against the shared library index.
//! - [`proposal`]: small conv net scoring coarse frame cells as possible branding.
//! - [`shape`]: gradient-orientation response maps and LINE-2D-style shape-template matching.
//! - [`shape_hash`]: experimental hashed-vote shape matcher (slower than [`shape`] on real frames).
//! - [`upsample`]: edge-aware, coverage-preserving low-res -> full-res mask alpha upsampling.

pub mod context;
pub mod frame;
pub mod knn;
pub mod mask;
pub mod motion;
pub mod proposal;
pub mod shape;
pub mod shape_hash;
pub mod upsample;

pub use context::GpuContext;
/// Re-exported so callers record into the same wgpu version's encoders.
pub use wgpu;
pub use frame::{GpuFrameOps, GpuGray, GpuRgb};
pub use knn::GpuHammingIndex;
pub use mask::{GpuFill, GpuMasker, MaskJob, MaskPoly};
pub use motion::{BoxMotion, GpuBlockMatcher};
pub use proposal::{ConvLayer, GpuConvNet};
pub use shape::{GpuShapeMatcher, ShapeConfig, ShapeMatch};
pub use shape_hash::{GpuHashShapeMatcher, HashConfig, HashStats};
pub use upsample::{GpuMaskUpsampler, UpsampleConfig};

//! Shared building blocks for brandmask.
//!
//! Pure-Rust types and traits shared by every crate (`FeatureExtractor`, `VideoSource`, ...).
//! Heavy per-pixel work is moving to GPU compute (wgpu); there is no OpenCV dependency.

pub mod rng;
pub mod ids;
pub mod geom;
pub mod warp;
pub mod raster;
pub mod render;
pub mod features;
pub mod template;
pub mod timing;
pub mod frame;
pub mod video;

pub use geom::{pt, Pt};
pub use ids::{BrandId, VariantId, VariantKind};
pub use warp::{Affine2, Cylinder, Geometry, Homography, Similarity, Tps, Warp};

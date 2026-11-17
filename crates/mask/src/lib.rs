//! Masking rules (PLAN.md Step 3). Errors always lean towards covering more.
//!
//! 1. [`hull::template_hulls`]: silhouette components grouped by gap < 0.5 x logo height,
//!    one convex hull per group, computed in template space.
//! 2. [`region::region_geometry`]: hulls warped into the frame (dense sampling for curved
//!    models), margin `max(2 px, 6% of shorter side)`, 1-2 px outward feather, clipped,
//!    minimum size enforced; rendered per pixel on the GPU.
//! 3. [`occlusion`]: visibility evidence, occluder segmentation, indent only when the
//!    occluder covers > 10% of the hull with confidence, with temporal hysteresis.
//! 4. [`fill`]: mean-colour heavy blur + noise, pixelate, solid, inpaint (on the GPU).

pub mod hull;
pub mod region;
pub mod occlusion;
pub mod fill;

pub use fill::FillMode;
pub use hull::{template_hulls, HullConfig, TemplateHull};
pub use occlusion::{IndentConfig, IndentState};
pub use region::{region_geometry, RegionConfig, RegionGeometry};

#[derive(Clone, Debug, Default)]
pub struct MaskRules {
    pub hull: HullConfig,
    pub region: RegionConfig,
    pub indent: IndentConfig,
}

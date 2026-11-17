//! Step 3.6: fill modes. The default replaces the region with a heavy blur of its
//! *surroundings* plus noise, so the logo's own colours cannot leak through. The fills run
//! on the GPU (brandmask_gpu::GpuMasker); this is their configuration.

use serde::{Deserialize, Serialize};

use brandmask_gpu::GpuFill;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum FillMode {
    /// Masked pixels are replaced by the surrounding mean colour, the patch is heavily
    /// blurred (radius = radius_frac x region shorter side) and Gaussian noise is added.
    BlurMean { radius_frac: f64, noise: f64 },
    /// Block average. Note: averages logo pixels, so colour can leak; prefer blur_mean.
    Pixelate { block_frac: f64 },
    Solid { rgb: [u8; 3] },
    /// Diffusion inpaint from the boundary; regions larger than `max_area_px` use blur_mean.
    Inpaint { max_area_px: usize },
}

impl Default for FillMode {
    fn default() -> Self {
        FillMode::BlurMean { radius_frac: 0.25, noise: 6.0 }
    }
}

impl FillMode {
    /// The GPU fill (brandmask_gpu::GpuMasker) for this mode.
    pub fn gpu(&self) -> GpuFill {
        match *self {
            FillMode::BlurMean { radius_frac, noise } => GpuFill::BlurMean { radius_frac: radius_frac as f32, noise: noise as f32 },
            FillMode::Pixelate { block_frac } => GpuFill::Pixelate { block_frac: block_frac as f32 },
            FillMode::Solid { rgb } => GpuFill::Solid { rgb },
            FillMode::Inpaint { max_area_px } => GpuFill::Inpaint { max_area_px: max_area_px as u64 },
        }
    }
}

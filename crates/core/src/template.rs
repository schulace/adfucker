//! A canonical logo template: RGBA artwork plus its silhouette mask.

use image::{GrayImage, RgbaImage};
use serde::{Deserialize, Serialize};

use crate::ids::VariantId;
use crate::raster::mask_bbox;

/// Per-variant override of the automatic hull grouping (PLAN.md Step 3.1), set in meta.toml.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum HullOverride {
    /// One hull around the whole silhouette.
    Single,
    /// Change the gap factor (default 0.5 x logo height).
    GapFactor { factor: f64 },
    /// Explicit groups: components whose centroid lies in rect i (template px, [x0,y0,x1,y1])
    /// form group i. Components outside every rect fall back to automatic grouping.
    Rects { rects: Vec<[f64; 4]> },
}

#[derive(Clone, Debug)]
pub struct LogoTemplate {
    pub id: VariantId,
    pub rgba: RgbaImage,
    /// 255 = logo pixel. Derived from alpha (or background keying for opaque PNGs).
    pub silhouette: GrayImage,
    pub hull_override: Option<HullOverride>,
}

impl LogoTemplate {
    pub fn width(&self) -> f64 {
        self.rgba.width() as f64
    }
    pub fn height(&self) -> f64 {
        self.rgba.height() as f64
    }
    /// Height of the silhouette's bounding box ("logo height" in the hull rule).
    pub fn logo_height(&self) -> f64 {
        mask_bbox(&self.silhouette, 128).map(|(_, y0, _, y1)| (y1 - y0 + 1) as f64).unwrap_or(0.0)
    }
}

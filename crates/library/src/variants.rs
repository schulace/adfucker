//! Generated colour variants (PLAN.md Step 1c): monochrome, inverted, single-colour.

use image::{Rgba, RgbaImage};

use brandmask_core::ids::VariantKind;

pub fn mono(img: &RgbaImage) -> RgbaImage {
    RgbaImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y);
        let l = (0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32).round() as u8;
        Rgba([l, l, l, p[3]])
    })
}

pub fn inverted(img: &RgbaImage) -> RgbaImage {
    RgbaImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y);
        Rgba([255 - p[0], 255 - p[1], 255 - p[2], p[3]])
    })
}

/// Every opaque pixel becomes `rgb`. Note this flattens internal detail: a two-colour
/// logo becomes its silhouette (as on single-colour signage, embroidery, embossing).
pub fn single_colour(img: &RgbaImage, rgb: [u8; 3]) -> RgbaImage {
    RgbaImage::from_fn(img.width(), img.height(), |x, y| {
        let p = img.get_pixel(x, y);
        Rgba([rgb[0], rgb[1], rgb[2], p[3]])
    })
}

/// (suffix, image) pairs for all generated variants.
pub fn generate_all(img: &RgbaImage) -> Vec<(&'static str, VariantKind, RgbaImage)> {
    vec![
        ("mono", VariantKind::Mono, mono(img)),
        ("inverted", VariantKind::Inverted, inverted(img)),
        ("white", VariantKind::SingleColour, single_colour(img, [255, 255, 255])),
        ("black", VariantKind::SingleColour, single_colour(img, [0, 0, 0])),
    ]
}

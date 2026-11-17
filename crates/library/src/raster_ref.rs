//! Load a reference logo (SVG via resvg, or PNG), normalise its size and derive the silhouette.

use std::fs;
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use image::{GrayImage, Luma, Rgba, RgbaImage};
use resvg::tiny_skia::{Pixmap, Transform};
use resvg::usvg::{Options, Tree};

use brandmask_core::raster::{mask_bbox, resize_rgba};

#[derive(Clone, Debug)]
pub struct RasterOptions {
    /// Longest side of the logo artwork after normalisation (before padding).
    pub max_side: u32,
    /// Transparent border added around the artwork, as a fraction of `max_side`.
    pub pad_frac: f64,
    /// Alpha >= this counts as silhouette (lean to covering: low).
    pub alpha_thresh: u8,
}

impl Default for RasterOptions {
    fn default() -> Self {
        RasterOptions { max_side: 800, pad_frac: 0.04, alpha_thresh: 8 }
    }
}

/// Rasterise SVG bytes so that the longest side equals `max_side`.
pub fn rasterise_svg(data: &[u8], max_side: u32) -> Result<RgbaImage> {
    let tree = Tree::from_data(data, &Options::default()).map_err(|e| anyhow!("svg parse: {e}"))?;
    let size = tree.size();
    let (sw, sh) = (size.width() as f64, size.height() as f64);
    if sw <= 0.0 || sh <= 0.0 {
        return Err(anyhow!("svg has empty size"));
    }
    let s = max_side as f64 / sw.max(sh);
    let w = (sw * s).round().max(1.0) as u32;
    let h = (sh * s).round().max(1.0) as u32;
    let mut pm = Pixmap::new(w, h).ok_or_else(|| anyhow!("pixmap alloc {w}x{h}"))?;
    resvg::render(&tree, Transform::from_scale(s as f32, s as f32), &mut pm.as_mut());
    // tiny-skia stores premultiplied RGBA.
    let data = pm.data();
    Ok(RgbaImage::from_fn(w, h, |x, y| {
        let i = ((y * w + x) * 4) as usize;
        let a = data[i + 3];
        if a == 0 {
            return Rgba([0, 0, 0, 0]);
        }
        let un = |c: u8| ((c as u32 * 255 + a as u32 / 2) / a as u32).min(255) as u8;
        Rgba([un(data[i]), un(data[i + 1]), un(data[i + 2]), a])
    }))
}

/// Opaque PNGs (no alpha): key out the background colour estimated from the border.
fn key_background(img: &RgbaImage, tol: f32) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut border = Vec::new();
    for x in 0..w {
        border.push(*img.get_pixel(x, 0));
        border.push(*img.get_pixel(x, h - 1));
    }
    for y in 0..h {
        border.push(*img.get_pixel(0, y));
        border.push(*img.get_pixel(w - 1, y));
    }
    let mut bg = [0f32; 3];
    for c in 0..3 {
        let mut v: Vec<u8> = border.iter().map(|p| p[c]).collect();
        v.sort();
        bg[c] = v[v.len() / 2] as f32;
    }
    RgbaImage::from_fn(w, h, |x, y| {
        let p = img.get_pixel(x, y);
        let d = ((p[0] as f32 - bg[0]).powi(2) + (p[1] as f32 - bg[1]).powi(2) + (p[2] as f32 - bg[2]).powi(2)).sqrt();
        let a = ((d - tol * 0.5) / (tol * 0.5)).clamp(0.0, 1.0);
        Rgba([p[0], p[1], p[2], (a * 255.0) as u8])
    })
}

pub fn load_raster(path: &Path, max_side: u32) -> Result<RgbaImage> {
    let img = image::open(path).with_context(|| format!("decoding {}", path.display()))?;
    let has_alpha = img.color().has_alpha();
    let mut rgba = img.to_rgba8();
    if !has_alpha || rgba.pixels().all(|p| p[3] == 255) {
        rgba = key_background(&rgba, 40.0);
    }
    let (w, h) = rgba.dimensions();
    let s = max_side as f64 / w.max(h) as f64;
    Ok(resize_rgba(&rgba, ((w as f64 * s).round() as u32).max(1), ((h as f64 * s).round() as u32).max(1)))
}

/// Crop to the alpha bbox, then add a transparent border.
pub fn crop_and_pad(img: &RgbaImage, pad: u32, alpha_thresh: u8) -> RgbaImage {
    let a = GrayImage::from_fn(img.width(), img.height(), |x, y| Luma([img.get_pixel(x, y)[3]]));
    let (x0, y0, x1, y1) = mask_bbox(&a, alpha_thresh).unwrap_or((0, 0, img.width() - 1, img.height() - 1));
    let (cw, ch) = (x1 - x0 + 1, y1 - y0 + 1);
    let mut out = RgbaImage::new(cw + 2 * pad, ch + 2 * pad);
    for y in 0..ch {
        for x in 0..cw {
            out.put_pixel(x + pad, y + pad, *img.get_pixel(x + x0, y + y0));
        }
    }
    out
}

pub fn silhouette_from_alpha(img: &RgbaImage, thresh: u8) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| Luma([if img.get_pixel(x, y)[3] >= thresh { 255 } else { 0 }]))
}

/// Load `ref.svg` (preferred) or a raster `ref.*`, normalised and padded.
pub fn load_reference(svg: &Path, raster: Option<&Path>, opts: &RasterOptions) -> Result<RgbaImage> {
    let raw = if svg.exists() {
        let data = fs::read(svg)?;
        rasterise_svg(&data, opts.max_side).with_context(|| format!("rasterising {}", svg.display()))?
    } else {
        let Some(raster) = raster else { anyhow::bail!("no reference image next to {}", svg.display()) };
        load_raster(raster, opts.max_side)?
    };
    let pad = (opts.max_side as f64 * opts.pad_frac).round() as u32;
    Ok(crop_and_pad(&raw, pad, opts.alpha_thresh))
}

#[cfg(test)]
pub(crate) const TEST_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" viewBox="0 0 200 100">
  <circle cx="40" cy="50" r="30" fill="#d0202a"/>
  <rect x="90" y="30" width="20" height="40" fill="#1a1a8c"/>
  <rect x="115" y="30" width="20" height="40" fill="#1a1a8c"/>
  <polygon points="140,70 160,30 180,70" fill="#1a1a8c"/>
</svg>"##;

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::raster::count_on;

    #[test]
    fn svg_rasterises_with_alpha_silhouette() {
        let img = rasterise_svg(TEST_SVG.as_bytes(), 400).unwrap();
        assert_eq!((img.width(), img.height()), (400, 200));
        let sil = silhouette_from_alpha(&img, 8);
        let n = count_on(&sil, 128) as f64;
        // circle (2827) + two rects (1600) + triangle (800) in 200x100 units, x4 area.
        let expect = (2827.0 + 1600.0 + 800.0) * 4.0;
        assert!((n - expect).abs() / expect < 0.05, "silhouette {n} vs {expect}");
        assert_eq!(img.get_pixel(80, 100)[0], 0xd0);
        let padded = crop_and_pad(&img, 10, 8);
        assert_eq!(padded.width(), 340 + 20);
    }
}

//! Texture score: routes each variant to the keypoint matcher (textured) or the
//! shape matcher (flat, low-texture marks such as a plain swoosh or a single letter).

use image::GrayImage;
use serde::{Deserialize, Serialize};

use brandmask_core::raster::{blur_f32, count_on, sobel};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Route {
    Keypoint,
    Shape,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextureStats {
    /// Shi-Tomasi corners (3x3 NMS) inside the dilated silhouette.
    pub corners: usize,
    /// Corners per 10k silhouette pixels.
    pub corner_density: f64,
    /// Mean gradient magnitude over the silhouette (0..~1).
    pub grad_energy: f64,
    pub route: Route,
}

#[derive(Clone, Debug)]
pub struct TextureConfig {
    pub min_corners: usize,
    pub min_density: f64,
    /// Min eigenvalue threshold on gradients normalised to [-1, 1].
    pub eig_thresh: f32,
    /// Non-maximum suppression radius; wide enough that curved edges don't count as corners.
    pub nms_radius: i64,
}

impl Default for TextureConfig {
    fn default() -> Self {
        TextureConfig { min_corners: 40, min_density: 2.0, eig_thresh: 0.002, nms_radius: 3 }
    }
}

/// `gray` should be the template composited over mid-grey so silhouette edges count.
pub fn texture_stats(gray: &GrayImage, silhouette: &GrayImage, cfg: &TextureConfig) -> TextureStats {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let (gx, gy) = sobel(gray);
    let n = w * h;
    let norm = 1.0 / (4.0 * 255.0);
    let ixx: Vec<f32> = (0..n).map(|i| (gx[i] * norm).powi(2)).collect();
    let iyy: Vec<f32> = (0..n).map(|i| (gy[i] * norm).powi(2)).collect();
    let ixy: Vec<f32> = (0..n).map(|i| gx[i] * gy[i] * norm * norm).collect();
    let a = blur_f32(&ixx, w, h, 1);
    let c = blur_f32(&iyy, w, h, 1);
    let b = blur_f32(&ixy, w, h, 1);
    let eig: Vec<f32> = (0..n).map(|i| 0.5 * (a[i] + c[i]) - (0.25 * (a[i] - c[i]).powi(2) + b[i] * b[i]).sqrt()).collect();
    let sil = silhouette.as_raw();
    // Silhouette dilated by 3 px so edge corners count.
    let near = |x: usize, y: usize| -> bool {
        for dy in -3i64..=3 {
            for dx in -3i64..=3 {
                let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h && sil[yy as usize * w + xx as usize] >= 128 {
                    return true;
                }
            }
        }
        false
    };
    let mut corners = 0;
    let r = cfg.nms_radius.max(1);
    for y in r as usize..h.saturating_sub(r as usize) {
        for x in r as usize..w.saturating_sub(r as usize) {
            let v = eig[y * w + x];
            if v < cfg.eig_thresh {
                continue;
            }
            let mut is_max = true;
            'nms: for dy in -r..=r {
                for dx in -r..=r {
                    if (dx != 0 || dy != 0) && eig[((y as i64 + dy) as usize) * w + (x as i64 + dx) as usize] > v {
                        is_max = false;
                        break 'nms;
                    }
                }
            }
            if is_max && near(x, y) {
                corners += 1;
            }
        }
    }
    let area = count_on(silhouette, 128).max(1) as f64;
    let mut energy = 0.0;
    for i in 0..n {
        if sil[i] >= 128 {
            energy += ((gx[i] * norm).powi(2) + (gy[i] * norm).powi(2)).sqrt() as f64;
        }
    }
    let corner_density = corners as f64 * 10_000.0 / area;
    let route = if corners >= cfg.min_corners && corner_density >= cfg.min_density { Route::Keypoint } else { Route::Shape };
    TextureStats { corners, corner_density, grad_energy: energy / area, route }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;

    #[test]
    fn checkerboard_is_textured_disc_is_not() {
        let checker = GrayImage::from_fn(200, 200, |x, y| Luma([if ((x / 10) + (y / 10)) % 2 == 0 { 30 } else { 220 }]));
        let full = GrayImage::from_pixel(200, 200, Luma([255]));
        let t = texture_stats(&checker, &full, &TextureConfig::default());
        assert_eq!(t.route, Route::Keypoint, "{t:?}");
        let disc = GrayImage::from_fn(200, 200, |x, y| {
            let d = ((x as f64 - 100.0).powi(2) + (y as f64 - 100.0).powi(2)).sqrt();
            Luma([if d < 60.0 { 40 } else { 128 }])
        });
        let dmask = GrayImage::from_fn(200, 200, |x, y| Luma([if disc.get_pixel(x, y)[0] == 40 { 255 } else { 0 }]));
        let t2 = texture_stats(&disc, &dmask, &TextureConfig::default());
        assert_eq!(t2.route, Route::Shape, "{t2:?}");
    }
}

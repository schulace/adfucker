//! ASIFT-style affine-simulated views (Morel & Yu). Rotation-invariant descriptors make plain
//! in-plane rotations pointless, but steep viewing angles (tilt t = 1/cos(theta)) are not
//! handled by them. Each view = rotate by phi, then compress x by 1/t, with an x-direction
//! anti-alias blur (sigma = 0.8 sqrt(t^2 - 1)). Keypoints found in a view are mapped back
//! to canonical template coordinates with the inverse affine.

use std::f64::consts::{PI, SQRT_2};

use image::{GrayImage, Luma};

use brandmask_core::geom::{pt, BBox, Pt};
use brandmask_core::raster::bilinear_f32;
use brandmask_core::warp::{Affine2, Warp};

#[derive(Clone, Debug)]
pub struct AsiftParams {
    pub tilts: Vec<f64>,
    /// In-plane rotation step at tilt t is `rot_step_deg / t`, over [0, 180).
    pub rot_step_deg: f64,
}

impl Default for AsiftParams {
    fn default() -> Self {
        // t up to 2*sqrt(2) ~ 69 degrees of keystoning.
        AsiftParams { tilts: vec![1.0, SQRT_2, 2.0, 2.0 * SQRT_2], rot_step_deg: 72.0 }
    }
}

pub struct AffineView {
    pub tilt: f64,
    pub phi_deg: f64,
    /// Canonical -> view pixel coordinates.
    pub to_view: Affine2,
    pub to_canonical: Affine2,
    pub image: GrayImage,
    pub mask: GrayImage,
}

impl AffineView {
    pub fn view_to_canonical(&self, p: &Pt) -> Pt {
        self.to_canonical.map(p)
    }
}

/// (tilt, phi_deg) pairs that `simulate_views` will produce.
pub fn view_params(params: &AsiftParams) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for &t in &params.tilts {
        if (t - 1.0).abs() < 1e-9 {
            out.push((1.0, 0.0));
            continue;
        }
        let step = params.rot_step_deg / t;
        let mut phi = 0.0;
        while phi < 180.0 - 1e-9 {
            out.push((t, phi));
            phi += step;
        }
    }
    out
}

fn gaussian_kernel(sigma: f64) -> Vec<f32> {
    let r = (3.0 * sigma).ceil() as i64;
    let mut k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp() as f32).collect();
    let s: f32 = k.iter().sum();
    for v in &mut k {
        *v /= s;
    }
    k
}

fn blur_x(data: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    if sigma < 0.3 {
        return data.to_vec();
    }
    let k = gaussian_kernel(sigma);
    let r = (k.len() / 2) as i64;
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0f32;
            for (j, kv) in k.iter().enumerate() {
                let xx = (x as i64 + j as i64 - r).clamp(0, w as i64 - 1) as usize;
                acc += kv * data[y * w + xx];
            }
            out[y * w + x] = acc;
        }
    }
    out
}

fn warp_gray(src: &[f32], sw: usize, sh: usize, inv: &Affine2, w: u32, h: u32, outside: f32) -> Vec<f32> {
    let mut out = vec![outside; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let p = inv.map(&pt(x as f64 + 0.5, y as f64 + 0.5));
            let (sx, sy) = (p.x - 0.5, p.y - 0.5);
            if sx < -0.5 || sy < -0.5 || sx > sw as f64 - 0.5 || sy > sh as f64 - 0.5 {
                continue;
            }
            out[(y * w + x) as usize] = bilinear_f32(src, sw, sh, sx, sy);
        }
    }
    out
}

fn to_gray(v: &[f32], w: u32, h: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| Luma([v[(y * w + x) as usize].round().clamp(0.0, 255.0) as u8]))
}

fn simulate_one(gray: &GrayImage, mask: &GrayImage, tilt: f64, phi_deg: f64) -> AffineView {
    let (sw, sh) = (gray.width() as usize, gray.height() as usize);
    let g: Vec<f32> = gray.as_raw().iter().map(|&v| v as f32).collect();
    let m: Vec<f32> = mask.as_raw().iter().map(|&v| v as f32).collect();
    // Stage 1: rotate (no tilt) into a bounding canvas.
    let rot = Affine2::rotation(phi_deg * PI / 180.0);
    let corners = [pt(0.0, 0.0), pt(sw as f64, 0.0), pt(0.0, sh as f64), pt(sw as f64, sh as f64)];
    let rc: Vec<Pt> = corners.iter().map(|c| rot.map(c)).collect();
    let bb = BBox::of(&rc).unwrap();
    let rot_t = Affine2::translation(-bb.x0, -bb.y0).then_after(&rot);
    let (rw, rh) = (bb.width().ceil() as u32, bb.height().ceil() as u32);
    let rot_inv = rot_t.inverse().unwrap();
    let mut rg = warp_gray(&g, sw, sh, &rot_inv, rw, rh, 128.0);
    let mut rm = warp_gray(&m, sw, sh, &rot_inv, rw, rh, 0.0);
    // Stage 2: anti-alias along x, then compress x by 1/t.
    let sigma = 0.8 * (tilt * tilt - 1.0).max(0.0).sqrt();
    rg = blur_x(&rg, rw as usize, rh as usize, sigma);
    rm = blur_x(&rm, rw as usize, rh as usize, sigma);
    let squash = Affine2::scale(1.0 / tilt, 1.0);
    let tw = ((rw as f64) / tilt).ceil().max(1.0) as u32;
    let sq_inv = squash.inverse().unwrap();
    let vg = warp_gray(&rg, rw as usize, rh as usize, &sq_inv, tw, rh, 128.0);
    let vm = warp_gray(&rm, rw as usize, rh as usize, &sq_inv, tw, rh, 0.0);
    let to_view = squash.then_after(&rot_t);
    let to_canonical = to_view.inverse().unwrap();
    AffineView {
        tilt,
        phi_deg,
        to_view,
        to_canonical,
        image: to_gray(&vg, tw, rh),
        mask: GrayImage::from_fn(tw, rh, |x, y| Luma([if vm[(y * tw + x) as usize] >= 64.0 { 255 } else { 0 }])),
    }
}

/// Simulate all views of a template (gray composited over mid-grey + silhouette mask,
/// dilated a little by the caller so silhouette edges are describable).
pub fn simulate_views(gray: &GrayImage, mask: &GrayImage, params: &AsiftParams) -> Vec<AffineView> {
    view_params(params).into_iter().map(|(t, phi)| simulate_one(gray, mask, t, phi)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_count_and_round_trip() {
        let p = AsiftParams::default();
        // 1 + 4 + 5 + 8
        assert_eq!(view_params(&p).len(), 18);
        let gray = GrayImage::from_fn(60, 30, |x, _| Luma([(x * 4) as u8]));
        let mask = GrayImage::from_pixel(60, 30, Luma([255]));
        let v = simulate_one(&gray, &mask, 2.0, 30.0);
        let c = pt(17.0, 9.0);
        let back = v.view_to_canonical(&v.to_view.map(&c));
        assert!((back - c).norm() < 1e-9);
        // Area shrinks by ~1/t.
        let on = v.mask.as_raw().iter().filter(|&&m| m > 0).count() as f64;
        assert!((on / (60.0 * 30.0 / 2.0) - 1.0).abs() < 0.15, "{on}");
    }
}

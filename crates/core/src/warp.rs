//! Geometric models mapping template (canonical logo) coordinates to frame coordinates.
//!
//! All models implement [`Warp`]. Projective models (similarity, affine, homography) map
//! straight lines to straight lines, so polygons can be warped vertex-by-vertex; the
//! non-linear ones (cylinder, TPS) are densely sampled first, as PLAN.md Step 3.2 requires.

use std::f64::consts::{FRAC_PI_2, SQRT_2};

use nalgebra::{DMatrix, DVector, Matrix3, SMatrix, Vector3};
use serde::{Deserialize, Serialize};

use crate::geom::{centroid, pt, Pt};

pub trait Warp {
    /// Template -> frame.
    fn map(&self, p: &Pt) -> Pt;

    /// True when straight lines stay straight (vertex-only polygon warping is exact).
    fn is_projective(&self) -> bool;

    /// Warp a closed polygon. For non-linear models each edge is subdivided until its
    /// image is at most `max_frame_seg` pixels long (estimated from the warped endpoints,
    /// then refined once).
    fn warp_polygon(&self, poly: &[Pt], max_frame_seg: f64) -> Vec<Pt> {
        if self.is_projective() {
            return poly.iter().map(|p| self.map(p)).collect();
        }
        let n = poly.len();
        let mut out = Vec::with_capacity(n * 8);
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            let fa = self.map(&a);
            let fb = self.map(&b);
            let fm = self.map(&pt(0.5 * (a.x + b.x), 0.5 * (a.y + b.y)));
            // Path length through the midpoint is a better estimate on curved images.
            let len = (fm - fa).norm() + (fb - fm).norm();
            let steps = ((len / max_frame_seg.max(0.25)).ceil() as usize).clamp(1, 4096);
            for s in 0..steps {
                let t = s as f64 / steps as f64;
                out.push(self.map(&(a + (b - a) * t)));
            }
        }
        out
    }
}

// ---------------------------------------------------------------- similarity / affine

/// x' = s R(theta) x + t
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Similarity {
    pub scale: f64,
    pub angle: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Similarity {
    pub fn identity() -> Self {
        Similarity { scale: 1.0, angle: 0.0, tx: 0.0, ty: 0.0 }
    }

    pub fn to_matrix(&self) -> Matrix3<f64> {
        let (s, c) = self.angle.sin_cos();
        Matrix3::new(
            self.scale * c, -self.scale * s, self.tx,
            self.scale * s, self.scale * c, self.ty,
            0.0, 0.0, 1.0,
        )
    }

    /// Least-squares similarity (Umeyama, no reflection). Needs >= 2 points.
    pub fn fit(src: &[Pt], dst: &[Pt]) -> Option<Similarity> {
        let n = src.len();
        if n < 2 || n != dst.len() {
            return None;
        }
        let ms = centroid(src);
        let md = centroid(dst);
        let (mut sxx, mut a, mut b) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let s = src[i] - ms;
            let d = dst[i] - md;
            sxx += s.norm_squared();
            a += s.x * d.x + s.y * d.y;
            b += s.x * d.y - s.y * d.x;
        }
        if sxx < 1e-12 {
            return None;
        }
        let angle = b.atan2(a);
        let scale = (a * a + b * b).sqrt() / sxx;
        let (sn, cs) = angle.sin_cos();
        let tx = md.x - scale * (cs * ms.x - sn * ms.y);
        let ty = md.y - scale * (sn * ms.x + cs * ms.y);
        Some(Similarity { scale, angle, tx, ty })
    }
}

impl Warp for Similarity {
    fn map(&self, p: &Pt) -> Pt {
        let (s, c) = self.angle.sin_cos();
        pt(
            self.scale * (c * p.x - s * p.y) + self.tx,
            self.scale * (s * p.x + c * p.y) + self.ty,
        )
    }
    fn is_projective(&self) -> bool {
        true
    }
}

/// Row-major 2x3 affine: [a b tx; c d ty].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Affine2 {
    pub m: [f64; 6],
}

impl Affine2 {
    pub fn identity() -> Self {
        Affine2 { m: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0] }
    }
    pub fn rotation(rad: f64) -> Self {
        let (s, c) = rad.sin_cos();
        Affine2 { m: [c, -s, 0.0, s, c, 0.0] }
    }
    pub fn scale(sx: f64, sy: f64) -> Self {
        Affine2 { m: [sx, 0.0, 0.0, 0.0, sy, 0.0] }
    }
    pub fn translation(tx: f64, ty: f64) -> Self {
        Affine2 { m: [1.0, 0.0, tx, 0.0, 1.0, ty] }
    }
    /// self ∘ other (apply `other` first).
    pub fn then_after(&self, other: &Affine2) -> Affine2 {
        let a = &self.m;
        let b = &other.m;
        Affine2 {
            m: [
                a[0] * b[0] + a[1] * b[3],
                a[0] * b[1] + a[1] * b[4],
                a[0] * b[2] + a[1] * b[5] + a[2],
                a[3] * b[0] + a[4] * b[3],
                a[3] * b[1] + a[4] * b[4],
                a[3] * b[2] + a[4] * b[5] + a[5],
            ],
        }
    }
    pub fn inverse(&self) -> Option<Affine2> {
        let [a, b, tx, c, d, ty] = self.m;
        let det = a * d - b * c;
        if det.abs() < 1e-15 {
            return None;
        }
        let ia = d / det;
        let ib = -b / det;
        let ic = -c / det;
        let id = a / det;
        Some(Affine2 { m: [ia, ib, -(ia * tx + ib * ty), ic, id, -(ic * tx + id * ty)] })
    }
    /// Apply only the linear part (for mapping direction vectors).
    pub fn map_vec(&self, v: &Pt) -> Pt {
        pt(self.m[0] * v.x + self.m[1] * v.y, self.m[3] * v.x + self.m[4] * v.y)
    }
}

impl Warp for Affine2 {
    fn map(&self, p: &Pt) -> Pt {
        pt(
            self.m[0] * p.x + self.m[1] * p.y + self.m[2],
            self.m[3] * p.x + self.m[4] * p.y + self.m[5],
        )
    }
    fn is_projective(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------- homography

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Homography {
    /// Row-major 3x3, normalised so h[8] == 1 when possible.
    pub h: [f64; 9],
}

fn normalisation(points: &[Pt]) -> Matrix3<f64> {
    let c = centroid(points);
    let mean_d = points.iter().map(|p| (p - c).norm()).sum::<f64>() / points.len().max(1) as f64;
    let s = if mean_d > 1e-12 { SQRT_2 / mean_d } else { 1.0 };
    Matrix3::new(s, 0.0, -s * c.x, 0.0, s, -s * c.y, 0.0, 0.0, 1.0)
}

fn apply3(m: &Matrix3<f64>, p: &Pt) -> Pt {
    let v = m * Vector3::new(p.x, p.y, 1.0);
    pt(v.x / v.z, v.y / v.z)
}

impl Homography {
    pub fn identity() -> Self {
        Homography { h: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] }
    }

    pub fn from_matrix(m: &Matrix3<f64>) -> Self {
        let mut h = [0.0; 9];
        let scale = if m[(2, 2)].abs() > 1e-12 { m[(2, 2)] } else { 1.0 };
        for r in 0..3 {
            for c in 0..3 {
                h[r * 3 + c] = m[(r, c)] / scale;
            }
        }
        Homography { h }
    }

    pub fn matrix(&self) -> Matrix3<f64> {
        Matrix3::from_row_slice(&self.h)
    }

    pub fn inverse(&self) -> Option<Homography> {
        self.matrix().try_inverse().map(|m| Homography::from_matrix(&m))
    }

    /// self ∘ other (apply `other` first).
    pub fn compose(&self, other: &Homography) -> Homography {
        Homography::from_matrix(&(self.matrix() * other.matrix()))
    }

    pub fn from_similarity(s: &Similarity) -> Self {
        Homography::from_matrix(&s.to_matrix())
    }

    pub fn from_affine(a: &Affine2) -> Self {
        let m = a.m;
        Homography { h: [m[0], m[1], m[2], m[3], m[4], m[5], 0.0, 0.0, 1.0] }
    }

    /// Normalised DLT (Hartley). Needs >= 4 correspondences; least squares for more.
    pub fn fit_dlt(src: &[Pt], dst: &[Pt]) -> Option<Homography> {
        let n = src.len();
        if n < 4 || n != dst.len() {
            return None;
        }
        let ts = normalisation(src);
        let td = normalisation(dst);
        let mut ata = SMatrix::<f64, 9, 9>::zeros();
        for i in 0..n {
            let s = apply3(&ts, &src[i]);
            let d = apply3(&td, &dst[i]);
            let r1 = [-s.x, -s.y, -1.0, 0.0, 0.0, 0.0, d.x * s.x, d.x * s.y, d.x];
            let r2 = [0.0, 0.0, 0.0, -s.x, -s.y, -1.0, d.y * s.x, d.y * s.y, d.y];
            for row in [r1, r2] {
                for a in 0..9 {
                    for b in 0..9 {
                        ata[(a, b)] += row[a] * row[b];
                    }
                }
            }
        }
        let eig = ata.symmetric_eigen();
        let mut best = 0;
        for i in 1..9 {
            if eig.eigenvalues[i] < eig.eigenvalues[best] {
                best = i;
            }
        }
        let v = eig.eigenvectors.column(best);
        let hn = Matrix3::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
        let td_inv = td.try_inverse()?;
        let m = td_inv * hn * ts;
        if !m.iter().all(|x| x.is_finite()) || m[(2, 2)].abs() < 1e-14 {
            return None;
        }
        let h = Homography::from_matrix(&m);
        if h.matrix().determinant().abs() < 1e-14 {
            return None;
        }
        Some(h)
    }

    /// Squared reprojection error.
    pub fn error_sq(&self, src: &Pt, dst: &Pt) -> f64 {
        let p = self.map(src);
        if !p.x.is_finite() || !p.y.is_finite() {
            return f64::INFINITY;
        }
        (p - dst).norm_squared()
    }

    /// Denominator sign at `p`: points with w <= 0 are behind the camera.
    pub fn w_at(&self, p: &Pt) -> f64 {
        self.h[6] * p.x + self.h[7] * p.y + self.h[8]
    }
}

impl Warp for Homography {
    fn map(&self, p: &Pt) -> Pt {
        let h = &self.h;
        let w = h[6] * p.x + h[7] * p.y + h[8];
        pt((h[0] * p.x + h[1] * p.y + h[2]) / w, (h[3] * p.x + h[4] * p.y + h[5]) / w)
    }
    fn is_projective(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------- cylinder

/// A logo wrapped around a vertical cylinder (can, bottle), then imaged through a
/// homography. Template column `u` sits at angle `(u - axis_u) / radius` around the axis.
/// With `focal > 0` the far side is foreshortened (`focal` in template pixels).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cylinder {
    pub axis_u: f64,
    pub v_center: f64,
    pub radius: f64,
    pub focal: f64,
    pub post: Homography,
}

impl Cylinder {
    /// Template point -> "unrolled-then-projected" planar point before `post`.
    pub fn bend(&self, p: &Pt) -> Pt {
        let half_pi = FRAC_PI_2;
        let a = ((p.x - self.axis_u) / self.radius).clamp(-half_pi, half_pi);
        let x = self.radius * a.sin();
        let z = self.radius * (1.0 - a.cos());
        let k = if self.focal > 0.0 { self.focal / (self.focal + z) } else { 1.0 };
        pt(self.axis_u + x * k, self.v_center + (p.y - self.v_center) * k)
    }

    /// Visible if the template column faces the camera.
    pub fn visible(&self, p: &Pt) -> bool {
        ((p.x - self.axis_u) / self.radius).abs() < FRAC_PI_2
    }
}

impl Warp for Cylinder {
    fn map(&self, p: &Pt) -> Pt {
        self.post.map(&self.bend(p))
    }
    fn is_projective(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------- thin-plate spline

fn tps_u(r2: f64) -> f64 {
    if r2 < 1e-20 {
        0.0
    } else {
        r2 * r2.ln()
    }
}

/// 2-D thin-plate spline, template -> frame. Control points are stored normalised
/// (`(p - norm_c) * norm_s`) for conditioning.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tps {
    pub ctrl: Vec<[f64; 2]>,
    pub wx: Vec<f64>,
    pub wy: Vec<f64>,
    pub ax: [f64; 3],
    pub ay: [f64; 3],
    pub norm_c: [f64; 2],
    pub norm_s: f64,
}

impl Tps {
    /// Fit with regularisation `lambda` (0 = exact interpolation). Needs >= 3 non-collinear points.
    pub fn fit(src: &[Pt], dst: &[Pt], lambda: f64) -> Option<Tps> {
        let n = src.len();
        if n < 3 || n != dst.len() {
            return None;
        }
        let c = centroid(src);
        let mean_d = src.iter().map(|p| (p - c).norm()).sum::<f64>() / n as f64;
        let s = if mean_d > 1e-12 { 1.0 / mean_d } else { 1.0 };
        let ctrl: Vec<[f64; 2]> = src.iter().map(|p| [(p.x - c.x) * s, (p.y - c.y) * s]).collect();
        let m = n + 3;
        let mut l = DMatrix::<f64>::zeros(m, m);
        for i in 0..n {
            for j in 0..n {
                let dx = ctrl[i][0] - ctrl[j][0];
                let dy = ctrl[i][1] - ctrl[j][1];
                l[(i, j)] = tps_u(dx * dx + dy * dy);
            }
            l[(i, i)] += lambda;
            l[(i, n)] = 1.0;
            l[(i, n + 1)] = ctrl[i][0];
            l[(i, n + 2)] = ctrl[i][1];
            l[(n, i)] = 1.0;
            l[(n + 1, i)] = ctrl[i][0];
            l[(n + 2, i)] = ctrl[i][1];
        }
        let lu = l.lu();
        let mut bx = DVector::<f64>::zeros(m);
        let mut by = DVector::<f64>::zeros(m);
        for i in 0..n {
            bx[i] = dst[i].x;
            by[i] = dst[i].y;
        }
        let sx = lu.solve(&bx)?;
        let sy = lu.solve(&by)?;
        if !sx.iter().chain(sy.iter()).all(|v| v.is_finite()) {
            return None;
        }
        Some(Tps {
            ctrl,
            wx: sx.rows(0, n).iter().copied().collect(),
            wy: sy.rows(0, n).iter().copied().collect(),
            ax: [sx[n], sx[n + 1], sx[n + 2]],
            ay: [sy[n], sy[n + 1], sy[n + 2]],
            norm_c: [c.x, c.y],
            norm_s: s,
        })
    }

    /// Bending energy proxy: sum of |w|. Large values mean wild warps.
    pub fn bending(&self) -> f64 {
        self.wx.iter().chain(self.wy.iter()).map(|w| w.abs()).sum()
    }
}

impl Warp for Tps {
    fn map(&self, p: &Pt) -> Pt {
        let x = (p.x - self.norm_c[0]) * self.norm_s;
        let y = (p.y - self.norm_c[1]) * self.norm_s;
        let mut fx = self.ax[0] + self.ax[1] * x + self.ax[2] * y;
        let mut fy = self.ay[0] + self.ay[1] * x + self.ay[2] * y;
        for (i, c) in self.ctrl.iter().enumerate() {
            let dx = x - c[0];
            let dy = y - c[1];
            let u = tps_u(dx * dx + dy * dy);
            fx += self.wx[i] * u;
            fy += self.wy[i] * u;
        }
        pt(fx, fy)
    }
    fn is_projective(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------- tagged union

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Geometry {
    Homography(Homography),
    Cylinder(Cylinder),
    Tps(Tps),
}

impl Geometry {
    pub fn kind_name(&self) -> &'static str {
        match self {
            Geometry::Homography(_) => "homography",
            Geometry::Cylinder(_) => "cylinder",
            Geometry::Tps(_) => "tps",
        }
    }

    pub fn is_curved(&self) -> bool {
        !matches!(self, Geometry::Homography(_))
    }

    /// Best homography approximation through the four corners of a `w`x`h` template.
    pub fn approx_homography(&self, w: f64, h: f64) -> Option<Homography> {
        match self {
            Geometry::Homography(hm) => Some(*hm),
            _ => {
                let src = grid_points(w, h, 5);
                let dst: Vec<Pt> = src.iter().map(|p| self.map(p)).collect();
                Homography::fit_dlt(&src, &dst)
            }
        }
    }
}

/// `n`x`n` grid of points spanning [0,w]x[0,h] (inclusive).
pub fn grid_points(w: f64, h: f64, n: usize) -> Vec<Pt> {
    let n = n.max(2);
    let mut out = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            out.push(pt(w * i as f64 / (n - 1) as f64, h * j as f64 / (n - 1) as f64));
        }
    }
    out
}

impl Warp for Geometry {
    fn map(&self, p: &Pt) -> Pt {
        match self {
            Geometry::Homography(g) => g.map(p),
            Geometry::Cylinder(g) => g.map(p),
            Geometry::Tps(g) => g.map(p),
        }
    }
    fn is_projective(&self) -> bool {
        matches!(self, Geometry::Homography(_))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h_true() -> Homography {
        Homography { h: [1.2, 0.1, 30.0, -0.05, 0.9, 12.0, 0.0004, -0.0002, 1.0] }
    }

    #[test]
    fn dlt_recovers_homography_exactly() {
        let h = h_true();
        let src = grid_points(200.0, 100.0, 4);
        let dst: Vec<Pt> = src.iter().map(|p| h.map(p)).collect();
        let fit = Homography::fit_dlt(&src, &dst).unwrap();
        for p in &src {
            assert!((fit.map(p) - h.map(p)).norm() < 1e-6);
        }
        let inv = fit.inverse().unwrap();
        let q = pt(50.0, 70.0);
        assert!((inv.map(&fit.map(&q)) - q).norm() < 1e-6);
    }

    #[test]
    fn similarity_fit() {
        let s = Similarity { scale: 2.5, angle: 0.7, tx: 10.0, ty: -4.0 };
        let src = vec![pt(0.0, 0.0), pt(10.0, 0.0), pt(3.0, 8.0)];
        let dst: Vec<Pt> = src.iter().map(|p| s.map(p)).collect();
        let f = Similarity::fit(&src, &dst).unwrap();
        assert!((f.scale - 2.5).abs() < 1e-9 && (f.angle - 0.7).abs() < 1e-9);
    }

    #[test]
    fn tps_interpolates_and_is_affine_on_affine_data() {
        let a = Affine2 { m: [1.1, 0.2, 5.0, -0.1, 0.8, 3.0] };
        let src = grid_points(100.0, 50.0, 4);
        let dst: Vec<Pt> = src.iter().map(|p| a.map(p)).collect();
        let t = Tps::fit(&src, &dst, 0.0).unwrap();
        let q = pt(37.0, 21.0);
        assert!((t.map(&q) - a.map(&q)).norm() < 1e-6);
        assert!(t.bending() < 1e-6);
    }

    #[test]
    fn cylinder_compresses_edges() {
        let c = Cylinder { axis_u: 50.0, v_center: 25.0, radius: 40.0, focal: 0.0, post: Homography::identity() };
        let centre_step = (c.map(&pt(51.0, 0.0)) - c.map(&pt(50.0, 0.0))).norm();
        let edge_step = (c.map(&pt(99.0, 0.0)) - c.map(&pt(98.0, 0.0))).norm();
        assert!(edge_step < centre_step);
        let poly = vec![pt(0.0, 0.0), pt(100.0, 0.0), pt(100.0, 50.0), pt(0.0, 50.0)];
        assert!(c.warp_polygon(&poly, 2.0).len() > 4);
    }
}

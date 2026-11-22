//! Robust motion models from point correspondences: RANSAC over minimal samples, then least
//! squares on the inliers. Every model is returned as a [`Homography`] (frame t-1 -> frame t).

use brandmask_core::geom::{pt, Pt};
use brandmask_core::rng::Rng;
use brandmask_core::warp::{Homography, Similarity, Warp};
use nalgebra::{Matrix6, Vector6};

/// The motion model fitted to a segment's point flows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Model {
    /// Median displacement.
    Translation,
    /// Rotation, uniform scale, translation.
    Similarity,
    Affine,
    Homography,
}

impl Model {
    pub fn name(self) -> &'static str {
        match self {
            Model::Translation => "trans",
            Model::Similarity => "sim",
            Model::Affine => "affine",
            Model::Homography => "homog",
        }
    }

    fn min_points(self) -> usize {
        match self {
            Model::Translation => 1,
            Model::Similarity => 2,
            Model::Affine => 3,
            Model::Homography => 4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FitConfig {
    /// Inlier distance (pixels).
    pub thresh: f64,
    /// Most RANSAC hypotheses; fewer when the inlier ratio found makes more unnecessary
    /// (99% confidence), but at least `min_iters`.
    pub iters: usize,
    pub min_iters: usize,
    /// A homography needs at least this many inliers, else the affine fit is used.
    pub min_homog_inliers: usize,
}

impl Default for FitConfig {
    fn default() -> Self {
        FitConfig { thresh: 1.0, iters: 128, min_iters: 8, min_homog_inliers: 12 }
    }
}

/// A fitted motion and how well the points agree with it.
#[derive(Clone, Debug)]
pub struct Fit {
    pub h: Homography,
    pub inliers: usize,
    pub points: usize,
    /// The model actually fitted (a homography falls back to affine on too few inliers).
    pub model: Model,
}

impl Fit {
    pub fn inlier_ratio(&self) -> f64 {
        self.inliers as f64 / self.points.max(1) as f64
    }
}

/// Least-squares affine (>= 3 points, not collinear).
pub fn fit_affine(src: &[Pt], dst: &[Pt]) -> Option<Homography> {
    if src.len() < 3 || src.len() != dst.len() {
        return None;
    }
    // Centre for conditioning.
    let n = src.len() as f64;
    let (cx, cy) = (src.iter().map(|p| p.x).sum::<f64>() / n, src.iter().map(|p| p.y).sum::<f64>() / n);
    let mut ata = Matrix6::<f64>::zeros();
    let mut atb = Vector6::<f64>::zeros();
    for (s, d) in src.iter().zip(dst) {
        let (x, y) = (s.x - cx, s.y - cy);
        let r1 = Vector6::new(x, y, 1.0, 0.0, 0.0, 0.0);
        let r2 = Vector6::new(0.0, 0.0, 0.0, x, y, 1.0);
        ata += r1 * r1.transpose() + r2 * r2.transpose();
        atb += r1 * d.x + r2 * d.y;
    }
    let m = ata.cholesky()?.solve(&atb);
    if !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    // x' = a (x - cx) + b (y - cy) + tx
    let tx = m[2] - m[0] * cx - m[1] * cy;
    let ty = m[5] - m[3] * cx - m[4] * cy;
    Some(Homography { h: [m[0], m[1], tx, m[3], m[4], ty, 0.0, 0.0, 1.0] })
}

fn translation(dx: f64, dy: f64) -> Homography {
    Homography { h: [1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0] }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn fit_exact(model: Model, src: &[Pt], dst: &[Pt]) -> Option<Homography> {
    match model {
        Model::Translation => {
            let mut dx: Vec<f64> = src.iter().zip(dst).map(|(s, d)| d.x - s.x).collect();
            let mut dy: Vec<f64> = src.iter().zip(dst).map(|(s, d)| d.y - s.y).collect();
            if dx.is_empty() {
                return None;
            }
            Some(translation(median(&mut dx), median(&mut dy)))
        }
        Model::Similarity => Similarity::fit(src, dst).map(|s| Homography::from_similarity(&s)),
        Model::Affine => fit_affine(src, dst),
        Model::Homography => Homography::fit_dlt(src, dst),
    }
}

/// A frame-to-frame motion that is plausible: no flip, scale within 0.5-2, mild perspective
/// over the points' extent.
fn plausible(h: &Homography, src: &[Pt]) -> bool {
    let m = &h.h;
    let det = m[0] * m[4] - m[1] * m[3];
    if !(0.25..=4.0).contains(&det) {
        return false;
    }
    src.iter().all(|p| {
        let w = h.w_at(p);
        (0.5..=2.0).contains(&w)
    })
}

/// A motion prior: only motions within `max` pixels (mean over the points' bounding-box
/// corners) of `prior` are accepted.
#[derive(Clone, Debug)]
pub struct Gate {
    pub prior: Homography,
    pub max: f64,
}

fn corners(src: &[Pt]) -> Vec<Pt> {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in src {
        (x0, y0, x1, y1) = (x0.min(p.x), y0.min(p.y), x1.max(p.x), y1.max(p.y));
    }
    vec![pt(x0, y0), pt(x1, y0), pt(x1, y1), pt(x0, y1)]
}

/// Robust fit of `model` mapping `src` to `dst`. None with too few points or no plausible
/// hypothesis (within the gate, if any).
pub fn fit_robust(model: Model, src: &[Pt], dst: &[Pt], cfg: &FitConfig, gate: Option<&Gate>, rng: &mut Rng) -> Option<Fit> {
    let n = src.len();
    if n < model.min_points() || n != dst.len() {
        return None;
    }
    let box_pts = corners(src);
    let admit = |h: &Homography, s: &[Pt]| plausible(h, s) && gate.is_none_or(|g| mean_disagreement(h, &g.prior, &box_pts) <= g.max);
    let t2 = cfg.thresh * cfg.thresh;
    let count = |h: &Homography| src.iter().zip(dst).filter(|(s, d)| h.error_sq(s, d) <= t2).count();
    let inlier_set = |h: &Homography| -> (Vec<Pt>, Vec<Pt>) { src.iter().zip(dst).filter(|(s, d)| h.error_sq(s, d) <= t2).map(|(s, d)| (*s, *d)).unzip() };
    let k = model.min_points();
    let mut best: Option<(Homography, usize)> = None;
    if model == Model::Translation {
        // Median is already robust; one refinement on its inliers.
        let h = fit_exact(model, src, dst)?;
        if !admit(&h, src) {
            return None;
        }
        best = Some((h, count(&h)));
    } else {
        let mut idx = vec![0usize; k];
        let (mut s, mut d) = (vec![pt(0.0, 0.0); k], vec![pt(0.0, 0.0); k]);
        let (mut needed, mut done) = (cfg.iters, 0usize);
        for _ in 0..cfg.iters {
            for i in 0..k {
                idx[i] = loop {
                    let j = rng.below(n);
                    if !idx[..i].contains(&j) {
                        break j;
                    }
                };
                s[i] = src[idx[i]];
                d[i] = dst[idx[i]];
            }
            let Some(h) = fit_exact(model, &s, &d) else { continue };
            if !admit(&h, &s) {
                continue;
            }
            let c = count(&h);
            if best.as_ref().is_none_or(|b| c > b.1) {
                best = Some((h, c));
                // Adaptive stop: enough hypotheses for 99% confidence of one all-inlier
                // sample at the best inlier ratio so far.
                let r = c as f64 / n as f64;
                needed = if r >= 1.0 { 0 } else { ((0.01f64).ln() / (1.0 - r.powi(k as i32)).ln()).ceil().max(0.0) as usize };
            }
            done += 1;
            if done >= needed.max(cfg.min_iters) {
                break;
            }
        }
    }
    let (mut h, mut inl) = best?;
    // Two rounds of least squares on the inliers.
    for _ in 0..2 {
        let (s, d) = inlier_set(&h);
        if s.len() < k {
            break;
        }
        let Some(r) = fit_exact(model, &s, &d) else { break };
        if !admit(&r, &s) {
            break;
        }
        let c = count(&r);
        if c < inl {
            break;
        }
        h = r;
        inl = c;
    }
    Some(Fit { h, inliers: inl, points: n, model })
}

/// [`fit_robust`] with the homography falling back to affine when it has fewer than
/// `cfg.min_homog_inliers` inliers or no plausible hypothesis (few or degenerate points).
pub fn fit_motion(model: Model, src: &[Pt], dst: &[Pt], cfg: &FitConfig, gate: Option<&Gate>, rng: &mut Rng) -> Option<Fit> {
    if model == Model::Homography {
        if let Some(f) = fit_robust(model, src, dst, cfg, gate, rng) {
            if f.inliers >= cfg.min_homog_inliers {
                return Some(f);
            }
        }
        return fit_robust(Model::Affine, src, dst, cfg, gate, rng);
    }
    fit_robust(model, src, dst, cfg, gate, rng)
}

/// Mean distance between the images of `pts` under `a` and `b` (pixels).
pub fn mean_disagreement(a: &Homography, b: &Homography, pts: &[Pt]) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    pts.iter().map(|p| (a.map(p) - b.map(p)).norm()).sum::<f64>() / pts.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> Vec<Pt> {
        (0..64).map(|i| pt(100.0 + 7.0 * (i % 8) as f64, 50.0 + 6.0 * (i / 8) as f64)).collect()
    }

    #[test]
    fn recovers_each_model_with_outliers() {
        let truth = Homography { h: [1.02, 0.03, 4.0, -0.02, 0.99, -3.0, 0.0002, -0.0001, 1.0] };
        let src = grid();
        let mut dst: Vec<Pt> = src.iter().map(|p| truth.map(p)).collect();
        let mut rng = Rng::new(7);
        // A quarter are gross outliers.
        for (i, d) in dst.iter_mut().enumerate() {
            if i % 4 == 1 {
                *d += nalgebra::Vector2::new(rng.range(-15.0, 15.0), rng.range(-15.0, 15.0));
            }
        }
        let cfg = FitConfig::default();
        let f = fit_motion(Model::Homography, &src, &dst, &cfg, None, &mut rng).unwrap();
        assert_eq!(f.model, Model::Homography);
        assert!(mean_disagreement(&f.h, &truth, &src) < 0.05, "{f:?}");
        assert_eq!(f.inliers, 48);
        // The affine part is close to the truth over this small patch.
        let a = fit_motion(Model::Affine, &src, &dst, &cfg, None, &mut rng).unwrap();
        assert!(mean_disagreement(&a.h, &truth, &src) < 1.0, "{a:?}");
        let t = fit_motion(Model::Translation, &src, &dst, &cfg, None, &mut rng).unwrap();
        assert!(mean_disagreement(&t.h, &truth, &src) < 3.0, "{t:?}");
    }

    #[test]
    fn homography_falls_back_to_affine_on_few_points() {
        let truth = fit_affine(&[pt(0.0, 0.0), pt(1.0, 0.0), pt(0.0, 1.0)], &[pt(2.0, 1.0), pt(3.1, 1.0), pt(2.0, 1.9)]).unwrap();
        let src: Vec<Pt> = grid().into_iter().step_by(9).take(6).collect();
        let dst: Vec<Pt> = src.iter().map(|p| truth.map(p)).collect();
        let f = fit_motion(Model::Homography, &src, &dst, &FitConfig::default(), None, &mut Rng::new(1)).unwrap();
        assert_eq!(f.model, Model::Affine);
        assert!(mean_disagreement(&f.h, &truth, &src) < 1e-6);
    }

    #[test]
    fn a_gate_keeps_the_motion_near_the_prior_against_a_larger_coherent_group() {
        // 60% of the points move by (8, 0) (an occluder), 40% by (1, 1) (the logo).
        let src = grid();
        let dst: Vec<Pt> = src.iter().enumerate().map(|(i, p)| if i % 5 < 3 { pt(p.x + 8.0, p.y) } else { pt(p.x + 1.0, p.y + 1.0) }).collect();
        let cfg = FitConfig::default();
        let mut rng = Rng::new(2);
        let free = fit_motion(Model::Affine, &src, &dst, &cfg, None, &mut rng).unwrap();
        assert!((free.h.h[2] - 8.0).abs() < 1e-6, "{free:?}");
        let gate = Gate { prior: Homography { h: [1.0, 0.0, 1.5, 0.0, 1.0, 0.5, 0.0, 0.0, 1.0] }, max: 2.0 };
        let g = fit_motion(Model::Affine, &src, &dst, &cfg, Some(&gate), &mut rng).unwrap();
        assert!((g.h.h[2] - 1.0).abs() < 1e-6 && (g.h.h[5] - 1.0).abs() < 1e-6, "{g:?}");
        assert_eq!(g.inliers, 25);
    }
}

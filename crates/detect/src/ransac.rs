//! RANSAC homography (pure Rust). Deterministic for a given seed.

use brandmask_core::geom::{signed_area, Pt};
use brandmask_core::rng::Rng;
use brandmask_core::warp::Homography;

#[derive(Clone, Debug)]
pub struct RansacConfig {
    /// Inlier reprojection threshold, px.
    pub thresh: f64,
    pub max_iters: usize,
    pub confidence: f64,
    pub seed: u64,
}

impl Default for RansacConfig {
    fn default() -> Self {
        RansacConfig { thresh: 4.0, max_iters: 2000, confidence: 0.999, seed: 0x5EED }
    }
}

#[derive(Clone, Debug)]
pub struct RansacResult {
    pub h: Homography,
    pub inliers: Vec<usize>,
    pub rms: f64,
}

fn degenerate(p: &[Pt; 4]) -> bool {
    // Any three (nearly) collinear points make the DLT ill-posed.
    for (a, b, c) in [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)] {
        if signed_area(&[p[a], p[b], p[c]]).abs() < 1.0 {
            return true;
        }
    }
    false
}

fn inliers_of(h: &Homography, src: &[Pt], dst: &[Pt], t2: f64) -> (Vec<usize>, f64) {
    let mut v = Vec::new();
    let mut err = 0.0;
    for i in 0..src.len() {
        if h.w_at(&src[i]) <= 0.0 {
            continue;
        }
        let e = h.error_sq(&src[i], &dst[i]);
        if e < t2 {
            v.push(i);
            err += e;
        }
    }
    let rms = if v.is_empty() { f64::INFINITY } else { (err / v.len() as f64).sqrt() };
    (v, rms)
}

pub fn ransac_homography(src: &[Pt], dst: &[Pt], cfg: &RansacConfig) -> Option<RansacResult> {
    let n = src.len();
    if n < 4 || n != dst.len() {
        return None;
    }
    let t2 = cfg.thresh * cfg.thresh;
    let mut rng = Rng::new(cfg.seed ^ n as u64);
    let mut best: Option<(Vec<usize>, f64)> = None;
    let mut iters_needed = cfg.max_iters;
    let mut it = 0;
    while it < iters_needed.min(cfg.max_iters) {
        it += 1;
        let s = rng.sample_indices(n, 4);
        let sp = [src[s[0]], src[s[1]], src[s[2]], src[s[3]]];
        let dp = [dst[s[0]], dst[s[1]], dst[s[2]], dst[s[3]]];
        if degenerate(&sp) || degenerate(&dp) {
            continue;
        }
        let Some(h) = Homography::fit_dlt(&sp, &dp) else { continue };
        let (inl, rms) = inliers_of(&h, src, dst, t2);
        let better = match &best {
            None => inl.len() >= 4,
            Some((b, brms)) => inl.len() > b.len() || (inl.len() == b.len() && rms < *brms),
        };
        if better {
            let w = inl.len() as f64 / n as f64;
            let p_fail = 1.0 - w.powi(4);
            if p_fail > 1e-12 && p_fail < 1.0 {
                iters_needed = ((1.0 - cfg.confidence).ln() / p_fail.ln()).ceil() as usize;
            } else if p_fail <= 1e-12 {
                iters_needed = it;
            }
            best = Some((inl, rms));
        }
    }
    let (mut inl, _) = best?;
    // Local optimisation: refit on inliers until the set stops growing.
    let mut h = None;
    let mut rms = f64::INFINITY;
    for _ in 0..5 {
        let s: Vec<Pt> = inl.iter().map(|&i| src[i]).collect();
        let d: Vec<Pt> = inl.iter().map(|&i| dst[i]).collect();
        let Some(hh) = Homography::fit_dlt(&s, &d) else { break };
        let (new_inl, new_rms) = inliers_of(&hh, src, dst, t2);
        if new_inl.len() < inl.len() && h.is_some() {
            break;
        }
        let grew = new_inl.len() > inl.len();
        h = Some(hh);
        inl = new_inl;
        rms = new_rms;
        if !grew {
            break;
        }
    }
    let h = h?;
    if inl.len() < 4 {
        return None;
    }
    Some(RansacResult { h, inliers: inl, rms })
}


#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::geom::pt;
    use brandmask_core::warp::Warp;

    #[test]
    fn recovers_homography_with_40pct_outliers_and_noise() {
        let h = Homography { h: [0.8, 0.15, 400.0, -0.1, 0.9, 250.0, 0.0003, 0.0001, 1.0] };
        let mut rng = Rng::new(11);
        let mut src = Vec::new();
        let mut dst = Vec::new();
        for i in 0..200 {
            let p = pt(rng.range(0.0, 600.0), rng.range(0.0, 300.0));
            src.push(p);
            if i % 5 < 2 {
                dst.push(pt(rng.range(0.0, 1500.0), rng.range(0.0, 900.0)));
            } else {
                let q = h.map(&p);
                dst.push(pt(q.x + rng.normal() * 0.7, q.y + rng.normal() * 0.7));
            }
        }
        let r = ransac_homography(&src, &dst, &RansacConfig::default()).unwrap();
        assert!(r.inliers.len() >= 115 && r.inliers.len() <= 125, "{}", r.inliers.len());
        for c in [pt(0.0, 0.0), pt(600.0, 0.0), pt(600.0, 300.0), pt(0.0, 300.0)] {
            assert!((r.h.map(&c) - h.map(&c)).norm() < 2.0);
        }
    }
}

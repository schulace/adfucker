//! Geometric model selection: homography -> cylinder -> TPS, accepted by inlier count and
//! template coverage (PLAN.md per-frame step 2).

use brandmask_core::geom::{centroid, convex_hull, polygon_area, pt, signed_area, BBox, Pt};
use brandmask_core::rng::Rng;
use brandmask_core::warp::{grid_points, Cylinder, Geometry, Homography, Tps, Warp};

use crate::ransac::{ransac_homography, RansacConfig};

/// Static facts about a template used during fitting.
#[derive(Clone, Debug)]
pub struct TemplateInfo {
    pub w: f64,
    pub h: f64,
    /// Union convex hull of the silhouette (template px).
    pub hull: Vec<Pt>,
    pub hull_area: f64,
    pub centre: Pt,
}

#[derive(Clone, Debug)]
pub struct FitConfig {
    pub ransac: RansacConfig,
    pub min_inliers: usize,
    /// Convex hull of inlier template points / template hull area.
    pub min_coverage: f64,
    pub try_cylinder: bool,
    pub try_tps: bool,
    /// A curved model must explain this many times more inliers to be preferred.
    pub curved_gain: f64,
    pub tps_lambda: f64,
    pub tps_max_ctrl: usize,
    /// Screen: skip the fit unless one similarity explains >= min_inliers matches within
    /// max(3 x RANSAC threshold, this x the matches' frame extent). 0 disables.
    pub precheck_frac: f64,
}

impl Default for FitConfig {
    fn default() -> Self {
        FitConfig { ransac: RansacConfig::default(), min_inliers: 10, min_coverage: 0.05, try_cylinder: true, try_tps: true, curved_gain: 1.2, tps_lambda: 0.05, tps_max_ctrl: 40, precheck_frac: 0.06 }
    }
}

#[derive(Clone, Debug)]
pub struct FitResult {
    pub geometry: Geometry,
    pub inliers: Vec<usize>,
    pub coverage: f64,
    pub rms: f64,
}

pub fn coverage(tpl: &[Pt], inliers: &[usize], info: &TemplateInfo) -> f64 {
    let pts: Vec<Pt> = inliers.iter().map(|&i| tpl[i]).collect();
    if info.hull_area <= 0.0 {
        return 0.0;
    }
    (polygon_area(&convex_hull(&pts)) / info.hull_area).min(1.0)
}

/// Rejects folded, mirrored or absurdly scaled warps.
pub fn plausible(g: &dyn Warp, info: &TemplateInfo) -> bool {
    let quad = [pt(0.0, 0.0), pt(info.w, 0.0), pt(info.w, info.h), pt(0.0, info.h)];
    let q: Vec<Pt> = quad.iter().map(|p| g.map(p)).collect();
    if q.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
        return false;
    }
    let a = signed_area(&q);
    let t = info.w * info.h;
    if a <= 0.0 || a / t < 1e-6 || a / t > 1e3 {
        return false;
    }
    // Convex, consistently oriented quad (no fold-over).
    for i in 0..4 {
        if signed_area(&[q[i], q[(i + 1) % 4], q[(i + 2) % 4]]) <= 0.0 {
            return false;
        }
    }
    true
}

fn residual_inliers(g: &dyn Warp, tpl: &[Pt], frm: &[Pt], thresh: f64) -> (Vec<usize>, f64) {
    let t2 = thresh * thresh;
    let mut v = Vec::new();
    let mut e = 0.0;
    for i in 0..tpl.len() {
        let d = (g.map(&tpl[i]) - frm[i]).norm_squared();
        if d < t2 {
            v.push(i);
            e += d;
        }
    }
    let rms = if v.is_empty() { f64::INFINITY } else { (e / v.len() as f64).sqrt() };
    (v, rms)
}

fn fit_cylinder(tpl: &[Pt], frm: &[Pt], info: &TemplateInfo, cfg: &FitConfig) -> Option<(Cylinder, Vec<usize>, f64)> {
    let mut best: Option<(Cylinder, Vec<usize>, f64)> = None;
    for f in [0.35, 0.5, 0.75, 1.0, 1.5] {
        let mut cyl = Cylinder { axis_u: info.centre.x, v_center: info.centre.y, radius: info.w * f, focal: 0.0, post: Homography::identity() };
        let bent: Vec<Pt> = tpl.iter().map(|p| cyl.bend(p)).collect();
        let Some(r) = ransac_homography(&bent, frm, &cfg.ransac) else { continue };
        cyl.post = r.h;
        if !plausible(&cyl, info) {
            continue;
        }
        if best.as_ref().map(|b| r.inliers.len() > b.1.len()).unwrap_or(true) {
            best = Some((cyl, r.inliers, r.rms));
        }
    }
    best
}

/// Farthest-point sampling of up to k indices (spread-out TPS control points).
fn spread(points: &[Pt], idx: &[usize], k: usize) -> Vec<usize> {
    if idx.len() <= k {
        return idx.to_vec();
    }
    let mut chosen = vec![idx[0]];
    let mut dmin: Vec<f64> = idx.iter().map(|&i| (points[i] - points[idx[0]]).norm_squared()).collect();
    while chosen.len() < k {
        let (j, _) = dmin.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
        let c = idx[j];
        chosen.push(c);
        for (m, &i) in idx.iter().enumerate() {
            dmin[m] = dmin[m].min((points[i] - points[c]).norm_squared());
        }
    }
    chosen
}

fn fit_tps(tpl: &[Pt], frm: &[Pt], seed_h: &Homography, info: &TemplateInfo, cfg: &FitConfig) -> Option<(Tps, Vec<usize>, f64)> {
    // Candidates: loose homography inliers (curvature shows up as moderate residuals).
    let (loose, _) = residual_inliers(seed_h, tpl, frm, cfg.ransac.thresh * 4.0);
    if loose.len() < 20 {
        return None;
    }
    let ctrl = spread(tpl, &loose, cfg.tps_max_ctrl);
    let s: Vec<Pt> = ctrl.iter().map(|&i| tpl[i]).collect();
    let d: Vec<Pt> = ctrl.iter().map(|&i| frm[i]).collect();
    let mut tps = Tps::fit(&s, &d, cfg.tps_lambda)?;
    // One refinement round on everything that agrees.
    let (inl, _) = residual_inliers(&tps, tpl, frm, cfg.ransac.thresh);
    if inl.len() >= 20 {
        let ctrl = spread(tpl, &inl, cfg.tps_max_ctrl);
        let s: Vec<Pt> = ctrl.iter().map(|&i| tpl[i]).collect();
        let d: Vec<Pt> = ctrl.iter().map(|&i| frm[i]).collect();
        if let Some(t2) = Tps::fit(&s, &d, cfg.tps_lambda) {
            tps = t2;
        }
    }
    if !plausible(&tps, info) {
        return None;
    }
    let (inl, rms) = residual_inliers(&tps, tpl, frm, cfg.ransac.thresh);
    Some((tps, inl, rms))
}

/// Most correspondences one similarity transform (rotation, uniform scale, translation)
/// explains within `tol` px, by 2-point RANSAC over `iters` deterministic samples. A cheap
/// screen before the full fit: clusters of chance matches (generic patches voting for a logo)
/// cannot agree on any transform, while a real logo still agrees under a loose tolerance
/// despite perspective or curvature.
pub fn similarity_consensus(tpl: &[Pt], frm: &[Pt], tol: f64, iters: usize, seed: u64) -> usize {
    let n = tpl.len().min(frm.len());
    if n < 2 {
        return n;
    }
    let mut rng = Rng::new(seed ^ n as u64);
    let t2 = tol * tol;
    let mut best = 0;
    for _ in 0..iters {
        let (i, j) = (rng.below(n), rng.below(n));
        let (dt, df) = (tpl[j] - tpl[i], frm[j] - frm[i]);
        let l2 = dt.norm_squared();
        if i == j || l2 < 1.0 {
            continue;
        }
        // frame = a * template + b over complex numbers: a = df / dt.
        let (ar, ai) = ((df.x * dt.x + df.y * dt.y) / l2, (df.y * dt.x - df.x * dt.y) / l2);
        let count = (0..n)
            .filter(|&k| {
                let v = tpl[k] - tpl[i];
                let (px, py) = (frm[i].x + ar * v.x - ai * v.y, frm[i].y + ai * v.x + ar * v.y);
                (px - frm[k].x).powi(2) + (py - frm[k].y).powi(2) < t2
            })
            .count();
        best = best.max(count);
        if best == n {
            break;
        }
    }
    best
}

pub fn fit_geometry(tpl: &[Pt], frm: &[Pt], info: &TemplateInfo, cfg: &FitConfig) -> Option<FitResult> {
    if cfg.precheck_frac > 0.0 {
        let diag = BBox::of(frm).map(|b| (b.width().powi(2) + b.height().powi(2)).sqrt()).unwrap_or(0.0);
        let tol = (3.0 * cfg.ransac.thresh).max(cfg.precheck_frac * diag);
        if similarity_consensus(tpl, frm, tol, 64, cfg.ransac.seed) < cfg.min_inliers {
            return None;
        }
    }
    let r = ransac_homography(tpl, frm, &cfg.ransac)?;
    let mut best = if plausible(&r.h, info) {
        Some(FitResult { geometry: Geometry::Homography(r.h), coverage: coverage(tpl, &r.inliers, info), inliers: r.inliers.clone(), rms: r.rms })
    } else {
        None
    };
    let base = best.as_ref().map(|b| b.inliers.len()).unwrap_or(0);
    let outliers = tpl.len() - base;
    // Only bother with curved models when many matches are unexplained.
    if cfg.try_cylinder && outliers >= 8 {
        if let Some((cyl, inl, rms)) = fit_cylinder(tpl, frm, info, cfg) {
            if inl.len() as f64 >= base as f64 * cfg.curved_gain && inl.len() >= cfg.min_inliers {
                best = Some(FitResult { geometry: Geometry::Cylinder(cyl), coverage: coverage(tpl, &inl, info), inliers: inl, rms });
            }
        }
    }
    if cfg.try_tps && outliers >= 8 {
        let cur = best.as_ref().map(|b| b.inliers.len()).unwrap_or(0);
        if let Some((tps, inl, rms)) = fit_tps(tpl, frm, &r.h, info, cfg) {
            if inl.len() as f64 >= cur as f64 * cfg.curved_gain && inl.len() >= cfg.min_inliers {
                best = Some(FitResult { geometry: Geometry::Tps(tps), coverage: coverage(tpl, &inl, info), inliers: inl, rms });
            }
        }
    }
    let b = best?;
    (b.inliers.len() >= cfg.min_inliers && b.coverage >= cfg.min_coverage).then_some(b)
}

/// Template info from a silhouette hull polygon.
pub fn template_info(w: f64, h: f64, hull: Vec<Pt>) -> TemplateInfo {
    let hull_area = polygon_area(&hull);
    let centre = if hull.is_empty() { pt(0.5 * w, 0.5 * h) } else { centroid(&hull) };
    TemplateInfo { w, h, hull, hull_area, centre }
}

/// Grid of template points (for tests/visualisation).
pub fn template_grid(info: &TemplateInfo, n: usize) -> Vec<Pt> {
    grid_points(info.w, info.h, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::rng::Rng;

    fn info() -> TemplateInfo {
        template_info(400.0, 200.0, vec![pt(0.0, 0.0), pt(400.0, 0.0), pt(400.0, 200.0), pt(0.0, 200.0)])
    }

    fn matches(g: &dyn Warp, n: usize, outlier_frac: f64, seed: u64) -> (Vec<Pt>, Vec<Pt>) {
        let mut rng = Rng::new(seed);
        let mut t = Vec::new();
        let mut f = Vec::new();
        for _ in 0..n {
            let p = pt(rng.range(0.0, 400.0), rng.range(0.0, 200.0));
            t.push(p);
            if rng.chance(outlier_frac) {
                f.push(pt(rng.range(0.0, 1200.0), rng.range(0.0, 800.0)));
            } else {
                let q = g.map(&p);
                f.push(pt(q.x + rng.normal() * 0.5, q.y + rng.normal() * 0.5));
            }
        }
        (t, f)
    }

    #[test]
    fn flat_logo_fits_homography() {
        let h = Homography { h: [0.9, 0.1, 300.0, -0.05, 1.0, 200.0, 0.0002, 0.0, 1.0] };
        let (t, f) = matches(&h, 150, 0.3, 1);
        let r = fit_geometry(&t, &f, &info(), &FitConfig::default()).unwrap();
        assert_eq!(r.geometry.kind_name(), "homography");
        assert!(r.coverage > 0.8);
        let c = pt(400.0, 200.0);
        assert!((r.geometry.map(&c) - h.map(&c)).norm() < 2.0);
    }

    #[test]
    fn can_label_fits_cylinder() {
        let post = Homography { h: [1.0, 0.0, 300.0, 0.0, 1.0, 200.0, 0.0, 0.0, 1.0] };
        let cyl = Cylinder { axis_u: 200.0, v_center: 100.0, radius: 200.0, focal: 0.0, post };
        let (t, f) = matches(&cyl, 200, 0.2, 2);
        let r = fit_geometry(&t, &f, &info(), &FitConfig::default()).unwrap();
        assert_ne!(r.geometry.kind_name(), "homography", "curved surface should not be flat");
        let mut worst: f64 = 0.0;
        for p in grid_points(400.0, 200.0, 6) {
            if (p.x - 200.0).abs() < 180.0 {
                worst = worst.max((r.geometry.map(&p) - cyl.map(&p)).norm());
            }
        }
        assert!(worst < 6.0, "worst {worst}");
    }

    #[test]
    fn rejects_random_matches() {
        let mut rng = Rng::new(3);
        let t: Vec<Pt> = (0..60).map(|_| pt(rng.range(0.0, 400.0), rng.range(0.0, 200.0))).collect();
        let f: Vec<Pt> = (0..60).map(|_| pt(rng.range(0.0, 1200.0), rng.range(0.0, 800.0))).collect();
        assert!(fit_geometry(&t, &f, &info(), &FitConfig::default()).is_none());
    }

    #[test]
    fn similarity_screen_passes_perspective_and_rejects_chance_matches() {
        // 60 matches through a strong perspective homography (w from 1 to 1.24 across the
        // logo), 30% replaced by outliers: at 6% of the extent one similarity still explains
        // all 42 inliers. 60 random pairs over a compact area: far below min_inliers.
        let h = Homography { h: [0.9, 0.15, 300.0, -0.05, 0.8, 120.0, 0.0006, -0.0003, 1.0] };
        let mut rng = Rng::new(9);
        let (mut t, mut f) = (Vec::new(), Vec::new());
        for k in 0..60 {
            let p = pt(rng.range(0.0, 400.0), rng.range(0.0, 200.0));
            t.push(p);
            f.push(if k % 10 < 3 { pt(rng.range(0.0, 900.0), rng.range(0.0, 600.0)) } else { h.map(&p) });
        }
        let frac = FitConfig::default().precheck_frac;
        let diag = |p: &[Pt]| BBox::of(p).map(|b| (b.width().powi(2) + b.height().powi(2)).sqrt()).unwrap();
        assert!(similarity_consensus(&t, &f, frac * diag(&f), 64, 1) >= 40);
        let rt: Vec<Pt> = (0..60).map(|_| pt(rng.range(0.0, 400.0), rng.range(0.0, 200.0))).collect();
        let rf: Vec<Pt> = (0..60).map(|_| pt(rng.range(300.0, 500.0), rng.range(100.0, 260.0))).collect();
        assert!(similarity_consensus(&rt, &rf, frac * diag(&rf), 64, 1) < 8);
    }
}
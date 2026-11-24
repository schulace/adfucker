//! One frame-to-frame step of each tracked mask's motion.
//!
//! Every method returns the mask's motion as a homography from frame t-1 to frame t:
//! - [`Method::Block`]: run2's carry-forward: block matching of the mask's bounding box
//!   (integer shift within ±radius, [`GpuBlockMatcher`]).
//! - [`Method::Region`]: Lucas-Kanade flow of a grid of points over the mask's inside, robust
//!   fit of a [`Model`].
//! - [`Method::Edges`]: the same with points along the mask's outline (optionally inset).
//!
//! All masks of a frame share one GPU launch (and one read-back) per step.

use std::sync::Arc;

use anyhow::Result;
use brandmask_core::geom::{pt, Pt};
use brandmask_core::rng::Rng;
use brandmask_core::warp::{Homography, Warp};
use brandmask_gpu::{FlowConfig, GpuBlockMatcher, GpuContext, GpuFlow, GpuGray, GpuPyramid, PointFlow};

use crate::fit::{fit_motion, FitConfig, Gate, Model};
use crate::points::{bounds, dist_to_polys, edge_points, inside, region_points};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// Block matching of the box, search radius in pixels.
    Block { radius: u32 },
    /// LK flow at about `max_pts` grid points inside the mask.
    Region { max_pts: usize, model: Model },
    /// LK flow at `max_pts` points along the outline, `inset` pixels inside it.
    Edges { max_pts: usize, inset: f64, model: Model },
}

impl Method {
    pub fn name(&self) -> String {
        match *self {
            Method::Block { radius } => format!("block_r{radius}"),
            Method::Region { max_pts, model } => format!("region{max_pts}_{}", model.name()),
            Method::Edges { max_pts, inset, model } => {
                if inset > 0.0 {
                    format!("edges{max_pts}_in{inset}_{}", model.name())
                } else {
                    format!("edges{max_pts}_{}", model.name())
                }
            }
        }
    }
}

/// Points carried between steps for one mask (see [`Tracker::step`]), in the last frame's
/// pixels. Start empty.
#[derive(Clone, Debug, Default)]
pub struct Carried {
    pub pts: Vec<Pt>,
}

/// A frame prepared for tracking: its gray image (the tracking resolution) and, for the flow
/// methods, its pyramid.
pub struct TrackFrame {
    pub gray: GpuGray,
    pub pyr: Option<GpuPyramid>,
}

/// One mask's motion over one step.
#[derive(Clone, Debug)]
pub struct StepResult {
    /// Frame t-1 -> frame t (identity when nothing could be measured).
    pub h: Homography,
    /// A motion was measured and looks trustworthy (block: match MAD within the limit; flow:
    /// a fit with enough inliers).
    pub ok: bool,
    /// Points tracked / used in the fit / inliers.
    pub points: usize,
    pub used: usize,
    pub inliers: usize,
    /// Block matching's MAD at the best shift.
    pub mad: Option<f32>,
    /// The points and where the flow put them (the fit's input).
    pub flows: Vec<(Pt, Pt)>,
}

impl StepResult {
    fn lost(points: usize) -> StepResult {
        StepResult { h: Homography::identity(), ok: false, points, used: 0, inliers: 0, mad: None, flows: Vec::new() }
    }
}

#[derive(Clone, Debug)]
pub struct TrackerConfig {
    pub flow: FlowConfig,
    pub fit: FitConfig,
    /// Flow points with a smaller structure-tensor eigenvalue (texture) are not used.
    pub min_eig: f32,
    /// Flow points with a larger final mean residual (gray levels) are not used.
    pub max_err: f32,
    /// A flow step is trusted with at least this many inliers and this inlier ratio.
    pub min_inliers: usize,
    pub min_inlier_ratio: f64,
    /// Block matching: a best match worse than this MAD is untrusted (run2's --carry-max-mad).
    pub max_mad: f32,
    /// With a motion prior (e.g. the last step's motion): only fits within
    /// `gate_px + gate_frac * |prior motion|` of it are accepted, unless an unconstrained fit
    /// has at least `free_ratio` inliers (the motion really changed); otherwise the step
    /// coasts on the prior and is flagged untrusted (occluder, heavy blur).
    pub gate_px: f64,
    pub gate_frac: f64,
    pub free_ratio: f64,
    /// With carried points, the fit uses only them when at least this many tracked well.
    pub min_carried: usize,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        TrackerConfig { flow: FlowConfig::default(), fit: FitConfig::default(), min_eig: 2.0, max_err: 24.0, min_inliers: 6, min_inlier_ratio: 0.3, max_mad: 20.0, gate_px: 2.5, gate_frac: 0.3, free_ratio: 0.6, min_carried: 12 }
    }
}

pub struct Tracker {
    pub cfg: TrackerConfig,
    flow: GpuFlow,
    block: GpuBlockMatcher,
}

impl Tracker {
    pub fn new(ctx: Arc<GpuContext>, cfg: TrackerConfig) -> Tracker {
        Tracker { flow: GpuFlow::new(ctx.clone(), cfg.flow.clone()), block: GpuBlockMatcher::new(ctx), cfg }
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn warm_up(&self) -> Result<()> {
        self.flow.warm_up()?;
        self.block.warm_up()
    }

    /// Wraps a gray frame for tracking; the pyramid is built (queued) when `flow` is set.
    pub fn prepare(&self, gray: GpuGray, flow: bool) -> TrackFrame {
        let pyr = flow.then(|| self.flow.pyramid(&gray));
        TrackFrame { gray, pyr }
    }

    /// The points `method` measures a mask (its polygons) at.
    pub fn points(&self, method: &Method, polys: &[Vec<Pt>], w: u32, h: u32) -> Vec<Pt> {
        match *method {
            Method::Block { .. } => Vec::new(),
            Method::Region { max_pts, .. } => region_points(polys, w, h, max_pts),
            Method::Edges { max_pts, inset, .. } => edge_points(polys, w, h, max_pts, inset),
        }
    }

    /// The motion of each mask (`masks[i]` = its polygons in `prev`'s pixels) from `prev` to
    /// `cur`. One GPU launch for all masks.
    ///
    /// Flow methods take two optional per-mask states:
    /// - `priors`: a motion prior (e.g. the last step's motion; see [`TrackerConfig::gate_px`]).
    /// - `carried`: points carried between steps (KLT-style). The fit uses the carried points
    ///   when enough of them tracked, else carried and fresh ones; afterwards the carried set
    ///   becomes the inliers (carried first, then fresh) still on the mask, at their new
    ///   positions. An occluder or background that crosses the mask then has to outvote points
    ///   that have agreed with the mask's motion before, instead of fresh samples.
    #[cfg(not(target_family = "wasm"))]
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        method: &Method,
        prev: &TrackFrame,
        cur: &TrackFrame,
        masks: &[Vec<Vec<Pt>>],
        priors: Option<&[Homography]>,
        carried: Option<&mut [Carried]>,
        rng: &mut Rng,
    ) -> Result<Vec<StepResult>> {
        brandmask_gpu::block_on(self.step_async(method, prev, cur, masks, priors, carried, rng))
    }

    /// [`Tracker::step`] without blocking the thread (the one implementation).
    #[allow(clippy::too_many_arguments)]
    pub async fn step_async(
        &self,
        method: &Method,
        prev: &TrackFrame,
        cur: &TrackFrame,
        masks: &[Vec<Vec<Pt>>],
        priors: Option<&[Homography]>,
        mut carried: Option<&mut [Carried]>,
        rng: &mut Rng,
    ) -> Result<Vec<StepResult>> {
        let (w, h) = (prev.gray.w, prev.gray.h);
        if let Method::Block { radius } = *method {
            let boxes: Vec<[u32; 4]> = masks
                .iter()
                .map(|m| {
                    let b = bounds(m).unwrap_or([0.0; 4]);
                    let c = |v: f64, lim: u32| v.clamp(0.0, lim as f64) as u32;
                    [c(b[0].floor(), w - 1), c(b[1].floor(), h - 1), c(b[2].ceil() + 1.0, w), c(b[3].ceil() + 1.0, h)]
                })
                .collect();
            let motion = self.block.match_boxes_async(&prev.gray, &cur.gray, &boxes, radius).await?;
            return Ok(motion
                .into_iter()
                .map(|m| StepResult {
                    h: Homography { h: [1.0, 0.0, m.dx as f64, 0.0, 1.0, m.dy as f64, 0.0, 0.0, 1.0] },
                    ok: m.mad <= self.cfg.max_mad,
                    points: 0,
                    used: 0,
                    inliers: 0,
                    mad: Some(m.mad),
                    flows: Vec::new(),
                })
                .collect());
        }
        let (Some(pp), Some(cp)) = (&prev.pyr, &cur.pyr) else { anyhow::bail!("flow tracking needs frames prepared with pyramids") };
        let (model, max_pts) = match *method {
            Method::Region { model, max_pts } | Method::Edges { model, max_pts, .. } => (model, max_pts),
            Method::Block { .. } => unreachable!(),
        };
        let fresh: Vec<Vec<Pt>> = masks.iter().map(|m| self.points(method, m, w, h)).collect();
        let kept: Vec<Vec<Pt>> = match &carried {
            Some(c) => c.iter().map(|c| c.pts.iter().filter(|p| p.x >= 2.0 && p.y >= 2.0 && p.x <= w as f64 - 3.0 && p.y <= h as f64 - 3.0).copied().collect()).collect(),
            None => vec![Vec::new(); masks.len()],
        };
        let flat: Vec<[f32; 2]> = kept.iter().zip(&fresh).flat_map(|(k, f)| k.iter().chain(f)).map(|p| [p.x as f32, p.y as f32]).collect();
        let flows = self.flow.track_async(pp, cp, &flat).await?;
        let mut out = Vec::with_capacity(masks.len());
        let mut at = 0;
        for i in 0..masks.len() {
            let (nk, nf) = (kept[i].len(), fresh[i].len());
            let (fk, ff) = (&flows[at..at + nk], &flows[at + nk..at + nk + nf]);
            at += nk + nf;
            let pk = self.good_pairs(&kept[i], fk);
            let pf = self.good_pairs(&fresh[i], ff);
            let use_kept = nk > 0 && pk.len() >= self.cfg.min_carried;
            let mut pairs: Vec<(Pt, Pt)> = if use_kept { pk.clone() } else { pk.iter().chain(&pf).copied().collect() };
            if pairs.len() < 4 {
                // Too little texture by the thresholds: use whatever tracked.
                let all: Vec<Pt> = kept[i].iter().chain(&fresh[i]).copied().collect();
                let fl: Vec<PointFlow> = fk.iter().chain(ff).copied().collect();
                pairs = all.iter().zip(&fl).filter(|(_, f)| f.ok).map(|(p, f)| (*p, pt(p.x + f.dx as f64, p.y + f.dy as f64))).collect();
            }
            let mut r = self.fit_pairs(model, pairs, nk + nf, priors.map(|v| &v[i]), rng);
            if !plausible_on_mask(&r.h, &masks[i]) {
                // A fit on clustered points can be wild away from them (perspective blow-up):
                // coast on the prior (or stay), untrusted.
                r.h = priors.map_or(Homography::identity(), |v| v[i]);
                r.ok = false;
            }
            if let Some(c) = carried.as_deref_mut() {
                // Inliers of the step's motion that are still on the moved mask.
                let moved: Vec<Vec<Pt>> = masks[i].iter().map(|poly| poly.iter().map(|p| r.h.map(p)).collect()).collect();
                let t2 = (1.5 * self.cfg.fit.thresh).powi(2);
                c[i].pts = pk
                    .iter()
                    .chain(&pf)
                    .filter(|(s, d)| r.h.error_sq(s, d) <= t2 && (inside(&moved, d) || dist_to_polys(&moved, d) <= 3.0))
                    .map(|(_, d)| *d)
                    .take(max_pts)
                    .collect();
            }
            out.push(r);
        }
        Ok(out)
    }

    /// The trustworthy flows of `pts`: (point, point + flow).
    fn good_pairs(&self, pts: &[Pt], flows: &[PointFlow]) -> Vec<(Pt, Pt)> {
        let good = |f: &PointFlow| f.ok && f.min_eig >= self.cfg.min_eig && f.err <= self.cfg.max_err;
        pts.iter().zip(flows).filter(|(_, f)| good(f)).map(|(p, f)| (*p, pt(p.x + f.dx as f64, p.y + f.dy as f64))).collect()
    }

    fn fit_pairs(&self, model: Model, pairs: Vec<(Pt, Pt)>, points: usize, prior: Option<&Homography>, rng: &mut Rng) -> StepResult {
        let (src, dst): (Vec<Pt>, Vec<Pt>) = pairs.iter().copied().unzip();
        let cfg = &self.cfg;
        let fit = match prior {
            None => fit_motion(model, &src, &dst, &cfg.fit, None, rng),
            Some(prior) => {
                let moved = if src.is_empty() { 0.0 } else { src.iter().map(|p| (prior.map(p) - p).norm()).sum::<f64>() / src.len() as f64 };
                let gate = Gate { prior: *prior, max: cfg.gate_px + cfg.gate_frac * moved };
                let support = cfg.min_inliers.max((0.2 * src.len() as f64).ceil() as usize);
                match fit_motion(model, &src, &dst, &cfg.fit, Some(&gate), rng).filter(|f| f.inliers >= support) {
                    Some(f) => Some(f),
                    None => match fit_motion(model, &src, &dst, &cfg.fit, None, rng).filter(|f| f.inlier_ratio() >= cfg.free_ratio) {
                        Some(f) => Some(f),
                        // Coast on the prior, untrusted.
                        None => return StepResult { h: *prior, flows: pairs, used: src.len(), ..StepResult::lost(points) },
                    },
                }
            }
        };
        let Some(fit) = fit else {
            return StepResult { flows: pairs, ..StepResult::lost(points) };
        };
        let ok = fit.inliers >= cfg.min_inliers.min(src.len()) && fit.inlier_ratio() >= cfg.min_inlier_ratio;
        StepResult { h: fit.h, ok, points, used: src.len(), inliers: fit.inliers, mad: None, flows: pairs }
    }
}

/// A frame-to-frame motion that keeps every vertex of the mask in front of the camera with
/// mild perspective (w within 0.67-1.5) and its area within a factor of 2.
fn plausible_on_mask(h: &Homography, polys: &[Vec<Pt>]) -> bool {
    use brandmask_core::geom::signed_area;
    polys.iter().all(|poly| {
        let a0 = signed_area(poly);
        let moved: Vec<Pt> = poly.iter().map(|p| h.map(p)).collect();
        let a1 = signed_area(&moved);
        poly.iter().all(|p| (0.67..=1.5).contains(&h.w_at(p))) && moved.iter().all(|p| p.x.is_finite() && p.y.is_finite()) && (a0.abs() < 1.0 || (a1 / a0 > 0.5 && a1 / a0 < 2.0))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_gpu::GpuFrameOps;
    use image::{GrayImage, Luma};

    /// Texture warped by the inverse of (rotation `a` about (cx, cy), then shift).
    fn scene(w: u32, h: u32, a: f64, sx: f64, sy: f64) -> GrayImage {
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        GrayImage::from_fn(w, h, |x, y| {
            let (u, v) = (x as f64 - sx - cx, y as f64 - sy - cy);
            let (s, c) = (-a).sin_cos();
            let (x, y) = (c * u - s * v + cx, s * u + c * v + cy);
            let v = 128.0 + 40.0 * (x * 0.21 + 1.3).sin() * (y * 0.17 + 0.4).cos() + 35.0 * (x * 0.07 - y * 0.11 + 2.1).sin() + 25.0 * ((x + 2.0 * y) * 0.31).sin();
            Luma([v.clamp(0.0, 255.0).round() as u8])
        })
    }

    #[test]
    fn every_method_follows_a_moving_textured_mask() {
        let ctx = Arc::new(GpuContext::new().unwrap());
        let ops = GpuFrameOps::new(ctx.clone());
        let tr = Tracker::new(ctx, TrackerConfig::default());
        let (w, h) = (320, 180);
        let (a, sx, sy) = (0.03, 4.0, -3.0);
        let prev = tr.prepare(ops.upload_gray(&scene(w, h, 0.0, 0.0, 0.0)), true);
        let cur = tr.prepare(ops.upload_gray(&scene(w, h, a, sx, sy)), true);
        let poly = vec![pt(130.0, 60.0), pt(200.0, 65.0), pt(195.0, 120.0), pt(135.0, 115.0)];
        let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
        let truth = |p: &Pt| {
            let (s, c) = a.sin_cos();
            pt(c * (p.x - cx) - s * (p.y - cy) + cx + sx, s * (p.x - cx) + c * (p.y - cy) + cy + sy)
        };
        let methods = [
            (Method::Block { radius: 12 }, 3.0),
            (Method::Region { max_pts: 128, model: Model::Homography }, 0.3),
            (Method::Region { max_pts: 128, model: Model::Translation }, 3.0),
            (Method::Edges { max_pts: 48, inset: 0.0, model: Model::Homography }, 0.3),
            (Method::Edges { max_pts: 48, inset: 3.0, model: Model::Affine }, 0.3),
        ];
        let mut rng = Rng::new(3);
        for (m, tol) in methods {
            let r = tr.step(&m, &prev, &cur, &[vec![poly.clone()]], None, None, &mut rng).unwrap();
            assert!(r[0].ok, "{}: {:?}", m.name(), r[0]);
            let err = poly.iter().map(|p| (r[0].h.map(p) - truth(p)).norm()).fold(0.0, f64::max);
            assert!(err < tol, "{}: corner error {err:.3}", m.name());
        }
    }
}

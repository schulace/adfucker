//! Flow tracking for the run2 engine: a logo the policy masked stays masked, its mask moved by optical
//! flow ([`brandmask_track::Tracker`]), until it leaves the frame or the flow loses it.
//!
//! Two flow paths, switchable per frame ([`TrackMode`]):
//! - `region`: Lucas-Kanade flow of a grid of points over the mask, robust homography fit.
//! - `region-kp`: the same plus the last step's motion as a prior and the inlier points carried
//!   from step to step (an occluder has to outvote points that already agreed with the logo).
//!   More robust (IoU 0.835 vs 0.768 after 30 frames, 0.61 vs 0.32 through occlusion,
//!   reports/flow_tracking.md) and dearer (~2 ms vs ~1.4 ms for 4 logos at 1440p on an M2).
//!
//! `auto` runs `region-kp` and drops to `region` while the frame time is over a budget.
//! `block` is the earlier behaviour (block-matched carry for a few frames, periodic
//! re-classification of masked tracks).

use brandmask_core::geom::{pt, Pt};
use brandmask_core::warp::{Homography, Warp};
use brandmask_gpu::{MaskJob, MaskPoly};
use brandmask_track::{Model, Method};

/// How masked tracks are followed between frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum TrackMode {
    /// Block-matched carry for `--carry-frames`, masked tracks re-classified (the old path).
    Block,
    /// Region flow, homography fit.
    Region,
    /// Region flow with a motion prior and carried points.
    RegionKp,
    /// `region-kp`, dropping to `region` while the frame time is over `--frame-budget-ms`.
    Auto,
}

impl TrackMode {
    pub fn uses_flow(self) -> bool {
        self != TrackMode::Block
    }

    /// The mode of a flag value: `block`, `region`, `region-kp` or `auto`.
    pub fn parse(s: &str) -> Option<TrackMode> {
        Some(match s {
            "block" => TrackMode::Block,
            "region" => TrackMode::Region,
            "region-kp" => TrackMode::RegionKp,
            "auto" => TrackMode::Auto,
            _ => return None,
        })
    }
}

impl TrackModel {
    /// The model of a flag value: `homography` or `affine`.
    pub fn parse(s: &str) -> Option<TrackModel> {
        Some(match s {
            "homography" => TrackModel::Homography,
            "affine" => TrackModel::Affine,
            _ => return None,
        })
    }
}

/// Points per mask for region flow (the study's region256).
pub const REGION_PTS: usize = 256;

/// Motion model fitted to a mask's flow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "clap", derive(clap::ValueEnum))]
pub enum TrackModel {
    /// Needed for perspective (planes tilting); can blow up on clustered points.
    Homography,
    /// Fewer degrees of freedom: steadier under blur and noise, no perspective.
    Affine,
}

/// The tracker method of the flow paths (both region flow; `region-kp` adds per-track state,
/// not a different method).
pub fn region_method(model: TrackModel) -> Method {
    let model = match model {
        TrackModel::Homography => Model::Homography,
        TrackModel::Affine => Model::Affine,
    };
    Method::Region { max_pts: REGION_PTS, model }
}

/// Picks the flow path per frame in `auto` mode: `region-kp` until the smoothed frame time
/// exceeds the budget, then `region` until it falls below 85% of it (hysteresis).
pub struct ModeSwitch {
    mode: TrackMode,
    budget_ms: f64,
    ema_ms: Option<f64>,
    cheap: bool,
}

impl ModeSwitch {
    pub fn new(mode: TrackMode, budget_ms: f64) -> ModeSwitch {
        ModeSwitch { mode, budget_ms, ema_ms: None, cheap: false }
    }

    /// The path for the next frame (`Region` or `RegionKp` for the flow modes).
    pub fn current(&self) -> TrackMode {
        match self.mode {
            TrackMode::Auto if self.cheap => TrackMode::Region,
            TrackMode::Auto => TrackMode::RegionKp,
            m => m,
        }
    }

    /// Records a frame's time.
    pub fn frame_done(&mut self, ms: f64) {
        let e = self.ema_ms.map_or(ms, |e| 0.9 * e + 0.1 * ms);
        self.ema_ms = Some(e);
        if self.cheap && e < 0.85 * self.budget_ms {
            self.cheap = false;
        } else if !self.cheap && e > self.budget_ms {
            self.cheap = true;
        }
    }
}

/// `h` (tracking-resolution pixels, `f` frame px per tracking px) in frame pixels: S h S⁻¹.
pub fn to_frame(h: &Homography, f: f64) -> Homography {
    let m = h.h;
    Homography { h: [m[0], m[1], m[2] * f, m[3], m[4], m[5] * f, m[6] / f, m[7] / f, m[8]] }
}

/// Whether a lock's accumulated motion since the segmenter last saw the logo is still a
/// plausible view of the same logo: every anchor vertex in front of the camera with mild
/// perspective (w within 0.5-2), its area within a factor of 2 and its stretch (ratio of the
/// linear part's singular values) at most 2. Beyond that the flow has drifted or blown up.
pub fn plausible_acc(acc: &Homography, anchor: &MaskJob) -> bool {
    use brandmask_core::geom::signed_area;
    let m = acc.h;
    // Linear part's singular values (2x2 [[a b] [c d]]).
    let (a, b, c, d) = (m[0], m[1], m[3], m[4]);
    let s1 = a * a + b * b + c * c + d * d;
    let det = a * d - b * c;
    let disc = (s1 * s1 - 4.0 * det * det).max(0.0).sqrt();
    let (big, small) = (((s1 + disc) / 2.0).sqrt(), ((s1 - disc) / 2.0).max(0.0).sqrt());
    if !(det > 0.0) || big > 2.0 * small {
        return false;
    }
    job_polys(anchor).iter().all(|poly| {
        let a0 = signed_area(poly);
        let moved: Vec<Pt> = poly.iter().map(|p| acc.map(p)).collect();
        let a1 = signed_area(&moved);
        poly.iter().all(|p| (0.5..=2.0).contains(&acc.w_at(p)))
            && moved.iter().all(|p| p.x.is_finite() && p.y.is_finite())
            && (a0.abs() < 1.0 || (a1 / a0 >= 0.5 && a1 / a0 <= 2.0))
    })
}

/// The polygons of a mask job (frame px).
pub fn job_polys(job: &MaskJob) -> Vec<Vec<Pt>> {
    job.polys.iter().map(|p| p.pts.iter().map(|q| pt(q[0] as f64, q[1] as f64)).collect()).collect()
}

/// `anchor` moved by `h` (frame px): polygons and rects mapped, the ROI the moved polygons'
/// bounds (grown by the margin, cut to the frame), the exclude mask resampled (nearest) through
/// h⁻¹ (pixels that map outside the anchor's ROI are excluded). None when nothing is left
/// inside the frame or `h` is degenerate.
pub fn warp_job(anchor: &MaskJob, h: &Homography, w: u32, hgt: u32) -> Option<MaskJob> {
    let inv = h.inverse()?;
    let polys: Vec<MaskPoly> = anchor
        .polys
        .iter()
        .map(|p| MaskPoly {
            pts: p.pts.iter().map(|q| {
                let m = h.map(&pt(q[0] as f64, q[1] as f64));
                [m.x as f32, m.y as f32]
            }).collect(),
            margin: p.margin,
        })
        .collect();
    let rects: Vec<[f32; 4]> = anchor
        .rects
        .iter()
        .map(|r| {
            let c = [pt(r[0] as f64, r[1] as f64), pt(r[2] as f64, r[1] as f64), pt(r[0] as f64, r[3] as f64), pt(r[2] as f64, r[3] as f64)].map(|p| h.map(&p));
            let xs = c.map(|p| p.x);
            let ys = c.map(|p| p.y);
            let mn = |v: [f64; 4]| v.into_iter().fold(f64::INFINITY, f64::min) as f32;
            let mx = |v: [f64; 4]| v.into_iter().fold(f64::NEG_INFINITY, f64::max) as f32;
            [mn(xs), mn(ys), mx(xs), mx(ys)]
        })
        .collect();
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let mut margin = 0.0f64;
    for p in &polys {
        margin = margin.max(p.margin as f64);
        for q in &p.pts {
            if !q[0].is_finite() || !q[1].is_finite() {
                return None;
            }
            b = [b[0].min(q[0] as f64), b[1].min(q[1] as f64), b[2].max(q[0] as f64), b[3].max(q[1] as f64)];
        }
    }
    for r in &rects {
        b = [b[0].min(r[0] as f64), b[1].min(r[1] as f64), b[2].max(r[2] as f64), b[3].max(r[3] as f64)];
    }
    if !(b[0] <= b[2] && b[1] <= b[3]) {
        return None;
    }
    let pad = margin.ceil() + 2.0;
    let x0 = (b[0] - pad).floor().max(0.0) as u32;
    let y0 = (b[1] - pad).floor().max(0.0) as u32;
    let x1 = (b[2] + pad).ceil().min(w as f64).max(0.0) as u32;
    let y1 = (b[3] + pad).ceil().min(hgt as f64).max(0.0) as u32;
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (rw, rh) = (x1 - x0, y1 - y0);
    let exclude = anchor.exclude.as_ref().map(|e| {
        let [ax, ay, aw, ah] = anchor.roi;
        let mut out = vec![255u8; (rw * rh) as usize];
        for y in 0..rh {
            for x in 0..rw {
                // Pixel centre back to the anchor frame.
                let s = inv.map(&pt((x0 + x) as f64 + 0.5, (y0 + y) as f64 + 0.5));
                let (sx, sy) = ((s.x - 0.5).round() - ax as f64, (s.y - 0.5).round() - ay as f64);
                if sx >= 0.0 && sy >= 0.0 && sx < aw as f64 && sy < ah as f64 {
                    out[(y * rw + x) as usize] = e[(sy as u32 * aw + sx as u32) as usize];
                }
            }
        }
        out
    });
    Some(MaskJob { roi: [x0, y0, rw, rh], polys, rects, exclude, alpha_box: [x0, y0, x1 - 1, y1 - 1], fill: anchor.fill, seed: anchor.seed })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn job() -> MaskJob {
        MaskJob {
            roi: [10, 10, 20, 10],
            polys: vec![MaskPoly { pts: vec![[14.0, 14.0], [26.0, 14.0], [26.0, 16.0], [14.0, 16.0]], margin: 1.0 }],
            rects: Vec::new(),
            exclude: Some((0..200).map(|i| if i % 20 < 10 { 0 } else { 255 }).collect()),
            alpha_box: [10, 10, 29, 19],
            fill: None,
            seed: 3,
        }
    }

    #[test]
    fn identity_and_translation_keep_the_exclude_mask() {
        let j = job();
        let t = Homography { h: [1.0, 0.0, 5.0, 0.0, 1.0, -3.0, 0.0, 0.0, 1.0] };
        let m = warp_job(&j, &t, 200, 200).unwrap();
        assert_eq!(m.polys[0].pts[0], [19.0, 11.0]);
        // The polygon box grown by margin + 2 = 3: x 16..34, y 8..16.
        assert_eq!(m.roi, [16, 8, 18, 8]);
        let ex = m.exclude.unwrap();
        // Frame pixel (22, 10) came from anchor (17, 13): anchor column 7 -> kept (0).
        assert_eq!(ex[((10 - 8) * 18 + (22 - 16)) as usize], 0);
        // Frame pixel (30, 10) came from anchor (25, 13): column 15 -> excluded.
        assert_eq!(ex[((10 - 8) * 18 + (30 - 16)) as usize], 255);
    }

    #[test]
    fn jobs_leaving_the_frame_are_dropped_and_scaling_maps_through() {
        let j = job();
        let far = Homography { h: [1.0, 0.0, -100.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] };
        assert!(warp_job(&j, &far, 200, 200).is_none());
        // to_frame: a 2 px shift at quarter resolution is 8 px at full.
        let h = to_frame(&Homography { h: [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] }, 4.0);
        let p = h.map(&pt(100.0, 50.0));
        assert!((p.x - 108.0).abs() < 1e-9 && (p.y - 50.0).abs() < 1e-9);
        // and a scale about the origin stays one.
        let s = to_frame(&Homography { h: [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0] }, 4.0);
        let q = s.map(&pt(10.0, 10.0));
        assert!((q.x - 20.0).abs() < 1e-9);
    }

    #[test]
    fn runaway_motion_is_implausible() {
        let j = job();
        let id = Homography::identity();
        assert!(plausible_acc(&id, &j));
        let shift = Homography { h: [1.0, 0.0, 300.0, 0.0, 1.0, -40.0, 0.0, 0.0, 1.0] };
        assert!(plausible_acc(&shift, &j), "pure motion is fine");
        let grow = Homography { h: [1.6, 0.0, 0.0, 0.0, 1.6, 0.0, 0.0, 0.0, 1.0] };
        assert!(!plausible_acc(&grow, &j), "area x2.56");
        let shear = Homography { h: [1.0, 1.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] };
        assert!(!plausible_acc(&shear, &j), "stretch over 2");
        let flip = Homography { h: [-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] };
        assert!(!plausible_acc(&flip, &j), "mirrored");
        let rot = Homography { h: [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0] };
        assert!(plausible_acc(&rot, &j), "rotation is fine");
    }

    #[test]
    fn auto_mode_drops_to_region_over_budget_with_hysteresis() {
        let mut s = ModeSwitch::new(TrackMode::Auto, 20.0);
        assert_eq!(s.current(), TrackMode::RegionKp);
        for _ in 0..30 {
            s.frame_done(30.0);
        }
        assert_eq!(s.current(), TrackMode::Region);
        for _ in 0..3 {
            s.frame_done(18.0);
        }
        assert_eq!(s.current(), TrackMode::Region, "18 ms is under budget but over 85% of it");
        for _ in 0..40 {
            s.frame_done(10.0);
        }
        assert_eq!(s.current(), TrackMode::RegionKp);
        assert_eq!(ModeSwitch::new(TrackMode::Region, 1.0).current(), TrackMode::Region);
    }
}

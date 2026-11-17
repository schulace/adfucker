//! Track management: KLT-propagate inlier points, refit geometry each frame, re-verify
//! against detections on keyframes, N-of-M appear/disappear hysteresis, smoothing.

use std::collections::VecDeque;

use image::GrayImage;

use brandmask_core::geom::{BBox, Pt};
use brandmask_core::ids::VariantId;
use brandmask_core::warp::{grid_points, Geometry, Warp};
use brandmask_detect::fit::{fit_geometry, FitConfig, TemplateInfo};
use brandmask_detect::Detection;

use crate::klt::PointTracker;
use crate::smooth::{GeometrySmoother, OneEuroConfig};

#[derive(Clone, Debug)]
pub struct TrackConfig {
    pub appear_n: usize,
    pub appear_m: usize,
    /// Detections with at least this many inliers confirm a track immediately.
    pub strong_inliers: usize,
    pub disappear_n: usize,
    pub disappear_m: usize,
    pub min_points: usize,
    pub refit: FitConfig,
    pub assoc_iou: f64,
    /// Keyframes in a row a track may go unconfirmed by detection while KLT still holds.
    pub max_unverified_keyframes: usize,
    pub smoothing: OneEuroConfig,
    pub fps: f64,
}

impl Default for TrackConfig {
    fn default() -> Self {
        let mut refit = FitConfig { min_inliers: 6, min_coverage: 0.0, try_cylinder: false, try_tps: false, ..Default::default() };
        refit.ransac.thresh = 3.0;
        TrackConfig {
            appear_n: 2,
            appear_m: 3,
            strong_inliers: 25,
            disappear_n: 3,
            disappear_m: 5,
            min_points: 6,
            refit,
            assoc_iou: 0.3,
            max_unverified_keyframes: 3,
            smoothing: OneEuroConfig::default(),
            fps: 30.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackState {
    Tentative,
    Confirmed,
}

pub struct Track {
    pub id: u64,
    pub variant: usize,
    pub vid: VariantId,
    pub geometry: Geometry,
    pub tpl_pts: Vec<Pt>,
    pub frm_pts: Vec<Pt>,
    pub state: TrackState,
    pub score: f64,
    history: VecDeque<bool>,
    unverified_keyframes: usize,
    smoother: GeometrySmoother,
    last_source: &'static str,
}

impl Track {
    fn hits(&self, m: usize) -> usize {
        self.history.iter().rev().take(m).filter(|h| **h).count()
    }
    fn misses(&self, m: usize) -> usize {
        self.history.iter().rev().take(m).filter(|h| !**h).count()
    }
}

#[derive(Clone, Debug)]
pub struct TrackOutput {
    pub id: u64,
    pub variant: usize,
    pub vid: VariantId,
    /// Smoothed geometry (use for masking).
    pub geometry: Geometry,
    /// This frame's raw fit.
    pub raw: Geometry,
    pub lag_px: f64,
    pub score: f64,
    pub inliers: usize,
    /// Frame positions of the current inlier points (occlusion "logo" seeds).
    pub frame_points: Vec<Pt>,
    pub source: &'static str,
}

pub struct TrackManager {
    pub cfg: TrackConfig,
    pub tracks: Vec<Track>,
    next_id: u64,
    tracker: Box<dyn PointTracker>,
}

fn seed_points(d: &Detection, info: &TemplateInfo) -> (Vec<Pt>, Vec<Pt>) {
    if !d.inliers.is_empty() {
        return d.inliers.iter().cloned().unzip();
    }
    // Shape detections have no keypoints: seed a grid inside the template.
    let t = grid_points(info.w, info.h, 8);
    let f = t.iter().map(|p| d.geometry.map(p)).collect();
    (t, f)
}

fn frame_bbox(g: &Geometry, info: &TemplateInfo) -> Option<BBox> {
    BBox::of(&g.warp_polygon(&info.hull, 4.0))
}

impl TrackManager {
    pub fn new(cfg: TrackConfig, tracker: Box<dyn PointTracker>) -> Self {
        TrackManager { cfg, tracks: Vec::new(), next_id: 1, tracker }
    }

    fn propagate(&mut self, prev: &GrayImage, cur: &GrayImage, infos: &[TemplateInfo]) -> Vec<bool> {
        let all: Vec<Pt> = self.tracks.iter().flat_map(|t| t.frm_pts.iter().copied()).collect();
        let moved = if all.is_empty() { Vec::new() } else { self.tracker.track(prev, cur, &all) };
        let mut ok = Vec::with_capacity(self.tracks.len());
        let mut k = 0;
        for t in &mut self.tracks {
            let n = t.frm_pts.len();
            let mut tp = Vec::new();
            let mut fp = Vec::new();
            for i in 0..n {
                if let Some(q) = moved[k + i] {
                    tp.push(t.tpl_pts[i]);
                    fp.push(q);
                }
            }
            k += n;
            let mut good = false;
            if tp.len() >= self.cfg.min_points {
                let mut fc = self.cfg.refit.clone();
                fc.try_cylinder = matches!(t.geometry, Geometry::Cylinder(_));
                fc.try_tps = matches!(t.geometry, Geometry::Tps(_));
                if let Some(fit) = fit_geometry(&tp, &fp, &infos[t.variant], &fc) {
                    t.tpl_pts = fit.inliers.iter().map(|&i| tp[i]).collect();
                    t.frm_pts = fit.inliers.iter().map(|&i| fp[i]).collect();
                    t.geometry = fit.geometry;
                    good = true;
                }
            }
            if !good {
                // Keep the last geometry (lean to covering) but drop the points we lost.
                t.tpl_pts = tp;
                t.frm_pts = fp;
            }
            t.last_source = "track";
            ok.push(good);
        }
        ok
    }

    /// Advance one frame. `prev` = previous gray frame (None on the first frame),
    /// `detections` = Some on keyframes.
    pub fn step(&mut self, prev: Option<&GrayImage>, cur: &GrayImage, detections: Option<&[Detection]>, infos: &[TemplateInfo]) -> Vec<TrackOutput> {
        let mut ok = match prev {
            Some(p) => self.propagate(p, cur, infos),
            None => vec![false; self.tracks.len()],
        };
        if let Some(dets) = detections {
            let mut matched = vec![false; self.tracks.len()];
            let mut order: Vec<&Detection> = dets.iter().collect();
            order.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
            for d in order {
                let Some(db) = frame_bbox(&d.geometry, &infos[d.variant]) else { continue };
                let mut best: Option<(usize, f64)> = None;
                for (ti, t) in self.tracks.iter().enumerate() {
                    if matched[ti] || t.vid.brand != d.id.brand {
                        continue;
                    }
                    let Some(tb) = frame_bbox(&t.geometry, &infos[t.variant]) else { continue };
                    let iou = tb.iou(&db);
                    if iou >= self.cfg.assoc_iou && best.map(|b| iou > b.1).unwrap_or(true) {
                        best = Some((ti, iou));
                    }
                }
                let (tp, fp) = seed_points(d, &infos[d.variant]);
                match best {
                    Some((ti, _)) => {
                        let t = &mut self.tracks[ti];
                        matched[ti] = true;
                        ok[ti] = true;
                        t.variant = d.variant;
                        t.vid = d.id.clone();
                        t.geometry = d.geometry.clone();
                        t.tpl_pts = tp;
                        t.frm_pts = fp;
                        t.score = d.score;
                        t.unverified_keyframes = 0;
                        t.last_source = "detect";
                    }
                    None => {
                        let info = &infos[d.variant];
                        let state = if d.inliers.len() >= self.cfg.strong_inliers { TrackState::Confirmed } else { TrackState::Tentative };
                        self.tracks.push(Track {
                            id: self.next_id,
                            variant: d.variant,
                            vid: d.id.clone(),
                            geometry: d.geometry.clone(),
                            tpl_pts: tp,
                            frm_pts: fp,
                            state,
                            score: d.score,
                            history: VecDeque::new(),
                            unverified_keyframes: 0,
                            smoother: GeometrySmoother::new(info.w, info.h, self.cfg.smoothing.clone()),
                            last_source: "detect",
                        });
                        self.next_id += 1;
                        matched.push(true);
                        ok.push(true);
                    }
                }
            }
            for (ti, t) in self.tracks.iter_mut().enumerate() {
                if !matched[ti] {
                    t.unverified_keyframes += 1;
                    if t.unverified_keyframes > self.cfg.max_unverified_keyframes {
                        ok[ti] = false;
                    }
                }
            }
        }
        let dt = 1.0 / self.cfg.fps.max(1.0);
        let cfg = &self.cfg;
        for (t, &good) in self.tracks.iter_mut().zip(&ok) {
            t.history.push_back(good);
            while t.history.len() > cfg.appear_m.max(cfg.disappear_m) {
                t.history.pop_front();
            }
            if t.state == TrackState::Tentative && t.hits(cfg.appear_m) >= cfg.appear_n {
                t.state = TrackState::Confirmed;
            }
        }
        self.tracks.retain(|t| {
            let dead_confirmed = t.state == TrackState::Confirmed && t.misses(cfg.disappear_m) >= cfg.disappear_n;
            let dead_tentative = t.state == TrackState::Tentative && t.misses(cfg.appear_m) > cfg.appear_m - cfg.appear_n;
            !(dead_confirmed || dead_tentative)
        });
        let mut out = Vec::new();
        for t in &mut self.tracks {
            let sm = t.smoother.update(&t.geometry, dt);
            if t.state != TrackState::Confirmed {
                continue;
            }
            out.push(TrackOutput {
                id: t.id,
                variant: t.variant,
                vid: t.vid.clone(),
                geometry: sm.geometry,
                raw: t.geometry.clone(),
                lag_px: sm.lag_px,
                score: t.score,
                inliers: t.frm_pts.len(),
                frame_points: t.frm_pts.clone(),
                source: t.last_source,
            });
        }
        out
    }
}

//! Random but deterministic scene specification: which logos, how they move, what
//! surface they sit on, occluders and lighting. Everything is a pure function of the clip
//! seed and time, so frames can be rendered in parallel and re-rendered identically.

use std::f64::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

use brandmask_core::geom::{pt, Pt};
use brandmask_core::rng::Rng;
use brandmask_core::warp::{grid_points, Cylinder, Geometry, Homography, Tps, Warp};

use crate::SynthConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceKind {
    Flat,
    Cylinder,
    Cloth,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Placement {
    pub cx: f64,
    pub cy: f64,
    /// Longest side of the template in frame px.
    pub size: f64,
    pub angle: f64,
    /// Perspective: per-corner offsets as a fraction of `size`.
    pub persp: [[f64; 2]; 4],
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

impl Placement {
    fn lerp(&self, o: &Placement, t: f64) -> Placement {
        let mut persp = [[0.0; 2]; 4];
        for i in 0..4 {
            for j in 0..2 {
                persp[i][j] = lerp(self.persp[i][j], o.persp[i][j], t);
            }
        }
        Placement { cx: lerp(self.cx, o.cx, t), cy: lerp(self.cy, o.cy, t), size: lerp(self.size, o.size, t), angle: lerp(self.angle, o.angle, t), persp }
    }

    fn homography(&self, tw: f64, th: f64) -> Option<Homography> {
        let s = self.size / tw.max(th);
        let (sn, cs) = self.angle.sin_cos();
        let src = [pt(0.0, 0.0), pt(tw, 0.0), pt(tw, th), pt(0.0, th)];
        let dst: Vec<Pt> = src
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let (x, y) = ((p.x - tw / 2.0) * s, (p.y - th / 2.0) * s);
                pt(self.cx + cs * x - sn * y + self.persp[i][0] * self.size, self.cy + sn * x + cs * y + self.persp[i][1] * self.size)
            })
            .collect();
        Homography::fit_dlt(&src, &dst)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OccluderShape {
    Ellipse,
    Rect,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OccluderSpec {
    pub shape: OccluderShape,
    /// Size relative to the logo size.
    pub w: f64,
    pub h: f64,
    pub colour: [u8; 3],
    /// Path of the occluder centre, relative to the logo centre in units of logo size.
    pub from: [f64; 2],
    pub to: [f64; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstanceSpec {
    pub template: usize,
    pub in_library: bool,
    pub kind: SurfaceKind,
    pub start: Placement,
    pub end: Placement,
    pub cyl_radius_frac: f64,
    pub cyl_spin: f64,
    /// Cloth: per-control-point (phase, amp_x, amp_y) in units of logo size.
    pub cloth: Vec<[f64; 3]>,
    pub occluder: Option<OccluderSpec>,
    pub gain: [f64; 3],
    pub bias: [f64; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClipSpec {
    pub clip: usize,
    pub seed: u64,
    pub instances: Vec<InstanceSpec>,
    pub motion_blur: Option<[f64; 2]>,
    pub colour_gain: [f64; 3],
    pub h264_crf: Option<u32>,
}

fn placement(rng: &mut Rng, cfg: &SynthConfig, size: f64) -> Placement {
    let (w, h) = (cfg.width as f64, cfg.height as f64);
    let margin = size * 0.3;
    let tilt = rng.range(0.0, 0.25);
    let mut persp = [[0.0; 2]; 4];
    for c in persp.iter_mut() {
        c[0] = rng.normal() * 0.03;
        c[1] = rng.normal() * 0.03;
    }
    // Keystone: shrink one side (viewing angle).
    if rng.chance(0.5) {
        persp[1][1] += tilt * 0.5;
        persp[2][1] -= tilt * 0.5;
    } else {
        persp[0][0] += tilt * 0.3;
        persp[1][0] -= tilt * 0.3;
    }
    Placement {
        cx: rng.range(margin.min(w / 2.0), (w - margin).max(w / 2.0)),
        cy: rng.range(margin.min(h / 2.0), (h - margin).max(h / 2.0)),
        size,
        angle: rng.normal() * 0.15,
        persp,
    }
}

pub fn make_clip_spec(cfg: &SynthConfig, clip: usize, n_library: usize, n_distractors: usize, ffmpeg: bool) -> ClipSpec {
    let mut rng = Rng::derive(cfg.seed, clip as u64);
    let mut instances = Vec::new();
    let n_logos = if n_library == 0 { 0 } else { rng.range_usize(cfg.logos_min, cfg.logos_max) };
    let n_dist = if n_distractors == 0 { 0 } else { rng.range_usize(0, cfg.distractors_max) };
    for k in 0..(n_logos + n_dist) {
        let in_library = k < n_logos;
        let template = if in_library { rng.below(n_library) } else { rng.below(n_distractors) };
        let max_size = cfg.max_frac * cfg.height as f64;
        let size = rng.log_uniform(cfg.min_px.max(4.0), max_size.max(cfg.min_px + 1.0));
        let start = placement(&mut rng, cfg, size);
        let mut end = start.clone();
        end.cx += rng.normal() * cfg.width as f64 * 0.08;
        end.cy += rng.normal() * cfg.height as f64 * 0.05;
        end.size *= rng.range(0.8, 1.25);
        end.angle += rng.normal() * 0.1;
        for c in end.persp.iter_mut() {
            c[0] += rng.normal() * 0.02;
            c[1] += rng.normal() * 0.02;
        }
        let r = rng.f64();
        let kind = if r < cfg.p_flat { SurfaceKind::Flat } else if r < cfg.p_flat + (1.0 - cfg.p_flat) / 2.0 { SurfaceKind::Cylinder } else { SurfaceKind::Cloth };
        let cloth = (0..16).map(|_| [rng.range(0.0, TAU), rng.normal() * 0.025, rng.normal() * 0.025]).collect();
        let occluder = rng.chance(cfg.p_occluder).then(|| {
            let side = if rng.chance(0.5) { -1.0 } else { 1.0 };
            OccluderSpec {
                shape: if rng.chance(0.5) { OccluderShape::Ellipse } else { OccluderShape::Rect },
                w: rng.range(0.15, 0.5),
                h: rng.range(0.3, 1.2),
                colour: [rng.below(256) as u8, rng.below(256) as u8, rng.below(256) as u8],
                from: [side * rng.range(0.5, 0.9), rng.range(-0.2, 0.2)],
                to: [-side * rng.range(0.0, 0.9), rng.range(-0.2, 0.2)],
            }
        });
        let (gain, bias) = if rng.chance(cfg.p_light) {
            let g = rng.range(0.6, 1.2);
            ([g * rng.range(0.9, 1.1), g * rng.range(0.9, 1.1), g * rng.range(0.9, 1.1)], [rng.range(-20.0, 20.0), rng.range(-20.0, 20.0), rng.range(-20.0, 20.0)])
        } else {
            ([1.0; 3], [0.0; 3])
        };
        instances.push(InstanceSpec { template, in_library, kind, start, end, cyl_radius_frac: rng.range(0.35, 0.9), cyl_spin: rng.normal() * 0.3, cloth, occluder, gain, bias });
    }
    let motion_blur = rng.chance(cfg.p_motion_blur).then(|| {
        let a = rng.range(0.0, TAU);
        let len = rng.range(3.0, 14.0);
        [len * a.cos(), len * a.sin()]
    });
    let colour_gain = [rng.range(0.92, 1.08), rng.range(0.92, 1.08), rng.range(0.92, 1.08)];
    let h264_crf = (ffmpeg && rng.chance(cfg.p_h264)).then(|| rng.range_usize(cfg.crf_min as usize, cfg.crf_max as usize) as u32);
    ClipSpec { clip, seed: cfg.seed, instances, motion_blur, colour_gain, h264_crf }
}

/// Geometry of an instance at normalised time t in [0, 1].
pub fn geometry_at(inst: &InstanceSpec, t: f64, tw: f64, th: f64) -> Option<Geometry> {
    let e = 0.5 - 0.5 * (PI * t).cos();
    let p = inst.start.lerp(&inst.end, e);
    let base = p.homography(tw, th)?;
    Some(match inst.kind {
        SurfaceKind::Flat => Geometry::Homography(base),
        SurfaceKind::Cylinder => {
            let radius = tw * inst.cyl_radius_frac;
            let axis_u = tw / 2.0 + inst.cyl_spin * e * radius * 0.5;
            Geometry::Cylinder(Cylinder { axis_u, v_center: th / 2.0, radius, focal: 0.0, post: base })
        }
        SurfaceKind::Cloth => {
            let ctrl = grid_points(tw, th, 4);
            let dst: Vec<Pt> = ctrl
                .iter()
                .zip(&inst.cloth)
                .map(|(c, w)| {
                    let q = base.map(c);
                    let ph = w[0] + TAU * t * 1.5;
                    pt(q.x + w[1] * p.size * ph.sin(), q.y + w[2] * p.size * ph.cos())
                })
                .collect();
            Geometry::Tps(Tps::fit(&ctrl, &dst, 0.0)?)
        }
    })
}

/// Occluder centre and half-size (frame px) at time t.
pub fn occluder_at(inst: &InstanceSpec, t: f64, logo_centre: Pt) -> Option<(Pt, f64, f64)> {
    let o = inst.occluder.as_ref()?;
    let e = 0.5 - 0.5 * (PI * t).cos();
    let size = lerp(inst.start.size, inst.end.size, e);
    let c = pt(logo_centre.x + lerp(o.from[0], o.to[0], t) * size, logo_centre.y + lerp(o.from[1], o.to[1], t) * size);
    Some((c, 0.5 * o.w * size, 0.5 * o.h * size))
}

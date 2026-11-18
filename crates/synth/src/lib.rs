//! `brandmask synth`: deterministic, seeded composited video with exact ground truth.
//!
//! Per clip (`<out>/clip_NNNN/`):
//! - `frames/NNNNNN.png`   composited (and optionally H.264 round-tripped) frames; with a
//!                         movie background (`--movies`) instead:
//! - `overlay/NNNNNN.png`  logos + occluders, premultiplied RGBA (alpha 0 = background);
//!                         [`compose_clip`] streams the movie frames and finishes the frames
//! - `gt_sil/NNNNNN.png`   raw visible silhouette of library logos (255)
//! - `gt_rule/NNNNNN.png`  the mask the Step 3 rules should produce (feathered alpha)
//! - `gt_inst/NNNNNN.png`  instance index (1-based) on visible silhouette pixels
//! - `gt_dist/NNNNNN.png`  visible silhouette of distractor logos (procedural, not in the
//!                         library; 255): unknown branding, positives for the stage-1 segmenter
//! - `labels.jsonl`        one line per frame: instances with brand/variant/geometry/etc.
//! - `clip.json`           the clip spec; `DONE` marks a finished clip (resume skips it)

pub mod background;
pub mod movie;
pub mod proc_logo;
pub mod scene;

use std::array;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::Instant;

use anyhow::{anyhow, ensure, Context, Result};
use image::{GrayImage, Luma, Rgba, RgbImage, RgbaImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use brandmask_core::geom::{pt, Pt};
use brandmask_core::ids::VariantId;
use brandmask_core::raster::{count_on, erode, mask_bbox};
use brandmask_core::render::{render_warped, TemplatePyramid, WarpedLayer};
use brandmask_core::template::HullOverride;
use brandmask_core::timing::{format_breakdown, StageTimer};
use brandmask_core::video::{ffmpeg_available, frame_name, h264_roundtrip_preset};
use brandmask_core::warp::{Geometry, Warp};
use brandmask_gpu::{GpuContext, GpuMasker};
use brandmask_mask::{region_geometry, template_hulls, HullConfig, RegionConfig, TemplateHull};

use crate::background::Background;
use crate::movie::{fetch_frames, MovieBackground};
use crate::scene::{geometry_at, make_clip_spec, occluder_at, ClipSpec, OccluderShape, SurfaceKind};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SynthConfig {
    pub seed: u64,
    pub clips: usize,
    pub frames: usize,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub logos_min: usize,
    pub logos_max: usize,
    pub distractors_max: usize,
    /// Logo size (longest template side, px) is log-uniform in [min_px, max_frac * height].
    pub min_px: f64,
    pub max_frac: f64,
    pub p_flat: f64,
    pub p_occluder: f64,
    pub p_motion_blur: f64,
    pub p_light: f64,
    pub p_h264: f64,
    pub crf_min: u32,
    pub crf_max: u32,
    /// Warped coverage >= this counts as a silhouette pixel in gt_sil.
    pub sil_alpha: f32,
}

impl Default for SynthConfig {
    fn default() -> Self {
        SynthConfig {
            seed: 1,
            clips: 50,
            frames: 60,
            width: 2560,
            height: 1440,
            fps: 30.0,
            logos_min: 1,
            logos_max: 3,
            distractors_max: 2,
            min_px: 20.0,
            max_frac: 0.5,
            p_flat: 0.6,
            p_occluder: 0.35,
            p_motion_blur: 0.3,
            p_light: 0.5,
            p_h264: 0.5,
            crf_min: 20,
            crf_max: 32,
            sil_alpha: 0.2,
        }
    }
}

pub struct SynthTemplate {
    pub id: VariantId,
    pub pyramid: TemplatePyramid,
    pub silhouette: GrayImage,
    pub hulls: Vec<TemplateHull>,
}

impl SynthTemplate {
    pub fn new(id: VariantId, rgba: RgbaImage, silhouette: GrayImage, hull: Option<&HullOverride>) -> Self {
        let hulls = template_hulls(&silhouette, &HullConfig::default(), hull);
        SynthTemplate { id, pyramid: TemplatePyramid::new(&rgba), silhouette, hulls }
    }
    fn w(&self) -> f64 {
        self.pyramid.width() as f64
    }
    fn h(&self) -> f64 {
        self.pyramid.height() as f64
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct InstanceLabel {
    /// 1-based spec instance index (stable across frames), matches gt_inst pixel values.
    pub inst: u8,
    pub brand: String,
    pub variant: String,
    pub surface: SurfaceKind,
    pub geometry: Geometry,
    /// Template size (for eval to compute flicker motion compensation).
    pub template_wh: [f64; 2],
    /// Bbox of the full (unoccluded) warped silhouette [x0,y0,x1,y1].
    pub bbox: [f64; 4],
    /// sqrt(bbox w x h) of the full warped silhouette, px.
    pub size_px: f64,
    pub visible_px: usize,
    pub occluded_frac: f64,
    /// Whether the rule GT for this instance was indented.
    pub indented: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FrameLabels {
    pub frame: usize,
    pub instances: Vec<InstanceLabel>,
    /// Distractors (not in the library): bboxes only, for false-positive analysis.
    pub distractors: Vec<[f64; 4]>,
}

fn occluder_mask(shape: OccluderShape, c: Pt, hw: f64, hh: f64, w: u32, h: u32) -> GrayImage {
    let mut m = GrayImage::new(w, h);
    let x0 = (c.x - hw).floor().max(0.0) as u32;
    let y0 = (c.y - hh).floor().max(0.0) as u32;
    let x1 = ((c.x + hw).ceil() as i64).clamp(0, w as i64) as u32;
    let y1 = ((c.y + hh).ceil() as i64).clamp(0, h as i64) as u32;
    for y in y0..y1 {
        for x in x0..x1 {
            let (dx, dy) = ((x as f64 + 0.5 - c.x) / hw, (y as f64 + 0.5 - c.y) / hh);
            let inside = match shape {
                OccluderShape::Ellipse => dx * dx + dy * dy <= 1.0,
                OccluderShape::Rect => dx.abs() <= 1.0 && dy.abs() <= 1.0,
            };
            if inside {
                m.put_pixel(x, y, Luma([255]));
            }
        }
    }
    m
}

fn light(layer: &mut WarpedLayer, gain: [f64; 3], bias: [f64; 3]) {
    for p in &mut layer.rgba {
        let a = p[3] / 255.0;
        for c in 0..3 {
            p[c] = ((p[c] as f64 * gain[c] + bias[c] * a as f64).clamp(0.0, 255.0 * a as f64)) as f32;
        }
    }
}

fn directional_blur(img: &RgbImage, v: [f64; 2]) -> RgbImage {
    let (w, h) = (img.width() as usize, img.height() as usize);
    let src = img.as_raw();
    let n = ((v[0].abs().max(v[1].abs())).ceil() as usize).max(1) + 1;
    // Tap offsets along the motion vector, centred on the pixel.
    let taps: Vec<(f32, f32)> = (0..n).map(|k| {
        let t = k as f32 / (n - 1) as f32 - 0.5;
        (t * v[0] as f32, t * v[1] as f32)
    }).collect();
    let inv = 1.0 / n as f32;
    let (wm, hm) = ((w - 1) as f32, (h - 1) as f32);
    let mut out = RgbImage::new(img.width(), img.height());
    out.as_mut().par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = [0f32; 3];
            for &(dx, dy) in &taps {
                // Bilinear sample of all three channels at once (clamped to the frame).
                let xf = (x as f32 + dx).clamp(0.0, wm);
                let yf = (y as f32 + dy).clamp(0.0, hm);
                let (x0, y0) = (xf as usize, yf as usize);
                let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
                let (fx, fy) = (xf - x0 as f32, yf - y0 as f32);
                let (i00, i01, i10, i11) = ((y0 * w + x0) * 3, (y0 * w + x1) * 3, (y1 * w + x0) * 3, (y1 * w + x1) * 3);
                for c in 0..3 {
                    let a = src[i00 + c] as f32 * (1.0 - fx) + src[i01 + c] as f32 * fx;
                    let b = src[i10 + c] as f32 * (1.0 - fx) + src[i11 + c] as f32 * fx;
                    acc[c] += a * (1.0 - fy) + b * fy;
                }
            }
            for c in 0..3 {
                row[x * 3 + c] = (acc[c] * inv).round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    out
}

struct RenderedFrame {
    /// Logos and occluders, premultiplied RGBA.
    overlay: RgbaImage,
    sil: GrayImage,
    rule: GrayImage,
    inst: GrayImage,
    dist: GrayImage,
    labels: FrameLabels,
}

/// Per-stage synthesis time (summed over frames rendered in parallel, so stage totals are
/// thread time); printed by [`run_synth`].
pub fn synth_timer() -> &'static StageTimer {
    static T: OnceLock<StageTimer> = OnceLock::new();
    T.get_or_init(StageTimer::default)
}

/// `src` (premultiplied, alpha 0..255) over the premultiplied `dst`, rounded to u8 per layer.
fn over_premul(layer: &WarpedLayer, dst: &mut RgbaImage) {
    for ly in 0..layer.h {
        for lx in 0..layer.w {
            let s = layer.rgba[(ly * layer.w + lx) as usize];
            if s[3] <= 0.0 {
                continue;
            }
            let (x, y) = (layer.x0 + lx as i64, layer.y0 + ly as i64);
            if x < 0 || y < 0 || x >= dst.width() as i64 || y >= dst.height() as i64 {
                continue;
            }
            let a = s[3] / 255.0;
            let d = dst.get_pixel_mut(x as u32, y as u32);
            for c in 0..4 {
                d[c] = (s[c] + d[c] as f32 * (1.0 - a)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// The finished frame: `overlay` over `bg`, then the clip's motion blur and colour cast
/// (H.264 artefacts are applied per clip, [`h264_frames`]).
pub fn finish_frame(mut frame: RgbImage, overlay: &RgbaImage, spec: &ClipSpec) -> RgbImage {
    let tm = synth_timer();
    frame.as_mut().par_chunks_mut(3).zip(overlay.as_raw().par_chunks(4)).for_each(|(d, o)| {
        if o[3] == 0 {
            return;
        }
        let k = 1.0 - o[3] as f32 / 255.0;
        for c in 0..3 {
            d[c] = (o[c] as f32 + d[c] as f32 * k).round().clamp(0.0, 255.0) as u8;
        }
    });
    let t_post = Instant::now();
    if let Some(v) = spec.motion_blur {
        frame = tm.time("synth.motion_blur", || directional_blur(&frame, v));
    }
    let lut: [[u8; 256]; 3] = array::from_fn(|c| array::from_fn(|v| (v as f64 * spec.colour_gain[c]).round().clamp(0.0, 255.0) as u8));
    frame.as_mut().par_chunks_mut(3).for_each(|p| {
        for c in 0..3 {
            p[c] = lut[c][p[c] as usize];
        }
    });
    tm.add("synth.post", t_post.elapsed().as_secs_f64() * 1000.0);
    frame
}

/// The clip's H.264 round trip (if its spec has one); temporary files under `tmp`.
fn h264_frames(frames: Vec<RgbImage>, spec: &ClipSpec, fps: f64, tmp: &Path) -> Result<Vec<RgbImage>> {
    match spec.h264_crf {
        Some(crf) => synth_timer().time("synth.h264_roundtrip", || h264_roundtrip_preset(&frames, fps, crf, "veryfast", tmp)),
        None => Ok(frames),
    }
}

fn render_frame(cfg: &SynthConfig, spec: &ClipSpec, idx: usize, lib: &[SynthTemplate], dist: &[SynthTemplate], masker: &GpuMasker) -> Result<RenderedFrame> {
    let (w, h) = (cfg.width, cfg.height);
    let t = if cfg.frames > 1 { idx as f64 / (cfg.frames - 1) as f64 } else { 0.0 };
    let tm = synth_timer();
    let mut overlay = RgbaImage::new(w, h);
    let t_logos = Instant::now();
    struct Placed<'a> {
        k: usize,
        tpl: &'a SynthTemplate,
        geom: Geometry,
        layer: Option<WarpedLayer>,
        in_library: bool,
    }
    let mut placed: Vec<Placed> = Vec::new();
    for (k, inst) in spec.instances.iter().enumerate() {
        let tpl = if inst.in_library { &lib[inst.template] } else { &dist[inst.template] };
        let Some(geom) = geometry_at(inst, t, tpl.w(), tpl.h()) else { continue };
        let mut layer = render_warped(&tpl.pyramid, &geom, w, h, 3.0);
        if let Some(l) = layer.as_mut() {
            light(l, inst.gain, inst.bias);
            over_premul(l, &mut overlay);
        }
        placed.push(Placed { k, tpl, geom, layer, in_library: inst.in_library });
    }
    tm.add("synth.logos", t_logos.elapsed().as_secs_f64() * 1000.0);
    let t_occ = Instant::now();
    // Occluders go on top of every logo.
    let mut occ_all = GrayImage::new(w, h);
    for p in &placed {
        let inst = &spec.instances[p.k];
        let c = p.geom.map(&pt(p.tpl.w() / 2.0, p.tpl.h() / 2.0));
        if let (Some((oc, hw, hh)), Some(o)) = (occluder_at(inst, t, c), inst.occluder.as_ref()) {
            let m = occluder_mask(o.shape, oc, hw.max(1.0), hh.max(1.0), w, h);
            for (x, y, v) in m.enumerate_pixels() {
                if v[0] > 0 {
                    // Mild shading so occluders are not perfectly flat.
                    let s = 0.85 + 0.15 * ((x as f64 * 0.05).sin() * (y as f64 * 0.05).cos()) as f32;
                    overlay.put_pixel(x, y, Rgba([(o.colour[0] as f32 * s) as u8, (o.colour[1] as f32 * s) as u8, (o.colour[2] as f32 * s) as u8, 255]));
                    occ_all.put_pixel(x, y, Luma([255]));
                }
            }
        }
    }
    tm.add("synth.occluders", t_occ.elapsed().as_secs_f64() * 1000.0);
    let t_gt = Instant::now();
    let mut sil = GrayImage::new(w, h);
    let mut inst_img = GrayImage::new(w, h);
    let mut dist_img = GrayImage::new(w, h);
    let mut labels = FrameLabels { frame: idx, instances: Vec::new(), distractors: Vec::new() };
    let region_cfg = RegionConfig::default();
    let mut rule_jobs = Vec::new();
    for (pi, p) in placed.iter().enumerate() {
        let Some(layer) = &p.layer else { continue };
        let full = layer.alpha_mask(cfg.sil_alpha);
        let Some((bx0, by0, bx1, by1)) = mask_bbox(&full.alpha, 128) else { continue };
        let bbox = [(full.x0 + bx0 as i64) as f64, (full.y0 + by0 as i64) as f64, (full.x0 + bx1 as i64 + 1) as f64, (full.y0 + by1 as i64 + 1) as f64];
        // Visible = covered by this logo, not by an occluder, not by a later logo.
        let mut full_px = 0usize;
        let mut vis_px = 0usize;
        let inst_id = (p.k + 1).min(255) as u8;
        for (lx, ly, v) in full.alpha.enumerate_pixels() {
            if v[0] < 128 {
                continue;
            }
            let (x, y) = (full.x0 + lx as i64, full.y0 + ly as i64);
            full_px += 1;
            let covered_later = placed[pi + 1..].iter().any(|q| q.layer.as_ref().map(|l| l.alpha_at(x, y) >= 128.0).unwrap_or(false));
            if occ_all.get_pixel(x as u32, y as u32)[0] > 0 || covered_later {
                continue;
            }
            vis_px += 1;
            if p.in_library {
                sil.put_pixel(x as u32, y as u32, Luma([255]));
                inst_img.put_pixel(x as u32, y as u32, Luma([inst_id]));
            } else {
                dist_img.put_pixel(x as u32, y as u32, Luma([255]));
            }
        }
        if !p.in_library {
            labels.distractors.push(bbox);
            continue;
        }
        if vis_px == 0 {
            continue;
        }
        // Rule GT: Step 3 region from the true geometry; indent with the exact occluder when
        // it covers > 10% of the hull.
        let mut indented = false;
        if let Some(geom) = region_geometry(&p.tpl.hulls, &p.geom, w, h, &region_cfg) {
            let (rx, ry, rw, rh) = geom.roi;
            let occ_roi = GrayImage::from_fn(rw, rh, |x, y| *occ_all.get_pixel(rx + x, ry + y));
            let core = geom.core();
            let core_area = count_on(&core, 128).max(1);
            let inside = occ_roi.as_raw().iter().zip(core.as_raw()).filter(|(o, c)| **o >= 128 && **c >= 128).count();
            let mut exclude = None;
            if inside as f64 / core_area as f64 > 0.10 {
                let shrunk = erode(&occ_roi, geom.margin_px);
                if count_on(&shrunk, 128) > 0 {
                    exclude = Some(shrunk);
                    indented = true;
                }
            }
            rule_jobs.push(geom.job(exclude.as_ref(), None, 0));
        }
        let bw = bbox[2] - bbox[0];
        let bh = bbox[3] - bbox[1];
        labels.instances.push(InstanceLabel {
            inst: inst_id,
            brand: p.tpl.id.brand.0.clone(),
            variant: p.tpl.id.variant.clone(),
            surface: spec.instances[p.k].kind,
            geometry: p.geom.clone(),
            template_wh: [p.tpl.w(), p.tpl.h()],
            bbox,
            size_px: (bw * bh).sqrt(),
            visible_px: vis_px,
            occluded_frac: 1.0 - vis_px as f64 / full_px.max(1) as f64,
            indented,
        });
    }
    tm.add("synth.gt_masks", t_gt.elapsed().as_secs_f64() * 1000.0);
    let rule = tm.time("synth.rule_gpu", || masker.masks_only(w, h, &rule_jobs))?;
    Ok(RenderedFrame { overlay, sil, rule, inst: inst_img, dist: dist_img, labels })
}

pub fn clip_dir(out: &Path, clip: usize) -> PathBuf {
    out.join(format!("clip_{clip:04}"))
}

/// Where a clip's background comes from.
pub enum ClipBackground {
    /// Rendered now: the finished frames are written (`frames/`).
    Frames(Box<dyn Background>),
    /// Streamed when the clip is used: only the overlay is written (`overlay/`); see
    /// [`compose_clip`].
    Movie(MovieBackground),
}

impl ClipBackground {
    fn name(&self) -> String {
        match self {
            ClipBackground::Frames(b) => b.name(),
            ClipBackground::Movie(m) => format!("movie:{}@{:.3}", m.name, m.start_s),
        }
    }
}

/// clip.json as read back by [`compose_clip`].
#[derive(Deserialize)]
struct ClipJson {
    config: SynthConfig,
    spec: ClipSpec,
    #[serde(default)]
    movie: Option<MovieBackground>,
}

fn tmp_dir(tag: &str) -> PathBuf {
    env::temp_dir().join(format!("bm-{tag}-{}-{:?}", process::id(), thread::current().id()))
}

/// Generate one clip. Frames render in parallel; outputs are written atomically enough
/// for resume: `DONE` is written last.
/// `masker` renders the rule ground truth (the Step 3 regions) on the GPU.
pub fn synth_clip(cfg: &SynthConfig, clip: usize, lib: &[SynthTemplate], dist: &[SynthTemplate], bg: &ClipBackground, out: &Path, masker: &GpuMasker) -> Result<ClipSpec> {
    let dir = clip_dir(out, clip);
    let image_dir = match bg {
        ClipBackground::Frames(_) => "frames",
        ClipBackground::Movie(_) => "overlay",
    };
    for sub in [image_dir, "gt_sil", "gt_rule", "gt_inst", "gt_dist"] {
        fs::create_dir_all(dir.join(sub))?;
    }
    let spec = make_clip_spec(cfg, clip, lib.len(), dist.len(), ffmpeg_available());
    let movie = match bg {
        ClipBackground::Movie(m) => Some(m),
        ClipBackground::Frames(_) => None,
    };
    fs::write(dir.join("clip.json"), serde_json::to_vec_pretty(&serde_json::json!({ "config": cfg, "spec": &spec, "background": bg.name(), "movie": movie }))?)?;
    // Render every frame in memory (in parallel); compression artefacts are applied to the
    // frames in memory (raw frames piped through ffmpeg), so each PNG is written once.
    let t_frames = Instant::now();
    let rendered: Vec<RenderedFrame> = (0..cfg.frames)
        .into_par_iter()
        .map(|i| synth_timer().time("synth.render", || render_frame(cfg, &spec, i, lib, dist, masker)))
        .collect::<Result<_>>()?;
    synth_timer().add("synth.frames_wall", t_frames.elapsed().as_secs_f64() * 1000.0);
    let images: Vec<RgbaOrRgb> = match bg {
        ClipBackground::Frames(b) => {
            let frames: Vec<RgbImage> = rendered
                .par_iter()
                .enumerate()
                .map(|(i, r)| -> Result<RgbImage> { Ok(finish_frame(synth_timer().time("synth.background", || b.frame(i, cfg.width, cfg.height))?, &r.overlay, &spec)) })
                .collect::<Result<_>>()?;
            h264_frames(frames, &spec, cfg.fps, &dir)?.into_iter().map(RgbaOrRgb::Rgb).collect()
        }
        ClipBackground::Movie(_) => rendered.iter().map(|r| RgbaOrRgb::Rgba(r.overlay.clone())).collect(),
    };
    let labels: Vec<FrameLabels> = rendered
        .into_par_iter()
        .zip(images)
        .enumerate()
        .map(|(i, (r, img))| -> Result<FrameLabels> {
            let tm = synth_timer();
            let name = frame_name(i);
            tm.time("synth.png_frame", || match &img {
                RgbaOrRgb::Rgb(f) => f.save(dir.join(image_dir).join(&name)),
                RgbaOrRgb::Rgba(o) => o.save(dir.join(image_dir).join(&name)),
            })?;
            tm.time("synth.png_masks", || -> Result<()> {
                r.sil.save(dir.join("gt_sil").join(&name))?;
                r.rule.save(dir.join("gt_rule").join(&name))?;
                r.inst.save(dir.join("gt_inst").join(&name))?;
                r.dist.save(dir.join("gt_dist").join(&name))?;
                Ok(())
            })?;
            Ok(r.labels)
        })
        .collect::<Result<_>>()?;
    let mut f = BufWriter::new(File::create(dir.join("labels.jsonl"))?);
    for l in labels {
        serde_json::to_writer(&mut f, &l)?;
        f.write_all(b"\n")?;
    }
    f.flush()?;
    fs::write(dir.join("DONE"), b"")?;
    Ok(spec)
}

enum RgbaOrRgb {
    Rgb(RgbImage),
    Rgba(RgbaImage),
}

/// True when the clip's frames exist on disk or can be composed (an overlay clip).
pub fn clip_has_images(clip_dir: &Path) -> bool {
    clip_dir.join("frames").is_dir() || clip_dir.join("overlay").is_dir()
}

/// The finished frames of an overlay clip (`synth --movies`): the movie frames are streamed
/// (ffmpeg, seek to the recorded start), the overlay goes on top, then the clip's motion blur,
/// colour cast and H.264 round trip, all in memory.
pub fn compose_clip(clip_dir: &Path) -> Result<Vec<RgbImage>> {
    let cj: ClipJson = serde_json::from_slice(&fs::read(clip_dir.join("clip.json"))?).with_context(|| format!("reading {}/clip.json", clip_dir.display()))?;
    let movie = cj.movie.as_ref().ok_or_else(|| anyhow!("{} has no movie background", clip_dir.display()))?;
    let (w, h, n) = (cj.config.width, cj.config.height, cj.config.frames);
    let overlays: Vec<RgbaImage> = (0..n)
        .into_par_iter()
        .map(|i| Ok(image::open(clip_dir.join("overlay").join(frame_name(i))).with_context(|| format!("reading {}/overlay/{}", clip_dir.display(), frame_name(i)))?.to_rgba8()))
        .collect::<Result<_>>()?;
    let bgs = synth_timer().time("synth.movie_fetch", || fetch_frames(movie, n, w, h)).with_context(|| format!("background of {}", clip_dir.display()))?;
    let frames: Vec<RgbImage> = bgs.into_par_iter().zip(&overlays).map(|(b, o)| finish_frame(b, o, &cj.spec)).collect();
    let tmp = tmp_dir("compose");
    let out = h264_frames(frames, &cj.spec, cj.config.fps, &tmp);
    let _ = fs::remove_dir_all(&tmp);
    out
}

/// A clip's finished frames: read from `frames/`, or composed from `overlay/` + its movie.
pub fn clip_frames(clip_dir: &Path, n: usize) -> Result<Vec<RgbImage>> {
    if clip_dir.join("frames").is_dir() {
        return (0..n)
            .into_par_iter()
            .map(|i| Ok(image::open(clip_dir.join("frames").join(frame_name(i))).with_context(|| format!("reading {}/frames/{}", clip_dir.display(), frame_name(i)))?.to_rgb8()))
            .collect();
    }
    let f = compose_clip(clip_dir)?;
    ensure!(f.len() == n, "{}: composed {} frames, labels have {n}", clip_dir.display(), f.len());
    Ok(f)
}

/// Run all clips, skipping finished ones. `progress` gets one line per clip.
/// Clips synthesised at the same time (each also renders its frames in parallel). Bounded so
/// memory stays small: the template library is shared, each clip in flight adds ~100 MB.
const CLIPS_IN_FLIGHT: usize = 4;

pub fn run_synth(cfg: &SynthConfig, lib: &[SynthTemplate], dist: &[SynthTemplate], bg_for_clip: &(dyn Fn(usize) -> Result<ClipBackground> + Sync), out: &Path, progress: &mut dyn FnMut(&str)) -> Result<()> {
    fs::create_dir_all(out)?;
    fs::write(out.join("synth_config.json"), serde_json::to_vec_pretty(cfg)?)?;
    let masker = GpuMasker::new(Arc::new(GpuContext::new()?), RegionConfig::default().feather_px as f32);
    let t_run = Instant::now();
    let pending: Vec<usize> = (0..cfg.clips).filter(|&c| !clip_dir(out, c).join("DONE").exists()).collect();
    let skipped = cfg.clips - pending.len();
    if skipped > 0 {
        progress(&format!("{skipped} clips already done, skipping"));
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let (tx, rx) = channel::<Result<String>>();
    let made = thread::scope(|s| {
        for _ in 0..CLIPS_IN_FLIGHT.min(pending.len()) {
            let tx = tx.clone();
            let (pending, next, failed, masker) = (&pending, &next, &failed, &masker);
            s.spawn(move || {
                while !failed.load(Ordering::Relaxed) {
                    let Some(&clip) = pending.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                    let r = synth_timer().time("synth.bg_open", || bg_for_clip(clip)).and_then(|bg| synth_timer().time("synth.clip", || synth_clip(cfg, clip, lib, dist, &bg, out, masker))).map(|spec| {
                        format!(
                            "clip {clip:04} done: {} logos, {} distractors, blur={}, h264={:?}",
                            spec.instances.iter().filter(|i| i.in_library).count(),
                            spec.instances.iter().filter(|i| !i.in_library).count(),
                            spec.motion_blur.is_some(),
                            spec.h264_crf
                        )
                    }).with_context(|| format!("clip {clip:04}"));
                    if r.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }
                    if tx.send(r).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let mut made = 0usize;
        let mut first_err = None;
        for r in rx {
            match r {
                Ok(line) => {
                    made += 1;
                    progress(&line);
                }
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }
        first_err.map_or(Ok(made), Err)
    })?;
    if made > 0 {
        let frames = (made * cfg.frames) as f64;
        progress(&format!("timing: {made} clips, wall {:.0} ms/frame; thread time per frame: {}", t_run.elapsed().as_secs_f64() * 1000.0 / frames, format_breakdown(&synth_timer().snapshot(), frames)));
    }
    Ok(())
}

pub fn read_labels(clip_dir: &Path) -> Result<Vec<FrameLabels>> {
    let text = fs::read_to_string(clip_dir.join("labels.jsonl"))?;
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| Ok(serde_json::from_str(l)?)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::background::ProceduralBackground;
    use crate::proc_logo::{alpha_mask, procedural_logo};
    use std::env;
    use std::process;

    fn templates(n: usize, seed: u64) -> Vec<SynthTemplate> {
        (0..n)
            .map(|i| {
                let img = procedural_logo(seed + i as u64);
                let sil = alpha_mask(&img);
                SynthTemplate::new(VariantId::new(format!("t{i}"), "primary"), img, sil, None)
            })
            .collect()
    }

    #[test]
    fn deterministic_clip_with_consistent_ground_truth() {
        let cfg = SynthConfig { clips: 1, frames: 4, width: 320, height: 180, p_h264: 0.0, min_px: 40.0, ..Default::default() };
        let lib = templates(2, 10);
        let dist = templates(1, 99);
        let base = env::temp_dir().join(format!("bm-synth-{}", process::id()));
        let bg = ClipBackground::Frames(Box::new(ProceduralBackground::new(5, 320, 180)));
        let masker = GpuMasker::new(Arc::new(GpuContext::new().unwrap()), RegionConfig::default().feather_px as f32);
        synth_clip(&cfg, 0, &lib, &dist, &bg, &base.join("a"), &masker).unwrap();
        synth_clip(&cfg, 0, &lib, &dist, &bg, &base.join("b"), &masker).unwrap();
        for sub in ["frames", "gt_sil", "gt_rule"] {
            let a = image::open(base.join("a/clip_0000").join(sub).join("000002.png")).unwrap();
            let b = image::open(base.join("b/clip_0000").join(sub).join("000002.png")).unwrap();
            assert_eq!(a.as_bytes(), b.as_bytes(), "{sub} not deterministic");
        }
        let labels = read_labels(&base.join("a/clip_0000")).unwrap();
        assert_eq!(labels.len(), 4);
        // Rule GT must cover every visible silhouette pixel (rules lean to covering).
        for f in 0..4 {
            let sil = image::open(base.join("a/clip_0000/gt_sil").join(frame_name(f))).unwrap().to_luma8();
            let rule = image::open(base.join("a/clip_0000/gt_rule").join(frame_name(f))).unwrap().to_luma8();
            let leaked = sil.pixels().zip(rule.pixels()).filter(|(s, r)| s[0] > 0 && r[0] < 255).count();
            let indented = labels[f].instances.iter().any(|i| i.indented);
            if !indented {
                assert_eq!(leaked, 0, "frame {f}");
            }
        }
        assert!(base.join("a/clip_0000/DONE").exists());
        let _ = fs::remove_dir_all(base);
    }
}

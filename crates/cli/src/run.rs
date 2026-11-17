//! `brandmask run`: detect on keyframes, track in between, apply policy, build Step 3
//! masks, fill, and write frames + masks + detection log + timing per clip.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use image::GrayImage;

use brandmask_core::geom::Pt;
use brandmask_core::render::{render_warped, TemplatePyramid};
use brandmask_core::timing::{format_breakdown, StageTimer};
use brandmask_core::video::{frame_name, open_source, FfmpegSink, PngDirSink, VideoSink};
use brandmask_detect::fit::TemplateInfo;
use brandmask_detect::proposal::ProposalModel;
use brandmask_detect::detector::transform_geometry;
use brandmask_detect::{extractor_by_name, Detector, DetectorConfig};
use brandmask_eval::clip_dirs;
use brandmask_gpu::{GpuContext, GpuMasker};
use brandmask_library::Library;
use brandmask_mask::occlusion::{compute_evidence, indent_exclusion, HysteresisSegmenter, IndentState, OcclusionSegmenter};
use brandmask_mask::{region_geometry, template_hulls, HullConfig, MaskRules, TemplateHull};
use brandmask_policy::log::{DetectionLog, DetectionRecord};
use brandmask_policy::Profile;
use brandmask_track::{PyramidalLk, TrackConfig, TrackManager};

pub struct RunOptions {
    pub keyframe_every: usize,
    pub fps: f64,
    pub occlusion: bool,
    pub write_frames: bool,
    pub video_out: bool,
    pub force: bool,
    /// Detect and track on the frame downscaled to at most this side (on the GPU); masks are
    /// still drawn at full resolution from the scaled-up geometry.
    pub work_side: Option<u32>,
}

struct VariantAssets {
    hulls: Vec<TemplateHull>,
    pyramid: Option<TemplatePyramid>,
}

pub struct Runner<'a> {
    lib: &'a Library,
    detector: Detector,
    profile: Profile,
    rules: MaskRules,
    infos: Vec<TemplateInfo>,
    assets: Vec<VariantAssets>,
    opts: RunOptions,
    /// Masks and fills on the GPU frame.
    masker: GpuMasker,
}

impl<'a> Runner<'a> {
    pub fn new(lib: &'a Library, detector: Detector, profile: Profile, opts: RunOptions) -> Self {
        let infos = detector.models.iter().map(|m| m.info.clone()).collect();
        let assets = lib.entries.iter().map(|e| VariantAssets { hulls: template_hulls(&e.template.silhouette, &HullConfig::default(), e.template.hull_override.as_ref()), pyramid: None }).collect();
        let rules = MaskRules::default();
        let masker = GpuMasker::new(detector.frame_ops().ctx().clone(), rules.region.feather_px as f32);
        Runner { lib, detector, profile, rules, infos, assets, opts, masker }
    }

    fn pyramid(&mut self, v: usize) -> &TemplatePyramid {
        if self.assets[v].pyramid.is_none() {
            self.assets[v].pyramid = Some(TemplatePyramid::new(&self.lib.entries[v].template.rgba));
        }
        self.assets[v].pyramid.as_ref().unwrap()
    }

    /// Process one clip (PNG dir or video file) into `out`.
    pub fn run_clip(&mut self, input: &Path, out: &Path, log: &mut dyn FnMut(&str)) -> Result<()> {
        if out.join("DONE").exists() && !self.opts.force {
            log(&format!("{} already done, skipping", out.display()));
            return Ok(());
        }
        fs::create_dir_all(out.join("masks"))?;
        let mut src = open_source(input, self.opts.fps)?;
        let info = src.info();
        let (w, h) = (info.width, info.height);
        let fps = if info.fps > 0.0 { info.fps } else { self.opts.fps };
        let mut sink: Option<Box<dyn VideoSink>> = if !self.opts.write_frames {
            None
        } else if self.opts.video_out {
            Some(Box::new(FfmpegSink::create(&out.join("masked.mp4"), w, h, fps, 18)?))
        } else {
            Some(Box::new(PngDirSink::create(&out.join("frames"))?))
        };
        let mut dlog = DetectionLog::create(&out.join("detections.jsonl"))?;
        let tcfg = TrackConfig { fps, ..Default::default() };
        let mut tracks = TrackManager::new(tcfg, Box::new(PyramidalLk::default()));
        let timer = StageTimer::default();
        self.detector.timer.reset();
        let mut indent_states: HashMap<u64, IndentState> = HashMap::new();
        let segmenter = HysteresisSegmenter::default();
        let mut prev: Option<GrayImage> = None;
        let mut per_frame_ms = Vec::new();
        let mut idx = 0usize;
        loop {
            let Some(frame) = timer.time("decode", || src.next_frame())? else { break };
            let t0 = Instant::now();
            // The frame's only upload: gray is derived on the GPU and read back for tracking;
            // keyframe detection works on the GPU-resident copies.
            let ws = match self.opts.work_side {
                Some(side) if w.max(h) > side => w.max(h) as f64 / side as f64,
                _ => 1.0,
            };
            let (rgb_gpu, gray_gpu, gray) = timer.time("gray", || -> Result<_> {
                let ops = self.detector.frame_ops();
                let rgb = ops.upload_rgb(&frame);
                let mut enc = ops.encoder();
                let g = ops.gray(&mut enc, &rgb);
                let g = if ws > 1.0 { ops.downscale(&mut enc, &g, ws)? } else { g };
                ops.submit(enc);
                let host = ops.read_gray(&g)?;
                Ok((rgb, g, host))
            })?;
            let key = idx % self.opts.keyframe_every.max(1) == 0;
            let dets = if key { Some(timer.time("detect", || self.detector.detect_frame(Some(&rgb_gpu), &gray_gpu, Some(&frame)))?) } else { None };
            let mut outs = timer.time("track", || tracks.step(prev.as_ref(), &gray, dets.as_deref(), &self.infos));
            // Work-resolution tracks -> frame px for masking and the log.
            if ws > 1.0 {
                for o in &mut outs {
                    o.geometry = transform_geometry(&o.geometry, ws, 0.0, 0.0);
                    o.raw = transform_geometry(&o.raw, ws, 0.0, 0.0);
                    o.lag_px *= ws;
                    for p in &mut o.frame_points {
                        *p *= ws;
                    }
                }
            }
            let time_s = idx as f64 / fps;
            let mut jobs = Vec::with_capacity(outs.len());
            for o in &outs {
                let decision = self.profile.decide(o.vid.brand.as_str(), &o.vid.variant, time_s);
                let hulls = &self.assets[o.variant].hulls.clone();
                let t_region = Instant::now();
                let Some(geom) = region_geometry(hulls, &o.geometry, w, h, &self.rules.region) else { continue };
                timer.add("mask.region", t_region.elapsed().as_secs_f64() * 1000.0);
                // Occlusion evidence (CPU): which part of the region to cut out, if any.
                let mut exclude = None;
                if self.opts.occlusion {
                    let t_occ = Instant::now();
                    let seeds: Vec<(i64, i64)> = o.frame_points.iter().map(|p: &Pt| (p.x as i64, p.y as i64)).collect();
                    let geom_warp = o.geometry.clone();
                    if let Some(layer) = render_warped(self.pyramid(o.variant), &geom_warp, w, h, 3.0) {
                        let core = geom.core();
                        let ev = compute_evidence(&frame, &geom, &core, &layer);
                        if let Some(occ) = segmenter.segment(&ev, &seeds) {
                            let st = indent_states.entry(o.id).or_default();
                            exclude = indent_exclusion(&geom, &core, &occ, st, &self.rules.indent);
                        }
                    }
                    timer.add("mask.occlusion", t_occ.elapsed().as_secs_f64() * 1000.0);
                }
                // Smoothing lags fast motion: also cover the raw fit (lean to covering). The
                // indent cut-out is in the smoothed region's ROI, so only applies without it.
                let geom = if o.lag_px > 1.0 {
                    match region_geometry(hulls, &o.raw, w, h, &self.rules.region) {
                        Some(raw) => {
                            exclude = None;
                            geom.union(raw)
                        }
                        None => geom,
                    }
                } else {
                    geom
                };
                let masks = decision.action.masks();
                let (bx0, by0, bx1, by1) = geom.alpha_box;
                dlog.write(&DetectionRecord {
                    frame: idx,
                    time_s,
                    track_id: o.id,
                    brand: o.vid.brand.0.clone(),
                    variant: o.vid.variant.clone(),
                    action: decision.action,
                    rule: decision.rule,
                    score: o.score,
                    inliers: o.inliers,
                    geometry: o.geometry.clone(),
                    hulls: geom.hulls_frame.iter().map(|p| p.iter().map(|q| [q.x, q.y]).collect()).collect(),
                    bbox: masks.then_some([bx0 as f64, by0 as f64, (bx1 + 1) as f64, (by1 + 1) as f64]),
                    indented: exclude.is_some(),
                    source: o.source.to_string(),
                })?;
                if masks {
                    let seed = ((idx as u64) << 20 ^ o.id) as u32 ^ ((o.id >> 12) as u32);
                    jobs.push(geom.job(exclude.as_ref(), Some(self.profile.fill.gpu()), seed));
                }
            }
            // Masks + fills on the GPU frame; one download of the mask (and filled frame).
            let (mask, out_frame) = timer.time("mask.gpu", || self.masker.render(&rgb_gpu, &jobs, sink.is_some()))?;
            per_frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
            timer.time("write", || -> Result<()> {
                mask.save(out.join("masks").join(frame_name(idx)))?;
                if let (Some(s), Some(f)) = (sink.as_mut(), out_frame.as_ref()) {
                    s.write(f)?;
                }
                Ok(())
            })?;
            prev = Some(gray);
            idx += 1;
        }
        if let Some(s) = sink {
            s.finish()?;
        }
        dlog.flush()?;
        let total: f64 = per_frame_ms.iter().sum();
        let mut stages = timer.snapshot();
        stages.extend(self.detector.timer.snapshot());
        let n = idx.max(1) as f64;
        let keyframes = stages.get("detect").map(|t| t.calls).unwrap_or(0);
        fs::write(
            out.join("timing.json"),
            serde_json::to_vec_pretty(&serde_json::json!({ "frames": idx, "keyframes": keyframes, "frame_size": [w, h], "total_ms": total, "per_frame_ms": per_frame_ms, "stages": stages }))?,
        )?;
        fs::write(out.join("DONE"), b"")?;
        log(&format!("{}: {} frames ({} keyframes) at {}x{}, {:.1} ms/frame (excl. decode/write)", out.display(), idx, keyframes, w, h, total / n));
        log(&format!("  per frame: {}", format_breakdown(&stages, n)));
        Ok(())
    }
}

/// Inputs: a synth root (clip_* dirs with frames/), a PNG frame dir, or a video file.
pub fn resolve_inputs(input: &Path, out: &Path) -> Result<Vec<(PathBuf, PathBuf)>> {
    if input.is_dir() {
        let clips = clip_dirs(input)?;
        if !clips.is_empty() {
            return Ok(clips.into_iter().map(|c| (c.join("frames"), out.join(c.file_name().unwrap()))).collect());
        }
        return Ok(vec![(input.to_path_buf(), out.to_path_buf())]);
    }
    if input.exists() {
        return Ok(vec![(input.to_path_buf(), out.to_path_buf())]);
    }
    bail!("input {} not found", input.display())
}

/// Opens the GPU (a hard requirement) and builds the detector on it, optionally gated by a
/// branding-region proposal model.
pub fn make_detector(lib: &Library, extractor: &str, proposal: Option<&Path>) -> Result<Detector> {
    let gpu = Arc::new(GpuContext::new()?);
    println!("gpu: {}", gpu.describe());
    let ex = extractor_by_name(extractor)?;
    let mut det = Detector::new(lib, ex, DetectorConfig::default(), gpu.clone())?;
    if let Some(p) = proposal {
        let m = ProposalModel::load(p, gpu)?;
        println!("proposal gate: {} (factor {}, cell {})", p.display(), m.factor, m.cell);
        det.set_proposal(m);
    }
    Ok(det)
}

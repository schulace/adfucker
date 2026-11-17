//! `brandmask run`: detect on keyframes, track in between, apply policy, build Step 3
//! masks, fill, and write frames + masks + detection log + timing per clip.

use std::collections::HashMap;
use std::fs;
use std::mem;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use image::{GrayImage, RgbImage};

use brandmask_core::geom::Pt;
use brandmask_core::render::{render_warped, TemplatePyramid};
use brandmask_core::timing::{format_breakdown, StageTimer};
use brandmask_core::frame::Frame;
use brandmask_core::video::{frame_name, is_stdin, open_source, FfmpegSink, PngDirSink, SourceOptions, VideoSink, VideoSource};
use brandmask_detect::fit::TemplateInfo;
use brandmask_detect::proposal::ProposalModel;
use brandmask_detect::detector::transform_geometry;
use brandmask_detect::{extractor_by_name, Detection, Detector, DetectorConfig};
use brandmask_eval::clip_dirs;
use brandmask_gpu::{GpuContext, GpuFrameOps, GpuGray, GpuMasker, GpuRgb};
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
    /// Run decode + upload, keyframe detection and writing on their own threads, overlapped
    /// with tracking and masking (see [`Runner::run_clip`]). Off = everything in sequence on
    /// one thread. Both produce identical output.
    pub pipelined: bool,
    /// How to read the input: raw frame layout, YUV colour overrides (see
    /// [`open_source`]).
    pub source: SourceOptions,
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
    /// Upload + gray kernels for the ingest stage (the detector keeps its own, so the two can
    /// run on different threads).
    ingest_ops: GpuFrameOps,
}

/// One decoded frame, uploaded once: everything later stages need from it.
struct Ingested {
    idx: usize,
    key: bool,
    frame: Arc<RgbImage>,
    rgb_gpu: Arc<GpuRgb>,
    gray_gpu: Arc<GpuGray>,
    /// Gray (at work resolution) on the host, for the tracker.
    gray: GrayImage,
}

/// A keyframe for the detection stage.
struct DetectJob {
    idx: usize,
    frame: Arc<RgbImage>,
    rgb_gpu: Arc<GpuRgb>,
    gray_gpu: Arc<GpuGray>,
}

/// One frame's output for the writer stage.
struct Written {
    idx: usize,
    mask: GrayImage,
    frame: Option<RgbImage>,
}

/// Frames the ingest stage may run ahead of tracking: two keyframe intervals, so the next
/// keyframe's detection can start while the current interval is tracked and masked.
fn lookahead(keyframe_every: usize) -> usize {
    2 * keyframe_every.max(1) + 1
}

/// Upload the frame (its only host -> GPU copy; any pixel format, converted to RGB on the
/// GPU), derive gray on the GPU (downscaled to the work resolution) and read gray back for
/// the tracker. The CPU stages (occlusion evidence, the detector's palette/outline probes)
/// also need the frame as host RGB: tightly packed RGB8 input is moved out of `frame`
/// without copying; any other format is read back from the GPU once (stage `host_rgb`: a
/// 3 w h download, 11 MB at 1440p). `frame` keeps its buffer for the next read otherwise.
fn ingest(ops: &GpuFrameOps, frame: &mut Frame, idx: usize, key: bool, ws: f64, timer: &StageTimer) -> Result<Ingested> {
    let (rgb, g, gray) = timer.time("gray", || -> Result<_> {
        let mut enc = ops.encoder();
        let rgb = ops.upload_frame_into(&mut enc, &frame.view()?)?;
        let g = ops.gray(&mut enc, &rgb);
        let g = if ws > 1.0 { ops.downscale(&mut enc, &g, ws)? } else { g };
        ops.submit(enc);
        let gray = ops.read_gray(&g)?;
        Ok((rgb, g, gray))
    })?;
    let host = match mem::take(frame).into_rgb_image() {
        Ok(img) => img,
        Err(f) => {
            *frame = f;
            timer.time("host_rgb", || ops.read_rgb(&rgb))?
        }
    };
    Ok(Ingested { idx, key, frame: Arc::new(host), rgb_gpu: Arc::new(rgb), gray_gpu: Arc::new(g), gray })
}

fn write_frame(out: &Path, sink: &mut Option<Box<dyn VideoSink>>, w: Written) -> Result<()> {
    w.mask.save(out.join("masks").join(frame_name(w.idx)))?;
    if let (Some(s), Some(f)) = (sink.as_mut(), w.frame.as_ref()) {
        s.write(f)?;
    }
    Ok(())
}

fn template_pyramid<'p>(assets: &'p mut [VariantAssets], lib: &Library, v: usize) -> &'p TemplatePyramid {
    assets[v].pyramid.get_or_insert_with(|| TemplatePyramid::new(&lib.entries[v].template.rgba))
}

/// Per-clip state of the in-order stage: tracking, policy, mask geometry, occlusion, GPU
/// masks. Frames must be fed in order.
struct FrameProcessor<'r> {
    lib: &'r Library,
    profile: &'r Profile,
    rules: &'r MaskRules,
    infos: &'r [TemplateInfo],
    assets: &'r mut [VariantAssets],
    masker: &'r GpuMasker,
    occlusion: bool,
    want_frame: bool,
    w: u32,
    h: u32,
    fps: f64,
    ws: f64,
    tracks: TrackManager,
    indent_states: HashMap<u64, IndentState>,
    segmenter: HysteresisSegmenter,
    prev: Option<GrayImage>,
    dlog: DetectionLog,
}

impl FrameProcessor<'_> {
    fn process(&mut self, ing: Ingested, dets: Option<Vec<Detection>>, timer: &StageTimer) -> Result<Written> {
        let (w, h, ws, idx) = (self.w, self.h, self.ws, ing.idx);
        let mut outs = timer.time("track", || self.tracks.step(self.prev.as_ref(), &ing.gray, dets.as_deref(), self.infos));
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
        let time_s = idx as f64 / self.fps;
        let mut jobs = Vec::with_capacity(outs.len());
        for o in &outs {
            let decision = self.profile.decide(o.vid.brand.as_str(), &o.vid.variant, time_s);
            let hulls = &self.assets[o.variant].hulls.clone();
            let t_region = Instant::now();
            let Some(geom) = region_geometry(hulls, &o.geometry, w, h, &self.rules.region) else { continue };
            timer.add("mask.region", t_region.elapsed().as_secs_f64() * 1000.0);
            // Occlusion evidence (CPU): which part of the region to cut out, if any.
            let mut exclude = None;
            if self.occlusion {
                let t_occ = Instant::now();
                let seeds: Vec<(i64, i64)> = o.frame_points.iter().map(|p: &Pt| (p.x as i64, p.y as i64)).collect();
                if let Some(layer) = render_warped(template_pyramid(self.assets, self.lib, o.variant), &o.geometry, w, h, 3.0) {
                    let core = geom.core();
                    let ev = compute_evidence(&ing.frame, &geom, &core, &layer);
                    if let Some(occ) = self.segmenter.segment(&ev, &seeds) {
                        let st = self.indent_states.entry(o.id).or_default();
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
            self.dlog.write(&DetectionRecord {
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
        let (mask, frame) = timer.time("mask.gpu", || self.masker.render(&ing.rgb_gpu, &jobs, self.want_frame))?;
        self.prev = Some(ing.gray);
        Ok(Written { idx, mask, frame })
    }
}

impl<'a> Runner<'a> {
    pub fn new(lib: &'a Library, detector: Detector, profile: Profile, opts: RunOptions) -> Self {
        let infos = detector.models.iter().map(|m| m.info.clone()).collect();
        let assets = lib.entries.iter().map(|e| VariantAssets { hulls: template_hulls(&e.template.silhouette, &HullConfig::default(), e.template.hull_override.as_ref()), pyramid: None }).collect();
        let rules = MaskRules::default();
        let ctx = detector.frame_ops().ctx().clone();
        let masker = GpuMasker::new(ctx.clone(), rules.region.feather_px as f32);
        let ingest_ops = GpuFrameOps::new(ctx);
        Runner { lib, detector, profile, rules, infos, assets, opts, masker, ingest_ops }
    }

    /// Process one clip (PNG dir or video file) into `out`.
    ///
    /// Stages: (1) decode + upload + gray, (2) keyframe detection, (3) tracking, policy,
    /// occlusion and GPU masks, in frame order, (4) writing. Pipelined, each of 1, 2 and 4 runs
    /// on its own thread: decode runs up to two keyframe intervals ahead, so a keyframe's
    /// detection starts as soon as that frame is decoded and overlaps the tracking of the
    /// frames before it. Detection only reads its own frame, and stage 3 consumes frames and
    /// detections strictly in order, so the output is identical to running the stages in
    /// sequence. `timing.json` `total_ms` is the clip's wall-clock time including decode and
    /// write; stage totals are busy time per stage (overlapping when pipelined).
    pub fn run_clip(&mut self, input: &Path, out: &Path, log: &mut dyn FnMut(&str)) -> Result<()> {
        if out.join("DONE").exists() && !self.opts.force {
            log(&format!("{} already done, skipping", out.display()));
            return Ok(());
        }
        let mut src = open_source(input, self.opts.fps, &self.opts.source)?;
        self.run_source(&mut *src, out, log)
    }

    /// Process every frame of `src` into `out` (stages as in [`Runner::run_clip`]): any
    /// [`VideoSource`], e.g. the [`brandmask_core::video::frame_channel`] end an embedding
    /// application pushes its decoded frames into. Runs until the source ends.
    pub fn run_source(&mut self, src: &mut dyn VideoSource, out: &Path, log: &mut dyn FnMut(&str)) -> Result<()> {
        fs::create_dir_all(out.join("masks"))?;
        let t_clip = Instant::now();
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
        let ws = match self.opts.work_side {
            Some(side) if w.max(h) > side => w.max(h) as f64 / side as f64,
            _ => 1.0,
        };
        let every = self.opts.keyframe_every.max(1);
        let timer = StageTimer::default();
        self.detector.timer.reset();
        let Runner { lib, detector, profile, rules, infos, assets, opts, masker, ingest_ops } = self;
        let mut proc = FrameProcessor {
            lib,
            profile,
            rules,
            infos,
            assets,
            masker,
            occlusion: opts.occlusion,
            want_frame: sink.is_some(),
            w,
            h,
            fps,
            ws,
            tracks: TrackManager::new(TrackConfig { fps, ..Default::default() }, Box::new(PyramidalLk::default())),
            indent_states: HashMap::new(),
            segmenter: HysteresisSegmenter::default(),
            prev: None,
            dlog: DetectionLog::create(&out.join("detections.jsonl"))?,
        };
        let mut per_frame_ms = Vec::new();
        let frames = if opts.pipelined {
            run_pipelined(src, ingest_ops, detector, &mut proc, &mut sink, out, every, ws, &timer, &mut per_frame_ms)?
        } else {
            run_serial(src, ingest_ops, detector, &mut proc, &mut sink, out, every, ws, &timer, &mut per_frame_ms)?
        };
        if let Some(s) = sink {
            timer.time("write", || s.finish())?;
        }
        proc.dlog.flush()?;
        let total = t_clip.elapsed().as_secs_f64() * 1000.0;
        let mut stages = timer.snapshot();
        stages.extend(detector.timer.snapshot());
        let n = frames.max(1) as f64;
        let keyframes = stages.get("detect").map(|t| t.calls).unwrap_or(0);
        let mode = if opts.pipelined { "pipelined" } else { "serial" };
        fs::write(
            out.join("timing.json"),
            serde_json::to_vec_pretty(&serde_json::json!({ "frames": frames, "keyframes": keyframes, "frame_size": [w, h], "mode": mode, "total_ms": total, "total_includes": "decode, upload, detect, track, mask, write (wall clock)", "per_frame_ms": per_frame_ms, "stages": stages }))?,
        )?;
        fs::write(out.join("DONE"), b"")?;
        log(&format!("{}: {} frames ({} keyframes) at {}x{}, {:.1} ms/frame wall clock incl. decode/write ({mode})", out.display(), frames, keyframes, w, h, total / n));
        log(&format!("  stage busy time per frame: {}", format_breakdown(&stages, n)));
        Ok(())
    }
}

/// All stages in sequence on the calling thread. Returns the number of frames.
#[allow(clippy::too_many_arguments)]
fn run_serial(src: &mut dyn VideoSource, ops: &GpuFrameOps, detector: &mut Detector, proc: &mut FrameProcessor, sink: &mut Option<Box<dyn VideoSink>>, out: &Path, every: usize, ws: f64, timer: &StageTimer, per_frame_ms: &mut Vec<f64>) -> Result<usize> {
    let mut idx = 0usize;
    let mut raw = Frame::default();
    loop {
        let t0 = Instant::now();
        if !timer.time("decode", || src.read_frame(&mut raw))? {
            break;
        }
        let ing = ingest(ops, &mut raw, idx, idx % every == 0, ws, timer)?;
        let dets = if ing.key { Some(timer.time("detect", || detector.detect_frame(Some(&ing.rgb_gpu), &ing.gray_gpu, Some(&ing.frame)))?) } else { None };
        let written = proc.process(ing, dets, timer)?;
        timer.time("write", || write_frame(out, sink, written))?;
        per_frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        idx += 1;
    }
    Ok(idx)
}

/// A stage thread's outcome, a panic turned into an error that carries the panic message.
fn stage_result(stage: &str, joined: thread::Result<Result<()>>) -> Result<()> {
    joined.unwrap_or_else(|payload| {
        let msg = payload.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| payload.downcast_ref::<String>().cloned()).unwrap_or_else(|| "non-string panic payload".to_string());
        Err(anyhow!("{stage} stage panicked: {msg}"))
    })
}

/// Stages on four threads joined by bounded channels (see [`Runner::run_clip`]). The calling
/// thread runs the in-order stage. Returns the number of frames. All stages are stopped and
/// joined before returning; on failure the root cause is returned: a failed or panicked
/// ingest, detection or write stage before the in-order stage's own error (which is then
/// only "stage stopped" or "writer stopped"). A panic of the in-order stage unwinds as in
/// the serial runner, after the other stages stopped (their channels close as it unwinds).
#[allow(clippy::too_many_arguments)]
fn run_pipelined(src: &mut dyn VideoSource, ops: &GpuFrameOps, detector: &mut Detector, proc: &mut FrameProcessor, sink: &mut Option<Box<dyn VideoSink>>, out: &Path, every: usize, ws: f64, timer: &StageTimer, per_frame_ms: &mut Vec<f64>) -> Result<usize> {
    let (frame_tx, frame_rx) = sync_channel::<Ingested>(lookahead(every));
    let (job_tx, job_rx) = sync_channel::<DetectJob>(2);
    let (det_tx, det_rx) = sync_channel::<(usize, Result<Vec<Detection>>)>(2);
    let (write_tx, write_rx) = sync_channel::<Written>(4);
    thread::scope(|s| -> Result<usize> {
        let ingest_stage = s.spawn(move || -> Result<()> {
            let mut idx = 0usize;
            let mut raw = Frame::default();
            while timer.time("decode", || src.read_frame(&mut raw))? {
                let ing = ingest(ops, &mut raw, idx, idx % every == 0, ws, timer)?;
                if ing.key {
                    let job = DetectJob { idx, frame: ing.frame.clone(), rgb_gpu: ing.rgb_gpu.clone(), gray_gpu: ing.gray_gpu.clone() };
                    if job_tx.send(job).is_err() {
                        break;
                    }
                }
                if frame_tx.send(ing).is_err() {
                    break;
                }
                idx += 1;
            }
            Ok(())
        });
        // A detection error goes to the in-order stage with its frame, so it surfaces there.
        let detect_stage = s.spawn(move || -> Result<()> {
            for job in job_rx {
                let dets = timer.time("detect", || detector.detect_frame(Some(&job.rgb_gpu), &job.gray_gpu, Some(&job.frame)));
                let failed = dets.is_err();
                if det_tx.send((job.idx, dets)).is_err() || failed {
                    break;
                }
            }
            Ok(())
        });
        let write_stage = s.spawn(move || -> Result<()> {
            for w in write_rx {
                timer.time("write", || write_frame(out, sink, w))?;
            }
            Ok(())
        });
        // In-order stage on this thread. Dropping the receivers on an early return makes
        // the other stages' sends fail, so they stop too.
        let main = (|| -> Result<usize> {
            let mut n = 0usize;
            let mut t0 = Instant::now();
            loop {
                let Ok(ing) = timer.time("wait.ingest", || frame_rx.recv()) else { break };
                let dets = if ing.key {
                    let (idx, dets) = timer.time("wait.detect", || det_rx.recv()).map_err(|_| anyhow!("detection stage stopped before frame {}", ing.idx))?;
                    if idx != ing.idx {
                        bail!("detection for frame {idx} arrived for frame {}", ing.idx);
                    }
                    Some(dets?)
                } else {
                    None
                };
                let written = proc.process(ing, dets, timer)?;
                timer.time("wait.write", || write_tx.send(written)).map_err(|_| anyhow!("writer stopped"))?;
                per_frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                t0 = Instant::now();
                n += 1;
            }
            Ok(n)
        })();
        drop(frame_rx);
        drop(det_rx);
        drop(write_tx);
        // Join all three before looking at any result (an early return would leave a panicked,
        // unjoined thread for `thread::scope` to re-panic on).
        let ingest_res = stage_result("ingest", ingest_stage.join());
        let detect_res = stage_result("detection", detect_stage.join());
        let write_res = stage_result("write", write_stage.join());
        ingest_res?;
        detect_res?;
        write_res?;
        main
    })
}

/// Inputs: a synth root (clip_* dirs with frames/), a PNG frame dir, a video / y4m / raw
/// file, or `-` (stdin).
pub fn resolve_inputs(input: &Path, out: &Path) -> Result<Vec<(PathBuf, PathBuf)>> {
    if is_stdin(input) {
        return Ok(vec![(input.to_path_buf(), out.to_path_buf())]);
    }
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

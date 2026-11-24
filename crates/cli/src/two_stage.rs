//! `brandmask run2`: the two-stage pipeline on files. The per-frame logic is the shared run2
//! engine (crates/engine, the same code the browser extension runs): the stage-1 segmenter,
//! segment tracks, the stage-2 classifier, the policy, hulls and the flow lock. This module
//! decodes, uploads, drives the engine with a blocking executor, renders the masks on the GPU
//! and writes the outputs.
//!
//! Output matches `brandmask run` (masks/, frames/ or masked.mp4, detections.jsonl,
//! timing.json), so `brandmask eval` and scripts/demo_compare.sh work on it unchanged.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};

use brandmask_classify::{BurnGpu, Classifier};
use brandmask_core::frame::Frame;
use brandmask_core::timing::{format_breakdown, StageTimer};
#[cfg(doc)]
use brandmask_core::video::MemorySource;
use brandmask_core::video::{frame_name, open_source, FfmpegSink, PngDirSink, SourceOptions, VideoSink, VideoSource};
use brandmask_engine::{Engine, EngineOptions, Models};
use brandmask_gpu::GpuContext;
use brandmask_policy::log::DetectionLog;
use brandmask_policy::Profile;
use brandmask_segment::Segmenter;

use crate::classify::ClassifyOptions;

pub struct TwoStageOptions {
    pub fps: f64,
    pub source: SourceOptions,
    pub write_frames: bool,
    pub video_out: bool,
    pub force: bool,
    pub classify: ClassifyOptions,
    /// A segmenter export (`segmenter.safetensors` + `segmenter.json`) loaded at run time instead
    /// of the one compiled in.
    pub segmenter: Option<PathBuf>,
    /// The engine's settings (segmenter threshold, tracks, classifier budget, flow lock, ...).
    pub engine: EngineOptions,
}

/// GPU context and networks for `run2`, loaded and warmed up once per process and shared by
/// every input (see [`Models`]).
pub struct TwoStageModels {
    pub models: Models,
    /// Wall-clock time of loading and warming up, in ms.
    pub load_ms: f64,
}

impl TwoStageModels {
    pub fn load(opts: &TwoStageOptions, log: &mut dyn FnMut(&str)) -> Result<TwoStageModels> {
        let t_load = Instant::now();
        let ctx = Arc::new(GpuContext::new()?);
        let segmenter = match &opts.segmenter {
            None => Segmenter::new(ctx.clone(), opts.engine.segment.clone())?,
            Some(dir) => {
                let st = fs::read(dir.join("segmenter.safetensors")).with_context(|| format!("reading {}", dir.join("segmenter.safetensors").display()))?;
                let meta = fs::read_to_string(dir.join("segmenter.json")).with_context(|| format!("reading {}", dir.join("segmenter.json").display()))?;
                log(&format!("segmenter weights from {}", dir.display()));
                Segmenter::from_export(ctx.clone(), &st, &meta, opts.engine.segment.clone())?
            }
        };
        let gpu = BurnGpu::new(ctx.clone())?;
        let mut cls = Classifier::load(&gpu, &opts.classify.model)?;
        cls.set_level(&opts.classify.level_config(opts.classify.level))?;
        let models = Models::new(ctx, segmenter, gpu, cls);
        let t_warm = Instant::now();
        models.warm_up()?;
        log(&format!("warm-up {:.0} ms; crop deskew {}", t_warm.elapsed().as_secs_f64() * 1000.0, if models.cls.deskew().is_some() { "on" } else { "off" }));
        Ok(TwoStageModels { models, load_ms: t_load.elapsed().as_secs_f64() * 1000.0 })
    }
}

pub fn run_two_stage(models: &TwoStageModels, input: &Path, out: &Path, profile: &Profile, opts: &TwoStageOptions, log: &mut dyn FnMut(&str)) -> Result<()> {
    if out.join("DONE").exists() && !opts.force {
        log(&format!("{} already done, skipping", out.display()));
        return Ok(());
    }
    let src = open_source(input, opts.fps, &opts.source)?;
    run_two_stage_on(models, src, out, profile, opts, log)
}

/// [`run_two_stage`] on an open source (e.g. frames in memory, [`MemorySource`]).
pub fn run_two_stage_on(models: &TwoStageModels, mut src: Box<dyn VideoSource>, out: &Path, profile: &Profile, opts: &TwoStageOptions, log: &mut dyn FnMut(&str)) -> Result<()> {
    fs::create_dir_all(out.join("masks"))?;
    let t_clip = Instant::now();
    let m = &models.models;
    let info = src.info();
    let (w, h) = (info.width, info.height);
    let fps = if info.fps > 0.0 { info.fps } else { opts.fps };
    let base = Instant::now();
    let mut engine = Engine::new(opts.engine.clone(), fps, Box::new(move || base.elapsed().as_secs_f64() * 1000.0));
    engine.log_segments = true;
    let mut sink: Option<Box<dyn VideoSink>> = if !opts.write_frames {
        None
    } else if opts.video_out {
        Some(Box::new(FfmpegSink::create(&out.join("masked.mp4"), w, h, fps, 18)?))
    } else {
        Some(Box::new(PngDirSink::create(&out.join("frames"))?))
    };
    let mut dlog = DetectionLog::create(&out.join("detections.jsonl"))?;
    // Every segment with its track's verdict (masked or not), for analysis.
    let mut slog = BufWriter::new(File::create(out.join("segments.jsonl"))?);
    let timer = StageTimer::default();
    let mut per_frame_ms = Vec::new();
    let mut frame = Frame::default();
    let mut idx = 0usize;
    let cls = &m.cls;
    let mass = cls.branding_mass().map_or("off".to_string(), |m| format!("{m}"));
    let rule = match cls.head.not_branding_bias {
        Some(b) => format!("biased argmax (not-branding bias {b})"),
        None => format!("reject threshold {}", cls.threshold()),
    };
    log(&format!("two-stage: {}x{}, classifier level {}, {rule}, branding mass {mass}, reclassify every {} frames, tracking {:?}", w, h, cls.grouping().level, opts.engine.reclassify_every, opts.engine.track_mode));
    loop {
        let t0 = Instant::now();
        if !timer.time("decode", || src.read_frame(&mut frame))? {
            break;
        }
        let rgb = timer.time("upload", || m.ops.upload_frame(&frame.view()?))?;
        let fo = brandmask_gpu::block_on(engine.frame(m, &rgb, profile, &timer))?;
        for r in &fo.records {
            dlog.write(r)?;
        }
        for row in &fo.segments {
            serde_json::to_writer(&mut slog, row)?;
            slog.write_all(b"\n")?;
        }
        let (mask, out_frame) = timer.time("mask.gpu", || m.masker.render(&rgb, &fo.jobs, sink.is_some()))?;
        let frame_ms = t0.elapsed().as_secs_f64() * 1000.0;
        per_frame_ms.push(frame_ms);
        engine.frame_done(frame_ms);
        timer.time("write", || -> Result<()> {
            mask.save(out.join("masks").join(frame_name(idx)))?;
            if let (Some(s), Some(f)) = (sink.as_mut(), out_frame.as_ref()) {
                s.write(f)?;
            }
            Ok(())
        })?;
        idx += 1;
    }
    if let Some(s) = sink {
        timer.time("write", || s.finish())?;
    }
    dlog.flush()?;
    slog.flush()?;
    let total = t_clip.elapsed().as_secs_f64() * 1000.0;
    let stages = timer.snapshot();
    let n = idx.max(1) as f64;
    let classified = engine.classified;
    fs::write(
        out.join("timing.json"),
        serde_json::to_vec_pretty(&serde_json::json!({ "frames": idx, "keyframes": 0, "frame_size": [w, h], "mode": "two-stage", "total_ms": total + models.load_ms, "load_ms": models.load_ms, "total_includes": "model load + warm-up (once per process, shared by its inputs), decode, upload, segment, classify, mask, write (wall clock)", "per_frame_ms": per_frame_ms, "classified_crops": classified, "track_mode": format!("{:?}", opts.engine.track_mode), "region_kp_frames": engine.kp_frames, "stages": stages }))?,
    )?;
    fs::write(out.join("DONE"), b"")?;
    let loop_ms: f64 = per_frame_ms.iter().sum();
    log(&format!("{}: {} frames at {}x{}, {:.1} ms/frame in the frame loop ({:.1} ms/frame incl. model load), {} crops classified", out.display(), idx, w, h, loop_ms / n, (total + models.load_ms) / n, classified));
    log(&format!("  stage busy time per frame: {}", format_breakdown(&stages, n)));
    Ok(())
}

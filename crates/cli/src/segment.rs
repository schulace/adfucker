//! `brandmask segment`: the stage-1 segmenter over frame dirs, for debugging and evaluation.
//!
//! Inputs: a synth root (clip_*/frames), a dir of clip dirs of PNG frames (e.g.
//! data/footage/frames_test), or one dir of PNG frames. Per clip, under `<out>/<clip>/`:
//! - `masks/NNNNNN.png`    full-resolution mask (255 = branding): the kept segments' net-res
//!                         mask through the edge-aware upsampler (GpuMaskUpsampler), the layout
//!                         `brandmask eval` and `brandmask seg-eval` read;
//! - `prob/NNNNNN.png`     net-resolution probability * 255 (with `--maps`);
//! - `lowres/NNNNNN.png`   net-resolution kept-segment mask (with `--maps`);
//! - `segments.jsonl`      one line per frame: segments (full-frame bbox, area, scores);
//! - `timing.json`         per-frame segmenter time (upload to segments; host clock).

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use image::{GrayImage, Luma, RgbImage};
use rayon::prelude::*;
use serde::Serialize;

use brandmask_core::video::frame_name;
use brandmask_eval::{clip_dirs, Timing};
use brandmask_gpu::{GpuContext, GpuFrameOps, GpuMaskUpsampler, UpsampleConfig};
use brandmask_segment::{Segment, SegmentConfig, Segmenter};
use brandmask_synth::{clip_frames, read_labels};

#[derive(Serialize)]
struct FrameSegments<'a> {
    frame: usize,
    segments: &'a [Segment],
}

/// An input clip: its name, its frames (PNG paths; for an overlay clip the names it would
/// have), and the clip dir when the frames are composed (synth --movies).
type InputClip = (String, Vec<PathBuf>, Option<PathBuf>);

/// Every clip of the input.
fn input_clips(input: &Path) -> Result<Vec<InputClip>> {
    let pngs = |dir: &Path| -> Result<Vec<PathBuf>> {
        let mut v: Vec<PathBuf> = fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map(|e| e == "png").unwrap_or(false)).collect();
        v.sort();
        Ok(v)
    };
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let synth = clip_dirs(input)?;
    if !synth.is_empty() {
        return synth
            .iter()
            .filter(|c| c.join("DONE").exists())
            .map(|c| {
                if !c.join("frames").is_dir() && c.join("overlay").is_dir() {
                    let n = read_labels(c)?.len();
                    return Ok((name(c), (0..n).map(|i| c.join("frames").join(frame_name(i))).collect(), Some(c.clone())));
                }
                Ok((name(c), pngs(&c.join("frames"))?, None))
            })
            .collect();
    }
    let own = pngs(input)?;
    if !own.is_empty() {
        return Ok(vec![(name(input), own, None)]);
    }
    let mut subs: Vec<PathBuf> = fs::read_dir(input)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect();
    subs.sort();
    let clips: Vec<InputClip> = subs.iter().map(|d| Ok((name(d), pngs(d)?, None))).collect::<Result<Vec<_>>>()?.into_iter().filter(|(_, f, _)| !f.is_empty()).collect();
    if clips.is_empty() {
        bail!("no frames under {}", input.display());
    }
    Ok(clips)
}

/// Frame index from a frame file name (NNNNNN.png), else its position.
fn frame_index(p: &Path, pos: usize) -> usize {
    p.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse().ok()).unwrap_or(pos)
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_segment(input: &Path, out: &Path, cfg: SegmentConfig, maps: bool, full_masks: bool, every: usize, max_clips: usize, log: &mut dyn FnMut(&str)) -> Result<()> {
    let mut clips = input_clips(input)?;
    if max_clips > 0 {
        clips.truncate(max_clips);
    }
    let ctx = Arc::new(GpuContext::new()?);
    log(&format!("segment: {} clips from {} on {} -> {}; {:?}", clips.len(), input.display(), ctx.describe(), out.display(), cfg));
    let ops = GpuFrameOps::new(ctx.clone());
    let seg = Segmenter::new(ctx.clone(), cfg)?;
    let up = GpuMaskUpsampler::new(ctx.clone(), UpsampleConfig::default());
    // warm-up (pipeline compilation, autotuning) outside the timings
    seg.segment(&ops.upload_rgb(&RgbImage::new(2560, 1440)))?;
    let (mut nf, mut nseg) = (0usize, 0usize);
    let t_all = Instant::now();
    for (clip, frames, overlay) in &clips {
        let dir = out.join(clip);
        if dir.join("DONE").exists() {
            continue;
        }
        let subs: &[&str] = if maps { &["masks", "prob", "lowres"] } else { &["masks"] };
        for s in subs {
            fs::create_dir_all(dir.join(s))?;
        }
        let mut composed: Option<Vec<Option<RgbImage>>> = match overlay {
            Some(c) => Some(clip_frames(c, frames.len())?.into_iter().map(Some).collect()),
            None => None,
        };
        let frames: Vec<(usize, &PathBuf)> = frames.iter().enumerate().filter(|(i, _)| i % every.max(1) == 0).map(|(i, p)| (frame_index(p, i), p)).collect();
        let mut seg_log = BufWriter::new(File::create(dir.join("segments.jsonl"))?);
        let mut per_frame_ms = Vec::new();
        // decode / encode in parallel chunks around the sequential GPU work
        for chunk in frames.chunks(8) {
            let imgs: Vec<RgbImage> = match composed.as_mut() {
                Some(c) => chunk.iter().map(|(i, p)| c[*i].take().ok_or_else(|| anyhow!("{}: no composed frame", p.display()))).collect::<Result<_>>()?,
                None => chunk.par_iter().map(|(_, p)| Ok(image::open(p).with_context(|| format!("reading {}", p.display()))?.to_rgb8())).collect::<Result<_>>()?,
            };
            let mut outs: Vec<(usize, GrayImage, Option<(GrayImage, GrayImage)>)> = Vec::new();
            for ((idx, _), img) in chunk.iter().zip(&imgs) {
                let t0 = Instant::now();
                let rgb = ops.upload_rgb(img);
                let o = seg.segment(&rgb)?;
                per_frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                serde_json::to_writer(&mut seg_log, &FrameSegments { frame: *idx, segments: &o.segments })?;
                seg_log.write_all(b"\n")?;
                nseg += o.segments.len();
                let full = if full_masks {
                    let low = ops.upload_gray(&o.mask);
                    let mut enc = ops.encoder();
                    let a = up.upsample(&mut enc, &rgb, &low)?;
                    ops.submit(enc);
                    let mut m = ops.read_gray(&a)?;
                    for p in m.pixels_mut() {
                        *p = Luma([if p[0] >= 128 { 255 } else { 0 }]);
                    }
                    m
                } else {
                    GrayImage::new(1, 1)
                };
                outs.push((*idx, full, maps.then(|| (o.prob, o.mask))));
            }
            outs.par_iter().map(|(idx, full, m)| -> Result<()> {
                let name = frame_name(*idx);
                if full_masks {
                    full.save(dir.join("masks").join(&name))?;
                }
                if let Some((prob, low)) = m {
                    prob.save(dir.join("prob").join(&name))?;
                    low.save(dir.join("lowres").join(&name))?;
                }
                Ok(())
            }).collect::<Result<()>>()?;
            nf += chunk.len();
        }
        seg_log.flush()?;
        let timing = Timing { frames: per_frame_ms.len(), total_ms: per_frame_ms.iter().sum(), per_frame_ms };
        fs::write(dir.join("timing.json"), serde_json::to_vec_pretty(&timing)?)?;
        fs::write(dir.join("DONE"), b"")?;
        log(&format!("{clip}: {} frames, {:.1} ms/frame (host clock, incl. upload + read-back)", timing.frames, timing.total_ms / timing.frames.max(1) as f64));
    }
    log(&format!("segment done: {nf} frames, {nseg} segments, {:.0} s", t_all.elapsed().as_secs_f64()));
    Ok(())
}

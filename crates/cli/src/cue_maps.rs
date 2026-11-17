//! `brandmask cue-maps`: the proposal net's logo-cue planes (flat colour, sharp steps, chroma
//! of flat pixels; crates/gpu/src/shaders/logo_cues.wgsl) for every frame of synth clips,
//! written as clip/cues/<frame>.png (one plane per RGB channel, values 0..255) for
//! `ml/train_proposal.py --cues`. Same GPU kernel as inference, so training sees exactly what
//! the detector will feed the net.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use image::{Rgb, RgbImage};

use brandmask_detect::proposal::NATIVE_W;
use brandmask_eval::clip_dirs;
use brandmask_gpu::frame::CUE_PLANES;
use brandmask_gpu::{GpuContext, GpuFrameOps};

/// Native frame height the proposal factor refers to (16:9 at NATIVE_W).
const NATIVE_H: f64 = 1440.0;

pub fn cmd_cue_maps(roots: &[PathBuf], factor: u32, force: bool, log: &mut dyn FnMut(&str)) -> Result<()> {
    let ops = GpuFrameOps::new(Arc::new(GpuContext::new()?));
    let (dw, dh) = ((NATIVE_W / factor as f64).round() as u32, (NATIVE_H / factor as f64).round() as u32);
    let (mut written, mut skipped) = (0usize, 0usize);
    for root in roots {
        let clips = clip_dirs(root)?;
        for (ci, clip) in clips.iter().enumerate() {
            let frames = clip.join("frames");
            if !clip.join("DONE").exists() || !frames.is_dir() {
                continue;
            }
            let out = clip.join("cues");
            fs::create_dir_all(&out)?;
            let mut names: Vec<PathBuf> = fs::read_dir(&frames)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
            names.sort();
            for f in names {
                let dst = out.join(f.file_name().expect("frame file name"));
                if dst.exists() && !force {
                    skipped += 1;
                    continue;
                }
                let img = image::open(&f).with_context(|| format!("reading {}", f.display()))?.to_rgb8();
                let rgb = ops.upload_rgb(&img);
                let mut enc = ops.encoder();
                let buf = ops.logo_cues(&mut enc, &rgb, dw, dh, 1.0, 0.0);
                ops.submit(enc);
                let n = (dw * dh) as usize;
                let v: Vec<f32> = ops.ctx().read_back(&buf, CUE_PLANES as usize * n)?;
                let px = |c: usize, i: usize| v[c * n + i].round().clamp(0.0, 255.0) as u8;
                RgbImage::from_fn(dw, dh, |x, y| {
                    let i = (y * dw + x) as usize;
                    Rgb([px(0, i), px(1, i), px(2, i)])
                })
                .save(&dst)
                .with_context(|| format!("writing {}", dst.display()))?;
                written += 1;
            }
            if (ci + 1) % 50 == 0 || ci + 1 == clips.len() {
                log(&format!("{}: {}/{} clips", root.display(), ci + 1, clips.len()));
            }
        }
    }
    log(&format!("cue maps {dw}x{dh}: {written} written, {skipped} already there"));
    Ok(())
}

//! `brandmask bg-ignore`: real branding in movie backgrounds. Movies are not logo-free
//! (product placement, signs, jerseys), so before an overlay clip (`synth --movies`) trains
//! anything, its background frames alone go through the two-stage pipeline, keeping only
//! confident known brands (accepted at a stricter reject threshold, [`IGNORE_THRESHOLD`]; no
//! branding-mass rule; unknown branding not counted: on movie frames run2's recall-leaning masks
//! are mostly eyes, hair and helmet stripes, i.e. the hard negatives stage 1 should learn).
//! Those masks are written to `gt_ignore/NNNNNN.png` (255 = real branding found there).
//! Caution: spot checks on Plex movies (s1m_train_fg) found its regions to be false positives
//! (a lamp, a hand, glasses, a face; stage 2 accepts them as known brands at 0.6), so
//! scripts/movie_round.sh does not run it by default.
//! seg-pack labels those pixels "ignore" instead of "not branding", and seg-crops leaves out
//! segments on them. Stage-1 false positives that stage 2 rejects are not ignored: they stay
//! negatives (hard negatives).
//!
//! The background frames are streamed (brandmask_synth::movie::fetch_frames) by a prefetch
//! thread a few clips ahead of the GPU; nothing but the masks is written. Resumable: clips with
//! `gt_ignore/DONE` are skipped.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use image::RgbImage;
use serde::Deserialize;

use brandmask_core::video::{frame_name, MemorySource};
use brandmask_eval::clip_dirs;
use brandmask_policy::{Action, Profile, Rule};
use brandmask_synth::movie::{fetch_frames, MovieBackground};

use crate::two_stage::{run_two_stage_on, TwoStageModels, TwoStageOptions};

/// Clips whose backgrounds are fetched ahead of the one on the GPU.
const PREFETCH: usize = 6;

/// Default reject threshold for bg-ignore (run2 uses the head's, 0.3).
pub const IGNORE_THRESHOLD: f32 = 0.6;

/// Masks accepted known brands only (unknown branding and look-alikes are allowed).
fn known_brands_profile() -> Profile {
    Profile {
        name: "bg-ignore: known brands".into(),
        default: Action::Allow,
        rules: vec![Rule { action: Action::Mask, brand: "*".into(), variant: "*".into(), start: None, end: None, note: None }],
        ..Profile::default()
    }
}

#[derive(Deserialize)]
struct ClipJsonView {
    config: ClipConfigView,
    #[serde(default)]
    movie: Option<MovieBackground>,
}

#[derive(Deserialize)]
struct ClipConfigView {
    width: u32,
    height: u32,
    frames: usize,
    fps: f64,
}

struct Pending {
    clip: PathBuf,
    movie: MovieBackground,
    cfg: ClipConfigView,
}

fn pending_clips(roots: &[PathBuf]) -> Result<(Vec<Pending>, usize)> {
    let mut out = Vec::new();
    let mut done = 0;
    for r in roots {
        for c in clip_dirs(r)? {
            if !c.join("DONE").exists() {
                continue;
            }
            if c.join("gt_ignore").join("DONE").exists() {
                done += 1;
                continue;
            }
            let cj: ClipJsonView = serde_json::from_slice(&fs::read(c.join("clip.json"))?).with_context(|| format!("reading {}/clip.json", c.display()))?;
            if let Some(movie) = cj.movie {
                out.push(Pending { clip: c, movie, cfg: cj.config });
            }
        }
    }
    Ok((out, done))
}

pub fn cmd_bg_ignore(roots: &[PathBuf], models: &TwoStageModels, opts: &TwoStageOptions, log: &mut dyn FnMut(&str)) -> Result<()> {
    let (pending, done) = pending_clips(roots)?;
    log(&format!("bg-ignore: {} overlay clips to check, {done} already done", pending.len()));
    let profile = known_brands_profile();
    let t0 = Instant::now();
    let (tx, rx) = sync_channel::<(usize, Result<Vec<RgbImage>>)>(PREFETCH);
    let jobs: Vec<(MovieBackground, usize, u32, u32)> = pending.iter().map(|p| (p.movie.clone(), p.cfg.frames, p.cfg.width, p.cfg.height)).collect();
    let fetcher = thread::spawn(move || {
        for (i, (m, n, w, h)) in jobs.into_iter().enumerate() {
            if tx.send((i, fetch_frames(&m, n, w, h))).is_err() {
                break;
            }
        }
    });
    let (mut with_branding, mut ignored_px, mut total_px) = (0usize, 0u64, 0u64);
    for (i, frames) in rx {
        let p = &pending[i];
        let frames = frames.with_context(|| format!("background of {}", p.clip.display()))?;
        let tmp = p.clip.join("gt_ignore.tmp");
        let _ = fs::remove_dir_all(&tmp);
        let src = Box::new(MemorySource::new(frames, p.cfg.fps)?);
        run_two_stage_on(models, src, &tmp, &profile, opts, &mut |_| {})?;
        let dst = p.clip.join("gt_ignore");
        let _ = fs::remove_dir_all(&dst);
        fs::create_dir_all(&dst)?;
        let mut any = false;
        for f in 0..p.cfg.frames {
            let name = frame_name(f);
            let m = image::open(tmp.join("masks").join(&name)).with_context(|| format!("run2 mask {name} of {}", p.clip.display()))?.to_luma8();
            let on = m.as_raw().iter().filter(|v| **v >= 128).count() as u64;
            any |= on > 0;
            ignored_px += on;
            total_px += m.as_raw().len() as u64;
            let bin = image::GrayImage::from_fn(m.width(), m.height(), |x, y| image::Luma([if m.get_pixel(x, y)[0] >= 128 { 255 } else { 0 }]));
            bin.save(dst.join(&name))?;
        }
        fs::write(dst.join("DONE"), b"")?;
        fs::remove_dir_all(&tmp)?;
        with_branding += any as usize;
        if (i + 1) % 100 == 0 || i + 1 == pending.len() {
            log(&format!("  {}/{} clips, {} with real branding ({:.1}%), {:.2}% of pixels ignored, {:.2} s/clip", i + 1, pending.len(), with_branding, 100.0 * with_branding as f64 / (i + 1) as f64, 100.0 * ignored_px as f64 / total_px.max(1) as f64, t0.elapsed().as_secs_f64() / (i + 1) as f64));
        }
    }
    fetcher.join().map_err(|_| anyhow!("background fetch thread panicked"))?;
    log(&format!("bg-ignore done: {} clips in {:.0} s", pending.len(), t0.elapsed().as_secs_f64()));
    Ok(())
}

/// Ignore mask of a clip's frame, if bg-ignore has run on it.
pub fn ignore_mask(clip: &Path, frame: usize) -> Result<Option<image::GrayImage>> {
    let p = clip.join("gt_ignore").join(frame_name(frame));
    if !p.exists() {
        return Ok(None);
    }
    Ok(Some(image::open(&p).with_context(|| format!("reading {}", p.display()))?.to_luma8()))
}

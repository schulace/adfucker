//! `brandmask seg-pack`: training packs for the stage-1 segmenter (ml/train_segmenter.py).
//!
//! The frames are downscaled on the GPU with the same area-average kernel family the
//! segmenter's input uses, and stored compactly (PNG per frame, concatenated), so a pack is
//! small enough to copy to the Windows ML cache once. Per set, `<out>/<name>/`:
//! - `x.bin`      concatenated PNGs: RGB, the frame area-downscaled to 640x360 (rounded to u8);
//! - `y.bin`      concatenated PNGs: gray, branding coverage of each 640x360 pixel * 250
//!                (0..250): gt_sil | gt_dist, area-averaged; 255 = ignore: pixels without
//!                ground-truth branding that are >= 25% real branding of a movie background
//!                (gt_ignore, brandmask bg-ignore);
//! - `inst.bin`   (`--inst`) concatenated PNGs: gray, the largest gt_inst id in each pixel's block;
//! - `index.json` byte ranges per frame, frame paths, instances [frame, inst, size_px (2560-wide
//!                units), surface, visible_px] and the positive pixel share.
//! Sets must have gt_dist (synth from this branch); 16:9 frames of any size. Overlay clips
//! (`synth --movies`) are composed in memory (movie frames streamed, see
//! brandmask_synth::compose_clip), a clip at a time; nothing full-size is written.
//!
//! With `--prune` (training sets only), once a set's pack is written and verified (sizes, and
//! the first and last frame decode), its clips' image directories (frames, gt_*) are deleted;
//! clip.json, labels.jsonl and DONE stay (synthesis won't regenerate them), plus a PRUNED marker.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Context, Result};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, GrayImage, ImageEncoder, RgbImage};
use rayon::prelude::*;
use serde::Serialize;

use brandmask_core::video::frame_name;
use brandmask_eval::clip_dirs;
use brandmask_gpu::{GpuContext, GpuFrameOps};
use brandmask_synth::{clip_frames, clip_has_images, read_labels};

use crate::bg_ignore::ignore_mask;
use brandmask_synth::scene::SurfaceKind;

const W: u32 = 640;
const H: u32 = 360;

#[derive(Serialize, Default)]
struct Index {
    set: String,
    root: String,
    w: u32,
    h: u32,
    /// per frame: [x offset, x len, y offset, y len, inst offset, inst len]
    ranges: Vec<[u64; 6]>,
    frames: Vec<String>,
    instances: Vec<(usize, u8, f64, &'static str, usize)>,
    positive_frac: f64,
    ignore_frac: f64,
}

fn png(bytes: &[u8], w: u32, h: u32, color: ExtendedColorType) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive).write_image(bytes, w, h, color)?;
    Ok(out)
}

fn surface_name(s: SurfaceKind) -> &'static str {
    match s {
        SurfaceKind::Flat => "flat",
        SurfaceKind::Cylinder => "cylinder",
        SurfaceKind::Cloth => "cloth",
    }
}

struct Item {
    frame: PathBuf,
    clip: PathBuf,
    idx: usize,
    labels: brandmask_synth::FrameLabels,
}

struct Loaded {
    rgb: RgbImage,
    pos: GrayImage,
    /// Real branding in the background (bg-ignore), full size.
    ignore: Option<GrayImage>,
    inst: Option<Vec<u8>>,
}

fn load(it: &Item, rgb: RgbImage, want_inst: bool) -> Result<Loaded> {
    let name = frame_name(it.idx);
    let sil = image::open(it.clip.join("gt_sil").join(&name))?.to_luma8();
    let dist_p = it.clip.join("gt_dist").join(&name);
    ensure!(dist_p.exists(), "{} has no gt_dist (synth it with this branch)", it.clip.display());
    let dist = image::open(dist_p)?.to_luma8();
    let pos = GrayImage::from_fn(sil.width(), sil.height(), |x, y| image::Luma([if sil.get_pixel(x, y)[0] > 0 || dist.get_pixel(x, y)[0] > 0 { 255 } else { 0 }]));
    let ignore = ignore_mask(&it.clip, it.idx)?;
    let inst = if want_inst {
        let g = image::open(it.clip.join("gt_inst").join(&name))?.to_luma8();
        let (sx, sy) = (g.width() / W, g.height() / H);
        let mut v = vec![0u8; (W * H) as usize];
        for y in 0..H {
            for x in 0..W {
                let mut m = 0u8;
                for dy in 0..sy {
                    for dx in 0..sx {
                        m = m.max(g.get_pixel(x * sx + dx, y * sy + dy)[0]);
                    }
                }
                v[(y * W + x) as usize] = m;
            }
        }
        Some(v)
    } else {
        None
    };
    Ok(Loaded { rgb, pos, ignore, inst })
}

const IMAGE_DIRS: [&str; 7] = ["frames", "overlay", "gt_sil", "gt_rule", "gt_inst", "gt_dist", "gt_ignore"];

/// Consecutive whole clips of `items` (which are in clip order) with at least `min` frames.
fn clip_chunks(items: &[Item], min: usize) -> Vec<&[Item]> {
    let mut out = Vec::new();
    let mut start = 0;
    for i in 1..=items.len() {
        let boundary = i == items.len() || items[i].clip != items[i - 1].clip;
        if boundary && (i - start >= min || i == items.len()) {
            out.push(&items[start..i]);
            start = i;
        }
    }
    out
}

/// The chunk's frames, in item order: each clip's frames read or composed once.
fn chunk_frames(chunk: &[Item]) -> Result<Vec<RgbImage>> {
    let mut clips: Vec<(&Path, usize)> = Vec::new();
    for it in chunk {
        match clips.last_mut() {
            Some((c, n)) if *c == it.clip.as_path() => *n = (*n).max(it.idx + 1),
            _ => clips.push((&it.clip, it.idx + 1)),
        }
    }
    let per_clip: Vec<Vec<RgbImage>> = clips.par_iter().map(|(c, n)| clip_frames(c, *n)).collect::<Result<_>>()?;
    let mut out = Vec::with_capacity(chunk.len());
    let mut k = 0;
    let mut per_clip = per_clip.into_iter().map(|v| v.into_iter().map(Some).collect::<Vec<_>>()).collect::<Vec<_>>();
    for (j, it) in chunk.iter().enumerate() {
        if j > 0 && it.clip != chunk[j - 1].clip {
            k += 1;
        }
        out.push(per_clip[k][it.idx].take().ok_or_else(|| anyhow!("{}: frame {} listed twice", it.clip.display(), it.idx))?);
    }
    Ok(out)
}

/// Checks a written pack: file sizes match the index, and the first and last frames decode.
fn verify_pack(dir: &Path, index: &Index) -> Result<()> {
    let last = index.ranges.last().context("empty pack")?;
    ensure!(fs::metadata(dir.join("x.bin"))?.len() == last[0] + last[1], "x.bin size");
    ensure!(fs::metadata(dir.join("y.bin"))?.len() == last[2] + last[3], "y.bin size");
    let x = fs::read(dir.join("x.bin"))?;
    let y = fs::read(dir.join("y.bin"))?;
    for r in [&index.ranges[0], last] {
        let xi = image::load_from_memory(&x[r[0] as usize..(r[0] + r[1]) as usize])?;
        let yi = image::load_from_memory(&y[r[2] as usize..(r[2] + r[3]) as usize])?;
        ensure!(xi.width() == W && xi.height() == H && yi.width() == W && yi.height() == H, "decoded sizes");
    }
    Ok(())
}

/// Deletes a packed clip's image directories; returns the bytes freed.
pub(crate) fn prune_clip(clip: &Path) -> Result<u64> {
    let mut freed = 0;
    for sub in IMAGE_DIRS {
        let d = clip.join(sub);
        if d.is_dir() {
            for e in fs::read_dir(&d)?.filter_map(|e| e.ok()) {
                freed += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
            fs::remove_dir_all(&d)?;
        }
    }
    fs::write(clip.join("PRUNED"), b"image directories deleted after brandmask seg-pack\n")?;
    Ok(freed)
}

pub fn cmd_seg_pack(out: &Path, sets: &[String], want_inst: bool, max_clips: usize, prune: bool, log: &mut dyn FnMut(&str)) -> Result<()> {
    let ctx = Arc::new(GpuContext::new()?);
    let ops = GpuFrameOps::new(ctx.clone());
    log(&format!("seg-pack on {}", ctx.describe()));
    for s in sets {
        let Some((name, root)) = s.split_once('=') else { bail!("--sets entries are NAME=DIR, got {s}") };
        let dir = out.join(name);
        if dir.join("index.json").exists() {
            log(&format!("{name}: already packed"));
            continue;
        }
        fs::create_dir_all(&dir)?;
        let mut clips: Vec<PathBuf> = clip_dirs(Path::new(root))?.into_iter().filter(|c| c.join("DONE").exists()).collect();
        if let Some(c) = clips.iter().find(|c| !clip_has_images(c)) {
            bail!("{} has no frames/ or overlay/ (pruned?)", c.display());
        }
        if max_clips > 0 {
            clips.truncate(max_clips);
        }
        let mut items = Vec::new();
        for c in &clips {
            for l in read_labels(c)? {
                items.push(Item { frame: c.join("frames").join(frame_name(l.frame)), clip: c.clone(), idx: l.frame, labels: l });
            }
        }
        log(&format!("{name}: {} frames from {} clips of {root}", items.len(), clips.len()));
        let mut index = Index { set: name.to_string(), root: root.to_string(), w: W, h: H, ..Default::default() };
        let mut fx = BufWriter::new(File::create(dir.join("x.bin"))?);
        let mut fy = BufWriter::new(File::create(dir.join("y.bin"))?);
        let mut fi = if want_inst { Some(BufWriter::new(File::create(dir.join("inst.bin"))?)) } else { None };
        let (mut ox, mut oy, mut oi) = (0u64, 0u64, 0u64);
        let (mut pos_px, mut tot_px) = (0u64, 0u64);
        let mut done_frames = 0usize;
        for chunk in clip_chunks(&items, 32) {
            let frames = chunk_frames(chunk)?;
            let loaded: Vec<Loaded> = chunk.par_iter().zip(frames).map(|(it, rgb)| load(it, rgb, want_inst)).collect::<Result<_>>()?;
            // GPU: area downscale of the frame (f32 CHW) and of the positive mask (u8)
            let mut small = Vec::new();
            for l in &loaded {
                let rgb = ops.upload_rgb(&l.rgb);
                let pos = ops.upload_gray(&l.pos);
                let mut enc = ops.encoder();
                let chw = ops.rgb_chw(&mut enc, &rgb, W, H, 1.0, 0.0);
                let cov = ops.resample(&mut enc, &pos, 0, 0, pos.w, pos.h, W, H)?;
                let ign = match &l.ignore {
                    Some(m) => {
                        let g = ops.upload_gray(m);
                        Some(ops.resample(&mut enc, &g, 0, 0, g.w, g.h, W, H)?)
                    }
                    None => None,
                };
                ops.submit(enc);
                let v: Vec<f32> = ctx.read_back(&chw, (3 * W * H) as usize)?;
                let ign = ign.map(|g| ops.read_gray(&g)).transpose()?;
                small.push((v, ops.read_gray(&cov)?, ign));
            }
            let encoded: Vec<(Vec<u8>, Vec<u8>, Option<Vec<u8>>, u64)> = small
                .par_iter()
                .zip(&loaded)
                .map(|((v, cov, ign), l)| -> Result<_> {
                    let n = (W * H) as usize;
                    let mut hwc = vec![0u8; 3 * n];
                    for i in 0..n {
                        for c in 0..3 {
                            hwc[3 * i + c] = v[c * n + i].round().clamp(0.0, 255.0) as u8;
                        }
                    }
                    let mut y: Vec<u8> = cov.as_raw().iter().map(|c| ((*c as u32 * 250 + 127) / 255) as u8).collect();
                    if let Some(g) = ign {
                        for (yv, gv) in y.iter_mut().zip(g.as_raw()) {
                            if *yv == 0 && *gv >= 64 {
                                *yv = 255;
                            }
                        }
                    }
                    let pos = y.iter().filter(|c| **c >= 125 && **c <= 250).count() as u64;
                    let xi = png(&hwc, W, H, ExtendedColorType::Rgb8)?;
                    let yi = png(&y, W, H, ExtendedColorType::L8)?;
                    let ii = l.inst.as_ref().map(|i| png(i, W, H, ExtendedColorType::L8)).transpose()?;
                    Ok((xi, yi, ii, pos))
                })
                .collect::<Result<_>>()?;
            for ((it, (xi, yi, ii, pos)), l) in chunk.iter().zip(encoded).zip(&loaded) {
                let k = index.frames.len();
                fx.write_all(&xi)?;
                fy.write_all(&yi)?;
                let (io, il) = match (&mut fi, ii) {
                    (Some(f), Some(b)) => {
                        f.write_all(&b)?;
                        let r = (oi, b.len() as u64);
                        oi += b.len() as u64;
                        r
                    }
                    _ => (0, 0),
                };
                index.ranges.push([ox, xi.len() as u64, oy, yi.len() as u64, io, il]);
                ox += xi.len() as u64;
                oy += yi.len() as u64;
                pos_px += pos;
                tot_px += (W * H) as u64;
                index.frames.push(it.frame.display().to_string());
                let fw = l.rgb.width() as f64;
                for l in &it.labels.instances {
                    index.instances.push((k, l.inst, l.size_px * 2560.0 / fw, surface_name(l.surface), l.visible_px));
                }
            }
            let before = done_frames;
            done_frames += chunk.len();
            if done_frames / 800 != before / 800 {
                log(&format!("  {name}: {}/{} frames", index.frames.len(), items.len()));
            }
        }
        fx.flush()?;
        fy.flush()?;
        if let Some(f) = fi.as_mut() {
            f.flush()?;
        }
        index.positive_frac = pos_px as f64 / tot_px.max(1) as f64;
        ensure!(index.frames.len() == items.len(), "{name}: packed {} of {} frames", index.frames.len(), items.len());
        verify_pack(&dir, &index).with_context(|| format!("verifying pack {}", dir.display()))?;
        fs::write(dir.join("index.json"), serde_json::to_vec(&index)?)?;
        log(&format!("{name}: {} frames, x {:.2} GB, positive {:.3}%", index.frames.len(), ox as f64 / 1e9, 100.0 * index.positive_frac));
        if prune {
            let mut freed = 0;
            for c in &clips {
                freed += prune_clip(c)?;
            }
            log(&format!("{name}: pruned the image dirs of {} clips ({:.1} GB freed)", clips.len(), freed as f64 / 1e9));
        }
    }
    Ok(())
}

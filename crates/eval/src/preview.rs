//! Preview images: frame | predicted mask overlay | correct mask, one PNG per example.
//! Picks the worst-leakage frames, at most one per clip, so problems are visible first.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anyhow::Result;
use image::{imageops, GrayImage, Rgb, RgbImage};

use brandmask_core::video::frame_name;

use crate::FrameScore;

const PANEL_W: u32 = 640;

fn panel(img: &RgbImage) -> RgbImage {
    let h = (img.height() as f64 * PANEL_W as f64 / img.width() as f64).round().max(1.0) as u32;
    imageops::resize(img, PANEL_W, h, imageops::FilterType::Triangle)
}

/// Predicted mask as a red overlay on the frame, with uncovered silhouette pixels in yellow.
fn overlay(frame: &RgbImage, pred: &GrayImage, sil: &GrayImage) -> RgbImage {
    RgbImage::from_fn(frame.width(), frame.height(), |x, y| {
        let f = frame.get_pixel(x, y);
        let a = pred.get_pixel(x, y)[0] as f32 / 255.0 * 0.6;
        let leak = sil.get_pixel(x, y)[0] > 0 && pred.get_pixel(x, y)[0] < 128;
        if leak {
            return Rgb([255, 230, 0]);
        }
        Rgb([(f[0] as f32 * (1.0 - a) + 255.0 * a) as u8, (f[1] as f32 * (1.0 - a)) as u8, (f[2] as f32 * (1.0 - a)) as u8])
    })
}

/// Rule mask in white/grey, visible silhouette in green on top.
fn truth(rule: &GrayImage, sil: &GrayImage) -> RgbImage {
    RgbImage::from_fn(rule.width(), rule.height(), |x, y| {
        if sil.get_pixel(x, y)[0] > 0 {
            Rgb([40, 200, 80])
        } else {
            let v = rule.get_pixel(x, y)[0];
            Rgb([v, v, v])
        }
    })
}

fn hstack(panels: &[RgbImage]) -> RgbImage {
    let h = panels.iter().map(|p| p.height()).max().unwrap_or(1);
    let gap = 6;
    let w = panels.iter().map(|p| p.width()).sum::<u32>() + gap * (panels.len() as u32 - 1);
    let mut out = RgbImage::from_pixel(w, h, Rgb([24, 24, 24]));
    let mut x = 0;
    for p in panels {
        imageops::replace(&mut out, p, x as i64, 0);
        x += p.width() + gap;
    }
    out
}

pub fn write_previews(gt_root: &Path, pred_root: &Path, out: &Path, frames: &[FrameScore], n: usize) -> Result<()> {
    fs::create_dir_all(out)?;
    let mut sorted: Vec<&FrameScore> = frames.iter().collect();
    sorted.sort_by(|a, b| (b.leaked_px as f64 / b.sil_px.max(1) as f64).partial_cmp(&(a.leaked_px as f64 / a.sil_px.max(1) as f64)).unwrap().then(b.sil_px.cmp(&a.sil_px)));
    let mut seen = HashSet::new();
    let mut picked: Vec<&FrameScore> = Vec::new();
    for f in &sorted {
        if picked.len() >= n {
            break;
        }
        if seen.insert(f.clip.clone()) {
            picked.push(f);
        }
    }
    for f in &sorted {
        if picked.len() >= n {
            break;
        }
        if !picked.iter().any(|p| p.clip == f.clip && p.frame == f.frame) {
            picked.push(f);
        }
    }
    let mut index = String::from("# Previews: frame | predicted mask (red; yellow = leaked silhouette px) | correct mask (grey = rule mask, green = visible silhouette)\n\n");
    for (k, f) in picked.iter().enumerate() {
        let name = frame_name(f.frame);
        let g = gt_root.join(&f.clip);
        let frame = image::open(g.join("frames").join(&name))?.to_rgb8();
        let sil = image::open(g.join("gt_sil").join(&name))?.to_luma8();
        let rule = image::open(g.join("gt_rule").join(&name))?.to_luma8();
        let pp = pred_root.join(&f.clip).join("masks").join(&name);
        let pred = if pp.exists() { image::open(pp)?.to_luma8() } else { GrayImage::new(frame.width(), frame.height()) };
        let img = hstack(&[panel(&frame), panel(&overlay(&frame, &pred, &sil)), panel(&truth(&rule, &sil))]);
        let file = format!("preview_{k}.png");
        img.save(out.join(&file))?;
        let _ = writeln!(index, "- `{file}`: {} frame {} — leakage {:.2}% ({} / {} px)", f.clip, f.frame, 100.0 * f.leaked_px as f64 / f.sil_px.max(1) as f64, f.leaked_px, f.sil_px);
    }
    fs::write(out.join("index.md"), index)?;
    Ok(())
}

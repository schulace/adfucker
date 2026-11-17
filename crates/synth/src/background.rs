//! Background sources. Real CC0/permissive stock footage comes in as PNG frame directories
//! (see scripts/fetch_test_footage.sh); the procedural background lets everything run now.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Result};
use image::{Rgb, RgbImage};

use brandmask_core::rng::Rng;

pub trait Background: Send + Sync {
    /// Frame `idx` of the clip, `w`x`h`.
    fn frame(&self, idx: usize, w: u32, h: u32) -> Result<RgbImage>;
    fn name(&self) -> String;
}

/// Smooth gradients, blocks and text-like bars on a slowly panning canvas. Deliberately
/// contains logo-ish clutter (bars, discs) as natural hard negatives.
pub struct ProceduralBackground {
    canvas: RgbImage,
    pan: (f64, f64),
    seed: u64,
}

impl ProceduralBackground {
    pub fn new(seed: u64, w: u32, h: u32) -> Self {
        let mut rng = Rng::new(seed);
        let (cw, ch) = ((w as f64 * 1.3) as u32, (h as f64 * 1.3) as u32);
        let c0 = [rng.range(30.0, 220.0), rng.range(30.0, 220.0), rng.range(30.0, 220.0)];
        let c1 = [rng.range(30.0, 220.0), rng.range(30.0, 220.0), rng.range(30.0, 220.0)];
        let ang = rng.range(0.0, 6.28);
        let (sa, ca) = ang.sin_cos();
        let mut canvas = RgbImage::from_fn(cw, ch, |x, y| {
            let t = ((x as f64 * ca + y as f64 * sa) / (cw.max(ch) as f64)).clamp(-1.0, 1.0) * 0.5 + 0.5;
            Rgb([(c0[0] * (1.0 - t) + c1[0] * t) as u8, (c0[1] * (1.0 - t) + c1[1] * t) as u8, (c0[2] * (1.0 - t) + c1[2] * t) as u8])
        });
        let n_blocks = 40 + rng.below(40);
        for _ in 0..n_blocks {
            let bw = rng.log_uniform(8.0, cw as f64 * 0.3) as u32;
            let bh = rng.log_uniform(8.0, ch as f64 * 0.3) as u32;
            let x0 = rng.below(cw as usize) as u32;
            let y0 = rng.below(ch as usize) as u32;
            let col = Rgb([rng.below(256) as u8, rng.below(256) as u8, rng.below(256) as u8]);
            let disc = rng.chance(0.3);
            for y in y0..(y0 + bh).min(ch) {
                for x in x0..(x0 + bw).min(cw) {
                    if disc {
                        let dx = (x as f64 - x0 as f64 - bw as f64 / 2.0) / (bw as f64 / 2.0);
                        let dy = (y as f64 - y0 as f64 - bh as f64 / 2.0) / (bh as f64 / 2.0);
                        if dx * dx + dy * dy > 1.0 {
                            continue;
                        }
                    }
                    canvas.put_pixel(x, y, col);
                }
            }
        }
        // "Text" lines: rows of small bars.
        for _ in 0..(5 + rng.below(10)) {
            let y0 = rng.below(ch as usize) as u32;
            let gh = rng.range(6.0, 30.0) as u32;
            let mut x = rng.below(cw as usize) as u32;
            let col = Rgb([rng.below(256) as u8, rng.below(256) as u8, rng.below(256) as u8]);
            for _ in 0..(5 + rng.below(25)) {
                let gw = (gh as f64 * rng.range(0.3, 0.8)) as u32;
                for yy in y0..(y0 + gh).min(ch) {
                    for xx in x..(x + gw).min(cw) {
                        canvas.put_pixel(xx, yy, col);
                    }
                }
                x += gw + (gh as f64 * rng.range(0.15, 0.4)) as u32;
            }
        }
        let pan = (rng.range(-0.15, 0.15), rng.range(-0.1, 0.1));
        ProceduralBackground { canvas, pan, seed }
    }
}

impl Background for ProceduralBackground {
    fn frame(&self, idx: usize, w: u32, h: u32) -> Result<RgbImage> {
        let (cw, ch) = self.canvas.dimensions();
        let t = idx as f64 / 60.0;
        let ox = ((cw - w) as f64 * (0.5 + self.pan.0 * t)).clamp(0.0, (cw - w) as f64) as u32;
        let oy = ((ch - h) as f64 * (0.5 + self.pan.1 * t)).clamp(0.0, (ch - h) as f64) as u32;
        let mut img = image::imageops::crop_imm(&self.canvas, ox, oy, w, h).to_image();
        // Sensor noise, different per frame.
        let mut rng = Rng::derive(self.seed, idx as u64 + 1);
        for p in img.pixels_mut() {
            let n = rng.normal() * 2.0;
            for c in 0..3 {
                p[c] = (p[c] as f64 + n).clamp(0.0, 255.0) as u8;
            }
        }
        Ok(img)
    }
    fn name(&self) -> String {
        format!("procedural:{}", self.seed)
    }
}

/// A directory of PNG frames (decoded stock footage). Frames loop; resized by centre crop.
pub struct FrameDirBackground {
    files: Vec<PathBuf>,
    dir: PathBuf,
}

impl FrameDirBackground {
    pub fn open(dir: &Path) -> Result<Self> {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().map(|e| e == "png" || e == "jpg").unwrap_or(false)).collect();
        files.sort();
        if files.is_empty() {
            return Err(anyhow!("no frames in {}", dir.display()));
        }
        Ok(FrameDirBackground { files, dir: dir.to_path_buf() })
    }
}

pub fn cover_resize(img: &RgbImage, w: u32, h: u32) -> RgbImage {
    let s = (w as f64 / img.width() as f64).max(h as f64 / img.height() as f64);
    let (rw, rh) = (((img.width() as f64 * s).ceil() as u32).max(w), ((img.height() as f64 * s).ceil() as u32).max(h));
    let r = image::imageops::resize(img, rw, rh, image::imageops::FilterType::Triangle);
    image::imageops::crop_imm(&r, (rw - w) / 2, (rh - h) / 2, w, h).to_image()
}

impl Background for FrameDirBackground {
    fn frame(&self, idx: usize, w: u32, h: u32) -> Result<RgbImage> {
        let p = &self.files[idx % self.files.len()];
        Ok(cover_resize(&image::open(p)?.to_rgb8(), w, h))
    }
    fn name(&self) -> String {
        format!("frames:{}", self.dir.display())
    }
}

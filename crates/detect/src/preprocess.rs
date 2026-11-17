//! Frame preprocessing helpers: the GPU shape pyramid, the CPU downscale (still used by the
//! CPU ORB pyramid), and the rolling native-resolution tile scheduler that lets small logos be
//! found without running full-res detection every frame. Frame-level grayscale, crops, CLAHE
//! and downscales run on the GPU (brandmask_gpu::frame).

use anyhow::Result;
use image::GrayImage;
use rayon::prelude::*;

use brandmask_gpu::wgpu;
use brandmask_gpu::{GpuFrameOps, GpuGray};

use brandmask_core::raster::{bilinear_f32, blur_gray};

/// `GrayImage::from_fn`, one row per rayon task.
fn par_from_fn(w: u32, h: u32, f: impl Fn(u32, u32) -> u8 + Sync) -> GrayImage {
    let mut raw = vec![0u8; (w * h) as usize];
    raw.par_chunks_mut(w.max(1) as usize).enumerate().for_each(|(y, row)| {
        for (x, p) in row.iter_mut().enumerate() {
            *p = f(x as u32, y as u32);
        }
    });
    GrayImage::from_raw(w, h, raw).expect("w x h buffer")
}

/// Downscale by an arbitrary factor >= 1 (box pre-blur + bilinear).
pub fn downscale(img: &GrayImage, factor: f64) -> GrayImage {
    if factor <= 1.0 {
        return img.clone();
    }
    let r = ((factor - 1.0) * 0.5).round() as usize;
    let src = if r > 0 { blur_gray(img, r) } else { img.clone() };
    let (sw, sh) = (src.width() as usize, src.height() as usize);
    let data: Vec<f32> = src.as_raw().par_iter().map(|&v| v as f32).collect();
    let w = ((sw as f64 / factor).round() as u32).max(1);
    let h = ((sh as f64 / factor).round() as u32).max(1);
    par_from_fn(w, h, |x, y| {
        let v = bilinear_f32(&data, sw, sh, (x as f64 + 0.5) * factor - 0.5, (y as f64 + 0.5) * factor - 0.5);
        v.round().clamp(0.0, 255.0) as u8
    })
}


/// Shape-matcher pyramid on the GPU: `base` and then `step` smaller per level, while the
/// shorter side stays >= `min_side` (`base` is always level 0). Area downscale per level.
pub fn gpu_pyramid(ops: &GpuFrameOps, enc: &mut wgpu::CommandEncoder, base: GpuGray, step: f64, min_side: u32) -> Result<Vec<GpuGray>> {
    let mut levels = vec![base];
    loop {
        let cur = &levels[levels.len() - 1];
        let (nw, nh) = (((cur.w as f64 / step).round() as u32).max(1), ((cur.h as f64 / step).round() as u32).max(1));
        if nw.min(nh) < min_side {
            break;
        }
        let next = ops.resample(enc, cur, 0, 0, cur.w, cur.h, nw, nh)?;
        levels.push(next);
    }
    Ok(levels)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tile {
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
}

fn tile_starts(len: u32, tile: u32, step: u32) -> Vec<u32> {
    if len <= tile {
        return vec![0];
    }
    let mut v = Vec::new();
    let mut x = 0;
    loop {
        let s = x.min(len - tile);
        v.push(s);
        if s == len - tile {
            break;
        }
        x += step;
    }
    v
}

/// Rolling scheduler of overlapping native-resolution tiles (PLAN.md per-frame step 1).
#[derive(Clone, Debug)]
pub struct TileScheduler {
    pub tiles: Vec<Tile>,
    next: usize,
}

impl TileScheduler {
    pub fn new(frame_w: u32, frame_h: u32, tile: u32, overlap: u32) -> Self {
        let step = tile.saturating_sub(overlap).max(1);
        let mut tiles = Vec::new();
        let xs = tile_starts(frame_w, tile, step);
        let ys = tile_starts(frame_h, tile, step);
        for &y in &ys {
            for &x in &xs {
                tiles.push(Tile { x0: x, y0: y, w: tile.min(frame_w), h: tile.min(frame_h) });
            }
        }
        TileScheduler { tiles, next: 0 }
    }

    pub fn next_tile(&mut self) -> Tile {
        let t = self.tiles[self.next % self.tiles.len()];
        self.next += 1;
        t
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_frame() {
        let s = TileScheduler::new(2560, 1440, 1024, 128);
        let last = s.tiles.last().unwrap();
        assert_eq!(last.x0 + last.w, 2560);
        assert_eq!(last.y0 + last.h, 1440);
        assert_eq!(s.tiles.len(), 3 * 2);
    }
}

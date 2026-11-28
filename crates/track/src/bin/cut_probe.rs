//! Calibration of the scene-cut detector ([`brandmask_track::CutDetector`]): every consecutive
//! frame pair's change, its blocks, and whether the detector calls it a cut.
//!
//! Usage: ffmpeg -i video.mp4 -vf scale=640:360,format=gray -f rawvideo - | cut_probe 640 360 [raw]
//! Prints `frame=N change=.. cut=0|1` per step (frame = the later frame of the pair). With `raw`,
//! writes per step the frame, `|`, then every block as mad,mad_zero,contrast (the block's mean
//! absolute deviation in the earlier frame); scripts/scenecut_calib.ts reads it.

use std::io::{Read, Write as _};
use std::sync::Arc;

use anyhow::{Context as _, Result};
use brandmask_gpu::{GpuBlockMatcher, GpuContext, GpuFrameOps};
use brandmask_track::{CutConfig, CutDetector};
use image::GrayImage;

fn main() -> Result<()> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let w: u32 = v.first().context("width")?.parse()?;
    let h: u32 = v.get(1).context("height")?.parse()?;
    let ctx = Arc::new(GpuContext::new()?);
    let ops = GpuFrameOps::new(ctx.clone());
    let block = GpuBlockMatcher::new(ctx);
    let mut det = CutDetector::new(CutConfig::default());
    let boxes = det.blocks(w, h);
    let mut stdin = std::io::stdin().lock();
    let mut buf = vec![0u8; (w * h) as usize];
    let mut prev = None;
    let mut frame = 0usize;
    let mut raw = v.get(2).map(std::fs::File::create).transpose()?.map(std::io::BufWriter::new);
    while stdin.read_exact(&mut buf).is_ok() {
        let img = GrayImage::from_raw(w, h, buf.clone()).unwrap();
        let gray = ops.upload_gray(&img);
        if let Some((pimg, pgray)) = &prev {
            let m = block.match_boxes(pgray, &gray, &boxes, det.cfg.radius)?;
            let change = CutDetector::change(&m);
            println!("frame={frame} change={change:.2} cut={}", det.step(change) as u8);
            if let Some(raw) = &mut raw {
                let blk: Vec<String> = m.iter().zip(&boxes).map(|(m, b)| format!("{:.2},{:.2},{:.2}", m.mad, m.mad_zero, contrast(pimg, b))).collect();
                writeln!(raw, "{frame} | {}", blk.join(" "))?;
            }
        }
        prev = Some((img, gray));
        frame += 1;
    }
    Ok(())
}

/// Mean absolute deviation from the mean over a box.
fn contrast(img: &GrayImage, b: &[u32; 4]) -> f64 {
    let px: Vec<f64> = (b[1]..b[3]).flat_map(|y| (b[0]..b[2]).map(move |x| (x, y))).map(|(x, y)| img.get_pixel(x, y)[0] as f64).collect();
    let m = px.iter().sum::<f64>() / px.len() as f64;
    px.iter().map(|p| (p - m).abs()).sum::<f64>() / px.len() as f64
}

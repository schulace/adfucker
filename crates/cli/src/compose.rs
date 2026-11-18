//! `brandmask compose`: the finished frames of one overlay clip (`synth --movies`) as a
//! YUV4MPEG2 stream on stdout (4:4:4, BT.709, full range), composed in memory with the movie
//! frames streamed by ffmpeg, e.g.
//!     brandmask compose --clip data/synth/mv_val/clip_0003 | brandmask run2 --input - --out ...
//! Nothing is written to disk.

use std::io::{self, BufWriter, Write};
use std::path::Path;

use anyhow::{ensure, Result};
use image::RgbImage;

use brandmask_synth::{compose_clip, read_labels};

/// BT.709 full-range Y, Cb, Cr planes of `img`.
fn yuv444(img: &RgbImage) -> [Vec<u8>; 3] {
    let n = (img.width() * img.height()) as usize;
    let (mut y, mut u, mut v) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for p in img.pixels() {
        let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
        let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        y.push(l.round().clamp(0.0, 255.0) as u8);
        u.push(((b - l) / 1.8556 + 128.0).round().clamp(0.0, 255.0) as u8);
        v.push(((r - l) / 1.5748 + 128.0).round().clamp(0.0, 255.0) as u8);
    }
    [y, u, v]
}

pub fn cmd_compose(clip: &Path, fps: f64, log: &mut dyn FnMut(&str)) -> Result<()> {
    let n = read_labels(clip)?.len();
    let frames = compose_clip(clip)?;
    ensure!(frames.len() == n, "{}: composed {} frames, labels have {n}", clip.display(), frames.len());
    let Some(first) = frames.first() else { return Ok(()) };
    let mut out = BufWriter::with_capacity(1 << 22, io::stdout().lock());
    let (num, den) = ((fps * 1000.0).round() as u64, 1000);
    writeln!(out, "YUV4MPEG2 W{} H{} F{num}:{den} Ip A1:1 C444 XCOLORRANGE=FULL", first.width(), first.height())?;
    for f in &frames {
        out.write_all(b"FRAME\n")?;
        for plane in yuv444(f) {
            out.write_all(&plane)?;
        }
    }
    out.flush()?;
    log(&format!("compose: {} frames of {} to stdout", frames.len(), clip.display()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn grey_maps_to_neutral_chroma_and_white_to_full_luma() {
        let img = RgbImage::from_fn(2, 1, |x, _| if x == 0 { Rgb([128, 128, 128]) } else { Rgb([255, 255, 255]) });
        let [y, u, v] = yuv444(&img);
        assert_eq!((y[0], u[0], v[0]), (128, 128, 128));
        assert_eq!((y[1], u[1], v[1]), (255, 128, 128));
    }
}

//! Frame I/O behind traits: PNG directories (always available) and an ffmpeg subprocess
//! backend (needs the `ffmpeg`/`ffprobe` binaries; errors clearly when they are missing).

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use anyhow::{anyhow, bail, Context, Result};
use image::RgbImage;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub frames: Option<usize>,
}

pub trait VideoSource {
    fn info(&self) -> VideoInfo;
    fn next_frame(&mut self) -> Result<Option<RgbImage>>;
}

pub trait VideoSink {
    fn write(&mut self, frame: &RgbImage) -> Result<()>;
    fn finish(self: Box<Self>) -> Result<()>;
}

pub fn ffmpeg_available() -> bool {
    Command::new("ffmpeg").arg("-version").stdout(Stdio::null()).stderr(Stdio::null()).status().map(|s| s.success()).unwrap_or(false)
}

fn require_ffmpeg() -> Result<()> {
    if ffmpeg_available() {
        Ok(())
    } else {
        bail!("ffmpeg not found on PATH. Install it (sudo apt install ffmpeg) or use a directory of PNG frames instead")
    }
}

pub fn frame_name(i: usize) -> String {
    format!("{i:06}.png")
}

// ---------------------------------------------------------------- PNG directories

pub struct PngDirSource {
    files: Vec<PathBuf>,
    next: usize,
    info: VideoInfo,
}

impl PngDirSource {
    pub fn open(dir: &Path, fps: f64) -> Result<Self> {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .with_context(|| format!("reading {}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|e| e == "png").unwrap_or(false))
            .collect();
        files.sort();
        let first = files.first().ok_or_else(|| anyhow!("no .png frames in {}", dir.display()))?;
        let (width, height) = image::image_dimensions(first)?;
        let frames = Some(files.len());
        Ok(PngDirSource { files, next: 0, info: VideoInfo { width, height, fps, frames } })
    }
}

impl VideoSource for PngDirSource {
    fn info(&self) -> VideoInfo {
        self.info
    }
    fn next_frame(&mut self) -> Result<Option<RgbImage>> {
        let Some(p) = self.files.get(self.next) else { return Ok(None) };
        self.next += 1;
        Ok(Some(image::open(p).with_context(|| format!("decoding {}", p.display()))?.to_rgb8()))
    }
}

pub struct PngDirSink {
    dir: PathBuf,
    next: usize,
}

impl PngDirSink {
    pub fn create(dir: &Path) -> Result<Self> {
        fs::create_dir_all(dir)?;
        Ok(PngDirSink { dir: dir.to_path_buf(), next: 0 })
    }
}

impl VideoSink for PngDirSink {
    fn write(&mut self, frame: &RgbImage) -> Result<()> {
        frame.save(self.dir.join(frame_name(self.next)))?;
        self.next += 1;
        Ok(())
    }
    fn finish(self: Box<Self>) -> Result<()> {
        Ok(())
    }
}

// ---------------------------------------------------------------- ffmpeg

pub fn probe(path: &Path) -> Result<VideoInfo> {
    require_ffmpeg()?;
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=width,height,r_frame_rate,nb_read_packets", "-of", "csv=p=0"])
        .arg(path)
        .output()
        .context("running ffprobe")?;
    if !out.status.success() {
        bail!("ffprobe failed on {}: {}", path.display(), String::from_utf8_lossy(&out.stderr));
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let parts: Vec<&str> = s.trim().split(',').collect();
    if parts.len() < 3 {
        bail!("unexpected ffprobe output: {s}");
    }
    let width: u32 = parts[0].parse()?;
    let height: u32 = parts[1].parse()?;
    let fps = match parts[2].split_once('/') {
        Some((a, b)) => a.parse::<f64>()? / b.parse::<f64>()?.max(1e-9),
        None => parts[2].parse()?,
    };
    let frames = parts.get(3).and_then(|v| v.parse().ok());
    Ok(VideoInfo { width, height, fps, frames })
}

pub struct FfmpegSource {
    child: Child,
    stdout: ChildStdout,
    info: VideoInfo,
}

impl FfmpegSource {
    pub fn open(path: &Path) -> Result<Self> {
        let info = probe(path)?;
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            .stdout(Stdio::piped())
            .stdin(Stdio::null())
            .spawn()
            .context("spawning ffmpeg decoder")?;
        let stdout = child.stdout.take().ok_or_else(|| anyhow!("no ffmpeg stdout"))?;
        Ok(FfmpegSource { child, stdout, info })
    }
}

impl VideoSource for FfmpegSource {
    fn info(&self) -> VideoInfo {
        self.info
    }
    fn next_frame(&mut self) -> Result<Option<RgbImage>> {
        let n = (self.info.width * self.info.height * 3) as usize;
        let mut buf = vec![0u8; n];
        let mut read = 0;
        while read < n {
            let k = self.stdout.read(&mut buf[read..])?;
            if k == 0 {
                break;
            }
            read += k;
        }
        if read < n {
            let _ = self.child.wait();
            return Ok(None);
        }
        Ok(RgbImage::from_raw(self.info.width, self.info.height, buf))
    }
}

pub struct FfmpegSink {
    child: Child,
    stdin: Option<ChildStdin>,
}

impl FfmpegSink {
    /// H.264 (libx264) at constant quality `crf`, preset `medium`.
    pub fn create(path: &Path, width: u32, height: u32, fps: f64, crf: u32) -> Result<Self> {
        FfmpegSink::create_with_preset(path, width, height, fps, crf, "medium")
    }

    /// H.264 (libx264) at constant quality `crf` and the given x264 `preset`.
    pub fn create_with_preset(path: &Path, width: u32, height: u32, fps: f64, crf: u32, preset: &str) -> Result<Self> {
        require_ffmpeg()?;
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s"])
            .arg(format!("{width}x{height}"))
            .arg("-r")
            .arg(format!("{fps}"))
            .args(["-i", "-", "-c:v", "libx264", "-preset", preset, "-pix_fmt", "yuv420p", "-crf"])
            .arg(crf.to_string())
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .context("spawning ffmpeg encoder")?;
        let stdin = child.stdin.take();
        Ok(FfmpegSink { child, stdin })
    }
}

impl VideoSink for FfmpegSink {
    fn write(&mut self, frame: &RgbImage) -> Result<()> {
        self.stdin.as_mut().ok_or_else(|| anyhow!("encoder closed"))?.write_all(frame.as_raw())?;
        Ok(())
    }
    fn finish(mut self: Box<Self>) -> Result<()> {
        drop(self.stdin.take());
        let st = self.child.wait()?;
        if !st.success() {
            bail!("ffmpeg encoder exited with {st}");
        }
        Ok(())
    }
}

/// Open a directory of PNGs or (via ffmpeg) a video file.
pub fn open_source(path: &Path, fps_for_png: f64) -> Result<Box<dyn VideoSource>> {
    if path.is_dir() {
        Ok(Box::new(PngDirSource::open(path, fps_for_png)?))
    } else {
        Ok(Box::new(FfmpegSource::open(path)?))
    }
}

/// H.264 encode -> decode round trip, used by synth to add realistic compression artefacts.
pub fn h264_roundtrip(frames: &[RgbImage], fps: f64, crf: u32, tmp_dir: &Path) -> Result<Vec<RgbImage>> {
    h264_roundtrip_preset(frames, fps, crf, "medium", tmp_dir)
}

/// [`h264_roundtrip`] with an explicit x264 `preset` (faster presets keep the quality set by
/// `crf` but compress less efficiently).
pub fn h264_roundtrip_preset(frames: &[RgbImage], fps: f64, crf: u32, preset: &str, tmp_dir: &Path) -> Result<Vec<RgbImage>> {
    let Some(first) = frames.first() else { return Ok(Vec::new()) };
    fs::create_dir_all(tmp_dir)?;
    let path = tmp_dir.join("roundtrip.mp4");
    let mut sink = Box::new(FfmpegSink::create_with_preset(&path, first.width(), first.height(), fps, crf, preset)?);
    for f in frames {
        sink.write(f)?;
    }
    sink.finish()?;
    let mut src = FfmpegSource::open(&path)?;
    let mut out = Vec::with_capacity(frames.len());
    while let Some(f) = src.next_frame()? {
        out.push(f);
    }
    let _ = fs::remove_file(&path);
    if out.len() != frames.len() {
        bail!("h264 round trip returned {} frames, expected {}", out.len(), frames.len());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use std::env;
    use std::process;

    #[test]
    fn ffmpeg_roundtrip_and_png_dir_io() {
        let dir = env::temp_dir().join(format!("bm-video-{}", process::id()));
        let frames: Vec<RgbImage> = (0..6).map(|k| RgbImage::from_fn(64, 48, |x, y| Rgb([(x * 4) as u8, (y * 5) as u8, (k * 40) as u8]))).collect();
        let mut sink = PngDirSink::create(&dir.join("png")).unwrap();
        for f in &frames {
            sink.write(f).unwrap();
        }
        let mut src = PngDirSource::open(&dir.join("png"), 30.0).unwrap();
        assert_eq!(src.info().frames, Some(6));
        assert_eq!(src.next_frame().unwrap().unwrap(), frames[0]);
        if !ffmpeg_available() {
            eprintln!("ffmpeg not installed; skipping H.264 round trip");
            return;
        }
        let back = h264_roundtrip(&frames, 30.0, 18, &dir).unwrap();
        assert_eq!(back.len(), 6);
        let err: f64 = back[3].pixels().zip(frames[3].pixels()).map(|(a, b)| (a[0] as f64 - b[0] as f64).abs()).sum::<f64>() / (64.0 * 48.0);
        assert!(err < 8.0, "mean abs error {err}");
        let _ = fs::remove_dir_all(dir);
    }
}

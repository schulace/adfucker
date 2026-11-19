//! Frame I/O behind traits. Sources deliver raw frames in their native pixel format (see
//! [`crate::frame`]); conversion to RGB happens on the GPU (`GpuFrameOps::upload_frame`).
//!
//! Sources ([`open_source`] picks one from the input path):
//!
//! - [`PngDirSource`]: a directory of numbered PNGs (`Rgb8`).
//! - [`FfmpegSource`]: any video ffmpeg decodes, piped as raw frames in the stream's own
//!   YUV layout where possible (yuv420p -> `I420`, nv12, yuv444p, gray, packed RGB), so the
//!   decoder does no colour conversion; other layouts fall back to ffmpeg's rgb24.
//! - [`RawSource`]: headerless raw frames from a file or stdin, described by a [`RawSpec`]
//!   (`WxH:format[:fps]`, e.g. `2560x1440:nv12:30`).
//! - [`Y4mSource`]: YUV4MPEG2 (`.y4m`, or stdin without a raw spec).
//! - [`FrameChannelSource`]: frames pushed from another thread of the embedding
//!   application (decoder or capture callback) through a [`FrameSender`].
//!
//! [`VideoSource::read_frame`] fills a caller-owned [`Frame`], reusing its buffer, so a
//! steady stream allocates nothing per frame.
//!
//! # Pushing frames from an application
//!
//! ```
//! use std::thread;
//! use brandmask_core::frame::{Frame, PixelFormat, YuvColor};
//! use brandmask_core::video::{frame_channel, VideoInfo, VideoSource};
//!
//! let info = VideoInfo { width: 64, height: 32, fps: 30.0, frames: None };
//! // At most 4 frames queued: push_frame blocks while the pipeline is behind.
//! let (tx, mut source) = frame_channel(info, 4);
//! let producer = thread::spawn(move || {
//!     for i in 0..3u8 {
//!         // Reuse a buffer the consumer is done with, if any.
//!         let mut f = tx.recycled_frame().unwrap_or_default();
//!         f.reset(64, 32, PixelFormat::Nv12);
//!         f.color = YuvColor::BT709_LIMITED;
//!         f.data_mut().fill(16 + i); // copy the decoder's planes in here
//!         tx.push_frame(f).unwrap();
//!     }
//!     // Dropping the sender ends the stream.
//! });
//! // The pipeline side (e.g. `Runner::run_source` in the cli crate) pulls frames in order.
//! let mut frame = Frame::default();
//! let mut n = 0;
//! while source.read_frame(&mut frame).unwrap() {
//!     assert_eq!(frame.view().unwrap().planes()[0].data[0], 16 + n);
//!     n += 1;
//! }
//! producer.join().unwrap();
//! assert_eq!(n, 3);
//! ```

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::mem;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::str::FromStr;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};

use anyhow::{anyhow, bail, ensure, Context, Result};
use image::RgbImage;

use crate::frame::{Frame, PixelFormat, YuvColor, YuvMatrix, YuvRange};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    /// 0 when the input carries no frame rate.
    pub fps: f64,
    pub frames: Option<usize>,
}

pub trait VideoSource: Send {
    fn info(&self) -> VideoInfo;
    /// Fills `frame` with the next frame in the source's native format, reusing its buffer
    /// where the source can (any `Frame`, e.g. `Frame::default()`, is accepted). Returns
    /// false at the end of the stream.
    fn read_frame(&mut self, frame: &mut Frame) -> Result<bool>;
}

pub trait VideoSink: Send {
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

/// `-` means stdin.
pub fn is_stdin(path: &Path) -> bool {
    path.as_os_str() == "-"
}

/// Reads until `buf` is full or the reader ends; returns the bytes read.
fn read_full(r: &mut dyn Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut read = 0;
    while read < buf.len() {
        match r.read(&mut buf[read..]) {
            Ok(0) => break,
            Ok(k) => read += k,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(read)
}

/// Fills `frame` (re-shaped to `w` x `h` `format`, packed planes) from `r`. False on a clean
/// end of stream; an error on a partial frame.
fn read_packed_frame(r: &mut dyn Read, frame: &mut Frame, w: u32, h: u32, format: PixelFormat, what: &str) -> Result<bool> {
    frame.reset(w, h, format);
    let buf = frame.data_mut();
    let n = read_full(r, buf).with_context(|| format!("reading {what}"))?;
    if n == 0 {
        return Ok(false);
    }
    ensure!(n == buf.len(), "{what}: truncated frame ({n} of {} bytes)", buf.len());
    Ok(true)
}

/// "30", "29.97" or "30000/1001".
fn parse_rate(s: &str) -> Result<f64> {
    let v = match s.split_once(['/', ':']) {
        Some((a, b)) => {
            let (a, b): (f64, f64) = (a.trim().parse()?, b.trim().parse()?);
            ensure!(b > 0.0, "frame rate {s:?}: zero denominator");
            a / b
        }
        None => s.trim().parse()?,
    };
    ensure!(v.is_finite() && v > 0.0, "frame rate {s:?} must be positive");
    Ok(v)
}

fn pts(index: u64, fps: f64) -> Option<f64> {
    (fps > 0.0).then(|| index as f64 / fps)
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
    /// PNG decoding allocates the image anyway; it is moved into `frame` (no copy).
    fn read_frame(&mut self, frame: &mut Frame) -> Result<bool> {
        let Some(p) = self.files.get(self.next) else { return Ok(false) };
        let img = image::open(p).with_context(|| format!("decoding {}", p.display()))?.to_rgb8();
        *frame = Frame::from_rgb_image(img);
        frame.index = self.next as u64;
        frame.pts = pts(frame.index, self.info.fps);
        self.next += 1;
        Ok(true)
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

/// What ffprobe says about the first video stream.
#[derive(Clone, Debug)]
pub struct StreamProbe {
    pub info: VideoInfo,
    /// ffmpeg pixel format name (e.g. `yuv420p`).
    pub pix_fmt: String,
    /// ffmpeg colour matrix tag (`bt709`, `smpte170m`, ...; `unknown` when untagged).
    pub color_space: String,
    /// `tv`, `pc` or `unknown`.
    pub color_range: String,
}

impl StreamProbe {
    /// The colour from the stream's tags, falling back to [`YuvColor::guess_for_height`];
    /// `yuvj*` formats are full range.
    pub fn color(&self) -> YuvColor {
        let guess = YuvColor::guess_for_height(self.info.height);
        let matrix = self.color_space.parse::<YuvMatrix>().unwrap_or(guess.matrix);
        let range = if self.color_range == "pc" || self.pix_fmt.starts_with("yuvj") { YuvRange::Full } else { YuvRange::Limited };
        YuvColor { matrix, range }
    }

    /// The raw format to ask ffmpeg for: the stream's own layout when the GPU converter
    /// handles it (no conversion in ffmpeg), else `None` (use rgb24).
    pub fn native_format(&self) -> Option<PixelFormat> {
        let f = match self.pix_fmt.as_str() {
            "yuv420p" | "yuvj420p" => PixelFormat::I420,
            "yuv444p" | "yuvj444p" => PixelFormat::I444,
            "nv12" => PixelFormat::Nv12,
            "gray" => PixelFormat::Gray8,
            "rgb24" => PixelFormat::Rgb8,
            "bgr24" => PixelFormat::Bgr8,
            "rgba" => PixelFormat::Rgba8,
            "bgra" => PixelFormat::Bgra8,
            _ => return None,
        };
        let odd = self.info.width % 2 == 1 || self.info.height % 2 == 1;
        (!(f.is_420() && odd)).then_some(f)
    }
}

pub fn probe_stream(path: &Path) -> Result<StreamProbe> {
    require_ffmpeg()?;
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=width,height,r_frame_rate,nb_read_packets,pix_fmt,color_space,color_range", "-of", "default=noprint_wrappers=1"])
        .arg(path)
        .output()
        .context("running ffprobe")?;
    if !out.status.success() {
        bail!("ffprobe failed on {}: {}", path.display(), String::from_utf8_lossy(&out.stderr));
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let field = |k: &str| s.lines().find_map(|l| l.strip_prefix(k).and_then(|v| v.strip_prefix('='))).map(str::trim);
    let need = |k: &str| field(k).ok_or_else(|| anyhow!("ffprobe output has no {k}: {s}"));
    let width: u32 = need("width")?.parse()?;
    let height: u32 = need("height")?.parse()?;
    let fps = parse_rate(need("r_frame_rate")?).unwrap_or(0.0);
    let frames = field("nb_read_packets").and_then(|v| v.parse().ok());
    Ok(StreamProbe {
        info: VideoInfo { width, height, fps, frames },
        pix_fmt: field("pix_fmt").unwrap_or("unknown").to_string(),
        color_space: field("color_space").unwrap_or("unknown").to_string(),
        color_range: field("color_range").unwrap_or("unknown").to_string(),
    })
}

pub fn probe(path: &Path) -> Result<VideoInfo> {
    Ok(probe_stream(path)?.info)
}

/// What [`FfmpegSource`] asks ffmpeg to output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FfmpegOutput {
    /// The stream's own layout when the GPU converter handles it, else rgb24.
    #[default]
    Native,
    /// Always rgb24 (ffmpeg converts on the CPU; the old behaviour).
    Rgb24,
}

pub struct FfmpegSource {
    child: Child,
    stdout: ChildStdout,
    info: VideoInfo,
    format: PixelFormat,
    color: YuvColor,
    next: u64,
}

impl FfmpegSource {
    /// Native output (see [`FfmpegOutput::Native`]) with the stream's tagged colour.
    pub fn open(path: &Path) -> Result<Self> {
        FfmpegSource::open_with(path, FfmpegOutput::Native, None, None)
    }

    /// `matrix` / `range` override the stream's tags (YUV outputs only).
    pub fn open_with(path: &Path, output: FfmpegOutput, matrix: Option<YuvMatrix>, range: Option<YuvRange>) -> Result<Self> {
        let probe = probe_stream(path)?;
        let format = match output {
            FfmpegOutput::Native => probe.native_format().unwrap_or(PixelFormat::Rgb8),
            FfmpegOutput::Rgb24 => PixelFormat::Rgb8,
        };
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-f", "rawvideo", "-pix_fmt", format.ffmpeg_name(), "-"])
            .stdout(Stdio::piped())
            .stdin(Stdio::null())
            .spawn()
            .context("spawning ffmpeg decoder")?;
        let stdout = child.stdout.take().ok_or_else(|| anyhow!("no ffmpeg stdout"))?;
        let tagged = probe.color();
        let color = YuvColor { matrix: matrix.unwrap_or(tagged.matrix), range: range.unwrap_or(tagged.range) };
        Ok(FfmpegSource { child, stdout, info: probe.info, format, color, next: 0 })
    }

    /// The raw format ffmpeg delivers.
    pub fn format(&self) -> PixelFormat {
        self.format
    }
}

impl VideoSource for FfmpegSource {
    fn info(&self) -> VideoInfo {
        self.info
    }
    fn read_frame(&mut self, frame: &mut Frame) -> Result<bool> {
        if !read_packed_frame(&mut self.stdout, frame, self.info.width, self.info.height, self.format, "ffmpeg output")? {
            let _ = self.child.wait();
            return Ok(false);
        }
        frame.color = self.color;
        frame.index = self.next;
        frame.pts = pts(self.next, self.info.fps);
        self.next += 1;
        Ok(true)
    }
}

/// Frames already in memory (e.g. composed or streamed), as a [`VideoSource`].
pub struct MemorySource {
    frames: std::vec::IntoIter<RgbImage>,
    info: VideoInfo,
    next: u64,
}

impl MemorySource {
    pub fn new(frames: Vec<RgbImage>, fps: f64) -> Result<Self> {
        let first = frames.first().ok_or_else(|| anyhow!("no frames"))?;
        let (width, height) = first.dimensions();
        ensure!(frames.iter().all(|f| f.dimensions() == (width, height)), "frames of different sizes");
        let info = VideoInfo { width, height, fps, frames: Some(frames.len()) };
        Ok(MemorySource { frames: frames.into_iter(), info, next: 0 })
    }
}

impl VideoSource for MemorySource {
    fn info(&self) -> VideoInfo {
        self.info
    }
    fn read_frame(&mut self, frame: &mut Frame) -> Result<bool> {
        let Some(img) = self.frames.next() else { return Ok(false) };
        *frame = Frame::from_rgb_image(img);
        frame.index = self.next;
        frame.pts = pts(self.next, self.info.fps);
        self.next += 1;
        Ok(true)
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

// ---------------------------------------------------------------- raw frames

/// Layout of headerless raw frames: `WxH:format[:fps]`, e.g. `2560x1440:nv12:30` (format
/// names: see [`PixelFormat`]'s `FromStr`; fps may be a fraction like `30000/1001`). Frames
/// are tightly packed, planes back to back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RawSpec {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub fps: Option<f64>,
}

impl RawSpec {
    pub fn frame_bytes(&self) -> usize {
        self.format.frame_bytes(self.width, self.height)
    }
}

impl FromStr for RawSpec {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let bad = || anyhow!("raw spec {s:?}: expected WxH:format[:fps], e.g. 2560x1440:nv12:30");
        let mut parts = s.splitn(3, ':');
        let (w, h) = parts.next().and_then(|d| d.split_once(['x', 'X'])).ok_or_else(bad)?;
        let (width, height): (u32, u32) = (w.parse().map_err(|_| bad())?, h.parse().map_err(|_| bad())?);
        let format: PixelFormat = parts.next().ok_or_else(bad)?.parse()?;
        let fps = parts.next().map(parse_rate).transpose()?;
        ensure!(width > 0 && height > 0, "raw spec {s:?}: empty frame size");
        ensure!(!format.is_420() || (width.is_multiple_of(2) && height.is_multiple_of(2)), "raw spec {s:?}: {format} needs even width and height");
        Ok(RawSpec { width, height, format, fps })
    }
}

/// Headerless raw frames from any reader (file, stdin, pipe, in-memory buffer).
pub struct RawSource<R> {
    reader: R,
    spec: RawSpec,
    info: VideoInfo,
    color: YuvColor,
    next: u64,
}

impl<R: Read + Send> RawSource<R> {
    /// `fps` is used when the spec has none; `frames` when the count is known.
    pub fn new(reader: R, spec: RawSpec, color: YuvColor, fps: f64, frames: Option<usize>) -> Self {
        let info = VideoInfo { width: spec.width, height: spec.height, fps: spec.fps.unwrap_or(fps), frames };
        RawSource { reader, spec, info, color, next: 0 }
    }
}

impl<R: Read + Send> VideoSource for RawSource<R> {
    fn info(&self) -> VideoInfo {
        self.info
    }
    fn read_frame(&mut self, frame: &mut Frame) -> Result<bool> {
        let RawSpec { width, height, format, .. } = self.spec;
        let what = format!("raw {width}x{height} {format} frame {}", self.next);
        if !read_packed_frame(&mut self.reader, frame, width, height, format, &what)? {
            return Ok(false);
        }
        frame.color = self.color;
        frame.index = self.next;
        frame.pts = pts(self.next, self.info.fps);
        self.next += 1;
        Ok(true)
    }
}

/// Raw frames from a file (`-` = stdin).
pub fn open_raw(path: &Path, spec: RawSpec, color: YuvColor, fps: f64) -> Result<RawSource<Box<dyn Read + Send>>> {
    if is_stdin(path) {
        return Ok(RawSource::new(Box::new(io::stdin()), spec, color, fps, None));
    }
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let len = file.metadata()?.len() as usize;
    let fb = spec.frame_bytes();
    if !len.is_multiple_of(fb) {
        eprintln!("warning: {} is {len} bytes, not a multiple of the {fb}-byte {}x{} {} frame", path.display(), spec.width, spec.height, spec.format);
    }
    Ok(RawSource::new(Box::new(file), spec, color, fps, Some(len / fb)))
}

// ---------------------------------------------------------------- YUV4MPEG2

/// The parts of a YUV4MPEG2 stream header that matter here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Y4mHeader {
    pub width: u32,
    pub height: u32,
    pub fps: Option<f64>,
    pub format: PixelFormat,
    /// From ffmpeg's `XCOLORRANGE=FULL|LIMITED` extension, when present.
    pub range: Option<YuvRange>,
}

/// Longest header or FRAME line accepted.
const Y4M_MAX_LINE: u64 = 64 << 10;

/// Parses a stream header line (without the trailing newline): `YUV4MPEG2 W.. H.. [F n:d]
/// [I p] [A ..] [C ..] [X ..]`. C: 420jpeg (default), 420mpeg2, 420paldv, 420 -> I420 (chroma
/// siting ignored), 444 -> I444, mono -> Gray8; anything else is an error, as is interlacing
/// other than `p`. A and other X tags are ignored, except XCOLORRANGE.
pub fn parse_y4m_header(line: &str) -> Result<Y4mHeader> {
    let rest = line.strip_prefix("YUV4MPEG2").ok_or_else(|| anyhow!("not a YUV4MPEG2 stream (header {:?})", &line[..line.len().min(16)]))?;
    ensure!(rest.is_empty() || rest.starts_with(' '), "not a YUV4MPEG2 stream");
    let (mut width, mut height, mut fps, mut format, mut range) = (None, None, None, PixelFormat::I420, None);
    for tok in rest.split(' ').filter(|t| !t.is_empty()) {
        let (tag, v) = tok.split_at(1);
        match tag {
            "W" => width = Some(v.parse::<u32>().with_context(|| format!("y4m width {v:?}"))?),
            "H" => height = Some(v.parse::<u32>().with_context(|| format!("y4m height {v:?}"))?),
            "F" => {
                let (n, d) = v.split_once(':').ok_or_else(|| anyhow!("y4m frame rate {v:?}: expected n:d"))?;
                let (n, d): (u64, u64) = (n.parse()?, d.parse()?);
                // 0:0 means unknown.
                if n > 0 && d > 0 {
                    fps = Some(n as f64 / d as f64);
                } else {
                    ensure!(n == 0 && d == 0, "y4m frame rate {v:?}");
                }
            }
            "I" => ensure!(v == "p", "y4m interlacing I{v} not supported (progressive only)"),
            "C" => {
                format = match v {
                    "420jpeg" | "420mpeg2" | "420paldv" | "420" => PixelFormat::I420,
                    "444" => PixelFormat::I444,
                    "mono" => PixelFormat::Gray8,
                    _ => bail!("y4m colourspace C{v} not supported (420jpeg, 420mpeg2, 420paldv, 420, 444, mono)"),
                }
            }
            "X" => match v {
                "COLORRANGE=FULL" => range = Some(YuvRange::Full),
                "COLORRANGE=LIMITED" => range = Some(YuvRange::Limited),
                _ => {}
            },
            _ => {}
        }
    }
    let width = width.ok_or_else(|| anyhow!("y4m header has no width (W)"))?;
    let height = height.ok_or_else(|| anyhow!("y4m header has no height (H)"))?;
    ensure!(width > 0 && height > 0, "y4m frame size {width}x{height}");
    ensure!(!format.is_420() || (width.is_multiple_of(2) && height.is_multiple_of(2)), "y4m 4:2:0 with odd size {width}x{height} not supported");
    Ok(Y4mHeader { width, height, fps, format, range })
}

/// Reads one `\n`-terminated line (without it); `None` at the end of the stream.
fn read_line(r: &mut dyn BufRead, what: &str) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let n = r.take(Y4M_MAX_LINE).read_until(b'\n', &mut buf).with_context(|| format!("reading {what}"))?;
    if n == 0 {
        return Ok(None);
    }
    ensure!(buf.last() == Some(&b'\n'), "{what}: unterminated or longer than {Y4M_MAX_LINE} bytes");
    buf.pop();
    Ok(Some(String::from_utf8(buf).map_err(|_| anyhow!("{what}: not text"))?))
}

pub struct Y4mSource<R> {
    reader: R,
    header: Y4mHeader,
    info: VideoInfo,
    color: YuvColor,
    next: u64,
}

impl<R: BufRead + Send> Y4mSource<R> {
    /// Reads the stream header. Colour: `matrix` (else [`YuvColor::guess_for_height`]) and
    /// `range` (else XCOLORRANGE, else limited).
    pub fn new(mut reader: R, fps: f64, matrix: Option<YuvMatrix>, range: Option<YuvRange>) -> Result<Self> {
        let line = read_line(&mut reader, "y4m header")?.ok_or_else(|| anyhow!("empty y4m stream"))?;
        let header = parse_y4m_header(&line)?;
        let guess = YuvColor::guess_for_height(header.height);
        let color = YuvColor { matrix: matrix.unwrap_or(guess.matrix), range: range.or(header.range).unwrap_or(YuvRange::Limited) };
        let info = VideoInfo { width: header.width, height: header.height, fps: header.fps.unwrap_or(fps), frames: None };
        Ok(Y4mSource { reader, header, info, color, next: 0 })
    }

    pub fn header(&self) -> Y4mHeader {
        self.header
    }
}

impl<R: BufRead + Send> VideoSource for Y4mSource<R> {
    fn info(&self) -> VideoInfo {
        self.info
    }
    fn read_frame(&mut self, frame: &mut Frame) -> Result<bool> {
        let what = format!("y4m frame {}", self.next);
        let Some(line) = read_line(&mut self.reader, &what)? else { return Ok(false) };
        ensure!(line == "FRAME" || line.starts_with("FRAME "), "{what}: expected a FRAME header, got {:?}", &line[..line.len().min(16)]);
        let Y4mHeader { width, height, format, .. } = self.header;
        ensure!(read_packed_frame(&mut self.reader, frame, width, height, format, &what)?, "{what}: no data after FRAME");
        frame.color = self.color;
        frame.index = self.next;
        frame.pts = pts(self.next, self.info.fps);
        self.next += 1;
        Ok(true)
    }
}

// ---------------------------------------------------------------- in-process frames

/// The producer end of [`frame_channel`]: an embedding application pushes owned frames
/// from its own thread (decoder output, capture callback).
pub struct FrameSender {
    tx: SyncSender<Frame>,
    recycled: Receiver<Frame>,
    width: u32,
    height: u32,
}

impl FrameSender {
    /// Queues `frame` (any [`PixelFormat`]; must match the channel's size). Blocks while
    /// the queue is full; errors once the consumer has stopped. Drop the sender to end the
    /// stream.
    pub fn push_frame(&self, frame: Frame) -> Result<()> {
        frame.view()?;
        ensure!((frame.width(), frame.height()) == (self.width, self.height), "frame is {}x{}, the stream {}x{}", frame.width(), frame.height(), self.width, self.height);
        self.tx.send(frame).map_err(|_| anyhow!("frame consumer stopped"))
    }

    /// A frame buffer the consumer has finished with, to fill and push again (so a steady
    /// stream allocates nothing); `None` when none is free yet.
    pub fn recycled_frame(&self) -> Option<Frame> {
        self.recycled.try_recv().ok()
    }
}

/// The consumer end of [`frame_channel`]: a [`VideoSource`] yielding pushed frames in order.
pub struct FrameChannelSource {
    rx: Receiver<Frame>,
    recycle: SyncSender<Frame>,
    info: VideoInfo,
    next: u64,
}

impl VideoSource for FrameChannelSource {
    fn info(&self) -> VideoInfo {
        self.info
    }
    /// Moves the next pushed frame into `frame` (no copy); `frame`'s previous buffer goes
    /// back to the sender for reuse. Frames are numbered in arrival order; their `pts` and
    /// colour are kept as pushed.
    fn read_frame(&mut self, frame: &mut Frame) -> Result<bool> {
        let Ok(next) = self.rx.recv() else { return Ok(false) };
        let old = mem::replace(frame, next);
        if !old.is_empty() {
            // Full (the producer is not reusing buffers) or disconnected: just drop it.
            let _ = self.recycle.try_send(old);
        }
        frame.index = self.next;
        self.next += 1;
        Ok(true)
    }
}

/// A channel for pushing frames in-process: up to `capacity` frames queue up before
/// [`FrameSender::push_frame`] blocks. `info` gives the frame size and rate (`frames` may
/// be `None`).
pub fn frame_channel(info: VideoInfo, capacity: usize) -> (FrameSender, FrameChannelSource) {
    let (tx, rx) = sync_channel(capacity.max(1));
    let (recycle, recycled) = sync_channel(capacity.max(1) + 2);
    (FrameSender { tx, recycled, width: info.width, height: info.height }, FrameChannelSource { rx, recycle, info, next: 0 })
}

// ---------------------------------------------------------------- choosing a source

/// How to read inputs beyond what their path says.
#[derive(Clone, Debug, Default)]
pub struct SourceOptions {
    /// Headerless raw frames of this layout (the input is a file or `-`).
    pub raw: Option<RawSpec>,
    /// YUV matrix / range overriding tags and guesses (YUV inputs only).
    pub matrix: Option<YuvMatrix>,
    pub range: Option<YuvRange>,
    /// Let ffmpeg convert to rgb24 on the CPU instead of passing YUV through.
    pub ffmpeg_rgb: bool,
}

impl SourceOptions {
    fn color_over(&self, base: YuvColor) -> YuvColor {
        YuvColor { matrix: self.matrix.unwrap_or(base.matrix), range: self.range.unwrap_or(base.range) }
    }
}

fn has_y4m_extension(path: &Path) -> bool {
    path.extension().map(|e| e.eq_ignore_ascii_case("y4m")).unwrap_or(false)
}

/// Picks a source: `-` with a raw spec -> [`RawSource`] on stdin; `-` without one ->
/// [`Y4mSource`] on stdin; a file with a raw spec -> [`RawSource`]; `*.y4m` ->
/// [`Y4mSource`]; a directory -> [`PngDirSource`]; any other file -> [`FfmpegSource`].
/// `fps` is the rate for inputs that carry none.
pub fn open_source(path: &Path, fps: f64, opts: &SourceOptions) -> Result<Box<dyn VideoSource>> {
    if let Some(spec) = opts.raw {
        let color = opts.color_over(YuvColor::guess_for_height(spec.height));
        return Ok(Box::new(open_raw(path, spec, color, fps)?));
    }
    if is_stdin(path) {
        let src = Y4mSource::new(BufReader::with_capacity(1 << 20, io::stdin()), fps, opts.matrix, opts.range)
            .context("stdin: expected a YUV4MPEG2 stream (pass --raw WxH:format[:fps] for headerless frames)")?;
        return Ok(Box::new(src));
    }
    if path.is_dir() {
        return Ok(Box::new(PngDirSource::open(path, fps)?));
    }
    if has_y4m_extension(path) {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        return Ok(Box::new(Y4mSource::new(BufReader::with_capacity(1 << 20, file), fps, opts.matrix, opts.range)?));
    }
    let output = if opts.ffmpeg_rgb { FfmpegOutput::Rgb24 } else { FfmpegOutput::Native };
    Ok(Box::new(FfmpegSource::open_with(path, output, opts.matrix, opts.range)?))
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
    let mut src = FfmpegSource::open_with(&path, FfmpegOutput::Rgb24, None, None)?;
    let mut out = Vec::with_capacity(frames.len());
    let mut frame = Frame::default();
    while src.read_frame(&mut frame)? {
        out.push(mem::take(&mut frame).into_rgb_image().map_err(|_| anyhow!("ffmpeg rgb24 output is not a packed RGB frame"))?);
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
    use std::io::Cursor;
    use std::process;
    use std::thread;

    fn read_all(src: &mut dyn VideoSource) -> Result<Vec<Frame>> {
        let mut out = Vec::new();
        let mut f = Frame::default();
        while src.read_frame(&mut f)? {
            out.push(f.clone());
        }
        Ok(out)
    }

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
        let mut f = Frame::default();
        assert!(src.read_frame(&mut f).unwrap());
        assert_eq!(f.into_rgb_image().unwrap(), frames[0]);
        if !ffmpeg_available() {
            eprintln!("ffmpeg not installed; skipping H.264 round trip");
            return;
        }
        let back = h264_roundtrip(&frames, 30.0, 18, &dir).unwrap();
        assert_eq!(back.len(), 6);
        let err: f64 = back[3].pixels().zip(frames[3].pixels()).map(|(a, b)| (a[0] as f64 - b[0] as f64).abs()).sum::<f64>() / (64.0 * 48.0);
        assert!(err < 8.0, "mean abs error {err}");
        // Native output: H.264 yuv420p comes through as I420, no conversion in ffmpeg.
        let mut sink = Box::new(FfmpegSink::create(&dir.join("n.mp4"), 64, 48, 30.0, 18).unwrap());
        for f in &frames {
            sink.write(f).unwrap();
        }
        sink.finish().unwrap();
        let mut src = FfmpegSource::open(&dir.join("n.mp4")).unwrap();
        assert_eq!(src.format(), PixelFormat::I420);
        let got = read_all(&mut src).unwrap();
        assert_eq!(got.len(), 6);
        assert_eq!(got[5].view().unwrap().planes()[2].data.len(), 32 * 24);
        assert_eq!(got[0].color, YuvColor::BT601_LIMITED, "untagged SD stream");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn raw_spec_parsing() {
        let s: RawSpec = "2560x1440:nv12:30".parse().unwrap();
        assert_eq!(s, RawSpec { width: 2560, height: 1440, format: PixelFormat::Nv12, fps: Some(30.0) });
        assert_eq!(s.frame_bytes(), 2560 * 1440 * 3 / 2);
        let s: RawSpec = "64x48:rgb24".parse().unwrap();
        assert_eq!((s.format, s.fps), (PixelFormat::Rgb8, None));
        assert!(("1920x1080:i420:30000/1001".parse::<RawSpec>().unwrap().fps.unwrap() - 29.97).abs() < 0.01);
        for bad in ["2560:nv12", "2560x:nv12", "0x4:gray", "3x2:nv12", "4x4:yuyv", "4x4", "4x4:gray:0", "4x4:gray:x"] {
            assert!(bad.parse::<RawSpec>().is_err(), "{bad}");
        }
    }

    #[test]
    fn raw_source_reads_frames_from_a_reader() {
        // Three 4x2 NV12 frames (12 bytes each), frame k filled with k.
        let spec: RawSpec = "4x2:nv12:25".parse().unwrap();
        let bytes: Vec<u8> = (0..3u8).flat_map(|k| [k; 12]).collect();
        let mut src = RawSource::new(Cursor::new(bytes.clone()), spec, YuvColor::BT601_LIMITED, 30.0, Some(3));
        assert_eq!(src.info().fps, 25.0);
        let frames = read_all(&mut src).unwrap();
        assert_eq!(frames.len(), 3);
        for (k, f) in frames.iter().enumerate() {
            let v = f.view().unwrap();
            assert_eq!((v.format(), v.index(), v.color()), (PixelFormat::Nv12, k as u64, YuvColor::BT601_LIMITED));
            assert_eq!(v.planes()[0].data, &[k as u8; 8][..]);
            assert_eq!(v.planes()[1].data, &[k as u8; 4][..]);
            assert_eq!(v.pts(), Some(k as f64 / 25.0));
        }
        // The buffer is reused across frames.
        let mut src = RawSource::new(Cursor::new(bytes.clone()), spec, YuvColor::default(), 30.0, None);
        let mut f = Frame::default();
        src.read_frame(&mut f).unwrap();
        let ptr = f.data_mut().as_ptr();
        src.read_frame(&mut f).unwrap();
        assert_eq!(f.data_mut().as_ptr(), ptr);
        // A truncated last frame is an error, not a silent end.
        let mut src = RawSource::new(Cursor::new(bytes[..30].to_vec()), spec, YuvColor::default(), 30.0, None);
        let err = read_all(&mut src).unwrap_err();
        assert!(format!("{err:#}").contains("truncated"), "{err:#}");
    }

    #[test]
    fn y4m_header_parsing() {
        let h = parse_y4m_header("YUV4MPEG2 W2560 H1440 F30000:1001 Ip A1:1 C420jpeg XYSCSS=420JPEG XCOLORRANGE=FULL").unwrap();
        assert_eq!((h.width, h.height, h.format, h.range), (2560, 1440, PixelFormat::I420, Some(YuvRange::Full)));
        assert!((h.fps.unwrap() - 29.97).abs() < 0.01);
        for (c, f) in [("420mpeg2", PixelFormat::I420), ("420paldv", PixelFormat::I420), ("420", PixelFormat::I420), ("444", PixelFormat::I444), ("mono", PixelFormat::Gray8)] {
            assert_eq!(parse_y4m_header(&format!("YUV4MPEG2 W4 H2 C{c}")).unwrap().format, f, "C{c}");
        }
        // Defaults: 420jpeg, no rate, no range; F0:0 = unknown.
        let h = parse_y4m_header("YUV4MPEG2 H2 W4 F0:0").unwrap();
        assert_eq!((h.format, h.fps, h.range), (PixelFormat::I420, None, None));
        for bad in [
            "YUV4MPEG W4 H2",
            "YUV4MPEG2X W4 H2",
            "YUV4MPEG2 W4",
            "YUV4MPEG2 H2",
            "YUV4MPEG2 Wx H2",
            "YUV4MPEG2 W4 H2 It",
            "YUV4MPEG2 W4 H2 I?",
            "YUV4MPEG2 W4 H2 C422",
            "YUV4MPEG2 W4 H2 C420p10",
            "YUV4MPEG2 W4 H2 F30",
            "YUV4MPEG2 W4 H2 F30:0",
            "YUV4MPEG2 W3 H2 C420",
            "YUV4MPEG2 W0 H2",
        ] {
            assert!(parse_y4m_header(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn y4m_source_reads_frames() {
        // 4x2 4:2:0: 8 + 2 + 2 bytes per frame; the second FRAME carries parameters.
        let mut s = b"YUV4MPEG2 W4 H2 F25:1 Ip C420jpeg XCOLORRANGE=LIMITED\n".to_vec();
        s.extend(b"FRAME\n");
        s.extend((0..12).collect::<Vec<u8>>());
        s.extend(b"FRAME Ixyz\n");
        s.extend((100..112).collect::<Vec<u8>>());
        let mut src = Y4mSource::new(Cursor::new(s.clone()), 30.0, Some(YuvMatrix::Bt709), None).unwrap();
        assert_eq!(src.info(), VideoInfo { width: 4, height: 2, fps: 25.0, frames: None });
        let frames = read_all(&mut src).unwrap();
        assert_eq!(frames.len(), 2);
        let v = frames[1].view().unwrap();
        assert_eq!((v.format(), v.color(), v.index()), (PixelFormat::I420, YuvColor::BT709_LIMITED, 1));
        assert_eq!(v.planes()[0].data, &[100, 101, 102, 103, 104, 105, 106, 107][..]);
        assert_eq!((v.planes()[1].data, v.planes()[2].data), (&[108u8, 109][..], &[110u8, 111][..]));
        // Truncated data, a missing FRAME marker, garbage instead of a header.
        let mut src = Y4mSource::new(Cursor::new(s[..s.len() - 1].to_vec()), 30.0, None, None).unwrap();
        assert!(read_all(&mut src).is_err());
        let mut bad = b"YUV4MPEG2 W4 H2\nFRAMX\n".to_vec();
        bad.extend([0u8; 12]);
        let mut src = Y4mSource::new(Cursor::new(bad), 30.0, None, None).unwrap();
        assert!(read_all(&mut src).is_err());
        assert!(Y4mSource::new(Cursor::new(b"RIFF....".to_vec()), 30.0, None, None).is_err());
        assert!(Y4mSource::new(Cursor::new(Vec::new()), 30.0, None, None).is_err());
    }

    #[test]
    fn frame_channel_keeps_order_ends_on_drop_and_recycles() {
        let info = VideoInfo { width: 4, height: 2, fps: 30.0, frames: None };
        let (tx, mut src) = frame_channel(info, 2);
        assert!(tx.push_frame(Frame::new(6, 2, PixelFormat::Gray8).unwrap()).is_err(), "wrong size");
        let producer = thread::spawn(move || {
            let mut recycled = 0;
            for k in 0..20u8 {
                let mut f = match tx.recycled_frame() {
                    Some(f) => {
                        recycled += 1;
                        f
                    }
                    None => Frame::default(),
                };
                f.reset(4, 2, if k.is_multiple_of(2) { PixelFormat::Gray8 } else { PixelFormat::Nv12 });
                f.data_mut().fill(k);
                f.pts = Some(k as f64);
                tx.push_frame(f).unwrap();
            }
            recycled
        });
        let mut f = Frame::default();
        let mut k = 0u8;
        while src.read_frame(&mut f).unwrap() {
            let v = f.view().unwrap();
            assert_eq!((v.index(), v.pts(), v.planes()[0].data[0]), (k as u64, Some(k as f64), k));
            assert_eq!(v.format(), if k.is_multiple_of(2) { PixelFormat::Gray8 } else { PixelFormat::Nv12 });
            k += 1;
        }
        assert_eq!(k, 20);
        let recycled = producer.join().unwrap();
        eprintln!("{recycled} of 20 buffers reused");
        // The consumer stopping makes push_frame fail instead of blocking forever.
        let (tx, src) = frame_channel(info, 1);
        drop(src);
        assert!(tx.push_frame(Frame::new(4, 2, PixelFormat::Rgb8).unwrap()).is_err());
    }
}

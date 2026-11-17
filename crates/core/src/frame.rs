//! Raw frame descriptors: pixel formats, YUV colour info, a borrowed [`FrameRef`] (planes +
//! per-plane stride) and an owned, reusable [`Frame`].
//!
//! Frames are handed to the GPU as they are (`GpuFrameOps::upload_frame` in brandmask-gpu):
//! one upload of the planes' raw bytes, conversion to RGB in a shader. Nothing here converts
//! pixels on the CPU.
//!
//! Plane layouts (`w` x `h` pixels, rows `stride` bytes apart, `stride >= row bytes`):
//!
//! | format | planes | plane bytes per row x rows |
//! |---|---|---|
//! | `Rgb8` / `Bgr8` | 1 | `3w x h` |
//! | `Rgba8` / `Bgra8` | 1 | `4w x h` (alpha ignored) |
//! | `Gray8` | 1 | `w x h` (full-range gray: R = G = B) |
//! | `Nv12` | 2 | Y `w x h`, interleaved UV `w x h/2` |
//! | `I420` | 3 | Y `w x h`, U `w/2 x h/2`, V `w/2 x h/2` |
//! | `I444` | 3 | Y, U, V each `w x h` |
//!
//! 4:2:0 formats need even width and height. The last row of a plane may be shorter than
//! the stride (only its pixel bytes must be present).

use std::fmt;
use std::mem;
use std::str::FromStr;

use anyhow::{bail, ensure, Result};
use image::RgbImage;

/// Most planes any format has.
pub const MAX_PLANES: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    Rgb8,
    Bgr8,
    Rgba8,
    Bgra8,
    Gray8,
    /// 4:2:0, Y plane + interleaved U/V plane.
    Nv12,
    /// 4:2:0 planar (yuv420p): Y, U, V.
    I420,
    /// 4:4:4 planar (yuv444p): Y, U, V (Y4M `C444`).
    I444,
}

impl PixelFormat {
    pub const ALL: [PixelFormat; 8] = [PixelFormat::Rgb8, PixelFormat::Bgr8, PixelFormat::Rgba8, PixelFormat::Bgra8, PixelFormat::Gray8, PixelFormat::Nv12, PixelFormat::I420, PixelFormat::I444];

    pub fn planes(self) -> usize {
        match self {
            PixelFormat::Rgb8 | PixelFormat::Bgr8 | PixelFormat::Rgba8 | PixelFormat::Bgra8 | PixelFormat::Gray8 => 1,
            PixelFormat::Nv12 => 2,
            PixelFormat::I420 | PixelFormat::I444 => 3,
        }
    }

    pub fn is_yuv(self) -> bool {
        matches!(self, PixelFormat::Nv12 | PixelFormat::I420 | PixelFormat::I444)
    }

    /// Chroma subsampled 2x in both directions (needs even width and height).
    pub fn is_420(self) -> bool {
        matches!(self, PixelFormat::Nv12 | PixelFormat::I420)
    }

    /// Bytes per pixel of a packed (single-plane) format.
    pub fn packed_bpp(self) -> Option<usize> {
        match self {
            PixelFormat::Rgb8 | PixelFormat::Bgr8 => Some(3),
            PixelFormat::Rgba8 | PixelFormat::Bgra8 => Some(4),
            PixelFormat::Gray8 => Some(1),
            _ => None,
        }
    }

    /// Pixel bytes per row and rows of plane `i` for a `w` x `h` frame (no padding).
    pub fn plane_size(self, i: usize, w: u32, h: u32) -> (usize, usize) {
        let (w, h) = (w as usize, h as usize);
        match (self, i) {
            (_, 0) => (w * self.packed_bpp().unwrap_or(1), h),
            (PixelFormat::Nv12, 1) => (w.div_ceil(2) * 2, h.div_ceil(2)),
            (PixelFormat::I420, 1 | 2) => (w.div_ceil(2), h.div_ceil(2)),
            (PixelFormat::I444, 1 | 2) => (w, h),
            _ => (0, 0),
        }
    }

    /// Bytes of a tightly packed frame (all planes).
    pub fn frame_bytes(self, w: u32, h: u32) -> usize {
        (0..self.planes()).map(|i| {
            let (row, rows) = self.plane_size(i, w, h);
            row * rows
        }).sum()
    }

    /// The ffmpeg `-pix_fmt` name.
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            PixelFormat::Rgb8 => "rgb24",
            PixelFormat::Bgr8 => "bgr24",
            PixelFormat::Rgba8 => "rgba",
            PixelFormat::Bgra8 => "bgra",
            PixelFormat::Gray8 => "gray",
            PixelFormat::Nv12 => "nv12",
            PixelFormat::I420 => "yuv420p",
            PixelFormat::I444 => "yuv444p",
        }
    }
}

impl FromStr for PixelFormat {
    type Err = anyhow::Error;

    /// Names: rgb24 | rgb8 | rgb, bgr24 | bgr8 | bgr, rgba | rgba8, bgra | bgra8,
    /// gray | gray8 | y8, nv12, i420 | yuv420p, i444 | yuv444p (case-insensitive).
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "rgb24" | "rgb8" | "rgb" => PixelFormat::Rgb8,
            "bgr24" | "bgr8" | "bgr" => PixelFormat::Bgr8,
            "rgba" | "rgba8" => PixelFormat::Rgba8,
            "bgra" | "bgra8" => PixelFormat::Bgra8,
            "gray" | "gray8" | "y8" => PixelFormat::Gray8,
            "nv12" => PixelFormat::Nv12,
            "i420" | "yuv420p" => PixelFormat::I420,
            "i444" | "yuv444p" => PixelFormat::I444,
            _ => bail!("unknown pixel format {s:?} (rgb24, bgr24, rgba, bgra, gray, nv12, i420, i444)"),
        })
    }
}

impl fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.ffmpeg_name())
    }
}

/// YUV -> RGB matrix (Kr, Kb of the standard).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum YuvMatrix {
    /// Kr 0.299, Kb 0.114 (SD; also what ffmpeg's swscale uses for untagged input).
    Bt601,
    /// Kr 0.2126, Kb 0.0722 (HD).
    Bt709,
}

impl YuvMatrix {
    /// (Kr, Kb).
    pub fn kr_kb(self) -> (f64, f64) {
        match self {
            YuvMatrix::Bt601 => (0.299, 0.114),
            YuvMatrix::Bt709 => (0.2126, 0.0722),
        }
    }
}

impl FromStr for YuvMatrix {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "bt601" | "601" | "smpte170m" | "bt470bg" => YuvMatrix::Bt601,
            "bt709" | "709" => YuvMatrix::Bt709,
            _ => bail!("unknown YUV matrix {s:?} (bt601, bt709)"),
        })
    }
}

/// YUV code range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum YuvRange {
    /// "TV" range: Y 16..235, U/V 16..240.
    Limited,
    /// "PC" / JPEG range: Y, U, V 0..255.
    Full,
}

impl FromStr for YuvRange {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "limited" | "tv" | "mpeg" => YuvRange::Limited,
            "full" | "pc" | "jpeg" => YuvRange::Full,
            _ => bail!("unknown YUV range {s:?} (limited, full)"),
        })
    }
}

/// How YUV formats map to RGB (ignored for RGB and gray formats).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct YuvColor {
    pub matrix: YuvMatrix,
    pub range: YuvRange,
}

impl YuvColor {
    pub const BT601_LIMITED: YuvColor = YuvColor { matrix: YuvMatrix::Bt601, range: YuvRange::Limited };
    pub const BT709_LIMITED: YuvColor = YuvColor { matrix: YuvMatrix::Bt709, range: YuvRange::Limited };

    /// Guess for untagged video: BT.709 above SD height (> 576 rows), else BT.601; limited
    /// range.
    pub fn guess_for_height(height: u32) -> YuvColor {
        if height > 576 {
            YuvColor::BT709_LIMITED
        } else {
            YuvColor::BT601_LIMITED
        }
    }
}

impl Default for YuvColor {
    fn default() -> Self {
        YuvColor::BT709_LIMITED
    }
}

/// One plane: its bytes and the distance between row starts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Plane<'a> {
    pub data: &'a [u8],
    /// Bytes from one row start to the next (>= the row's pixel bytes; may be odd).
    pub stride: usize,
}

/// Checks plane count, strides and sizes against the format; 4:2:0 needs even dimensions.
fn validate(width: u32, height: u32, format: PixelFormat, planes: &[Plane]) -> Result<()> {
    ensure!(width > 0 && height > 0, "empty frame {width}x{height}");
    if format.is_420() {
        ensure!(width.is_multiple_of(2) && height.is_multiple_of(2), "{format} needs even width and height, got {width}x{height}");
    }
    ensure!(planes.len() == format.planes(), "{format} has {} plane(s), got {}", format.planes(), planes.len());
    for (i, p) in planes.iter().enumerate() {
        let (row, rows) = format.plane_size(i, width, height);
        ensure!(p.stride >= row, "{format} {width}x{height} plane {i}: stride {} < row bytes {row}", p.stride);
        let need = p.stride * (rows - 1) + row;
        ensure!(p.data.len() >= need, "{format} {width}x{height} plane {i}: {} bytes < {need} (stride {} x {rows} rows)", p.data.len(), p.stride);
    }
    Ok(())
}

/// A borrowed raw frame: validated on construction.
#[derive(Clone, Copy, Debug)]
pub struct FrameRef<'a> {
    width: u32,
    height: u32,
    format: PixelFormat,
    color: YuvColor,
    planes: [Plane<'a>; MAX_PLANES],
    index: u64,
    pts: Option<f64>,
}

impl<'a> FrameRef<'a> {
    /// `planes` in format order (see the module table); validated.
    pub fn new(width: u32, height: u32, format: PixelFormat, planes: &[Plane<'a>]) -> Result<FrameRef<'a>> {
        validate(width, height, format, planes)?;
        let mut ps = [Plane::default(); MAX_PLANES];
        ps[..planes.len()].copy_from_slice(planes);
        Ok(FrameRef { width, height, format, color: YuvColor::default(), planes: ps, index: 0, pts: None })
    }

    /// A tightly packed single-buffer frame (planes back to back, no row padding).
    pub fn packed(width: u32, height: u32, format: PixelFormat, data: &'a [u8]) -> Result<FrameRef<'a>> {
        let mut planes = [Plane::default(); MAX_PLANES];
        let mut off = 0;
        for (i, p) in planes.iter_mut().enumerate().take(format.planes()) {
            let (row, rows) = format.plane_size(i, width, height);
            let end = (off + row * rows).min(data.len());
            *p = Plane { data: &data[off.min(end)..end], stride: row };
            off += row * rows;
        }
        FrameRef::new(width, height, format, &planes[..format.planes()])
    }

    pub fn with_color(mut self, color: YuvColor) -> Self {
        self.color = color;
        self
    }

    pub fn with_index(mut self, index: u64) -> Self {
        self.index = index;
        self
    }

    pub fn with_pts(mut self, pts: Option<f64>) -> Self {
        self.pts = pts;
        self
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn format(&self) -> PixelFormat {
        self.format
    }

    pub fn color(&self) -> YuvColor {
        self.color
    }

    /// Frame number in its stream.
    pub fn index(&self) -> u64 {
        self.index
    }

    /// Presentation time in seconds, when known.
    pub fn pts(&self) -> Option<f64> {
        self.pts
    }

    pub fn planes(&self) -> &[Plane<'a>] {
        &self.planes[..self.format.planes()]
    }

    /// RGB8 with no row padding: the bytes are exactly an `RgbImage`'s.
    pub fn is_tight_rgb8(&self) -> bool {
        self.format == PixelFormat::Rgb8 && self.planes[0].stride == 3 * self.width as usize && self.planes[0].data.len() == 3 * self.width as usize * self.height as usize
    }

    /// An owned, tightly packed copy.
    pub fn to_frame(&self) -> Frame {
        let mut f = Frame::default();
        f.reset(self.width, self.height, self.format);
        for i in 0..self.format.planes() {
            let src = self.planes[i];
            let (dst, dst_stride) = f.plane_mut(i);
            let (row, rows) = self.format.plane_size(i, self.width, self.height);
            for y in 0..rows {
                dst[y * dst_stride..][..row].copy_from_slice(&src.data[y * src.stride..][..row]);
            }
        }
        f.color = self.color;
        f.index = self.index;
        f.pts = self.pts;
        f
    }
}

/// Where a plane sits in [`Frame::data`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PlaneLayout {
    offset: usize,
    stride: usize,
}

/// An owned raw frame: one `Vec` holding every plane. Reusable: [`Frame::reset`] keeps the
/// allocation when the new frame fits, so a source filling the same `Frame` each time
/// allocates nothing per frame. `Frame::default()` is an empty frame to fill.
#[derive(Clone, Debug)]
pub struct Frame {
    width: u32,
    height: u32,
    format: PixelFormat,
    pub color: YuvColor,
    data: Vec<u8>,
    layout: [PlaneLayout; MAX_PLANES],
    /// Frame number in its stream.
    pub index: u64,
    /// Presentation time in seconds, when known.
    pub pts: Option<f64>,
}

impl Default for Frame {
    fn default() -> Self {
        Frame { width: 0, height: 0, format: PixelFormat::Rgb8, color: YuvColor::default(), data: Vec::new(), layout: [PlaneLayout::default(); MAX_PLANES], index: 0, pts: None }
    }
}

impl Frame {
    /// A zeroed, tightly packed frame.
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Result<Frame> {
        let mut f = Frame::default();
        f.reset(width, height, format);
        f.view()?;
        Ok(f)
    }

    /// Wraps `data` holding the planes back to back, plane `i` with row pitch `strides[i]`
    /// (each plane `strides[i] * rows` bytes). No copy.
    pub fn from_vec(width: u32, height: u32, format: PixelFormat, data: Vec<u8>, strides: &[usize]) -> Result<Frame> {
        ensure!(strides.len() == format.planes(), "{format} has {} plane(s), got {} strides", format.planes(), strides.len());
        let mut layout = [PlaneLayout::default(); MAX_PLANES];
        let mut off = 0;
        for (i, &stride) in strides.iter().enumerate() {
            layout[i] = PlaneLayout { offset: off, stride };
            off += stride * format.plane_size(i, width, height).1;
        }
        ensure!(data.len() >= off, "{format} {width}x{height}: {} bytes < {off}", data.len());
        let f = Frame { width, height, format, color: YuvColor::default(), data, layout, index: 0, pts: None };
        f.view()?;
        Ok(f)
    }

    /// Wraps an `RgbImage` as an `Rgb8` frame (no copy).
    pub fn from_rgb_image(img: RgbImage) -> Frame {
        let (w, h) = img.dimensions();
        Frame::from_vec(w, h, PixelFormat::Rgb8, img.into_raw(), &[3 * w as usize]).expect("RgbImage is a valid Rgb8 frame")
    }

    /// The pixels as an `RgbImage` without copying, when this is a tightly packed `Rgb8`
    /// frame; otherwise the frame back.
    pub fn into_rgb_image(mut self) -> Result<RgbImage, Frame> {
        let n = 3 * self.width as usize * self.height as usize;
        if self.format != PixelFormat::Rgb8 || self.layout[0].stride != 3 * self.width as usize || self.layout[0].offset != 0 || n == 0 {
            return Err(self);
        }
        let mut data = mem::take(&mut self.data);
        data.truncate(n);
        Ok(RgbImage::from_raw(self.width, self.height, data).expect("a tight Rgb8 frame holds 3 w h bytes"))
    }

    /// Re-shapes this frame as a tightly packed `width` x `height` `format` frame, reusing
    /// the allocation (contents are unspecified until written).
    pub fn reset(&mut self, width: u32, height: u32, format: PixelFormat) {
        self.width = width;
        self.height = height;
        self.format = format;
        self.layout = [PlaneLayout::default(); MAX_PLANES];
        let mut off = 0;
        for i in 0..format.planes() {
            let (row, rows) = format.plane_size(i, width, height);
            self.layout[i] = PlaneLayout { offset: off, stride: row };
            off += row * rows;
        }
        self.data.resize(off, 0);
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// No pixels (a default frame, or one whose buffer was taken).
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// All planes' bytes, back to back (fill this from a reader for packed layouts).
    pub fn data_mut(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Plane `i`'s bytes (to the end of the buffer for the last plane) and its stride.
    pub fn plane_mut(&mut self, i: usize) -> (&mut [u8], usize) {
        let l = self.layout[i];
        let end = if i + 1 < self.format.planes() { self.layout[i + 1].offset } else { self.data.len() };
        (&mut self.data[l.offset..end], l.stride)
    }

    /// The validated borrowed view.
    pub fn view(&self) -> Result<FrameRef<'_>> {
        let n = self.format.planes();
        let mut planes = [Plane::default(); MAX_PLANES];
        for (i, plane) in planes.iter_mut().enumerate().take(n) {
            let l = self.layout[i];
            let end = if i + 1 < n { self.layout[i + 1].offset } else { self.data.len() };
            *plane = Plane { data: &self.data[l.offset.min(end)..end], stride: l.stride };
        }
        Ok(FrameRef::new(self.width, self.height, self.format, &planes[..n])?.with_color(self.color).with_index(self.index).with_pts(self.pts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn plane_sizes_and_names() {
        assert_eq!(PixelFormat::Nv12.frame_bytes(2560, 1440), 2560 * 1440 * 3 / 2);
        assert_eq!(PixelFormat::I420.frame_bytes(4, 2), 8 + 2 + 2);
        assert_eq!(PixelFormat::I444.frame_bytes(4, 2), 24);
        assert_eq!(PixelFormat::Bgra8.frame_bytes(3, 3), 36);
        for f in PixelFormat::ALL {
            assert_eq!(f.ffmpeg_name().parse::<PixelFormat>().unwrap(), f);
        }
        assert!("yuyv422".parse::<PixelFormat>().is_err());
        assert_eq!("BT709".parse::<YuvMatrix>().unwrap(), YuvMatrix::Bt709);
        assert_eq!("pc".parse::<YuvRange>().unwrap(), YuvRange::Full);
    }

    #[test]
    fn validation_rejects_bad_layouts() {
        let buf = vec![0u8; 64];
        // Padded stride; the last row needs only its pixel bytes.
        assert!(FrameRef::new(3, 2, PixelFormat::Rgb8, &[Plane { data: &buf[..11 + 9], stride: 11 }]).is_ok());
        assert!(FrameRef::new(3, 2, PixelFormat::Rgb8, &[Plane { data: &buf[..11 + 8], stride: 11 }]).is_err());
        assert!(FrameRef::new(3, 2, PixelFormat::Rgb8, &[Plane { data: &buf, stride: 8 }]).is_err());
        // 4:2:0 needs even sizes and the right plane count.
        assert!(FrameRef::packed(4, 2, PixelFormat::Nv12, &buf[..12]).is_ok());
        assert!(FrameRef::packed(4, 2, PixelFormat::Nv12, &buf[..11]).is_err());
        assert!(FrameRef::new(3, 2, PixelFormat::I420, &[Plane { data: &buf, stride: 4 }; 3]).is_err());
        assert!(FrameRef::new(4, 2, PixelFormat::I420, &[Plane { data: &buf, stride: 4 }; 2]).is_err());
        assert!(FrameRef::new(0, 2, PixelFormat::Gray8, &[Plane { data: &buf, stride: 4 }]).is_err());
    }

    #[test]
    fn frames_reuse_buffers_and_wrap_rgb_without_copying() {
        let img = RgbImage::from_fn(5, 3, |x, y| Rgb([x as u8, y as u8, 7]));
        let copy = img.clone();
        let ptr = img.as_raw().as_ptr();
        let f = Frame::from_rgb_image(img);
        assert!(f.view().unwrap().is_tight_rgb8());
        let back = f.into_rgb_image().unwrap();
        assert_eq!(back, copy);
        assert_eq!(back.as_raw().as_ptr(), ptr, "moved, not copied");
        // Padded RGB and YUV frames are not RgbImages.
        let padded = Frame::from_vec(2, 2, PixelFormat::Rgb8, vec![0; 16], &[8]).unwrap();
        assert!(!padded.view().unwrap().is_tight_rgb8());
        assert!(padded.into_rgb_image().is_err());
        // reset keeps the allocation when shrinking.
        let mut f = Frame::new(64, 64, PixelFormat::Rgba8).unwrap();
        let cap = f.data.capacity();
        f.reset(64, 64, PixelFormat::Nv12);
        assert_eq!(f.data.capacity(), cap);
        assert_eq!(f.data_mut().len(), 64 * 64 * 3 / 2);
        let (uv, stride) = f.plane_mut(1);
        assert_eq!((uv.len(), stride), (64 * 32, 64));
        // to_frame packs a strided view tightly.
        let buf: Vec<u8> = (0..20).collect();
        let r = FrameRef::new(2, 2, PixelFormat::Gray8, &[Plane { data: &buf, stride: 10 }]).unwrap().with_index(9);
        let owned = r.to_frame();
        let v = owned.view().unwrap();
        assert_eq!((v.planes()[0].data, v.planes()[0].stride, v.index()), (&[0u8, 1, 10, 11][..], 2, 9));
    }
}

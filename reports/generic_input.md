# Generic frame input

Branch `generic-input` (from `pipelining` 32fc985): commits 666a5c3, 197ec34 and the report commit. brandmask now accepts raw frames
in any common layout, from any producer: an in-process decoder or capture callback, a raw
file, stdin, y4m, or ffmpeg. Each frame is uploaded to the GPU once, as its raw planes, and
converted to RGB there. The CPU does no per-pixel conversion. The rest of the pipeline still
reads `GpuRgb`, so nothing past ingest changed.

## Interface

### Frame descriptor (`brandmask_core::frame`)

- `PixelFormat`: `Rgb8`, `Bgr8`, `Rgba8`, `Bgra8` (alpha ignored), `Gray8` (full-range
  gray, R = G = B), `Nv12`, `I420` and `I444`. `I444` is an addition so that Y4M `C444`
  works. The type has helpers for plane count, plane size, tight frame size, the ffmpeg
  name, and `FromStr` (`rgb24`, `bgr24`, `rgba`, `bgra`, `gray`, `nv12`, `i420`/`yuv420p`,
  `i444`/`yuv444p`).
- `YuvColor { matrix: Bt601 | Bt709, range: Limited | Full }`. It only matters for YUV
  formats. Untagged input uses `YuvColor::guess_for_height`: BT.709 above 576 rows, else
  BT.601, and limited range.
- `FrameRef<'a>`: borrowed. It holds the width, height, format, colour, up to 3
  `Plane { data: &[u8], stride }`, an `index` and an optional `pts` in seconds. It is
  validated on construction:
  - plane count matches the format;
  - each stride is at least the row's pixel bytes (odd strides are fine);
  - `data.len() >= stride * (rows - 1) + row bytes`, so the last row needs no padding;
  - 4:2:0 frames have even width and height.

  `FrameRef::packed` builds one from a single tightly packed buffer.
- `Frame`: owned, with one `Vec` holding all planes. `reset(w, h, format)` reshapes it and
  keeps the allocation. `from_vec(.., strides)` wraps an existing buffer, and `view()`
  hands out a `FrameRef`. `from_rgb_image` and `into_rgb_image` convert to and from
  `RgbImage` without copying when the frame is tight RGB8.

### Source trait (`brandmask_core::video`)

```rust
pub trait VideoSource: Send {
    fn info(&self) -> VideoInfo;
    /// Fill `frame` with the next frame in the source's native format, reusing its buffer.
    fn read_frame(&mut self, frame: &mut Frame) -> Result<bool>;
}
```

The caller owns the frame, so a steady stream allocates nothing per frame. The caller can
also take ownership of a frame's buffer, which the runner does to wrap RGB8 input without
copying.

| source | input | delivers |
|---|---|---|
| `PngDirSource` | directory of PNGs | `Rgb8` (the decoded image is moved in) |
| `FfmpegSource` | any other video file | the stream's own layout when the GPU handles it (yuv420p/yuvj420p → `I420`, nv12, yuv444p, gray, rgb24/bgr24/rgba/bgra), so ffmpeg does no conversion. Anything else (10-bit, 4:2:2, odd-sized 4:2:0) falls back to rgb24. `FfmpegOutput::Rgb24` (CLI `--ffmpeg-rgb`) forces the old CPU path. Colour comes from ffprobe's `color_space` / `color_range` tags; yuvj formats are full range. |
| `RawSource<R: Read>` | headerless frames from a file, stdin or any reader; `RawSpec` = `WxH:format[:fps]` | packed planes; a truncated last frame is an error |
| `Y4mSource<R: BufRead>` | YUV4MPEG2 | `I420` (C420jpeg / 420mpeg2 / 420paldv / 420, chroma siting ignored), `I444` (C444), `Gray8` (Cmono) |
| `FrameChannelSource` | frames pushed in-process (see below) | whatever was pushed (formats may vary per frame; the size must not) |

`parse_y4m_header` accepts W, H, F (0:0 means unknown) and C. Interlacing (I) must be `p`
or absent. A and other X tags are ignored. The one exception is ffmpeg's
`XCOLORRANGE=FULL|LIMITED`, which sets the range: a small extension, because ffmpeg writes
it and Y4M has no other way to say the range.

`open_source(path, fps, &SourceOptions { raw, matrix, range, ffmpeg_rgb })` picks the
source:

| input | source |
|---|---|
| `-` with a raw spec | `RawSource` on stdin |
| `-` without a raw spec | `Y4mSource` on stdin |
| file with a raw spec | `RawSource` |
| `*.y4m` | `Y4mSource` |
| directory | PNG dir |
| any other file | ffmpeg |

The matrix and range options override tags and guesses.

### GPU upload + conversion (`brandmask_gpu::frame`, `shaders/frame_convert.wgsl`)

- `GpuFrameOps::upload_frame(&FrameRef) -> Result<GpuRgb>` submits its own work.
  `upload_frame_into(&mut enc, &FrameRef)` records into the caller's encoder, which is what
  the runner uses: upload, convert, gray and downscale go out in one submission.
- Tight RGB8 is written straight into the `GpuRgb` buffer, the same as `upload_rgb`. There
  is no kernel and the result is bit-identical.
- Every other layout is uploaded the same way:
  - Each plane's raw bytes go up as they are, padding included, from the first row to the
    end of the last row's pixels. They land at 4-byte aligned offsets in one storage
    buffer, and a ragged tail is zero-padded to a whole word because `write_buffer` sizes
    must be multiples of `COPY_BUFFER_ALIGNMENT`.
  - One kernel then unpacks the bytes. Each invocation handles 4 pixels and writes 3 whole
    output words, so there are no write races.
- YUV → RGB uses the standard equations with Kr/Kb from the matrix. Limited range is
  (Y − 16)·255/219 and (C − 128)·255/224; full range is Y and C − 128. Chroma is
  nearest-neighbour: each chroma sample covers its 2×2 block.
- `read_rgb(&GpuRgb) -> RgbImage` is one 3·w·h download.

### Host RGB for the CPU stages (`crates/cli/src/run.rs`, `ingest` only)

Two CPU stages read the host RGB frame: occlusion evidence and the detector's
palette/outline probes. Tight RGB8 input (PNG dirs, raw rgb24, ffmpeg rgb24) is moved out of
the `Frame` into the `RgbImage` without a copy. Every other format is read back from the GPU
after conversion. That costs one 11 MB download per frame at 2560×1440, and it shows in
`timing.json` as its own stage, `host_rgb`. The `gray` stage now covers upload, conversion,
gray, downscale and the gray readback. The run.rs diff is limited to `ingest`, the two read
loops, `RunOptions.source` and `resolve_inputs` accepting `-`.

### CLI

```
brandmask run --input - --raw 2560x1440:nv12:30 --out out      # raw NV12 on stdin
brandmask run --input clip.nv12 --raw 2560x1440:nv12 --fps 30 --out out
brandmask run --input clip.y4m --out out                       # auto-detected
ffmpeg -i in.mkv -f yuv4mpegpipe - | brandmask run --input - --out out
brandmask run --input in.mp4 --out out                         # ffmpeg, YUV passed through
  [--yuv-matrix bt601|bt709] [--yuv-range limited|full] [--ffmpeg-rgb]
```

`brandmask run --help` lists these examples.

## Embedding: pushing frames from an application

```rust
use brandmask_core::frame::{Frame, PixelFormat, YuvColor};
use brandmask_core::video::{frame_channel, VideoInfo};

let (tx, source) = frame_channel(VideoInfo { width: 2560, height: 1440, fps: 30.0, frames: None }, 4);
// Hand `source` (a VideoSource) to the pipeline thread; from the decoder/capture thread:
let mut f = tx.recycled_frame().unwrap_or_default();   // reuse a consumed buffer if any
f.reset(2560, 1440, PixelFormat::Nv12);
f.color = YuvColor::BT709_LIMITED;
// copy the decoder's Y and UV planes into f.plane_mut(0) / f.plane_mut(1)
// (or build one with Frame::from_vec(w, h, fmt, buffer, &strides) to keep a padded layout)
tx.push_frame(f)?;     // blocks while 4 frames are queued; errors once the consumer stops
drop(tx);              // ends the stream
```

- The consumer moves each frame out of the channel without copying.
- The consumer's previous buffer goes back through `recycled_frame()`, so a steady
  YUV stream allocates nothing.
- The module docs carry the same example as a doctest that runs.
- `Runner::run_source(&mut dyn VideoSource, out, log)` (cli crate) runs the full pipeline
  on any source, the channel included; `run_clip(path, ..)` is now `open_source` +
  `run_source`. The cli crate is binary-only today, so an external app would need it split
  into a library crate (or the runner moved into one) to call this from outside.

## Tests (analytic ground truth, no CPU reference converter)

- **GPU YUV colours** (`crates/gpu/src/frame.rs`):
  - Inputs: black, white and grey, plus the six saturated primaries and secondaries. Each
    is given as exact 8-bit Y/U/V constants from the BT.601 / BT.709 definitions, for both
    ranges.
  - Formats: NV12, I420 and I444, each tight and with padded, odd row pitches; the padding
    is filled with junk.
  - Checks: neutrals must be exact, and saturated colours within 2 levels (the 8-bit
    rounding of Y/U/V).
  - A mutation check (decoding with the wrong matrix) makes the test fail.
- **Packed formats** (RGB8 / BGR8 / RGBA8 / BGRA8 / Gray8) at 5×3:
  - Pixel counts that are not a multiple of 4.
  - Strides: tight, +1 (odd) and +6, with the last row unpadded.
  - Results must be exact. A tight-RGB8 upload must also give the same gray as
    `upload_rgb`.
- **Y4M**: header parsing including the error cases (bad magic, missing W or H,
  interlaced, `I?`, C422, C420p10, bad F, odd-sized 4:2:0, zero size); a stream read
  including FRAME parameters; truncated data; a missing FRAME marker; an empty stream; a
  non-Y4M stream.
- **RawSource** on an in-memory reader: plane contents, index, pts, buffer reuse, and a
  truncated last frame being an error.
- **FrameChannelSource**: 20 frames in order with mixed formats, end on sender drop,
  buffer recycling, rejection of the wrong size, and `push_frame` failing after the consumer
  drops.
- **FfmpegSource**: H.264 yuv420p comes through as `I420`, and untagged SD is read as
  BT.601. The rgb24 round trip still works (synth's `h264_roundtrip`).

`cargo test --release --workspace` passes locally (WSL, llvmpipe). The GPU tests also pass
on the RTX 3080 Ti and the Radeon iGPU (DX12); see the bench section for two unrelated
failures there.

## End-to-end check (`scripts/check_input_formats.sh`)

The script converts the PNG frames of a synth clip with ffmpeg:

- raw rgb24;
- y4m (4:2:0, BT.709 limited, made with `scale=out_color_matrix=bt709:out_range=tv`);
- raw nv12 and a rawvideo .mkv, both repacked losslessly from that y4m, so they hold the
  same YUV samples (the script checks nv12 -> yuv420p == the y4m payload).

It then runs `brandmask run --library data/library_bench --proposal
data/models/proposal_f8.json --scores data/models/score_calibration.json --masks-only` on each
input, and compares the masks and `detections.jsonl` with the PNG run. It also runs
`brandmask eval` against the clip's ground truth. Local WSL, llvmpipe (software Vulkan).
Outputs are in data/runs/input-check/; the log is logs/input-check.log. `--resume` continues
after an interruption.

### Clips

- data/synth/bench/clip_0000 is the clip the task named. Its PNG baseline already scores
  0% recall (90 GT instances, mostly curved logos; all three brands are in
  library_bench). That is a property of the clip and the detector, not of the input path.
  The clip still checks byte-identity: every input gave zero detections and identical,
  empty masks.
- clip_0001 (one flat agoda logo, 30 frames, 6 keyframes) is the one with detections.
- clip_0002 also has a 0% PNG baseline, so it was stopped after its PNG run.

### clip_0001: `brandmask eval` (row "all", 30 GT instances)

| input | recall | precision | leakage | over-cov | IoU | flicker |
|---|---:|---:|---:|---:|---:|---:|
| png (reference) | 90.00% | 93.10% | 8.44% | 15.39% | 78.47% | 10.59% |
| rgb24 raw file (`--raw 2560x1440:rgb24:30`) | 90.00% | 93.10% | 8.44% | 15.39% | 78.47% | 10.59% |
| y4m file (I420) | 60.00% | 75.00% | 26.25% | 25.61% | 56.89% | 19.38% |
| y4m on stdin | 60.00% | 75.00% | 26.25% | 25.61% | 56.89% | 19.38% |
| nv12 on stdin (`--input - --raw 2560x1440:nv12:30`) | 60.00% | 75.00% | 26.25% | 25.61% | 56.89% | 19.38% |
| rawvideo mkv via ffmpeg (yuv420p passed through) | 60.00% | 75.00% | 26.25% | 25.61% | 56.89% | 19.38% |
| same mkv, `--ffmpeg-rgb` (ffmpeg converts on the CPU) | 76.67% | 100.00% | 29.07% | 8.48% | 63.42% | 19.08% |

### Byte-level comparison

- **rgb24 raw = PNG, byte for byte** on both clips: masks, `detections.jsonl` (29 records on
  clip_0001) and mask IoU 1.0.
- **All four ways of feeding the same YUV samples are identical**: y4m file, y4m on stdin,
  nv12 on stdin and the ffmpeg I420 pass-through give the same masks and the same
  `detections.jsonl`. So NV12 vs I420 plane addressing, the stdin readers and the ffmpeg
  native path agree exactly.
- **YUV vs PNG** (clip_0001):
  - 24 detection records vs 29;
  - 23/29 frames with the same (brand, variant, action) set;
  - binary mask IoU 0.35 (3.41 M vs 2.03 M masked px).
- **ffmpeg's own conversion vs PNG**: 23 records, mask IoU 0.57 (1.45 M px).
- **ffmpeg's conversion vs ours**: mask IoU 0.28.

### Is the YUV drop a conversion bug? No.

Conversion accuracy was measured directly. clip_0000 has no detections, so a run without
`--masks-only` writes the converted frames unmasked. Three frames went through PNG, y4m and
nv12 (data/runs/input-diag/, ffmpeg `psnr` filter, RGB):

| comparison | MSE (avg) | PSNR |
|---|---:|---:|
| PNG run output vs source PNG | 0 | inf (exact) |
| **our GPU conversion of the y4m vs source PNG** | 0.62-0.83 | **49-50 dB** |
| ffmpeg's conversion of the same y4m vs source PNG | 1.84-2.06 | 45-45.5 dB |
| ours vs ffmpeg's | 1.28 | 47 dB |
| nv12 run output vs y4m run output | | byte-identical |

A wrong matrix or range, or swapped U/V planes, would show up here as errors of tens of
levels (PSNR in the 20s). Instead our conversion is closer to the source than ffmpeg's is.
The per-channel errors are below 1 level on average.

### What the detection drop is

The detector on clip_0001 is sensitive to 4:2:0 chroma, whichever converter is used:

| input | frames with track 1 | gap | weak detection |
|---|---|---|---|
| PNG | 1-29 | none | none |
| ffmpeg's conversion | 1-14 | 15-20 | none |
| ours | 1-11 | 19-24 | track 2 at 11-18, score 0.43, badly posed (that is the over-coverage) |

Each of the YUV runs has one or two of its 6 keyframes go differently. On a 30-frame,
single-logo clip, that is the whole difference between 90% and 60-77% recall. Which
keyframe fails depends on the exact chroma values, so one clip cannot separate the two
converters; it would take a larger YUV eval set. What it shows is that 4:2:0 input costs this
detector accuracy, through the palette/colour cues and edges at chroma boundaries. That is
worth measuring on the real eval sets: real footage arrives as 4:2:0 anyway, and the synth
clips are only partly H.264 round-tripped (`p_h264` 0.5).


## Bench: `upload_frame` at 2560x1440 (criterion, Windows DX12)

`crates/cli/benches/pipeline.rs`, group `upload_frame_1440p`: one upload of the raw planes
plus the conversion kernel, waited for (`device.poll`). Run with
`flock logs/gpu.lock scripts/bench_windows.sh --dest /mnt/c/Users/schulace/brandmask-input
--only upload_frame_1440p --tag input2 --gpus nvidia=geforce` (default thread counts, GPU
lock held, other jobs pinned off the bench's CPUs by the watchdog). Logs:
logs/bench-windows-nvidia-input2.log; criterion data in
reports/criterion-windows/upload_frame_1440p/ (baseline `nvidia-input2`). Median [95% CI]:

| case | bytes up / down | RTX 3080 Ti | Radeon iGPU (*) |
|---|---|---:|---:|
| `rgb24` (tight RGB8: straight copy, no kernel) | 11.1 MB / 0 | 0.92 ms [0.91, 0.92] | 2.25 ms [2.24, 2.26] |
| `nv12` (upload + convert) | 5.5 MB / 0 | 0.69 ms [0.68, 0.69] | 2.91 ms [2.91, 2.92] |
| `yuv420p` (I420, upload + convert) | 5.5 MB / 0 | 0.71 ms [0.70, 0.71] | 2.99 ms [2.98, 3.00] |
| `nv12+host_rgb` (upload + convert + RGB readback) | 5.5 MB / 11.1 MB | 3.19 ms [2.97, 3.42] | 7.03 ms [6.75, 7.35] |
| `host_rgb_readback` (readback alone) | 0 / 11.1 MB | 2.31 ms [2.17, 2.47] | 4.26 ms [3.98, 4.57] |

(*) The Radeon column is from the first run (`--tag input`, logs/bench-windows-amd-input.log).
That run used default thread counts and held the GPU lock, but other agents' WSL jobs were
running unrestricted. Its NVIDIA numbers from the same run were 10-30% slower than the
quiet rerun above (e.g. rgb24 1.06 ms, readback 3.01 ms), with the same ordering. The
iGPU was not re-run, because the unrelated `shape_hash` bench setup loses the device
there (below).

- On the discrete GPU, 4:2:0 input uploads faster than RGB (half the bytes), and the
  conversion kernel costs less than the bytes it saves.
- On the iGPU the kernel is the bottleneck: NV12/I420 are ~0.7 ms slower than a plain RGB
  copy. The kernel reads every source byte as a separate u32 load and extracts it, which
  is the obvious thing to optimise (load whole words per row, or a texture-sampling
  variant) if iGPUs matter.
- What the runner pays per non-RGB frame is dominated by the host RGB readback the CPU stages
  need (2.3 ms dGPU / 4.3 ms iGPU), not by the conversion. In the pipelined runner it runs
  on the ingest thread, overlapped with detection and masking.
- GPU tests on both adapters (same runs): all `frame::tests` pass on both, the two
  `upload_frame_*` tests included. Two failures are outside this branch:
  `shape::tests::hit_overflow_keeps_the_best_scoring_hits` on both GPUs and
  `frame::tests::resample_box_averages_crops_and_copies` on the AMD iGPU (45 vs 46 on an
  exact .5 tie in the box downscale). This branch touches neither: `shape.rs` and the
  box-downscale kernel are unchanged since the baseline.
- After the upload group, the AMD run lost the device in the pre-existing `shape_hash`
  bench. Its setup runs even when it is filtered out, and the brute-force matcher over 2000
  templates trips the Windows watchdog on the iGPU. The upload numbers above had already
  been recorded, so only the copy of AMD's criterion data back to WSL was skipped.


## Limitations

- **Chroma**: upsampling is nearest-neighbour, and chroma siting is ignored (420jpeg,
  420mpeg2 and paldv are all treated alike). On the synth frames this is already closer to
  the source than ffmpeg's own conversion (see the end-to-end section). Bilinear,
  siting-aware upsampling would still look smoother at chroma edges on real footage.
- **8-bit only**: there is no P010 / 10-bit, 4:2:2, YUYV/UYVY or alpha-carrying YUV input.
  ffmpeg inputs in those layouts fall back to rgb24 on the CPU.
- **Colour metadata**:
  - Y4M has no matrix field, so untagged input relies on the height heuristic or
    `--yuv-matrix`.
  - ffmpeg's own RGB→YUV conversion defaults to BT.601 regardless of size. A y4m made with
    plain `ffmpeg -pix_fmt yuv420p` from 1440p RGB therefore needs `--yuv-matrix bt601`,
    or should be made with `-vf scale=out_color_matrix=bt709`.
  - Primaries and transfer are not converted. The frame is used in its own RGB.
- **Host RGB readback**: non-RGB input still pays one RGB readback per frame for the CPU
  stages, and it happens eagerly in ingest. Ingest overlaps it when pipelined, but it is
  still PCIe traffic.
- **Size limits**: frames whose RGB (3·w·h) or strided raw planes exceed the 128 MB
  storage-binding limit are rejected. For RGB that is about 6.5K × 6.5K, so 1440p and 4K
  are fine.
- **Raw files**: raw input is tightly packed only. Padded strides are supported for
  in-process frames (`Frame::from_vec`), not for raw files.

## What remains

- **Hardware decode straight to GPU memory**: NVDEC / D3D11VA / VAAPI / VideoToolbox
  surfaces imported into wgpu would remove the host round trip. For example, a
  D3D12/Vulkan external-memory NV12 texture, read by a texture-sampling variant of the
  convert kernel. wgpu has no portable external-memory import, so this needs per-backend
  `wgpu-hal` interop.
- **Lazy host RGB**: read RGB back only on keyframes, or when occlusion actually runs for a
  track. Better still, move occlusion evidence and the palette probes to the GPU so that no
  host RGB is needed at all.
- **Library crate for the runner**: `Runner::run_source` exists, but lives in the binary-only
  cli crate; an embedding app needs it in a library crate.
- **Output side**: a symmetric generic `VideoSink`, for example raw NV12 out converted on
  the GPU, so the masked frame need not be downloaded as RGB.
- **Detector on 4:2:0**: the end-to-end check shows the detector losing keyframes on 4:2:0
  input, with either converter. The fix is to evaluate on YUV versions of the eval sets, and
  to synthesise and calibrate with chroma subsampling always on, since real footage is
  4:2:0.
- **Faster convert kernel on iGPUs**: read whole words per row instead of one u32 load per
  byte, or sample a texture. NV12 is ~0.7 ms slower than an RGB copy on the Radeon iGPU.
- **GPU buffer reuse**: `upload_frame` allocates its raw-plane and RGB buffers per frame,
  as `upload_rgb` did before. A small pool would remove that.
- **More formats**: bilinear, siting-aware chroma; P010 / 10-bit; YUYV.

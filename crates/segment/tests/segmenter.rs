//! GPU tests: the input kernel against analytic values, the Burn net against the PyTorch
//! reference outputs exported with the model (model/reference.json), end to end on a real frame.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use image::{Rgb, RgbImage};
use serde::Deserialize;

use brandmask_gpu::{GpuContext, GpuFrameOps};
use brandmask_segment::burn_net::{NET_H, NET_W};
use brandmask_segment::{BurnSegNet, SegNet, SegmentConfig, Segmenter};

#[derive(Deserialize)]
struct RefFrame {
    path: String,
    prob: Vec<f32>,
}

#[derive(Deserialize)]
struct Reference {
    stride: usize,
    w: u32,
    h: u32,
    hash: Vec<f32>,
    frames: Vec<RefFrame>,
}

fn reference() -> Reference {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/reference.json");
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}

/// The exporter's hash input: u8 value ((i * 2654435761 mod 2^32) >> 13) & 255 over the flat
/// CHW index, then / 255 - 0.5.
fn hash_input(n: usize) -> Vec<f32> {
    (0..n as u64).map(|i| ((((i * 2654435761) & 0xFFFF_FFFF) >> 13) & 255) as f32 / 255.0 - 0.5).collect()
}

fn max_diff(got: &[f32], want: &[f32]) -> f32 {
    got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max)
}

#[test]
fn input_kernel_area_averages_normalises_and_pads() {
    let ctx = Arc::new(GpuContext::new().unwrap());
    let ops = GpuFrameOps::new(ctx.clone());
    let seg = Segmenter::new(ctx.clone(), SegmentConfig::default()).unwrap();
    // 2560x1440: every 4x4 block has one colour, so each net pixel is exactly that colour.
    let r = |bx: u32, by: u32| ((bx * 7 + by * 3) % 256) as u8;
    let img = RgbImage::from_fn(2560, 1440, |x, y| Rgb([r(x / 4, y / 4), 255 - r(x / 4, y / 4), 100]));
    let v = seg.input_values(&ops.upload_rgb(&img)).unwrap();
    let n = (NET_W * NET_H) as usize;
    assert_eq!(v.len(), 3 * n);
    let mut worst = 0f32;
    for y in 0..NET_H {
        for x in 0..NET_W {
            let i = (y * NET_W + x) as usize;
            let want = if y < 360 { [r(x, y) as f32 / 255.0 - 0.5, (255 - r(x, y)) as f32 / 255.0 - 0.5, 100.0 / 255.0 - 0.5] } else { [0.0; 3] };
            for c in 0..3 {
                worst = worst.max((v[c * n + i] - want[c]).abs());
            }
        }
    }
    assert!(worst < 1e-5, "max error {worst}");
    // 1280x720 (scale 2) with a 1-px checkerboard: every net pixel averages to 127.5.
    let img = RgbImage::from_fn(1280, 720, |x, y| if (x + y) % 2 == 0 { Rgb([255, 0, 255]) } else { Rgb([0, 255, 0]) });
    let v = seg.input_values(&ops.upload_rgb(&img)).unwrap();
    let worst = (0..3).flat_map(|c| (0..360 * 640).map(move |i| c * n + i)).map(|k| v[k].abs()).fold(0.0, f32::max);
    assert!(worst < 1e-5, "checkerboard max |v| {worst}");
}

#[test]
fn burn_net_matches_pytorch_reference_on_hash_input() {
    let rf = reference();
    let ctx = Arc::new(GpuContext::new().unwrap());
    let net = BurnSegNet::new(&ctx).unwrap();
    assert_eq!(net.size(), (rf.w, rf.h));
    let n = (rf.w * rf.h) as usize;
    let input = net.new_input().unwrap();
    ctx.queue.write_buffer(&input.buffer.buffer, input.buffer.offset, bytemuck::cast_slice(&hash_input(3 * n)));
    ctx.queue.submit([]);
    let out = net.run(input).unwrap();
    let got: Vec<f32> = ctx.read_back_at(&out.buffer, (out.offset / 4) as usize, n).unwrap();
    let sampled: Vec<f32> = got.iter().step_by(rf.stride).copied().collect();
    let d = max_diff(&sampled, &rf.hash);
    eprintln!("hash input: max |burn - pytorch| = {d:.2e} over {} values", sampled.len());
    assert!(d < 1e-4, "max diff {d}");
}

#[test]
fn segmenter_matches_pytorch_reference_on_real_frames() {
    let rf = reference();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let ctx = Arc::new(GpuContext::new().unwrap());
    let ops = GpuFrameOps::new(ctx.clone());
    let seg = Segmenter::new(ctx.clone(), SegmentConfig::default()).unwrap();
    for f in &rf.frames {
        let p = root.join(&f.path);
        if !p.exists() {
            eprintln!("skipping {} (not present)", f.path);
            continue;
        }
        let img = image::open(&p).unwrap().to_rgb8();
        let (prob, _) = seg.maps(&ops.upload_rgb(&img)).unwrap();
        // The reference ran on PIL's u8 downscale (rounded), the GPU kernel keeps f32: allow a
        // little more than the u8 quantisation of the probability map.
        let (w, h) = prob.dimensions();
        let mut worst = 0f32;
        let mut n = 0;
        for (k, want) in f.prob.iter().enumerate() {
            let i = k * rf.stride;
            let (x, y) = ((i as u32) % rf.w, (i as u32) / rf.w);
            if x >= w || y >= h {
                continue;
            }
            worst = worst.max((prob.get_pixel(x, y)[0] as f32 / 255.0 - want).abs());
            n += 1;
        }
        eprintln!("{}: max |gpu - pytorch| = {worst:.3} over {n} values", f.path);
        assert!(worst < 0.03, "{}: max diff {worst}", f.path);
    }
}

//! Stage-1 segmenter speed per 1440p frame (criterion). Run natively on Windows for real
//! numbers: scripts/seg_bench_windows.sh (holds logs/gpu.lock).
//!
//! Groups (one real 2560x1440 synth frame; BRANDMASK_BENCH_CLIP overrides the clip dir,
//! default data/synth/bench/clip_0000):
//! - `seg_1440p/upload_to_segments`: upload + downscale + net + post kernel + read-back +
//!   connected components: everything per frame up to the segments on the host.
//! - `seg_1440p/upload_to_segments_and_upsample`: the same plus the kept mask's upload and the
//!   edge-aware upsampling to 1440p (GPU wait, no read-back of the full mask).
//! - `seg_1440p/gpu_infer`: upload + downscale + net + post kernel, waiting for the GPU (no
//!   read-back, no CPU post-processing).
//! - `seg_1440p/net_only`: the net on a prepared input, waiting for the GPU.
//! - `seg_1440p/components_cpu`: connected components on the read-back maps.

use std::env;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion};
use image::RgbImage;

use brandmask_gpu::{wgpu, GpuContext, GpuFrameOps, GpuMaskUpsampler, UpsampleConfig};
use brandmask_segment::{find_segments, BurnSegNet, SegNet, SegmentConfig, Segmenter};

fn frame() -> RgbImage {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let clip: PathBuf = root.join(env::var("BRANDMASK_BENCH_CLIP").unwrap_or_else(|_| "data/synth/bench/clip_0000".into()));
    let p = clip.join("frames/000000.png");
    let img = image::open(&p).unwrap_or_else(|e| panic!("bench frame {}: {e}", p.display())).to_rgb8();
    assert_eq!(img.dimensions(), (2560, 1440), "bench frame must be 1440p");
    img
}

fn wait(ctx: &GpuContext) {
    ctx.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
}

fn bench_segmenter(c: &mut Criterion) {
    let img = frame();
    let ctx = Arc::new(GpuContext::new().unwrap());
    eprintln!("adapter: {}", ctx.describe());
    let ops = GpuFrameOps::new(ctx.clone());
    let cfg = SegmentConfig::default();
    let seg = Segmenter::new(ctx.clone(), cfg.clone()).unwrap();
    let up = GpuMaskUpsampler::new(ctx.clone(), UpsampleConfig::default());
    // warm-up: pipeline compilation and Burn's autotuning
    for _ in 0..5 {
        black_box(seg.segment(&ops.upload_rgb(&img)).unwrap());
    }
    let o = seg.segment(&ops.upload_rgb(&img)).unwrap();
    eprintln!("bench frame: {} segments", o.segments.len());

    let mut g = c.benchmark_group("seg_1440p");
    g.sample_size(60).measurement_time(Duration::from_secs(8)).warm_up_time(Duration::from_secs(2));
    g.bench_function("upload_to_segments", |b| b.iter(|| black_box(seg.segment(&ops.upload_rgb(&img)).unwrap())));
    g.bench_function("upload_to_segments_and_upsample", |b| {
        b.iter(|| {
            let rgb = ops.upload_rgb(&img);
            let o = seg.segment(&rgb).unwrap();
            let low = ops.upload_gray(&o.mask);
            let mut enc = ops.encoder();
            let a = up.upsample(&mut enc, &rgb, &low).unwrap();
            ops.submit(enc);
            wait(&ctx);
            black_box((o.segments, a))
        })
    });
    g.bench_function("gpu_infer", |b| {
        b.iter(|| {
            let rgb = ops.upload_rgb(&img);
            let r = seg.infer(&rgb).unwrap();
            wait(&ctx);
            black_box(r)
        })
    });
    let net = BurnSegNet::new(&ctx).unwrap();
    g.bench_function("net_only", |b| {
        b.iter(|| {
            let input = net.new_input().unwrap();
            let out = net.run(input).unwrap();
            wait(&ctx);
            black_box(out)
        })
    });
    g.bench_function("components_cpu", |b| b.iter(|| black_box(find_segments(&o.raw_mask, &o.prob, o.scale, &cfg))));
    g.finish();
}

criterion_group!(benches, bench_segmenter);
criterion_main!(benches);

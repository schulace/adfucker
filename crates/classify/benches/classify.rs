//! Stage-2 classifier speed on the GPU at 1440p: crop extraction, embedding (Burn), head
//! (prototype scores, readback), and all three, for 1, 8 and 32 crops.
//!
//!     cargo bench -p brandmask-classify --bench classify
//!
//! Needs the student export in data/models/stage2 (or BRANDMASK_STAGE2_MODEL). The frame is
//! a procedural 2560x1440 pattern (timing does not depend on content); boxes are 40-400 px.
//! Every measured iteration ends with a host sync (the head's readback, or a device poll).

use std::env;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{activation, Tensor};
use image::{Rgb, RgbImage};

use brandmask_classify::{BurnGpu, Classifier, ConvMode, EmbedModel, Level, LevelConfig, StudentNet, DEFAULT_MODEL_DIR};
use brandmask_core::geom::BBox;
use brandmask_gpu::{wgpu, GpuContext, GpuFrameOps, GpuRgb};

const SIZES: [usize; 3] = [1, 8, 32];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Deterministic boxes spread over the frame, longest side 40..400 px.
fn boxes(n: usize, w: u32, h: u32) -> Vec<BBox> {
    (0..n)
        .map(|i| {
            let r = (i as u64).wrapping_mul(0x9E3779B97F4A7C15) >> 11;
            let side = 40.0 + (r % 361) as f64;
            let aspect = 0.4 + ((r >> 9) % 60) as f64 / 100.0;
            let x0 = ((r >> 17) % (w as u64 - 420)) as f64;
            let y0 = ((r >> 33) % (h as u64 - 420)) as f64;
            BBox { x0, y0, x1: x0 + side, y1: y0 + side * aspect }
        })
        .collect()
}

fn sync(ctx: &GpuContext) {
    ctx.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).expect("device poll");
}

struct Setup {
    ctx: Arc<GpuContext>,
    cls: Classifier,
    /// The same network with Burn's direct conv2d (for comparison).
    direct: StudentNet,
    frame: GpuRgb,
}

fn setup() -> Option<Setup> {
    let dir = env::var("BRANDMASK_STAGE2_MODEL").map(PathBuf::from).unwrap_or_else(|_| root().join(DEFAULT_MODEL_DIR));
    if !dir.join("student.safetensors").exists() {
        eprintln!("no stage-2 export in {}; skipping", dir.display());
        return None;
    }
    let ctx = Arc::new(GpuContext::new().expect("GPU adapter"));
    eprintln!("gpu: {}", ctx.describe());
    let gpu = BurnGpu::new(ctx.clone()).expect("Burn on our device");
    let cls = Classifier::load(&gpu, &dir).expect("stage-2 model");
    let mut direct = StudentNet::load(&gpu, &dir).expect("stage-2 model");
    direct.set_conv_mode(ConvMode::Direct);
    let img = RgbImage::from_fn(2560, 1440, |x, y| {
        let h = x.wrapping_mul(2654435761) ^ y.wrapping_mul(40503);
        Rgb([(h >> 7) as u8, (x / 10) as u8, (y / 6) as u8])
    });
    let frame = GpuFrameOps::new(ctx.clone()).upload_rgb(&img);
    sync(&ctx);
    Some(Setup { ctx, cls, direct, frame })
}

fn bench_stage2(c: &mut Criterion) {
    let Some(mut s) = setup() else { return };
    // Burn autotunes its conv / matmul kernels per shape on first use: run every size a few
    // times before measuring.
    for n in SIZES {
        let b = boxes(n, 2560, 1440);
        for _ in 0..5 {
            black_box(s.cls.classify(&s.frame, &b).unwrap());
        }
    }
    let mut g = c.benchmark_group("stage2");
    for n in SIZES {
        let b = boxes(n, 2560, 1440);
        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::new("crops", n), &b, |bch, b| {
            bch.iter(|| {
                let crops = s.cls.crops(&s.frame, b).unwrap();
                sync(&s.ctx);
                crops
            })
        });
        let crops = s.cls.crops(&s.frame, &b).unwrap();
        g.bench_with_input(BenchmarkId::new("embed", n), &crops, |bch, crops| {
            bch.iter(|| s.cls.embed(crops).to_vec().unwrap())
        });
        for _ in 0..3 {
            black_box(s.direct.embed(&crops).to_vec().unwrap());
        }
        g.bench_with_input(BenchmarkId::new("embed_direct_conv", n), &crops, |bch, crops| bch.iter(|| s.direct.embed(crops).to_vec().unwrap()));
        let e = s.cls.embed(&crops);
        g.bench_with_input(BenchmarkId::new("head", n), &e, |bch, e| bch.iter(|| s.cls.decisions(&s.cls.scores(e).unwrap())));
        g.bench_with_input(BenchmarkId::new("all_brand", n), &b, |bch, b| bch.iter(|| s.cls.classify(&s.frame, b).unwrap()));
    }
    s.cls.set_level(&LevelConfig::new(Level::Custom, &root())).expect("custom groups");
    for n in SIZES {
        let b = boxes(n, 2560, 1440);
        for _ in 0..3 {
            black_box(s.cls.classify(&s.frame, &b).unwrap());
        }
        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::new("all_custom", n), &b, |bch, b| bch.iter(|| s.cls.classify(&s.frame, b).unwrap()));
    }
    g.finish();
}

/// Where the embedding time goes: single Burn ops and op chains on the shared device, each
/// iteration ending with a one-value readback.
fn bench_burn_ops(c: &mut Criterion) {
    let ctx = Arc::new(GpuContext::new().expect("GPU adapter"));
    let gpu = BurnGpu::new(ctx).expect("Burn on our device");
    let mut g = c.benchmark_group("burn_ops");
    let read = |t: Tensor<4>| t.sum().into_scalar::<f32>();
    let x = gpu.tensor(vec![0.5f32; 32 * 48 * 48], [1, 32, 48, 48]);
    g.bench_function("readback_only", |b| b.iter(|| read(x.clone())));
    g.bench_function("relu_x1", |b| b.iter(|| read(activation::relu(x.clone()))));
    g.bench_function("relu_x40", |b| {
        b.iter(|| {
            let mut y = x.clone();
            for _ in 0..40 {
                y = activation::relu(y);
            }
            read(y)
        })
    });
    for n in [1usize, 32] {
        let xin = gpu.tensor(vec![0.5f32; n * 48 * 24 * 24], [n, 48, 24, 24]);
        let w = gpu.tensor(vec![0.01f32; 48 * 48 * 9], [48, 48, 3, 3]);
        let bias = gpu.tensor(vec![0.0f32; 48], [48]);
        let opts = ConvOptions::new([1, 1], [1, 1], [1, 1], 1);
        g.bench_with_input(BenchmarkId::new("conv48_24px_x1", n), &n, |b, _| b.iter(|| read(conv2d(xin.clone(), w.clone(), Some(bias.clone()), opts.clone()))));
        g.bench_with_input(BenchmarkId::new("conv48_24px_x10", n), &n, |b, _| {
            b.iter(|| {
                let mut y = xin.clone();
                for _ in 0..10 {
                    y = conv2d(y, w.clone(), Some(bias.clone()), opts.clone());
                }
                read(y)
            })
        });
    }
    g.finish();
}

fn config() -> Criterion {
    Criterion::default().warm_up_time(Duration::from_millis(500)).measurement_time(Duration::from_secs(2)).without_plots()
}

criterion_group! { name = benches; config = config(); targets = bench_stage2, bench_burn_ops }
criterion_main!(benches);

//! Mask tracking cost per frame (criterion): LK flow of region or edge points vs block matching.
//!
//! The frame is a real 640x360 ad frame (BRANDMASK_BENCH_FRAME, default the first frame under
//! data/real_ads/frames) upscaled to 1080p / 1440p; the next frame is it moved by a small
//! similarity. Segments are squares of 40 / 120 / 300 input pixels spread over the frame.
//!
//! Groups:
//! - `prep/<res>/<what>`: per-frame work shared by all segments, from the RGB frame on the GPU:
//!   `gray640` = gray + area downscale to 640 wide (run2's motion.prep, all block matching
//!   needs), `pyr640` / `pyr1280` / `pyr_full` = that plus the LK pyramid at 640 / 1280 / full
//!   width. Waits for the GPU.
//! - `track/<res>/<method>/<n>x<size>`: tracking n segments for one frame at 640 wide, with
//!   the frames prepared: point sampling, upload, one LK launch (or block matching), read-back
//!   and the per-segment robust fit (homography) on the CPU. `region256` / `edges64`: about 256
//!   grid / 64 boundary points per segment; `region256_kp`: region with carried points (about
//!   twice the points); `block`: run2's block matching (±12 px).
//! - `lk_points/<n>`: the LK kernel alone (with upload and read-back) for n points.

use std::env;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use brandmask_core::geom::{pt, Pt};
use brandmask_core::rng::Rng;
use brandmask_core::warp::{Homography, Similarity, Warp};
use brandmask_gpu::{FlowConfig, GpuContext, GpuFlow, GpuFrameOps, GpuRgb};
use brandmask_track::tracker::{Carried, TrackFrame, TrackerConfig};
use brandmask_track::{Method, Model, Tracker};
use criterion::{criterion_group, criterion_main, Criterion};
use image::{imageops, RgbImage};

fn source_frame() -> RgbImage {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path: Option<PathBuf> = env::var("BRANDMASK_BENCH_FRAME").ok().map(PathBuf::from).or_else(|| {
        let frames = root.join("data/real_ads/frames");
        let mut vids: Vec<PathBuf> = std::fs::read_dir(&frames).ok()?.filter_map(|e| e.ok().map(|e| e.path())).collect();
        vids.sort();
        let mut imgs: Vec<PathBuf> = std::fs::read_dir(vids.first()?).ok()?.filter_map(|e| e.ok().map(|e| e.path())).collect();
        imgs.sort();
        imgs.first().cloned()
    });
    match path.and_then(|p| image::open(&p).ok()) {
        Some(i) => i.to_rgb8(),
        None => {
            eprintln!("warning: no bench frame (set BRANDMASK_BENCH_FRAME); using a synthetic texture");
            RgbImage::from_fn(640, 360, |x, y| {
                let v = (128.0 + 60.0 * ((x as f32) * 0.21).sin() * ((y as f32) * 0.17).cos()) as u8;
                image::Rgb([v, v.wrapping_add(40), 255 - v])
            })
        }
    }
}

/// `img` moved by a small similarity about its centre (nearest sampling is enough here).
fn moved(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let s = Similarity { scale: 1.01, angle: 0.01, tx: 0.0, ty: 0.0 };
    let c = pt(w as f64 / 2.0, h as f64 / 2.0);
    let inv = Homography::from_similarity(&s).inverse().unwrap();
    RgbImage::from_fn(w, h, |x, y| {
        let q = inv.map(&pt(x as f64 - c.x - 6.0, y as f64 - c.y - 3.0));
        let (sx, sy) = ((q.x + c.x).round().clamp(0.0, w as f64 - 1.0) as u32, (q.y + c.y).round().clamp(0.0, h as f64 - 1.0) as u32);
        *img.get_pixel(sx, sy)
    })
}

/// `n` squares of `size` input pixels on a grid over the frame, in work-resolution pixels.
fn segments(n: usize, size: f64, in_w: u32, in_h: u32, scale: f64) -> Vec<Vec<Vec<Pt>>> {
    let cols = (n as f64).sqrt().ceil() as usize;
    let rows = n.div_ceil(cols);
    (0..n)
        .map(|i| {
            let (cx, cy) = ((i % cols) as f64 + 0.5, (i / cols) as f64 + 0.5);
            let (x, y) = (cx * in_w as f64 / cols as f64 - size / 2.0, cy * in_h as f64 / rows as f64 - size / 2.0);
            let (x, y, s) = (x.max(8.0) / scale, y.max(8.0) / scale, size / scale);
            vec![vec![pt(x, y), pt(x + s, y), pt(x + s, y + s), pt(x, y + s)]]
        })
        .collect()
}

fn bench(c: &mut Criterion) {
    let ctx = Arc::new(GpuContext::new().unwrap());
    eprintln!("adapter: {}", ctx.describe());
    let ops = GpuFrameOps::new(ctx.clone());
    let tracker = Tracker::new(ctx.clone(), TrackerConfig::default());
    tracker.warm_up().unwrap();
    let src = source_frame();
    let wait = || ctx.sync().unwrap();

    for (res, (w, h)) in [("1080p", (1920u32, 1080u32)), ("1440p", (2560, 1440))] {
        let a = imageops::resize(&src, w, h, imageops::FilterType::CatmullRom);
        let b = moved(&a);
        let (ga, gb): (GpuRgb, GpuRgb) = (ops.upload_rgb(&a), ops.upload_rgb(&b));
        let small = |rgb: &GpuRgb, width: u32| ops.downscale(&ops.gray(rgb), w as f64 / width as f64).unwrap();

        let mut g = c.benchmark_group(format!("prep/{res}"));
        g.sample_size(30).measurement_time(Duration::from_secs(2)).warm_up_time(Duration::from_millis(500));
        g.bench_function("gray640", |bn| bn.iter(|| {
            let s = small(&ga, 640);
            wait();
            black_box(s)
        }));
        for (name, width) in [("pyr640", 640u32), ("pyr1280", 1280), ("pyr_full", w)] {
            g.bench_function(name, |bn| bn.iter(|| {
                let f = tracker.prepare(small(&ga, width), true);
                wait();
                black_box(f)
            }));
        }
        g.finish();

        let prev: TrackFrame = tracker.prepare(small(&ga, 640), true);
        let cur: TrackFrame = tracker.prepare(small(&gb, 640), true);
        let scale = w as f64 / 640.0;
        let mut g = c.benchmark_group(format!("track/{res}"));
        g.sample_size(20).measurement_time(Duration::from_millis(1500)).warm_up_time(Duration::from_millis(300));
        let methods = [
            ("block", Method::Block { radius: 12 }, false),
            ("region256", Method::Region { max_pts: 256, model: Model::Homography }, false),
            ("region256_kp", Method::Region { max_pts: 256, model: Model::Homography }, true),
            ("edges64", Method::Edges { max_pts: 64, inset: 0.0, model: Model::Homography }, false),
        ];
        for size in [40.0, 120.0, 300.0] {
            for n in [1usize, 4, 16, 32] {
                let masks = segments(n, size, w, h, scale);
                for (name, m, kp) in &methods {
                    // Carried points as after a step: about one point set's worth per mask.
                    let carried: Vec<Carried> = masks.iter().map(|mk| Carried { pts: tracker.points(m, mk, 640, 360) }).collect();
                    let mut rng = Rng::new(1);
                    g.bench_function(format!("{name}/{n}x{size}"), |bn| {
                        bn.iter(|| {
                            let mut cs = carried.clone();
                            let r = tracker.step(m, &prev, &cur, &masks, None, kp.then_some(&mut cs[..]), &mut rng).unwrap();
                            black_box(r)
                        })
                    });
                }
            }
        }
        g.finish();
    }

    // The LK kernel alone vs point count.
    let a = ops.upload_rgb(&imageops::resize(&src, 640, 360, imageops::FilterType::CatmullRom));
    let b = ops.upload_rgb(&moved(&imageops::resize(&src, 640, 360, imageops::FilterType::CatmullRom)));
    let flow = GpuFlow::new(ctx.clone(), FlowConfig::default());
    let (pa, pb) = (flow.pyramid(&ops.gray(&a)), flow.pyramid(&ops.gray(&b)));
    let mut g = c.benchmark_group("lk_points");
    g.sample_size(20).measurement_time(Duration::from_secs(2)).warm_up_time(Duration::from_millis(300));
    for n in [64usize, 256, 1024, 4096, 16384] {
        let pts: Vec<[f32; 2]> = (0..n).map(|i| [10.0 + (i * 7 % 620) as f32, 10.0 + (i * 13 % 340) as f32]).collect();
        g.bench_function(format!("{n}"), |bn| bn.iter(|| black_box(flow.track(&pa, &pb, &pts).unwrap())));
    }
    g.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);

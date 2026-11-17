//! Per-stage pipeline benchmarks on representative data: libraries built from the real
//! fetched logos and 1440p synthetic frames composited from them.
//!
//! Prepare fixtures first (bash, tmux, resumable; no timing):
//!     scripts/prep_bench_fixtures.sh
//! then:
//!     cargo bench -p brandmask-cli
//!     cargo bench -p brandmask-cli -- shape             # one group
//! Fixture paths can be overridden with BRANDMASK_BENCH_LIB and BRANDMASK_BENCH_CLIP
//! (relative to the workspace root).

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkGroup, BenchmarkId, Criterion, SamplingMode, Throughput};
use criterion::measurement::WallTime;
use image::{GrayImage, Luma, RgbImage};
use rayon::prelude::*;

use brandmask_core::frame::{Frame, PixelFormat, YuvColor};
use brandmask_core::geom::{pt, Pt};
use brandmask_core::raster::to_gray;
use brandmask_core::rng::Rng;
use brandmask_core::timing::format_breakdown;
use brandmask_core::video::frame_name;
use brandmask_core::warp::{Homography, Similarity, Warp};
use brandmask_detect::index::SharedIndex;
use brandmask_detect::proposal::ProposalModel;
use brandmask_detect::preprocess::gpu_pyramid;
use brandmask_detect::ransac::{ransac_homography, RansacConfig};
use brandmask_detect::{extractor_by_name, Detector, DetectorConfig};
use brandmask_gpu::{wgpu, GpuFrameOps, GpuGray, GpuMasker};
use brandmask_gpu::{GpuContext, GpuHashShapeMatcher, GpuShapeMatcher, HashConfig, ShapeConfig, ShapeMatch};
use brandmask_library::edges::{build_edge_templates, EdgeConfig};
use brandmask_library::{EdgeTemplate, Library, Route};
use brandmask_mask::{region_geometry, template_hulls, FillMode, HullConfig, RegionConfig};
use brandmask_synth::FrameLabels;
use brandmask_track::{PointTracker, PyramidalLk};

// ------------------------------------------------------------------ fixtures

struct Fixtures {
    frame0: RgbImage,
    frame1: RgbImage,
    labels: FrameLabels,
    lib: Library,
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture_path(var: &str, default: &str) -> PathBuf {
    workspace_root().join(env::var(var).unwrap_or_else(|_| default.to_string()))
}

fn load_fixtures() -> Result<Fixtures, String> {
    let clip = fixture_path("BRANDMASK_BENCH_CLIP", "data/synth/bench/clip_0000");
    let lib = fixture_path("BRANDMASK_BENCH_LIB", "data/library_bench");
    let open = |i: usize| image::open(clip.join("frames").join(frame_name(i))).map(|im| im.to_rgb8()).map_err(|e| format!("{}: {e}", clip.display()));
    let frame0 = open(0)?;
    let frame1 = open(1)?;
    let first_line = fs::read_to_string(clip.join("labels.jsonl")).map_err(|e| e.to_string())?.lines().next().unwrap_or_default().to_string();
    let labels: FrameLabels = serde_json::from_str(&first_line).map_err(|e| e.to_string())?;
    let lib = Library::load(&lib).map_err(|e| format!("{e:#}"))?;
    Ok(Fixtures { frame0, frame1, labels, lib })
}

/// Loaded once per bench binary; `None` (with a message) when fixtures are missing.
fn fixtures() -> Option<&'static Fixtures> {
    static F: OnceLock<Option<Fixtures>> = OnceLock::new();
    F.get_or_init(|| match load_fixtures() {
        Ok(f) => {
            eprintln!("fixtures: {}x{} frames, {} library variants", f.frame0.width(), f.frame0.height(), f.lib.entries.len());
            Some(f)
        }
        Err(e) => {
            eprintln!("bench fixtures missing ({e}); run scripts/prep_bench_fixtures.sh first");
            None
        }
    })
    .as_ref()
}

/// One GPU context for the whole bench binary.
fn gpu() -> Arc<GpuContext> {
    static G: OnceLock<Arc<GpuContext>> = OnceLock::new();
    G.get_or_init(|| {
        let g = Arc::new(GpuContext::new().expect("GPU adapter"));
        eprintln!("gpu: {}", g.describe());
        g
    })
    .clone()
}

/// Whole-suite budget: the full run must finish in ~90 s on a desktop GPU. Fast benches get
/// short windows (see `config`); slow ones (>= ~50 ms/iter) run criterion's minimum: one
/// warm-up iteration, then 10 samples of exactly one iteration each.
fn slow_group<'a>(c: &'a mut Criterion, name: &str) -> BenchmarkGroup<'a, WallTime> {
    let mut g = c.benchmark_group(name);
    g.sampling_mode(SamplingMode::Flat).sample_size(10).measurement_time(Duration::from_millis(100)).warm_up_time(Duration::from_millis(1));
    g
}

fn config() -> Criterion {
    Criterion::default().warm_up_time(Duration::from_millis(300)).measurement_time(Duration::from_secs(1)).without_plots()
}

fn frame_ops() -> GpuFrameOps {
    GpuFrameOps::new(gpu())
}

/// The frame uploaded and converted to gray on the GPU (what the runner does per frame).
fn gpu_gray(ops: &GpuFrameOps, frame: &RgbImage) -> GpuGray {
    let rgb = ops.upload_rgb(frame);
    let mut enc = ops.encoder();
    let g = ops.gray(&mut enc, &rgb);
    ops.submit(enc);
    g
}

/// Area downscale by `ds` + CLAHE on the GPU (detector preprocessing), read back.
fn gpu_prep(ops: &GpuFrameOps, g: &GpuGray, ds: f64) -> GrayImage {
    let cfg = DetectorConfig::default();
    let mut enc = ops.encoder();
    let small = ops.downscale(&mut enc, g, ds).unwrap();
    let out = ops.clahe(&mut enc, &small, cfg.clahe_tiles, cfg.clahe_clip);
    ops.submit(enc);
    ops.read_gray(&out).unwrap()
}

/// Detector input for a 1440p keyframe: half resolution + CLAHE (what the whole-frame
/// keyframe path feeds the extractor).
fn half_res_clahe(f: &Fixtures) -> GrayImage {
    let ops = frame_ops();
    gpu_prep(&ops, &gpu_gray(&ops, &f.frame0), 2.0)
}

/// Shape pyramid of the frame (base `ds`, CLAHE) on the GPU.
fn gpu_shape_levels(ops: &GpuFrameOps, frame: &RgbImage, ds: f64) -> (GpuGray, Vec<GpuGray>) {
    let cfg = DetectorConfig::default();
    let g = gpu_gray(ops, frame);
    let mut enc = ops.encoder();
    let small = ops.downscale(&mut enc, &g, ds).unwrap();
    let base = ops.clahe(&mut enc, &small, cfg.clahe_tiles, cfg.clahe_clip);
    let levels = gpu_pyramid(ops, &mut enc, base, cfg.shape_level_step, 64).unwrap();
    ops.submit(enc);
    (g, levels)
}

fn shape_templates(lib: &Library) -> Vec<(usize, &[EdgeTemplate])> {
    lib.entries.iter().enumerate().filter(|(_, e)| e.info.texture.route == Route::Shape && !e.edges.is_empty()).map(|(i, e)| (i, e.edges.as_slice())).collect()
}

// ------------------------------------------------------------------ benches

/// GPU frame preprocessing, each including its readback (the sync point a caller pays).
fn bench_preprocess(c: &mut Criterion) {
    let Some(f) = fixtures() else { return };
    let ops = frame_ops();
    let g_gpu = gpu_gray(&ops, &f.frame0);
    let mut g = c.benchmark_group("preprocess");
    // Per frame in the runner: upload RGB, gray on the GPU, read gray back for tracking.
    g.bench_function("gpu_upload_gray_readback_1440p", |b| b.iter(|| ops.read_gray(&gpu_gray(&ops, black_box(&f.frame0))).unwrap()));
    // Keyframe keypoint input: half resolution + CLAHE of the resident gray, read back.
    g.bench_function("gpu_half_clahe_readback_1440p", |b| b.iter(|| gpu_prep(&ops, black_box(&g_gpu), 2.0)));
    g.finish();
}

/// Raw frame ingest at 2560x1440: one upload of the planes + conversion to the packed RGB
/// layout on the GPU, waited for. Pixel values do not change the cost, so the frames are
/// synthetic (no fixtures needed). `nv12+host_rgb` adds the RGB readback the runner does for
/// non-RGB input (the CPU stages need host RGB; RGB8 input is wrapped without a copy).
fn bench_upload_frame(c: &mut Criterion) {
    let ops = frame_ops();
    let (w, h) = (2560, 1440);
    let make = |format: PixelFormat| {
        let mut f = Frame::new(w, h, format).unwrap();
        f.color = YuvColor::BT709_LIMITED;
        for (i, b) in f.data_mut().iter_mut().enumerate() {
            *b = (i * 7 + i / 4093) as u8;
        }
        f
    };
    let wait = || ops.ctx().device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let mut g = c.benchmark_group("upload_frame_1440p");
    for format in [PixelFormat::Rgb8, PixelFormat::Nv12, PixelFormat::I420] {
        let f = make(format);
        let view = f.view().unwrap();
        g.throughput(Throughput::Bytes(format.frame_bytes(w, h) as u64));
        g.bench_function(format.ffmpeg_name(), |b| {
            b.iter(|| {
                let rgb = ops.upload_frame(black_box(&view)).unwrap();
                wait();
                rgb
            })
        });
    }
    let f = make(PixelFormat::Nv12);
    let view = f.view().unwrap();
    g.throughput(Throughput::Bytes(PixelFormat::Nv12.frame_bytes(w, h) as u64));
    g.bench_function("nv12+host_rgb", |b| b.iter(|| ops.read_rgb(&ops.upload_frame(black_box(&view)).unwrap()).unwrap()));
    // The readback alone (3 w h bytes), from an RGB frame already on the GPU.
    let rgb = ops.upload_frame(&view).unwrap();
    wait();
    g.throughput(Throughput::Bytes(3 * w as u64 * h as u64));
    g.bench_function("host_rgb_readback", |b| b.iter(|| ops.read_rgb(black_box(&rgb)).unwrap()));
    g.finish();
}

fn bench_extract(c: &mut Criterion) {
    let Some(f) = fixtures() else { return };
    let img = half_res_clahe(f);
    let mut g = slow_group(c, "extract_720p");
    for name in brandmask_detect::available_extractors() {
        let ex = extractor_by_name(name).expect("extractor");
        g.bench_function(BenchmarkId::from_parameter(name), |b| b.iter(|| ex.extract(black_box(&img), None).unwrap()));
    }
    g.finish();
}

fn bench_match(c: &mut Criterion) {
    let Some(f) = fixtures() else { return };
    let img = half_res_clahe(f);
    let knn = DetectorConfig::default().knn;
    let mut g = slow_group(c, "match_knn");
    for (label, lib) in [("library", &f.lib)] {
        let Ok(Some(index)) = SharedIndex::build(lib, gpu()) else { continue };
        let Ok(ex) = extractor_by_name(&index.extractor) else { continue };
        let feats = ex.extract(&img, None).unwrap();
        let q = &feats.descriptors;
        eprintln!("match_knn/{label}: {} queries x {} index entries", q.len(), index.entries.len());
        g.bench_function(BenchmarkId::from_parameter(label), |b| b.iter(|| index.matcher.knn(black_box(q), knn).unwrap()));
    }
    g.finish();
}

fn bench_shape(c: &mut Criterion) {
    let Some(f) = fixtures() else { return };
    let cfg = DetectorConfig::default();
    let ds = (f.frame0.width().max(f.frame0.height()) as f64 / cfg.shape_base_side as f64).max(1.0);
    let ops = frame_ops();
    let (_, levels) = gpu_shape_levels(&ops, &f.frame0, ds);
    let base = ops.read_gray(&levels[0]).unwrap();
    let level_refs: Vec<&GpuGray> = levels.iter().collect();
    let mut g = slow_group(c, "shape_gpu");
    for (label, lib) in [("library", &f.lib)] {
        let t = shape_templates(lib);
        let n: usize = t.iter().map(|(_, e)| e.len()).sum();
        let m = GpuShapeMatcher::new(gpu(), &t, cfg.shape.clone()).unwrap();
        eprintln!("shape_gpu/{label}: {} shape-routed variants, {n} edge templates ({} matched)", t.len(), m.template_count());
        eprintln!("shape_gpu/{label}: {} pyramid levels from {}x{}", levels.len(), base.width(), base.height());
        g.bench_function(BenchmarkId::new("orientation_maps", label), |b| b.iter(|| m.orientation_maps(black_box(&base)).unwrap()));
        g.bench_function(BenchmarkId::new("match_pyramid_gpu", label), |b| b.iter(|| m.match_pyramid_gpu(black_box(&level_refs)).unwrap()));
    }
    g.finish();
}

fn synthetic_correspondences(n: usize, outlier_frac: f64) -> (Vec<Pt>, Vec<Pt>) {
    let h = Homography { h: [0.9, 0.1, 300.0, -0.05, 0.85, 120.0, 0.0002, -0.0001, 1.0] };
    let mut rng = Rng::new(7);
    let mut src = Vec::with_capacity(n);
    let mut dst = Vec::with_capacity(n);
    for i in 0..n {
        let p = pt(rng.range(0.0, 800.0), rng.range(0.0, 400.0));
        let q = if (i as f64) < outlier_frac * n as f64 { pt(rng.range(0.0, 2560.0), rng.range(0.0, 1440.0)) } else { { let m = h.map(&p); pt(m.x + rng.range(-1.0, 1.0), m.y + rng.range(-1.0, 1.0)) } };
        src.push(p);
        dst.push(q);
    }
    (src, dst)
}

fn bench_homography(c: &mut Criterion) {
    let (src, dst) = synthetic_correspondences(200, 0.4);
    let cfg = RansacConfig::default();
    let mut g = c.benchmark_group("homography_200pts_40pct_outliers");
    g.bench_function("rust_ransac", |b| b.iter(|| ransac_homography(black_box(&src), black_box(&dst), &cfg)));
    g.finish();
}

fn track_points(f: &Fixtures) -> Vec<Pt> {
    let feats = extractor_by_name("orb-lite").unwrap().extract(&to_gray(&f.frame0), None).unwrap();
    feats.keypoints.iter().take(400).map(|k| pt(k.x as f64, k.y as f64)).collect()
}

fn bench_track(c: &mut Criterion) {
    let Some(f) = fixtures() else { return };
    let (a, b) = (to_gray(&f.frame0), to_gray(&f.frame1));
    let pts = track_points(f);
    let mut g = slow_group(c, "track_lk_1440p");
    let mut t = PyramidalLk::default();
    g.bench_function(BenchmarkId::new("pyramidal_lk", pts.len()), |bch| bch.iter(|| t.track(black_box(&a), black_box(&b), &pts)));
    g.finish();
}

fn bench_mask(c: &mut Criterion) {
    let Some(f) = fixtures() else { return };
    let Some(inst) = f.labels.instances.iter().max_by(|a, b| a.size_px.partial_cmp(&b.size_px).unwrap()) else { return };
    let Some(entry) = f.lib.entries.iter().find(|e| e.template.id.brand.as_str() == inst.brand && e.template.id.variant == inst.variant) else { return };
    let hulls = template_hulls(&entry.template.silhouette, &HullConfig::default(), entry.template.hull_override.as_ref());
    let (w, h) = f.frame0.dimensions();
    let rcfg = RegionConfig::default();
    let geom = region_geometry(&hulls, &inst.geometry, w, h, &rcfg).expect("region");
    let job = geom.job(None, Some(FillMode::default().gpu()), 1);
    let ops = frame_ops();
    let frame = ops.upload_rgb(&f.frame0);
    let masker = GpuMasker::new(gpu(), rcfg.feather_px as f32);
    let mut g = c.benchmark_group(format!("mask_{}px_logo", inst.size_px.round()));
    g.bench_function("template_hulls", |b| b.iter(|| template_hulls(black_box(&entry.template.silhouette), &HullConfig::default(), None)));
    g.bench_function("region_geometry", |b| b.iter(|| region_geometry(black_box(&hulls), &inst.geometry, w, h, &rcfg)));
    // Per frame in the runner: region + composite + default fill on the GPU frame, then the
    // mask and filled-frame downloads.
    g.bench_function("gpu_mask_fill_1_logo", |b| b.iter(|| masker.render(black_box(&frame), slice::from_ref(&job), true).unwrap()));
    g.finish();
}

/// Keyframe detection on the GPU-resident frame (uploaded and converted once, as the runner
/// does before detecting).
fn bench_detect_keyframe(c: &mut Criterion) {
    let Some(f) = fixtures() else { return };
    let ops = frame_ops();
    let rgb = ops.upload_rgb(&f.frame0);
    let gray = {
        let mut enc = ops.encoder();
        let g = ops.gray(&mut enc, &rgb);
        ops.submit(enc);
        g
    };
    let mut g = slow_group(c, "detect_keyframe_1440p");
    for (label, lib) in [("library", &f.lib)] {
        let Some(name) = lib.entries.iter().find_map(|e| e.features.as_ref().map(|f| f.extractor.clone())) else { continue };
        let Ok(ex) = extractor_by_name(&name) else { continue };
        let mut det = Detector::new(lib, ex, DetectorConfig::default(), gpu()).unwrap();
        g.bench_function(BenchmarkId::from_parameter(format!("{label}/{name}")), |b| b.iter(|| det.detect_frame(Some(black_box(&rgb)), black_box(&gray), Some(&f.frame0)).unwrap()));
        let stages = det.timer.snapshot();
        let frames = stages.get("detect.prep").map_or(1, |t| t.calls) as f64;
        eprintln!("detect_keyframe_1440p/{label}: per-keyframe stages: {}", format_breakdown(&stages, frames));
        // Same keyframe gated by the branding-region proposal model (matchers only run inside
        // the proposed regions), when a trained model is present.
        let model = fixture_path("BRANDMASK_BENCH_PROPOSAL", "data/models/proposal_f8.json");
        if !model.exists() {
            eprintln!("detect_keyframe_1440p: no proposal model at {} (set BRANDMASK_BENCH_PROPOSAL); skipping the gated variant", model.display());
            continue;
        }
        let ex = extractor_by_name(&name).unwrap();
        let mut gated = Detector::new(lib, ex, DetectorConfig::default(), gpu()).unwrap();
        gated.set_proposal(ProposalModel::load(&model, gpu()).unwrap());
        let tag = model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        g.bench_function(BenchmarkId::from_parameter(format!("{label}/{name}/gated-{tag}")), |b| b.iter(|| gated.detect_frame(Some(black_box(&rgb)), black_box(&gray), Some(&f.frame0)).unwrap()));
        let stages = gated.timer.snapshot();
        let frames = stages.get("detect.proposal").map_or(1, |t| t.calls) as f64;
        eprintln!("detect_keyframe_1440p/{label}/gated-{tag}: per-keyframe stages: {}", format_breakdown(&stages, frames));
    }
    g.finish();
}

// ------------------------------------------------------------------ shape: hashing vs brute force

/// Synthetic flat "logo": dark rectangles / ellipses (ellipse?, cx, cy, half-w, half-h) on a
/// 110 px canvas.
type Mark = Vec<(bool, f64, f64, f64, f64)>;

fn random_mark(rng: &mut Rng) -> Mark {
    let n = rng.range_usize(2, 4);
    (0..n).map(|_| (rng.chance(0.5), rng.range(25.0, 75.0), rng.range(25.0, 75.0), rng.range(8.0, 25.0), rng.range(8.0, 25.0))).collect()
}

fn mark_inside(mark: &Mark, u: f64, v: f64) -> bool {
    mark.iter().any(|&(ell, cx, cy, hw, hh)| {
        let (a, b) = ((u - cx) / hw, (v - cy) / hh);
        if ell { a * a + b * b <= 1.0 } else { a.abs() <= 1.0 && b.abs() <= 1.0 }
    })
}

/// `shapes` random marks, each with the production template set: 64 px, every 10 degrees
/// over +-90 (19 templates).
fn synthetic_shape_templates(shapes: usize) -> (Vec<Mark>, Vec<Vec<EdgeTemplate>>) {
    let cfg = EdgeConfig { scales: vec![1.0], base_side: 64.0, rot_step_deg: 10.0, max_rot_deg: 90.0, ..Default::default() };
    (0..shapes)
        .into_par_iter()
        .map(|i| {
            let mark = random_mark(&mut Rng::derive(3, i as u64));
            let canvas = GrayImage::from_fn(110, 110, |x, y| Luma([if mark_inside(&mark, x as f64, y as f64) { 30 } else { 128 }]));
            let ts = build_edge_templates(&canvas, &cfg);
            (mark, ts)
        })
        .unzip()
}

fn plant_mark(img: &mut GrayImage, mark: &Mark, sim: &Similarity) {
    let inv = Homography::from_similarity(sim).inverse().unwrap();
    let c = sim.map(&pt(55.0, 55.0));
    let r = 80.0 * sim.scale + 2.0;
    let (w, h) = img.dimensions();
    for y in (c.y - r).max(0.0) as u32..((c.y + r) as u32).min(h) {
        for x in (c.x - r).max(0.0) as u32..((c.x + r) as u32).min(w) {
            let p = inv.map(&pt(x as f64, y as f64));
            if mark_inside(mark, p.x, p.y) {
                img.put_pixel(x, y, Luma([30]));
            }
        }
    }
}

/// Over the planted instances on level 0 where brute force reports a hit: (those, where the
/// hashing matcher reports the same best (template, anchor, score), where its best scores at
/// least 95% of brute force's best).
fn shape_agreement(brute: &[(usize, ShapeMatch)], hash: &[(usize, ShapeMatch)], planted: &[(f64, f64)]) -> (usize, usize, usize) {
    let near = |hits: &[(usize, ShapeMatch)], x: f64, y: f64| hits.iter().find(|(l, m)| *l == 0 && (m.x - x).abs() <= 8.0 && (m.y - y).abs() <= 8.0).map(|(_, m)| (m.variant, m.template, m.x, m.y, m.score));
    let (mut found, mut same, mut close) = (0, 0, 0);
    for &(x, y) in planted {
        if let Some(b) = near(brute, x, y) {
            found += 1;
            let h = near(hash, x, y);
            same += (h == Some(b)) as usize;
            close += h.is_some_and(|h| h.4 >= 0.95 * b.4) as usize;
        }
    }
    (found, same, close)
}

/// Brute-force LINE-2D (`GpuShapeMatcher`) vs the hashing matcher (`GpuHashShapeMatcher`) as
/// the template count grows. Scene: the bench frame (or flat grey without fixtures) at 960 px
/// + CLAHE with 12 planted synthetic marks, as a 1.19x pyramid down to the template size.
/// `BRANDMASK_BENCH_SHAPE_COUNTS` (comma-separated) overrides the template counts.
fn bench_shape_hash(c: &mut Criterion) {
    let counts: Vec<usize> = env::var("BRANDMASK_BENCH_SHAPE_COUNTS").ok().map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect()).unwrap_or_else(|| vec![500, 2000, 8000]);
    let Some(&max) = counts.iter().max() else { return };
    let (marks, sets) = synthetic_shape_templates(max.div_ceil(19));
    let cfg = DetectorConfig::default();
    let mut base = match fixtures() {
        Some(f) => {
            let ops = frame_ops();
            let ds = (f.frame0.width().max(f.frame0.height()) as f64 / 960.0).max(1.0);
            gpu_prep(&ops, &gpu_gray(&ops, &f.frame0), ds)
        }
        None => GrayImage::from_pixel(960, 540, Luma([128])),
    };
    // Plant marks from the first shapes, so every template count contains them.
    let mut rng = Rng::new(17);
    let shared = counts.iter().min().unwrap().div_ceil(19).min(marks.len());
    let mut planted = Vec::new();
    for i in 0..12 {
        let v = rng.below(shared);
        let tpl = &sets[v][rng.below(sets[v].len())];
        let (x, y) = (80.0 + (i % 6) as f64 * 150.0 + rng.range(-10.0, 10.0), 110.0 + (i / 6) as f64 * 280.0 + rng.range(-10.0, 10.0));
        plant_mark(&mut base, &marks[v], &tpl.to_frame(x, y));
        planted.push((x, y));
    }
    let levels: Vec<GrayImage> = {
        let ops = frame_ops();
        let mut enc = ops.encoder();
        let gpu_levels = gpu_pyramid(&ops, &mut enc, ops.upload_gray(&base), cfg.shape_level_step, 64).unwrap();
        ops.submit(enc);
        gpu_levels.iter().map(|l| ops.read_gray(l).unwrap()).collect()
    };
    let mut g = slow_group(c, "shape_hash");
    for &n in &counts {
        let t: Vec<(usize, &[EdgeTemplate])> = sets.iter().take(n.div_ceil(19)).enumerate().map(|(v, s)| (v, s.as_slice())).collect();
        let brute = GpuShapeMatcher::new(gpu(), &t, ShapeConfig::default()).unwrap();
        let hash = GpuHashShapeMatcher::new(gpu(), &t, HashConfig::default()).unwrap();
        let bh = brute.match_pyramid(&levels).unwrap();
        let (hh, work) = hash.match_pyramid_with_stats(&levels).unwrap();
        let (found, same, close) = shape_agreement(&bh, &hh, &planted);
        let per = |v: u64| v as f64 / work.active_windows.max(1) as f64;
        eprintln!(
            "shape_hash/{n}: {} templates, {} levels; {:?}; brute {} hits, hash {} hits; planted: brute found {found}/{}, hash same best on {same}, best within 5% on {close}; per active window ({} of {}): lookups {:.0}, votes {:.0}, eligible {:.1}",
            brute.template_count(),
            levels.len(),
            hash.stats(),
            bh.len(),
            hh.len(),
            planted.len(),
            work.active_windows,
            work.windows,
            per(work.lookups),
            per(work.votes),
            per(work.eligible)
        );
        g.bench_function(BenchmarkId::new("brute_force", n), |b| b.iter(|| brute.match_pyramid(black_box(&levels)).unwrap()));
        g.bench_function(BenchmarkId::new("hash", n), |b| b.iter(|| hash.match_pyramid(black_box(&levels)).unwrap()));
    }
    g.finish();
}

criterion_group! {
    name = benches;
    config = config();
    targets = bench_preprocess, bench_upload_frame, bench_extract, bench_match, bench_shape, bench_homography, bench_track, bench_mask, bench_detect_keyframe, bench_shape_hash
}
criterion_main!(benches);

//! The port against the exported PyTorch reference outputs (reference.safetensors: 16 fixed
//! inputs with fp32 embeddings, prototype logits and brand probabilities), and, ignored by
//! default, accuracy parity on real test crops (scripts/cls_parity_fixture.sh first).
//!
//! Model files: data/models/stage2_c4 (DEFAULT_MODEL_DIR, copy of the export), or BRANDMASK_STAGE2_MODEL.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::{Rgb, RgbImage};

use brandmask_classify::eval::{evaluate, ParityFixture};
use brandmask_classify::weights::SafetensorsFile;
use brandmask_classify::{biased_brand_argmax, BurnGpu, Classifier, ConvMode, CropBatch, CropSquare, EmbedModel, GpuCropper, Grouping, Head, Label, Level, LevelConfig, StudentNet, DEFAULT_MODEL_DIR};
use brandmask_gpu::{GpuContext, GpuFrameOps};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn model_dir() -> Option<PathBuf> {
    let d = env::var("BRANDMASK_STAGE2_MODEL").map(PathBuf::from).unwrap_or_else(|_| root().join(DEFAULT_MODEL_DIR));
    if d.join("reference.safetensors").exists() {
        Some(d)
    } else {
        eprintln!("skipping: no stage-2 export in {} (copy it there or set BRANDMASK_STAGE2_MODEL)", d.display());
        None
    }
}

/// Max over rows of |a - b| / |b| (L2 per row) and the max absolute element difference.
fn row_errors(a: &[f32], b: &[f32], d: usize) -> (f64, f64) {
    let mut rel: f64 = 0.0;
    let mut abs: f64 = 0.0;
    for (x, y) in a.chunks_exact(d).zip(b.chunks_exact(d)) {
        let diff: f64 = x.iter().zip(y).map(|(p, q)| (*p as f64 - *q as f64).powi(2)).sum::<f64>().sqrt();
        let norm: f64 = y.iter().map(|q| (*q as f64).powi(2)).sum::<f64>().sqrt();
        rel = rel.max(diff / norm.max(1e-12));
        abs = x.iter().zip(y).fold(abs, |m, (p, q)| m.max((*p as f64 - *q as f64).abs()));
    }
    (rel, abs)
}

fn gpu() -> BurnGpu {
    BurnGpu::new(Arc::new(GpuContext::new().expect("GPU adapter"))).expect("Burn on our device")
}

#[test]
fn embeddings_logits_and_probabilities_match_the_pytorch_reference() {
    let Some(dir) = model_dir() else { return };
    let gpu = gpu();
    eprintln!("adapter: {}", gpu.ctx.describe());
    let net = StudentNet::load(&gpu, &dir).unwrap();
    let head = Head::load(&gpu, &dir).unwrap();
    let r = SafetensorsFile::open(&dir.join("reference.safetensors")).unwrap();
    let input = r.f32("input").unwrap();
    let k = input.shape[0];
    let crops = CropBatch::from_host(&gpu, input.data, 48).unwrap();
    let want = r.f32("embedding").unwrap();
    for mode in [ConvMode::Direct, ConvMode::Im2col, ConvMode::Kernel] {
        net.set_conv_mode(mode);
        let got = net.embed(&crops).to_vec().unwrap();
        let (rel, abs) = row_errors(&got, &want.data, 128);
        eprintln!("embedding ({mode:?} conv): max relative L2 error {rel:.3e}, max abs error {abs:.3e} ({k} inputs)");
        assert!(rel <= 1e-4, "embedding relative error {rel:.3e}");
    }
    let e = net.embed(&crops);

    let logits = head.proto_logits_host(&e).unwrap();
    let (_, labs) = row_errors(&logits, &r.f32("proto_logits").unwrap().data, head.n_protos());
    eprintln!("prototype logits (scale 16): max abs error {labs:.3e}");
    assert!(labs <= 16.0 * 1e-4, "logit error {labs:.3e}");

    let lh = head.level(Grouping::brands(&head.labels));
    let s = head.scores(&lh, &e).unwrap();
    let (_, pabs) = row_errors(&s.brand, &r.f32("brand_prob").unwrap().data, head.labels.brands.len() + 2);
    eprintln!("brand probabilities: max abs error {pabs:.3e}");
    assert!(pabs <= 1e-4, "brand probability error {pabs:.3e}");

    // The reference's predicted labels (reference.json).
    let refs: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap()).unwrap();
    for (i, item) in refs["inputs"].as_array().unwrap().iter().enumerate() {
        let d = head.decide(&lh, &s, i, head.reject_threshold);
        assert_eq!(d.top_brand, item["predicted"].as_str().unwrap(), "input {i}");
        assert!((d.top_brand_prob as f64 - item["prob"].as_f64().unwrap()).abs() < 1e-4, "input {i}: prob {}", d.top_brand_prob);
    }
}

/// The not-branding bias (head.json not_branding_bias): the decision on the GPU brand
/// probabilities equals the evaluation's rule on the reference brand logits (ml/train_joint.py
/// evaluate: subtract the bias from the not-branding logit, mask if the argmax is a brand or
/// unknown branding), and a brand winner is accepted whatever the reject threshold.
#[test]
fn not_branding_bias_matches_the_logit_rule() {
    let Some(dir) = model_dir() else { return };
    let gpu = gpu();
    let net = StudentNet::load(&gpu, &dir).unwrap();
    let mut head = Head::load(&gpu, &dir).unwrap();
    let r = SafetensorsFile::open(&dir.join("reference.safetensors")).unwrap();
    let input = r.f32("input").unwrap();
    let crops = CropBatch::from_host(&gpu, input.data, 48).unwrap();
    let e = net.embed(&crops);
    let lh = head.level(Grouping::brands(&head.labels));
    let s = head.scores(&lh, &e).unwrap();
    let nb = head.labels.brands.len();
    let lb = r.f32("brand_logits").unwrap();
    let w = nb + 2;
    let mut flips = 0;
    for bias in [0.0f32, 1.0, 2.0, 4.0, 8.0] {
        head.not_branding_bias = Some(bias);
        for (i, row) in lb.data.chunks_exact(w).enumerate() {
            let mut l = row.to_vec();
            l[nb + 1] -= bias;
            let want = l.iter().enumerate().fold(0, |b, (k, &x)| if x > l[b] { k } else { b });
            // Near-ties can differ in fp32; skip rows whose top two biased logits are within 1e-3.
            let mut sorted = l.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            if sorted[0] - sorted[1] < 1e-3 {
                continue;
            }
            assert_eq!(biased_brand_argmax(s.brand_row(i), nb, bias), want, "input {i}, bias {bias}");
            let d = head.decide(&lh, &s, i, 2.0); // an unreachable threshold: unused with a bias
            let masked = matches!(d.label, Label::UnknownBranding) || (matches!(d.label, Label::Group(_)) && d.accepted);
            assert_eq!(masked, want <= nb, "input {i}, bias {bias}: {d:?}");
            flips += (want <= nb) as usize;
        }
    }
    eprintln!("not-branding bias: {flips} masked decisions over 5 biases x {} inputs", lb.data.len() / w);
}

/// The reference's u8 inputs laid out as tiles of a frame, cut by our GPU crop kernel at 1:1
/// (identity resample) straight into the Burn input tensor: same embeddings.
#[test]
fn gpu_crops_of_a_frame_feed_the_model_without_copies() {
    let Some(dir) = model_dir() else { return };
    let gpu = gpu();
    let net = StudentNet::load(&gpu, &dir).unwrap();
    let r = SafetensorsFile::open(&dir.join("reference.safetensors")).unwrap();
    let u8s = r.u8("input_u8").unwrap();
    let k = u8s.shape[0];
    // Tiles 48 px apart in a row, at an odd offset, inside a larger frame.
    let img = RgbImage::from_fn(50 * k as u32 + 7, 60, |x, y| {
        let (t, tx, ty) = ((x as i64 - 3) / 50, (x as i64 - 3) % 50, y as i64 - 5);
        if x >= 3 && (t as usize) < k && tx < 48 && (0..48).contains(&ty) {
            let px = |c: usize| u8s.data[((t as usize * 3 + c) * 48 + ty as usize) * 48 + tx as usize];
            Rgb([px(0), px(1), px(2)])
        } else {
            Rgb([0, 0, 0])
        }
    });
    let ops = GpuFrameOps::new(gpu.ctx.clone());
    let frame = ops.upload_rgb(&img);
    let squares: Vec<CropSquare> = (0..k).map(|t| CropSquare { x: 3 + 50 * t as i32, y: 5, side: 48 }).collect();
    let crops = GpuCropper::new(&gpu).crops_at(&frame, &squares, 48).unwrap();
    let e = net.embed(&crops).to_vec().unwrap();
    let (rel, _) = row_errors(&e, &r.f32("embedding").unwrap().data, 128);
    eprintln!("GPU-cropped reference inputs: max relative L2 error {rel:.3e}");
    assert!(rel <= 1e-4, "{rel:.3e}");
}

/// Grouping levels on the reference crops: group probabilities are sums of member brand
/// probabilities, and every level's argmax is consistent with the brand level's.
#[test]
fn levels_sum_brand_probabilities() {
    let Some(dir) = model_dir() else { return };
    let gpu = gpu();
    let mut cls = Classifier::load(&gpu, &dir).unwrap();
    let r = SafetensorsFile::open(&dir.join("reference.safetensors")).unwrap();
    let crops = CropBatch::from_host(&gpu, r.f32("input").unwrap().data, 48).unwrap();
    let e = cls.embed(&crops);
    let brand = cls.scores(&e).unwrap();
    let nb = cls.head.labels.brands.len();
    for level in Level::ALL {
        let cfg = LevelConfig::new(level, &root());
        if level == Level::Company && !cfg.brands_csv.exists() {
            eprintln!("skipping company level: no {}", cfg.brands_csv.display());
            continue;
        }
        cls.set_level(&cfg).unwrap();
        let s = cls.scores(&e).unwrap();
        let g = cls.grouping();
        for i in 0..s.n {
            let (b, l) = (brand.brand_row(i), s.level_row(i));
            assert!((l.iter().sum::<f32>() - 1.0).abs() < 1e-4, "{level}: probabilities sum to {}", l.iter().sum::<f32>());
            // Reject classes are the same at every level.
            assert!((l[g.len()] - b[nb]).abs() < 1e-6 && (l[g.len() + 1] - b[nb + 1]).abs() < 1e-6);
            if !level.determines_brand() {
                for (k, members) in g.group_brands.iter().enumerate() {
                    let sum: f32 = members.iter().map(|&m| b[m]).sum();
                    assert!((l[k] - sum).abs() < 1e-5, "{level} group {}: {} vs {sum}", g.names[k], l[k]);
                }
            }
        }
        let d = cls.decisions(&s);
        eprintln!("{level}: {}", d.iter().map(|d| format!("{}{} {:.3}", d.name, if d.accepted { "" } else { " (rejected)" }, d.prob)).collect::<Vec<_>>().join(", "));
    }
}

/// Brand top-1 on real test crops vs the Python evaluation (head.json metrics: 75.5% brand
/// top-1, all sizes, clean boxes, 48 px) through both input paths, and the gain from the
/// custom sibling groups (~+4 points in the report). Needs the fixture
/// (scripts/cls_parity_fixture.sh) and the synth test clips; BRANDMASK_PARITY_N crops
/// (default 500, 0 = all).
#[test]
#[ignore]
fn accuracy_parity_on_test_crops() {
    let Some(dir) = model_dir() else { return };
    let fixture_dir = env::var("BRANDMASK_PARITY_FIXTURE").map(PathBuf::from).expect("BRANDMASK_PARITY_FIXTURE (the fixture directory)");
    let n: usize = env::var("BRANDMASK_PARITY_N").ok().and_then(|v| v.parse().ok()).unwrap_or(500);
    let fx = ParityFixture::load(&fixture_dir, n).unwrap();
    let gpu = gpu();
    let cls = Classifier::load(&gpu, &dir).unwrap();
    let levels: Vec<(String, LevelConfig)> = [Level::Brand, Level::Custom].iter().map(|&l| (l.to_string(), LevelConfig::new(l, &root()))).collect();
    let rep = evaluate(&gpu, &cls, &fx, &root().join("data/synth").join(&fx.set), &levels, |_, _| {}).unwrap();
    for ((path, level), c) in &rep.counts {
        eprintln!("{path:12} {level:7} top-1 {:.1}% ({}/{}), >= 80 px {:.1}% ({}/{})", 100.0 * c.top1(), c.correct, c.n, 100.0 * c.top1_ge80(), c.correct_ge80, c.n_ge80);
    }
    eprintln!("gpu crops vs python inputs: cosine mean {:.5} min {:.5}, same brand argmax {:.1}%", rep.cos_mean, rep.cos_min, 100.0 * rep.same_brand);
    let get = |p: &str, l: &str| rep.counts[&(p.to_string(), l.to_string())].top1();
    // The subset's own sampling noise is ~2 points at n = 500.
    let tol = if fx.items.len() >= 5000 { 0.01 } else { 0.05 };
    assert!((get("python-48px", "brand") - 0.7554).abs() <= tol, "python-input brand top-1 {}", get("python-48px", "brand"));
    assert!((get("gpu-crops", "brand") - 0.7554).abs() <= tol + 0.02, "gpu-crop brand top-1 {}", get("gpu-crops", "brand"));
    assert!(get("gpu-crops", "custom") > get("gpu-crops", "brand"), "grouping must help");
}

//! `brandmask classify-crops`: the stage-2 classifier on given boxes of one image (debugging),
//! and `brandmask classify-eval`: accuracy parity with the Python evaluation.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use image::{Rgb, RgbImage};

use brandmask_classify::eval::{evaluate, ParityFixture};
use brandmask_classify::{crop_square, BurnGpu, Classifier, Label, Level, LevelConfig};
use brandmask_core::geom::BBox;
use brandmask_gpu::{GpuContext, GpuFrameOps};

/// Where the classifier's tables live and how it decides.
pub struct ClassifyOptions {
    pub model: PathBuf,
    pub level: Level,
    pub brands_csv: PathBuf,
    pub groups: PathBuf,
    pub threshold: Option<f32>,
    pub branding_mass: Option<f32>,
}

impl ClassifyOptions {
    pub fn level_config(&self, level: Level) -> LevelConfig {
        LevelConfig { level, brands_csv: self.brands_csv.clone(), groups_file: self.groups.clone(), threshold: self.threshold, branding_mass: self.branding_mass }
    }
}

/// "x0,y0,x1,y1" in frame pixels.
pub fn parse_box(s: &str) -> Result<BBox> {
    let v: Vec<f64> = s.split(',').map(|t| t.trim().parse::<f64>().with_context(|| format!("bad box {s:?} (want x0,y0,x1,y1)"))).collect::<Result<_>>()?;
    ensure!(v.len() == 4 && v[2] > v[0] && v[3] > v[1], "bad box {s:?} (want x0,y0,x1,y1 with x1 > x0, y1 > y0)");
    Ok(BBox { x0: v[0], y0: v[1], x1: v[2], y1: v[3] })
}

/// Instance boxes of a synth frame from its clip's labels.jsonl (frames/NNNNNN.png).
fn label_boxes(image: &Path) -> Result<Vec<(BBox, String)>> {
    let frame: u64 = image.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse().ok()).with_context(|| format!("{}: not a synth frame name", image.display()))?;
    let labels = image.parent().and_then(Path::parent).map(|c| c.join("labels.jsonl")).context("no clip directory")?;
    let text = fs::read_to_string(&labels).with_context(|| format!("reading {}", labels.display()))?;
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line)?;
        if v["frame"].as_u64() != Some(frame) {
            continue;
        }
        let mut out = Vec::new();
        for ins in v["instances"].as_array().into_iter().flatten() {
            let b: Vec<f64> = ins["bbox"].as_array().into_iter().flatten().filter_map(|x| x.as_f64()).collect();
            ensure!(b.len() == 4, "instance without bbox in {}", labels.display());
            out.push((BBox { x0: b[0], y0: b[1], x1: b[2], y1: b[3] }, format!("{}/{}", ins["brand"].as_str().unwrap_or("?"), ins["variant"].as_str().unwrap_or("?"))));
        }
        return Ok(out);
    }
    bail!("frame {frame} not in {}", labels.display())
}

fn top_k(row: &[f32], names: &dyn Fn(usize) -> String, k: usize) -> String {
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
    idx.iter().take(k).map(|&i| format!("{} {:.3}", names(i), row[i])).collect::<Vec<_>>().join(", ")
}

pub fn cmd_classify_crops(image: &Path, boxes: &[String], use_labels: bool, opts: &ClassifyOptions, crops_out: Option<&Path>) -> Result<()> {
    let img = image::open(image).with_context(|| format!("reading {}", image.display()))?.to_rgb8();
    let mut items: Vec<(BBox, String)> = boxes.iter().map(|s| Ok((parse_box(s)?, String::new()))).collect::<Result<_>>()?;
    if use_labels {
        items.extend(label_boxes(image)?);
    }
    ensure!(!items.is_empty(), "no boxes (--box x0,y0,x1,y1 or --labels)");
    let ctx = Arc::new(GpuContext::new()?);
    println!("adapter: {}", ctx.describe());
    let gpu = BurnGpu::new(ctx.clone())?;
    let mut cls = Classifier::load(&gpu, &opts.model)?;
    cls.set_level(&opts.level_config(opts.level))?;
    let ops = GpuFrameOps::new(ctx);
    let frame = ops.upload_rgb(&img);
    let bboxes: Vec<BBox> = items.iter().map(|(b, _)| *b).collect();
    let crops = cls.crops(&frame, &bboxes)?;
    let s = cls.scores(&cls.embed(&crops))?;
    let decisions = cls.decisions(&s);
    let (labels, g) = (&cls.head.labels, cls.grouping());
    let nb = labels.brands.len();
    let reject = |i: usize, n: usize| if i == n { "unknown branding".to_string() } else { "not branding".to_string() };
    let brand_name = |i: usize| if i < nb { labels.brands[i].clone() } else { reject(i, nb) };
    let level_name = |i: usize| if i < g.len() { g.names[i].clone() } else { reject(i, g.len()) };
    println!("level {} ({} groups), reject threshold {:.4}", g.level, g.len(), cls.threshold());
    for (i, ((b, truth), d)) in items.iter().zip(&decisions).enumerate() {
        let sq = crop_square(b);
        println!("box {i}: ({:.0}, {:.0})-({:.0}, {:.0}), crop {} px at ({}, {}){}", b.x0, b.y0, b.x1, b.y1, sq.side, sq.x, sq.y, if truth.is_empty() { String::new() } else { format!(", truth {truth}") });
        let verdict = if d.accepted { "BRAND" } else if matches!(d.label, Label::Group(_)) { "rejected (low confidence)" } else { "rejected" };
        println!("  decision at {} level: {} {:.3} -> {verdict}{}", d.level, d.name, d.prob, d.brand.as_deref().map(|b| format!(" (brand {b})")).unwrap_or_default());
        println!("  brands: {}", top_k(s.brand_row(i), &brand_name, 5));
        if g.level != Level::Brand {
            println!("  {}: {}", g.level, top_k(s.level_row(i), &level_name, 5));
        }
    }
    if let Some(dir) = crops_out {
        fs::create_dir_all(dir)?;
        let side = cls.input_side();
        let v = crops.to_vec()?;
        for i in 0..items.len() {
            let at = |c: usize, x: u32, y: u32| (v[((i * 3 + c) * side + y as usize) * side + x as usize] * 255.0).round().clamp(0.0, 255.0) as u8;
            let im = RgbImage::from_fn(side as u32, side as u32, |x, y| Rgb([at(0, x, y), at(1, x, y), at(2, x, y)]));
            im.save(dir.join(format!("crop_{i:02}.png")))?;
        }
        println!("model-input crops -> {} (local debugging only: trademarks, do not publish)", dir.display());
    }
    Ok(())
}

pub fn cmd_classify_eval(fixture: &Path, synth: Option<&Path>, n: usize, levels: &[Level], opts: &ClassifyOptions, log: &mut dyn FnMut(&str)) -> Result<()> {
    let fx = ParityFixture::load(fixture, n)?;
    let synth = synth.map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("data/synth").join(&fx.set));
    let ctx = Arc::new(GpuContext::new()?);
    log(&format!("adapter {}; {} crops of {} ({})", ctx.describe(), fx.items.len(), fx.set, synth.display()));
    let gpu = BurnGpu::new(ctx)?;
    let cls = Classifier::load(&gpu, &opts.model)?;
    let cfgs: Vec<(String, LevelConfig)> = levels.iter().map(|&l| (l.to_string(), opts.level_config(l))).collect();
    let mut last = 0;
    let rep = evaluate(&gpu, &cls, &fx, &synth, &cfgs, |done, total| {
        if done - last >= 500 || done == total {
            last = done;
            log(&format!("{done} / {total}"));
        }
    })?;
    println!("| input | level | top-1 | top-1 >= 80 px |");
    println!("|---|---|---|---|");
    for ((path, level), c) in &rep.counts {
        println!("| {path} | {level} | {:.1}% ({}/{}) | {:.1}% ({}/{}) |", 100.0 * c.top1(), c.correct, c.n, 100.0 * c.top1_ge80(), c.correct_ge80, c.n_ge80);
    }
    println!("GPU crops vs Python inputs: embedding cosine mean {:.5}, min {:.5}; same brand argmax {:.1}%", rep.cos_mean, rep.cos_min, 100.0 * rep.same_brand);
    Ok(())
}

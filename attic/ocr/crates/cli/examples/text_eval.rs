//! Measures the text branch (brandmask_detect::text) on synth clips with exact ground truth.
//!
//!   cargo run --release -p brandmask-cli --example text_eval -- \
//!       [--det data/models/text_det.json] [--rec data/models/text_rec.json] \
//!       [--lexicon data/models/text_lexicon.json] [--thresh 0.5] [--scales 2,1] [--ctc-margin 0.7 (0 = edit distance only)] [--end-pad 0] [--heights 0.85,1,1.2] [--show 20] [--dump DIR] \
//!       data/synth/calib_fg data/synth/calib_proc
//!
//! Per surface (flat / cylinder / cloth, labels.jsonl `surface`), over wordmark instances
//! (library variants whose text the branch was trained to read, see ml/text_lexicon.py):
//! - region recall: some text line lies on the instance (centre inside its bbox grown by
//!   15%, and >= 40% of the bbox of the line's text quad inside it);
//! - brand top-1: the line on the instance with the best brand match names the instance's
//!   brand (as a fraction of all wordmark instances, and of those with a region);
//! plus false brand matches per frame: lines with a brand that lie on no instance or
//! distractor logo, and wrong-brand lines on logos. Also by instance size (sqrt visible px).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde_json::Value;

use brandmask_core::geom::BBox;
use brandmask_detect::text::{TextCandidate, TextModel};
use brandmask_gpu::{GpuContext, GpuFrameOps};

struct Instance {
    brand: String,
    variant: String,
    surface: String,
    bbox: BBox,
    size: f64,
}

struct Frame {
    path: PathBuf,
    instances: Vec<Instance>,
    distractors: Vec<BBox>,
}

#[derive(Default, Clone, Copy)]
struct Tally {
    n: usize,
    region: usize,
    brand: usize,
}

fn bbox_of(v: &Value) -> Option<BBox> {
    let a = v.as_array()?;
    Some(BBox { x0: a.first()?.as_f64()?, y0: a.get(1)?.as_f64()?, x1: a.get(2)?.as_f64()?, y1: a.get(3)?.as_f64()? })
}

fn load_clip(dir: &Path) -> Result<Vec<Frame>> {
    let labels = fs::read_to_string(dir.join("labels.jsonl")).with_context(|| format!("reading {}/labels.jsonl", dir.display()))?;
    let mut out = Vec::new();
    for line in labels.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line)?;
        let idx = v["frame"].as_u64().context("frame index")?;
        let instances = v["instances"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|i| {
                        Some(Instance {
                            brand: i["brand"].as_str()?.to_string(),
                            variant: i["variant"].as_str()?.to_string(),
                            surface: i["surface"].as_str()?.to_string(),
                            bbox: bbox_of(&i["bbox"])?,
                            size: i["size_px"].as_f64().unwrap_or(0.0),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let distractors = v["distractors"].as_array().map(|a| a.iter().filter_map(bbox_of).collect()).unwrap_or_default();
        out.push(Frame { path: dir.join("frames").join(format!("{idx:06}.png")), instances, distractors });
    }
    Ok(out)
}

fn grown(b: &BBox, f: f64) -> BBox {
    let (dx, dy) = ((b.x1 - b.x0) * f, (b.y1 - b.y0) * f);
    BBox { x0: b.x0 - dx, y0: b.y0 - dy, x1: b.x1 + dx, y1: b.y1 + dy }
}

fn area(b: &BBox) -> f64 {
    (b.x1 - b.x0).max(0.0) * (b.y1 - b.y0).max(0.0)
}

fn inter(a: &BBox, b: &BBox) -> f64 {
    area(&BBox { x0: a.x0.max(b.x0), y0: a.y0.max(b.y0), x1: a.x1.min(b.x1), y1: a.y1.min(b.y1) })
}

/// The line's text (its crop quad without padding) lies on the box: centre inside the box
/// grown by 15% and >= 40% of the text's bbox inside it.
fn on_box(c: &TextCandidate, b: &BBox) -> bool {
    let Some(t) = BBox::of(&c.text_quad()) else { return false };
    let g = grown(b, 0.15);
    let (cx, cy) = ((t.x0 + t.x1) / 2.0, (t.y0 + t.y1) / 2.0);
    cx >= g.x0 && cx <= g.x1 && cy >= g.y0 && cy <= g.y1 && inter(&t, &g) >= 0.4 * area(&t)
}

fn size_bin(s: f64) -> &'static str {
    if s < 48.0 {
        "size <48"
    } else if s < 96.0 {
        "size 48-96"
    } else {
        "size >=96"
    }
}

fn pct(a: usize, b: usize) -> String {
    if b == 0 {
        "-".to_string()
    } else {
        format!("{:5.1}%", 100.0 * a as f64 / b as f64)
    }
}

fn variant_short(v: &str) -> &str {
    v.strip_prefix("primary-").unwrap_or(v)
}

fn main() -> Result<()> {
    let mut det = PathBuf::from("data/models/text_det.json");
    let mut rec = PathBuf::from("data/models/text_rec.json");
    let mut lex = PathBuf::from("data/models/text_lexicon.json");
    let mut thresh: Option<f32> = None;
    let mut scales: Option<Vec<f64>> = None;
    let mut ctc_margin: Option<f32> = None;
    let mut end_pad: Option<f64> = None;
    let mut heights: Option<Vec<f64>> = None;
    let mut show = 20usize;
    let mut dump: Option<PathBuf> = None;
    let mut roots = Vec::new();
    let mut args = env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--det" => det = args.next().context("--det PATH")?.into(),
            "--rec" => rec = args.next().context("--rec PATH")?.into(),
            "--lexicon" => lex = args.next().context("--lexicon PATH")?.into(),
            "--thresh" => thresh = Some(args.next().context("--thresh P")?.parse()?),
            "--heights" => heights = Some(args.next().context("--heights 0.85,1,1.2")?.split(',').map(|v| v.parse()).collect::<Result<Vec<f64>, _>>()?),
            "--end-pad" => end_pad = Some(args.next().context("--end-pad HEIGHTS")?.parse()?),
            "--ctc-margin" => ctc_margin = Some(args.next().context("--ctc-margin NATS")?.parse()?),
            "--scales" => scales = Some(args.next().context("--scales 2,1")?.split(',').map(|v| v.parse()).collect::<Result<Vec<f64>, _>>()?),
            "--show" => show = args.next().context("--show N")?.parse()?,
            "--dump" => dump = Some(args.next().context("--dump DIR")?.into()),
            _ if a.starts_with("--") => bail!("unknown option {a}"),
            _ => roots.push(PathBuf::from(a)),
        }
    }
    if roots.is_empty() {
        bail!("usage: text_eval [--det P] [--rec P] [--lexicon P] [--thresh P] [--show N] CLIP_ROOT...");
    }
    let gpu = Arc::new(GpuContext::new()?);
    eprintln!("GPU: {}", gpu.describe());
    let ops = GpuFrameOps::new(gpu.clone());
    let mut model = TextModel::load(&det, &rec, &lex, gpu)?;
    if let Some(t) = thresh {
        model.cfg.det_thresh = t;
    }
    if let Some(s) = scales {
        model.cfg.scales = s;
    }
    if let Some(m) = ctc_margin {
        model.cfg.ctc_margin = m;
    }
    if let Some(p) = end_pad {
        model.cfg.end_pad = p;
    }
    if let Some(h) = heights {
        model.cfg.height_variants = h;
    }

    let mut frames = Vec::new();
    for root in &roots {
        let mut clips: Vec<PathBuf> = fs::read_dir(root)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("DONE").exists()).collect();
        clips.sort();
        for c in clips {
            frames.extend(load_clip(&c)?);
        }
    }
    eprintln!("{} frames from {:?}", frames.len(), roots);

    let mut by_surface: BTreeMap<String, Tally> = BTreeMap::new();
    let mut by_size: BTreeMap<&'static str, Tally> = BTreeMap::new();
    let (mut false_bg, mut wrong_on_logo, mut lines_total, mut branded_total) = (0usize, 0usize, 0usize, 0usize);
    let mut examples = Vec::new();
    // score sweep: per wordmark instance its best branded line (score, correct); scores of
    // off-logo branded lines
    let mut inst_best: Vec<Option<(f64, bool)>> = Vec::new();
    let mut false_scores: Vec<f64> = Vec::new();
    for (fi, f) in frames.iter().enumerate() {
        let img = image::open(&f.path).with_context(|| format!("reading {}", f.path.display()))?.to_rgb8();
        let frame = ops.upload_rgb(&img);
        let cands = model.detect(&ops, &frame)?;
        lines_total += cands.len();
        branded_total += cands.iter().filter(|c| c.brand.is_some()).count();
        for inst in &f.instances {
            if !model.lexicon.is_wordmark(&inst.brand, &inst.variant) {
                continue;
            }
            let on: Vec<&TextCandidate> = cands.iter().filter(|c| on_box(c, &inst.bbox)).collect();
            let best = on.iter().filter(|c| c.brand.is_some()).max_by(|a, b| a.score.total_cmp(&b.score));
            let region = !on.is_empty();
            let brand_ok = best.is_some_and(|c| c.brand.as_ref().is_some_and(|m| m.brands.contains(&inst.brand)));
            inst_best.push(best.map(|c| (c.score, brand_ok)));
            let add = |t: &mut Tally| {
                t.n += 1;
                t.region += region as usize;
                t.brand += brand_ok as usize;
            };
            add(by_surface.entry(inst.surface.clone()).or_default());
            add(by_surface.entry("all".to_string()).or_default());
            add(by_size.entry(size_bin(inst.size)).or_default());
            if let Some(dir) = dump.as_ref().filter(|_| fi % 4 == 0) {
                fs::create_dir_all(dir)?;
                let regions: Vec<_> = on.iter().map(|c| c.region.clone()).collect();
                for (k, (crop, c)) in model.read_crops(&ops, &frame, &regions)?.into_iter().zip(&on).enumerate() {
                    crop.save(dir.join(format!("f{fi:03}_{}_{k}_{}.png", inst.brand, c.reading.text)))?;
                }
            }
            if examples.len() < show {
                let read: Vec<String> = on.iter().map(|c| format!("'{}'{}", c.reading.text, c.brand.as_ref().map_or(String::new(), |m| format!("->{}", m.brands.join("|"))))).collect();
                examples.push(format!("  frame {fi:3} {:>14} {:<9} {:8} size {:4.0}: {}", inst.brand, variant_short(&inst.variant), inst.surface, inst.size, if read.is_empty() { "(no line)".to_string() } else { read.join(", ") }));
            }
        }
        for c in cands.iter().filter(|c| c.brand.is_some()) {
            let on_inst: Vec<&Instance> = f.instances.iter().filter(|i| on_box(c, &i.bbox)).collect();
            if on_inst.is_empty() && !f.distractors.iter().any(|d| on_box(c, d)) {
                false_bg += 1;
                false_scores.push(c.score);
                if examples.len() < show * 2 {
                    examples.push(format!("  frame {fi:3} FALSE '{}' -> {} at ({:.0}, {:.0})", c.reading.text, c.brand.as_ref().map_or(String::new(), |m| m.brands.join("|")), c.bbox.x0, c.bbox.y0));
                }
            } else if !on_inst.is_empty() && !on_inst.iter().any(|i| c.brand.as_ref().is_some_and(|m| m.brands.contains(&i.brand))) {
                wrong_on_logo += 1;
            }
        }
        if (fi + 1) % 20 == 0 {
            eprintln!("  {}/{} frames", fi + 1, frames.len());
        }
    }
    let nf = frames.len().max(1) as f64;
    println!("text branch on {} frames ({:?}), det thresh {}, scales {:?}, ctc margin {}, end pad {}, crop heights {:?}", frames.len(), roots, model.cfg.det_thresh, model.cfg.scales, model.cfg.ctc_margin, model.cfg.end_pad, model.cfg.height_variants);
    println!("{:<12} {:>6} {:>14} {:>14} {:>18}", "wordmarks", "n", "region recall", "brand top-1", "top-1 | region");
    for (k, t) in by_surface.iter().map(|(k, t)| (k.as_str(), t)).chain(by_size.iter().map(|(k, t)| (*k, t))) {
        println!("{:<12} {:>6} {:>14} {:>14} {:>18}", k, t.n, pct(t.region, t.n), pct(t.brand, t.n), pct(t.brand, t.region));
    }
    println!("lines read per frame {:.1}, with a brand {:.2}", lines_total as f64 / nf, branded_total as f64 / nf);
    println!("false brand matches per frame: {:.3} off-logo ({false_bg} total), {:.3} wrong brand on a logo ({wrong_on_logo} total)", false_bg as f64 / nf, wrong_on_logo as f64 / nf);
    println!("score sweep (a brand counts only when its line scores >= t):");
    println!("{:>6} {:>12} {:>16}", "t", "brand top-1", "false off-logo/frame");
    for t in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5] {
        let ok = inst_best.iter().filter(|b| b.is_some_and(|(s, c)| c && s >= t)).count();
        let fp = false_scores.iter().filter(|&&s| s >= t).count();
        println!("{t:>6.2} {:>12} {:>16.3}", pct(ok, inst_best.len()), fp as f64 / nf);
    }
    println!("examples:");
    for e in examples {
        println!("{e}");
    }
    Ok(())
}

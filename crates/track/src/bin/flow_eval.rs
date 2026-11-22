//! Accuracy of mask tracking methods on sequences with known motion (see `brandmask_track::synth`).
//!
//! Cases are hand-masked logos from data/real_ads (frames/<video>/<t>.png with
//! ann/<video>.json, 640x360), one per video. Each case is turned into 30-frame sequences for
//! every scenario (motion kind x context x degradation); every method tracks the mask from
//! frame 0 (accumulating its frame-to-frame motions) and is scored against the true mask:
//! IoU and mean vertex error after 1, 5, 15 and 30 frames, per-point flow endpoint error, and
//! how often the method itself flags a step as untrustworthy.
//!
//! Usage: flow_eval [--root data/real_ads] [--frames-dir DIR] [--cases 40] [--len 30]
//!                  [--seed 1] [--out reports/flow_tracking_eval.json]

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context as _, Result};
use brandmask_core::geom::{pt, Pt};
use brandmask_core::raster::to_gray;
use brandmask_core::rng::Rng;
use brandmask_core::warp::{Homography, Warp};
use brandmask_gpu::{GpuContext, GpuFrameOps};
use brandmask_track::points::bounds;
use brandmask_track::synth::{mask_area, mask_iou, raster, Context, Degrade, GrayF, MotionKind, MotionParams, Scenario, Source};
use brandmask_track::tracker::{Carried, TrackFrame, TrackerConfig};
use brandmask_track::{Method, Model, Tracker};
use serde_json::{json, Value};

const HORIZONS: [usize; 4] = [1, 5, 15, 30];

struct Args {
    root: PathBuf,
    frames_dir: Option<PathBuf>,
    cases: usize,
    len: usize,
    seed: u64,
    out: PathBuf,
    /// Print every step of (scenario, method) names containing these (debugging).
    trace: Option<(String, String)>,
}

fn args() -> Result<Args> {
    let mut a = Args { root: "data/real_ads".into(), frames_dir: None, cases: 40, len: 30, seed: 1, out: "reports/flow_tracking_eval.json".into(), trace: None };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let val = v.get(i + 1).cloned().with_context(|| format!("{} needs a value", v[i]))?;
        match v[i].as_str() {
            "--root" => a.root = val.into(),
            "--frames-dir" => a.frames_dir = Some(val.into()),
            "--cases" => a.cases = val.parse()?,
            "--len" => a.len = val.parse()?,
            "--seed" => a.seed = val.parse()?,
            "--out" => a.out = val.into(),
            "--trace" => {
                let (sc, m) = val.split_once(':').context("--trace SCENARIO:METHOD")?;
                a.trace = Some((sc.into(), m.into()));
            }
            o => bail!("unknown argument {o}"),
        }
        i += 2;
    }
    Ok(a)
}

/// One hand-masked logo: video, frame image, polygon (640x360 pixels).
struct Case {
    video: String,
    image: PathBuf,
    poly: Vec<Pt>,
}

fn shape_poly(v: &Value) -> Option<Vec<Pt>> {
    let arr = v.as_array()?;
    if arr.len() == 4 && arr.iter().all(|x| x.is_number()) {
        let b: Vec<f64> = arr.iter().filter_map(|x| x.as_f64()).collect();
        return Some(vec![pt(b[0], b[1]), pt(b[2], b[1]), pt(b[2], b[3]), pt(b[0], b[3])]);
    }
    let p: Vec<Pt> = arr.iter().filter_map(|q| Some(pt(q.get(0)?.as_f64()?, q.get(1)?.as_f64()?))).collect();
    (p.len() >= 3).then_some(p)
}

/// One case per video (a random eligible logo: at least 16 px on its short side, 400 px of
/// area, 4 px clear of the frame border), videos in a seeded random order.
fn cases(a: &Args) -> Result<Vec<Case>> {
    let frames = a.frames_dir.clone().unwrap_or_else(|| a.root.join("frames"));
    let mut files: Vec<PathBuf> = fs::read_dir(a.root.join("ann"))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    files.sort();
    let mut rng = Rng::new(a.seed);
    // Fisher-Yates
    for i in (1..files.len()).rev() {
        files.swap(i, rng.below(i + 1));
    }
    let mut out = Vec::new();
    for f in files {
        if out.len() >= a.cases {
            break;
        }
        let video = f.file_stem().unwrap().to_string_lossy().to_string();
        let ann: Value = serde_json::from_str(&fs::read_to_string(&f)?)?;
        let mut cand = Vec::new();
        for (key, entry) in ann.as_object().into_iter().flatten() {
            let image = frames.join(&video).join(format!("{key}.png"));
            for s in entry.get("brand").and_then(|b| b.as_array()).into_iter().flatten() {
                let Some(poly) = shape_poly(s) else { continue };
                let b = bounds(std::slice::from_ref(&poly)).unwrap();
                let area = brandmask_core::geom::polygon_area(&poly);
                if (b[2] - b[0]).min(b[3] - b[1]) >= 16.0 && area >= 400.0 && b[0] >= 4.0 && b[1] >= 4.0 && b[2] <= 636.0 && b[3] <= 356.0 {
                    cand.push((image.clone(), poly));
                }
            }
        }
        cand.retain(|(p, _)| p.exists());
        if cand.is_empty() {
            continue;
        }
        let (image, poly) = cand.swap_remove(rng.below(cand.len()));
        out.push(Case { video, image, poly });
    }
    Ok(out)
}

fn scenarios() -> Vec<Scenario> {
    let mut v = Vec::new();
    for context in [Context::Camera, Context::Object] {
        for motion in [MotionKind::Translate, MotionKind::Rotate, MotionKind::Scale, MotionKind::Perspective, MotionKind::Combined] {
            v.push(Scenario { motion, context, degrade: Degrade::default() });
        }
        let d = Degrade::default();
        for degrade in [Degrade { blur: true, ..d }, Degrade { noise: true, ..d }, Degrade { light: true, ..d }, Degrade { occlude: true, ..d }, Degrade { blur: true, noise: true, light: true, occlude: true }] {
            v.push(Scenario { motion: MotionKind::Combined, context, degrade });
        }
    }
    v
}

/// A method, whether it uses the last step's motion as a prior (constant velocity, "+cv"),
/// and whether it carries its inlier points between steps ("+kp").
#[derive(Clone, Copy)]
struct Variant {
    m: Method,
    cv: bool,
    kp: bool,
}

impl Variant {
    fn name(&self) -> String {
        format!("{}{}{}", self.m.name(), if self.cv { "+cv" } else { "" }, if self.kp { "+kp" } else { "" })
    }
}

fn methods() -> Vec<Variant> {
    let v = |m, cv| Variant { m, cv, kp: false };
    let vk = |m| Variant { m, cv: true, kp: true };
    let region = |n, model| Method::Region { max_pts: n, model };
    let edges = |inset, model| Method::Edges { max_pts: 64, inset, model };
    vec![
        v(Method::Block { radius: 12 }, false),
        v(region(256, Model::Translation), false),
        v(region(256, Model::Affine), false),
        v(region(256, Model::Homography), false),
        v(region(64, Model::Homography), false),
        v(edges(0.0, Model::Affine), false),
        v(edges(0.0, Model::Homography), false),
        v(edges(3.0, Model::Homography), false),
        v(region(256, Model::Homography), true),
        v(edges(0.0, Model::Homography), true),
        vk(region(256, Model::Homography)),
        vk(region(64, Model::Homography)),
        vk(edges(0.0, Model::Homography)),
        vk(edges(3.0, Model::Homography)),
    ]
}

/// Accumulated scores of one (scenario, method).
#[derive(Default)]
struct Acc {
    /// Per horizon: IoU sum, IoU >= 0.5 count, vertex error sum, samples.
    iou: [f64; 4],
    held: [f64; 4],
    verr: [f64; 4],
    n: [f64; 4],
    /// Per-step medians of point endpoint error (flow methods).
    epe: Vec<f64>,
    steps: f64,
    untrusted: f64,
    ms: f64,
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn main() -> Result<()> {
    let a = args()?;
    let cs = cases(&a)?;
    if cs.is_empty() {
        bail!("no cases under {} (frames: {:?})", a.root.display(), a.frames_dir);
    }
    eprintln!("{} cases, {} frames each", cs.len(), a.len);
    let ctx = Arc::new(GpuContext::new()?);
    eprintln!("adapter: {}", ctx.describe());
    let ops = GpuFrameOps::new(ctx.clone());
    let tracker = Tracker::new(ctx.clone(), TrackerConfig::default());
    tracker.warm_up()?;
    let scs = scenarios();
    let ms = methods();
    let mut acc: BTreeMap<(String, String), Acc> = BTreeMap::new();
    let t_all = Instant::now();
    for (ci, c) in cs.iter().enumerate() {
        let img = image::open(&c.image).with_context(|| c.image.display().to_string())?.to_rgb8();
        let (w, h) = img.dimensions();
        let src = Source::new(GrayF::from_gray(&to_gray(&img)), c.poly.clone());
        let b = bounds(std::slice::from_ref(&c.poly)).unwrap();
        let area0 = mask_area(&raster(std::slice::from_ref(&c.poly), w, h)).max(1);
        for (si, sc) in scs.iter().enumerate() {
            let seed = a.seed * 1_000_003 + (ci * 100 + si) as u64;
            // The same motion for both contexts and all degradations of a motion kind.
            let mut prng = Rng::derive(a.seed, (ci * 10 + sc.motion as usize) as u64);
            let params = MotionParams::draw(sc.motion, b, w, h, a.len, &mut prng);
            let frames: Vec<TrackFrame> = (0..=a.len).map(|t| tracker.prepare(ops.upload_gray(&src.render(sc, &params, t, a.len, seed)), true)).collect();
            let truth: Vec<Homography> = (0..=a.len).map(|t| params.at(t)).collect();
            let truth_masks: Vec<_> = (0..=a.len).map(|t| raster(&[src.truth(&params, t)], w, h)).collect();
            for m in &ms {
                let e = acc.entry((format!("{:?}/{}", sc.context, sc.name()), m.name())).or_default();
                let mut rng = Rng::derive(seed, 7);
                let mut est = Homography::identity();
                let mut last: Option<Homography> = None;
                let mut carried = [Carried::default()];
                for t in 1..=a.len {
                    let polys = vec![c.poly.iter().map(|p| est.map(p)).collect::<Vec<Pt>>()];
                    let t0 = Instant::now();
                    let prior = last.filter(|_| m.cv).map(|h| vec![h]);
                    let polys_prev = polys[0].clone();
                    let r = tracker.step(&m.m, &frames[t - 1], &frames[t], &[polys], prior.as_deref(), m.kp.then_some(&mut carried[..]), &mut rng)?.remove(0);
                    last = Some(r.h);
                    e.ms += t0.elapsed().as_secs_f64() * 1000.0;
                    e.steps += 1.0;
                    e.untrusted += (!r.ok) as u8 as f64;
                    if !r.flows.is_empty() {
                        let step_truth = truth[t].compose(&truth[t - 1].inverse().unwrap());
                        let mut d: Vec<f64> = r.flows.iter().map(|(s, d)| (step_truth.map(s) - d).norm()).collect();
                        e.epe.push(median(&mut d));
                    }
                    est = r.h.compose(&est);
                    if let Some((ts, tm)) = &a.trace {
                        if format!("{:?}/{}", sc.context, sc.name()).contains(ts.as_str()) && m.name() == *tm {
                            let verr = c.poly.iter().map(|p| (est.map(p) - truth[t].map(p)).norm()).sum::<f64>() / c.poly.len() as f64;
                            let cen = brandmask_core::geom::centroid(&polys_prev);
                            let st = truth[t].compose(&truth[t - 1].inverse().unwrap());
                            let (fm, tm) = (r.h.map(&cen) - cen, st.map(&cen) - cen);
                            eprintln!(
                                "trace case {ci} t {t}: points {} used {} inliers {} ok {} mad {:?} step ({:.2}, {:.2}) truth ({:.2}, {:.2}) vertex err {verr:.2}",
                                r.points, r.used, r.inliers, r.ok, r.mad, fm.x, fm.y, tm.x, tm.y
                            );
                        }
                    }
                    if let Some(k) = HORIZONS.iter().position(|&x| x == t) {
                        // Scored only while at least 30% of the true mask is in the frame.
                        if mask_area(&truth_masks[t]) * 10 >= area0 * 3 {
                            let em = raster(&[c.poly.iter().map(|p| est.map(p)).collect()], w, h);
                            let iou = mask_iou(&em, &truth_masks[t]);
                            let verr = c.poly.iter().map(|p| (est.map(p) - truth[t].map(p)).norm()).sum::<f64>() / c.poly.len() as f64;
                            e.iou[k] += iou;
                            e.held[k] += (iou >= 0.5) as u8 as f64;
                            e.verr[k] += verr;
                            e.n[k] += 1.0;
                        }
                    }
                }
            }
        }
        eprintln!("case {}/{} {} done ({:.0} s)", ci + 1, cs.len(), c.video, t_all.elapsed().as_secs_f64());
    }
    // Report: JSON with everything, and markdown tables on stdout.
    let mut rows = Vec::new();
    for ((sc, m), e) in &mut acc {
        let per_h: Vec<Value> = (0..4)
            .map(|k| {
                let n = e.n[k].max(1.0);
                json!({"h": HORIZONS[k], "iou": e.iou[k] / n, "held": e.held[k] / n, "vertex_err": e.verr[k] / n, "n": e.n[k]})
            })
            .collect();
        rows.push(json!({
            "scenario": sc, "method": m, "horizons": per_h,
            "epe_median": median(&mut e.epe.clone()), "untrusted_steps": e.untrusted / e.steps.max(1.0), "ms_per_step": e.ms / e.steps.max(1.0),
        }));
    }
    let out = json!({"cases": cs.iter().map(|c| json!({"video": c.video, "image": c.image, "bbox": bounds(std::slice::from_ref(&c.poly))})).collect::<Vec<_>>(), "len": a.len, "rows": rows});
    if let Some(d) = a.out.parent() {
        fs::create_dir_all(d)?;
    }
    fs::write(&a.out, serde_json::to_string_pretty(&out)?)?;
    print_tables(&acc, &ms);
    eprintln!("wrote {} ({:.0} s)", a.out.display(), t_all.elapsed().as_secs_f64());
    Ok(())
}

fn print_tables(acc: &BTreeMap<(String, String), Acc>, ms: &[Variant]) {
    let names: Vec<String> = ms.iter().map(|m| m.name()).collect();
    let mut scen: Vec<String> = acc.keys().map(|k| k.0.clone()).collect();
    scen.dedup();
    for (k, &hz) in HORIZONS.iter().enumerate() {
        println!("\n### Mean IoU after {hz} frame(s)\n");
        println!("| scenario | {} |", names.join(" | "));
        println!("|---|{}", "---|".repeat(names.len()));
        let mut tot = vec![0.0; names.len()];
        for s in &scen {
            let cells: Vec<String> = names
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let e = &acc[&(s.clone(), m.clone())];
                    let v = e.iou[k] / e.n[k].max(1.0);
                    tot[i] += v;
                    format!("{v:.3}")
                })
                .collect();
            println!("| {s} | {} |", cells.join(" | "));
        }
        println!("| **mean** | {} |", tot.iter().map(|t| format!("**{:.3}**", t / scen.len() as f64)).collect::<Vec<_>>().join(" | "));
    }
    println!("\n### Mean vertex error (px at 640x360) after 30 frames / held (IoU >= 0.5) after 30\n");
    println!("| scenario | {} |", names.join(" | "));
    println!("|---|{}", "---|".repeat(names.len()));
    for s in &scen {
        let cells: Vec<String> = names
            .iter()
            .map(|m| {
                let e = &acc[&(s.clone(), m.clone())];
                format!("{:.1} / {:.0}%", e.verr[3] / e.n[3].max(1.0), 100.0 * e.held[3] / e.n[3].max(1.0))
            })
            .collect();
        println!("| {s} | {} |", cells.join(" | "));
    }
    println!("\n### Per-step flow: median point EPE (px) / steps flagged untrusted\n");
    println!("| scenario | {} |", names.join(" | "));
    println!("|---|{}", "---|".repeat(names.len()));
    for s in &scen {
        let cells: Vec<String> = names
            .iter()
            .map(|m| {
                let e = &acc[&(s.clone(), m.clone())];
                let mut v = e.epe.clone();
                let epe = median(&mut v);
                let epe = if epe.is_nan() { "-".to_string() } else { format!("{epe:.2}") };
                format!("{epe} / {:.0}%", 100.0 * e.untrusted / e.steps.max(1.0))
            })
            .collect();
        println!("| {s} | {} |", cells.join(" | "));
    }
}

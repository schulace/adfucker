//! `brandmask calibrate-scores`: fit the per-branch score calibration (see
//! brandmask_detect::calibration) on labelled synth detections, and report how well it is
//! calibrated and what each confidence threshold would keep.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

use brandmask_core::geom::BBox;
use brandmask_core::video::frame_name;
use brandmask_detect::calibration::{features, fit_logistic, Logistic, ScoreCalibration, FEATURES};
use brandmask_detect::{Detector, DetectionSource};
use brandmask_eval::clip_dirs;
use brandmask_synth::FrameLabels;

/// Same rule as `brandmask eval`: same brand and box IoU >= this with a true logo.
const IOU_CORRECT: f64 = 0.3;

/// One labelled detection: (branch, features, correct).
type Sample = (DetectionSource, [f64; FEATURES], bool);

fn labels_by_frame(clip: &Path) -> Result<HashMap<usize, FrameLabels>> {
    let text = fs::read_to_string(clip.join("labels.jsonl")).with_context(|| format!("{}/labels.jsonl", clip.display()))?;
    text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str::<FrameLabels>(l).map(|f| (f.frame, f)).map_err(Into::into)).collect()
}

/// Runs `det` on every `every`-th frame of each clip under the `gt` roots and labels its
/// detections.
fn collect(det: &mut Detector, gt: &[PathBuf], every: usize, log: &mut dyn FnMut(&str)) -> Result<Vec<Sample>> {
    let mut out = Vec::new();
    let mut clips = Vec::new();
    for root in gt {
        clips.extend(clip_dirs(root)?);
    }
    for (ci, clip) in clips.iter().enumerate() {
        let labels = labels_by_frame(clip)?;
        let mut frames: Vec<usize> = labels.keys().copied().collect();
        frames.sort_unstable();
        for &f in frames.iter().step_by(every.max(1)) {
            let rgb = image::open(clip.join("frames").join(frame_name(f)))?.to_rgb8();
            let ops = det.frame_ops();
            let rgb_gpu = ops.upload_rgb(&rgb);
            let mut enc = ops.encoder();
            let gray = ops.gray(&mut enc, &rgb_gpu);
            ops.submit(enc);
            let dets = det.detect_frame(Some(&rgb_gpu), &gray, Some(&rgb))?;
            let truth: Vec<(&str, BBox)> = labels[&f].instances.iter().map(|i| (i.brand.as_str(), BBox { x0: i.bbox[0], y0: i.bbox[1], x1: i.bbox[2], y1: i.bbox[3] })).collect();
            for d in &dets {
                let Some(bb) = d.frame_bbox(&det.models[d.variant].info) else { continue };
                let correct = truth.iter().any(|(b, t)| *b == d.id.brand.as_str() && bb.iou(t) >= IOU_CORRECT);
                out.push((d.source, features(d), correct));
            }
        }
        log(&format!("[{}/{}] {}: {} detections so far", ci + 1, clips.len(), clip.display(), out.len()));
    }
    Ok(out)
}

fn branch(samples: &[Sample], src: DetectionSource) -> Vec<([f64; FEATURES], bool)> {
    samples.iter().filter(|s| s.0 == src).map(|s| (s.1, s.2)).collect()
}

/// Mean predicted probability vs fraction actually correct, in deciles of predicted p.
fn reliability(name: &str, m: &Logistic, s: &[([f64; FEATURES], bool)]) {
    println!("\n{name}: {} detections, {} correct", s.len(), s.iter().filter(|x| x.1).count());
    println!("| predicted p | n | mean predicted | actually correct |");
    println!("|---|---:|---:|---:|");
    for b in 0..10 {
        let (lo, hi) = (b as f64 / 10.0, (b + 1) as f64 / 10.0);
        let bin: Vec<(f64, bool)> = s.iter().map(|(x, y)| (m.prob(*x), *y)).filter(|(p, _)| *p >= lo && (*p < hi || b == 9)).collect();
        if bin.is_empty() {
            continue;
        }
        let mean = bin.iter().map(|b| b.0).sum::<f64>() / bin.len() as f64;
        let real = bin.iter().filter(|b| b.1).count() as f64 / bin.len() as f64;
        println!("| {lo:.1}-{hi:.1} | {} | {mean:.2} | {real:.2} |", bin.len());
    }
}

/// The branch's logistic fit; a branch whose detections are all wrong (or all right) gets a
/// constant probability instead: its smoothed hit rate, (correct + 0.5) / (n + 1).
fn fit_or_constant(name: &str, s: &[([f64; FEATURES], bool)]) -> Result<Logistic> {
    let pos = s.iter().filter(|x| x.1).count();
    if pos == 0 || pos == s.len() {
        let p = (pos as f64 + 0.5) / (s.len() as f64 + 1.0);
        println!("{name}: {pos} of {} detections correct; constant probability {p:.4}", s.len());
        return Ok(Logistic { bias: (p / (1.0 - p)).ln(), w: vec![0.0; FEATURES] });
    }
    fit_logistic(s).with_context(|| format!("{name} branch"))
}

/// Keep table for one branch's model: (threshold, kept, precision, share of correct kept).
fn keep_rows(m: &Logistic, s: &[([f64; FEATURES], bool)]) -> Vec<(f64, usize, f64, f64)> {
    let n_correct = s.iter().filter(|x| x.1).count().max(1);
    [0.05, 0.1, 0.3, 0.5, 0.7]
        .iter()
        .map(|&t| {
            let kept: Vec<bool> = s.iter().filter(|(x, _)| m.prob(*x) >= t).map(|x| x.1).collect();
            let good = kept.iter().filter(|&&y| y).count();
            (t, kept.len(), good as f64 / kept.len().max(1) as f64, good as f64 / n_correct as f64)
        })
        .collect()
}

pub fn cmd_calibrate_scores(det: &mut Detector, gt: &[PathBuf], out: &Path, every: usize, log: &mut dyn FnMut(&str)) -> Result<()> {
    let samples = collect(det, gt, every, log)?;
    let (kp, sh) = (branch(&samples, DetectionSource::Keypoint), branch(&samples, DetectionSource::Shape));
    if kp.is_empty() {
        bail!("no keypoint detections to calibrate on");
    }
    // The shape branch is off by default: without detections it keeps a neutral constant.
    let shape = if sh.is_empty() {
        println!("shape: no detections (branch disabled); constant probability 0.5");
        Logistic { bias: 0.0, w: vec![0.0; FEATURES] }
    } else {
        fit_or_constant("shape", &sh)?
    };
    let cal = ScoreCalibration { keypoint: fit_or_constant("keypoint", &kp)?, shape, fitted_on: format!("{} (every {every} frames, {} detections)", gt.iter().map(|g| g.display().to_string()).collect::<Vec<_>>().join(", "), samples.len()) };
    reliability("keypoint", &cal.keypoint, &kp);
    if !sh.is_empty() {
        reliability("shape", &cal.shape, &sh);
    }
    // What each evidence feature adds: the keypoint model refitted without it.
    let names = ["ln(1+inliers)", "coverage", "colour palette", "sharp outline"];
    println!("\nkeypoint model with each feature left out (in-sample): kept / precision / correct kept at p >= 0.3 and 0.5");
    let row = |m: &Logistic| keep_rows(m, &kp).into_iter().filter(|r| r.0 == 0.3 || r.0 == 0.5).map(|(t, k, p, c)| format!("p>={t:.1}: {k} / {:.1}% / {:.1}%", 100.0 * p, 100.0 * c)).collect::<Vec<_>>().join("   ");
    println!("  all features:          {}", row(&cal.keypoint));
    for (f, name) in names.iter().enumerate() {
        let drop: Vec<([f64; FEATURES], bool)> = kp.iter().map(|(x, y)| {
            let mut x = *x;
            x[f] = 0.0;
            (x, *y)
        }).collect();
        if let Ok(m) = fit_or_constant(name, &drop) {
            println!("  without {name:<14} {}", keep_rows(&m, &drop).into_iter().filter(|r| r.0 == 0.3 || r.0 == 0.5).map(|(t, k, p, c)| format!("p>={t:.1}: {k} / {:.1}% / {:.1}%", 100.0 * p, 100.0 * c)).collect::<Vec<_>>().join("   "));
        }
    }
    // What a confidence threshold would keep, both branches together.
    let prob = |src: DetectionSource, x: [f64; FEATURES]| match src {
        DetectionSource::Keypoint => cal.keypoint.prob(x),
        DetectionSource::Shape => cal.shape.prob(x),
    };
    let all: Vec<(f64, bool, DetectionSource)> = samples.iter().map(|(src, x, y)| (prob(*src, *x), *y, *src)).collect();
    let n_correct = all.iter().filter(|a| a.1).count().max(1);
    println!("\n| min_confidence | kept | precision | correct kept | keypoint kept | shape kept |");
    println!("|---:|---:|---:|---:|---:|---:|");
    for t in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7] {
        let kept: Vec<&(f64, bool, DetectionSource)> = all.iter().filter(|a| a.0 >= t).collect();
        let good = kept.iter().filter(|a| a.1).count();
        let kpk = kept.iter().filter(|a| a.2 == DetectionSource::Keypoint).count();
        println!("| {t:.2} | {} | {:.1}% | {:.1}% | {kpk} | {} |", kept.len(), 100.0 * good as f64 / kept.len().max(1) as f64, 100.0 * good as f64 / n_correct as f64, kept.len() - kpk);
    }
    if let Some(dir) = out.parent() {
        fs::create_dir_all(dir)?;
    }
    cal.save(out)?;
    println!("\ncalibration -> {}\n{}", out.display(), serde_json::to_string_pretty(&cal)?);
    Ok(())
}

//! Qualitative check on real motion: track the hand masks of one annotated frame through the
//! video's consecutive frames to a later annotated frame of the same shot, and score them
//! against that frame's hand masks (each tracked mask vs its best-overlapping hand mask).
//!
//! Usage: flow_real --frames DIR --ref-dir DATASET_FRAMES/<video> --ann ann/<video>.json
//!                  --from t0265 --to t0280 [--overlay out.png]
//! DIR holds the video's consecutive 640x360 frames as numbered PNGs; the frames matching the
//! two annotated stills are found by smallest mean absolute difference.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{bail, Context as _, Result};
use brandmask_core::geom::{pt, Pt};
use brandmask_core::raster::to_gray;
use brandmask_core::rng::Rng;
use brandmask_core::warp::{Homography, Warp};
use brandmask_gpu::{GpuContext, GpuFrameOps};
use brandmask_track::synth::{mask_iou, raster};
use brandmask_track::tracker::{Carried, TrackFrame, TrackerConfig};
use brandmask_track::{Method, Model, Tracker};
use image::{GrayImage, Rgb, RgbImage};
use serde_json::Value;

fn shape_poly(v: &Value) -> Option<Vec<Pt>> {
    let arr = v.as_array()?;
    if arr.len() == 4 && arr.iter().all(|x| x.is_number()) {
        let b: Vec<f64> = arr.iter().filter_map(|x| x.as_f64()).collect();
        return Some(vec![pt(b[0], b[1]), pt(b[2], b[1]), pt(b[2], b[3]), pt(b[0], b[3])]);
    }
    let p: Vec<Pt> = arr.iter().filter_map(|q| Some(pt(q.get(0)?.as_f64()?, q.get(1)?.as_f64()?))).collect();
    (p.len() >= 3).then_some(p)
}

fn mad(a: &GrayImage, b: &GrayImage) -> f64 {
    a.as_raw().iter().zip(b.as_raw()).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.as_raw().len() as f64
}

fn main() -> Result<()> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1)).cloned();
    let frames_dir = PathBuf::from(get("--frames").context("--frames")?);
    let ref_dir = PathBuf::from(get("--ref-dir").context("--ref-dir")?);
    let ann: Value = serde_json::from_str(&fs::read_to_string(get("--ann").context("--ann")?)?)?;
    let (from, to) = (get("--from").context("--from")?, get("--to").context("--to")?);
    let polys_of = |k: &str| -> Vec<Vec<Pt>> { ann[k]["brand"].as_array().into_iter().flatten().filter_map(shape_poly).collect() };
    let (start, target) = (polys_of(&from), polys_of(&to));
    if start.is_empty() || target.is_empty() {
        bail!("no brand shapes at {from} or {to}");
    }
    let mut files: Vec<PathBuf> = fs::read_dir(&frames_dir)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "png")).collect();
    files.sort();
    let rgb: Vec<RgbImage> = files.iter().map(|f| image::open(f).map(|i| i.to_rgb8())).collect::<Result<_, _>>()?;
    let gray: Vec<GrayImage> = rgb.iter().map(to_gray).collect();
    let find = |k: &str| -> Result<(usize, f64)> {
        let r = to_gray(&image::open(ref_dir.join(format!("{k}.png")))?.to_rgb8());
        Ok(gray.iter().enumerate().map(|(i, g)| (i, mad(g, &r))).min_by(|a, b| a.1.total_cmp(&b.1)).unwrap())
    };
    let ((i0, m0), (i1, m1)) = (find(&from)?, find(&to)?);
    eprintln!("{from} = {} (MAD {m0:.2}), {to} = {} (MAD {m1:.2}): {} steps", files[i0].display(), files[i1].display(), i1 as i64 - i0 as i64);
    if i1 <= i0 {
        bail!("{to} is not after {from} in the extracted frames");
    }
    let (w, h) = gray[0].dimensions();
    let ctx = Arc::new(GpuContext::new()?);
    let ops = GpuFrameOps::new(ctx.clone());
    let tracker = Tracker::new(ctx, TrackerConfig::default());
    let frames: Vec<TrackFrame> = gray[i0..=i1].iter().map(|g| tracker.prepare(ops.upload_gray(g), true)).collect();
    let target_masks: Vec<GrayImage> = target.iter().map(|p| raster(std::slice::from_ref(p), w, h)).collect();
    let score = |polys: &[Vec<Pt>]| -> Vec<f64> {
        polys.iter().map(|p| { let m = raster(std::slice::from_ref(p), w, h); target_masks.iter().map(|t| mask_iou(&m, t)).fold(0.0, f64::max) }).collect()
    };
    let region = Method::Region { max_pts: 256, model: Model::Homography };
    let edges = Method::Edges { max_pts: 64, inset: 0.0, model: Model::Homography };
    let variants: [(&str, Option<Method>, bool); 6] = [
        ("static (no tracking)", None, false),
        ("block_r12", Some(Method::Block { radius: 12 }), false),
        ("region256_homog", Some(region), false),
        ("edges64_homog", Some(edges), false),
        ("region256_homog+cv+kp", Some(region), true),
        ("edges64_homog+cv+kp", Some(edges), true),
    ];
    println!("| method | IoU per mask vs hand masks at {to} | mean |\n|---|---|---|");
    let mut overlay = rgb[i1].clone();
    for (vi, (name, m, kp)) in variants.iter().enumerate() {
        let mut est = vec![Homography::identity(); start.len()];
        if let Some(m) = m {
            let mut rng = Rng::new(1);
            let mut last: Option<Vec<Homography>> = None;
            let mut carried = vec![Carried::default(); start.len()];
            for t in 1..frames.len() {
                let masks: Vec<Vec<Vec<Pt>>> = start.iter().zip(&est).map(|(p, e)| vec![p.iter().map(|q| e.map(q)).collect()]).collect();
                let prior = last.as_ref().filter(|_| *kp);
                let r = tracker.step(m, &frames[t - 1], &frames[t], &masks, prior.map(|v| &v[..]), kp.then_some(&mut carried[..]), &mut rng)?;
                for (e, s) in est.iter_mut().zip(&r) {
                    *e = s.h.compose(e);
                }
                last = Some(r.iter().map(|s| s.h).collect());
            }
        }
        let polys: Vec<Vec<Pt>> = start.iter().zip(&est).map(|(p, e)| p.iter().map(|q| e.map(q)).collect()).collect();
        let s = score(&polys);
        println!("| {name} | {} | {:.3} |", s.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(", "), s.iter().sum::<f64>() / s.len() as f64);
        let colour = [Rgb([255, 255, 255]), Rgb([255, 64, 64]), Rgb([64, 255, 64]), Rgb([64, 160, 255]), Rgb([255, 255, 0]), Rgb([255, 0, 255])][vi];
        for p in &polys {
            draw_poly(&mut overlay, p, colour);
        }
    }
    for p in &target {
        draw_poly(&mut overlay, p, Rgb([0, 0, 0]));
    }
    if let Some(o) = get("--overlay") {
        overlay.save(&o)?;
        eprintln!("overlay: {o} (white static, red block, green region, blue edges, yellow region+cv+kp, magenta edges+cv+kp, black hand mask)");
    }
    Ok(())
}

fn draw_poly(img: &mut RgbImage, p: &[Pt], c: Rgb<u8>) {
    let (w, h) = img.dimensions();
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        let n = ((b - a).norm().ceil() as usize).max(1);
        for k in 0..=n {
            let q = a + (b - a) * (k as f64 / n as f64);
            if q.x >= 0.0 && q.y >= 0.0 && (q.x as u32) < w && (q.y as u32) < h {
                img.put_pixel(q.x as u32, q.y as u32, c);
            }
        }
    }
}

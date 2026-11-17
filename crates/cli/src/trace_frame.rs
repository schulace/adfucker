//! `brandmask trace-frame`: run one frame through the keyframe pipeline with tracing on and
//! write every host-side intermediate as an image, plus `trace.json` and an `index.html`
//! flowchart of the steps (CPU / GPU / transfers, timings). GPU-only intermediates are
//! described, not shown: tracing never adds GPU -> host copies.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use image::{imageops, GrayImage, Rgb, RgbImage};
use serde_json::json;

use brandmask_core::geom::Pt;
use brandmask_core::render::{render_warped, TemplatePyramid};
use brandmask_core::warp::Warp;
use brandmask_detect::trace::KeyframeTrace;
use brandmask_detect::{Detection, DetectionSource, Detector};
use brandmask_gpu::GpuMasker;
use brandmask_library::Library;
use brandmask_mask::occlusion::{compute_evidence, indent_exclusion, HysteresisSegmenter, IndentConfig, IndentState, OcclusionSegmenter};
use brandmask_mask::{region_geometry, template_hulls, FillMode, HullConfig, RegionConfig};
use brandmask_synth::FrameLabels;

const GREEN: Rgb<u8> = Rgb([40, 230, 80]);
const RED: Rgb<u8> = Rgb([255, 50, 50]);
const CYAN: Rgb<u8> = Rgb([40, 220, 255]);
const YELLOW: Rgb<u8> = Rgb([255, 220, 40]);
const MAGENTA: Rgb<u8> = Rgb([255, 60, 220]);

fn put(img: &mut RgbImage, x: i64, y: i64, c: Rgb<u8>) {
    if x >= 0 && y >= 0 && (x as u32) < img.width() && (y as u32) < img.height() {
        img.put_pixel(x as u32, y as u32, c);
    }
}

/// Line of thickness `t` (Bresenham, squared brush).
fn line(img: &mut RgbImage, a: (f64, f64), b: (f64, f64), c: Rgb<u8>, t: i64) {
    let n = ((b.0 - a.0).abs().max((b.1 - a.1).abs()).ceil() as i64).max(1);
    for i in 0..=n {
        let f = i as f64 / n as f64;
        let (x, y) = ((a.0 + f * (b.0 - a.0)).round() as i64, (a.1 + f * (b.1 - a.1)).round() as i64);
        for dy in -t / 2..=t / 2 {
            for dx in -t / 2..=t / 2 {
                put(img, x + dx, y + dy, c);
            }
        }
    }
}

fn polygon(img: &mut RgbImage, pts: &[Pt], c: Rgb<u8>, t: i64) {
    for i in 0..pts.len() {
        let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
        line(img, (a.x, a.y), (b.x, b.y), c, t);
    }
}

fn rect(img: &mut RgbImage, x0: f64, y0: f64, x1: f64, y1: f64, c: Rgb<u8>, t: i64) {
    polygon(img, &[Pt::new(x0, y0), Pt::new(x1, y0), Pt::new(x1, y1), Pt::new(x0, y1)], c, t);
}

fn circle(img: &mut RgbImage, cx: f64, cy: f64, r: f64, c: Rgb<u8>, t: i64) {
    let n = ((r * 6.3).ceil() as usize).max(12);
    let pts: Vec<Pt> = (0..n).map(|i| i as f64 / n as f64 * TAU).map(|a| Pt::new(cx + r * a.cos(), cy + r * a.sin())).collect();
    polygon(img, &pts, c, t);
}

/// Darkened copy so overlays stand out.
fn dim(img: &RgbImage, k: f32) -> RgbImage {
    let mut o = img.clone();
    for p in o.pixels_mut() {
        for c in 0..3 {
            p[c] = (p[c] as f32 * k) as u8;
        }
    }
    o
}

fn gray_rgb(g: &GrayImage) -> RgbImage {
    RgbImage::from_fn(g.width(), g.height(), |x, y| {
        let v = g.get_pixel(x, y)[0];
        Rgb([v, v, v])
    })
}

/// Downscaled to at most `max_w` wide (for the page).
fn fit(img: &RgbImage, max_w: u32) -> RgbImage {
    if img.width() <= max_w {
        return img.clone();
    }
    let h = (img.height() as f64 * max_w as f64 / img.width() as f64).round() as u32;
    imageops::resize(img, max_w, h.max(1), imageops::FilterType::Triangle)
}

/// Images side by side, top-aligned, 8 px apart, wrapped to rows of at most `max_w`.
fn montage(tiles: &[RgbImage], max_w: u32) -> RgbImage {
    let mut rows: Vec<Vec<&RgbImage>> = vec![Vec::new()];
    let mut w = 0;
    for t in tiles {
        if w + t.width() > max_w && !rows.last().unwrap().is_empty() {
            rows.push(Vec::new());
            w = 0;
        }
        w += t.width() + 8;
        rows.last_mut().unwrap().push(t);
    }
    let width = rows.iter().map(|r| r.iter().map(|t| t.width() + 8).sum::<u32>()).max().unwrap_or(1);
    let height: u32 = rows.iter().map(|r| r.iter().map(|t| t.height()).max().unwrap_or(0) + 8).sum();
    let mut out = RgbImage::from_pixel(width.max(1), height.max(1), Rgb([24, 24, 24]));
    let mut y = 0;
    for r in &rows {
        let mut x = 0;
        for t in r {
            imageops::replace(&mut out, *t, x as i64, y as i64);
            x += t.width() + 8;
        }
        y += r.iter().map(|t| t.height()).max().unwrap_or(0) + 8;
    }
    out
}

fn det_json(d: &Detection) -> serde_json::Value {
    json!({ "logo": d.id.to_string(), "source": format!("{:?}", d.source), "score": d.score, "evidence": d.evidence, "inliers": d.inliers.len(), "model": d.geometry.kind_name() })
}

/// Outlines of detections (warped template hull), keypoint inliers as dots.
fn draw_dets(img: &mut RgbImage, det: &Detector, dets: &[Detection]) {
    for d in dets {
        let c = match d.source {
            DetectionSource::Keypoint => CYAN,
            DetectionSource::Shape => MAGENTA,
        };
        let poly = d.geometry.warp_polygon(&det.models[d.variant].info.hull, 4.0);
        polygon(img, &poly, c, 5);
        for (_, f) in &d.inliers {
            circle(img, f.x, f.y, 3.0, YELLOW, 2);
        }
    }
}

struct Step {
    title: &'static str,
    side: &'static str,
    what: String,
    image: Option<&'static str>,
    table: String,
    ms: Option<f64>,
    /// Transfer note shown on the arrow into this step.
    arrow: Option<&'static str>,
}

fn html_table(head: &[&str], rows: &[Vec<String>]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let mut s = String::from("<table><tr>");
    for h in head {
        let _ = write!(s, "<th>{h}</th>");
    }
    s.push_str("</tr>");
    for r in rows {
        s.push_str("<tr>");
        for c in r {
            let _ = write!(s, "<td>{c}</td>");
        }
        s.push_str("</tr>");
    }
    s.push_str("</table>");
    s
}

fn write_html(out: &Path, frame: &Path, steps: &[Step]) -> Result<()> {
    let mut s = String::new();
    let _ = write!(
        s,
        r#"<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Keyframe trace</title><style>
:root {{ --bg:#111418; --card:#1b2027; --ink:#e6e9ee; --muted:#9aa4b2; --cpu:#f59e0b; --gpu:#3b82f6; --xfer:#9ca3af; }}
body {{ background:var(--bg); color:var(--ink); font:15px/1.45 system-ui, sans-serif; margin:0; padding:24px 16px; }}
main {{ max-width:1100px; margin:0 auto; }} h1 {{ font-size:22px; margin:0 0 4px; }} .sub {{ color:var(--muted); margin-bottom:24px; }}
.card {{ background:var(--card); border-radius:10px; padding:14px 16px; border-left:6px solid var(--xfer); }}
.card.cpu {{ border-left-color:var(--cpu); }} .card.gpu {{ border-left-color:var(--gpu); }}
.card h2 {{ font-size:17px; margin:0 0 6px; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
.tag {{ font-size:12px; padding:2px 8px; border-radius:99px; color:#111; font-weight:600; }} .tag.cpu {{ background:var(--cpu); }} .tag.gpu {{ background:var(--gpu); color:#fff; }}
.ms {{ color:var(--muted); font-weight:400; font-size:13px; }} .what {{ color:#cfd5dd; margin:0 0 10px; }}
img {{ max-width:100%; border-radius:6px; display:block; }} table {{ border-collapse:collapse; margin-top:10px; font-size:13px; }}
td, th {{ border-bottom:1px solid #2c333d; padding:3px 10px 3px 0; text-align:left; }} th {{ color:var(--muted); font-weight:500; }}
.arrow {{ text-align:center; color:var(--muted); margin:6px 0; font-size:13px; }} .arrow b {{ display:block; font-size:20px; color:var(--xfer); }}
.legend span {{ margin-right:14px; }} .sw {{ display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; }}
</style></head><body><main><h1>Keyframe trace</h1><div class="sub">{}<br><span class="legend"><span><i class="sw" style="background:var(--gpu)"></i>GPU</span><span><i class="sw" style="background:var(--cpu)"></i>CPU</span><span>arrows: host ↔ GPU copies</span><span>overlays: <b style="color:#28e650">kept / passed</b>, <b style="color:#ff3232">rejected</b>, <b style="color:#28dcff">keypoint</b>, <b style="color:#ff3cdc">shape</b>, <b style="color:#ffdc28">inlier points</b></span></span></div>"#,
        frame.display()
    );
    for (i, st) in steps.iter().enumerate() {
        if i > 0 {
            let _ = write!(s, r#"<div class="arrow"><b>↓</b>{}</div>"#, st.arrow.unwrap_or(""));
        }
        let ms = st.ms.map(|m| format!(r#"<span class="ms">{m:.1} ms</span>"#)).unwrap_or_default();
        let _ = write!(s, r#"<div class="card {side}"><h2>{n}. {title} <span class="tag {side}">{SIDE}</span>{ms}</h2><p class="what">{what}</p>"#, side = st.side, n = i + 1, title = st.title, SIDE = st.side.to_uppercase(), what = st.what);
        if let Some(img) = st.image {
            let _ = write!(s, r#"<img src="{img}" alt="{}">"#, st.title);
        }
        s.push_str(&st.table);
        s.push_str("</div>");
    }
    s.push_str("</main></body></html>");
    fs::write(out.join("index.html"), s)?;
    Ok(())
}

pub fn cmd_trace_frame(lib: &Library, det: &mut Detector, frame_path: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out)?;
    let rgb = image::open(frame_path).with_context(|| format!("reading {}", frame_path.display()))?.to_rgb8();
    let (w, h) = rgb.dimensions();
    let page_w = 1600;
    fit(&rgb, page_w).save(out.join("01_frame.png"))?;

    // As the runner does: one upload, gray on the GPU, gray read back for tracking.
    let ops = det.frame_ops();
    let rgb_gpu = ops.upload_rgb(&rgb);
    let mut enc = ops.encoder();
    let gray_gpu = ops.gray(&mut enc, &rgb_gpu);
    ops.submit(enc);
    let gray = ops.read_gray(&gray_gpu)?;
    fit(&gray_rgb(&gray), page_w).save(out.join("02_gray.png"))?;

    det.timer.reset();
    det.enable_trace();
    let dets = det.detect_frame(Some(&rgb_gpu), &gray_gpu, Some(&rgb))?;
    let tr: KeyframeTrace = det.take_trace().unwrap_or_default();
    let stages: BTreeMap<&'static str, f64> = det.timer.snapshot().into_iter().map(|(k, v)| (k, v.ms)).collect();
    let ms = |k: &str| stages.get(k).copied();

    // Ground truth, when the frame comes from a synth clip.
    let truth: Option<GrayImage> = frame_path.parent().and_then(|d| d.parent()).and_then(|c| image::open(c.join("gt_sil").join(frame_path.file_name()?)).ok()).map(|i| i.to_luma8());
    let labels: Option<FrameLabels> = frame_path.parent().and_then(|d| d.parent()).and_then(|c| fs::read_to_string(c.join("labels.jsonl")).ok()).and_then(|t| {
        let idx: usize = frame_path.file_stem()?.to_str()?.parse().ok()?;
        t.lines().filter_map(|l| serde_json::from_str::<FrameLabels>(l).ok()).find(|f| f.frame == idx)
    });

    // Proposal heatmap + regions.
    let mut prop = dim(&rgb, 0.55);
    if let Some(hm) = &tr.proposal {
        for gy in 0..hm.grid_h {
            for gx in 0..hm.grid_w {
                let p = hm.probs[(gy * hm.grid_w + gx) as usize];
                if p < 0.1 {
                    continue;
                }
                let (x0, y0) = ((gx as f64 * hm.cell_px) as u32, (gy as f64 * hm.cell_px) as u32);
                for y in y0..((y0 as f64 + hm.cell_px) as u32).min(h) {
                    for x in x0..((x0 as f64 + hm.cell_px) as u32).min(w) {
                        let q = prop.get_pixel_mut(x, y);
                        q[0] = (q[0] as f32 * (1.0 - p) + 255.0 * p) as u8;
                    }
                }
            }
        }
    }
    for &(x0, y0, rw, rh) in &tr.rects {
        rect(&mut prop, x0 as f64, y0 as f64, (x0 + rw) as f64, (y0 + rh) as f64, GREEN, 5);
    }
    fit(&prop, page_w).save(out.join("03_proposal.png"))?;

    // Keypoint regions as the extractor saw them, with ORB keypoints.
    let crops: Vec<RgbImage> = tr
        .regions
        .iter()
        .map(|r| {
            let mut c = gray_rgb(&r.img);
            for &(x, y, s) in &r.keypoints {
                circle(&mut c, x as f64, y as f64, (s as f64 / 4.0).max(2.0), GREEN, 1);
            }
            fit(&c, 520)
        })
        .collect();
    if !crops.is_empty() {
        montage(&crops, page_w).save(out.join("04_regions.png"))?;
    }
    let kp_total: usize = tr.regions.iter().map(|r| r.keypoints.len()).sum();

    // Keypoint detections.
    let mut kp_img = dim(&rgb, 0.6);
    draw_dets(&mut kp_img, det, &tr.keypoint_dets);
    fit(&kp_img, page_w).save(out.join("05_keypoint_dets.png"))?;

    // Shape candidates: green = passed verification, red = rejected.
    let mut sh_img = dim(&rgb, 0.6);
    for c in tr.candidates.iter().rev() {
        circle(&mut sh_img, c.frame_xy.0, c.frame_xy.1, (c.side / 2.0).max(6.0), if c.passed { GREEN } else { RED }, if c.passed { 5 } else { 2 });
    }
    draw_dets(&mut sh_img, det, &tr.shape_dets);
    fit(&sh_img, page_w).save(out.join("06_shape_candidates.png"))?;
    let lv_tiles: Vec<RgbImage> = tr.shape_levels.iter().take(8).map(|(_, g, ..)| fit(&gray_rgb(g), 380)).collect();
    if !lv_tiles.is_empty() {
        montage(&lv_tiles, page_w).save(out.join("07_shape_levels.png"))?;
    }

    // Merged detections (normalised scores, NMS) + truth outline.
    let mut merged = dim(&rgb, 0.6);
    if let Some(t) = &truth {
        for (x, y, p) in t.enumerate_pixels() {
            if p[0] > 0 {
                let q = merged.get_pixel_mut(x, y);
                q[1] = q[1].saturating_add(70);
            }
        }
    }
    draw_dets(&mut merged, det, &dets);
    fit(&merged, page_w).save(out.join("08_merged.png"))?;

    // Masks: geometry (CPU), occlusion evidence (CPU), region + fill (GPU).
    let rcfg = RegionConfig::default();
    let seg = HysteresisSegmenter::default();
    let masker = GpuMasker::new(det.frame_ops().ctx().clone(), rcfg.feather_px as f32);
    let mut jobs = Vec::new();
    let mut occ_tiles = Vec::new();
    let mut occ_rows = Vec::new();
    for (k, d) in dets.iter().enumerate() {
        let e = &lib.entries[d.variant];
        let hulls = template_hulls(&e.template.silhouette, &HullConfig::default(), e.template.hull_override.as_ref());
        let Some(geom) = region_geometry(&hulls, &d.geometry, w, h, &rcfg) else { continue };
        let core = geom.core();
        let mut exclude = None;
        let mut note = "no evidence (template off-frame)".to_string();
        if let Some(layer) = render_warped(&TemplatePyramid::new(&e.template.rgba), &d.geometry, w, h, 3.0) {
            let ev = compute_evidence(&rgb, &geom, &core, &layer);
            let tile = RgbImage::from_fn(ev.w, ev.h, |x, y| {
                let m = ev.mismatch[(y * ev.w + x) as usize];
                if m.is_nan() {
                    Rgb([30, 30, 30])
                } else {
                    Rgb([(255.0 * m) as u8, (255.0 * (1.0 - m)) as u8, 60])
                }
            });
            occ_tiles.push(fit(&tile, 360));
            let seeds: Vec<(i64, i64)> = d.inliers.iter().map(|(_, f)| (f.x as i64, f.y as i64)).collect();
            let mut st = IndentState::default();
            note = match seg.segment(&ev, &seeds) {
                Some(o) => {
                    exclude = indent_exclusion(&geom, &core, &o, &mut st, &IndentConfig::still_image());
                    format!("occluder candidate (confidence {:.2}) -> {}", o.confidence, if exclude.is_some() { "indented" } else { "kept covered" })
                }
                None => "no occluder".to_string(),
            };
        }
        occ_rows.push(vec![k.to_string(), d.id.to_string(), note]);
        jobs.push(geom.job(exclude.as_ref(), Some(FillMode::default().gpu()), k as u32 + 1));
    }
    if !occ_tiles.is_empty() {
        montage(&occ_tiles, page_w).save(out.join("09_occlusion.png"))?;
    }
    let (mask, filled) = masker.render(&rgb_gpu, &jobs, true)?;
    fit(&gray_rgb(&mask), page_w).save(out.join("10_mask.png"))?;
    if let Some(f) = &filled {
        fit(f, page_w).save(out.join("11_filled.png"))?;
    }

    // The page.
    let f1 = |v: f64| format!("{v:.2}");
    let truth_rows: Vec<Vec<String>> = labels.as_ref().map(|l| l.instances.iter().map(|i| vec![format!("{}/{}", i.brand, i.variant), format!("{:.0} px", i.size_px), format!("{:?}", i.surface), format!("{:.0}%", 100.0 * i.occluded_frac)]).collect()).unwrap_or_default();
    let det_rows = |ds: &[Detection]| -> Vec<Vec<String>> { ds.iter().map(|d| vec![d.id.to_string(), format!("{:?}", d.source), f1(d.score), format!("{:.2} / {:.2}", d.evidence[0], d.evidence[1]), d.geometry.kind_name().to_string()]).collect() };
    let det_head = ["logo", "branch", "score", "evidence", "model"];
    let steps = vec![
        Step { title: "Decoded frame", side: "cpu", what: format!("{w}x{h} RGB from the video decoder. Truth for this synth frame below (logo, size, surface, occluded)."), image: Some("01_frame.png"), table: html_table(&["true logo", "size", "surface", "occluded"], &truth_rows), ms: None, arrow: None },
        Step { title: "Gray", side: "gpu", what: "The frame is uploaded once; grayscale is computed on the GPU. The gray copy comes back only because tracking (CPU) needs it every frame.".into(), image: Some("02_gray.png"), table: String::new(), ms: None, arrow: Some("upload RGB (the frame's only upload)") },
        Step { title: "Proposal gate", side: "gpu", what: format!("The frame is box-downscaled 8x into the conv net's input on the GPU; the net scores each 64x64 px cell as 'might be branding' (red tint = probability). Only the 40x23 scores come back; on the CPU, cells >= 0.5 are grown by one cell and grouped into the green regions: {} regions covering {:.0}% of the frame. Everything below runs only inside them.", tr.rects.len(), 100.0 * tr.rects.iter().map(|r| (r.2 * r.3) as f64).sum::<f64>() / (w * h) as f64), image: Some("03_proposal.png"), table: String::new(), ms: ms("detect.proposal"), arrow: Some("GPU only: downscale + 7 conv layers; read back 40x23 logits") },
        Step { title: "Keypoint branch: region crops + ORB", side: "cpu", what: format!("Each region is cropped (big ones at half resolution) and contrast-equalised (CLAHE) on the GPU, then read back. ORB finds corner-like keypoints (green circles, size = patch scale) and describes each 31 px patch as a 256-bit code: {kp_total} keypoints in {} crops.", tr.regions.len()), image: (!crops.is_empty()).then_some("04_regions.png"), table: String::new(), ms: ms("detect.extract").map(|e| e + ms("detect.prep").unwrap_or(0.0)), arrow: Some("GPU: crop + downscale + CLAHE per region; read back the crops") },
        Step { title: "Keypoint branch: k-NN votes", side: "gpu", what: "All descriptors go up in one batch; the GPU compares each against the 6.4M library descriptors and returns its 12 nearest. Back on the CPU each keypoint votes for every logo among its neighbours within 1.25x of its best distance. Most-voted logos:".into(), image: None, table: html_table(&["logo (variant group)", "votes"], &tr.votes.iter().take(12).map(|(v, n)| vec![v.clone(), n.to_string()]).collect::<Vec<_>>()), ms: ms("detect.match"), arrow: Some("upload descriptors; read back 12 neighbours each") },
        Step { title: "Keypoint branch: Hough clusters + geometric fit", side: "cpu", what: format!("Per logo, votes that agree on the logo's position, scale and rotation are clustered; clusters with >= 10 votes get a RANSAC fit (homography, cylinder or thin-plate spline). Accepted fits are keypoint detections (cyan outline, yellow = inlier points): {} of {} clusters.", tr.clusters.iter().filter(|c| c.fit.is_some()).count(), tr.clusters.len()), image: Some("05_keypoint_dets.png"), table: html_table(&["logo", "cluster size", "fit"], &tr.clusters.iter().take(14).map(|c| vec![c.variant.clone(), c.size.to_string(), c.fit.as_ref().map(|(k, n, cov)| format!("{k}, {n} inliers, {:.0}% coverage", 100.0 * cov)).unwrap_or_else(|| "rejected".into())]).collect::<Vec<_>>()), ms: ms("detect.cluster_fit"), arrow: None },
        Step { title: "Shape branch: pyramid + edge matching", side: "gpu", what: format!("For low-texture logos. Each region is downscaled, equalised and turned into a pyramid (1.19x per level); per level, edge orientations are spread 8 px and every 64 px edge template (19 rotations per logo) is scored at every 8th pixel. All on the GPU; only the {} hits above 0.65 come back. On the CPU the best 100 (max 3 per spot) are kept and verified densely against the full template on the level they were found; green = passed (>= 0.7), red = rejected.", tr.shape_hits), image: Some("06_shape_candidates.png"), table: html_table(&["logo", "rot", "edge score", "verify", "level"], &tr.candidates.iter().take(14).map(|c| vec![c.variant.clone(), format!("{:.0}°", c.rot_deg), format!("{:.2}", c.score), format!("{:.2}", c.verify), c.level.to_string()]).collect::<Vec<_>>()), ms: ms("detect.shape"), arrow: Some("GPU only: pyramid, orientation maps, matching; read back hits") },
        Step { title: "Shape branch: levels read back for verification", side: "cpu", what: format!("Only pyramid levels holding candidates come back ({} of them), for the CPU verification above. Shown: the first few.", tr.shape_levels.len()), image: (!tr.shape_levels.is_empty()).then_some("07_shape_levels.png"), table: String::new(), ms: ms("detect.shape.verify"), arrow: Some("read back candidate levels") },
        Step { title: "Merge: score normalisation + NMS", side: "cpu", what: "Both branches' detections in one list; with a score calibration loaded, each score becomes the probability of being correct; overlapping same-brand detections keep the best. This is what tracking receives (cyan = keypoint, magenta = shape; green tint = true logo pixels).".into(), image: Some("08_merged.png"), table: html_table(&det_head, &det_rows(&dets)), ms: None, arrow: None },
        Step { title: "Occlusion evidence", side: "cpu", what: "Per detection: the template is rendered through the detection's geometry and compared with the frame (colour after a gain/bias fit, and edge direction); green = matches the logo, red = mismatch (possible occluder), grey = outside the hull. A large confident occluder is cut out of the mask (indent).".into(), image: (!occ_tiles.is_empty()).then_some("09_occlusion.png"), table: html_table(&["#", "logo", "decision"], &occ_rows), ms: None, arrow: None },
        Step { title: "Mask", side: "gpu", what: "Region per detection from its hull polygons (margin, minimum size, indent cut-out, 1.5 px feather), max-composited into the frame mask on the GPU frame.".into(), image: Some("10_mask.png"), table: String::new(), ms: None, arrow: Some("upload polygons (+ cut-out masks)") },
        Step { title: "Fill", side: "gpu", what: "Masked pixels replaced on the GPU by a heavy blur of the surroundings plus noise; mask and filled frame are downloaded once.".into(), image: filled.as_ref().map(|_| "11_filled.png"), table: String::new(), ms: None, arrow: None },
    ];
    write_html(out, frame_path, &steps)?;
    let doc = json!({
        "frame": frame_path.display().to_string(),
        "stages_ms": stages,
        "regions": tr.rects,
        "keypoints": kp_total,
        "votes": tr.votes,
        "clusters": tr.clusters.iter().map(|c| json!({ "logo": c.variant, "size": c.size, "fit": c.fit })).collect::<Vec<_>>(),
        "keypoint_detections": tr.keypoint_dets.iter().map(det_json).collect::<Vec<_>>(),
        "shape_hits": tr.shape_hits,
        "shape_candidates": tr.candidates.iter().map(|c| json!({ "logo": c.variant, "level": c.level, "rot": c.rot_deg, "score": c.score, "verify": c.verify, "passed": c.passed, "frame_xy": [c.frame_xy.0, c.frame_xy.1] })).collect::<Vec<_>>(),
        "shape_detections": tr.shape_dets.iter().map(det_json).collect::<Vec<_>>(),
        "merged": dets.iter().map(det_json).collect::<Vec<_>>(),
    });
    fs::write(out.join("trace.json"), serde_json::to_vec_pretty(&doc)?)?;
    println!("trace -> {}/index.html", out.display());
    Ok(())
}

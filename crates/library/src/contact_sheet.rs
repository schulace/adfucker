//! HTML contact sheet of every brand and variant for human review.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anyhow::Result;
use image::{GrayImage, RgbaImage};

use brandmask_core::raster::resize_rgba;

use crate::Library;

fn thumb_size(w: u32, h: u32, max: u32) -> (u32, u32) {
    let s = max as f64 / w.max(h) as f64;
    (((w as f64 * s).round() as u32).max(1), ((h as f64 * s).round() as u32).max(1))
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

pub fn write_contact_sheet(lib: &Library, out_root: &Path) -> Result<()> {
    let thumbs = out_root.join("thumbs");
    fs::create_dir_all(&thumbs)?;
    let mut html = String::new();
    html.push_str("<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>Logo library</title><style>\n");
    html.push_str(":root{--bg:#fafafa;--fg:#222;--card:#fff;--line:#ddd;--muted:#666}@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#eee;--card:#222;--line:#333;--muted:#999}}\n");
    html.push_str("body{font:14px system-ui,sans-serif;background:var(--bg);color:var(--fg);margin:16px}h2{margin:24px 0 8px}.grid{display:flex;flex-wrap:wrap;gap:12px}.card{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px;width:340px}.imgs{display:flex;gap:6px}.imgs img{width:160px;height:160px;object-fit:contain;background:repeating-conic-gradient(#ccc 0 25%,#fff 0 50%) 0 0/16px 16px}.meta{color:var(--muted);font-size:12px;margin-top:6px;word-break:break-all}.shape{color:#c60}.kp{color:#080}\n");
    html.push_str("</style></head><body><h1>Logo library</h1>\n");
    let _ = writeln!(html, "<p>{} variants. Left: template over checkerboard; right: silhouette mask. <span class=kp>keypoint</span> / <span class=shape>shape</span> = matcher route.</p>", lib.entries.len());
    let mut current = String::new();
    for e in &lib.entries {
        let brand = e.template.id.brand.as_str().to_string();
        if brand != current {
            if !current.is_empty() {
                html.push_str("</div>\n");
            }
            let _ = writeln!(html, "<h2>{}</h2><div class=grid>", esc(&brand));
            current = brand.clone();
        }
        let stem = format!("{}__{}", brand, e.template.id.variant);
        let (tw, th) = thumb_size(e.template.rgba.width(), e.template.rgba.height(), 160);
        let t: RgbaImage = resize_rgba(&e.template.rgba, tw, th);
        t.save(thumbs.join(format!("{stem}.png")))?;
        let m: GrayImage = image::imageops::resize(&e.template.silhouette, tw, th, image::imageops::FilterType::Triangle);
        m.save(thumbs.join(format!("{stem}_mask.png")))?;
        let route = format!("{:?}", e.info.texture.route).to_lowercase();
        let _ = writeln!(
            html,
            "<div class=card><b>{}</b> <small>({:?})</small><div class=imgs><img src=\"thumbs/{s}.png\" alt=\"\"><img src=\"thumbs/{s}_mask.png\" alt=\"\"></div><div class=meta><span class={}>{}</span> · corners {} · views {} · kps {} · edge tpls {}<br>{} · {}</div></div>",
            esc(&e.template.id.variant),
            e.info.kind,
            if route == "shape" { "shape" } else { "kp" },
            route,
            e.info.texture.corners,
            e.info.views,
            e.info.keypoints,
            e.info.edge_templates,
            esc(e.meta.licence.as_deref().unwrap_or("licence: ?")),
            e.meta.source_url.as_deref().map(|u| format!("<a href=\"{}\">source</a>", esc(u))).unwrap_or_else(|| "source: ?".into()),
            s = esc(&stem),
        );
    }
    if !current.is_empty() {
        html.push_str("</div>\n");
    }
    html.push_str("</body></html>\n");
    fs::write(out_root.join("contact_sheet.html"), html)?;
    Ok(())
}

//! Procedural stand-in logos (generic shapes and glyph-like strokes, no real marks) so the
//! synth -> run -> eval loop can be exercised before the real library is fetched. Also
//! used for distractors (logos that are *not* in the library).

use std::f64::consts::TAU;
use std::fs;
use std::path::Path;

use anyhow::Result;
use image::{GrayImage, Luma, Rgba, RgbaImage};

use brandmask_core::geom::{pt, Pt};
use brandmask_core::raster::fill_polygon;
use brandmask_core::rng::Rng;

fn colour(rng: &mut Rng) -> [u8; 3] {
    let palette = [[200, 16, 46], [0, 82, 147], [255, 199, 44], [0, 132, 61], [30, 30, 30], [240, 90, 30], [120, 40, 140], [0, 160, 200]];
    *rng.choose(&palette).unwrap()
}

fn paint(img: &mut RgbaImage, poly: &[Pt], col: [u8; 3]) {
    let mut m = GrayImage::new(img.width(), img.height());
    fill_polygon(&mut m, poly, (0.0, 0.0), 255);
    for (x, y, p) in m.enumerate_pixels() {
        if p[0] > 0 {
            img.put_pixel(x, y, Rgba([col[0], col[1], col[2], 255]));
        }
    }
}

fn circle(c: Pt, r: f64, n: usize) -> Vec<Pt> {
    (0..n).map(|i| {
        let a = TAU * i as f64 / n as f64;
        pt(c.x + r * a.cos(), c.y + r * a.sin())
    }).collect()
}

fn glyph(rng: &mut Rng, x: f64, y: f64, w: f64, h: f64) -> Vec<Vec<Pt>> {
    match rng.below(5) {
        0 => vec![vec![pt(x, y), pt(x + w, y), pt(x + w, y + h), pt(x, y + h)]],
        1 => vec![vec![pt(x, y + h), pt(x + w / 2.0, y), pt(x + w, y + h)]],
        2 => vec![circle(pt(x + w / 2.0, y + h / 2.0), w.min(h) / 2.0, 24)],
        3 => {
            let s = w * 0.3;
            vec![vec![pt(x, y), pt(x + s, y), pt(x + s, y + h), pt(x, y + h)], vec![pt(x, y + h - s), pt(x + w, y + h - s), pt(x + w, y + h), pt(x, y + h)]]
        }
        _ => {
            let s = w * 0.3;
            vec![vec![pt(x, y), pt(x + w, y), pt(x + w, y + s), pt(x, y + s)], vec![pt(x + w / 2.0 - s / 2.0, y), pt(x + w / 2.0 + s / 2.0, y), pt(x + w / 2.0 + s / 2.0, y + h), pt(x + w / 2.0 - s / 2.0, y + h)]]
        }
    }
}

/// One procedural logo: optional roundel icon + a row of glyphs, some with internal texture.
pub fn procedural_logo(seed: u64) -> RgbaImage {
    let mut rng = Rng::new(seed);
    let (w, h) = (480u32, 200u32);
    let mut img = RgbaImage::new(w, h);
    let c1 = colour(&mut rng);
    let c2 = colour(&mut rng);
    let mut x = 20.0;
    if rng.chance(0.7) {
        let c = pt(100.0, 100.0);
        paint(&mut img, &circle(c, 80.0, 64), c1);
        paint(&mut img, &circle(c, 55.0, 64), c2);
        let star: Vec<Pt> = (0..10).map(|i| {
            let r = if i % 2 == 0 { 45.0 } else { 18.0 };
            let a = TAU * i as f64 / 10.0 + rng.range(0.0, 0.6);
            pt(c.x + r * a.cos(), c.y + r * a.sin())
        }).collect();
        paint(&mut img, &star, c1);
        x = 200.0 + if rng.chance(0.5) { 0.0 } else { 60.0 };
    }
    let gh = rng.range(60.0, 110.0);
    let y = 100.0 - gh / 2.0;
    let n = 3 + rng.below(4);
    for _ in 0..n {
        let gw = gh * rng.range(0.4, 0.8);
        if x + gw > w as f64 - 10.0 {
            break;
        }
        for p in glyph(&mut rng, x, y, gw, gh) {
            paint(&mut img, &p, c1);
        }
        x += gw + gh * rng.range(0.1, 0.25);
    }
    if rng.chance(0.6) {
        // Texture: stripes inside the glyphs give the keypoint matcher something to hold.
        let period = rng.range(6.0, 14.0);
        for (px, py, p) in img.enumerate_pixels_mut() {
            if p[3] > 0 && (((px as f64 + py as f64 * 0.5) / period) as i64) % 2 == 0 {
                *p = Rgba([c2[0], c2[1], c2[2], 255]);
            }
        }
    }
    img
}

/// Write `n` procedural logos as a source tree for `build-library`:
/// `<root>/testlogo-XX/primary/{ref.png, meta.toml}`.
pub fn write_procedural_sources(root: &Path, n: usize, seed: u64) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for i in 0..n {
        let name = format!("testlogo-{i:02}");
        let dir = root.join(&name).join("primary");
        fs::create_dir_all(&dir)?;
        procedural_logo(seed.wrapping_mul(1000).wrapping_add(i as u64)).save(dir.join("ref.png"))?;
        fs::write(dir.join("meta.toml"), format!("display_name = \"Procedural test logo {i}\"\nlicence = \"generated (brandmask synth-logos)\"\nkind = \"primary\"\n"))?;
        names.push(name);
    }
    Ok(names)
}

/// Silhouette of an RGBA image (alpha >= 8).
pub fn alpha_mask(img: &RgbaImage) -> GrayImage {
    GrayImage::from_fn(img.width(), img.height(), |x, y| Luma([if img.get_pixel(x, y)[3] >= 8 { 255 } else { 0 }]))
}

//! Text branch (prototype): reads wordmark logos as text.
//!
//! 1. A text-region map net (`ml/train_text.py --what det`, run by [`GpuTextNet`]) scores
//!    every 4x4 px cell of its input as text and regresses the local text height and
//!    baseline angle. It was trained on frames downscaled 2x; running it also at 1x
//!    ([`TextConfig::scales`]) finds text half as tall.
//! 2. Connected groups of text cells, with collinear pieces merged ([`TextMap::regions`]),
//!    become text lines: an oriented rectangle along the mean predicted baseline angle, sized
//!    from the cells and the predicted height ([`crop_quad`], mirrored by `crop_quad` in
//!    ml/text_data.py).
//! 3. Each line is cut out of the GPU frame as a rectified 32 px tall gray crop
//!    ([`GpuTextCropper`]), optionally at a few crop heights ([`TextConfig::height_variants`]),
//!    and read by a fully convolutional CTC recogniser (`--what rec`): per 4 px column
//!    logits over blank + `charset`, greedy-decoded here ([`ctc_greedy`]).
//! 4. The reading is matched to the wordmark lexicon (`ml/text_lexicon.py`): CTC likelihood
//!    of each token ([`Lexicon::best_ctc_match`]), else edit distance on the greedy string
//!    ([`Lexicon::best_match`]).
//!
//! The result is a list of [`TextCandidate`]s (frame quad, string, brand);
//! [`TextCandidate::template_homography`] places a matched library variant from its text
//! line box. Integration into the detector is left to the caller.

use std::collections::{BTreeMap, HashSet};
use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use brandmask_core::geom::{pt, BBox, Pt};
use brandmask_core::warp::Homography;
use brandmask_gpu::text::{CropSpec, GpuTextCropper, GpuTextNet, TextConv};
use brandmask_gpu::{GpuContext, GpuFrameOps, GpuRgb};

#[derive(Deserialize)]
struct LayerFile {
    cin: u32,
    cout: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    dh: u32,
    dw: u32,
    ph: u32,
    pw: u32,
    relu: bool,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

#[derive(Deserialize)]
struct NetFile {
    kind: String,
    input_scale: f32,
    input_shift: f32,
    layers: Vec<LayerFile>,
    selftest_shape: Vec<u32>,
    selftest_out: Vec<f32>,
    // det
    #[serde(default)]
    factor: u32,
    #[serde(default)]
    stride: u32,
    // rec
    #[serde(default)]
    charset: String,
    #[serde(default)]
    height: u32,
    #[serde(default)]
    max_width: u32,
}

#[derive(Deserialize)]
struct LexiconFile {
    kind: String,
    lexicon: BTreeMap<String, Vec<String>>,
    wordmarks: Vec<(String, String)>,
    /// "brand/variant base" -> text lines (token, box as fractions of the logo image).
    #[serde(default)]
    lines: BTreeMap<String, Vec<(String, [f64; 4])>>,
}

/// The selftest input of `ml/train_text.py`: value = (i * 2654435761 mod 2^32) >> 13 & 255.
fn selftest_input(n: usize) -> Vec<f32> {
    (0..n as u64).map(|i| (((i.wrapping_mul(2654435761)) & 0xFFFF_FFFF) >> 13 & 255) as f32).collect()
}

fn load_net(path: &Path, kind: &str, gpu: &Arc<GpuContext>) -> Result<(NetFile, GpuTextNet)> {
    let mut f: NetFile = serde_json::from_slice(&fs::read(path).with_context(|| format!("reading {}", path.display()))?).with_context(|| format!("parsing {}", path.display()))?;
    if f.kind != kind {
        bail!("{} is not a {kind} model (kind '{}')", path.display(), f.kind);
    }
    let layers: Vec<TextConv> = f
        .layers
        .drain(..)
        .map(|l| TextConv { cin: l.cin, cout: l.cout, kh: l.kh, kw: l.kw, sh: l.sh, sw: l.sw, dh: l.dh, dw: l.dw, ph: l.ph, pw: l.pw, relu: l.relu, weight: l.weight, bias: l.bias })
        .collect();
    let net = GpuTextNet::new(gpu.clone(), &layers)?;
    let [n, c, h, w] = f.selftest_shape[..] else { bail!("{}: selftest_shape must be [n, c, h, w]", path.display()) };
    if c != net.input_channels() {
        bail!("{}: selftest has {c} channels, net takes {}", path.display(), net.input_channels());
    }
    let x: Vec<f32> = selftest_input((n * c * h * w) as usize).iter().map(|v| v * f.input_scale + f.input_shift).collect();
    let (got, _, _) = net.run(&x, n, w, h)?;
    let worst = got.iter().zip(&f.selftest_out).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0f32, f32::max);
    if got.len() != f.selftest_out.len() || worst > 2e-3 {
        bail!("{}: GPU output differs from PyTorch's selftest (relative error {worst:.2e}, {} vs {} values)", path.display(), got.len(), f.selftest_out.len());
    }
    Ok((f, net))
}

// ----------------------------------------------------------------------------- lexicon

/// Variant name without its colour suffix (`primary-white` -> `primary`).
pub fn variant_base(variant: &str) -> &str {
    for s in ["-white", "-mono", "-inverted", "-black"] {
        if let Some(b) = variant.strip_suffix(s) {
            return b;
        }
    }
    variant
}

/// Levenshtein distance over chars.
pub fn levenshtein(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for j in 0..b.len() {
            let cur = row[j + 1];
            row[j + 1] = (prev + (ca != b[j]) as usize).min(row[j] + 1).min(cur + 1);
            prev = cur;
        }
    }
    row[b.len()]
}

/// Smallest edit distance between `token` and any substring of `text` (free leading and
/// trailing text: icons or neighbouring words read as extra characters).
pub fn infix_distance(token: &str, text: &str) -> usize {
    let t: Vec<char> = text.chars().collect();
    // rows over token chars, columns over text positions; row 0 is all zeros (free prefix)
    let mut row = vec![0usize; t.len() + 1];
    for (i, ck) in token.chars().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for j in 0..t.len() {
            let cur = row[j + 1];
            row[j + 1] = (prev + (ck != t[j]) as usize).min(row[j] + 1).min(cur + 1);
            prev = cur;
        }
    }
    row.into_iter().min().unwrap_or(0)
}

/// Edits tolerated for a token of `len` chars: none up to 3, one up to 7, else two.
pub fn allowed_edits(len: usize) -> usize {
    match len {
        0..=3 => 0,
        4..=7 => 1,
        _ => 2,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BrandMatch {
    /// The lexicon token that matched.
    pub token: String,
    /// Brands showing that token (several when brands share artwork, e.g. comcast / xfinity).
    pub brands: Vec<String>,
    /// Edit cost (an infix match costs its edits + 0.5).
    pub cost: f64,
    /// 1 - cost / token length.
    pub similarity: f64,
}

pub struct Lexicon {
    /// token -> brands, sorted by token.
    tokens: Vec<(String, Vec<String>)>,
    wordmarks: HashSet<(String, String)>,
    /// "brand/variant base" -> text lines (token, [x0, y0, x1, y1] fractions of the logo).
    lines: BTreeMap<String, Vec<(String, [f64; 4])>>,
}

/// Lower case, only chars of `charset` (the recogniser's alphabet).
pub fn normalise(s: &str, charset: &str) -> String {
    s.chars().flat_map(|c| c.to_lowercase()).filter(|c| charset.contains(*c)).collect()
}

pub const DEFAULT_CHARSET: &str = "abcdefghijklmnopqrstuvwxyz0123456789&";

impl Lexicon {
    pub fn new(brands: &BTreeMap<String, Vec<String>>, wordmarks: &[(String, String)]) -> Lexicon {
        let mut by_token: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (brand, toks) in brands {
            for t in toks {
                let t = normalise(t, DEFAULT_CHARSET);
                if !t.is_empty() {
                    by_token.entry(t).or_default().push(brand.clone());
                }
            }
        }
        Lexicon { tokens: by_token.into_iter().collect(), wordmarks: wordmarks.iter().cloned().collect(), lines: BTreeMap::new() }
    }

    /// Text lines of a library variant: (token, [x0, y0, x1, y1] as fractions of the logo).
    pub fn lines(&self, brand: &str, variant: &str) -> &[(String, [f64; 4])] {
        self.lines.get(&format!("{brand}/{}", variant_base(variant))).map_or(&[], |v| v.as_slice())
    }

    /// `data/models/text_lexicon.json` (written by `python3 ml/text_lexicon.py`).
    pub fn load(path: &Path) -> Result<Lexicon> {
        let f: LexiconFile = serde_json::from_slice(&fs::read(path).with_context(|| format!("reading {}", path.display()))?).with_context(|| format!("parsing {}", path.display()))?;
        if f.kind != "brandmask-text-lexicon" {
            bail!("{} is not a text lexicon (kind '{}')", path.display(), f.kind);
        }
        let mut lx = Lexicon::new(&f.lexicon, &f.wordmarks);
        lx.lines = f.lines;
        Ok(lx)
    }

    /// Whether this library variant shows text the branch was trained to read.
    pub fn is_wordmark(&self, brand: &str, variant: &str) -> bool {
        self.wordmarks.contains(&(brand.to_string(), variant_base(variant).to_string()))
    }

    pub fn brands(&self) -> HashSet<&str> {
        self.tokens.iter().flat_map(|(_, b)| b.iter().map(|s| s.as_str())).collect()
    }

    /// Closest token within [`allowed_edits`] of the normalised `text` (whole string, or
    /// for tokens of >= 5 chars, a substring of it at +0.5 cost); ties prefer longer tokens.
    pub fn best_match(&self, text: &str) -> Option<BrandMatch> {
        let mut best: Option<BrandMatch> = None;
        for (tok, brands) in &self.tokens {
            let len = tok.chars().count();
            let allowed = allowed_edits(len) as f64;
            let mut cost = levenshtein(text, tok) as f64;
            if len >= 5 {
                cost = cost.min(infix_distance(tok, text) as f64 + 0.5);
            }
            if cost > allowed {
                continue;
            }
            let similarity = 1.0 - cost / len as f64;
            let better = match &best {
                None => true,
                Some(b) => similarity > b.similarity + 1e-9 || ((similarity - b.similarity).abs() <= 1e-9 && len > b.token.chars().count()),
            };
            if better {
                best = Some(BrandMatch { token: tok.clone(), brands: brands.clone(), cost, similarity });
            }
        }
        best
    }
}

// ----------------------------------------------------------------------------- CTC

#[derive(Clone, Debug, PartialEq)]
pub struct Decoded {
    pub text: String,
    /// Per output char: the highest softmax probability over the columns that emitted it.
    pub char_conf: Vec<f32>,
}

impl Decoded {
    /// Mean char confidence (0 for an empty string).
    pub fn confidence(&self) -> f32 {
        if self.char_conf.is_empty() {
            0.0
        } else {
            self.char_conf.iter().sum::<f32>() / self.char_conf.len() as f32
        }
    }
}

/// Greedy CTC decoding: per column the most likely class (0 = blank, k = charset[k - 1]);
/// repeats collapse, blanks separate. `cols[t]` holds the logits of column t.
pub fn ctc_greedy(cols: &[Vec<f32>], charset: &[char]) -> Decoded {
    let mut text = String::new();
    let mut char_conf = Vec::new();
    let mut prev = 0usize;
    for logits in cols {
        let m = logits.iter().cloned().fold(f32::MIN, f32::max);
        let z: f32 = logits.iter().map(|v| (v - m).exp()).sum();
        let (k, p) = logits.iter().enumerate().fold((0, f32::MIN), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
        let prob = (p - m).exp() / z;
        if k != 0 && k <= charset.len() {
            if k != prev {
                text.push(charset[k - 1]);
                char_conf.push(prob);
            } else if let Some(c) = char_conf.last_mut() {
                *c = c.max(prob);
            }
        }
        prev = k;
    }
    Decoded { text, char_conf }
}

/// Per column log-softmax of the logits.
pub fn log_softmax(cols: &[Vec<f32>]) -> Vec<Vec<f32>> {
    cols.iter()
        .map(|l| {
            let m = l.iter().cloned().fold(f32::MIN, f32::max);
            let lz = m + l.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
            l.iter().map(|v| v - lz).collect()
        })
        .collect()
}

fn log_add(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// log P(label | columns) under CTC (forward algorithm over blank-interleaved states);
/// `logp[t][k]` is the log probability of class k (0 = blank) in column t, `label` holds
/// class indices (>= 1). -inf when the label cannot fit.
pub fn ctc_log_likelihood(logp: &[Vec<f32>], label: &[usize]) -> f32 {
    let s_len = 2 * label.len() + 1;
    let class = |s: usize| if s % 2 == 0 { 0 } else { label[s / 2] };
    if logp.is_empty() {
        return if label.is_empty() { 0.0 } else { f32::NEG_INFINITY };
    }
    let mut a = vec![f32::NEG_INFINITY; s_len];
    a[0] = logp[0][0];
    if s_len > 1 {
        a[1] = logp[0][class(1)];
    }
    for col in &logp[1..] {
        let mut next = vec![f32::NEG_INFINITY; s_len];
        for s in 0..s_len {
            let mut v = a[s];
            if s >= 1 {
                v = log_add(v, a[s - 1]);
            }
            if s >= 2 && s % 2 == 1 && class(s) != class(s - 2) {
                v = log_add(v, a[s - 2]);
            }
            next[s] = v + col[class(s)];
        }
        a = next;
    }
    if s_len >= 2 {
        log_add(a[s_len - 1], a[s_len - 2])
    } else {
        a[0]
    }
}

/// Edits between the greedy reading and a token of `len` chars that a CTC lexicon match
/// tolerates: exact up to 3 chars, 1 up to 5, 2 up to 7, else 3.
pub fn ctc_edit_limit(len: usize) -> usize {
    match len {
        0..=3 => 0,
        4..=5 => 1,
        6..=7 => 2,
        _ => 3,
    }
}

impl Lexicon {
    /// Lexicon-constrained reading: the token with the highest CTC likelihood given the
    /// recogniser's columns (`logp` from [`log_softmax`]), accepted when its likelihood per
    /// character is within `margin` nats of the best unconstrained path's (the greedy
    /// reading): similarity = exp(-(gap per char)). Uses the whole distribution, so it reads
    /// brands the greedy string gets slightly wrong. Whole-line tokens only (no infix).
    /// The greedy reading must still resemble the token ([`ctc_edit_limit`] edits, >= 60% of
    /// its length), which keeps junk readings ('', 'p', 'em') of clutter from matching.
    pub fn best_ctc_match(&self, logp: &[Vec<f32>], charset: &[char], margin: f32, greedy: &str) -> Option<BrandMatch> {
        let best_path: f32 = logp.iter().map(|c| c.iter().cloned().fold(f32::MIN, f32::max)).sum();
        let mut best: Option<(f32, &String, &Vec<String>)> = None;
        for (tok, brands) in &self.tokens {
            let label: Option<Vec<usize>> = tok.chars().map(|c| charset.iter().position(|&k| k == c).map(|i| i + 1)).collect();
            let Some(label) = label else { continue };
            if levenshtein(greedy, tok) > ctc_edit_limit(label.len()) || 5 * greedy.chars().count() < 3 * label.len() {
                continue;
            }
            let gap = (best_path - ctc_log_likelihood(logp, &label)).max(0.0) / label.len().max(1) as f32;
            if gap <= margin && best.is_none_or(|b| gap < b.0) {
                best = Some((gap, tok, brands));
            }
        }
        best.map(|(gap, tok, brands)| BrandMatch { token: tok.clone(), brands: brands.clone(), cost: gap as f64, similarity: (-gap as f64).exp() })
    }
}

// ----------------------------------------------------------------------------- regions

/// Output of the text-region net for one frame: per cell (cell_px x cell_px frame px)
/// text probability, text height (frame px) and baseline angle (radians, mod pi).
#[derive(Clone, Debug)]
pub struct TextMap {
    pub grid_w: u32,
    pub grid_h: u32,
    pub cell_px: f64,
    pub prob: Vec<f32>,
    pub height: Vec<f32>,
    /// (cos 2a, sin 2a) of the baseline angle a.
    pub angle2: Vec<[f32; 2]>,
}

/// One text line found in a [`TextMap`].
#[derive(Clone, Debug)]
pub struct TextRegion {
    pub cells: usize,
    /// Mean cell probability.
    pub score: f32,
    /// Baseline angle (radians, (-pi/2, pi/2]) and predicted text height (frame px).
    pub angle: f64,
    pub height: f64,
    /// Frame px per cell of the map it came from, and the extra end padding (heights).
    pub cell_px: f64,
    pub end_pad: f64,
    /// The crop rectangle in frame px: top-left, top-right, bottom-right, bottom-left
    /// (reading direction along top-left -> top-right).
    pub quad: [Pt; 4],
    pub crop: CropSpec,
}

/// Rec crop height (px) and width granularity; fixed by the recogniser's architecture.
pub const REC_HEIGHT: u32 = 32;
pub const REC_STRIDE: u32 = 4;

/// Padding (frame px) at each end of a line's crop beyond its outermost cell centres.
pub fn crop_end_pad(height: f64, cell: f64, end_pad: f64) -> f64 {
    (0.2 + end_pad) * height + cell / 2.0
}

/// The crop rectangle of a text line (mirrors `crop_quad` + `crop_width` in
/// ml/train_text.py): `points` are the line's cell centres, `angle` the baseline angle,
/// `height` the predicted text height, `cell` the cell size (all frame px).
/// `end_pad` (in text heights, 0 in training) extends both ends: the region net's end cells
/// are often below threshold, which would cut the first / last letter.
pub fn crop_quad(points: &[Pt], angle: f64, height: f64, cell: f64, max_width: u32, end_pad: f64) -> ([Pt; 4], CropSpec) {
    let d = [angle.cos(), angle.sin()];
    let n = [-d[1], d[0]];
    let (mut u0, mut u1, mut v0, mut v1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for p in points {
        let u = p.x * d[0] + p.y * d[1];
        let v = p.x * n[0] + p.y * n[1];
        (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
    }
    let pad = crop_end_pad(height, cell, end_pad);
    let (u0, u1) = (u0 - pad, u1 + pad);
    let vc = (v0 + v1) / 2.0;
    let hh = (1.35 * height).max((v1 - v0) + 1.1 * height);
    let o = pt(d[0] * u0 + n[0] * (vc - hh / 2.0), d[1] * u0 + n[1] * (vc - hh / 2.0));
    let len = u1 - u0;
    let w = ((REC_HEIGHT as f64 * len / hh.max(1e-6) / REC_STRIDE as f64).round() as u32 * REC_STRIDE).clamp(REC_STRIDE * 4, max_width);
    let quad = [o, pt(o.x + d[0] * len, o.y + d[1] * len), pt(o.x + d[0] * len + n[0] * hh, o.y + d[1] * len + n[1] * hh), pt(o.x + n[0] * hh, o.y + n[1] * hh)];
    let spec = CropSpec { origin: [o.x as f32, o.y as f32], d: [d[0] as f32, d[1] as f32], n: [n[0] as f32, n[1] as f32], length: len as f32, line_h: hh as f32, width: w };
    (quad, spec)
}

/// `r` with its crop `m` times as tall around the same centre line (width follows).
pub fn with_crop_height(r: &TextRegion, m: f64, max_width: u32) -> TextRegion {
    let mut out = r.clone();
    let c = &mut out.crop;
    let dh = (m as f32 - 1.0) * c.line_h;
    c.origin = [c.origin[0] - c.n[0] * dh / 2.0, c.origin[1] - c.n[1] * dh / 2.0];
    c.line_h += dh;
    c.width = ((REC_HEIGHT as f32 * c.length / c.line_h.max(1e-6) / REC_STRIDE as f32).round() as u32 * REC_STRIDE).clamp(REC_STRIDE * 4, max_width);
    let (o, d, n, len, hh) = (c.origin, c.d, c.n, c.length as f64, c.line_h as f64);
    let at = |u: f64, v: f64| pt(o[0] as f64 + d[0] as f64 * u + n[0] as f64 * v, o[1] as f64 + d[1] as f64 * u + n[1] as f64 * v);
    out.quad = [at(0.0, 0.0), at(len, 0.0), at(len, hh), at(0.0, hh)];
    out
}

/// [`TextMap::same_line`]: max angle difference (radians), height ratio, gap along the line
/// and baseline offset (in text heights).
pub const MERGE_ANGLE: f64 = 0.26;
pub const MERGE_HEIGHT_RATIO: f64 = 1.6;
pub const MERGE_GAP: f64 = 0.8;
pub const MERGE_OFFSET: f64 = 0.35;

impl TextMap {
    fn centre(&self, i: usize) -> Pt {
        let (x, y) = (i % self.grid_w as usize, i / self.grid_w as usize);
        pt((x as f64 + 0.5) * self.cell_px, (y as f64 + 0.5) * self.cell_px)
    }

    /// Probability-weighted mean baseline angle ((-pi/2, pi/2]), median height, mean probability.
    fn line_stats(&self, cells: &[usize]) -> (f64, f64, f64) {
        let (mut c, mut s, mut psum) = (0.0f64, 0.0f64, 0.0f64);
        let mut heights: Vec<f32> = Vec::with_capacity(cells.len());
        for &i in cells {
            let p = self.prob[i] as f64;
            c += p * self.angle2[i][0] as f64;
            s += p * self.angle2[i][1] as f64;
            psum += p;
            heights.push(self.height[i]);
        }
        let mut angle = 0.5 * s.atan2(c);
        if angle <= -PI / 2.0 {
            angle += PI;
        }
        heights.sort_by(|a, b| a.total_cmp(b));
        (angle, heights[heights.len() / 2] as f64, psum / cells.len() as f64)
    }

    /// Whether two cell groups are pieces of one text line: similar angle and height, on the
    /// same baseline, and at most [`MERGE_GAP`] heights apart along it (big letters with wide
    /// spacing break into several groups).
    fn same_line(&self, a: &[usize], b: &[usize]) -> bool {
        let (aa, ha, _) = self.line_stats(a);
        let (ab, hb, _) = self.line_stats(b);
        let mut da = (aa - ab).abs() % PI;
        da = da.min(PI - da);
        if da > MERGE_ANGLE || ha.max(hb) > MERGE_HEIGHT_RATIO * ha.min(hb) {
            return false;
        }
        let h = 0.5 * (ha + hb);
        let ang = if a.len() >= b.len() { aa } else { ab };
        let (d, n) = ([ang.cos(), ang.sin()], [-ang.sin(), ang.cos()]);
        let range = |cells: &[usize]| {
            let (mut u0, mut u1, mut vs) = (f64::MAX, f64::MIN, 0.0);
            for &i in cells {
                let p = self.centre(i);
                let u = p.x * d[0] + p.y * d[1];
                (u0, u1) = (u0.min(u), u1.max(u));
                vs += p.x * n[0] + p.y * n[1];
            }
            (u0, u1, vs / cells.len() as f64)
        };
        let (a0, a1, av) = range(a);
        let (b0, b1, bv) = range(b);
        let gap = (b0 - a1).max(a0 - b1) - self.cell_px;
        gap <= MERGE_GAP * h && (av - bv).abs() <= MERGE_OFFSET * h
    }

    /// 8-connected groups of cells with probability >= `thresh`, pieces of one line merged
    /// ([`TextMap::same_line`]), groups of at least `min_cells` turned into [`TextRegion`]s;
    /// strongest (score x cells) first.
    pub fn regions(&self, thresh: f32, min_cells: usize, max_width: u32, end_pad: f64) -> Vec<TextRegion> {
        let (w, h) = (self.grid_w as i64, self.grid_h as i64);
        let mut seen = vec![false; self.prob.len()];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for start in 0..self.prob.len() {
            if seen[start] || self.prob[start] < thresh {
                continue;
            }
            seen[start] = true;
            let mut stack = vec![start];
            let mut comp = Vec::new();
            while let Some(i) = stack.pop() {
                comp.push(i);
                let (x, y) = (i as i64 % w, i as i64 / w);
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let (xx, yy) = (x + dx, y + dy);
                        if xx < 0 || yy < 0 || xx >= w || yy >= h {
                            continue;
                        }
                        let j = (yy * w + xx) as usize;
                        if !seen[j] && self.prob[j] >= thresh {
                            seen[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
            comps.push(comp);
        }
        // merge pieces of one line until nothing changes (few groups per frame)
        'merge: loop {
            for i in 0..comps.len() {
                for j in i + 1..comps.len() {
                    if self.same_line(&comps[i], &comps[j]) {
                        let b = comps.swap_remove(j);
                        comps[i].extend(b);
                        continue 'merge;
                    }
                }
            }
            break;
        }
        let mut out = Vec::new();
        for comp in comps.into_iter().filter(|c| c.len() >= min_cells) {
            let (angle, height, score) = self.line_stats(&comp);
            let points: Vec<Pt> = comp.iter().map(|&i| self.centre(i)).collect();
            let (quad, crop) = crop_quad(&points, angle, height, self.cell_px, max_width, end_pad);
            out.push(TextRegion { cells: comp.len(), score: score as f32, angle, height, cell_px: self.cell_px, end_pad, quad, crop });
        }
        out.sort_by(|a, b| (b.score as f64 * b.cells as f64).total_cmp(&(a.score as f64 * a.cells as f64)));
        out
    }
}


fn area(b: &BBox) -> f64 {
    (b.x1 - b.x0).max(0.0) * (b.y1 - b.y0).max(0.0)
}

/// Lines from several scales: of two lines whose boxes overlap by more than half of the
/// smaller one, keep the one covering more frame area (score x cells x cell area);
/// strongest first.
pub fn dedup_regions(mut regions: Vec<TextRegion>) -> Vec<TextRegion> {
    let weight = |r: &TextRegion| r.score as f64 * r.cells as f64 * r.cell_px * r.cell_px;
    regions.sort_by(|a, b| weight(b).total_cmp(&weight(a)));
    let mut keep: Vec<(TextRegion, BBox)> = Vec::new();
    for r in regions {
        let Some(b) = BBox::of(&r.quad) else { continue };
        let clash = keep.iter().any(|(_, k)| {
            let i = BBox { x0: b.x0.max(k.x0), y0: b.y0.max(k.y0), x1: b.x1.min(k.x1), y1: b.y1.min(k.y1) };
            area(&i) > 0.5 * area(&b).min(area(k))
        });
        if !clash {
            keep.push((r, b));
        }
    }
    keep.into_iter().map(|(r, _)| r).collect()
}

// ----------------------------------------------------------------------------- model

#[derive(Clone, Debug)]
pub struct TextConfig {
    /// Cells with text probability >= this form text lines.
    pub det_thresh: f32,
    pub min_cells: usize,
    /// Lines read per frame (strongest first).
    pub max_regions: usize,
    /// Readings with mean char confidence below this get no brand.
    pub min_char_conf: f32,
    /// Frame downscale factors the region net runs at (it was trained at `factor`, 2:
    /// adding 1 finds text half as tall at 4x the cost). Overlapping lines from different
    /// scales keep the one covering more area.
    pub scales: Vec<f64>,
    /// > 0: lexicon tokens are scored by CTC likelihood ([`Lexicon::best_ctc_match`]) with
    /// this margin (nats per char), falling back to edit distance on the greedy string.
    pub ctc_margin: f32,
    /// Extra crop padding at each line end, in text heights ([`crop_quad`]).
    pub end_pad: f64,
    /// Crop height multipliers each line is read at (test-time augmentation against the
    /// region net's height error); the best brand match wins. [1.0] reads once.
    pub height_variants: Vec<f64>,
}

impl Default for TextConfig {
    fn default() -> Self {
        TextConfig { det_thresh: 0.5, min_cells: 2, max_regions: 64, min_char_conf: 0.5, scales: vec![2.0, 1.0], ctc_margin: 0.7, end_pad: 0.0, height_variants: vec![0.8, 1.0, 1.25] }
    }
}

#[derive(Clone, Debug)]
pub struct TextCandidate {
    pub region: TextRegion,
    pub bbox: BBox,
    pub reading: Decoded,
    pub brand: Option<BrandMatch>,
    /// region score x char confidence x brand similarity (0 without a brand).
    pub score: f64,
}

impl TextCandidate {
    /// The frame quad of the text itself (the crop quad without its padding): top-left,
    /// top-right, bottom-right, bottom-left, `height` tall around the crop's centre line.
    pub fn text_quad(&self) -> [Pt; 4] {
        let r = &self.region;
        let cell_px = r.cell_px;
        let pad = crop_end_pad(r.height, cell_px, r.end_pad);
        let (d, n) = ([r.crop.d[0] as f64, r.crop.d[1] as f64], [r.crop.n[0] as f64, r.crop.n[1] as f64]);
        let (u0, u1) = (pad, r.crop.length as f64 - pad);
        let vc = r.crop.line_h as f64 / 2.0;
        let (v0, v1) = (vc - r.height / 2.0, vc + r.height / 2.0);
        let o = [r.crop.origin[0] as f64, r.crop.origin[1] as f64];
        let at = |u: f64, v: f64| pt(o[0] + d[0] * u + n[0] * v, o[1] + d[1] * u + n[1] * v);
        [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]
    }

    /// Homography from template px of a `tw` x `th` library variant to the frame, from the
    /// variant's text line `line_box` (fractions of the template, see [`Lexicon::lines`])
    /// and [`TextCandidate::text_quad`]. It places the whole logo (icon included) for
    /// masking; curved/cloth surfaces need a refinement by the matchers.
    pub fn template_homography(&self, line_box: [f64; 4], tw: f64, th: f64) -> Option<Homography> {
        let [x0, y0, x1, y1] = line_box;
        let src = [pt(x0 * tw, y0 * th), pt(x1 * tw, y0 * th), pt(x1 * tw, y1 * th), pt(x0 * tw, y1 * th)];
        Homography::fit_dlt(&src, &self.text_quad())
    }
}

pub struct TextModel {
    det: GpuTextNet,
    rec: GpuTextNet,
    cropper: GpuTextCropper,
    factor: u32,
    det_stride: u32,
    det_scale: f32,
    det_shift: f32,
    rec_scale: f32,
    rec_shift: f32,
    rec_max_w: u32,
    charset: Vec<char>,
    pub lexicon: Lexicon,
    pub cfg: TextConfig,
}

impl TextModel {
    /// Loads both nets (checking the GPU against PyTorch's selftest outputs) and the lexicon.
    pub fn load(det: &Path, rec: &Path, lexicon: &Path, gpu: Arc<GpuContext>) -> Result<TextModel> {
        let (df, det_net) = load_net(det, "brandmask-text-det", &gpu)?;
        let (rf, rec_net) = load_net(rec, "brandmask-text-rec", &gpu)?;
        if df.factor == 0 || df.stride == 0 {
            bail!("{}: missing factor / stride", det.display());
        }
        if rf.height != REC_HEIGHT || rf.charset.is_empty() || rf.max_width == 0 {
            bail!("{}: rec height {} (expected {REC_HEIGHT}), charset '{}', max width {}", rec.display(), rf.height, rf.charset, rf.max_width);
        }
        let (c, _, oh) = det_net.output_dims(64, 64);
        if c != 4 || oh != 64 / df.stride {
            bail!("{}: det net outputs {c} channels at stride {}", det.display(), 64 / oh.max(1));
        }
        let (c, _, oh) = rec_net.output_dims(64, REC_HEIGHT);
        if c as usize != rf.charset.chars().count() + 1 || oh != 1 {
            bail!("{}: rec net outputs {c} classes x height {oh} for charset of {}", rec.display(), rf.charset.chars().count());
        }
        Ok(TextModel {
            cropper: GpuTextCropper::new(gpu),
            det: det_net,
            rec: rec_net,
            factor: df.factor,
            det_stride: df.stride,
            det_scale: df.input_scale,
            det_shift: df.input_shift,
            rec_scale: rf.input_scale,
            rec_shift: rf.input_shift,
            rec_max_w: rf.max_width,
            charset: rf.charset.chars().collect(),
            lexicon: Lexicon::load(lexicon)?,
            cfg: TextConfig::default(),
        })
    }

    /// Runs the text-region net on the GPU-resident frame downscaled by `scale` (the
    /// training factor, 2, by default; see [`TextConfig::scales`]).
    pub fn text_map(&self, ops: &GpuFrameOps, frame: &GpuRgb, scale: f64) -> Result<TextMap> {
        let iw = ((frame.w as f64 / scale).round() as u32).max(self.det_stride);
        let ih = ((frame.h as f64 / scale).round() as u32).max(self.det_stride);
        let mut enc = ops.encoder();
        let x = ops.rgb_chw(&mut enc, frame, iw, ih, self.det_scale, self.det_shift);
        ops.submit(enc);
        let (out, gw, gh) = self.det.run_buffer(&x, 1, iw, ih)?;
        let plane = (gw * gh) as usize;
        // one cell = det_stride input px = det_stride * frame.w / iw frame px
        let cell_px = self.det_stride as f64 * frame.w as f64 / iw as f64;
        let to_frame = frame.w as f64 / iw as f64 / self.factor as f64;
        let prob = out[..plane].iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
        let height = out[plane..2 * plane].iter().map(|v| (v.exp2() as f64 * to_frame) as f32).collect();
        let angle2 = (0..plane).map(|i| [out[2 * plane + i], out[3 * plane + i]]).collect();
        Ok(TextMap { grid_w: gw, grid_h: gh, cell_px, prob, height, angle2 })
    }

    fn edit_match(&self, reading: &Decoded) -> Option<BrandMatch> {
        if reading.confidence() >= self.cfg.min_char_conf {
            self.lexicon.best_match(&reading.text)
        } else {
            None
        }
    }

    /// Reads the given lines from the frame and matches them to the lexicon.
    pub fn recognise(&self, ops: &GpuFrameOps, frame: &GpuRgb, regions: Vec<TextRegion>) -> Result<Vec<TextCandidate>> {
        let classes = self.charset.len() + 1;
        let mut out = Vec::with_capacity(regions.len());
        let mut rest = regions;
        while !rest.is_empty() {
            let max_w = rest.iter().map(|r| r.crop.width).max().unwrap_or(REC_STRIDE);
            let take = (self.rec.max_batch(max_w, REC_HEIGHT) as usize).min(rest.len());
            let chunk: Vec<TextRegion> = rest.drain(..take).collect();
            let specs: Vec<CropSpec> = chunk.iter().map(|r| r.crop).collect();
            let mut enc = ops.encoder();
            let (x, max_w) = self.cropper.crops(&mut enc, frame, &specs, REC_HEIGHT, self.rec_scale / 255.0, self.rec_shift - 0.5 * self.rec_scale)?;
            ops.submit(enc);
            let (logits, t_max, _) = self.rec.run_buffer(&x, specs.len() as u32, max_w, REC_HEIGHT)?;
            let t_max = t_max as usize;
            for (i, region) in chunk.into_iter().enumerate() {
                let steps = ((region.crop.width / REC_STRIDE) as usize).min(t_max);
                let cols: Vec<Vec<f32>> = (0..steps).map(|t| (0..classes).map(|c| logits[(i * classes + c) * t_max + t]).collect()).collect();
                let reading = ctc_greedy(&cols, &self.charset);
                let brand = if self.cfg.ctc_margin > 0.0 {
                    self.lexicon.best_ctc_match(&log_softmax(&cols), &self.charset, self.cfg.ctc_margin, &reading.text).or_else(|| self.edit_match(&reading))
                } else {
                    self.edit_match(&reading)
                };
                let score = region.score as f64 * reading.confidence() as f64 * brand.as_ref().map_or(0.0, |b| b.similarity);
                let bbox = BBox::of(&region.quad).unwrap_or(BBox { x0: 0.0, y0: 0.0, x1: 0.0, y1: 0.0 });
                out.push(TextCandidate { region, bbox, reading, brand, score });
            }
        }
        Ok(out)
    }

    /// The recogniser's input crops for `regions` (debugging): per region a `width` x 32
    /// gray image (0..255, as the recogniser sees it before normalisation).
    pub fn read_crops(&self, ops: &GpuFrameOps, frame: &GpuRgb, regions: &[TextRegion]) -> Result<Vec<image::GrayImage>> {
        if regions.is_empty() {
            return Ok(Vec::new());
        }
        let specs: Vec<CropSpec> = regions.iter().map(|r| r.crop).collect();
        let mut enc = ops.encoder();
        let (buf, max_w) = self.cropper.crops(&mut enc, frame, &specs, REC_HEIGHT, 1.0, 0.0)?;
        ops.submit(enc);
        let v: Vec<f32> = ops.ctx().read_back(&buf, specs.len() * (REC_HEIGHT * max_w) as usize)?;
        Ok(specs
            .iter()
            .enumerate()
            .map(|(i, s)| {
                image::GrayImage::from_fn(s.width, REC_HEIGHT, |x, y| image::Luma([v[(i * REC_HEIGHT as usize + y as usize) * max_w as usize + x as usize].round().clamp(0.0, 255.0) as u8]))
            })
            .collect())
    }

    /// Text-region map -> lines -> readings for the GPU-resident frame.
    pub fn detect(&self, ops: &GpuFrameOps, frame: &GpuRgb) -> Result<Vec<TextCandidate>> {
        let mut regions: Vec<TextRegion> = Vec::new();
        for &scale in &self.cfg.scales {
            let map = self.text_map(ops, frame, scale)?;
            regions.extend(map.regions(self.cfg.det_thresh, self.cfg.min_cells, self.rec_max_w, self.cfg.end_pad));
        }
        if self.cfg.scales.len() > 1 {
            regions = dedup_regions(regions);
        }
        regions.truncate(self.cfg.max_regions);
        if regions.is_empty() {
            return Ok(Vec::new());
        }
        let k = self.cfg.height_variants.len();
        if k <= 1 {
            return self.recognise(ops, frame, regions);
        }
        // read every line at several crop heights; keep the best brand match per line
        let variants: Vec<TextRegion> = regions.iter().flat_map(|r| self.cfg.height_variants.iter().map(move |&m| with_crop_height(r, m, self.rec_max_w))).collect();
        let mut read = self.recognise(ops, frame, variants)?.into_iter();
        let mut out = Vec::with_capacity(regions.len());
        for _ in 0..regions.len() {
            let group: Vec<TextCandidate> = read.by_ref().take(k).collect();
            let first = group[0].clone();
            out.push(group.into_iter().filter(|c| c.brand.is_some()).max_by(|a, b| a.score.total_cmp(&b.score)).unwrap_or(first));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CS: &str = "abcdefghijklmnopqrstuvwxyz0123456789&";

    fn onehot(k: usize, classes: usize) -> Vec<f32> {
        (0..classes).map(|c| if c == k { 5.0 } else { 0.0 }).collect()
    }

    #[test]
    fn ctc_collapses_repeats_and_drops_blanks() {
        let cs: Vec<char> = CS.chars().collect();
        let n = cs.len() + 1;
        // a a _ a b b _ _ -> "aab"
        let cols: Vec<Vec<f32>> = [1, 1, 0, 1, 2, 2, 0, 0].iter().map(|&k| onehot(k, n)).collect();
        let d = ctc_greedy(&cols, &cs);
        assert_eq!(d.text, "aab");
        assert_eq!(d.char_conf.len(), 3);
        // softmax of a 5.0 one-hot over n classes
        let p = 5f32.exp() / (5f32.exp() + (n - 1) as f32);
        assert!(d.char_conf.iter().all(|&c| (c - p).abs() < 1e-6));
        assert!((d.confidence() - p).abs() < 1e-6);
        // all blank -> empty, confidence 0; "&" is the last class
        assert_eq!(ctc_greedy(&[onehot(0, n), onehot(0, n)], &cs).text, "");
        assert_eq!(ctc_greedy(&[onehot(0, n)], &cs).confidence(), 0.0);
        assert_eq!(ctc_greedy(&[onehot(n - 1, n), onehot(0, n), onehot(n - 1, n)], &cs).text, "&&");
        // a repeat keeps the higher column probability
        let mut weak = onehot(3, n);
        weak[3] = 1.0;
        let d = ctc_greedy(&[weak, onehot(3, n)], &cs);
        assert_eq!(d.text, "c");
        assert!((d.char_conf[0] - p).abs() < 1e-6);
    }

    #[test]
    fn ctc_likelihood_counts_alignments() {
        // Uniform columns over {blank, a, b}: P(label) = (#alignments) / 3^T.
        let uni = |t: usize| vec![vec![(1.0f32 / 3.0).ln(); 3]; t];
        let close = |ll: f32, p: f64| (ll as f64 - p.ln()).abs() < 1e-5;
        // "ab" in 2 columns: only "ab".
        assert!(close(ctc_log_likelihood(&uni(2), &[1, 2]), 1.0 / 9.0));
        // "ab" in 3 columns: a_b, _ab, ab_, aab, abb.
        assert!(close(ctc_log_likelihood(&uni(3), &[1, 2]), 5.0 / 27.0));
        // "aa" in 3 columns needs a blank between: a_a only.
        assert!(close(ctc_log_likelihood(&uni(3), &[1, 1]), 1.0 / 27.0));
        // "" in 2 columns: __.
        assert!(close(ctc_log_likelihood(&uni(2), &[]), 1.0 / 9.0));
        // "aba" cannot fit in 2 columns.
        assert_eq!(ctc_log_likelihood(&uni(2), &[1, 2, 1]), f32::NEG_INFINITY);
    }

    #[test]
    fn ctc_lexicon_match_prefers_the_likely_token() {
        let lx = lexicon();
        let cs: Vec<char> = CS.chars().collect();
        let n = cs.len() + 1;
        let idx = |c: char| cs.iter().position(|&k| k == c).unwrap() + 1;
        // columns spelling "kayak" with blanks, but the 2nd 'k' column only weakly favours
        // 'k' over 'x': the greedy string may still be right, the CTC match is "kayak".
        let mut cols: Vec<Vec<f32>> = Vec::new();
        for c in "kayak".chars() {
            cols.push(onehot(idx(c), n));
            cols.push(onehot(0, n));
        }
        cols[8][idx('x')] = 4.5;
        let m = lx.best_ctc_match(&log_softmax(&cols), &cs, 0.7, &ctc_greedy(&cols, &cs).text).unwrap();
        assert_eq!(m.token, "kayak");
        assert!(m.similarity > 0.5 && m.similarity <= 1.0);
        // a confident "street" matches nothing
        let cols: Vec<Vec<f32>> = "street".chars().flat_map(|c| [onehot(idx(c), n), onehot(0, n)]).collect();
        assert!(lx.best_ctc_match(&log_softmax(&cols), &cs, 0.7, "street").is_none());
        // a junk reading cannot turn into a short token even if its columns allow it
        let cols: Vec<Vec<f32>> = vec![onehot(0, n); 6];
        assert!(lx.best_ctc_match(&log_softmax(&cols), &cs, 100.0, "").is_none());
    }

    #[test]
    fn edit_distances() {
        assert_eq!(levenshtein("kayak", "kayak"), 0);
        assert_eq!(levenshtein("kayek", "kayak"), 1);
        assert_eq!(levenshtein("comcst", "comcast"), 1);
        assert_eq!(levenshtein("", "abc"), 3);
        assert_eq!(levenshtein("sitting", "kitten"), 3);
        assert_eq!(infix_distance("agoda", "xxagodayy"), 0);
        assert_eq!(infix_distance("agoda", "xagoba"), 1);
        assert_eq!(infix_distance("abc", ""), 3);
    }

    fn lexicon() -> Lexicon {
        let mut m = BTreeMap::new();
        m.insert("comcast".to_string(), vec!["comcast".to_string()]);
        m.insert("xfinity".to_string(), vec!["comcast".to_string()]);
        m.insert("kayak".to_string(), vec!["kayak".to_string()]);
        m.insert("ram".to_string(), vec!["ram".to_string()]);
        m.insert("at-and-t".to_string(), vec!["at&t".to_string()]);
        m.insert("booking-com".to_string(), vec!["bookingcom".to_string()]);
        Lexicon::new(&m, &[("kayak".to_string(), "primary".to_string())])
    }

    #[test]
    fn lexicon_matches_with_edit_tolerance_by_length() {
        let lx = lexicon();
        let m = lx.best_match("comcast").unwrap();
        assert_eq!((m.token.as_str(), m.cost), ("comcast", 0.0));
        assert_eq!(m.brands, vec!["comcast".to_string(), "xfinity".to_string()]);
        assert_eq!(lx.best_match("comcest").unwrap().token, "comcast");
        // short tokens must be exact
        assert_eq!(lx.best_match("ram").unwrap().token, "ram");
        assert!(lx.best_match("rom").is_none());
        assert_eq!(lx.best_match("at&t").unwrap().brands, vec!["at-and-t".to_string()]);
        // two edits allowed from 8 chars
        assert_eq!(lx.best_match("bookimgcon").unwrap().token, "bookingcom");
        assert!(lx.best_match("bokimgcan").is_none());
        // infix: exact substring of a longer reading, at +0.5
        let m = lx.best_match("ikayakz").unwrap();
        assert_eq!((m.token.as_str(), m.cost), ("kayak", 0.5));
        assert!(lx.best_match("street").is_none());
        assert!(lx.is_wordmark("kayak", "primary-white"));
        assert!(!lx.is_wordmark("kayak", "icon"));
        assert_eq!(normalise("Booking.com", CS), "bookingcom");
    }

    #[test]
    fn regions_follow_a_rotated_line_of_cells() {
        // 20x10 grid of 8 px cells; a diagonal run of cells along 45 degrees with predicted
        // angle 45 degrees (cos 2a = 0, sin 2a = 1) and height 12; plus one isolated cell.
        let (gw, gh) = (20u32, 10u32);
        let n = (gw * gh) as usize;
        let mut prob = vec![0.0f32; n];
        for k in 2..8 {
            prob[k * gw as usize + k + 3] = 0.9;
        }
        prob[9 * gw as usize + 19] = 0.8;
        let map = TextMap { grid_w: gw, grid_h: gh, cell_px: 8.0, prob, height: vec![12.0; n], angle2: vec![[0.0, 1.0]; n] };
        let r = map.regions(0.5, 2, 384, 0.0);
        assert_eq!(r.len(), 1);
        let r = &r[0];
        assert_eq!(r.cells, 6);
        assert!((r.angle - PI / 4.0).abs() < 1e-9);
        assert!((r.score - 0.9).abs() < 1e-6);
        // cells span 5 diagonal steps of 8 sqrt 2 along the axis; pad 0.2 * 12 + 4 each end
        let len = 5.0 * 8.0 * 2f64.sqrt() + 2.0 * (0.2 * 12.0 + 4.0);
        assert!((r.crop.length as f64 - len).abs() < 1e-3, "{}", r.crop.length);
        // all cells on one line -> height = max(1.35 h, 0 + 1.1 h) = 16.2
        assert!((r.crop.line_h - 16.2).abs() < 1e-3);
        assert_eq!(r.crop.width, ((32.0 * len / 16.2 / 4.0).round() as u32) * 4);
        // the quad is centred on the mean cell centre: cells (k + 3, k), k = 2..8
        let c = pt((r.quad[0].x + r.quad[2].x) / 2.0, (r.quad[0].y + r.quad[2].y) / 2.0);
        assert!((c.x - 64.0).abs() < 1e-6 && (c.y - 40.0).abs() < 1e-6, "{c:?}");
    }
}

#[cfg(test)]
mod geometry_tests {
    use super::*;

    #[test]
    fn template_homography_maps_the_line_box_onto_the_text() {
        // Horizontal line of cells x 10..20 on row 5 (8 px cells), height 20 px: the text
        // spans u in [84, 156] (cell centres) and v in [34, 54] around the row centre 44.
        let (gw, gh) = (40u32, 12u32);
        let n = (gw * gh) as usize;
        let mut prob = vec![0.0f32; n];
        for x in 10..20 {
            prob[5 * gw as usize + x] = 0.9;
        }
        let map = TextMap { grid_w: gw, grid_h: gh, cell_px: 8.0, prob, height: vec![20.0; n], angle2: vec![[1.0, 0.0]; n] };
        let region = map.regions(0.5, 2, 384, 0.0).remove(0);
        let cand = TextCandidate { bbox: BBox::of(&region.quad).unwrap(), region, reading: Decoded { text: "kayak".into(), char_conf: vec![1.0; 5] }, brand: None, score: 1.0 };
        let q = cand.text_quad();
        assert!((q[0] - pt(84.0, 34.0)).norm() < 1e-4 && (q[2] - pt(156.0, 54.0)).norm() < 1e-4, "{q:?}");
        // the text is the right half of a 200x50 template: template (100, 0) -> (84, 34),
        // (200, 50) -> (156, 54), and the icon's corner (0, 0) lands left of the text.
        let hm = cand.template_homography([0.5, 0.0, 1.0, 1.0], 200.0, 50.0).unwrap();
        let m = hm.matrix();
        let map_pt = |x: f64, y: f64| {
            let w = m[(2, 0)] * x + m[(2, 1)] * y + m[(2, 2)];
            pt((m[(0, 0)] * x + m[(0, 1)] * y + m[(0, 2)]) / w, (m[(1, 0)] * x + m[(1, 1)] * y + m[(1, 2)]) / w)
        };
        assert!((map_pt(100.0, 0.0) - pt(84.0, 34.0)).norm() < 1e-4);
        assert!((map_pt(200.0, 50.0) - pt(156.0, 54.0)).norm() < 1e-4);
        assert!((map_pt(0.0, 0.0) - pt(12.0, 34.0)).norm() < 1e-4);
    }

    #[test]
    fn crop_height_variants_keep_the_centre_line() {
        let (gw, gh) = (40u32, 12u32);
        let n = (gw * gh) as usize;
        let mut prob = vec![0.0f32; n];
        for x in 10..20 {
            prob[5 * gw as usize + x] = 0.9;
        }
        let map = TextMap { grid_w: gw, grid_h: gh, cell_px: 8.0, prob, height: vec![20.0; n], angle2: vec![[1.0, 0.0]; n] };
        let r = map.regions(0.5, 2, 384, 0.0).remove(0);
        let t = with_crop_height(&r, 1.5, 384);
        assert!((t.crop.line_h - 1.5 * r.crop.line_h).abs() < 1e-4);
        let centre = |q: &[Pt; 4]| pt((q[0].x + q[2].x) / 2.0, (q[0].y + q[2].y) / 2.0);
        assert!((centre(&t.quad) - centre(&r.quad)).norm() < 1e-4);
        assert_eq!(t.crop.length, r.crop.length);
        assert_eq!(t.crop.width, ((32.0 * t.crop.length / t.crop.line_h / 4.0).round() as u32) * 4);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::*;

    #[test]
    fn collinear_pieces_merge_and_parallel_lines_do_not() {
        // 40x12 grid of 8 px cells, text height 16 px, angle 0. Row 3: cells 2..6 and 7..11
        // (gap of 1 empty cell = 8 px <= 0.8 * 16) -> one line. Row 3 cells 20..24: gap 7
        // cells -> separate. Row 7 cells 2..12: 4 rows (32 px = 2 heights) below -> separate.
        let (gw, gh) = (40u32, 12u32);
        let n = (gw * gh) as usize;
        let mut prob = vec![0.0f32; n];
        for x in (2..6).chain(7..11).chain(20..24) {
            prob[3 * gw as usize + x] = 0.9;
        }
        for x in 2..12 {
            prob[7 * gw as usize + x] = 0.9;
        }
        let map = TextMap { grid_w: gw, grid_h: gh, cell_px: 8.0, prob, height: vec![16.0; n], angle2: vec![[1.0, 0.0]; n] };
        let mut cells: Vec<usize> = map.regions(0.5, 2, 384, 0.0).iter().map(|r| r.cells).collect();
        cells.sort();
        assert_eq!(cells, vec![4, 8, 10]);
    }
}

#[cfg(test)]
mod model_tests {
    use super::*;

    /// The exported weights reproduce PyTorch's selftest outputs on this GPU.
    /// `cargo test -p brandmask-detect --release text::model_tests -- --ignored`
    #[test]
    #[ignore = "needs data/models/text_{det,rec}.json from scripts/train_text.sh"]
    fn exported_nets_match_pytorch() {
        let gpu = Arc::new(GpuContext::new().expect("GPU adapter"));
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/models");
        for (file, kind) in [("text_det.json", "brandmask-text-det"), ("text_rec.json", "brandmask-text-rec")] {
            let p = root.join(file);
            if p.exists() {
                load_net(&p, kind, &gpu).unwrap_or_else(|e| panic!("{e:#}"));
                eprintln!("{} matches PyTorch", p.display());
            } else {
                eprintln!("skipping {} (missing)", p.display());
            }
        }
    }
}

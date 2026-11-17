//! Shape matcher whose per-window cost grows sublinearly with the number of templates: a
//! Hashmod-style (Kehl et al. 2015) vote over hashed orientation keys picks a few candidate
//! templates per window, and only those are scored with exactly the LINE-2D score of
//! [`GpuShapeMatcher`](crate::GpuShapeMatcher) (per feature 10 for its own bin in the spread
//! map, 7 for a neighbouring bin, down-weighted on pixels with many orientations). Same API and
//! results type, so it can replace it.
//!
//! # Scheme
//!
//! The window around an anchor (a multiple of the spread T, which is also the anchor stride)
//! is cut into a G x G grid of T x T cells. Per frame and pyramid level the GPU builds a
//! *cell map*: for every grid cell, the OR of the spread map over the cell's pixels. That makes
//! the map exact with respect to the score: a template feature in window cell c that scores
//! an exact-bin hit at an anchor has its bin in the mask of that window's cell c. (Optionally,
//! `cell_pixel_bits` leaves texture pixels out, trading that exactness for less vote work.)
//!
//! Offline, each template becomes a cell signature (per cell: the bins of its features). A
//! hash table is a fixed tuple of K window cells; a template goes into a table only if it has
//! features in all K cells, keyed by its bins there (one key per bin combination, so a
//! template owns `keys` keys over all tables). Per window the GPU enumerates the bin
//! combinations present in each table's K cells and votes for every template in those buckets
//! (direct-addressed CSR, `8^K` buckets per table; each table also records which bins its keys
//! use per position, so the image only enumerates those). Because the image cell masks are supersets
//! of the template's (clutter only *adds* bins), a fully visible template collects a vote for
//! every key it owns: its vote ratio is 1 regardless of background edges. The NCAND templates
//! with the best vote ratio are then verified exactly (all eligible ones when there are fewer);
//! cells with more than `max_cell_bins` orientations can be excluded from keys to bound the
//! work in textured windows (off by default: it costs recall on curved shapes).
//!
//! Tables are built greedily (like Hashmod's learned sampling): repeatedly take the template
//! that owns the fewest keys, draw K of *its* occupied cells as a new table, and insert every
//! template that occupies those cells; stop once every template owns `keys_per_template` keys.
//! K is picked as the smallest key length whose expected bucket (size-weighted mean) is at
//! most `target_bucket`, so it grows like log_8(templates) and the vote work per lookup stays
//! constant; the number of tables needed to keep each template's coverage grows sublinearly.
//!
//! # Why not plain Hashmod or a template tree
//!
//! - Hashmod samples fixed points of dense template renderings and hashes their (quantised)
//!   values, "nothing" included. LINE-2D templates are sparse (<= 64 features), so most fixed
//!   points are empty in the template while the image often has clutter there, and an exact
//!   key would then never match. Keying only cells the template occupies and letting the image
//!   enumerate the bins it has makes the lookup a containment test, which is what the LINE-2D
//!   score measures.
//! - Hierarchical template trees with branch-and-bound bounds (union of the subtree's features)
//!   are exact but the bounds are loose near the root for edge templates (unions cover most of
//!   the window), so little is pruned in windows with any edges; beam search fixes the cost but
//!   needs many dependent levels per window. The vote is one data-parallel step.
//!
//! Recall versus brute force: the vote is exact for exact-bin hits, but a template matched
//! through neighbouring bins (poses between two template rotations) or partly
//! occluded loses votes, and only NCAND templates are verified per window, so in windows where
//! many templates clear the threshold (heavy texture) only the best-voted ones are reported.
//! Votes are weighted like the score's pixel weight (cells with more than `free_bits`
//! orientations count less), and candidates are ranked by weighted votes / owned keys.
//!
//! # Limitation (measured, see the criterion group `shape_hash`)
//!
//! The vote is sublinear only where windows are clean. On CLAHE'd real frames at
//! `mag_thresh` 60, most T x T cells hold many orientations, so nearly every key of every table
//! passes the containment test: votes per window then grow linearly with the template count
//! (with a larger constant than brute force's early-exit feature loop on the GPU).
//! `max_cell_bins` / `cell_pixel_bits` trade recall for less of that work.

use std::collections::HashSet;
use std::mem;
use std::slice;
use std::sync::Arc;

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};
use image::GrayImage;

use brandmask_core::rng::Rng;
use brandmask_library::EdgeTemplate;

use crate::context::GpuContext;
use crate::shape::{ShapeConfig, ShapeMatch};

#[derive(Clone, Debug)]
pub struct HashConfig {
    /// Minimum Sobel gradient magnitude for an orientation bit.
    pub mag_thresh: f32,
    /// Spreading neighbourhood T: also the anchor stride and the hash cell size.
    pub spread: u32,
    /// Fraction of the maximum score a match must reach.
    pub threshold: f32,
    /// Templates with fewer features are skipped.
    pub min_features: usize,
    /// Spread pixels with up to this many orientations score fully; more are down-weighted
    /// (exactly as `ShapeConfig::free_bits`).
    pub free_bits: u32,
    /// Cells per hash key (1..=4); 0 = smallest K whose expected bucket <= `target_bucket`.
    pub key_cells: usize,
    pub target_bucket: f32,
    /// Tables are added until every template owns at least this many keys.
    pub keys_per_template: usize,
    pub max_tables: usize,
    /// Spread pixels with more orientations than this are left out of the cell map (texture;
    /// a feature there still scores, at reduced weight, if it is verified).
    pub cell_pixel_bits: u32,
    /// Cells with more orientation bins than this are texture and never form keys.
    pub max_cell_bins: u32,
    /// Best-voted templates verified exactly per window (power of two, 1..=64).
    pub candidates: usize,
    /// A template must collect this fraction of its keys' (weighted) votes to be verified.
    pub min_vote_ratio: f32,
    pub seed: u64,
}

impl Default for HashConfig {
    /// Image maps and scoring as `ShapeConfig::default()`, so results match brute force.
    fn default() -> Self {
        let shape = ShapeConfig::default();
        HashConfig {
            mag_thresh: shape.mag_thresh,
            spread: shape.spread,
            threshold: shape.threshold,
            min_features: shape.min_features,
            free_bits: shape.free_bits,
            key_cells: 0,
            target_bucket: 2.0,
            keys_per_template: 16,
            max_tables: 4096,
            cell_pixel_bits: 5,
            max_cell_bins: 8,
            candidates: 32,
            min_vote_ratio: 0.0,
            seed: 0x5eed,
        }
    }
}

impl HashConfig {
    /// Best per-feature score (exact orientation on a clean pixel), as in shape.rs.
    fn max_feature_score(&self) -> f32 {
        10.0 * (9 - self.free_bits.min(8)) as f32
    }
}

/// What the table builder produced (for logs and benches).
#[derive(Clone, Debug)]
pub struct HashStats {
    pub templates: usize,
    /// Templates that own no key (too few occupied cells): never voted for, never reported.
    pub unhashable: usize,
    pub tables: usize,
    pub key_cells: usize,
    /// Window side in cells (G).
    pub window_cells: usize,
    /// Total (key, template) entries over all tables.
    pub entries: usize,
    /// Size-weighted mean bucket size: templates voted per looked-up key, on average.
    pub mean_bucket: f64,
    /// Minimum / mean keys owned by the other templates.
    pub min_keys: u32,
    pub mean_keys: f64,
}

/// Work counters of one `match_pyramid_with_stats` call (summed over windows and levels).
#[derive(Clone, Copy, Debug, Default)]
pub struct MatchStats {
    pub windows: u64,
    /// Windows with at least K non-empty cells (the rest exit at once).
    pub active_windows: u64,
    /// Tables whose K cells were all non-empty, keys looked up, votes cast.
    pub tables: u64,
    pub lookups: u64,
    pub votes: u64,
    /// Templates that passed the vote thresholds, windows with more than `candidates` of them.
    pub eligible: u64,
    pub overflow_windows: u64,
    /// Verified placements >= threshold.
    pub hits: u64,
}

/// Max hits kept per frame (16 bytes each).
const HIT_CAP: u32 = 1 << 18;
const MAX_LEVELS: usize = 256;
/// Counter buffer words: hit count + the kernel's 7 work counters.
const COUNTERS: usize = 8;
const MAX_TEMPLATES: usize = 1 << 24;
/// Windows (workgroups) per queue submission: keeps each submission short for Windows TDR.
const WINDOWS_PER_SUBMIT: u64 = 1 << 14;
const FEATURE_OFFSET: i32 = 2048;
/// Window cells per side at most (cell indices are packed in 8 bits).
const MAX_WINDOW_CELLS: usize = 16;
const MAX_KEY_CELLS: usize = 4;
/// A template whose bins in a table's cells form more combinations is not inserted there.
const MAX_TEMPLATE_KEYS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ImageParams {
    w: u32,
    h: u32,
    mag_thresh: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SpreadParams {
    w: u32,
    h: u32,
    t: u32,
    vertical: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CellParams {
    w: u32,
    h: u32,
    gw: u32,
    gh: u32,
    t: u32,
    pixel_bits: u32,
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VoteParams {
    w: u32,
    h: u32,
    gw: u32,
    gh: u32,
    row0: u32,
    level: u32,
    cap: u32,
    max_bins: u32,
    n_tables: u32,
    table_base: u32,
    off_base: u32,
    id_base: u32,
    full_weight: u32,
    ratio_q: u32,
    stride: u32,
    free_bits: u32,
}

/// Hash tables over (cell, orientation) keys.
struct Tables {
    k: usize,
    n_tables: usize,
    /// `table_words(K)` per table: K window-cell indices (8 bits each); the bins its keys use
    /// at each position (8 bits each; the image only enumerates those); the rank of its first
    /// key; prefix bitmaps of its keys (a trie: level j has 8^(j+1) bits, prefix = the key's
    /// low 3(j+1) bits); per word of the last level, the keys in earlier words.
    meta: Vec<u32>,
    /// CSR over all tables' occupied keys in rank order: key r holds `ids[offsets[r]..offsets[r + 1]]`.
    offsets: Vec<u32>,
    ids: Vec<u32>,
    /// Keys owned by each template (= its votes when fully visible).
    keys: Vec<u32>,
    unhashable: usize,
    mean_bucket: f64,
}

fn level_words(j: usize) -> usize {
    (1usize << (3 * (j + 1))).div_ceil(32)
}

fn last_level_words(k: usize) -> usize {
    level_words(k - 1)
}

fn table_words(k: usize) -> usize {
    3 + trie_words(k) + last_level_words(k)
}

/// Words of one table's prefix trie: level j holds 8^(j+1) bits, at least one word.
fn trie_words(k: usize) -> usize {
    (0..k).map(level_words).sum()
}

/// Every key (3 bits per cell) formed by one bin from each mask.
fn bin_keys(masks: &[u8]) -> Vec<u32> {
    let mut keys = vec![0u32];
    for (j, &m) in masks.iter().enumerate() {
        keys = keys.iter().flat_map(|&k| (0..8u32).filter(move |b| m >> b & 1 == 1).map(move |b| k | b << (3 * j))).collect();
    }
    keys
}

/// Greedy table construction (see the module docs). `sigs[t][cell]` = orientation mask.
fn build_tables(sigs: &[Vec<u8>], k: usize, cfg: &HashConfig) -> Tables {
    let n = sigs.len();
    let nc = sigs.first().map_or(0, |s| s.len());
    let occupied: Vec<Vec<u8>> = sigs.iter().map(|s| (0..nc).filter(|&c| s[c] != 0).map(|c| c as u8).collect()).collect();
    let mut done: Vec<bool> = occupied.iter().map(|o| o.len() < k).collect();
    let mut keys = vec![0u32; n];
    let mut rng = Rng::new(cfg.seed ^ k as u64);
    let mut seen = HashSet::new();
    let mut codes = Vec::new();
    let mut entries: Vec<Vec<(u32, u32)>> = Vec::new();
    let want = cfg.keys_per_template as u32;
    let cap = 2 * want;
    while codes.len() < cfg.max_tables {
        let Some(t) = (0..n).filter(|&t| !done[t] && keys[t] < want).min_by_key(|&t| keys[t]) else { break };
        // Prefer cells with few bins: fewer key combinations, so the template stays insertable.
        let simple: Vec<u8> = occupied[t].iter().copied().filter(|&c| sigs[t][c as usize].count_ones() <= 2).collect();
        let pool = if simple.len() >= k { simple } else { occupied[t].clone() };
        let mut code = None;
        for _ in 0..32 {
            let mut cells = pool.clone();
            for i in 0..k {
                let j = i + rng.below(cells.len() - i);
                cells.swap(i, j);
            }
            let mut pick = cells[..k].to_vec();
            pick.sort_unstable();
            let c = pick.iter().enumerate().fold(0u32, |acc, (i, &c)| acc | (c as u32) << (8 * i));
            let combos: u32 = pick.iter().map(|&c| sigs[t][c as usize].count_ones()).product();
            if combos as usize <= MAX_TEMPLATE_KEYS && seen.insert(c) {
                code = Some((c, pick));
                break;
            }
        }
        let Some((code, cells)) = code else {
            done[t] = true;
            continue;
        };
        let mut table = Vec::new();
        for (u, sig) in sigs.iter().enumerate() {
            // Templates already well covered stay out: keeps buckets (and votes) small.
            if keys[u] >= cap && u != t {
                continue;
            }
            let masks: Vec<u8> = cells.iter().map(|&c| sig[c as usize]).collect();
            if masks.contains(&0) {
                continue;
            }
            let ks = bin_keys(&masks);
            if ks.len() > MAX_TEMPLATE_KEYS {
                continue;
            }
            keys[u] += ks.len() as u32;
            table.extend(ks.into_iter().map(|key| (key, u as u32)));
        }
        let used = table.iter().fold(0u32, |acc, &(key, _)| (0..k).fold(acc, |a, j| a | 1 << ((key >> (3 * j)) & 7) << (8 * j)));
        codes.push([code, used]);
        entries.push(table);
    }
    // Per table: [cells, used bins, first key rank, trie levels.., keys before each word of
    // the last trie level..]; buckets are CSR over the occupied keys only (in rank order).
    let tw = table_words(k);
    let (trie_w, last_w) = (trie_words(k), last_level_words(k));
    let mut meta = vec![0u32; entries.len() * tw];
    let mut offsets = Vec::new();
    let mut ids = Vec::new();
    let mut sq = 0f64;
    for (l, table) in entries.iter_mut().enumerate() {
        table.sort_unstable();
        let m = &mut meta[l * tw..(l + 1) * tw];
        m[0] = codes[l][0];
        m[1] = codes[l][1];
        m[2] = offsets.len() as u32;
        for &(key, _) in table.iter() {
            let mut off = 3;
            for j in 0..k {
                let p = key & ((1 << (3 * (j + 1))) - 1);
                m[off + (p >> 5) as usize] |= 1 << (p & 31);
                off += level_words(j);
            }
        }
        let last = 3 + trie_w - last_w;
        let mut before = 0;
        for w in 0..last_w {
            m[3 + trie_w + w] = before;
            before += m[last + w].count_ones();
        }
        let mut i = 0;
        while i < table.len() {
            let start = i;
            offsets.push(ids.len() as u32);
            while i < table.len() && table[i].0 == table[start].0 {
                ids.push(table[i].1);
                i += 1;
            }
            sq += ((i - start) as f64).powi(2);
        }
    }
    offsets.push(ids.len() as u32);
    let mean_bucket = if ids.is_empty() { 0.0 } else { sq / ids.len() as f64 };
    let unhashable = keys.iter().filter(|&&n| n == 0).count();
    Tables { k, meta, n_tables: codes.len(), offsets, ids, keys, unhashable, mean_bucket }
}

fn pack_feature(dx: i16, dy: i16, bin: u8) -> Result<u32> {
    let (x, y) = (dx as i32 + FEATURE_OFFSET, dy as i32 + FEATURE_OFFSET);
    if !(0..4096).contains(&x) || !(0..4096).contains(&y) || bin > 7 {
        bail!("edge feature ({dx}, {dy}, bin {bin}) out of packable range");
    }
    Ok(x as u32 | (y as u32) << 12 | (bin as u32) << 24)
}

/// 8-bit gray packed 4 pixels per little-endian word.
fn pack_gray(img: &GrayImage) -> Vec<u32> {
    img.as_raw().chunks(4).map(|c| c.iter().enumerate().fold(0u32, |w, (i, &b)| w | (b as u32) << (8 * i))).collect()
}

pub struct GpuHashShapeMatcher {
    ctx: Arc<GpuContext>,
    cfg: HashConfig,
    /// (variant, template index, feature count) per hashed template.
    jobs: Vec<(usize, usize, u32)>,
    stats: HashStats,
    db: wgpu::Buffer,
    table_base: u32,
    off_base: u32,
    id_base: u32,
    orient: wgpu::ComputePipeline,
    spread: wgpu::ComputePipeline,
    cells: wgpu::ComputePipeline,
    matcher: wgpu::ComputePipeline,
}

impl GpuHashShapeMatcher {
    /// `templates` = (variant, that variant's edge templates). Builds the hash tables (CPU,
    /// once) and uploads them with the features.
    pub fn new(ctx: Arc<GpuContext>, templates: &[(usize, &[EdgeTemplate])], cfg: HashConfig) -> Result<GpuHashShapeMatcher> {
        let t = cfg.spread as i32;
        if t < 2 || t % 2 != 0 {
            bail!("spread must be even and >= 2 (got {t})");
        }
        if !cfg.candidates.is_power_of_two() || cfg.candidates > 64 {
            bail!("candidates must be a power of two <= 64 (got {})", cfg.candidates);
        }
        if cfg.key_cells > MAX_KEY_CELLS {
            bail!("key_cells must be <= {MAX_KEY_CELLS} (got {})", cfg.key_cells);
        }
        let mut jobs = Vec::new();
        let mut chosen = Vec::new();
        for (variant, ts) in templates {
            for (ti, tpl) in ts.iter().enumerate() {
                if tpl.features.len() >= cfg.min_features {
                    jobs.push((*variant, ti, tpl.features.len() as u32));
                    chosen.push(tpl);
                }
            }
        }
        if jobs.len() > MAX_TEMPLATES {
            bail!("{} templates exceed the hit encoding ({MAX_TEMPLATES})", jobs.len());
        }
        // Window radius in cells: cell indices [-r, r) cover every feature (capped).
        let cell = |d: i16| (d as i32).div_euclid(t);
        let r = chosen.iter().flat_map(|tpl| tpl.features.iter()).map(|f| [-cell(f.dx), cell(f.dx) + 1, -cell(f.dy), cell(f.dy) + 1].into_iter().max().unwrap()).max().unwrap_or(1).clamp(1, MAX_WINDOW_CELLS as i32 / 2);
        let g = 2 * r;
        let sigs: Vec<Vec<u8>> = chosen
            .iter()
            .map(|tpl| {
                let mut s = vec![0u8; (g * g) as usize];
                for f in &tpl.features {
                    let (cx, cy) = (cell(f.dx) + r, cell(f.dy) + r);
                    if (0..g).contains(&cx) && (0..g).contains(&cy) {
                        s[(cy * g + cx) as usize] |= 1 << f.bin;
                    }
                }
                s
            })
            .collect();
        let tables = if cfg.key_cells > 0 {
            build_tables(&sigs, cfg.key_cells, &cfg)
        } else {
            let mut k = 1;
            loop {
                let tb = build_tables(&sigs, k, &cfg);
                if tb.mean_bucket <= cfg.target_bucket as f64 || k == MAX_KEY_CELLS {
                    break tb;
                }
                k += 1;
            }
        };
        // One read-only buffer (WebGPU allows only 8 storage buffers per stage).
        let mut db = Vec::new();
        let mut feats = Vec::new();
        let feat_base = 4 * chosen.len() as u32;
        for (tpl, &keys) in chosen.iter().zip(&tables.keys) {
            let count = tpl.features.len() as u32;
            let need = (cfg.threshold * cfg.max_feature_score() * count as f32).ceil() as u32;
            db.extend([feat_base + feats.len() as u32, count, need, keys]);
            for f in &tpl.features {
                feats.push(pack_feature(f.dx, f.dy, f.bin)?);
            }
        }
        db.extend(feats);
        let table_base = db.len() as u32;
        db.extend(&tables.meta);
        let off_base = db.len() as u32;
        db.extend(&tables.offsets);
        let id_base = db.len() as u32;
        db.extend(&tables.ids);
        if db.len() as u64 * 4 > ctx.limits.max_storage_buffer_binding_size {
            bail!("hash tables take {} MB, over the storage binding limit", (db.len() * 4) >> 20);
        }
        let hashable: Vec<u32> = tables.keys.iter().copied().filter(|&n| n > 0).collect();
        let stats = HashStats {
            templates: jobs.len(),
            unhashable: tables.unhashable,
            tables: tables.n_tables,
            key_cells: tables.k,
            window_cells: g as usize,
            entries: tables.ids.len(),
            mean_bucket: tables.mean_bucket,
            min_keys: hashable.iter().copied().min().unwrap_or(0),
            mean_keys: hashable.iter().map(|&k| k as f64).sum::<f64>() / hashable.len().max(1) as f64,
        };
        let src = include_str!("shaders/shape_hash.wgsl")
            .replace("{{G}}", &g.to_string())
            .replace("{{R}}", &r.to_string())
            .replace("{{NC}}", &(g * g).to_string())
            .replace("{{K}}", &tables.k.to_string())
            .replace("{{TABLE_WORDS}}", &table_words(tables.k).to_string())
            .replace("{{TRIE_WORDS}}", &trie_words(tables.k).to_string())
            .replace("{{NCAND}}", &cfg.candidates.to_string())
            .replace("{{PER_CAND}}", &(64 / cfg.candidates).to_string());
        let orient = ctx.pipeline("orient", include_str!("shaders/orient.wgsl"));
        let spread = ctx.pipeline("spread", include_str!("shaders/spread.wgsl"));
        let cells = ctx.pipeline("shape-hash-cells", include_str!("shaders/shape_hash_cells.wgsl"));
        let matcher = ctx.pipeline("shape-hash", &src);
        let db = ctx.storage_init("shape-hash-db", &db);
        Ok(GpuHashShapeMatcher { ctx, cfg, jobs, stats, db, table_base, off_base, id_base, orient, spread, cells, matcher })
    }

    pub fn template_count(&self) -> usize {
        self.jobs.len()
    }

    pub fn stats(&self) -> &HashStats {
        &self.stats
    }

    /// Records orient + two spread passes + the cell map; returns (spread, cell map, keep-alive).
    fn encode_maps(&self, enc: &mut wgpu::CommandEncoder, img: &GrayImage) -> (wgpu::Buffer, wgpu::Buffer, Vec<wgpu::Buffer>) {
        let ctx = &self.ctx;
        let (w, h) = img.dimensions();
        let t = self.cfg.spread;
        let (gw, gh) = (w.div_ceil(t), h.div_ceil(t));
        let n = (w * h) as u64;
        let gray = ctx.storage_init("gray", &pack_gray(img));
        let bits = ctx.storage_rw("orient-bits", n * 4);
        let tmp = ctx.storage_rw("spread-tmp", n * 4);
        let spread = ctx.storage_rw("spread-bits", n * 4);
        let cellmap = ctx.storage_rw("cell-map", (gw * gh) as u64 * 4);
        let ip = ctx.uniform("orient-params", &ImageParams { w, h, mag_thresh: self.cfg.mag_thresh, _pad: 0 });
        let sh = ctx.uniform("spread-h", &SpreadParams { w, h, t, vertical: 0 });
        let sv = ctx.uniform("spread-v", &SpreadParams { w, h, t, vertical: 1 });
        let cp = ctx.uniform("cell-params", &CellParams { w, h, gw, gh, t, pixel_bits: self.cfg.cell_pixel_bits, _pad: [0; 2] });
        let passes = [
            (&self.orient, ctx.bind_group(&self.orient, &[&ip, &gray, &bits]), (w, h)),
            (&self.spread, ctx.bind_group(&self.spread, &[&sh, &bits, &tmp]), (w, h)),
            (&self.spread, ctx.bind_group(&self.spread, &[&sv, &tmp, &spread]), (w, h)),
            (&self.cells, ctx.bind_group(&self.cells, &[&cp, &spread, &cellmap]), (gw, gh)),
        ];
        for (pipe, bg, (dw, dh)) in &passes {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("shape-hash-maps"), timestamp_writes: None });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(dw.div_ceil(16), dh.div_ceil(16), 1);
        }
        (spread, cellmap, vec![gray, bits, tmp, ip, sh, sv, cp])
    }

    /// All verified placements on one image, best first.
    pub fn match_image(&self, img: &GrayImage) -> Result<Vec<ShapeMatch>> {
        Ok(self.match_pyramid(slice::from_ref(img))?.into_iter().map(|(_, m)| m).collect())
    }

    /// Verified placements (score >= threshold, at most `candidates` per window) on every
    /// level, as (level, match), best first (ties: template, level, y, x). Positions are in
    /// that level's pixels, on the stride grid, exactly as `GpuShapeMatcher::match_pyramid`.
    pub fn match_pyramid(&self, levels: &[GrayImage]) -> Result<Vec<(usize, ShapeMatch)>> {
        Ok(self.match_pyramid_with_stats(levels)?.0)
    }

    /// [`match_pyramid`](Self::match_pyramid) plus the kernel's work counters.
    pub fn match_pyramid_with_stats(&self, levels: &[GrayImage]) -> Result<(Vec<(usize, ShapeMatch)>, MatchStats)> {
        if levels.len() > MAX_LEVELS {
            bail!("{} pyramid levels exceed the hit encoding ({MAX_LEVELS})", levels.len());
        }
        if self.jobs.is_empty() || self.stats.tables == 0 {
            return Ok((Vec::new(), MatchStats::default()));
        }
        let ctx = &self.ctx;
        let stride = self.cfg.spread;
        let new_encoder = || ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("shape-hash") });
        let mut enc = new_encoder();
        let counter = ctx.storage_rw("shape-counter", 4 * COUNTERS as u64);
        let hits = ctx.storage_rw("shape-hits", HIT_CAP as u64 * 16);
        enc.clear_buffer(&counter, 0, None);
        let mut keep = Vec::new();
        let mut queued = 0u64;
        let mut windows = 0u64;
        for (level, img) in levels.iter().enumerate() {
            let (w, h) = img.dimensions();
            if w == 0 || h == 0 {
                continue;
            }
            let (gw, gh) = (w.div_ceil(stride), h.div_ceil(stride));
            windows += (gw * gh) as u64;
            let (spread, cellmap, maps) = self.encode_maps(&mut enc, img);
            let rows_per = (WINDOWS_PER_SUBMIT / gw as u64).clamp(1, ctx.limits.max_compute_workgroups_per_dimension as u64) as u32;
            for row0 in (0..gh).step_by(rows_per as usize) {
                let rows = rows_per.min(gh - row0);
                let work = (rows * gw) as u64;
                if queued > 0 && queued + work > WINDOWS_PER_SUBMIT {
                    let done = mem::replace(&mut enc, new_encoder());
                    ctx.queue.submit([done.finish()]);
                    queued = 0;
                }
                queued += work;
                let p = ctx.uniform(
                    "shape-hash-params",
                    &VoteParams {
                        w,
                        h,
                        gw,
                        gh,
                        row0,
                        level: level as u32,
                        cap: HIT_CAP,
                        max_bins: self.cfg.max_cell_bins,
                        n_tables: self.stats.tables as u32,
                        table_base: self.table_base,
                        off_base: self.off_base,
                        id_base: self.id_base,
                        full_weight: (9 - self.cfg.free_bits.min(8)).pow(self.stats.key_cells as u32),
                        ratio_q: (self.cfg.min_vote_ratio.clamp(0.0, 1.0) * 1024.0).round() as u32,
                        stride,
                        free_bits: self.cfg.free_bits.min(8),
                    },
                );
                let bg = ctx.bind_group(&self.matcher, &[&p, &spread, &cellmap, &self.db, &counter, &hits]);
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("shape-hash"), timestamp_writes: None });
                    pass.set_pipeline(&self.matcher);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(gw, rows, 1);
                }
                keep.push(p);
            }
            keep.push(spread);
            keep.push(cellmap);
            keep.extend(maps);
        }
        ctx.queue.submit([enc.finish()]);
        let c = ctx.read_back::<u32>(&counter, COUNTERS)?;
        let n = c[0];
        let wst = MatchStats { windows, active_windows: c[1] as u64, tables: c[2] as u64, lookups: c[3] as u64, votes: c[4] as u64, eligible: c[5] as u64, overflow_windows: c[6] as u64, hits: c[7] as u64 };
        if n > HIT_CAP {
            eprintln!("warning: hashing shape matcher produced {n} hits; kept the first {HIT_CAP} (raise threshold?)");
        }
        let raw: Vec<[u32; 4]> = ctx.read_back(&hits, n.min(HIT_CAP) as usize)?;
        let max_score = self.cfg.max_feature_score();
        let mut out: Vec<(usize, usize, ShapeMatch)> = raw
            .iter()
            .map(|&[tl, x, y, s]| {
                let (t, level) = ((tl & 0xff_ffff) as usize, (tl >> 24) as usize);
                let (variant, template, count) = self.jobs[t];
                (t, level, ShapeMatch { variant, template, x: x as f64, y: y as f64, score: s as f32 / (max_score * count as f32) })
            })
            .collect();
        out.sort_by(|(ta, la, a), (tb, lb, b)| b.score.total_cmp(&a.score).then(ta.cmp(tb)).then(la.cmp(lb)).then(a.y.total_cmp(&b.y)).then(a.x.total_cmp(&b.x)));
        Ok((out.into_iter().map(|(_, l, m)| (l, m)).collect(), wst))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::path::Path;

    use crate::shape::GpuShapeMatcher;
    use brandmask_core::geom::pt;
    use brandmask_core::warp::{Homography, Similarity, Warp};
    use brandmask_library::edges::{build_edge_templates, EdgeConfig};
    use image::Luma;

    fn ctx() -> Arc<GpuContext> {
        Arc::new(GpuContext::new().expect("GPU adapter"))
    }

    /// Canonical artwork: a set of dark rectangles / ellipses on a 100 x 100 canvas.
    #[derive(Clone, Debug)]
    struct Mark {
        parts: Vec<(bool, f64, f64, f64, f64)>, // (ellipse?, cx, cy, half-w, half-h)
    }

    impl Mark {
        /// Mostly rectangles; ellipses only large: tight curves put many orientations in one
        /// spread window, which the score down-weights as clutter.
        fn random(rng: &mut Rng) -> Mark {
            let n = rng.range_usize(2, 4);
            let parts = (0..n)
                .map(|_| {
                    let ell = rng.chance(0.3);
                    let (lo, hi) = if ell { (24.0, 40.0) } else { (10.0, 30.0) };
                    (ell, rng.range(25.0, 85.0), rng.range(25.0, 85.0), rng.range(lo, hi), rng.range(lo, hi))
                })
                .collect();
            Mark { parts }
        }

        fn l_shape() -> Mark {
            Mark { parts: vec![(false, 20.0, 55.0, 20.0, 55.0), (false, 50.0, 95.0, 50.0, 15.0)] }
        }

        fn inside(&self, u: f64, v: f64) -> bool {
            self.parts.iter().any(|&(ell, cx, cy, hw, hh)| {
                let (a, b) = ((u - cx) / hw, (v - cy) / hh);
                if ell { a * a + b * b <= 1.0 } else { a.abs() <= 1.0 && b.abs() <= 1.0 }
            })
        }

        fn canvas(&self) -> GrayImage {
            GrayImage::from_fn(110, 110, |x, y| Luma([if self.inside(x as f64, y as f64) { 30 } else { 128 }]))
        }

        fn templates(&self, max_rot_deg: f64) -> Vec<EdgeTemplate> {
            build_edge_templates(&self.canvas(), &EdgeConfig { scales: vec![1.0], base_side: 64.0, rot_step_deg: 10.0, max_rot_deg, ..Default::default() })
        }
    }

    /// Paints `mark` into `img` at canonical -> image similarity `sim`.
    fn plant(img: &mut GrayImage, mark: &Mark, sim: &Similarity) {
        let inv = Homography::from_similarity(sim).inverse().unwrap();
        let c = sim.map(&pt(55.0, 55.0));
        let (w, h) = img.dimensions();
        let r = 80.0 * sim.scale + 2.0; // canvas corners are 55 * sqrt(2) from its centre
        for y in (c.y - r).max(0.0) as u32..((c.y + r) as u32).min(h) {
            for x in (c.x - r).max(0.0) as u32..((c.x + r) as u32).min(w) {
                let p = inv.map(&pt(x as f64, y as f64));
                if mark.inside(p.x, p.y) {
                    img.put_pixel(x, y, Luma([30]));
                }
            }
        }
    }

    fn brute(ts: &[(usize, &[EdgeTemplate])]) -> GpuShapeMatcher {
        GpuShapeMatcher::new(ctx(), ts, ShapeConfig::default()).unwrap()
    }

    #[test]
    fn finds_rotated_flat_shape_at_its_rendered_pose_like_brute_force() {
        let mark = Mark::l_shape();
        let ts = mark.templates(90.0);
        assert_eq!(ts.len(), 19);
        let t30 = ts.iter().position(|t| t.rot_deg == 30.0).unwrap();
        let mut scene = GrayImage::from_pixel(300, 220, Luma([128]));
        plant(&mut scene, &mark, &ts[t30].to_frame(150.0, 101.0));
        let m = GpuHashShapeMatcher::new(ctx(), &[(7, &ts)], HashConfig::default()).unwrap();
        eprintln!("{:?}", m.stats());
        assert_eq!(m.template_count(), ts.iter().filter(|t| t.features.len() >= 16).count());
        let found = m.match_image(&scene).unwrap();
        let best = found.first().expect("match");
        assert_eq!(best.variant, 7);
        // Within one stride: off-grid poses lose corner features to the clutter rule, so the
        // next anchor along a long edge can score as well (brute force behaves the same).
        assert!((best.x - 150.0).abs() <= 8.0 && (best.y - 101.0).abs() <= 8.0, "{best:?}");
        assert!((ts[best.template].rot_deg - 30.0).abs() <= 10.0, "{best:?}");
        assert!(found.windows(2).all(|w| w[0].score >= w[1].score));
        // Same top match (and score) as the brute-force matcher; every hash hit is a brute hit.
        let all = brute(&[(7, &ts)]).match_image(&scene).unwrap();
        let top = all.first().expect("brute-force match");
        assert_eq!((best.template, best.x, best.y, best.score), (top.template, top.x, top.y, top.score), "hash {best:?} vs brute {top:?}");
        for h in &found {
            assert!(all.iter().any(|b| (b.template, b.x, b.y, b.score) == (h.template, h.x, h.y, h.score)), "{h:?} not a brute-force hit");
        }
        // A blank scene yields nothing.
        assert!(m.match_image(&GrayImage::from_pixel(300, 220, Luma([128]))).unwrap().is_empty());
    }

    #[test]
    fn pyramid_match_reports_the_level_where_the_size_fits() {
        let mark = Mark::l_shape();
        let ts = mark.templates(0.0);
        let scene = |k: f64, w: u32, h: u32| {
            let mut sim = ts[0].to_frame(80.0 * k, 72.0 * k);
            sim.scale *= k;
            sim.tx = 80.0 * k - (sim.map(&pt(55.0, 55.0)).x - sim.tx);
            sim.ty = 72.0 * k - (sim.map(&pt(55.0, 55.0)).y - sim.ty);
            let mut img = GrayImage::from_pixel(w, h, Luma([128]));
            plant(&mut img, &mark, &sim);
            img
        };
        let levels = [scene(2.0, 320, 288), scene(1.0, 160, 144)];
        let m = GpuHashShapeMatcher::new(ctx(), &[(3, &ts)], HashConfig::default()).unwrap();
        let found = m.match_pyramid(&levels).unwrap();
        let (level, best) = found.first().expect("a match");
        assert_eq!((*level, best.variant, best.x, best.y), (1, 3, 80.0, 72.0), "{found:?}");
        assert!(found.iter().all(|(l, _)| *l == 1), "level 0 (2x too big) must not match: {found:?}");
    }

    /// Best hit within `r` px of (x, y): (template id within its variant, variant, score).
    fn best_near(hits: &[ShapeMatch], x: f64, y: f64, r: f64) -> Option<ShapeMatch> {
        hits.iter().find(|m| (m.x - x).abs() <= r && (m.y - y).abs() <= r).copied()
    }

    struct Planted {
        variant: usize,
        x: f64,
        y: f64,
    }

    /// Scene of `count` planted instances (random shape, rotation of one of its templates
    /// plus up to `rot_jitter` degrees, anchor up to `off` px from the stride grid) over
    /// `clutter` random background boxes.
    fn planted_scene(rng: &mut Rng, marks: &[Mark], sets: &[Vec<EdgeTemplate>], count: usize, clutter: usize, rot_jitter: f64, off: f64) -> (GrayImage, Vec<Planted>) {
        let (cols, cell) = (5usize, 180.0);
        let rows = count.div_ceil(cols);
        let (w, h) = ((cols as f64 * cell) as u32, (rows as f64 * cell) as u32);
        let mut img = GrayImage::from_pixel(w, h, Luma([128]));
        for _ in 0..clutter {
            let (x0, y0) = (rng.below(w as usize) as u32, rng.below(h as usize) as u32);
            let (bw, bh) = (rng.range_usize(4, 40) as u32, rng.range_usize(4, 40) as u32);
            let v = if rng.chance(0.5) { 170 } else { 90 };
            for y in y0..(y0 + bh).min(h) {
                for x in x0..(x0 + bw).min(w) {
                    img.put_pixel(x, y, Luma([v]));
                }
            }
        }
        let mut planted = Vec::new();
        for i in 0..count {
            let variant = rng.below(marks.len());
            let tpl = &sets[variant][rng.below(sets[variant].len())];
            let grid = |v: f64| 8.0 * (v / 8.0).round();
            let x = grid((i % cols) as f64 * cell + 90.0 + rng.range(-20.0, 20.0)) + rng.range(-off, off);
            let y = grid((i / cols) as f64 * cell + 90.0 + rng.range(-20.0, 20.0)) + rng.range(-off, off);
            let mut sim = tpl.to_frame(x, y);
            let extra = rng.range(-rot_jitter, rot_jitter).to_radians();
            // Rotate about the anchor.
            let c = sim.map(&pt(55.0, 55.0));
            sim.angle += extra;
            let (s, cs) = sim.angle.sin_cos();
            sim.tx = c.x - sim.scale * (cs * 55.0 - s * 55.0);
            sim.ty = c.y - sim.scale * (s * 55.0 + cs * 55.0);
            plant(&mut img, &marks[variant], &sim);
            planted.push(Planted { variant, x, y });
        }
        (img, planted)
    }

    /// (instances where brute force has a hit, of those where hash reports the same best
    /// template + anchor + score, hash hits / brute hits overall).
    fn compare(marks: &[Mark], sets: &[Vec<EdgeTemplate>], scene: &GrayImage, planted: &[Planted], cfg: HashConfig) -> (usize, usize, f64) {
        let ts: Vec<(usize, &[EdgeTemplate])> = sets.iter().enumerate().map(|(v, s)| (v, s.as_slice())).collect();
        let hm = GpuHashShapeMatcher::new(ctx(), &ts, cfg).unwrap();
        eprintln!("{} marks, {} templates: {:?}", marks.len(), hm.template_count(), hm.stats());
        let hash = hm.match_image(scene).unwrap();
        let all = brute(&ts).match_image(scene).unwrap();
        let (mut found, mut same) = (0, 0);
        for p in planted {
            let Some(b) = best_near(&all, p.x, p.y, 8.0) else { continue };
            found += 1;
            let h = best_near(&hash, p.x, p.y, 8.0);
            let ok = h.is_some_and(|h| (h.variant, h.template, h.x, h.y, h.score) == (b.variant, b.template, b.x, b.y, b.score));
            if ok {
                same += 1;
            } else {
                eprintln!("planted v{} at ({:.0}, {:.0}): brute {b:?}, hash {h:?}", p.variant, p.x, p.y);
            }
        }
        for h in &hash {
            assert!(all.iter().any(|b| (b.variant, b.template, b.x, b.y, b.score) == (h.variant, h.template, h.x, h.y, h.score)), "{h:?} not a brute-force hit");
        }
        let overall = hash.len() as f64 / all.len().max(1) as f64;
        eprintln!("brute: {} hits, {found} planted found; hash: {} hits, same best on {same}/{found}; hit recall {overall:.2}", all.len(), hash.len());
        (found, same, overall)
    }

    #[test]
    fn agrees_with_brute_force_on_planted_shapes() {
        let mut rng = Rng::new(11);
        let marks: Vec<Mark> = (0..6).map(|_| Mark::random(&mut rng)).collect();
        let sets: Vec<Vec<EdgeTemplate>> = marks.iter().map(|m| m.templates(90.0)).collect();
        let (scene, planted) = planted_scene(&mut rng, &marks, &sets, 10, 0, 0.0, 2.0);
        let (found, same, _) = compare(&marks, &sets, &scene, &planted, HashConfig::default());
        assert!(found >= 9, "brute force found only {found} of 10");
        assert_eq!(same, found);
    }

    #[test]
    fn recall_against_brute_force_with_200_templates() {
        let mut rng = Rng::new(5);
        let marks: Vec<Mark> = (0..40).map(|_| Mark::random(&mut rng)).collect();
        let sets: Vec<Vec<EdgeTemplate>> = marks.iter().map(|m| m.templates(20.0)).collect();
        assert_eq!(sets.iter().map(|s| s.len()).sum::<usize>(), 200);
        let (scene, planted) = planted_scene(&mut rng, &marks, &sets, 20, 120, 3.0, 3.0);
        let (found, same, _) = compare(&marks, &sets, &scene, &planted, HashConfig::default());
        assert!(found >= 16, "brute force found only {found} of 20");
        assert!(same * 10 >= found * 9, "hash matched brute force's best on {same} of {found}");
    }

    #[test]
    #[ignore = "measurement probe: prints agreement with brute force and kernel work per setting"]
    fn probe_vote_parameters() {
        let mut rng = Rng::new(5);
        let marks: Vec<Mark> = (0..40).map(|_| Mark::random(&mut rng)).collect();
        let sets: Vec<Vec<EdgeTemplate>> = marks.iter().map(|m| m.templates(20.0)).collect();
        let (scene, planted) = planted_scene(&mut rng, &marks, &sets, 20, 120, 3.0, 3.0);
        let ts: Vec<(usize, &[EdgeTemplate])> = sets.iter().enumerate().map(|(v, s)| (v, s.as_slice())).collect();
        let all = brute(&ts).match_image(&scene).unwrap();
        for (pixel_bits, cell_bins, cands, ratio) in [(5, 8, 32, 0.0), (8, 8, 32, 0.0), (4, 8, 32, 0.0), (5, 6, 32, 0.0), (5, 8, 16, 0.0), (5, 8, 64, 0.0), (5, 8, 32, 0.1)] {
            let cfg = HashConfig { cell_pixel_bits: pixel_bits, max_cell_bins: cell_bins, candidates: cands, min_vote_ratio: ratio, ..Default::default() };
            let hm = GpuHashShapeMatcher::new(ctx(), &ts, cfg).unwrap();
            let (hits, st) = hm.match_pyramid_with_stats(slice::from_ref(&scene)).unwrap();
            let hash: Vec<ShapeMatch> = hits.into_iter().map(|(_, m)| m).collect();
            let (mut found, mut same) = (0, 0);
            for p in &planted {
                let Some(b) = best_near(&all, p.x, p.y, 8.0) else { continue };
                found += 1;
                same += best_near(&hash, p.x, p.y, 8.0).is_some_and(|h| (h.variant, h.template, h.x, h.y) == (b.variant, b.template, b.x, b.y)) as usize;
            }
            let per = |v: u64| v as f64 / st.active_windows.max(1) as f64;
            eprintln!(
                "pixel_bits {pixel_bits} cell_bins {cell_bins} cands {cands} ratio {ratio}: same best {same}/{found}, hits {}/{}; per active window: tables {:.0} lookups {:.0} votes {:.0} eligible {:.1}; active {}/{} overflow {}",
                hash.len(),
                all.len(),
                per(st.tables),
                per(st.lookups),
                per(st.votes),
                per(st.eligible),
                st.active_windows,
                st.windows,
                st.overflow_windows
            );
        }
    }

    #[test]
    #[ignore = "measurement probe: work counters and agreement on the bench fixture frame"]
    /// `PROBE_SHAPES` = synthetic marks (x 19 templates, default 27), `PROBE_VERBOSE` = print
    /// each planted instance's best hits.
    fn probe_vote_parameters_on_bench_frame() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/synth/bench/clip_0000/frames/000000.png");
        let Ok(frame) = image::open(&path) else { return eprintln!("no fixture frame at {}", path.display()) };
        let gray = frame.to_luma8();
        let mut scene = image::imageops::resize(&gray, 960, 540, image::imageops::FilterType::Triangle);
        let mut rng = Rng::new(17);
        let shapes = env::var("PROBE_SHAPES").ok().and_then(|v| v.parse().ok()).unwrap_or(27);
        let marks: Vec<Mark> = (0..shapes).map(|_| Mark::random(&mut rng)).collect();
        let sets: Vec<Vec<EdgeTemplate>> = marks.iter().map(|m| m.templates(90.0)).collect();
        let mut planted = Vec::new();
        for i in 0..12 {
            let v = rng.below(27.min(marks.len()));
            let tpl = &sets[v][rng.below(sets[v].len())];
            let (x, y) = (80.0 + (i % 6) as f64 * 150.0 + rng.range(-10.0, 10.0), 110.0 + (i / 6) as f64 * 280.0 + rng.range(-10.0, 10.0));
            plant(&mut scene, &marks[v], &tpl.to_frame(x, y));
            planted.push(Planted { variant: v, x, y });
        }
        let ts: Vec<(usize, &[EdgeTemplate])> = sets.iter().enumerate().map(|(v, s)| (v, s.as_slice())).collect();
        let all = brute(&ts).match_image(&scene).unwrap();
        for (pixel_bits, cell_bins, bucket, cands) in [(5, 8, 2.0, 32), (8, 8, 2.0, 32), (5, 7, 2.0, 32), (5, 6, 2.0, 32), (5, 5, 2.0, 32), (4, 5, 2.0, 32)] {
            let cfg = HashConfig { cell_pixel_bits: pixel_bits, max_cell_bins: cell_bins, target_bucket: bucket, candidates: cands, ..Default::default() };
            let hm = GpuHashShapeMatcher::new(ctx(), &ts, cfg).unwrap();
            let (hits, st) = hm.match_pyramid_with_stats(slice::from_ref(&scene)).unwrap();
            let hash: Vec<ShapeMatch> = hits.into_iter().map(|(_, m)| m).collect();
            let (mut found, mut same, mut close) = (0, 0, 0);
            for p in &planted {
                let Some(b) = best_near(&all, p.x, p.y, 8.0) else { continue };
                found += 1;
                let h = best_near(&hash, p.x, p.y, 8.0);
                same += h.is_some_and(|h| (h.variant, h.template, h.x, h.y) == (b.variant, b.template, b.x, b.y)) as usize;
                close += h.is_some_and(|h| h.score >= 0.95 * b.score) as usize;
                if env::var("PROBE_VERBOSE").is_ok() {
                    let planted_b = best_near(&all.iter().filter(|m| m.variant == p.variant).copied().collect::<Vec<_>>(), p.x, p.y, 8.0);
                    let planted_h = best_near(&hash.iter().filter(|m| m.variant == p.variant).copied().collect::<Vec<_>>(), p.x, p.y, 8.0);
                    eprintln!("  v{}: brute best {:?} / planted variant {:?}; hash best {:?} / planted variant {:?}", p.variant, (b.variant, b.template, b.score), planted_b.map(|m| (m.template, m.score)), h.map(|m| (m.variant, m.template, m.score)), planted_h.map(|m| (m.template, m.score)));
                }
            }
            let per = |v: u64| v as f64 / st.active_windows.max(1) as f64;
            eprintln!(
                "pixel_bits {pixel_bits} cell_bins {cell_bins} bucket {bucket} cands {cands} (K {}, {} tables): same best {same}/{found}, within 5% {close}, hits {}/{}; per active window: tables {:.0} lookups {:.0} votes {:.0} eligible {:.1}; active {}/{} overflow {}",
                hm.stats().key_cells,
                hm.stats().tables,
                hash.len(),
                all.len(),
                per(st.tables),
                per(st.lookups),
                per(st.votes),
                per(st.eligible),
                st.active_windows,
                st.windows,
                st.overflow_windows
            );
        }
    }
}

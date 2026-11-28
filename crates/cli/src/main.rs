//! `brandmask` command-line tool.

mod bg_ignore;
mod classify;
mod compose;
mod inputs;
mod npz;
mod seg_pack;
mod seg_crops;
mod segment;
mod two_stage;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};

use brandmask_classify::levels::{DEFAULT_BRANDS_CSV, DEFAULT_GROUPS_FILE};
use brandmask_classify::{Level, DEFAULT_MODEL_DIR};
use brandmask_core::ids::VariantId;
use brandmask_core::video::SourceOptions;
use brandmask_eval::seg::{evaluate_footage, evaluate_segmentation};
use brandmask_eval::{evaluate, EvalConfig};
use brandmask_library::Library;
use brandmask_policy::Profile;
use brandmask_segment::SegmentConfig;
use brandmask_synth::background::{Background, FrameDirBackground, ProceduralBackground};
use brandmask_synth::proc_logo::{alpha_mask, procedural_logo, write_procedural_sources};
use brandmask_synth::movie::{assign as assign_movie, load_movies};
use brandmask_synth::{run_synth, ClipBackground, SynthConfig, SynthTemplate};

use crate::classify::ClassifyOptions;
use crate::inputs::resolve_inputs;
use brandmask_engine::{EngineOptions, TrackMode, TrackModel};

#[derive(Parser)]
#[command(name = "brandmask", version, about = "Detect and mask known brand logos in video (classical CV)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Fetch reference logos (Wikimedia Commons). Disabled until data/brands.csv is approved.
    FetchLogos {
        #[arg(long, default_value = "data/brands.csv")]
        brands: PathBuf,
        #[arg(long, default_value = "data/brands")]
        out: PathBuf,
    },
    /// Write procedural stand-in logos (generic shapes, not real marks) as a source tree.
    SynthLogos {
        #[arg(long, default_value = "data/test_brands")]
        out: PathBuf,
        #[arg(long, default_value_t = 12)]
        n: usize,
        #[arg(long, default_value_t = 7)]
        seed: u64,
    },
    /// Generate synthetic clips with exact ground-truth masks.
    Synth {
        #[arg(long, default_value = "data/library_built")]
        library: PathBuf,
        #[arg(long, default_value = "data/synth")]
        out: PathBuf,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 50)]
        clips: usize,
        #[arg(long, default_value_t = 60)]
        frames: usize,
        #[arg(long, default_value_t = 2560)]
        width: u32,
        #[arg(long, default_value_t = 1440)]
        height: u32,
        /// Directory of background clips (each a sub-dir of PNG frames). Default: procedural.
        #[arg(long)]
        backgrounds: Option<PathBuf>,
        /// Number of procedural distractor logos (not in the library).
        #[arg(long, default_value_t = 8)]
        distractors: usize,
        /// Most distractor logos placed per clip.
        #[arg(long, default_value_t = 2)]
        distractors_max: usize,
        /// Skip generated colour variants (mono/inverted/...) as foreground logos.
        #[arg(long)]
        primary_only: bool,
        /// Share of flat logos (the rest split evenly between cylinder and cloth).
        #[arg(long, default_value_t = 0.6)]
        p_flat: f64,
        /// Smallest logo (longest template side, px).
        #[arg(long, default_value_t = 20.0)]
        min_px: f64,
        /// Movie list (TSV name, source, duration_s; brandmask_synth::movie): backgrounds are
        /// streamed when the clips are used, only the overlay is written (overlay/, no frames/).
        #[arg(long, conflicts_with = "backgrounds")]
        movies: Option<PathBuf>,
    },
    /// Stage-1 segmenter ("this is branding" pixels) over frame dirs: masks, maps, segments.
    Segment {
        /// Synth root (clip_*/frames), dir of clip dirs of PNG frames, or one PNG frame dir.
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Probability threshold for the mask.
        #[arg(long, default_value_t = 0.5)]
        threshold: f32,
        /// Mask pixels within this many net pixels (1/4 of 2560x1440 scale) join one segment.
        #[arg(long, default_value_t = 1)]
        merge_px: u32,
        /// Smallest segment (full-frame px).
        #[arg(long, default_value_t = 64.0)]
        min_area: f64,
        /// Also write the net-resolution probability map and mask.
        #[arg(long)]
        maps: bool,
        /// Skip the full-resolution (upsampled) masks.
        #[arg(long)]
        no_full: bool,
        /// Every n-th frame only.
        #[arg(long, default_value_t = 1)]
        every: usize,
        /// First n clips only (0 = all).
        #[arg(long, default_value_t = 0)]
        max_clips: usize,
    },
    /// One overlay clip (synth --movies) composed in memory with its streamed movie frames,
    /// as YUV4MPEG2 (4:4:4, BT.709 full range) on stdout; pipe into `run2 --input -`.
    Compose {
        /// The clip dir (clip.json, overlay/, labels.jsonl).
        #[arg(long)]
        clip: PathBuf,
        #[arg(long, default_value_t = 30.0)]
        fps: f64,
    },
    /// Real branding in the movie backgrounds of overlay clips (synth --movies): the background
    /// frames alone go through run2; what it masks becomes gt_ignore/ (seg-pack: "ignore",
    /// seg-crops: skipped).
    BgIgnore {
        /// Synth roots with overlay clips.
        #[arg(long, num_args = 1.., required = true)]
        sets: Vec<PathBuf>,
        #[command(flatten)]
        cls: ClassifierArgs,
    },
    /// Training packs for the stage-1 segmenter (ml/train_segmenter.py): 640x360 PNGs of frames
    /// and branding coverage, concatenated per set.
    SegPack {
        #[arg(long)]
        out: PathBuf,
        /// NAME=SYNTHDIR entries (sets with gt_dist).
        #[arg(long, num_args = 1..)]
        sets: Vec<String>,
        /// Also pack the instance map (validation sets).
        #[arg(long)]
        inst: bool,
        #[arg(long, default_value_t = 0)]
        max_clips: usize,
        /// Delete the packed clips' image dirs (frames, gt_*) once the pack is verified
        /// (training sets only).
        #[arg(long)]
        prune: bool,
    },
    /// Stage-2 crops of the stage-1 segmenter's actual output (segmenter + fragment merge as in
    /// run2): one shard of 128 px crops per clip, labelled from ground truth (ml/cls_pack.py format).
    SegCrops {
        /// Shard root: <out>/<NAME>/clip_NNNN.npz.
        #[arg(long)]
        out: PathBuf,
        /// NAME=SYNTHDIR[:test] synth sets (`:test` sets are never pruned).
        #[arg(long, num_args = 1..)]
        sets: Vec<String>,
        /// NAME=DIR logo-free footage: DIR holds clip dirs of PNG frames (all segments are not branding).
        #[arg(long, num_args = 1..)]
        footage: Vec<String>,
        /// Library whose library.json gives the variant indices.
        #[arg(long, default_value = "data/library_bench")]
        library: PathBuf,
        /// Background clips used in training (for the shards' `bg` flag).
        #[arg(long, default_value = "data/footage/frames_train")]
        frames_train: PathBuf,
        /// Stage-1 probability threshold (as run2).
        #[arg(long, default_value_t = 0.5)]
        seg_threshold: f32,
        /// Fragment merge gap, fraction of the height (keep equal to run2's --merge-gap; 0 = off).
        #[arg(long, default_value_t = 0.0)]
        merge_gap: f32,
        /// Footage: every n-th frame.
        #[arg(long, default_value_t = 1)]
        footage_every: usize,
        /// First n clips per set (0 = all).
        #[arg(long, default_value_t = 0)]
        max_clips: usize,
        /// Delete training clips' image dirs once their shard is written and verified.
        #[arg(long)]
        prune: bool,
    },
    /// Class-agnostic mask metrics (pixel P/R/IoU vs gt_sil, instance coverage recall), or
    /// false-positive segments on logo-free footage (--footage); writes seg_metrics.md/json.
    SegEval {
        /// Synth root with ground truth (not needed with --footage).
        #[arg(long)]
        gt: Option<PathBuf>,
        /// Prediction root: <clip>/masks/NNNNNN.png (+ segments.jsonl).
        #[arg(long)]
        pred: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        footage: bool,
        /// Title of the markdown section.
        #[arg(long, default_value = "seg-eval")]
        title: String,
    },
    /// Evaluate a run against synth ground truth; writes metrics.md/json and previews.
    Eval {
        #[arg(long, default_value = "data/synth")]
        gt: PathBuf,
        #[arg(long)]
        pred: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 4)]
        previews: usize,
    },
    /// The two-stage pipeline: stage-1 segmenter every frame, stage-2 classifier on new and
    /// stale tracks, policy, GPU masks and fills (no keyframes, no template library).
    Run2 {
        /// A synth root (clip_* dirs), a PNG frame dir, a video file, or - with --raw.
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Policy profile (TOML); default masks everything branded.
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long, default_value_t = 30.0)]
        fps: f64,
        /// Write only masks (no filled frames).
        #[arg(long)]
        masks_only: bool,
        /// Write masked.mp4 instead of PNG frames.
        #[arg(long)]
        video: bool,
        #[arg(long)]
        force: bool,
        /// Stage-1 probability threshold.
        #[arg(long, default_value_t = 0.5)]
        seg_threshold: f32,
        /// Stage-1 mask pixels within this many net pixels (1/4 scale) join one segment.
        #[arg(long, default_value_t = 1)]
        seg_merge_px: u32,
        /// Re-classify a track after this many frames.
        #[arg(long, default_value_t = 15)]
        reclassify_every: usize,
        /// Merge segments closer than this fraction of their height (pieces of one logo; 0 = off).
        /// Off by default: on the demo clips 0.5 merged neighbouring logos and lost recall
        /// (50.3% -> 41.7%) and correct brand matches (449 -> 371).
        #[arg(long, default_value_t = 0.0)]
        merge_gap: f32,
        /// Most crops classified per frame (new tracks first; the rest wait).
        #[arg(long, default_value_t = 16)]
        max_classify: usize,
        /// Keep only each frame's N segments with the highest peak probability; the rest are dropped,
        /// not deferred (0 = keep all). The closed-loop model's operating point was measured with 8.
        #[arg(long, default_value_t = 0)]
        top_segments: usize,
        /// Masked pieces with the same verdict at most this x their short side apart share one
        /// hull (letters of a wordmark; 0 = one hull per segment).
        #[arg(long, default_value_t = 0.6)]
        group_gap: f64,
        /// The hull is filled except where it is farther than this x the logo's short side from
        /// the segment's pixels (occluded parts are cut out); 0 = hug the segment (old behaviour).
        #[arg(long, default_value_t = 0.35)]
        hull_fill: f64,
        /// Frames a masked logo the segmenter misses keeps its mask, moved by block matching
        /// against the previous frame (0 = off).
        #[arg(long, default_value_t = 3)]
        carry_frames: usize,
        /// Carry only if the best block match's mean absolute difference (0-255) is at most this.
        #[arg(long, default_value_t = 20.0)]
        carry_max_mad: f32,
        /// Frames a masked track stays masked after its decision flips (0 = off).
        #[arg(long, default_value_t = 2)]
        mask_hold: usize,
        /// Carry only tracks masked in at least this many consecutive frames (flow modes: lock
        /// them).
        #[arg(long, default_value_t = 3)]
        carry_min_streak: usize,
        /// How masked logos are followed: region / region-kp (optical flow; locked tracks stay
        /// masked until they leave the frame), auto (region-kp, region while over
        /// --frame-budget-ms) or block (block-matched carry for --carry-frames, re-classified).
        #[arg(long, value_enum, default_value_t = TrackMode::RegionKp)]
        track: TrackMode,
        /// Motion model of the flow modes. Affine by default: on the long synth sets it had the
        /// best recall and mask stability and the cheapest fit (reports/flow_run2.md).
        #[arg(long, value_enum, default_value_t = TrackModel::Affine)]
        track_model: TrackModel,
        /// Frame-time budget for --track auto (ms).
        #[arg(long, default_value_t = 33.3)]
        frame_budget_ms: f64,
        /// A locked logo the segmenter misses is dropped after this many frames of untrusted flow
        /// since the segmenter last saw it.
        #[arg(long, default_value_t = 5)]
        track_lost: usize,
        /// Flow modes: re-classify a locked logo every this many frames while the segmenter sees it
        /// (0 = never); --lock-unlock-strikes "not branding" verdicts in a row unlock it.
        #[arg(long, default_value_t = 5)]
        lock_recheck: usize,
        #[arg(long, default_value_t = 2)]
        lock_unlock_strikes: usize,
        /// Re-classify a track whose latest verdict is unknown branding every this many frames (such
        /// tracks are never locked and their verdict is never carried).
        #[arg(long, default_value_t = 1)]
        unknown_reclassify: usize,
        /// Forget every track, locked ones included, at a scene cut (a jump in the block-matched
        /// change between frames).
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        scene_cuts: bool,
        /// Segmenter export to load at run time (segmenter.safetensors + segmenter.json, arch s1)
        /// instead of the one compiled in.
        #[arg(long)]
        segmenter: Option<PathBuf>,
        /// Frame-time target (ms, 8-33) for the frame-time controller, which adjusts the classifier
        /// budget (4-16 crops per frame, replacing --max-classify) and, at 4, processes every other
        /// frame (the browser's controller; 0 = off).
        #[arg(long, default_value_t = 0.0)]
        frame_target_ms: f64,
        #[command(flatten)]
        cls: ClassifierArgs,
    },
    /// Stage-2 classifier on boxes of one image: decision at the chosen level, top brands and
    /// groups (debugging).
    ClassifyCrops {
        #[arg(long)]
        image: PathBuf,
        /// Box in frame px, x0,y0,x1,y1 (repeatable).
        #[arg(long = "box")]
        boxes: Vec<String>,
        /// Also classify the instance boxes of a synth frame (its clip's labels.jsonl).
        #[arg(long)]
        labels: bool,
        /// Write the 48 px model-input crops here as PNGs (local debugging only).
        #[arg(long)]
        crops_out: Option<PathBuf>,
        #[command(flatten)]
        cls: ClassifierArgs,
    },
    /// Stage-2 accuracy parity with the Python evaluation on the test-crop fixture
    /// (scripts/cls_parity_fixture.sh): brand top-1 per level from the Python model inputs and
    /// from our GPU crops of the synth frames.
    ClassifyEval {
        /// Fixture directory (parity.json + parity.safetensors).
        #[arg(long)]
        fixture: PathBuf,
        /// Synth clips of the fixture's set (default data/synth/<set>).
        #[arg(long)]
        synth: Option<PathBuf>,
        /// First N crops (0 = all).
        #[arg(long, default_value_t = 0)]
        n: usize,
        /// Levels to score, comma-separated.
        #[arg(long, value_delimiter = ',', default_value = "variant,design,brand,company,custom")]
        levels: Vec<Level>,
        #[command(flatten)]
        cls: ClassifierArgs,
    },
}

/// Stage-2 classifier model and classification level.
#[derive(clap::Args)]
struct ClassifierArgs {
    /// Student + head export (student_arch.json, student.safetensors, head.json, head.safetensors).
    #[arg(long, default_value = DEFAULT_MODEL_DIR)]
    model: PathBuf,
    /// Classification level: variant, design, brand, company (data/brands.csv) or custom (--groups).
    #[arg(long, default_value = "brand")]
    level: Level,
    #[arg(long, default_value = DEFAULT_BRANDS_CSV)]
    brands_csv: PathBuf,
    /// Custom brand groups (TOML) for --level custom.
    #[arg(long, default_value = DEFAULT_GROUPS_FILE)]
    groups: PathBuf,
    /// Reject threshold on the decided group's probability (default: the head's calibrated one).
    /// Not used when the head sets not_branding_bias (the biased argmax decides).
    #[arg(long)]
    threshold: Option<f32>,
    /// A crop that is not an accepted group counts as unknown branding (masked by default) when
    /// 1 - P(not branding) is at least this (default: the head's `branding_mass`, off when the head
    /// sets not_branding_bias; > 1 = off).
    #[arg(long)]
    branding_mass: Option<f32>,
}

impl ClassifierArgs {
    fn options(self) -> ClassifyOptions {
        ClassifyOptions { model: self.model, level: self.level, brands_csv: self.brands_csv, groups: self.groups, threshold: self.threshold, branding_mass: self.branding_mass }
    }
}

fn stamp(msg: &str) {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    println!("[{t}] {msg}");
}

fn background_dirs(root: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = fs::read_dir(root)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect();
    v.sort();
    if v.is_empty() {
        bail!("no background clip dirs in {}", root.display());
    }
    Ok(v)
}

#[allow(clippy::too_many_arguments)]
fn cmd_synth(library: &Path, out: &Path, seed: u64, clips: usize, frames: usize, width: u32, height: u32, backgrounds: Option<PathBuf>, movies: Option<PathBuf>, distractors: usize, distractors_max: usize, primary_only: bool, p_flat: f64, min_px: f64) -> Result<()> {
    let lib = Library::load(library)?;
    let templates: Vec<SynthTemplate> = lib
        .entries
        .iter()
        .filter(|e| !primary_only || !e.info.kind.is_generated())
        .map(|e| SynthTemplate::new(e.template.id.clone(), e.template.rgba.clone(), e.template.silhouette.clone(), e.template.hull_override.as_ref()))
        .collect();
    if templates.is_empty() {
        bail!("library {} is empty", library.display());
    }
    let dist: Vec<SynthTemplate> = (0..distractors)
        .map(|i| {
            let img = procedural_logo(0xD15_0000 + i as u64);
            let sil = alpha_mask(&img);
            SynthTemplate::new(VariantId::new(format!("distractor-{i}"), "x"), img, sil, None)
        })
        .collect();
    let cfg = SynthConfig { seed, clips, frames, width, height, distractors_max, p_flat, min_px, ..Default::default() };
    let bg_dirs = backgrounds.as_deref().map(background_dirs).transpose()?;
    let movie_list = movies.as_deref().map(load_movies).transpose()?;
    let list_name = movies.as_deref().and_then(|p| p.file_stem()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    if let Some(m) = &movie_list {
        stamp(&format!("movie backgrounds: {} movies from {} (streamed at use; only overlays are written)", m.len(), list_name));
    }
    let bg_for = |clip: usize| -> Result<ClipBackground> {
        if let Some(m) = &movie_list {
            return Ok(ClipBackground::Movie(assign_movie(m, &list_name, seed, clip, frames, cfg.fps)));
        }
        let b: Box<dyn Background> = match &bg_dirs {
            Some(d) => Box::new(FrameDirBackground::open(&d[clip % d.len()])?),
            None => Box::new(ProceduralBackground::new(seed.wrapping_mul(7919).wrapping_add(clip as u64), width, height)),
        };
        Ok(ClipBackground::Frames(b))
    };
    stamp(&format!("synth: {} clips x {} frames at {}x{}, {} library templates, {} distractors -> {}", clips, frames, width, height, templates.len(), dist.len(), out.display()));
    run_synth(&cfg, &templates, &dist, &bg_for, out, &mut |m| stamp(m))?;
    stamp("synth done");
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::FetchLogos { brands, out } => {
            bail!(
                "fetch-logos is disabled until the brand list is approved.\n\
                 After approval it will read {} and write {}/<brand>/<variant>/{{ref.svg, meta.toml}} \
                 from the Wikimedia Commons API (see scripts/fetch_logos.sh). \
                 Use `brandmask synth-logos` for procedural stand-ins meanwhile.",
                brands.display(),
                out.display()
            )
        }
        Cmd::SynthLogos { out, n, seed } => {
            let names = write_procedural_sources(&out, n, seed)?;
            stamp(&format!("wrote {} procedural logos to {}", names.len(), out.display()));
            Ok(())
        }
        Cmd::Synth { library, out, seed, clips, frames, width, height, backgrounds, distractors, distractors_max, primary_only, p_flat, min_px, movies } => cmd_synth(&library, &out, seed, clips, frames, width, height, backgrounds, movies, distractors, distractors_max, primary_only, p_flat, min_px),
        Cmd::Segment { input, out, threshold, merge_px, min_area, maps, no_full, every, max_clips } => {
            let cfg = SegmentConfig { threshold, merge_px, min_area_px: min_area };
            segment::cmd_segment(&input, &out, cfg, maps, !no_full, every, max_clips, &mut |m| stamp(m))
        }
        Cmd::BgIgnore { sets, cls } => {
            let mut classify = cls.options();
            classify.threshold = classify.threshold.or(Some(bg_ignore::IGNORE_THRESHOLD));
            classify.branding_mass = classify.branding_mass.or(Some(2.0));
            let opts = two_stage::TwoStageOptions {
                fps: 30.0,
                source: SourceOptions::default(),
                write_frames: false,
                video_out: false,
                force: true,
                classify,
                segmenter: None,
                engine: EngineOptions {
                    segment: brandmask_segment::SegmentConfig::default(),
                    reclassify_every: 15,
                    match_iou: 0.3,
                    max_missing: 5,
                    margin_frac: 0.04,
                    merge_gap_frac: 0.0,
                    max_classify_per_frame: 16,
                    top_segments: 0,
                    // run2's mask shapes; no carry-forward or decision hold (single short clips)
                    group_gap_frac: 0.6,
                    hull_fill_frac: 0.35,
                    carry_frames: 0,
                    carry_max_mad: 20.0,
                    mask_hold: 0,
                    carry_min_streak: 3,
                    track_mode: TrackMode::Block,
                    track_model: TrackModel::Homography,
                    frame_budget_ms: 33.3,
                    track_lost: 5,
                    lock_recheck: 0,
                    lock_unlock_strikes: 2,
                    unknown_reclassify: 15,
                    scene_cuts: false,
                    frame_target_ms: None,
                },
            };
            let models = two_stage::TwoStageModels::load(&opts, &mut |m| stamp(m))?;
            bg_ignore::cmd_bg_ignore(&sets, &models, &opts, &mut |m| stamp(m))
        }
        Cmd::Compose { clip, fps } => compose::cmd_compose(&clip, fps, &mut |m| eprintln!("{m}")),
        Cmd::SegPack { out, sets, inst, max_clips, prune } => seg_pack::cmd_seg_pack(&out, &sets, inst, max_clips, prune, &mut |m| stamp(m)),
        Cmd::SegCrops { out, sets, footage, library, frames_train, seg_threshold, merge_gap, footage_every, max_clips, prune } => {
            let opts = seg_crops::SegCropOptions {
                segment: SegmentConfig { threshold: seg_threshold, ..Default::default() },
                merge_gap_frac: merge_gap,
                library,
                frames_train,
                footage_every,
                max_clips,
                prune,
            };
            seg_crops::cmd_seg_crops(&out, &sets, &footage, &opts, &mut |m| stamp(m))
        }
        Cmd::SegEval { gt, pred, out, footage, title } => {
            fs::create_dir_all(&out)?;
            let md = if footage {
                let rep = evaluate_footage(&pred)?;
                fs::write(out.join("seg_metrics.json"), serde_json::to_vec_pretty(&rep)?)?;
                rep.markdown(&title)
            } else {
                let gt = gt.context("--gt is required without --footage")?;
                let rep = evaluate_segmentation(&gt, &pred)?;
                fs::write(out.join("seg_metrics.json"), serde_json::to_vec_pretty(&rep)?)?;
                rep.markdown(&title)
            };
            fs::write(out.join("seg_metrics.md"), &md)?;
            println!("{md}");
            Ok(())
        }
        Cmd::Eval { gt, pred, out, previews } => {
            let rep = evaluate(&gt, &pred, &out, &EvalConfig { previews, ..Default::default() })?;
            println!("{}", rep.markdown());
            stamp(&format!("metrics -> {}, previews -> {}", out.join("metrics.md").display(), out.join("previews").display()));
            Ok(())
        }
        Cmd::Run2 { input, out, profile, fps, masks_only, video, force, seg_threshold, seg_merge_px, reclassify_every, merge_gap, max_classify, top_segments, group_gap, hull_fill, carry_frames, carry_max_mad, mask_hold, carry_min_streak, track, track_model, frame_budget_ms, track_lost, lock_recheck, lock_unlock_strikes, unknown_reclassify, scene_cuts, segmenter, frame_target_ms, cls } => {
            let profile = match profile {
                Some(p) => Profile::load(&p)?,
                None => Profile::default(),
            };
            let opts = two_stage::TwoStageOptions {
                fps,
                source: SourceOptions::default(),
                write_frames: !masks_only,
                video_out: video,
                force,
                classify: cls.options(),
                segmenter,
                engine: EngineOptions {
                    segment: brandmask_segment::SegmentConfig { threshold: seg_threshold, merge_px: seg_merge_px, ..Default::default() },
                    reclassify_every,
                    match_iou: 0.3,
                    max_missing: 5,
                    margin_frac: 0.04,
                    merge_gap_frac: merge_gap,
                    max_classify_per_frame: max_classify,
                    top_segments,
                    group_gap_frac: group_gap,
                    hull_fill_frac: hull_fill,
                    carry_frames,
                    carry_max_mad,
                    mask_hold,
                    carry_min_streak,
                    track_mode: track,
                    track_model,
                    frame_budget_ms,
                    track_lost,
                    lock_recheck,
                    lock_unlock_strikes,
                    unknown_reclassify,
                    scene_cuts,
                    frame_target_ms: (frame_target_ms > 0.0).then_some(frame_target_ms),
                },
            };
            let inputs = resolve_inputs(&input, &out)?;
            let pending: Vec<_> = inputs.iter().filter(|(_, o)| force || !o.join("DONE").exists()).collect();
            if pending.is_empty() {
                stamp("run2: every input already done");
                return Ok(());
            }
            let models = two_stage::TwoStageModels::load(&opts, &mut |m| stamp(m))?;
            for (inp, o) in pending {
                two_stage::run_two_stage(&models, inp, o, &profile, &opts, &mut |m| stamp(m))?;
            }
            Ok(())
        }
        Cmd::ClassifyCrops { image, boxes, labels, crops_out, cls } => classify::cmd_classify_crops(&image, &boxes, labels, &cls.options(), crops_out.as_deref()),
        Cmd::ClassifyEval { fixture, synth, n, levels, cls } => classify::cmd_classify_eval(&fixture, synth.as_deref(), n, &levels, &cls.options(), &mut |m| stamp(m)),
    }
}

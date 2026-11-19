//! `brandmask` command-line tool.

mod bg_ignore;
mod calibrate;
mod classify;
mod compose;
mod cue_maps;
mod npz;
mod prune;
mod run;
mod seg_pack;
mod seg_crops;
mod segment;
mod trace_frame;
mod two_stage;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use image::{Rgb, RgbImage};

use brandmask_classify::levels::{DEFAULT_BRANDS_CSV, DEFAULT_GROUPS_FILE};
use brandmask_classify::{Level, DEFAULT_MODEL_DIR};
use brandmask_core::geom::{pt, Pt};
use brandmask_core::ids::VariantId;
use brandmask_core::frame::{YuvMatrix, YuvRange};
use brandmask_core::raster::to_gray;
use brandmask_core::video::{RawSpec, SourceOptions};
use brandmask_core::warp::Warp;
use brandmask_detect::calibration::ScoreCalibration;
use brandmask_detect::proposal::{Heatmap, ProposalModel, NATIVE_W};
use brandmask_detect::{default_extractor_name, library_extractor_by_name, DetectorConfig};
use brandmask_eval::seg::{evaluate_footage, evaluate_segmentation};
use brandmask_eval::{evaluate, EvalConfig};
use brandmask_gpu::{GpuContext, GpuFrameOps, GpuMasker};
use brandmask_library::build::write_manifest;
use brandmask_library::contact_sheet::write_contact_sheet;
use brandmask_library::edges::EdgeConfig;
use brandmask_library::raster_ref::RasterOptions;
use brandmask_library::{build_library, BuildOptions, Library};
use brandmask_mask::{region_geometry, template_hulls, HullConfig, RegionConfig};
use brandmask_policy::Profile;
use brandmask_segment::SegmentConfig;
use brandmask_synth::background::{Background, FrameDirBackground, ProceduralBackground};
use brandmask_synth::proc_logo::{alpha_mask, procedural_logo, write_procedural_sources};
use brandmask_synth::movie::{assign as assign_movie, load_movies};
use brandmask_synth::{run_synth, ClipBackground, SynthConfig, SynthTemplate};

use crate::classify::ClassifyOptions;
use crate::run::{make_detector, resolve_inputs, RunOptions, Runner};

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
    /// Build the logo library: templates, variants, ASIFT feature index, edge templates, contact sheet.
    BuildLibrary {
        #[arg(long, default_value = "data/brands")]
        src: PathBuf,
        #[arg(long, default_value = "data/library_built")]
        out: PathBuf,
        /// Feature extractor (orb-lite).
        #[arg(long)]
        extractor: Option<String>,
        /// Skip keypoint features (templates, texture routing and edge templates only).
        #[arg(long)]
        no_features: bool,
        #[arg(long)]
        force: bool,
        #[arg(long, default_value_t = 800)]
        max_side: u32,
        /// In-plane rotation step (degrees) of the shape matcher's edge templates.
        #[arg(long, default_value_t = 10.0)]
        shape_rot_step: f64,
        /// Shape templates cover rotations within +-this many degrees of upright (180 = all).
        #[arg(long, default_value_t = 90.0)]
        shape_max_rot: f64,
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
    /// Detect, track and mask logos in a video, PNG frame dir, y4m / raw frames, or a synth root.
    #[command(after_help = "Raw input examples:\n  \
        ffmpeg -i in.mkv -f rawvideo -pix_fmt nv12 - | brandmask run --input - --raw 2560x1440:nv12:30 --out out\n  \
        ffmpeg -i in.mkv -f yuv4mpegpipe - | brandmask run --input - --out out\n  \
        brandmask run --input clip.nv12 --raw 2560x1440:nv12:30 --out out\n  \
        brandmask run --input clip.y4m --out out")]
    Run {
        #[arg(long, default_value = "data/library_built")]
        library: PathBuf,
        /// A synth root (clip_*/frames), a PNG frame dir, a .y4m file (YUV4MPEG2), a file of
        /// headerless raw frames (with --raw), any other video file (decoded by ffmpeg,
        /// passing YUV through), or `-` for stdin (raw frames with --raw, else YUV4MPEG2).
        #[arg(long)]
        input: PathBuf,
        /// Headerless raw frames: WxH:format[:fps], e.g. 2560x1440:nv12:30. Formats: rgb24,
        /// bgr24, rgba, bgra, gray, nv12, i420 (yuv420p), i444 (yuv444p); tightly packed,
        /// planes back to back. Without fps, --fps applies.
        #[arg(long, value_name = "WxH:FORMAT[:FPS]")]
        raw: Option<RawSpec>,
        /// YUV -> RGB matrix for YUV input (bt601 | bt709). Default: the stream's tag (ffmpeg
        /// inputs), else bt709 above 576 rows, bt601 below.
        #[arg(long)]
        yuv_matrix: Option<YuvMatrix>,
        /// YUV range (limited | full). Default: the stream's tag / y4m XCOLORRANGE, else limited.
        #[arg(long)]
        yuv_range: Option<YuvRange>,
        /// Have ffmpeg convert video files to rgb24 on the CPU instead of passing YUV
        /// through to the GPU converter.
        #[arg(long)]
        ffmpeg_rgb: bool,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long)]
        extractor: Option<String>,
        #[arg(long, default_value_t = 5)]
        keyframe_every: usize,
        /// Branding-region proposal model (data/models/proposal_f*.json): matchers only run
        /// in the regions it proposes.
        #[arg(long)]
        proposal: Option<PathBuf>,
        /// Score calibration (calibrate-scores): keypoint and shape scores become comparable
        /// probabilities before NMS and tracking.
        #[arg(long)]
        scores: Option<PathBuf>,
        /// With --scores: drop detections less likely than this to be correct.
        #[arg(long, default_value_t = 0.3)]
        min_confidence: f64,
        /// Detect and track at this longest side (e.g. 1280); masks stay full resolution.
        #[arg(long)]
        work_side: Option<u32>,
        /// Run all stages in sequence on one thread (default: decode, keyframe detection and
        /// writing on their own threads, overlapped; identical output).
        #[arg(long)]
        serial: bool,
        /// Override a detector setting, key=value (repeatable; ablations).
        #[arg(long = "set")]
        set: Vec<String>,
        #[arg(long, default_value_t = 30.0)]
        fps: f64,
        /// Disable occlusion indents (always cover the full hull).
        #[arg(long)]
        no_occlusion: bool,
        /// Only write masks/log (no filled frames).
        #[arg(long)]
        masks_only: bool,
        /// Encode filled frames to masked.mp4 (needs ffmpeg) instead of PNGs.
        #[arg(long)]
        video: bool,
        #[arg(long)]
        force: bool,
    },
    /// Still-image detection (M3): writes an overlay PNG and prints detections.
    DetectImage {
        #[arg(long, default_value = "data/library_built")]
        library: PathBuf,
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        extractor: Option<String>,
    },
    /// Logo-cue planes of the proposal net for every frame of synth clips (for training
    /// `ml/train_proposal.py --cues`): clip/cues/<frame>.png.
    CueMaps {
        /// Synth roots with clip_*/frames.
        roots: Vec<PathBuf>,
        /// Proposal-net downscale factor relative to 2560x1440.
        #[arg(long, default_value_t = 8)]
        factor: u32,
        /// Rewrite existing maps.
        #[arg(long)]
        force: bool,
    },
    /// Branding-region proposal recall on synth clips: share of logo instances whose visible
    /// pixels are >= 90% inside proposed cells, at several proposal-area budgets.
    ProposalEval {
        #[arg(long)]
        model: PathBuf,
        /// Synth root with clip_*/frames, gt_inst.
        #[arg(long)]
        gt: PathBuf,
        /// Proposal-area budgets (fraction of the frame), comma-separated.
        #[arg(long, default_value = "0.03,0.05,0.1,0.2,0.3")]
        budgets: String,
        /// Every n-th frame of each clip.
        #[arg(long, default_value_t = 1)]
        every: usize,
        /// Write 4 previews (frame + proposed regions | heatmap | correct mask) of the frames
        /// with the most missed logos at the detector's threshold to this directory.
        #[arg(long)]
        previews: Option<PathBuf>,
    },
    /// Fit the per-branch score calibration (keypoint vs shape scores -> probability of a
    /// correct detection) on labelled synth clips. Use clips other than the eval set.
    CalibrateScores {
        #[arg(long, default_value = "data/library_built")]
        library: PathBuf,
        /// Synth roots with clip_*/frames + labels.jsonl.
        #[arg(long, num_args = 1.., required = true)]
        gt: Vec<PathBuf>,
        #[arg(long, default_value = "data/models/score_calibration.json")]
        out: PathBuf,
        /// Calibrate the detector as it will run: gated by this proposal model.
        #[arg(long)]
        proposal: Option<PathBuf>,
        /// Every n-th frame of each clip (each is detected as a keyframe).
        #[arg(long, default_value_t = 2)]
        every: usize,
        #[arg(long)]
        extractor: Option<String>,
    },
    /// One keyframe through the pipeline with tracing: every host-side intermediate as an
    /// image, trace.json, and an index.html flowchart of the steps.
    TraceFrame {
        #[arg(long, default_value = "data/library_built")]
        library: PathBuf,
        /// A frame PNG (from a synth clip: its ground truth is shown too).
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        proposal: Option<PathBuf>,
        #[arg(long)]
        scores: Option<PathBuf>,
        #[arg(long)]
        extractor: Option<String>,
    },
    /// Find "hub" index entries (descriptors that keep matching plain background) on
    /// logo-free footage and write a mask that leaves them out of the index.
    PruneIndex {
        #[arg(long, default_value = "data/library_built")]
        library: PathBuf,
        /// Directory of background clips (frame dirs), e.g. data/footage/frames.
        #[arg(long)]
        backgrounds: PathBuf,
        /// Skip the first N clips (keep eval backgrounds out of the pruning).
        #[arg(long, default_value_t = 20)]
        skip_clips: usize,
        #[arg(long, default_value_t = 8)]
        frames_per_clip: usize,
        /// Entries with at least this many background votes are hubs.
        #[arg(long, default_value_t = 4)]
        max_hits: u32,
        /// Never remove more than this fraction of one variant's entries.
        #[arg(long, default_value_t = 0.5)]
        max_frac: f64,
        #[arg(long)]
        extractor: Option<String>,
        /// Output directory (hub_mask.bin is written there).
        #[arg(long)]
        out: PathBuf,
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
        /// Carry only tracks masked in at least this many consecutive frames.
        #[arg(long, default_value_t = 3)]
        carry_min_streak: usize,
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
    #[arg(long)]
    threshold: Option<f32>,
    /// A crop that is not an accepted group counts as unknown branding (masked by default) when
    /// 1 - P(not branding) is at least this (default: the head's `branding_mass`; > 1 = off).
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

fn cmd_build_library(src: &Path, out: &Path, extractor: Option<String>, no_features: bool, force: bool, max_side: u32, shape_rot_step: f64, shape_max_rot: f64) -> Result<()> {
    let edges = EdgeConfig { rot_step_deg: shape_rot_step, max_rot_deg: shape_max_rot, ..Default::default() };
    let opts = BuildOptions { raster: RasterOptions { max_side, ..Default::default() }, edges, force, ..Default::default() };
    let ex = if no_features { None } else { Some(library_extractor_by_name(extractor.as_deref().unwrap_or(default_extractor_name()))?) };
    stamp(&format!("building library {} -> {} (features: {})", src.display(), out.display(), ex.as_ref().map(|e| e.name().to_string()).unwrap_or_else(|| "none".into())));
    let s = build_library(src, out, &opts, ex.as_deref())?;
    for (n, e) in &s.failed {
        stamp(&format!("FAILED {n}: {e}"));
    }
    stamp(&format!("built {}, skipped {} (already done), failed {}", s.built.len(), s.skipped.len(), s.failed.len()));
    write_manifest(out)?;
    let lib = Library::load(out)?;
    write_contact_sheet(&lib, out)?;
    stamp(&format!("contact sheet: {}", out.join("contact_sheet.html").display()));
    Ok(())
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

#[allow(clippy::too_many_arguments)]
fn cmd_run(library: &Path, input: &Path, source: SourceOptions, out: &Path, profile: Option<PathBuf>, extractor: Option<String>, keyframe_every: usize, proposal: Option<&Path>, scores: Option<&Path>, min_confidence: f64, work_side: Option<u32>, serial: bool, set: &[String], fps: f64, no_occlusion: bool, masks_only: bool, video: bool, force: bool) -> Result<()> {
    let lib = Library::load(library)?;
    let profile = match profile {
        Some(p) => Profile::load(&p)?,
        None => Profile::default(),
    };
    let mut detector = make_detector(&lib, extractor.as_deref().unwrap_or(default_extractor_name()), proposal)?;
    if let Some(p) = scores {
        let cal = ScoreCalibration::load(p)?;
        stamp(&format!("score calibration: {} (fitted on {}), min confidence {min_confidence}", p.display(), cal.fitted_on));
        detector.set_calibration(cal);
        detector.cfg.min_confidence = min_confidence;
    }
    for kv in set {
        detector.cfg.set(kv)?;
        stamp(&format!("detector setting {kv}"));
    }
    if !detector.has_keypoint_index() {
        stamp("warning: library has no keypoint features (built with --no-features?); only the shape matcher will run");
    }
    let opts = RunOptions { keyframe_every, fps, occlusion: !no_occlusion, write_frames: !masks_only, video_out: video, force, work_side, pipelined: !serial, source };
    let mut runner = Runner::new(&lib, detector, profile, opts);
    let jobs = resolve_inputs(input, out)?;
    stamp(&format!("run: {} input(s) -> {}", jobs.len(), out.display()));
    for (i, (src, dst)) in jobs.iter().enumerate() {
        stamp(&format!("[{}/{}] {}", i + 1, jobs.len(), src.display()));
        runner.run_clip(src, dst, &mut |m| stamp(m)).with_context(|| format!("processing {}", src.display()))?;
    }
    stamp("run done");
    Ok(())
}

fn cmd_detect_image(library: &Path, image: &Path, out: &Path, extractor: Option<String>) -> Result<()> {
    let lib = Library::load(library)?;
    let det = make_detector(&lib, extractor.as_deref().unwrap_or(default_extractor_name()), None)?;
    let img = image::open(image)?.to_rgb8();
    let gray = to_gray(&img);
    let dets = det.detect(&gray, Some(&img))?;
    let mut overlay: RgbImage = img.clone();
    let rcfg = RegionConfig::default();
    let masker = GpuMasker::new(det.frame_ops().ctx().clone(), rcfg.feather_px as f32);
    let mut jobs = Vec::new();
    for d in &dets {
        let e = &lib.entries[d.variant];
        let hulls = template_hulls(&e.template.silhouette, &HullConfig::default(), e.template.hull_override.as_ref());
        if let Some(g) = region_geometry(&hulls, &d.geometry, img.width(), img.height(), &rcfg) {
            jobs.push(g.job(None, None, 0));
        }
        let c: Pt = d.geometry.map(&pt(e.template.width() / 2.0, e.template.height() / 2.0));
        println!("{} {:?} score={:.1} inliers={} coverage={:.2} model={} centre=({:.0},{:.0})", d.id, d.source, d.score, d.inliers.len(), d.coverage, d.geometry.kind_name(), c.x, c.y);
    }
    let mask = masker.masks_only(img.width(), img.height(), &jobs)?;
    for (x, y, p) in overlay.enumerate_pixels_mut() {
        let a = mask.get_pixel(x, y)[0] as f32 / 255.0 * 0.55;
        *p = Rgb([(p[0] as f32 * (1.0 - a) + 255.0 * a) as u8, (p[1] as f32 * (1.0 - a)) as u8, (p[2] as f32 * (1.0 - a)) as u8]);
    }
    overlay.save(out)?;
    println!("{} detections; overlay -> {}", dets.len(), out.display());
    Ok(())
}

/// Per frame: the heatmap and, per logo instance, its (cell, visible px) pairs and size
/// (sqrt of visible native px); plus the frame path.
type ProposalFrame = (Heatmap, Vec<(Vec<(usize, u32)>, f64)>, PathBuf);

/// Instances of one frame with >= 90% of their visible px inside the region mask.
fn proposal_hits(insts: &[(Vec<(usize, u32)>, f64)], inside: &[bool]) -> Vec<bool> {
    insts
        .iter()
        .map(|(inst, _)| {
            let (on, tot) = inst.iter().fold((0u32, 0u32), |(on, tot), &(c, n)| (on + if inside[c] { n } else { 0 }, tot + n));
            on as f64 >= 0.9 * tot as f64
        })
        .collect()
}

/// frame + proposed region boxes | heatmap | correct mask, each at 1/4 size.
fn proposal_preview(frame: &Path, heat: &Heatmap, thresh: f32, out: &Path) -> Result<()> {
    let rgb = image::open(frame)?.to_rgb8();
    let sil_path = frame.parent().and_then(|d| d.parent()).map(|c| c.join("gt_sil").join(frame.file_name().unwrap())).context("frame path")?;
    let sil = image::open(sil_path)?.to_luma8();
    let (w, h) = (rgb.width() / 4, rgb.height() / 4);
    let small = image::imageops::resize(&rgb, w, h, image::imageops::FilterType::Triangle);
    let mut sheet = RgbImage::new(3 * w + 8, h);
    image::imageops::replace(&mut sheet, &small, 0, 0);
    let k = heat.cell_px / 4.0;
    for r in heat.region_cells(thresh, 1) {
        let (x0, y0, x1, y1) = ((r.0 as f64 * k) as u32, (r.1 as f64 * k) as u32, (((r.2 + 1) as f64 * k) as u32).min(w - 1), (((r.3 + 1) as f64 * k) as u32).min(h - 1));
        for x in x0..=x1 {
            for y in [y0, y1] {
                sheet.put_pixel(x, y, Rgb([255, 40, 40]));
            }
        }
        for y in y0..=y1 {
            for x in [x0, x1] {
                sheet.put_pixel(x, y, Rgb([255, 40, 40]));
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            let (cx, cy) = (((x as f64 / k) as usize).min(heat.grid_w as usize - 1), ((y as f64 / k) as usize).min(heat.grid_h as usize - 1));
            let v = (heat.probs[cy * heat.grid_w as usize + cx] * 255.0) as u8;
            sheet.put_pixel(w + 4 + x, y, Rgb([v, v, v]));
            let m = sil.get_pixel((x * 4).min(sil.width() - 1), (y * 4).min(sil.height() - 1))[0];
            sheet.put_pixel(2 * w + 8 + x, y, Rgb([m, m, m]));
        }
    }
    sheet.save(out)?;
    Ok(())
}
/// Instance-size rows of `proposal-eval` (sqrt of visible native px).
const SIZE_BINS: [(f64, f64); 4] = [(0.0, 40.0), (40.0, 80.0), (80.0, 200.0), (200.0, f64::MAX)];

fn cmd_proposal_eval(model: &Path, gt: &Path, budgets: &str, every: usize, previews: Option<&Path>) -> Result<()> {
    let budgets: Vec<f64> = budgets.split(',').map(|b| b.trim().parse::<f64>()).collect::<Result<_, _>>().context("--budgets")?;
    let gpu = Arc::new(GpuContext::new()?);
    let ops = GpuFrameOps::new(gpu.clone());
    let m = ProposalModel::load(model, gpu)?;
    stamp(&format!("proposal model {} (factor {}, cell {}): GPU matches the PyTorch selftest", model.display(), m.factor, m.cell));
    let mut frames: Vec<ProposalFrame> = Vec::new();
    let mut clips: Vec<PathBuf> = fs::read_dir(gt)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("DONE").exists()).collect();
    clips.sort();
    for clip in &clips {
        let mut names: Vec<PathBuf> = fs::read_dir(clip.join("frames"))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "png")).collect();
        names.sort();
        for f in names.iter().step_by(every.max(1)) {
            let rgb = image::open(f)?.to_rgb8();
            let heat = m.heatmap(&ops, &ops.upload_rgb(&rgb))?;
            let inst = image::open(clip.join("gt_inst").join(f.file_name().unwrap()))?.to_luma8();
            let gw = heat.grid_w as usize;
            let mut per: Vec<Vec<u32>> = Vec::new();
            for (x, y, p) in inst.enumerate_pixels() {
                let k = p[0] as usize;
                if k == 0 {
                    continue;
                }
                if per.len() < k {
                    per.resize(k, vec![0; gw * heat.grid_h as usize]);
                }
                let (cx, cy) = (((x as f64 / heat.cell_px) as usize).min(gw - 1), ((y as f64 / heat.cell_px) as usize).min(heat.grid_h as usize - 1));
                per[k - 1][cy * gw + cx] += 1;
            }
            let native = NATIVE_W / rgb.width() as f64;
            let insts = per
                .into_iter()
                .filter(|c| c.iter().any(|&n| n > 0))
                .map(|c| {
                    let size = (c.iter().sum::<u32>() as f64).sqrt() * native;
                    (c.into_iter().enumerate().filter(|&(_, n)| n > 0).collect(), size)
                })
                .collect();
            frames.push((heat, insts, f.clone()));
        }
    }
    // Thresholds from the dilated-cell quantiles (as in training), recall through the region
    // rectangles the detector actually crops.
    let mut all: Vec<f32> = frames.iter().flat_map(|(h, _, _)| h.dilated(1)).collect();
    all.sort_by(f32::total_cmp);
    let n_inst: usize = frames.iter().map(|(_, i, _)| i.len()).sum();
    let quantile = |b: f64| all[((1.0 - b) * (all.len() - 1) as f64).round() as usize];
    println!("{} frames, {} logo instances ({})", frames.len(), n_inst, gt.display());
    println!("recall = logo instances with >= 90% of visible px inside the proposed region boxes");
    println!("| cell budget | region area | recall | <40 px | 40-80 px | 80-200 px | >=200 px |");
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    // Budget rows (threshold from the cell quantile), then the detector's fixed threshold.
    let det_thresh = DetectorConfig::default().proposal_thresh;
    let rows: Vec<(String, f32)> = budgets.iter().map(|&b| (format!("{:.0}%", b * 100.0), quantile(b))).chain([(format!("p >= {det_thresh} (detector)"), det_thresh)]).collect();
    for (label, thr) in rows {
        let (mut hit, mut area_cells, mut cells) = (0usize, 0usize, 0usize);
        let mut bins = [(0usize, 0usize); SIZE_BINS.len()];
        for (heat, insts, _) in &frames {
            let inside = heat.region_mask(thr, 1);
            area_cells += inside.iter().filter(|&&b| b).count();
            cells += inside.len();
            for ((_, size), ok) in insts.iter().zip(proposal_hits(insts, &inside)) {
                hit += ok as usize;
                if let Some(i) = SIZE_BINS.iter().position(|&(lo, hi)| (lo..hi).contains(size)) {
                    bins[i].0 += ok as usize;
                    bins[i].1 += 1;
                }
            }
        }
        let by_size: Vec<String> = bins.iter().map(|&(h, n)| if n == 0 { "-".to_string() } else { format!("{:.1}% ({n})", 100.0 * h as f64 / n as f64) }).collect();
        let area = area_cells as f64 / cells.max(1) as f64;
        if label.starts_with('p') {
            // Region sizes the detector would crop: big ones run keypoints at half resolution.
            let tile = DetectorConfig::default().tile as f64;
            let (mut n, mut big, mut big_area, mut all_area) = (0usize, 0usize, 0.0f64, 0.0f64);
            for (heat, _, path) in &frames {
                let (fw, fh) = image::image_dimensions(path)?;
                for r in heat.regions(thr, 1, fw, fh) {
                    let a = (r.x1 - r.x0) * (r.y1 - r.y0);
                    n += 1;
                    all_area += a;
                    if (r.x1 - r.x0).max(r.y1 - r.y0) > tile {
                        big += 1;
                        big_area += a;
                    }
                }
            }
            println!("detector threshold: {:.1} regions per frame, {big} of {n} wider than {tile} px holding {:.0}% of the proposed area", n as f64 / frames.len().max(1) as f64, 100.0 * big_area / all_area.max(1.0));
        }
        println!("| {label} | {:.1}% | {:.1}% | {} |", area * 100.0, 100.0 * hit as f64 / n_inst.max(1) as f64, by_size.join(" | "));
    }
    if let Some(dir) = previews {
        fs::create_dir_all(dir)?;
        // What the detector actually crops: its fixed probability threshold.
        let thr = DetectorConfig::default().proposal_thresh;
        let mut worst: Vec<(usize, &ProposalFrame)> = frames.iter().map(|fr| (proposal_hits(&fr.1, &fr.0.region_mask(thr, 1)).iter().filter(|&&ok| !ok).count(), fr)).collect();
        worst.sort_by(|a, b| b.0.cmp(&a.0));
        for (i, (missed, (heat, _, path))) in worst.iter().take(4).enumerate() {
            proposal_preview(path, heat, thr, &dir.join(format!("preview_{i}.png")))?;
            println!("preview_{i}.png: {} ({missed} missed at the detector threshold {thr})", path.display());
        }
    }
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
        Cmd::BuildLibrary { src, out, extractor, no_features, force, max_side, shape_rot_step, shape_max_rot } => cmd_build_library(&src, &out, extractor, no_features, force, max_side, shape_rot_step, shape_max_rot),
        Cmd::Synth { library, out, seed, clips, frames, width, height, backgrounds, distractors, distractors_max, primary_only, p_flat, min_px, movies } => cmd_synth(&library, &out, seed, clips, frames, width, height, backgrounds, movies, distractors, distractors_max, primary_only, p_flat, min_px),
        Cmd::Run { library, input, raw, yuv_matrix, yuv_range, ffmpeg_rgb, out, profile, extractor, keyframe_every, proposal, scores, min_confidence, work_side, serial, set, fps, no_occlusion, masks_only, video, force } => {
            let source = SourceOptions { raw, matrix: yuv_matrix, range: yuv_range, ffmpeg_rgb };
            cmd_run(&library, &input, source, &out, profile, extractor, keyframe_every, proposal.as_deref(), scores.as_deref(), min_confidence, work_side, serial, &set, fps, no_occlusion, masks_only, video, force)
        }
        Cmd::DetectImage { library, image, out, extractor } => cmd_detect_image(&library, &image, &out, extractor),
        Cmd::TraceFrame { library, image, out, proposal, scores, extractor } => {
            let lib = Library::load(&library)?;
            let mut det = make_detector(&lib, extractor.as_deref().unwrap_or(default_extractor_name()), proposal.as_deref())?;
            if let Some(p) = scores {
                det.set_calibration(ScoreCalibration::load(&p)?);
            }
            trace_frame::cmd_trace_frame(&lib, &mut det, &image, &out)
        }
        Cmd::PruneIndex { library, backgrounds, skip_clips, frames_per_clip, max_hits, max_frac, extractor, out } => {
            let lib = Library::load(&library)?;
            prune::cmd_prune_index(&lib, &backgrounds, skip_clips, frames_per_clip, max_hits, max_frac, extractor.as_deref().unwrap_or(default_extractor_name()), &out, &mut |m| stamp(m))
        }
        Cmd::CalibrateScores { library, gt, out, proposal, every, extractor } => {
            let lib = Library::load(&library)?;
            let mut det = make_detector(&lib, extractor.as_deref().unwrap_or(default_extractor_name()), proposal.as_deref())?;
            calibrate::cmd_calibrate_scores(&mut det, &gt, &out, every, &mut |m| stamp(m))
        }
        Cmd::CueMaps { roots, factor, force } => cue_maps::cmd_cue_maps(&roots, factor, force, &mut |m| stamp(m)),
        Cmd::ProposalEval { model, gt, budgets, every, previews } => cmd_proposal_eval(&model, &gt, &budgets, every, previews.as_deref()),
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
                segment: brandmask_segment::SegmentConfig::default(),
                classify,
                reclassify_every: 15,
                match_iou: 0.3,
                max_missing: 5,
                margin_frac: 0.04,
                merge_gap_frac: 0.0,
                max_classify_per_frame: 16,
                // run2's mask shapes; no carry-forward or decision hold (single short clips)
                group_gap_frac: 0.6,
                hull_fill_frac: 0.35,
                carry_frames: 0,
                carry_max_mad: 20.0,
                mask_hold: 0,
                carry_min_streak: 3,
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
        Cmd::Run2 { input, out, profile, fps, masks_only, video, force, seg_threshold, seg_merge_px, reclassify_every, merge_gap, max_classify, group_gap, hull_fill, carry_frames, carry_max_mad, mask_hold, carry_min_streak, cls } => {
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
                segment: brandmask_segment::SegmentConfig { threshold: seg_threshold, merge_px: seg_merge_px, ..Default::default() },
                classify: cls.options(),
                reclassify_every,
                match_iou: 0.3,
                max_missing: 5,
                margin_frac: 0.04,
                merge_gap_frac: merge_gap,
                max_classify_per_frame: max_classify,
                group_gap_frac: group_gap,
                hull_fill_frac: hull_fill,
                carry_frames,
                carry_max_mad,
                mask_hold,
                carry_min_streak,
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

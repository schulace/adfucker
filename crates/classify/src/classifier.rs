//! Stage 2 end to end: boxes on a GPU frame -> crops -> embeddings -> per-level decisions.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Result};

use brandmask_core::geom::BBox;
use brandmask_gpu::GpuRgb;

use crate::burn_gpu::BurnGpu;
use crate::crops::GpuCropper;
use crate::head::{Decision, Head, Label, LevelHead, Scores};
use crate::levels::{Grouping, Level, DEFAULT_BRANDS_CSV, DEFAULT_GROUPS_FILE};
use crate::model::{CropBatch, EmbedModel, Embeddings};
use crate::student::StudentNet;
use crate::weights::SafetensorsFile;

/// Default model directory (relative to the workspace root): the files of the student export
/// (student_arch.json, student.safetensors, head.json, head.safetensors): the closed-loop
/// student cl_plain_emb4 (trained on stage-1 segment crops too). data/models/stage2 holds the
/// previous one (r2t_plain_emb4).
pub const DEFAULT_MODEL_DIR: &str = "data/models/stage2_c4";

/// Where the level's tables come from and the reject threshold.
#[derive(Clone, Debug)]
pub struct LevelConfig {
    pub level: Level,
    pub brands_csv: PathBuf,
    pub groups_file: PathBuf,
    /// None: the head's calibrated threshold.
    pub threshold: Option<f32>,
    /// None: the head's branding-mass threshold ([`Head::branding_mass`]); above 1 turns it off.
    pub branding_mass: Option<f32>,
}

impl LevelConfig {
    /// `level` with the default tables under `root` (the workspace root).
    pub fn new(level: Level, root: &Path) -> LevelConfig {
        LevelConfig { level, brands_csv: root.join(DEFAULT_BRANDS_CSV), groups_file: root.join(DEFAULT_GROUPS_FILE), threshold: None, branding_mass: None }
    }
}

pub struct Classifier {
    cropper: GpuCropper,
    model: Box<dyn EmbedModel>,
    pub head: Head,
    level: LevelHead,
    threshold: f32,
    branding_mass: Option<f32>,
}

/// `d` as unknown branding when it is not an accepted group and its branding mass
/// 1 - P(not branding) reaches `mass`.
fn apply_branding_mass(d: Decision, mass: Option<f32>) -> Decision {
    let branded = 1.0 - d.p_not_branding;
    match mass {
        Some(m) if !d.accepted && d.label != Label::UnknownBranding && branded >= m => {
            Decision { label: Label::UnknownBranding, name: "unknown branding".into(), prob: branded, accepted: false, brand: None, variant: None, ..d }
        }
        _ => d,
    }
}

impl Classifier {
    /// Loads the student and head from `model_dir`, at brand level.
    pub fn load(gpu: &BurnGpu, model_dir: &Path) -> Result<Classifier> {
        let model = StudentNet::load(gpu, model_dir)?;
        let head = Head::load(gpu, model_dir)?;
        Classifier::from_models(gpu, model, head)
    }

    /// The classifier of an export held in memory (the browser): `student_arch.json`,
    /// `student.safetensors`, `head.json` and `head.safetensors`, at brand level.
    pub fn from_bytes(gpu: &BurnGpu, student_arch: &str, student: Vec<u8>, head_json: &str, head: Vec<u8>) -> Result<Classifier> {
        let model = StudentNet::from_parts(gpu, student_arch, SafetensorsFile::from_bytes(Path::new("student.safetensors"), student)?, Path::new("student_arch.json"))?;
        let head = Head::from_parts(gpu, head_json, SafetensorsFile::from_bytes(Path::new("head.safetensors"), head)?)?;
        Classifier::from_models(gpu, model, head)
    }

    fn from_models(gpu: &BurnGpu, model: StudentNet, head: Head) -> Result<Classifier> {
        ensure!(model.dim() == head.dim(), "embedding size {} != prototype size {}", model.dim(), head.dim());
        let level = head.level(Grouping::brands(&head.labels));
        let threshold = head.reject_threshold;
        let branding_mass = if head.not_branding_bias.is_some() { None } else { head.branding_mass };
        Ok(Classifier { cropper: GpuCropper::new(gpu), model: Box::new(model), head, level, threshold, branding_mass })
    }

    /// Switches the classification level (and threshold) at run time.
    pub fn set_level(&mut self, cfg: &LevelConfig) -> Result<()> {
        let g = Grouping::for_level(cfg.level, &self.head.labels, &cfg.brands_csv, &cfg.groups_file)?;
        self.level = self.head.level(g);
        self.threshold = cfg.threshold.unwrap_or(self.head.reject_threshold);
        // With a not-branding bias the biased argmax is the whole decision: the head's branding
        // mass is not applied (an explicit --branding-mass still is).
        let head_mass = if self.head.not_branding_bias.is_some() { None } else { self.head.branding_mass };
        self.branding_mass = cfg.branding_mass.or(head_mass).filter(|&m| m <= 1.0);
        Ok(())
    }

    pub fn grouping(&self) -> &Grouping {
        &self.level.grouping
    }

    /// How the student runs its convolutions ([`crate::ConvMode`]; same results up to rounding).
    pub fn set_conv_mode(&self, mode: crate::student::ConvMode) {
        self.model.set_conv_mode(mode);
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    pub fn branding_mass(&self) -> Option<f32> {
        self.branding_mass
    }

    pub fn input_side(&self) -> usize {
        self.model.input_side()
    }

    /// The model-input crops of `boxes` (GPU).
    pub fn crops(&self, frame: &GpuRgb, boxes: &[BBox]) -> Result<CropBatch> {
        match self.model.deskew() {
            Some(d) => self.cropper.crops_deskewed(frame, boxes, self.model.input_side(), &d),
            None => self.cropper.crops(frame, boxes, self.model.input_side()),
        }
    }

    /// The crop deskew in use (the student's `input.deskew`).
    pub fn deskew(&self) -> Option<crate::crops::Deskew> {
        self.model.deskew()
    }

    /// Compiles the crop kernels this classifier uses beyond the plain crop (deskew). Blocking.
    pub fn warm_up_crops(&self, frame: &GpuRgb) -> Result<()> {
        if self.model.deskew().is_some() {
            self.cropper.warm_up_deskew(frame)?;
        }
        Ok(())
    }

    pub fn embed(&self, crops: &CropBatch) -> Embeddings {
        self.model.embed(crops)
    }

    /// Probabilities at brand level and at the current level (one readback).
    pub fn scores(&self, e: &Embeddings) -> Result<Scores> {
        self.head.scores(&self.level, e)
    }

    pub fn decisions(&self, s: &Scores) -> Vec<Decision> {
        (0..s.n).map(|i| apply_branding_mass(self.head.decide(&self.level, s, i, self.threshold), self.branding_mass)).collect()
    }

    /// Classifies crops (decisions in order).
    pub fn classify_crops(&self, crops: &CropBatch) -> Result<Vec<Decision>> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let s = self.scores(&self.embed(crops))?;
        Ok(self.decisions(&s))
    }

    /// Classifies `boxes` (frame px) of an uploaded frame (decisions in box order).
    pub fn classify(&self, frame: &GpuRgb, boxes: &[BBox]) -> Result<Vec<Decision>> {
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        self.classify_crops(&self.crops(frame, boxes)?)
    }

    /// [`Classifier::classify`] without blocking the thread (the browser's event loop).
    pub async fn classify_async(&self, frame: &GpuRgb, boxes: &[BBox]) -> Result<Vec<Decision>> {
        if boxes.is_empty() {
            return Ok(Vec::new());
        }
        let crops = self.crops(frame, boxes)?;
        let s = self.head.scores_async(&self.level, &self.embed(&crops)).await?;
        Ok(self.decisions(&s))
    }
}

//! Stage 2 end to end: boxes on a GPU frame -> crops -> embeddings -> per-level decisions.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Result};

use brandmask_core::geom::BBox;
use brandmask_gpu::GpuRgb;

use crate::burn_gpu::BurnGpu;
use crate::crops::GpuCropper;
use crate::head::{Decision, Head, LevelHead, Scores};
use crate::levels::{Grouping, Level, DEFAULT_BRANDS_CSV, DEFAULT_GROUPS_FILE};
use crate::model::{CropBatch, EmbedModel, Embeddings};
use crate::student::StudentNet;

/// Default model directory (relative to the workspace root): the files of the student export
/// (student_arch.json, student.safetensors, head.json, head.safetensors).
pub const DEFAULT_MODEL_DIR: &str = "data/models/stage2";

/// Where the level's tables come from and the reject threshold.
#[derive(Clone, Debug)]
pub struct LevelConfig {
    pub level: Level,
    pub brands_csv: PathBuf,
    pub groups_file: PathBuf,
    /// None: the head's calibrated threshold.
    pub threshold: Option<f32>,
}

impl LevelConfig {
    /// `level` with the default tables under `root` (the workspace root).
    pub fn new(level: Level, root: &Path) -> LevelConfig {
        LevelConfig { level, brands_csv: root.join(DEFAULT_BRANDS_CSV), groups_file: root.join(DEFAULT_GROUPS_FILE), threshold: None }
    }
}

pub struct Classifier {
    cropper: GpuCropper,
    model: Box<dyn EmbedModel>,
    pub head: Head,
    level: LevelHead,
    threshold: f32,
}

impl Classifier {
    /// Loads the student and head from `model_dir`, at brand level.
    pub fn load(gpu: &BurnGpu, model_dir: &Path) -> Result<Classifier> {
        let model = StudentNet::load(gpu, model_dir)?;
        let head = Head::load(gpu, model_dir)?;
        ensure!(model.dim() == head.dim(), "embedding size {} != prototype size {}", model.dim(), head.dim());
        let level = head.level(Grouping::brands(&head.labels));
        let threshold = head.reject_threshold;
        Ok(Classifier { cropper: GpuCropper::new(gpu), model: Box::new(model), head, level, threshold })
    }

    /// Switches the classification level (and threshold) at run time.
    pub fn set_level(&mut self, cfg: &LevelConfig) -> Result<()> {
        let g = Grouping::for_level(cfg.level, &self.head.labels, &cfg.brands_csv, &cfg.groups_file)?;
        self.level = self.head.level(g);
        self.threshold = cfg.threshold.unwrap_or(self.head.reject_threshold);
        Ok(())
    }

    pub fn grouping(&self) -> &Grouping {
        &self.level.grouping
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    pub fn input_side(&self) -> usize {
        self.model.input_side()
    }

    /// The model-input crops of `boxes` (GPU).
    pub fn crops(&self, frame: &GpuRgb, boxes: &[BBox]) -> Result<CropBatch> {
        self.cropper.crops(frame, boxes, self.model.input_side())
    }

    pub fn embed(&self, crops: &CropBatch) -> Embeddings {
        self.model.embed(crops)
    }

    /// Probabilities at brand level and at the current level (one readback).
    pub fn scores(&self, e: &Embeddings) -> Result<Scores> {
        self.head.scores(&self.level, e)
    }

    pub fn decisions(&self, s: &Scores) -> Vec<Decision> {
        (0..s.n).map(|i| self.head.decide(&self.level, s, i, self.threshold)).collect()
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
}

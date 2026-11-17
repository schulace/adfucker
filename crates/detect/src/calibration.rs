//! Score normalisation across the two detection branches. Keypoint and shape detections
//! measure different evidence (matched inliers + coverage vs edge-match + verification
//! scores) on unrelated scales, but NMS and the tracker compare scores directly. A
//! [`ScoreCalibration`] maps each branch's evidence to the probability that the detection is
//! correct (same brand as a true logo, box IoU >= 0.3), with one logistic model per branch
//! fitted on labelled synth detections (`brandmask calibrate-scores`). Each branch also sees
//! the colour-palette fit (see crate::palette) and the sharp-outline fraction (see
//! crate::edge_probe).

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::detector::{Detection, DetectionSource};

/// Evidence features per detection (see [`features`]).
pub const FEATURES: usize = 4;

/// p = sigmoid(bias + w . x) over a branch's evidence features. Calibrations fitted before
/// a feature existed have fewer weights; the missing ones count as 0.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Logistic {
    pub bias: f64,
    pub w: Vec<f64>,
}

impl Logistic {
    pub fn prob(&self, x: [f64; FEATURES]) -> f64 {
        sigmoid(self.bias + self.w.iter().zip(x).map(|(w, x)| w * x).sum::<f64>())
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScoreCalibration {
    pub keypoint: Logistic,
    pub shape: Logistic,
    /// Where the labelled detections came from (provenance only).
    pub fitted_on: String,
}

/// Colour / outline evidence when there was nothing to sample (off-frame): neutral.
const NO_COLOUR: f64 = 0.5;
const NO_OUTLINE: f64 = 0.5;

/// The features a branch's logistic model sees: keypoint = (ln(1 + inliers), coverage,
/// palette R^2, sharp outline), shape = (edge-match score, verification score, palette R^2,
/// sharp outline).
pub fn features(d: &Detection) -> [f64; FEATURES] {
    let colour = if d.evidence[2].is_nan() { NO_COLOUR } else { d.evidence[2] };
    let outline = if d.evidence[3].is_nan() { NO_OUTLINE } else { d.evidence[3] };
    match d.source {
        DetectionSource::Keypoint => [(1.0 + d.evidence[0]).ln(), d.evidence[1], colour, outline],
        DetectionSource::Shape => [d.evidence[0], d.evidence[1], colour, outline],
    }
}

impl ScoreCalibration {
    pub fn load(path: &Path) -> Result<ScoreCalibration> {
        serde_json::from_slice(&fs::read(path).with_context(|| format!("reading {}", path.display()))?).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        fs::write(path, serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }

    /// Probability that `d` is a correct detection.
    pub fn prob(&self, d: &Detection) -> f64 {
        let m = match d.source {
            DetectionSource::Keypoint => &self.keypoint,
            DetectionSource::Shape => &self.shape,
        };
        m.prob(features(d))
    }
}

/// Fits a logistic model by Newton's method (IRLS) with a small L2 penalty on the weights
/// (keeps separable data finite). `samples` = (features, correct).
pub fn fit_logistic(samples: &[([f64; FEATURES], bool)]) -> Result<Logistic> {
    let pos = samples.iter().filter(|s| s.1).count();
    if pos == 0 || pos == samples.len() {
        bail!("need both correct and wrong detections to fit ({pos} of {} correct)", samples.len());
    }
    const L2: f64 = 1e-2;
    const N: usize = FEATURES + 1;
    let mut beta = DVector::zeros(N);
    beta[0] = ((pos as f64) / (samples.len() - pos) as f64).ln();
    for _ in 0..50 {
        let mut grad = DVector::zeros(N);
        let mut hess = DMatrix::zeros(N, N);
        for (x, y) in samples {
            let v = DVector::from_iterator(N, [1.0].into_iter().chain(x.iter().copied()));
            let p = sigmoid(beta.dot(&v));
            grad += &v * (if *y { 1.0 } else { 0.0 } - p);
            hess += &v * v.transpose() * (p * (1.0 - p)).max(1e-9);
        }
        for k in 1..N {
            grad[k] -= L2 * beta[k];
            hess[(k, k)] += L2;
        }
        let Some(step) = hess.try_inverse().map(|h| h * grad) else { bail!("singular Hessian while fitting") };
        beta += &step;
        if step.norm() < 1e-9 {
            break;
        }
    }
    Ok(Logistic { bias: beta[0], w: beta.iter().skip(1).copied().collect() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use brandmask_core::rng::Rng;

    #[test]
    fn recovers_a_known_logistic_model() {
        // Labels drawn from p = sigmoid(-3 + 2 x0 + 1 x1 - 1.5 x2 + 0.8 x3): the fit recovers them.
        let truth = Logistic { bias: -3.0, w: vec![2.0, 1.0, -1.5, 0.8] };
        let mut rng = Rng::new(5);
        let samples: Vec<([f64; FEATURES], bool)> = (0..20_000)
            .map(|_| {
                let x = [rng.range(0.0, 3.0), rng.range(-1.0, 1.0), rng.range(0.0, 1.0), rng.range(0.0, 1.0)];
                (x, rng.range(0.0, 1.0) < truth.prob(x))
            })
            .collect();
        let fit = fit_logistic(&samples).unwrap();
        assert!((fit.bias - truth.bias).abs() < 0.15, "{fit:?}");
        assert!((fit.w[0] - truth.w[0]).abs() < 0.1 && (fit.w[1] - truth.w[1]).abs() < 0.1 && (fit.w[2] - truth.w[2]).abs() < 0.15 && (fit.w[3] - truth.w[3]).abs() < 0.15, "{fit:?}");
        assert!(fit_logistic(&[([0.0; FEATURES], true)]).is_err());
        // A calibration fitted before the 4th feature existed still loads and ignores it.
        let old: Logistic = serde_json::from_str(r#"{"bias": -1.0, "w": [1.0, 0.0, 0.0]}"#).unwrap();
        assert!((old.prob([1.0, 5.0, 5.0, 5.0]) - 0.5).abs() < 1e-12);
    }
}

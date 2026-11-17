//! Branding-region proposals: a small conv net (trained by `ml/train_proposal.py`, run by
//! [`GpuConvNet`]) scores every coarse cell of the frame as "might contain branding" from a
//! heavily downscaled RGB copy (plus, for models trained with them, the logo-cue planes:
//! flat colour, sharp steps, chroma of flat pixels; see GpuFrameOps::net_input). Cells it
//! rejects can be skipped by the logo matcher.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use brandmask_core::geom::BBox;
use brandmask_gpu::frame::CUE_PLANES;
use brandmask_gpu::{ConvLayer, GpuContext, GpuConvNet, GpuFrameOps, GpuRgb};

/// Native frame the model's factor and cell size refer to.
pub const NATIVE_W: f64 = 2560.0;

#[derive(Deserialize)]
struct LayerFile {
    cin: u32,
    cout: u32,
    k: u32,
    stride: u32,
    dilation: u32,
    pad: u32,
    relu: bool,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

#[derive(Deserialize)]
struct ModelFile {
    kind: String,
    factor: u32,
    cell: u32,
    blur: f64,
    /// Input has the logo-cue planes after RGB.
    #[serde(default)]
    cues: bool,
    input_w: u32,
    input_h: u32,
    grid_w: u32,
    grid_h: u32,
    input_scale: f32,
    input_shift: f32,
    layers: Vec<LayerFile>,
    selftest_logits: Vec<f32>,
}

/// Per-cell branding probability; cell (gx, gy) covers frame px
/// [gx * cell_px, (gx + 1) * cell_px) x [gy * cell_px, (gy + 1) * cell_px).
#[derive(Clone, Debug)]
pub struct Heatmap {
    pub grid_w: u32,
    pub grid_h: u32,
    pub cell_px: f64,
    pub probs: Vec<f32>,
}

impl Heatmap {
    /// Max over the (2r+1)^2 neighbourhood of each cell (proposals grow by r cells).
    pub fn dilated(&self, r: u32) -> Vec<f32> {
        let (w, h, r) = (self.grid_w as i64, self.grid_h as i64, r as i64);
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                let mut m = f32::MIN;
                for yy in (y - r).max(0)..=(y + r).min(h - 1) {
                    for xx in (x - r).max(0)..=(x + r).min(w - 1) {
                        m = m.max(self.probs[(yy * w + xx) as usize]);
                    }
                }
                m
            })
            .collect()
    }

    /// Cell rectangles (x0, y0, x1, y1 inclusive) of the 4-connected groups of cells whose
    /// dilated probability is >= `thresh`.
    pub fn region_cells(&self, thresh: f32, dilate: u32) -> Vec<(usize, usize, usize, usize)> {
        let on = self.dilated(dilate);
        let (w, h) = (self.grid_w as usize, self.grid_h as usize);
        let mut seen = vec![false; w * h];
        let mut out = Vec::new();
        for start in 0..w * h {
            if seen[start] || on[start] < thresh {
                continue;
            }
            let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
            let mut stack = vec![start];
            seen[start] = true;
            while let Some(i) = stack.pop() {
                let (x, y) = (i % w, i / w);
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                let mut push = |j: usize| {
                    if !seen[j] && on[j] >= thresh {
                        seen[j] = true;
                        stack.push(j);
                    }
                };
                if x > 0 {
                    push(i - 1);
                }
                if x + 1 < w {
                    push(i + 1);
                }
                if y > 0 {
                    push(i - w);
                }
                if y + 1 < h {
                    push(i + w);
                }
            }
            out.push((x0, y0, x1, y1));
        }
        out
    }

    /// Per cell: inside one of the [`Heatmap::region_cells`] rectangles (what the matchers see).
    pub fn region_mask(&self, thresh: f32, dilate: u32) -> Vec<bool> {
        let w = self.grid_w as usize;
        let mut m = vec![false; w * self.grid_h as usize];
        for (x0, y0, x1, y1) in self.region_cells(thresh, dilate) {
            for y in y0..=y1 {
                m[y * w + x0..=y * w + x1].fill(true);
            }
        }
        m
    }

    /// Bounding boxes (frame px) of [`Heatmap::region_cells`].
    pub fn regions(&self, thresh: f32, dilate: u32, frame_w: u32, frame_h: u32) -> Vec<BBox> {
        let c = self.cell_px;
        self.region_cells(thresh, dilate)
            .into_iter()
            .map(|(x0, y0, x1, y1)| BBox { x0: x0 as f64 * c, y0: y0 as f64 * c, x1: ((x1 + 1) as f64 * c).min(frame_w as f64), y1: ((y1 + 1) as f64 * c).min(frame_h as f64) })
            .collect()
    }
}

pub struct ProposalModel {
    net: GpuConvNet,
    pub factor: u32,
    pub cell: u32,
    pub cues: bool,
    input_w: u32,
    input_h: u32,
    grid_w: u32,
    grid_h: u32,
    input_scale: f32,
    input_shift: f32,
}

/// The selftest image of `ml/train_proposal.py`: value = (i * 2654435761 mod 2^32) >> 13 & 255.
fn selftest_input(n: usize) -> Vec<f32> {
    (0..n as u64).map(|i| (((i.wrapping_mul(2654435761)) & 0xFFFF_FFFF) >> 13 & 255) as f32).collect()
}

impl ProposalModel {
    /// Loads the weights and checks that the GPU reproduces PyTorch's logits on the selftest image.
    pub fn load(path: &Path, gpu: Arc<GpuContext>) -> Result<ProposalModel> {
        let f: ModelFile = serde_json::from_slice(&fs::read(path).with_context(|| format!("reading {}", path.display()))?).with_context(|| format!("parsing {}", path.display()))?;
        if f.kind != "brandmask-proposal" {
            bail!("{} is not a brandmask proposal model (kind '{}')", path.display(), f.kind);
        }
        if f.blur != 0.0 {
            bail!("{}: trained with blur {}; inference only supports blur 0", path.display(), f.blur);
        }
        let channels = 3 + if f.cues { CUE_PLANES } else { 0 };
        if f.layers.first().map(|l| l.cin) != Some(channels) {
            bail!("{}: first layer takes {:?} channels, expected {channels} (cues: {})", path.display(), f.layers.first().map(|l| l.cin), f.cues);
        }
        let layers: Vec<ConvLayer> = f.layers.into_iter().map(|l| ConvLayer { cin: l.cin, cout: l.cout, k: l.k, stride: l.stride, dilation: l.dilation, pad: l.pad, relu: l.relu, weight: l.weight, bias: l.bias }).collect();
        let net = GpuConvNet::new(gpu, &layers)?;
        let (c, gw, gh) = net.output_dims(f.input_w, f.input_h);
        if c != 1 || gw < f.grid_w || gh < f.grid_h {
            bail!("{}: net outputs {c} x {gw} x {gh}, expected 1 x {} x {}", path.display(), f.grid_w, f.grid_h);
        }
        let m = ProposalModel { net, factor: f.factor, cell: f.cell, cues: f.cues, input_w: f.input_w, input_h: f.input_h, grid_w: f.grid_w, grid_h: f.grid_h, input_scale: f.input_scale, input_shift: f.input_shift };
        let x: Vec<f32> = selftest_input((channels * f.input_w * f.input_h) as usize).iter().map(|v| v * m.input_scale + m.input_shift).collect();
        let (got, _, _) = m.net.run(&x, f.input_w, f.input_h)?;
        let worst = got.iter().zip(&f.selftest_logits).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0f32, f32::max);
        if got.len() != f.selftest_logits.len() || worst > 1e-3 {
            bail!("{}: GPU logits differ from PyTorch's selftest (relative error {worst:.2e}, {} vs {} values)", path.display(), got.len(), f.selftest_logits.len());
        }
        Ok(m)
    }

    /// Branding probability per cell of the GPU-resident `frame` (any size; cells scale with
    /// the frame). The downscaled net input is built on the GPU (area average, as PIL's BOX
    /// in training).
    pub fn heatmap(&self, ops: &GpuFrameOps, frame: &GpuRgb) -> Result<Heatmap> {
        let mut enc = ops.encoder();
        let x = ops.net_input(&mut enc, frame, self.input_w, self.input_h, self.input_scale, self.input_shift, self.cues);
        ops.submit(enc);
        let (logits, ow, _) = self.net.run_buffer(x, self.input_w, self.input_h)?;
        let probs = (0..self.grid_h as usize).flat_map(|y| (0..self.grid_w as usize).map(move |x| (y, x))).map(|(y, x)| 1.0 / (1.0 + (-logits[y * ow as usize + x]).exp())).collect();
        Ok(Heatmap { grid_w: self.grid_w, grid_h: self.grid_h, cell_px: self.cell as f64 * frame.w as f64 / NATIVE_W, probs })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_are_connected_groups_of_dilated_cells() {
        // 6x4 grid, two hot cells far apart -> two boxes; with dilation 1 each grows by a cell.
        let mut probs = vec![0.0; 24];
        probs[6 + 1] = 0.9; // (1, 1)
        probs[18 + 5] = 0.8; // (5, 3)
        let h = Heatmap { grid_w: 6, grid_h: 4, cell_px: 10.0, probs };
        let r = h.regions(0.5, 0, 60, 40);
        assert_eq!(r.len(), 2);
        assert_eq!((r[0].x0, r[0].y0, r[0].x1, r[0].y1), (10.0, 10.0, 20.0, 20.0));
        let r = h.regions(0.5, 1, 60, 35);
        assert_eq!((r[0].x0, r[0].y0, r[0].x1, r[0].y1), (0.0, 0.0, 30.0, 30.0));
        assert_eq!((r[1].x0, r[1].y0, r[1].x1, r[1].y1), (40.0, 20.0, 60.0, 35.0));
    }
}

//! Our own thin model interface: crop batches in, embeddings out, both GPU-resident. The
//! tensors are Burn's, but only this crate sees that; callers use these types' methods.

use anyhow::{ensure, Result};
use burn::tensor::Tensor;

use crate::burn_gpu::{to_vec, BurnGpu};

/// A batch of crops on the GPU: f32 [n, 3, side, side], RGB, values u8 / 255 (NCHW).
pub struct CropBatch {
    pub(crate) t: Tensor<4>,
}

impl CropBatch {
    pub fn len(&self) -> usize {
        self.t.dims()[0]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn side(&self) -> usize {
        self.t.dims()[3]
    }

    /// Uploads host crops (`n * 3 * side * side` values, NCHW): reference inputs and tests.
    pub fn from_host(gpu: &BurnGpu, data: Vec<f32>, side: usize) -> Result<CropBatch> {
        let per = 3 * side * side;
        ensure!(per > 0 && data.len() % per == 0, "{} values are not a whole number of 3x{side}x{side} crops", data.len());
        let n = data.len() / per;
        Ok(CropBatch { t: gpu.tensor(data, [n, 3, side, side]) })
    }

    /// Host copy (blocking), NCHW.
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        to_vec(self.t.clone())
    }
}

/// L2-normalised embeddings on the GPU: f32 [n, dim].
pub struct Embeddings {
    pub(crate) t: Tensor<2>,
}

impl Embeddings {
    pub fn len(&self) -> usize {
        self.t.dims()[0]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dim(&self) -> usize {
        self.t.dims()[1]
    }

    /// Host copy (blocking), row-major [n, dim].
    pub fn to_vec(&self) -> Result<Vec<f32>> {
        to_vec(self.t.clone())
    }
}

/// A crop-embedding network.
pub trait EmbedModel {
    /// Crop side the network takes (48 for the distilled student).
    fn input_side(&self) -> usize;
    /// Embedding dimension (128).
    fn dim(&self) -> usize;
    /// Crop deskew the network was trained with (None: crops as cut).
    fn deskew(&self) -> Option<crate::crops::Deskew> {
        None
    }
    /// Embeds `crops` (side must be `input_side`). Records GPU work only; nothing is read back.
    fn embed(&self, crops: &CropBatch) -> Embeddings;
    /// How the network runs its convolutions (models without a choice ignore it).
    fn set_conv_mode(&self, _mode: crate::student::ConvMode) {}
}

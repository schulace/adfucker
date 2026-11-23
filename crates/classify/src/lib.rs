//! Stage-2 brand classifier: square crops of stage-1 segments, area-scaled to 48 x 48 on
//! the GPU, embedded by the distilled student CNN (Burn, on brandmask's own wgpu device),
//! and scored against learned prototypes -> brand / unknown branding / not branding, at a
//! classification level chosen at run time (variant, design, brand, company, custom groups).
//!
//! - [`burn_gpu`]: Burn on our wgpu device; zero-copy bindings of Burn tensors for our kernels.
//! - [`model`]: our model interface ([`EmbedModel`], [`CropBatch`], [`Embeddings`]).
//! - [`student`]: the student network built from its exported layer list and weights.
//! - [`crops`]: GPU crop extraction into the model's input tensor.
//! - [`head`]: prototype logits, per-level probabilities, reject decisions.
//! - [`levels`]: classification levels and brand groupings.
//! - [`classifier`]: all of the above for boxes on a frame.
//! - [`eval`]: accuracy parity with the Python evaluation on real test crops.
//!
//! Speed notes (RTX 3080 Ti, DX12): Burn's conv2d is its direct kernel on WGSL (its GEMM
//! convolutions need tensor-core instructions), so the student runs its convolutions as
//! im2col + matmul ([`ConvMode::Im2col`]); Burn's op fusion (always on)
//! cuts the per-op overhead that dominates small batches.

pub mod burn_gpu;
pub mod classifier;
pub mod crops;
pub mod eval;
pub mod head;
pub mod levels;
pub mod model;
pub mod student;
pub mod weights;

pub use burn_gpu::BurnGpu;
pub use classifier::{Classifier, LevelConfig, DEFAULT_MODEL_DIR};
pub use crops::{crop_square, CropSquare, Deskew, GpuCropper};
pub use head::{biased_brand_argmax, Decision, Head, Label, LevelHead, Scores};
pub use levels::{BrandGroups, Grouping, Labels, Level};
pub use model::{CropBatch, EmbedModel, Embeddings};
pub use student::{ConvMode, StudentNet};

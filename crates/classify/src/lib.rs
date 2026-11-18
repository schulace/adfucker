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
pub use crops::{crop_square, CropSquare, GpuCropper};
pub use head::{Decision, Head, Label, LevelHead, Scores};
pub use levels::{BrandGroups, Grouping, Labels, Level};
pub use model::{CropBatch, EmbedModel, Embeddings};
pub use student::{ConvMode, StudentNet};

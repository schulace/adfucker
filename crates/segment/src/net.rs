//! The network behind a thin trait of ours, so the ML framework (Burn today, see
//! [`crate::burn_net`]) and its API churn stay out of the rest of the crate.
//!
//! The contract is zero-copy on the shared wgpu device: the caller gets the input tensor's
//! buffer range, fills it with its own kernel (submitted on the same queue), runs the net, and
//! reads the output tensor's buffer range with its own kernel. Ranges stay valid (and the
//! framework will not reuse the memory) while the [`NetBuffer`] is alive; drop it after the
//! submission that uses it.

use std::any::Any;

use anyhow::Result;

/// A range of a wgpu buffer owned by the net's framework.
pub struct NetBuffer {
    pub buffer: wgpu::Buffer,
    pub offset: u64,
    pub size: u64,
    /// Keeps the framework allocation pinned while this range is in use.
    _pin: Box<dyn Any>,
}

impl NetBuffer {
    pub fn new(buffer: wgpu::Buffer, offset: u64, size: u64, pin: Box<dyn Any>) -> NetBuffer {
        NetBuffer { buffer, offset, size, _pin: pin }
    }

    pub fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.buffer, offset: self.offset, size: wgpu::BufferSize::new(self.size) })
    }
}

/// An input tensor allocated by the net, to be filled by our kernel before [`SegNet::run`].
pub struct NetInput {
    pub buffer: NetBuffer,
    /// The framework's tensor (opaque to callers).
    pub(crate) tensor: Box<dyn Any>,
}

/// A fully convolutional net: f32 NCHW input `[1, 3, h, w]` -> f32 probability `[1, 1, h, w]`.
pub trait SegNet {
    /// (w, h) of the input and output planes.
    fn size(&self) -> (u32, u32);
    /// A fresh input tensor. Its buffer range is flushed and ready for our writes.
    fn new_input(&self) -> Result<NetInput>;
    /// Queues the net on `input` (after everything already submitted to the queue) and returns
    /// the output's buffer range, with all of the net's work flushed to the queue.
    fn run(&self, input: NetInput) -> Result<NetBuffer>;
    /// The input tensor's values (blocking; for tests).
    fn read_input(&self, input: &NetInput) -> Result<Vec<f32>>;
}

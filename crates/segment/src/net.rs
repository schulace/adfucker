//! The network behind a thin trait of ours, so the ML framework (Burn today, see
//! [`crate::burn_net`]) and its API churn stay out of the rest of the crate.
//!
//! The contract is zero-copy on the shared CubeCL client: the caller gets the input tensor's
//! buffer, fills it with its own kernel, runs the net, and reads the output tensor's buffer
//! with its own kernel. Launches on the client run in order, so no synchronisation is needed.
//! The framework will not reuse a buffer while its [`NetBuffer`] is alive.

use std::any::Any;

use anyhow::Result;
use cubecl::server::Handle;

/// A buffer of `len` f32s owned by the net's framework.
pub struct NetBuffer {
    pub handle: Handle,
    pub len: usize,
    /// Keeps the framework's tensor (and so its allocation) alive while the buffer is in use.
    _pin: Box<dyn Any>,
}

impl NetBuffer {
    pub fn new(handle: Handle, len: usize, pin: Box<dyn Any>) -> NetBuffer {
        NetBuffer { handle, len, _pin: pin }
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
    /// A fresh input tensor.
    fn new_input(&self) -> Result<NetInput>;
    /// Queues the net on `input` and returns the output's buffer.
    fn run(&self, input: NetInput) -> Result<NetBuffer>;
    /// The input tensor's values (blocking; for tests).
    fn read_input(&self, input: &NetInput) -> Result<Vec<f32>>;
    /// Runs the convolutions with brandmask's own kernel ([`brandmask_gpu::conv`]) instead of
    /// the framework's, where the net supports it. Returns whether the kernel is in use.
    fn set_kernel_conv(&self, _on: bool) -> bool {
        false
    }
}

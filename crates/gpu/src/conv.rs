//! 2-D convolution of NCHW f32 feature maps (any k x k, stride, zero padding, dilation;
//! groups = 1) with the bias, a residual add and the activation fused, optionally of the input
//! nearest-upsampled by an integer factor, for the networks' Burn graphs.
//!
//! Why our own: in the browser Burn has no autotune, and its only convolution there is the
//! direct kernel of cubek (its implicit GEMM needs cooperative-matrix instructions WebGPU
//! lacks), which works channels-last: every call permutes and copies the NCHW input to NHWC.
//! On an Apple M2 under WebGPU the segmenter and the stage-2 student spent most of their
//! time there, and every dependent dispatch costs ~0.2 ms there: fusing the bias, residual,
//! activation and the decoder's upsampling into the convolution takes the segmenter from ~90
//! dispatches to 25. This kernel reads NCHW in place and is register-blocked: each unit computes
//! [`CO_BLOCK`] (or, for maps with plenty of output pixels, [`CO_BLOCK_WIDE`]) output channels
//! x [`X_BLOCK`] neighbouring output pixels, so each input value it loads is used for 4 (8)
//! channels and each weight for 4 pixels.
//!
//! Results equal a plain convolution up to float rounding (the sum runs over input channels,
//! then kernel rows, then columns, as Burn's direct kernel; fused multiply-adds may differ).

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::GpuContext;

/// Output channels per unit.
pub const CO_BLOCK: u32 = 4;
/// Output channels per unit on layers with at least [`WIDE_MIN_ITEMS`] units of work at that
/// width (the segmenter's full- and half-resolution layers: few channels, many pixels).
pub const CO_BLOCK_WIDE: u32 = 8;
const WIDE_MIN_ITEMS: u32 = 16384;
/// Neighbouring output pixels (along x) per unit.
pub const X_BLOCK: u32 = 4;
/// Units per cube.
const UNITS: u32 = 64;

/// The activation applied after the bias (and the residual).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    None = 0,
    Relu = 1,
    Sigmoid = 2,
}

/// Shape and options of one convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2d {
    pub n: u32,
    pub cin: u32,
    /// Size of the input buffer.
    pub h: u32,
    pub w: u32,
    pub cout: u32,
    pub k: u32,
    pub stride: u32,
    pub pad: u32,
    pub dilation: u32,
    /// The convolution sees the input nearest-upsampled by this factor (1: as is).
    pub up: u32,
    pub act: Act,
}

impl Conv2d {
    /// Plain convolution of an `n` x `cin` x `h` x `w` input (no upsampling).
    #[allow(clippy::too_many_arguments)]
    pub fn new(n: usize, cin: usize, h: usize, w: usize, cout: usize, k: usize, stride: usize, pad: usize, dilation: usize, act: Act) -> Conv2d {
        let u = |v: usize| v as u32;
        Conv2d { n: u(n), cin: u(cin), h: u(h), w: u(w), cout: u(cout), k: u(k), stride: u(stride), pad: u(pad), dilation: u(dilation), up: 1, act }
    }

    pub fn out_size(&self) -> (u32, u32) {
        let span = self.dilation * (self.k - 1) + 1;
        let (h, w) = (self.h * self.up, self.w * self.up);
        ((h + 2 * self.pad - span) / self.stride + 1, (w + 2 * self.pad - span) / self.stride + 1)
    }

    pub fn in_len(&self) -> usize {
        (self.n * self.cin * self.h * self.w) as usize
    }

    pub fn out_len(&self) -> usize {
        let (ho, wo) = self.out_size();
        (self.n * self.cout * ho * wo) as usize
    }

    /// Length of the weights in [`weights_for_kernel`] order.
    pub fn weight_len(&self) -> usize {
        (self.cout.next_multiple_of(CO_BLOCK_WIDE) * self.cin * self.k * self.k) as usize
    }
}

/// Weights [cout, cin, k, k] (PyTorch / Burn order) in the kernel's order [cin, k, k, cout'],
/// `cout'` = `cout` rounded up to [`CO_BLOCK_WIDE`] (zeros), so a unit's channels are adjacent.
pub fn weights_for_kernel(w: &[f32], cout: usize, cin: usize, k: usize) -> Vec<f32> {
    assert_eq!(w.len(), cout * cin * k * k, "conv weights");
    let cp = cout.next_multiple_of(CO_BLOCK_WIDE as usize);
    let mut out = vec![0f32; cp * cin * k * k];
    for co in 0..cout {
        for ci in 0..cin {
            for t in 0..k * k {
                out[(ci * k * k + t) * cp + co] = w[(co * cin + ci) * k * k + t];
            }
        }
    }
    out
}

/// Queues `out = act(conv(input, weight) + bias + residual)`. `input`: NCHW, `c.in_len()`
/// values; `weight`: [`weights_for_kernel`] order; `bias`: `c.cout` values; `residual` (if
/// any) and `out`: NCHW, `c.out_len()` values, distinct buffers from `input`.
pub fn conv2d(ctx: &GpuContext, c: &Conv2d, input: &Handle, weight: &Handle, bias: &Handle, residual: Option<&Handle>, out: &Handle) {
    assert!(c.up >= 1 && c.stride >= 1 && c.k >= 1, "conv {c:?}");
    let (ho, wo) = c.out_size();
    let wide_items = c.n * c.cout.div_ceil(CO_BLOCK_WIDE) * ho * wo.div_ceil(X_BLOCK);
    let cob = if c.cout >= CO_BLOCK_WIDE && wide_items >= WIDE_MIN_ITEMS { CO_BLOCK_WIDE } else { CO_BLOCK };
    let items = c.n * c.cout.div_ceil(cob) * ho * wo.div_ceil(X_BLOCK);
    let cubes = items.div_ceil(UNITS);
    let gx = cubes.min(32768);
    let gy = cubes.div_ceil(gx);
    kernel::conv2d_nchw::launch(
        &ctx.client,
        CubeCount::Static(gx, gy, 1),
        CubeDim::new_1d(UNITS),
        ctx.arg(input, c.in_len()),
        ctx.arg(weight, c.weight_len()),
        ctx.arg(bias, c.cout as usize),
        // without a residual, the bias stands in for the binding (never read)
        match residual {
            Some(r) => ctx.arg(r, c.out_len()),
            None => ctx.arg(bias, c.cout as usize),
        },
        ctx.arg(out, c.out_len()),
        c.cin,
        c.h,
        c.w,
        c.cout,
        ho,
        wo,
        c.cout.next_multiple_of(CO_BLOCK_WIDE),
        items,
        cob,
        c.k,
        c.stride,
        c.pad,
        c.dilation,
        c.up,
        c.act as u32,
        residual.is_some(),
    );
}

mod kernel {
    use cubecl::prelude::*;

    use super::X_BLOCK;

    /// One unit per (batch, block of `cob` output channels, output row, block of X_BLOCK
    /// output columns), x fastest. Sums in registers; bias, residual and activation fused.
    /// The input is seen upsampled by `up` (pixel (y, x) of the upsampled map is (y / up,
    /// x / up) of the buffer). `act`: 0 none, 1 ReLU, 2 sigmoid. The geometry is compile-time
    /// (one kernel per layer shape): the taps unroll and the index arithmetic folds.
    #[cube(launch)]
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_nchw(
        input: &[f32],
        weight: &[f32],
        bias: &[f32],
        residual: &[f32],
        out: &mut [f32],
        cin: u32,
        h: u32,
        w: u32,
        cout: u32,
        ho: u32,
        wo: u32,
        cout_p: u32,
        items: u32,
        #[comptime] cob: u32,
        #[comptime] k: u32,
        #[comptime] stride: u32,
        #[comptime] pad: u32,
        #[comptime] dil: u32,
        #[comptime] up: u32,
        #[comptime] act: u32,
        #[comptime] has_res: bool,
    ) {
        let item = ABSOLUTE_POS_X + ABSOLUTE_POS_Y * CUBE_COUNT_X * CUBE_DIM_X;
        if item >= items {
            terminate!();
        }
        let xblocks = (wo + X_BLOCK - 1) / X_BLOCK;
        let coblocks = (cout + cob - 1) / cob;
        let xb = item % xblocks;
        let rest = item / xblocks;
        let oy = rest % ho;
        let rest2 = rest / ho;
        let cb = rest2 % coblocks;
        let n = rest2 / coblocks;
        let ox0 = xb * X_BLOCK;
        let co0 = cb * cob;

        let mut acc = Array::<f32>::new((cob * X_BLOCK) as usize);
        #[unroll]
        for i in 0..cob * X_BLOCK {
            acc[i as usize] = 0.0f32;
        }
        let iy0 = i32::cast_from(oy * stride) - pad as i32;
        let ix0 = i32::cast_from(ox0 * stride) - pad as i32;
        let hi = i32::cast_from(h * up);
        let wi = i32::cast_from(w * up);
        let plane_len = h * w;
        let mut plane = n * cin * plane_len;
        let mut wrow = co0;
        let mut ci = 0u32;
        while ci < cin {
            #[unroll]
            for ky in 0..k {
                let iy = iy0 + (ky * dil) as i32;
                let row_ok = iy >= 0 && iy < hi;
                let row = plane + (u32::cast_from(iy) / up) * w;
                #[unroll]
                for kx in 0..k {
                    let wbase = (wrow + (ky * k + kx) * cout_p) as usize;
                    let mut wv = Array::<f32>::new(cob as usize);
                    #[unroll]
                    for j in 0..cob {
                        wv[j as usize] = weight[wbase + j as usize];
                    }
                    #[unroll]
                    for p in 0..X_BLOCK {
                        let ix = ix0 + (kx * dil + p * stride) as i32;
                        if row_ok && ix >= 0 && ix < wi {
                            let v = input[(row + u32::cast_from(ix) / up) as usize];
                            #[unroll]
                            for j in 0..cob {
                                acc[(j * X_BLOCK + p) as usize] += v * wv[j as usize];
                            }
                        }
                    }
                }
            }
            plane += plane_len;
            wrow += k * k * cout_p;
            ci += 1;
        }
        #[unroll]
        for j in 0..cob {
            let co = co0 + j;
            if co < cout {
                let b = bias[co as usize];
                let obase = ((n * cout + co) * ho + oy) * wo;
                #[unroll]
                for p in 0..X_BLOCK {
                    let ox = ox0 + p;
                    if ox < wo {
                        let mut v = acc[(j * X_BLOCK + p) as usize] + b;
                        if has_res {
                            v += residual[(obase + ox) as usize];
                        }
                        if act == 1 {
                            v = f32::max(v, 0.0f32);
                        } else if act == 2 {
                            v = 1.0f32 / (1.0f32 + f32::exp(-v));
                        }
                        out[(obase + ox) as usize] = v;
                    }
                }
            }
        }
    }
}

//! Our NCHW convolution kernel (`brandmask_gpu::conv`) against Burn's conv2d on random data:
//! strides, padding, dilation, 1 x 1, channel counts that are not multiples of the 4-channel
//! block, widths that are not multiples of the 4-pixel block; bias, residual and activation
//! fused; the input nearest-upsampled.

use std::sync::Arc;

use burn::tensor::module::conv2d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::activation;

use brandmask_classify::burn_gpu::to_vec;
use brandmask_classify::BurnGpu;
use brandmask_gpu::conv::{conv2d as kconv, weights_for_kernel, Act, Conv2d};
use brandmask_gpu::GpuContext;

fn rand(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

#[test]
fn kernel_conv_matches_burn_conv2d() {
    let gpu = BurnGpu::new(Arc::new(GpuContext::new().expect("GPU adapter"))).unwrap();
    // (n, cin, h, w, cout, k, stride, pad, dilation, relu)
    let cases = [
        (1, 3, 48, 48, 32, 3, 1, 1, 1, true),
        (4, 32, 48, 48, 48, 3, 2, 1, 1, true),
        (2, 48, 24, 24, 48, 3, 1, 1, 1, false),
        (4, 96, 12, 12, 192, 3, 2, 1, 1, true),
        (3, 192, 6, 6, 192, 3, 1, 1, 1, false),
        (1, 64, 23, 37, 64, 3, 1, 2, 2, true),
        (1, 64, 23, 37, 64, 3, 1, 4, 4, true),
        (1, 8, 31, 41, 1, 3, 1, 1, 1, false),
        (2, 30, 9, 11, 7, 1, 1, 0, 1, true),
        (5, 192, 1, 1, 128, 1, 1, 0, 1, false),
    ];
    for (i, &(n, cin, h, w, cout, k, stride, pad, dil, relu)) in cases.iter().enumerate() {
        let x = rand(n * cin * h * w, 1 + i as u64);
        let wt = rand(cout * cin * k * k, 100 + i as u64);
        let b = rand(cout, 200 + i as u64);
        let xt = gpu.tensor(x, [n, cin, h, w]);
        let wk = gpu.ctx.upload(&weights_for_kernel(&wt, cout, cin, k));
        let bk = gpu.ctx.upload(&b);
        let act = if relu { Act::Relu } else { Act::None };
        let got = to_vec(gpu.conv2d(&xt, &wk, &bk, None, cout, k, stride, pad, dil, act).unwrap()).unwrap();
        let opts = ConvOptions::new([stride, stride], [pad, pad], [dil, dil], 1);
        let r = conv2d(xt.clone(), gpu.tensor(wt, [cout, cin, k, k]), Some(gpu.tensor(b, [cout])), opts);
        let want = to_vec(if relu { activation::relu(r) } else { r }).unwrap();
        assert_eq!(got.len(), want.len(), "case {i}: output size");
        let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
        eprintln!("case {i} {:?}: max abs error {err:.2e} (max |y| {scale:.2})", cases[i]);
        assert!(err <= 1e-5 * scale.max(1.0) * (cin * k * k) as f32 / 16.0, "case {i}: error {err:.3e}");
    }
}

/// The decoder's fused step: act(conv(nearest-upsampled x) + bias + residual), against Burn's
/// interpolate, conv2d, add and activation.
#[test]
fn kernel_conv_fuses_upsampling_residual_and_activation() {
    use burn::tensor::module::interpolate;
    use burn::tensor::ops::{InterpolateMode, InterpolateOptions};
    let gpu = BurnGpu::new(Arc::new(GpuContext::new().expect("GPU adapter"))).unwrap();
    // (n, cin, h, w, cout, k, pad, up, act)
    let cases = [(1, 96, 12, 20, 64, 1, 0, 2, Act::Relu), (1, 16, 24, 40, 8, 1, 0, 2, Act::None), (2, 8, 10, 14, 6, 3, 1, 2, Act::Relu), (1, 8, 33, 47, 1, 1, 0, 1, Act::Sigmoid), (1, 32, 17, 23, 32, 3, 1, 1, Act::Relu)];
    for (i, &(n, cin, h, w, cout, k, pad, up, act)) in cases.iter().enumerate() {
        let x = gpu.tensor(rand(n * cin * h * w, 300 + i as u64), [n, cin, h, w]);
        let wt = rand(cout * cin * k * k, 400 + i as u64);
        let b = rand(cout, 500 + i as u64);
        let (hu, wu) = (h * up, w * up);
        let (ho, wo) = (hu + 2 * pad - k + 1, wu + 2 * pad - k + 1);
        let res = rand(n * cout * ho * wo, 600 + i as u64);
        let rt = gpu.tensor(res, [n, cout, ho, wo]);
        let c = Conv2d { up: up as u32, ..Conv2d::new(n, cin, h, w, cout, k, 1, pad, 1, act) };
        assert_eq!(c.out_size(), (ho as u32, wo as u32));
        let out = gpu.empty::<4>([n, cout, ho, wo]);
        let (xb, _) = gpu.buffer(&x).unwrap();
        let (rb, _) = gpu.buffer(&rt).unwrap();
        let (ob, _) = gpu.buffer(&out).unwrap();
        kconv(&gpu.ctx, &c, &xb, &gpu.ctx.upload(&weights_for_kernel(&wt, cout, cin, k)), &gpu.ctx.upload(&b), Some(&rb), &ob);
        let got = to_vec(out).unwrap();
        let xu = if up > 1 { interpolate(x.clone(), InterpolateOptions { output_size: Some([hu, wu]), ..InterpolateOptions::new(InterpolateMode::Nearest) }) } else { x.clone() };
        let y = conv2d(xu, gpu.tensor(wt, [cout, cin, k, k]), Some(gpu.tensor(b, [cout])), ConvOptions::new([1, 1], [pad, pad], [1, 1], 1)) + rt.clone();
        let want = to_vec(match act {
            Act::None => y,
            Act::Relu => activation::relu(y),
            Act::Sigmoid => activation::sigmoid(y),
        })
        .unwrap();
        let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("case {i} {:?}: max abs error {err:.2e}", cases[i]);
        assert!(err <= 1e-4, "case {i}: error {err:.3e}");
    }
}

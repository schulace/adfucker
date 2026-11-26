//! [`SegNet`] on Burn (=0.22.1, wgpu backend) running on our own wgpu device. The model code is
//! generated at build time by burn-onnx from model/segmenter.onnx (see build.rs), weights
//! embedded. The only module that names Burn / CubeCL types.

use std::cell::Cell;
use std::sync::Arc;

use anyhow::{anyhow, ensure, Context, Result};
use burn::backend::wgpu::CubeBackend;
use burn::backend::Wgpu;
use burn::tensor::{Device, Tensor};
use cubecl::server::Handle;

use brandmask_gpu::conv::{conv2d, weights_for_kernel, Act, Conv2d};
use brandmask_gpu::GpuContext;

use crate::net::{NetBuffer, NetInput, SegNet};

#[allow(clippy::all, unused)]
mod model {
    include!(concat!(env!("OUT_DIR"), "/model/segmenter.rs"));

    /// Burn's convolutions in the order of the generated graph, with the PyTorch names of the
    /// `s1` export's `segmenter.safetensors` (ml/seg_model.py module order: stem, downs (down,
    /// body), ups (proj, fuse), head). The architecture is the generated code's; only the
    /// weights come from the file.
    pub(super) const S1_CONVS: [&str; 25] = [
        "stem.conv",
        "downs.0.down.conv", "downs.0.body.0.conv",
        "downs.1.down.conv", "downs.1.body.0.conv",
        "downs.2.down.conv", "downs.2.body.0.conv",
        "downs.3.down.conv", "downs.3.body.0.conv", "downs.3.body.1.conv", "downs.3.body.2.conv",
        "downs.4.down.conv", "downs.4.body.0.conv", "downs.4.body.1.conv",
        "ups.0.proj.conv", "ups.0.fuse.conv",
        "ups.1.proj.conv", "ups.1.fuse.conv",
        "ups.2.proj.conv", "ups.2.fuse.conv",
        "ups.3.proj.conv", "ups.3.fuse.conv",
        "ups.4.proj.conv", "ups.4.fuse.conv",
        "head",
    ];

    impl Model {
        /// The model with the weights of an `s1` `segmenter.safetensors` (folded fp32 conv
        /// weights and biases, PyTorch names; ml/seg_export.py).
        pub fn from_safetensors(bytes: &[u8], device: &Device) -> anyhow::Result<Self> {
            use anyhow::{bail, ensure, Context};
            let st = safetensors::SafeTensors::deserialize(bytes).context("parsing segmenter.safetensors")?;
            ensure!(st.len() == 2 * S1_CONVS.len(), "segmenter.safetensors has {} tensors, an s1 export has {}", st.len(), 2 * S1_CONVS.len());
            let mut model = Self::new(device);
            let load = |name: &str, want: &[usize]| -> anyhow::Result<Tensor<1>> {
                let v = st.tensor(name).with_context(|| format!("segmenter.safetensors: no tensor {name:?}"))?;
                if v.dtype() != safetensors::Dtype::F32 {
                    bail!("segmenter.safetensors: {name:?} is {:?}, expected F32", v.dtype());
                }
                ensure!(v.shape() == want, "segmenter.safetensors: {name:?} has shape {:?}, the s1 graph needs {want:?}", v.shape());
                let data: Vec<f32> = v.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                Ok(Tensor::<1>::from_data(burn::tensor::TensorData::new(data, [want.iter().product::<usize>()]), device))
            };
            macro_rules! set {
                ($($i:literal => $f:ident),* $(,)?) => {$(
                    let conv = &mut model.$f;
                    let wdims = conv.weight.dims();
                    let w = load(&format!("{}.weight", S1_CONVS[$i]), &wdims)?.reshape(wdims);
                    conv.weight = burn::module::Param::from_tensor(w);
                    let nb = wdims[0];
                    let b = load(&format!("{}.bias", S1_CONVS[$i]), &[nb])?;
                    conv.bias = Some(burn::module::Param::from_tensor(b));
                )*};
            }
            set!(0 => conv2d1, 1 => conv2d2, 2 => conv2d3, 3 => conv2d4, 4 => conv2d5, 5 => conv2d6, 6 => conv2d7, 7 => conv2d8,
                8 => conv2d9, 9 => conv2d10, 10 => conv2d11, 11 => conv2d12, 12 => conv2d13, 13 => conv2d14, 14 => conv2d15,
                15 => conv2d16, 16 => conv2d17, 17 => conv2d18, 18 => conv2d19, 19 => conv2d20, 20 => conv2d21, 21 => conv2d22,
                22 => conv2d23, 23 => conv2d24, 24 => conv2d25);
            Ok(model)
        }
    }
}

/// Input / output plane size of the exported model (ml/seg_export.py).
pub const NET_W: u32 = 640;
pub const NET_H: u32 = 384;

pub struct BurnSegNet {
    model: model::Model,
    device: Device,
    /// The same weights for [`KernelNet`] (nets built from an export only).
    kernel: Option<KernelNet>,
    use_kernel: Cell<bool>,
}

/// One convolution of the `s1` graph for brandmask's kernel: weights in its order, bias, and
/// the layer's shape.
struct KConv {
    w: Handle,
    b: Handle,
    cin: usize,
    cout: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
}

/// The `s1` graph (the generated `Model::forward`) on brandmask's convolution kernel, every
/// residual add, ReLU, upsampling and the final sigmoid fused into a convolution: 25
/// dispatches. The decoder's `conv1x1 -> nearest 2x -> + skip -> ReLU` is one convolution of
/// the upsampled input (a 1 x 1 convolution commutes with nearest upsampling).
struct KernelNet {
    ctx: Arc<GpuContext>,
    convs: Vec<KConv>,
}

/// Stride, padding and dilation of the `s1` convolutions (the generated graph's), in
/// [`model::S1_CONVS`] order; kernel size and channels come from the weights.
const S1_GEOMETRY: [(usize, usize, usize); 25] = [
    (1, 1, 1),
    (2, 1, 1), (1, 1, 1),
    (2, 1, 1), (1, 1, 1),
    (2, 1, 1), (1, 1, 1),
    (2, 1, 1), (1, 1, 1), (1, 2, 2), (1, 4, 4),
    (2, 1, 1), (1, 1, 1), (1, 2, 2),
    (1, 0, 1), (1, 1, 1),
    (1, 0, 1), (1, 1, 1),
    (1, 0, 1), (1, 1, 1),
    (1, 0, 1), (1, 1, 1),
    (1, 0, 1), (1, 1, 1),
    (1, 0, 1),
];

impl KernelNet {
    fn from_safetensors(ctx: &Arc<GpuContext>, bytes: &[u8]) -> Result<KernelNet> {
        let st = safetensors::SafeTensors::deserialize(bytes).context("parsing segmenter.safetensors")?;
        let f32s = |name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let v = st.tensor(name).with_context(|| format!("segmenter.safetensors: no tensor {name:?}"))?;
            ensure!(v.dtype() == safetensors::Dtype::F32, "segmenter.safetensors: {name:?} is not F32");
            Ok((v.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(), v.shape().to_vec()))
        };
        let mut convs = Vec::with_capacity(25);
        for (name, &(stride, pad, dilation)) in model::S1_CONVS.iter().zip(&S1_GEOMETRY) {
            let (w, shape) = f32s(&format!("{name}.weight"))?;
            let (b, _) = f32s(&format!("{name}.bias"))?;
            ensure!(shape.len() == 4 && shape[2] == shape[3] && b.len() == shape[0], "{name}: weight {shape:?}");
            let (cout, cin, k) = (shape[0], shape[1], shape[2]);
            convs.push(KConv { w: ctx.upload(&weights_for_kernel(&w, cout, cin, k)), b: ctx.upload(&b), cin, cout, k, stride, pad, dilation });
        }
        Ok(KernelNet { ctx: ctx.clone(), convs })
    }

    /// Convolution `i` (0-based) of `x`, seen upsampled by `up`, plus `res`, then `act`.
    fn conv(&self, device: &Device, i: usize, x: &Tensor<4>, up: usize, res: Option<&Tensor<4>>, act: Act) -> Result<Tensor<4>> {
        let c = &self.convs[i];
        let [n, cin, h, w] = x.dims();
        ensure!(cin == c.cin, "conv {i}: {cin} input channels, expected {}", c.cin);
        let g = Conv2d { up: up as u32, ..Conv2d::new(n, cin, h, w, c.cout, c.k, c.stride, c.pad, c.dilation, act) };
        let (ho, wo) = g.out_size();
        let out = Tensor::<4>::empty([n, c.cout, ho as usize, wo as usize], device);
        let src = tensor_buffer(x)?;
        let dst = tensor_buffer(&out)?;
        let r = match res {
            Some(r) => {
                ensure!(r.dims() == out.dims(), "conv {i}: residual {:?} for an output {:?}", r.dims(), out.dims());
                Some(tensor_buffer(r)?)
            }
            None => None,
        };
        conv2d(&self.ctx, &g, &src.handle, &c.w, &c.b, r.as_ref().map(|r| &r.handle), &dst.handle);
        Ok(out)
    }

    /// [`model::Model::forward`] (the `s1` graph), fused.
    fn forward(&self, device: &Device, x: Tensor<4>) -> Result<Tensor<4>> {
        let c = |i: usize, x: &Tensor<4>, up: usize, res: Option<&Tensor<4>>, act: Act| self.conv(device, i - 1, x, up, res, act);
        let r = Act::Relu;
        let r1 = c(1, &x, 1, None, r)?;
        let r2 = c(2, &r1, 1, None, r)?;
        let r3 = c(3, &r2, 1, Some(&r2), r)?;
        let r4 = c(4, &r3, 1, None, r)?;
        let r5 = c(5, &r4, 1, Some(&r4), r)?;
        let r6 = c(6, &r5, 1, None, r)?;
        let r7 = c(7, &r6, 1, Some(&r6), r)?;
        let r8 = c(8, &r7, 1, None, r)?;
        let t9 = c(9, &r8, 1, None, r)?;
        let t10 = c(10, &t9, 1, None, r)?;
        let r11 = c(11, &t10, 1, Some(&r8), r)?;
        let r12 = c(12, &r11, 1, None, r)?;
        let t13 = c(13, &r12, 1, None, r)?;
        let r14 = c(14, &t13, 1, Some(&r12), r)?;
        let u15 = c(15, &r14, 2, Some(&r11), r)?;
        let t16 = c(16, &u15, 1, None, r)?;
        let u17 = c(17, &t16, 2, Some(&r7), r)?;
        let t18 = c(18, &u17, 1, None, r)?;
        let u19 = c(19, &t18, 2, Some(&r5), r)?;
        let t20 = c(20, &u19, 1, None, r)?;
        let u21 = c(21, &t20, 2, Some(&r3), r)?;
        let t22 = c(22, &u21, 1, None, r)?;
        let u23 = c(23, &t22, 2, Some(&r1), r)?;
        let t24 = c(24, &u23, 1, None, r)?;
        c(25, &t24, 1, None, Act::Sigmoid)
    }
}

/// The buffer of a Burn tensor, with the tensor itself as the pin. Resolving executes (queues)
/// the fused ops that produce `t`, ahead of anything we launch on the client afterwards.
fn tensor_buffer(t: &Tensor<4>) -> Result<NetBuffer> {
    let fused = t.clone().try_into_primitive::<Wgpu>().map_err(|e| anyhow!("burn tensor is not a wgpu tensor: {e:?}"))?;
    let prim = fused.client.clone().resolve_tensor_float::<CubeBackend>(fused);
    ensure!(prim.is_contiguous() && prim.is_contiguous_buffer(), "burn tensor is not contiguous");
    let len = t.dims().iter().product();
    Ok(NetBuffer::new(prim.handle.clone(), len, Box::new(t.clone())))
}

impl BurnSegNet {
    /// Burn on the context's runtime device (one client and queue with our kernels).
    pub fn new(ctx: &GpuContext) -> Result<BurnSegNet> {
        let device = Device::from(ctx.cube_device.clone());
        let model = model::Model::from_embedded(&device);
        Ok(BurnSegNet { model, device, kernel: None, use_kernel: Cell::new(false) })
    }

    /// The `s1` graph (the generated code) with weights loaded at run time: the bytes of an
    /// export's `segmenter.safetensors` and the text of its `segmenter.json` (checked: arch
    /// `s1`, a 640x384 input and output).
    pub fn from_export(ctx: &Arc<GpuContext>, safetensors: &[u8], meta_json: &str) -> Result<BurnSegNet> {
        let meta: serde_json::Value = serde_json::from_str(meta_json).map_err(|e| anyhow!("parsing segmenter.json: {e}"))?;
        ensure!(meta["kind"] == "brandmask-segmenter", "segmenter.json: kind {} is not a brandmask segmenter", meta["kind"]);
        ensure!(meta["arch"] == "s1", "segmenter.json: arch {} (this build runs the s1 architecture)", meta["arch"]);
        for io in ["input", "output"] {
            ensure!(meta[io]["w"] == NET_W && meta[io]["h"] == NET_H, "segmenter.json: {io} is {}x{}, the s1 graph is {NET_W}x{NET_H}", meta[io]["w"], meta[io]["h"]);
        }
        let device = Device::from(ctx.cube_device.clone());
        let model = model::Model::from_safetensors(safetensors, &device)?;
        let kernel = Some(KernelNet::from_safetensors(ctx, safetensors)?);
        Ok(BurnSegNet { model, device, kernel, use_kernel: Cell::new(false) })
    }
}

impl SegNet for BurnSegNet {
    fn size(&self) -> (u32, u32) {
        (NET_W, NET_H)
    }

    fn new_input(&self) -> Result<NetInput> {
        let t = Tensor::<4>::empty([1, 3, NET_H as usize, NET_W as usize], &self.device);
        let buffer = tensor_buffer(&t)?;
        ensure!(buffer.len >= 3 * NET_W as usize * NET_H as usize, "input buffer too small ({} f32s)", buffer.len);
        Ok(NetInput { buffer, tensor: Box::new(t) })
    }

    fn run(&self, input: NetInput) -> Result<NetBuffer> {
        let NetInput { buffer, tensor } = input;
        drop(buffer);
        let x = *tensor.downcast::<Tensor<4>>().map_err(|_| anyhow!("input tensor of another net"))?;
        let y = match &self.kernel {
            Some(k) if self.use_kernel.get() => k.forward(&self.device, x)?,
            _ => self.model.forward(x),
        };
        let dims = y.dims();
        ensure!(dims == [1, 1, NET_H as usize, NET_W as usize], "unexpected output shape {dims:?}");
        tensor_buffer(&y)
    }

    fn read_input(&self, input: &NetInput) -> Result<Vec<f32>> {
        let t = input.tensor.downcast_ref::<Tensor<4>>().ok_or_else(|| anyhow!("input tensor of another net"))?;
        t.clone().into_data().try_to_vec::<f32>().map_err(|e| anyhow!("{e:?}"))
    }

    fn set_kernel_conv(&self, on: bool) -> bool {
        self.use_kernel.set(on && self.kernel.is_some());
        self.use_kernel.get()
    }
}

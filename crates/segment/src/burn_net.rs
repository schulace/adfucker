//! [`SegNet`] on Burn (=0.22.1, wgpu backend) running on our own wgpu device. The model code is
//! generated at build time by burn-onnx from model/segmenter.onnx (see build.rs), weights
//! embedded. The only module that names Burn / CubeCL types.

use anyhow::{anyhow, ensure, Result};
use burn::backend::wgpu::CubeBackend;
use burn::backend::Wgpu;
use burn::tensor::{Device, Tensor};

use brandmask_gpu::GpuContext;

use crate::net::{NetBuffer, NetInput, SegNet};

#[allow(clippy::all, unused)]
mod model {
    include!(concat!(env!("OUT_DIR"), "/model/segmenter.rs"));

    /// Burn's convolutions in the order of the generated graph, with the PyTorch names of the
    /// `s1` export's `segmenter.safetensors` (ml/seg_model.py module order: stem, downs (down,
    /// body), ups (proj, fuse), head). The architecture is the generated code's; only the
    /// weights come from the file.
    const S1_CONVS: [&str; 25] = [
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
        Ok(BurnSegNet { model, device })
    }

    /// The `s1` graph (the generated code) with weights loaded at run time: the bytes of an
    /// export's `segmenter.safetensors` and the text of its `segmenter.json` (checked: arch
    /// `s1`, a 640x384 input and output).
    pub fn from_export(ctx: &GpuContext, safetensors: &[u8], meta_json: &str) -> Result<BurnSegNet> {
        let meta: serde_json::Value = serde_json::from_str(meta_json).map_err(|e| anyhow!("parsing segmenter.json: {e}"))?;
        ensure!(meta["kind"] == "brandmask-segmenter", "segmenter.json: kind {} is not a brandmask segmenter", meta["kind"]);
        ensure!(meta["arch"] == "s1", "segmenter.json: arch {} (this build runs the s1 architecture)", meta["arch"]);
        for io in ["input", "output"] {
            ensure!(meta[io]["w"] == NET_W && meta[io]["h"] == NET_H, "segmenter.json: {io} is {}x{}, the s1 graph is {NET_W}x{NET_H}", meta[io]["w"], meta[io]["h"]);
        }
        let device = Device::from(ctx.cube_device.clone());
        let model = model::Model::from_safetensors(safetensors, &device)?;
        Ok(BurnSegNet { model, device })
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
        let y = self.model.forward(x);
        let dims = y.dims();
        ensure!(dims == [1, 1, NET_H as usize, NET_W as usize], "unexpected output shape {dims:?}");
        tensor_buffer(&y)
    }

    fn read_input(&self, input: &NetInput) -> Result<Vec<f32>> {
        let t = input.tensor.downcast_ref::<Tensor<4>>().ok_or_else(|| anyhow!("input tensor of another net"))?;
        t.clone().into_data().try_to_vec::<f32>().map_err(|e| anyhow!("{e:?}"))
    }
}

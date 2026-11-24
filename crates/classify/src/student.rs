//! The distilled stage-2 student CNN as a Burn graph, built at load time from the exported
//! layer list (`student_arch.json`) and raw weights (`student.safetensors`).
//!
//! Why not burn-onnx/burn-import: there is no burn-onnx release for burn 0.22.1, and the
//! importer generates Rust from one specific ONNX file at build time. The layer list is
//! the exporter's own description of the network (verified there against PyTorch to 3e-8),
//! needs five ops, and works unchanged for every student architecture (s_plain, s_ds,
//! s_wide), so new exports load without a rebuild. BatchNorm is folded into the
//! convolutions here (in f64), as in the ONNX graph.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use burn::tensor::module::conv2d;
use burn::tensor::ops::{ConvOptions, PadMode};
use burn::tensor::{activation, s, Tensor};
use serde::Deserialize;

use crate::burn_gpu::BurnGpu;
use crate::crops::Deskew;
use crate::model::{CropBatch, EmbedModel, Embeddings};
use crate::weights::SafetensorsFile;

#[derive(Deserialize)]
struct InputSpec {
    w: usize,
    h: usize,
    layout: String,
    channels: String,
    /// Students trained on deskewed views (train_student.py --rot deskew) get their crops deskewed.
    #[serde(default)]
    deskew: Option<Deskew>,
}

#[derive(Deserialize)]
struct NormalizeSpec {
    mean: [f64; 3],
    std: [f64; 3],
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum LayerSpec {
    ConvBn {
        #[serde(rename = "in")]
        input: String,
        out: String,
        conv: String,
        bn: String,
        cin: usize,
        cout: usize,
        k: usize,
        stride: usize,
        pad: usize,
        groups: usize,
        relu: bool,
    },
    Add {
        a: String,
        b: String,
        out: String,
        relu: bool,
    },
    GlobalAvgPool {
        #[serde(rename = "in")]
        input: String,
        out: String,
    },
    Linear {
        #[serde(rename = "in")]
        input: String,
        out: String,
        weight: String,
        bias: String,
        cin: usize,
        cout: usize,
    },
    L2Normalize {
        #[serde(rename = "in")]
        input: String,
        out: String,
        eps: f64,
    },
}

#[derive(Deserialize)]
struct ArchFile {
    kind: String,
    arch: String,
    input: InputSpec,
    normalize: NormalizeSpec,
    bn_eps: f64,
    layers: Vec<LayerSpec>,
    output: String,
}

/// How convolutions run. Burn's conv2d has only its direct kernel on WGSL backends (its GEMM
/// kernels need tensor-core instructions WGSL lacks); `Im2col` gathers the k x k taps
/// (strided window views, one copy) and runs one batched matmul per layer instead
/// (groups = 1 only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvMode {
    Direct,
    Im2col,
}

/// `k` x `k` convolution (zero padding `pad`, `stride`) as im2col + matmul: the taps of
/// each output pixel as [n, cin k k, ho wo] (channel-major, then ky, kx: the weight
/// layout), times w2 [1, cout, cin k k], plus b2 [1, cout, 1].
fn conv_im2col(x: Tensor<4>, w2: &Tensor<3>, b2: &Tensor<3>, k: usize, stride: usize, pad: usize) -> Tensor<4> {
    let [n, c, h, w] = x.dims();
    let (ho, wo) = ((h + 2 * pad - k) / stride + 1, (w + 2 * pad - k) / stride + 1);
    let xp = if pad > 0 { x.pad((pad, pad, pad, pad), PadMode::Constant(0.0)) } else { x };
    let cols = if k == 1 {
        xp.slice(s![.., .., 0..(ho - 1) * stride + 1; stride, 0..(wo - 1) * stride + 1; stride]).reshape([n, c, ho * wo])
    } else {
        // [n, c, ho, wo, k, k] window views -> [n, c, k, k, ho, wo] -> one gathering copy.
        let win: Tensor<6> = xp.unfold::<5, _>(2, k, stride).unfold(3, k, stride);
        win.permute([0, 1, 4, 5, 2, 3]).reshape([n, c * k * k, ho * wo])
    };
    let cout = w2.dims()[1];
    (w2.clone().matmul(cols) + b2.clone()).reshape([n, cout, ho, wo])
}

enum Op {
    /// Weights twice: [cout, cin/groups, k, k] for Burn's conv2d, and [1, cout, cin k k]
    /// (bias [1, cout, 1]) for the im2col form.
    Conv { w: Tensor<4>, b: Tensor<1>, w2: Tensor<3>, b2: Tensor<3>, k: usize, stride: usize, pad: usize, opts: ConvOptions<2>, relu: bool },
    Add { relu: bool },
    GlobalAvgPool,
    /// `x @ wt + b`, wt [cin, cout], b [1, cout].
    Linear { wt: Tensor<2>, b: Tensor<2> },
    L2Normalize { eps: f32 },
}

struct Layer {
    op: Op,
    /// Value slots read (1, or 2 for Add) and written.
    inputs: Vec<usize>,
    out: usize,
}

/// A layer's value: feature maps until the pool, vectors after.
#[derive(Clone)]
enum Value {
    Map(Tensor<4>),
    Vec(Tensor<2>),
}

pub struct StudentNet {
    pub arch: String,
    side: usize,
    dim: usize,
    /// Input normalisation folded to `x * scale + shift`, both [1, 3, 1, 1].
    scale: Tensor<4>,
    shift: Tensor<4>,
    layers: Vec<Layer>,
    n_slots: usize,
    output: usize,
    /// For each slot, the index of the last layer reading it (values are dropped after).
    last_use: Vec<usize>,
    conv_mode: ConvMode,
    deskew: Option<Deskew>,
}

/// Conv weight [cout, cin/groups, k, k] and BatchNorm folded: w * g / sqrt(v + eps),
/// beta - mean * g / sqrt(v + eps).
fn fold_bn(w: &[f32], gamma: &[f32], beta: &[f32], mean: &[f32], var: &[f32], eps: f64) -> (Vec<f32>, Vec<f32>) {
    let cout = gamma.len();
    let per = w.len() / cout;
    let mut wf = Vec::with_capacity(w.len());
    let mut bf = Vec::with_capacity(cout);
    for o in 0..cout {
        let s = gamma[o] as f64 / (var[o] as f64 + eps).sqrt();
        wf.extend(w[o * per..(o + 1) * per].iter().map(|&v| (v as f64 * s) as f32));
        bf.push((beta[o] as f64 - mean[o] as f64 * s) as f32);
    }
    (wf, bf)
}

impl StudentNet {
    /// Loads `student_arch.json` + `student.safetensors` from `dir`.
    pub fn load(gpu: &BurnGpu, dir: &Path) -> Result<StudentNet> {
        let arch_path = dir.join("student_arch.json");
        let text = fs::read_to_string(&arch_path).with_context(|| format!("reading {}", arch_path.display()))?;
        let wts = SafetensorsFile::open(&dir.join("student.safetensors"))?;
        StudentNet::from_parts(gpu, &text, wts, &arch_path)
    }

    /// The student from the text of `student_arch.json` and its `student.safetensors`
    /// (models loaded from memory, e.g. in the browser); `arch_path` names it in errors.
    pub fn from_parts(gpu: &BurnGpu, arch_json: &str, wts: SafetensorsFile, arch_path: &Path) -> Result<StudentNet> {
        let text = arch_json;
        let spec: ArchFile = serde_json::from_str(text).with_context(|| format!("parsing {}", arch_path.display()))?;
        ensure!(spec.kind == "brandmask-cls-student", "{}: kind {:?} is not a stage-2 student", arch_path.display(), spec.kind);
        ensure!(spec.input.w == spec.input.h && spec.input.layout == "NCHW" && spec.input.channels == "RGB", "{}: unsupported input spec", arch_path.display());

        let mut slots: HashMap<String, usize> = HashMap::from([("x".to_string(), 0)]);
        let slot_of = |slots: &HashMap<String, usize>, name: &str| slots.get(name).copied().with_context(|| format!("layer input {name:?} is not defined before use"));
        let mut layers = Vec::new();
        let mut dim = 0;
        for l in &spec.layers {
            let (op, inputs, out) = match l {
                LayerSpec::ConvBn { input, out, conv, bn, cin, cout, k, stride, pad, groups, relu } => {
                    let w = wts.f32(conv)?;
                    ensure!(w.shape == [*cout, cin / groups, *k, *k], "{conv}: shape {:?}, expected [{cout}, {}, {k}, {k}]", w.shape, cin / groups);
                    let get = |p: &str| wts.f32(&format!("{bn}.{p}")).map(|t| t.data);
                    let (gamma, beta, mean, var) = (get("weight")?, get("bias")?, get("running_mean")?, get("running_var")?);
                    ensure!([&gamma, &beta, &mean, &var].iter().all(|v| v.len() == *cout), "{bn}: BatchNorm size is not {cout}");
                    let (wf, bf) = fold_bn(&w.data, &gamma, &beta, &mean, &var, spec.bn_eps);
                    let op = Op::Conv {
                        w2: gpu.tensor(wf.clone(), [1, *cout, cin / groups * k * k]),
                        b2: gpu.tensor(bf.clone(), [1, *cout, 1]),
                        w: gpu.tensor(wf, [*cout, cin / groups, *k, *k]),
                        b: gpu.tensor(bf, [*cout]),
                        k: *k,
                        stride: *stride,
                        pad: *pad,
                        opts: ConvOptions::new([*stride, *stride], [*pad, *pad], [1, 1], *groups),
                        relu: *relu,
                    };
                    (op, vec![slot_of(&slots, input)?], out)
                }
                LayerSpec::Add { a, b, out, relu } => (Op::Add { relu: *relu }, vec![slot_of(&slots, a)?, slot_of(&slots, b)?], out),
                LayerSpec::GlobalAvgPool { input, out } => (Op::GlobalAvgPool, vec![slot_of(&slots, input)?], out),
                LayerSpec::Linear { input, out, weight, bias, cin, cout } => {
                    let w = wts.f32(weight)?;
                    let b = wts.f32(bias)?;
                    ensure!(w.shape == [*cout, *cin] && b.data.len() == *cout, "{weight}: shape {:?}, expected [{cout}, {cin}]", w.shape);
                    // Transposed on the host: [cin, cout].
                    let wt: Vec<f32> = (0..*cin).flat_map(|i| (0..*cout).map(move |o| (i, o))).map(|(i, o)| w.data[o * cin + i]).collect();
                    dim = *cout;
                    (Op::Linear { wt: gpu.tensor(wt, [*cin, *cout]), b: gpu.tensor(b.data, [1, *cout]) }, vec![slot_of(&slots, input)?], out)
                }
                LayerSpec::L2Normalize { input, out, eps } => (Op::L2Normalize { eps: *eps as f32 }, vec![slot_of(&slots, input)?], out),
            };
            if slots.contains_key(out) {
                bail!("{}: value {out:?} is written twice", arch_path.display());
            }
            let n = slots.len();
            slots.insert(out.clone(), n);
            layers.push(Layer { op, inputs, out: n });
        }
        let output = slot_of(&slots, &spec.output)?;
        ensure!(dim > 0, "{}: no linear layer, embedding size unknown", arch_path.display());
        let mut last_use = vec![usize::MAX; slots.len()];
        for (i, l) in layers.iter().enumerate() {
            for &s in &l.inputs {
                last_use[s] = i;
            }
        }
        let scale: Vec<f32> = spec.normalize.std.iter().map(|s| (1.0 / s) as f32).collect();
        let shift: Vec<f32> = spec.normalize.mean.iter().zip(&spec.normalize.std).map(|(m, s)| (-m / s) as f32).collect();
        Ok(StudentNet {
            deskew: spec.input.deskew,
            arch: spec.arch,
            side: spec.input.w,
            dim,
            scale: gpu.tensor(scale, [1, 3, 1, 1]),
            shift: gpu.tensor(shift, [1, 3, 1, 1]),
            layers,
            n_slots: slots.len(),
            output,
            last_use,
            conv_mode: ConvMode::Im2col,
        })
    }

    /// Chooses how convolutions run (default [`ConvMode::Im2col`]; the same results up to
    /// float rounding).
    pub fn set_conv_mode(&mut self, mode: ConvMode) {
        self.conv_mode = mode;
    }

    fn run(&self, x: Tensor<4>) -> Tensor<2> {
        let mut vals: Vec<Option<Value>> = vec![None; self.n_slots];
        vals[0] = Some(Value::Map(x * self.scale.clone() + self.shift.clone()));
        for (i, l) in self.layers.iter().enumerate() {
            let mut args: Vec<Value> = l.inputs.iter().map(|&s| vals[s].clone().expect("defined before use (checked at load)")).collect();
            for &s in &l.inputs {
                if self.last_use[s] == i && s != self.output {
                    vals[s] = None;
                }
            }
            let out = match (&l.op, args.remove(0)) {
                (Op::Conv { w, b, w2, b2, k, stride, pad, opts, relu }, Value::Map(x)) => {
                    let y = match self.conv_mode {
                        ConvMode::Im2col if opts.groups == 1 => conv_im2col(x, w2, b2, *k, *stride, *pad),
                        _ => conv2d(x, w.clone(), Some(b.clone()), opts.clone()),
                    };
                    Value::Map(if *relu { activation::relu(y) } else { y })
                }
                (Op::Add { relu }, Value::Map(a)) => {
                    let Value::Map(b) = args.remove(0) else { panic!("add of a vector and a feature map") };
                    let y = a + b;
                    Value::Map(if *relu { activation::relu(y) } else { y })
                }
                (Op::GlobalAvgPool, Value::Map(x)) => {
                    let [n, c, h, w] = x.dims();
                    Value::Vec(x.reshape([n, c, h * w]).mean_dim(2).reshape([n, c]))
                }
                (Op::Linear { wt, b }, Value::Vec(x)) => Value::Vec(x.matmul(wt.clone()) + b.clone()),
                (Op::L2Normalize { eps }, Value::Vec(x)) => {
                    let norm = (x.clone() * x.clone()).sum_dim(1).sqrt().clamp_min(*eps);
                    Value::Vec(x / norm)
                }
                _ => panic!("layer {i}: input has the wrong rank"),
            };
            vals[l.out] = Some(out);
        }
        match vals[self.output].take() {
            Some(Value::Vec(e)) => e,
            _ => panic!("the output is not a vector"),
        }
    }
}

impl EmbedModel for StudentNet {
    fn input_side(&self) -> usize {
        self.side
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn deskew(&self) -> Option<Deskew> {
        self.deskew
    }

    fn embed(&self, crops: &CropBatch) -> Embeddings {
        assert_eq!(crops.side(), self.side, "crop side");
        Embeddings { t: self.run(crops.t.clone()) }
    }
}

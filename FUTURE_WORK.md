# Future work

Ideas set aside for later. Each one says where it applies and what was already measured.

## 1. Optical-flow tracking in run2: two runtime-switchable modes

**When:** integrating the flow study (`crates/gpu/src/flow.rs`, `crates/track`, merged in 1a4c32e) into
the full pipeline (`crates/cli` run2: `carry_frames`, `mask_hold`, `reclassify_every`).

**Idea**
- **Keep it marked.** Once a region is classified as branding, track it with optical flow until it
  leaves the frame. Blur, occlusion or a bad angle on later frames should not un-mask it. This
  replaces the periodic `--reclassify-every 15` veto, because a logo that drops out for a few frames
  is worse than an occasional over-mask.
- **Two codepaths:**
  - **region flow**
  - **region flow + carried points (+ prior)**

  Both stay as separate, runnable paths that can be switched at runtime to hit a framerate target.
  Edge-only flow was dropped.

**Measured** (`reports/flow_tracking.md`, M2):

| method | IoU @ 30 frames | time @ 4 logos |
|---|---|---|
| block matching | 0.462 | — |
| region | 0.768 | 1.3–1.5 ms |
| region + carried + prior | 0.835 | 1.7–2.2 ms |
| edges | 0.764 | — |

Scenes with 16 or more moving logos are expected to be rare.

## 2. fp16 storage, fp32 compute in the inference kernels

**When:** optimising the Rust/CubeCL inference path for speed. It is currently fp32 throughout.

**Idea**
- **Storage:** keep activations (and weights) in GPU memory as **f16**.
- **Compute:** each kernel loads f16, converts to f32 **in registers**, does all its math in f32, and
  converts back to f16 only when it writes its output.
- **Why it helps:** the segmenter is memory-bound (thin layers at full resolution), so halving the bytes
  moved per layer is the main win. Keeping the math in f32 keeps accuracy and compatibility.
- **Don't expand into GPU memory.** Expanding f16 into f32 *buffers* in GPU memory would bring the
  DRAM traffic back.
- **Host transfers are already compact:** frames go up as u8, and the mask can come back as u8.

**Compatibility**
- **WGSL:** `pack2x16float` / `unpack2x16float` are core built-ins. They store two halves per `u32` and
  need no `shader-f16` feature, so they work on every wgpu backend, including drivers that don't
  expose f16.
- **Pascal-era NVIDIA (GTX 10xx):** f16 load and convert run at full speed; only f16 *arithmetic* is
  slow there. This scheme avoids that case.
- **bf16 alternative:** the top 16 bits of an f32. Decoding is `bits << 16` and encoding is a round plus
  shift, so it works anywhere with u32 ops. It keeps the full f32 range but has less precision
  (8 mantissa bits against fp16's 11).

**Conversion details** (if hand-written instead of using the built-ins)
- **f32 → f16:**
  - re-bias the exponent (127 → 15)
  - overflow (> 65504) becomes ∞
  - small values become subnormals or 0
  - round the mantissa to nearest-even, since truncation biases toward zero
- **f16 → f32:** exact, but still needs the exponent re-bias and subnormal normalisation.

**Measured** (2026-11-22, L6 grid checkpoint, 954 val frames, fp16 autocast on MPS, which also does the
conv *math* in fp16 and is therefore stricter than storage-only):
- Probabilities differ by a mean of 3.6e-5 and a max of 0.023.
- 0.007 % of pixels flip at the 0.05 threshold.
- solo@4, solo@8 and recall are identical to fp32.

// Segmenter output (f32 probability, pw columns per row) -> two packed 8-bit maps over the
// frame's w x h net pixels, 4 pixels per u32 word over the flat pixel index (the GpuGray
// layout): words [0, nw) the probability (round(p * 255)), words [nw, 2 nw) the mask (255 where
// p >= threshold, else 0). One invocation per word.

struct Params {
    w: u32,
    h: u32,
    pw: u32,
    nw: u32,
    threshold: f32,
    _a: u32,
    _b: u32,
    _c: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> prob: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) ng: vec3<u32>) {
    let word = gid.x + gid.y * ng.x * 256u;
    if (word >= P.nw) {
        return;
    }
    var pw = 0u;
    var mw = 0u;
    let n = P.w * P.h;
    for (var k = 0u; k < 4u; k++) {
        let i = word * 4u + k;
        if (i < n) {
            let y = i / P.w;
            let x = i - y * P.w;
            let p = clamp(prob[y * P.pw + x], 0.0, 1.0);
            pw |= u32(round(p * 255.0)) << (8u * k);
            if (p >= P.threshold) {
                mw |= 255u << (8u * k);
            }
        }
    }
    dst[word] = pw;
    dst[P.nw + word] = mw;
}

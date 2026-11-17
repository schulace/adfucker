// Fill, step 1: sum the colour of the patch pixels outside the mask (alpha 0) -> sums[0..4]
// = (r, g, b, count). Patch and ROI rectangles in frame coordinates.

struct Params {
    px0: u32,
    py0: u32,
    pw: u32,
    ph: u32,
    rx0: u32,
    ry0: u32,
    rw: u32,
    rh: u32,
    frame_w: u32,
    _a: u32,
    _b: u32,
    _c: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> frame: array<u32>;
@group(0) @binding(2) var<storage, read> alpha: array<u32>;
@group(0) @binding(3) var<storage, read_write> sums: array<atomic<u32>>;

fn alpha_at(fx: u32, fy: u32) -> u32 {
    if (fx < P.rx0 || fy < P.ry0 || fx >= P.rx0 + P.rw || fy >= P.ry0 + P.rh) {
        return 0u;
    }
    return alpha[(fy - P.ry0) * P.rw + fx - P.rx0];
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.pw || gid.y >= P.ph) {
        return;
    }
    let fx = P.px0 + gid.x;
    let fy = P.py0 + gid.y;
    if (alpha_at(fx, fy) != 0u) {
        return;
    }
    let c = frame[fy * P.frame_w + fx];
    atomicAdd(&sums[0], c & 0xffu);
    atomicAdd(&sums[1], (c >> 8u) & 0xffu);
    atomicAdd(&sums[2], (c >> 16u) & 0xffu);
    atomicAdd(&sums[3], 1u);
}

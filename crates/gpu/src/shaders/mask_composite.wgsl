// Max-composite one object's ROI alpha into the full-frame mask (one u32 per pixel).

struct Params {
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    frame_w: u32,
    _a: u32,
    _b: u32,
    _c: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> alpha: array<u32>;
@group(0) @binding(2) var<storage, read_write> frame_mask: array<atomic<u32>>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.w || gid.y >= P.h) {
        return;
    }
    let a = alpha[gid.y * P.w + gid.x];
    if (a != 0u) {
        atomicMax(&frame_mask[(P.y0 + gid.y) * P.frame_w + P.x0 + gid.x], a);
    }
}

// Mask region, step 2: alpha = 255 on solid pixels, else a linear ramp over the distance to
// the nearest solid pixel centre: max(0, 1 - d / (feather + 1)) (outward feather only).

struct Params {
    w: u32,
    h: u32,
    feather: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> bits: array<u32>;
@group(0) @binding(2) var<storage, read_write> alpha: array<u32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.w || gid.y >= P.h) {
        return;
    }
    let i = gid.y * P.w + gid.x;
    if ((bits[i] & 1u) != 0u) {
        alpha[i] = 255u;
        return;
    }
    let reach = P.feather + 1.0;
    let r = i32(ceil(reach));
    var best = 3.4e38;
    for (var dy = -r; dy <= r; dy++) {
        for (var dx = -r; dx <= r; dx++) {
            let x = i32(gid.x) + dx;
            let y = i32(gid.y) + dy;
            if (x < 0 || y < 0 || x >= i32(P.w) || y >= i32(P.h)) {
                continue;
            }
            if ((bits[u32(y) * P.w + u32(x)] & 1u) != 0u) {
                best = min(best, f32(dx * dx + dy * dy));
            }
        }
    }
    let a = max(0.0, 1.0 - sqrt(best) / reach);
    alpha[i] = u32(floor(a * 255.0 + 0.5));
}

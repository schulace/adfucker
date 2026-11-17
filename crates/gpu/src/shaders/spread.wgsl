// One separable pass of orientation spreading: OR of the T bits in the window
// [p - T/2, p - T/2 + T - 1] along x (vertical == 0) or y (vertical == 1).

struct Params {
    w: u32,
    h: u32,
    t: u32,
    vertical: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.w || gid.y >= P.h) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let half = i32(P.t / 2u);
    var v = 0u;
    for (var d = 0; d < i32(P.t); d++) {
        if (P.vertical == 1u) {
            let yy = y + d - half;
            if (yy >= 0 && yy < i32(P.h)) {
                v |= src[u32(yy) * P.w + gid.x];
            }
        } else {
            let xx = x + d - half;
            if (xx >= 0 && xx < i32(P.w)) {
                v |= src[gid.y * P.w + u32(xx)];
            }
        }
    }
    dst[gid.y * P.w + gid.x] = v;
}

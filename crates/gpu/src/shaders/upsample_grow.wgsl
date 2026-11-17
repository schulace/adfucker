// Mask upsampling, step 3: max filter over the (2r + 1)^2 neighbourhood (clamped at the
// borders) of a packed 8-bit alpha, so anti-aliased edge pixels the snap left partly
// uncovered are fully covered. One invocation per output word.

struct Params {
    w: u32,
    h: u32,
    r: i32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

fn at(x: i32, y: i32) -> u32 {
    let cx = u32(clamp(x, 0, i32(P.w) - 1));
    let cy = u32(clamp(y, 0, i32(P.h) - 1));
    let i = cy * P.w + cx;
    return (src[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word = gid.x + gid.y * 65535u * 256u;
    let n = P.w * P.h;
    if (word * 4u >= n) {
        return;
    }
    var out = 0u;
    for (var j = 0u; j < 4u; j++) {
        let p = word * 4u + j;
        if (p >= n) {
            break;
        }
        let x = i32(p % P.w);
        let y = i32(p / P.w);
        var m = 0u;
        for (var dy = -P.r; dy <= P.r; dy++) {
            for (var dx = -P.r; dx <= P.r; dx++) {
                m = max(m, at(x + dx, y + dy));
            }
        }
        out |= m << (8u * j);
    }
    dst[word] = out;
}

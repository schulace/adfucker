// Area-average resample of a packed 8-bit gray image (fractional box weights, like PIL's
// Image.BOX), optionally from a crop (x0, y0, sw, sh) of the source. Output packed 4 pixels
// per word; one invocation per output word. A 1:1 box over a crop is an exact crop copy.

struct Params {
    src_w: u32,
    x0: u32,
    y0: u32,
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

fn px(x: u32, y: u32) -> f32 {
    let i = (P.y0 + y) * P.src_w + P.x0 + x;
    return f32((src[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu);
}

fn sample(ox: u32, oy: u32) -> u32 {
    let sx = f32(P.sw) / f32(P.dw);
    let sy = f32(P.sh) / f32(P.dh);
    let ax = f32(ox) * sx;
    let bx = f32(ox + 1u) * sx;
    let ay = f32(oy) * sy;
    let by = f32(oy + 1u) * sy;
    let x_first = u32(floor(ax));
    let x_last = min(u32(ceil(bx)), P.sw);
    let y_first = u32(floor(ay));
    let y_last = min(u32(ceil(by)), P.sh);
    var acc = 0.0;
    for (var y = y_first; y < y_last; y++) {
        let wy = min(by, f32(y + 1u)) - max(ay, f32(y));
        var row = 0.0;
        for (var x = x_first; x < x_last; x++) {
            row += (min(bx, f32(x + 1u)) - max(ax, f32(x))) * px(x, y);
        }
        acc += wy * row;
    }
    // Round half up. WGSL lets division be off by a few ULP, so an exact .5 can come out a
    // hair below (it did on AMD); the 1e-4 nudge makes ties round up on every GPU.
    return u32(clamp(floor(acc / (sx * sy) + 0.5 + 1e-4), 0.0, 255.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word = gid.x + gid.y * 65535u * 256u;
    let n = P.dw * P.dh;
    if (word * 4u >= n) {
        return;
    }
    var out = 0u;
    for (var j = 0u; j < 4u; j++) {
        let p = word * 4u + j;
        if (p < n) {
            out |= sample(p % P.dw, p / P.dw) << (8u * j);
        }
    }
    dst[word] = out;
}

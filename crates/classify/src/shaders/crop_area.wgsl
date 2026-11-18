// Square frame crops -> side x side planar RGB floats (one NCHW crop after another), area
// resampled: each output pixel is the mean of the crop pixels it covers, with fractional
// weights at its edges (PIL Image.BOX). Crop pixels outside the frame repeat the nearest
// edge pixel (edge replication). Value = byte * scale. One invocation per output pixel.

struct Params {
    fw: u32,
    fh: u32,
    side: u32,
    n: u32,
    scale: f32,
    _a: u32,
    _b: u32,
    _c: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rgb: array<u32>;
// Per crop: top-left x, y in frame px (may be negative), side in px, unused.
@group(0) @binding(2) var<storage, read> squares: array<vec4<i32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

fn rgb_byte(k: u32) -> f32 {
    return f32((rgb[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let k = gid.z;
    if (ox >= P.side || oy >= P.side || k >= P.n) {
        return;
    }
    let sq = squares[k];
    let s = u32(sq.z);
    let step = f32(s) / f32(P.side);
    let ax = f32(ox) * step;
    let bx = f32(ox + 1u) * step;
    let ay = f32(oy) * step;
    let by = f32(oy + 1u) * step;
    var acc = vec3<f32>(0.0);
    for (var y = u32(floor(ay)); y < min(u32(ceil(by)), s); y++) {
        let wy = min(by, f32(y + 1u)) - max(ay, f32(y));
        let fy = u32(clamp(sq.y + i32(y), 0, i32(P.fh) - 1));
        for (var x = u32(floor(ax)); x < min(u32(ceil(bx)), s); x++) {
            let w = wy * (min(bx, f32(x + 1u)) - max(ax, f32(x)));
            let fx = u32(clamp(sq.x + i32(x), 0, i32(P.fw) - 1));
            let b = 3u * (fy * P.fw + fx);
            acc += w * vec3<f32>(rgb_byte(b), rgb_byte(b + 1u), rgb_byte(b + 2u));
        }
    }
    acc = acc * (P.scale / (step * step));
    let plane = P.side * P.side;
    let i = 3u * k * plane + oy * P.side + ox;
    dst[i] = acc.x;
    dst[i + plane] = acc.y;
    dst[i + 2u * plane] = acc.z;
}

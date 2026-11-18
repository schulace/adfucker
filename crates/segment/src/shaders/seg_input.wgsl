// RGB frame (3 bytes per pixel packed in u32 words) -> the segmenter's input: planar f32 RGB,
// pw x ph per plane, written into the net's input tensor. The frame is area-averaged to
// dw x dh (fractional box weights, like PIL Image.BOX), each value * scale + shift; rows and
// columns past dw x dh are 0. One invocation per output pixel.

struct Params {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    pw: u32,
    ph: u32,
    scale: f32,
    shift: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rgb: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn rgb_byte(k: u32) -> f32 {
    return f32((rgb[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    if (ox >= P.pw || oy >= P.ph) {
        return;
    }
    let n = P.pw * P.ph;
    let i = oy * P.pw + ox;
    if (ox >= P.dw || oy >= P.dh) {
        dst[i] = 0.0;
        dst[n + i] = 0.0;
        dst[2u * n + i] = 0.0;
        return;
    }
    let sx = f32(P.sw) / f32(P.dw);
    let sy = f32(P.sh) / f32(P.dh);
    let ax = f32(ox) * sx;
    let bx = f32(ox + 1u) * sx;
    let ay = f32(oy) * sy;
    let by = f32(oy + 1u) * sy;
    var acc = vec3<f32>(0.0);
    for (var y = u32(floor(ay)); y < min(u32(ceil(by)), P.sh); y++) {
        let wy = min(by, f32(y + 1u)) - max(ay, f32(y));
        for (var x = u32(floor(ax)); x < min(u32(ceil(bx)), P.sw); x++) {
            let w = wy * (min(bx, f32(x + 1u)) - max(ax, f32(x)));
            let k = 3u * (y * P.sw + x);
            acc += w * vec3<f32>(rgb_byte(k), rgb_byte(k + 1u), rgb_byte(k + 2u));
        }
    }
    acc = acc / (sx * sy);
    dst[i] = acc.x * P.scale + P.shift;
    dst[n + i] = acc.y * P.scale + P.shift;
    dst[2u * n + i] = acc.z * P.scale + P.shift;
}

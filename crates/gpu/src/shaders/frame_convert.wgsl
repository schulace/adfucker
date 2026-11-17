// Raw frame (any brandmask PixelFormat, planes uploaded as raw bytes at their own stride)
// -> RGB, 3 bytes per pixel packed in u32 words (the GpuRgb layout). One invocation per 4
// pixels = 3 output words, so every word is written by exactly one invocation.
//
// kind 0: packed RGB-ish, `bpp` bytes per pixel, R at byte `r_idx`, G at 1, B at `b_idx`.
// kind 1: gray, R = G = B.
// kind 2: NV12 (Y plane, interleaved U/V plane at half resolution).
// kind 3: planar YUV, chroma subsampled by 2^sx x 2^sy (I420: 1, 1; I444: 0, 0).
// YUV: R = Y' + rv Cr, G = Y' - gu Cb - gv Cr, B = Y' + bu Cb with Y' = (Y - y_off) y_scale,
// Cb = (U - 128) c_scale, Cr = (V - 128) c_scale (0..255 units); chroma nearest-neighbour.

struct Params {
    w: u32,
    n: u32,      // pixels
    words: u32,  // output words
    kind: u32,
    bpp: u32,
    r_idx: u32,
    b_idx: u32,
    sx: u32,
    sy: u32,
    off0: u32,   // plane byte offsets in `src`
    off1: u32,
    off2: u32,
    s0: u32,     // plane strides (bytes per row)
    s1: u32,
    s2: u32,
    _pad: u32,
    y_off: f32,
    y_scale: f32,
    c_scale: f32,
    rv: f32,
    gu: f32,
    gv: f32,
    bu: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> rgb: array<u32>;

fn byte_at(k: u32) -> u32 {
    return (src[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu;
}

fn to8(v: f32) -> u32 {
    return u32(clamp(floor(v + 0.5), 0.0, 255.0));
}

fn yuv(y: u32, u: u32, v: u32) -> vec3<u32> {
    let l = (f32(y) - P.y_off) * P.y_scale;
    let cb = (f32(u) - 128.0) * P.c_scale;
    let cr = (f32(v) - 128.0) * P.c_scale;
    return vec3<u32>(to8(l + P.rv * cr), to8(l - P.gu * cb - P.gv * cr), to8(l + P.bu * cb));
}

fn pixel(p: u32) -> vec3<u32> {
    let x = p % P.w;
    let y = p / P.w;
    switch P.kind {
        case 0u: {
            let b = P.off0 + y * P.s0 + x * P.bpp;
            return vec3<u32>(byte_at(b + P.r_idx), byte_at(b + 1u), byte_at(b + P.b_idx));
        }
        case 1u: {
            let g = byte_at(P.off0 + y * P.s0 + x);
            return vec3<u32>(g, g, g);
        }
        case 2u: {
            let c = P.off1 + (y >> 1u) * P.s1 + (x >> 1u) * 2u;
            return yuv(byte_at(P.off0 + y * P.s0 + x), byte_at(c), byte_at(c + 1u));
        }
        default: {
            let cx = x >> P.sx;
            let cy = y >> P.sy;
            return yuv(byte_at(P.off0 + y * P.s0 + x), byte_at(P.off1 + cy * P.s1 + cx), byte_at(P.off2 + cy * P.s2 + cx));
        }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = gid.x + gid.y * 65535u * 256u;
    let p0 = q * 4u;
    if (p0 >= P.n) {
        return;
    }
    // 12 output bytes for pixels p0 .. p0 + 3 (zero past the last pixel).
    var bytes: array<u32, 12>;
    for (var j = 0u; j < 4u; j++) {
        var c = vec3<u32>(0u, 0u, 0u);
        if (p0 + j < P.n) {
            c = pixel(p0 + j);
        }
        bytes[3u * j] = c.x;
        bytes[3u * j + 1u] = c.y;
        bytes[3u * j + 2u] = c.z;
    }
    for (var k = 0u; k < 3u; k++) {
        let wi = 3u * q + k;
        if (wi < P.words) {
            rgb[wi] = bytes[4u * k] | (bytes[4u * k + 1u] << 8u) | (bytes[4u * k + 2u] << 16u) | (bytes[4u * k + 3u] << 24u);
        }
    }
}

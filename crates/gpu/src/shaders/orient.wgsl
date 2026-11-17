// Sobel gradients (edges clamped) -> one orientation bit per pixel: bit b set when the
// gradient magnitude >= mag_thresh and its angle, folded into [0, pi), falls in bin b of 8.
// Same quantisation as brandmask_library::edges::quantise (contrast polarity ignored).

const PI: f32 = 3.14159265358979;

struct Params {
    w: u32,
    h: u32,
    mag_thresh: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> img: array<u32>; // 8-bit gray, 4 pixels per word
@group(0) @binding(2) var<storage, read_write> bits: array<u32>;

fn px(x: i32, y: i32) -> f32 {
    let cx = u32(clamp(x, 0, i32(P.w) - 1));
    let cy = u32(clamp(y, 0, i32(P.h) - 1));
    let i = cy * P.w + cx;
    return f32((img[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.w || gid.y >= P.h) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let gx = (px(x + 1, y - 1) + 2.0 * px(x + 1, y) + px(x + 1, y + 1)) - (px(x - 1, y - 1) + 2.0 * px(x - 1, y) + px(x - 1, y + 1));
    let gy = (px(x - 1, y + 1) + 2.0 * px(x, y + 1) + px(x + 1, y + 1)) - (px(x - 1, y - 1) + 2.0 * px(x, y - 1) + px(x + 1, y - 1));
    var b = 0u;
    if (sqrt(gx * gx + gy * gy) >= P.mag_thresh) {
        var a = atan2(gy, gx);
        if (a < 0.0) {
            a += PI;
        }
        if (a >= PI) {
            a -= PI;
        }
        b = 1u << min(u32(a / PI * 8.0), 7u);
    }
    bits[gid.y * P.w + gid.x] = b;
}

// Rectified gray crops of text lines from the RGB frame (crates/gpu/src/text.rs). Crop i is
// height x width[i] px of the frame rectangle origin + d * a + n * b, a in [0, length),
// b in [0, line height); each crop px averages nsx x nsy clamp-to-edge bilinear samples
// (pixel centres at integer + 0.5), gray = 0.299 R + 0.587 G + 0.114 B, written as
// gray * scale + shift into a [N][1][height][max_w] f32 tensor; px past width[i] are 0.
// Mirrors sample_crop() in ml/train_text.py.

struct Params {
    frame_w: u32,
    frame_h: u32,
    n: u32,
    height: u32,
    max_w: u32,
    scale: f32,
    shift: f32,
    _pad: u32,
}

struct Crop {
    ox: f32,
    oy: f32,
    dx: f32,
    dy: f32,
    nx: f32,
    ny: f32,
    step_u: f32,
    step_v: f32,
    width: u32,
    nsx: u32,
    nsy: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rgb: array<u32>;
@group(0) @binding(2) var<storage, read> crops: array<Crop>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

fn byte_at(k: u32) -> f32 {
    return f32((rgb[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu);
}

fn pixel(x: u32, y: u32) -> vec3<f32> {
    let k = 3u * (y * P.frame_w + x);
    return vec3<f32>(byte_at(k), byte_at(k + 1u), byte_at(k + 2u));
}

fn bilinear(px: f32, py: f32) -> vec3<f32> {
    let x = clamp(px - 0.5, 0.0, f32(P.frame_w - 1u));
    let y = clamp(py - 0.5, 0.0, f32(P.frame_h - 1u));
    let x0 = min(u32(floor(x)), max(P.frame_w, 2u) - 2u);
    let y0 = min(u32(floor(y)), max(P.frame_h, 2u) - 2u);
    let fx = x - f32(x0);
    let fy = y - f32(y0);
    let x1 = min(x0 + 1u, P.frame_w - 1u);
    let y1 = min(y0 + 1u, P.frame_h - 1u);
    return pixel(x0, y0) * (1.0 - fx) * (1.0 - fy) + pixel(x1, y0) * fx * (1.0 - fy) + pixel(x0, y1) * (1.0 - fx) * fy + pixel(x1, y1) * fx * fy;
}

@compute @workgroup_size(16, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cx = gid.x;
    let cy = gid.y;
    let i = gid.z;
    if (cx >= P.max_w || cy >= P.height || i >= P.n) {
        return;
    }
    let out = (i * P.height + cy) * P.max_w + cx;
    let c = crops[i];
    if (cx >= c.width) {
        dst[out] = 0.0;
        return;
    }
    var acc = vec3<f32>(0.0);
    for (var j = 0u; j < c.nsy; j++) {
        let b = (f32(cy) + (f32(j) + 0.5) / f32(c.nsy)) * c.step_v;
        for (var k = 0u; k < c.nsx; k++) {
            let a = (f32(cx) + (f32(k) + 0.5) / f32(c.nsx)) * c.step_u;
            acc += bilinear(c.ox + c.dx * a + c.nx * b, c.oy + c.dy * a + c.ny * b);
        }
    }
    let rgbv = acc / f32(c.nsx * c.nsy);
    let gray = 0.299 * rgbv.x + 0.587 * rgbv.y + 0.114 * rgbv.z;
    dst[out] = gray * P.scale + P.shift;
}

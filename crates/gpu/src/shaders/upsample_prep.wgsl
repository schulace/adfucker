// Mask upsampling, step 1 (low resolution, one invocation per low-res cell): the cell's
// area-average guide colour (fractional box weights over its full-res footprint), packed in
// bits 0..23, and bit 24 = the 5x5 cell neighbourhood (clamped at the borders) has one alpha
// value, so step 2 can copy that value without looking further.

struct Params {
    gw: u32,
    gh: u32,
    lw: u32,
    lh: u32,
    fx: f32, // guide px per cell, x
    fy: f32,
    _a: u32,
    _b: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> guide: array<u32>;
@group(0) @binding(2) var<storage, read> low: array<u32>;
@group(0) @binding(3) var<storage, read_write> cells: array<u32>;

fn guide_byte(k: u32) -> f32 {
    return f32((guide[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu);
}

fn low_byte(x: i32, y: i32) -> u32 {
    let cx = u32(clamp(x, 0, i32(P.lw) - 1));
    let cy = u32(clamp(y, 0, i32(P.lh) - 1));
    let i = cy * P.lw + cx;
    return (low[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.lw || gid.y >= P.lh) {
        return;
    }
    let ax = f32(gid.x) * P.fx;
    let bx = min(f32(gid.x + 1u) * P.fx, f32(P.gw));
    let ay = f32(gid.y) * P.fy;
    let by = min(f32(gid.y + 1u) * P.fy, f32(P.gh));
    let x_first = min(u32(floor(ax)), P.gw - 1u);
    let x_last = max(min(u32(ceil(bx)), P.gw), x_first + 1u);
    let y_first = min(u32(floor(ay)), P.gh - 1u);
    let y_last = max(min(u32(ceil(by)), P.gh), y_first + 1u);
    var acc = vec3<f32>(0.0);
    var area = 0.0;
    for (var y = y_first; y < y_last; y++) {
        let wy = max(min(by, f32(y + 1u)) - max(ay, f32(y)), 0.0);
        for (var x = x_first; x < x_last; x++) {
            let w = wy * max(min(bx, f32(x + 1u)) - max(ax, f32(x)), 0.0);
            let k = 3u * (y * P.gw + x);
            acc += w * vec3<f32>(guide_byte(k), guide_byte(k + 1u), guide_byte(k + 2u));
            area += w;
        }
    }
    let c = vec3<u32>(clamp(floor(acc / max(area, 1e-6) + 0.5), vec3<f32>(0.0), vec3<f32>(255.0)));
    let x = i32(gid.x);
    let y = i32(gid.y);
    let a0 = low_byte(x, y);
    var same = true;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            if (low_byte(x + dx, y + dy) != a0) {
                same = false;
            }
        }
    }
    cells[gid.y * P.lw + gid.x] = c.x | (c.y << 8u) | (c.z << 16u) | select(0u, 1u << 24u, same);
}

// Block matching between two gray frames of the same size (8-bit, 4 pixels per u32 word).
// One workgroup per (shift, box): the sum of |prev(p) - cur(p + shift)| over a grid x grid
// sample of the box's pixels in `prev`, and the number of samples whose shifted position is
// inside the frame. Shifts cover [-radius, radius]^2, index = (dy + r) * (2r + 1) + (dx + r).

struct Params {
    w: u32,
    h: u32,
    radius: u32,
    grid: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> prev: array<u32>;
@group(0) @binding(2) var<storage, read> cur: array<u32>;
// x0, y0, x1, y1 (exclusive) per box, in the frames' pixels
@group(0) @binding(3) var<storage, read> boxes: array<vec4<u32>>;
// (sum of absolute differences, samples) per (box, shift)
@group(0) @binding(4) var<storage, read_write> out: array<vec2<f32>>;

var<workgroup> s_sum: array<f32, 64>;
var<workgroup> s_n: array<f32, 64>;

fn px_prev(x: u32, y: u32) -> f32 {
    let i = y * P.w + x;
    return f32((prev[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu);
}

fn px_cur(x: u32, y: u32) -> f32 {
    let i = y * P.w + x;
    return f32((cur[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let side = 2u * P.radius + 1u;
    let shift = wg.x;
    let b = wg.y;
    let dx = i32(shift % side) - i32(P.radius);
    let dy = i32(shift / side) - i32(P.radius);
    let bx = boxes[b];
    let bw = max(bx.z - bx.x, 1u);
    let bh = max(bx.w - bx.y, 1u);
    let g = P.grid;
    var sum = 0.0;
    var n = 0.0;
    for (var k = li; k < g * g; k += 64u) {
        let sx = min(bx.x + (k % g) * bw / g, P.w - 1u);
        let sy = min(bx.y + (k / g) * bh / g, P.h - 1u);
        let tx = i32(sx) + dx;
        let ty = i32(sy) + dy;
        if (tx >= 0 && ty >= 0 && tx < i32(P.w) && ty < i32(P.h)) {
            sum += abs(px_prev(sx, sy) - px_cur(u32(tx), u32(ty)));
            n += 1.0;
        }
    }
    s_sum[li] = sum;
    s_n[li] = n;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (li < s) {
            s_sum[li] += s_sum[li + s];
            s_n[li] += s_n[li + s];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        out[b * side * side + shift] = vec2<f32>(s_sum[0], s_n[0]);
    }
}

// One box-blur pass (running sum, radius r, edges clamped) over a vec4 patch buffer: along
// rows (vertical = 0, one invocation per row) or columns (vertical = 1, one per column).

struct Params {
    w: u32,
    h: u32,
    r: u32,
    vertical: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;

fn at(line: u32, k: i32, n: u32) -> vec4<f32> {
    let kk = u32(clamp(k, 0, i32(n) - 1));
    if (P.vertical == 0u) {
        return src[line * P.w + kk];
    }
    return src[kk * P.w + line];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let line = gid.x;
    var n = P.w;
    var lines = P.h;
    if (P.vertical != 0u) {
        n = P.h;
        lines = P.w;
    }
    if (line >= lines) {
        return;
    }
    let r = i32(P.r);
    let norm = f32(2 * r + 1);
    var acc = vec4<f32>(0.0);
    for (var i = -r; i <= r; i++) {
        acc += at(line, i, n);
    }
    for (var k = 0u; k < n; k++) {
        let v = acc / norm;
        if (P.vertical == 0u) {
            dst[line * P.w + k] = v;
        } else {
            dst[k * P.w + line] = v;
        }
        acc += at(line, i32(k) + r + 1, n) - at(line, i32(k) - r, n);
    }
}

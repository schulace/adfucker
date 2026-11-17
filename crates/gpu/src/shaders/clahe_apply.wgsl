// CLAHE step 2: per pixel, bilinear blend of the 4 nearest tiles' LUTs. One invocation per
// output word (4 packed pixels).

struct Params {
    w: u32,
    h: u32,
    tiles: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> img: array<u32>;
@group(0) @binding(2) var<storage, read> luts: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;

fn lut(tx: u32, ty: u32, v: u32) -> f32 {
    return f32(luts[(ty * P.tiles + tx) * 256u + v]);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word = gid.x + gid.y * 65535u * 256u;
    let n = P.w * P.h;
    if (word * 4u >= n) {
        return;
    }
    let tw = max(f32(P.w) / f32(P.tiles), 1.0);
    let th = max(f32(P.h) / f32(P.tiles), 1.0);
    let tmax = f32(P.tiles) - 1.0;
    var out = 0u;
    for (var j = 0u; j < 4u; j++) {
        let p = word * 4u + j;
        if (p >= n) {
            break;
        }
        let x = p % P.w;
        let y = p / P.w;
        let v = (img[p >> 2u] >> ((p & 3u) * 8u)) & 0xffu;
        let fx = clamp((f32(x) + 0.5) / tw - 0.5, 0.0, tmax);
        let fy = clamp((f32(y) + 0.5) / th - 0.5, 0.0, tmax);
        let x0 = u32(floor(fx));
        let y0 = u32(floor(fy));
        let x1 = min(x0 + 1u, P.tiles - 1u);
        let y1 = min(y0 + 1u, P.tiles - 1u);
        let ax = fx - f32(x0);
        let ay = fy - f32(y0);
        let top = lut(x0, y0, v) * (1.0 - ax) + lut(x1, y0, v) * ax;
        let bot = lut(x0, y1, v) * (1.0 - ax) + lut(x1, y1, v) * ax;
        out |= u32(clamp(floor(top * (1.0 - ay) + bot * ay + 0.5), 0.0, 255.0)) << (8u * j);
    }
    dst[word] = out;
}

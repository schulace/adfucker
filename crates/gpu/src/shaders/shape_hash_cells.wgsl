// Cell map for the hashing shape matcher: one orientation mask per anchor-grid cell (i, j),
// the OR of the spread map over the cell's T x T pixels [T*i, T*i + T) x [T*j, T*j + T),
// leaving out pixels with more than `pixel_bits` orientations (texture: worth little in the
// score, and they would make every key match).
//
// Exactness: an anchor a (multiple of T) plus a template offset d in window cell c lands in
// grid cell (a / T + c); a feature that scores an exact-bin hit there on a pixel with at most
// `pixel_bits` orientations therefore has its bin in that cell's mask.

struct Params {
    w: u32,
    h: u32,
    gw: u32,
    gh: u32,
    t: u32,
    pixel_bits: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> spread: array<u32>;
@group(0) @binding(2) var<storage, read_write> cells: array<u32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.gw || gid.y >= P.gh) {
        return;
    }
    let x0 = gid.x * P.t;
    let y0 = gid.y * P.t;
    let x1 = min(x0 + P.t, P.w);
    let y1 = min(y0 + P.t, P.h);
    var m = 0u;
    for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
            let b = spread[y * P.w + x];
            if (countOneBits(b) <= P.pixel_bits) {
                m |= b;
            }
        }
    }
    cells[gid.y * P.gw + gid.x] = m;
}

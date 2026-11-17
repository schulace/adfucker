// CLAHE step 1: one workgroup per tile builds the tile's clipped histogram and its 256-entry
// equalisation LUT (same tiling, clipping and rounding as the CPU version it replaces).

struct Params {
    w: u32,
    h: u32,
    tiles: u32,
    clip_limit: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> img: array<u32>;
@group(0) @binding(2) var<storage, read_write> luts: array<u32>; // [tile][256]

var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> excess: atomic<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let tx = wid.x;
    let ty = wid.y;
    let tw = max(f32(P.w) / f32(P.tiles), 1.0);
    let th = max(f32(P.h) / f32(P.tiles), 1.0);
    let x0 = u32(f32(tx) * tw);
    let y0 = u32(f32(ty) * th);
    let x1 = min(u32(f32(tx + 1u) * tw), P.w);
    let y1 = min(u32(f32(ty + 1u) * th), P.h);
    atomicStore(&hist[li], 0u);
    if (li == 0u) {
        atomicStore(&excess, 0u);
    }
    workgroupBarrier();
    let tile_w = x1 - x0;
    let count = tile_w * (y1 - y0);
    for (var k = li; k < count; k += 256u) {
        let i = (y0 + k / tile_w) * P.w + x0 + k % tile_w;
        atomicAdd(&hist[(img[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu], 1u);
    }
    workgroupBarrier();
    let n = max(count, 1u);
    let limit = max(u32(P.clip_limit * f32(n) / 256.0), 1u);
    let v = atomicLoad(&hist[li]);
    if (v > limit) {
        atomicAdd(&excess, v - limit);
        atomicStore(&hist[li], limit);
    }
    workgroupBarrier();
    if (li == 0u) {
        let add = atomicLoad(&excess) / 256u;
        var cdf = 0u;
        let base = (ty * P.tiles + tx) * 256u;
        for (var i = 0u; i < 256u; i++) {
            cdf += atomicLoad(&hist[i]) + add;
            luts[base + i] = u32(min(floor(f32(cdf) / f32(n) * 255.0 + 0.5), 255.0));
        }
    }
}

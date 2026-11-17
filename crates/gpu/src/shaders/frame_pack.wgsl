// Working frame (one u32 per pixel) -> RGB bytes packed in words, or a full-frame mask (one
// u32 per pixel, 0..255) -> 8-bit gray packed in words (mode 1). One invocation per output word.

struct Params {
    n_bytes: u32,
    mode: u32,
    _a: u32,
    _b: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> px: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word = gid.x + gid.y * 65535u * 256u;
    if (word * 4u >= P.n_bytes) {
        return;
    }
    var v = 0u;
    for (var j = 0u; j < 4u; j++) {
        let k = word * 4u + j;
        if (k >= P.n_bytes) {
            break;
        }
        var b = 0u;
        if (P.mode == 0u) {
            b = (px[k / 3u] >> ((k % 3u) * 8u)) & 0xffu;
        } else {
            b = min(px[k], 255u);
        }
        v |= b << (8u * j);
    }
    out[word] = v;
}

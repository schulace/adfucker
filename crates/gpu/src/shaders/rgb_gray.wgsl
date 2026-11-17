// RGB (3 bytes per pixel, packed in u32 words) -> 8-bit gray packed 4 pixels per word:
// gray = round(0.299 R + 0.587 G + 0.114 B). One invocation per output word.

struct Params {
    n: u32, // pixels
    _a: u32,
    _b: u32,
    _c: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rgb: array<u32>;
@group(0) @binding(2) var<storage, read_write> gray: array<u32>;

fn rgb_byte(k: u32) -> f32 {
    return f32((rgb[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word = gid.x + gid.y * 65535u * 256u;
    if (word * 4u >= P.n) {
        return;
    }
    var out = 0u;
    for (var j = 0u; j < 4u; j++) {
        let p = word * 4u + j;
        if (p < P.n) {
            let l = 0.299 * rgb_byte(3u * p) + 0.587 * rgb_byte(3u * p + 1u) + 0.114 * rgb_byte(3u * p + 2u);
            out |= u32(clamp(floor(l + 0.5), 0.0, 255.0)) << (8u * j);
        }
    }
    gray[word] = out;
}

// RGB bytes (3 per pixel, packed in words) -> one u32 per pixel (r | g << 8 | b << 16), the
// working frame that fills write into (one word per pixel: no write races).

struct Params {
    n: u32,
    _a: u32,
    _b: u32,
    _c: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rgb: array<u32>;
@group(0) @binding(2) var<storage, read_write> px: array<u32>;

fn byte_at(k: u32) -> u32 {
    return (rgb[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x + gid.y * 65535u * 256u;
    if (i >= P.n) {
        return;
    }
    px[i] = byte_at(3u * i) | (byte_at(3u * i + 1u) << 8u) | (byte_at(3u * i + 2u) << 16u);
}

// Fill, step 2: the patch buffer (vec4 per pixel) the blur / inpaint works on: the
// surrounding mean colour on masked pixels (so the logo's own colours cannot leak), the
// frame elsewhere. mode 1 (pixelate): the mean of each block of the frame.

struct Params {
    px0: u32,
    py0: u32,
    pw: u32,
    ph: u32,
    rx0: u32,
    ry0: u32,
    rw: u32,
    rh: u32,
    frame_w: u32,
    mode: u32,
    block: u32,
    _c: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> frame: array<u32>;
@group(0) @binding(2) var<storage, read> alpha: array<u32>;
@group(0) @binding(3) var<storage, read> sums: array<u32>;
@group(0) @binding(4) var<storage, read_write> buf: array<vec4<f32>>;

fn alpha_at(fx: u32, fy: u32) -> u32 {
    if (fx < P.rx0 || fy < P.ry0 || fx >= P.rx0 + P.rw || fy >= P.ry0 + P.rh) {
        return 0u;
    }
    return alpha[(fy - P.ry0) * P.rw + fx - P.rx0];
}

fn rgb(c: u32) -> vec4<f32> {
    return vec4<f32>(f32(c & 0xffu), f32((c >> 8u) & 0xffu), f32((c >> 16u) & 0xffu), 0.0);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.pw || gid.y >= P.ph) {
        return;
    }
    let i = gid.y * P.pw + gid.x;
    if (P.mode == 1u) {
        let bx = gid.x / P.block * P.block;
        let by = gid.y / P.block * P.block;
        var acc = vec4<f32>(0.0);
        var n = 0.0;
        for (var y = by; y < min(by + P.block, P.ph); y++) {
            for (var x = bx; x < min(bx + P.block, P.pw); x++) {
                acc += rgb(frame[(P.py0 + y) * P.frame_w + P.px0 + x]);
                n += 1.0;
            }
        }
        buf[i] = acc / n;
        return;
    }
    let fx = P.px0 + gid.x;
    let fy = P.py0 + gid.y;
    if (alpha_at(fx, fy) != 0u) {
        if (sums[3] == 0u) {
            buf[i] = vec4<f32>(128.0, 128.0, 128.0, 0.0);
        } else {
            let n = f32(sums[3]);
            buf[i] = vec4<f32>(f32(sums[0]) / n, f32(sums[1]) / n, f32(sums[2]) / n, 0.0);
        }
    } else {
        buf[i] = rgb(frame[fy * P.frame_w + fx]);
    }
}

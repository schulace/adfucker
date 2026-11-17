// One Jacobi diffusion step over the patch: masked pixels take the mean of their 4-neighbours
// (inside the patch), others keep their value.

struct Params {
    pw: u32,
    ph: u32,
    px0: u32,
    py0: u32,
    rx0: u32,
    ry0: u32,
    rw: u32,
    rh: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> alpha: array<u32>;
@group(0) @binding(2) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4<f32>>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.pw || gid.y >= P.ph) {
        return;
    }
    let i = gid.y * P.pw + gid.x;
    let fx = P.px0 + gid.x;
    let fy = P.py0 + gid.y;
    var a = 0u;
    if (fx >= P.rx0 && fy >= P.ry0 && fx < P.rx0 + P.rw && fy < P.ry0 + P.rh) {
        a = alpha[(fy - P.ry0) * P.rw + fx - P.rx0];
    }
    if (a == 0u) {
        dst[i] = src[i];
        return;
    }
    var acc = vec4<f32>(0.0);
    var k = 0.0;
    if (gid.x > 0u) { acc += src[i - 1u]; k += 1.0; }
    if (gid.x + 1u < P.pw) { acc += src[i + 1u]; k += 1.0; }
    if (gid.y > 0u) { acc += src[i - P.pw]; k += 1.0; }
    if (gid.y + 1u < P.ph) { acc += src[i + P.pw]; k += 1.0; }
    dst[i] = acc / k;
}

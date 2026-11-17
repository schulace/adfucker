// Fill, last step: blend the fill colour into the working frame by alpha:
// out = round(fill * a + frame * (1 - a)). mode 0: fill = buffer + N(0, noise) (same noise
// for the 3 channels, hashed from seed and pixel); mode 1: fill = buffer; mode 2: solid rgb.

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
    seed: u32,
    solid: u32,
    noise: f32,
    _a: u32,
    _b: u32,
    _c: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> alpha: array<u32>;
@group(0) @binding(2) var<storage, read> buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> frame: array<u32>;

fn hash(x: u32) -> u32 {
    var h = x;
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h *= 0x846ca68bu;
    h ^= h >> 16u;
    return h;
}

fn gauss(i: u32) -> f32 {
    let a = hash(P.seed ^ hash(2u * i));
    let b = hash(P.seed ^ hash(2u * i + 1u));
    let u1 = (f32(a >> 8u) + 1.0) / 16777217.0;
    let u2 = f32(b >> 8u) / 16777216.0;
    return sqrt(-2.0 * log(u1)) * cos(6.2831853 * u2);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.pw || gid.y >= P.ph) {
        return;
    }
    let fx = P.px0 + gid.x;
    let fy = P.py0 + gid.y;
    if (fx < P.rx0 || fy < P.ry0 || fx >= P.rx0 + P.rw || fy >= P.ry0 + P.rh) {
        return;
    }
    let a = f32(alpha[(fy - P.ry0) * P.rw + fx - P.rx0]) / 255.0;
    if (a <= 0.0) {
        return;
    }
    let i = gid.y * P.pw + gid.x;
    var fill = buf[i].xyz;
    if (P.mode == 0u) {
        fill += vec3<f32>(gauss(i) * P.noise);
    } else if (P.mode == 2u) {
        fill = vec3<f32>(f32(P.solid & 0xffu), f32((P.solid >> 8u) & 0xffu), f32((P.solid >> 16u) & 0xffu));
    }
    let fi = fy * P.frame_w + fx;
    let c = frame[fi];
    let old = vec3<f32>(f32(c & 0xffu), f32((c >> 8u) & 0xffu), f32((c >> 16u) & 0xffu));
    let o = clamp(floor(fill * a + old * (1.0 - a) + 0.5), vec3<f32>(0.0), vec3<f32>(255.0));
    frame[fi] = u32(o.x) | (u32(o.y) << 8u) | (u32(o.z) << 16u);
}

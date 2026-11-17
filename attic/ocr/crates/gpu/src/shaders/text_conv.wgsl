// One 2-D convolution layer of the text branch nets (crates/gpu/src/text.rs): a batch of N
// images (NCHW, f32), separate kernel height/width, stride, dilation and zero padding per
// axis, optional ReLU. One invocation per output element: workgroup 8x8 output pixels,
// workgroup_id.z = image * cout + output channel. weight layout [cout][cin][kh][kw].

struct Params {
    n: u32,
    cin: u32,
    cout: u32,
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    kh: u32,
    kw: u32,
    sh: u32,
    sw: u32,
    dh: u32,
    dw: u32,
    ph: u32,
    pw: u32,
    relu: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let img = gid.z / P.cout;
    let oc = gid.z % P.cout;
    if (ox >= P.out_w || oy >= P.out_h || img >= P.n) {
        return;
    }
    var acc = bias[oc];
    let x0 = i32(ox * P.sw) - i32(P.pw);
    let y0 = i32(oy * P.sh) - i32(P.ph);
    let plane = P.in_w * P.in_h;
    for (var ic = 0u; ic < P.cin; ic++) {
        let wbase = (oc * P.cin + ic) * P.kh * P.kw;
        let sbase = (img * P.cin + ic) * plane;
        for (var ky = 0u; ky < P.kh; ky++) {
            let yy = y0 + i32(ky * P.dh);
            if (yy < 0 || yy >= i32(P.in_h)) {
                continue;
            }
            for (var kx = 0u; kx < P.kw; kx++) {
                let xx = x0 + i32(kx * P.dw);
                if (xx < 0 || xx >= i32(P.in_w)) {
                    continue;
                }
                acc += weight[wbase + ky * P.kw + kx] * src[sbase + u32(yy) * P.in_w + u32(xx)];
            }
        }
    }
    if (P.relu != 0u) {
        acc = max(acc, 0.0);
    }
    dst[((img * P.cout + oc) * P.out_h + oy) * P.out_w + ox] = acc;
}

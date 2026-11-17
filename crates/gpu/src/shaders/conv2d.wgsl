// One 2-D convolution layer (CHW, f32, zero padding) of the branding-region proposal net.
// One invocation per output element: workgroup 8x8 output pixels, workgroup_id.z = output
// channel. weight layout [cout][cin][k][k] (PyTorch's), optional ReLU.

struct Params {
    cin: u32,
    cout: u32,
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    k: u32,
    stride: u32,
    dilation: u32,
    pad: u32,
    relu: u32,
    _pad: u32,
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
    let oc = gid.z;
    if (ox >= P.out_w || oy >= P.out_h || oc >= P.cout) {
        return;
    }
    var acc = bias[oc];
    let x0 = i32(ox * P.stride) - i32(P.pad);
    let y0 = i32(oy * P.stride) - i32(P.pad);
    for (var ic = 0u; ic < P.cin; ic++) {
        let wbase = (oc * P.cin + ic) * P.k * P.k;
        let sbase = ic * P.in_w * P.in_h;
        for (var ky = 0u; ky < P.k; ky++) {
            let yy = y0 + i32(ky * P.dilation);
            if (yy < 0 || yy >= i32(P.in_h)) {
                continue;
            }
            for (var kx = 0u; kx < P.k; kx++) {
                let xx = x0 + i32(kx * P.dilation);
                if (xx < 0 || xx >= i32(P.in_w)) {
                    continue;
                }
                acc += weight[wbase + ky * P.k + kx] * src[sbase + u32(yy) * P.in_w + u32(xx)];
            }
        }
    }
    if (P.relu != 0u) {
        acc = max(acc, 0.0);
    }
    dst[(oc * P.out_h + oy) * P.out_w + ox] = acc;
}

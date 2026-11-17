// Logo cues for the proposal net: logos are a few flat colours with sharp edges against
// their surroundings, which the net's heavily area-averaged RGB input cannot show. Per output
// pixel (one net-input pixel), over its SUB x SUB block of a "cue image" (the frame
// area-averaged to SUB * dw x SUB * dh, i.e. 1280x720 for the f8 net, rounded to bytes as a
// stored frame would be):
//   ch 0: fraction of flat pixels (every 4-neighbour within T_FLAT, L-inf over RGB)
//   ch 1: fraction of sharp step pixels: across x or y, the colours 2 px either side differ
//         by >= T_STEP, both flanks are flat (a step, not texture) and the transition is
//         complete within the centre +-1 px (sharp, not a soft ramp)
//   ch 2: highest chroma (max - min channel) among the block's flat pixels (bright flat
//         colour patches)
// Values are 0..255 (fractions * 255, rounded) * scale + shift, written planar at
// dst[offset + c * dw * dh + i] so the cue planes follow the RGB planes of the net input.

struct Params {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    sub: u32,
    offset: u32,
    scale: f32,
    shift: f32,
    t_flat: f32,
    t_step: f32,
    ramp: f32,
    _a: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> rgb: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

fn rgb_byte(k: u32) -> f32 {
    return f32((rgb[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu);
}

// Cue-image pixel (clamped to the image): fractional box average of the source, rounded.
fn cue(cx: i32, cy: i32) -> vec3<f32> {
    let cw = P.dw * P.sub;
    let ch = P.dh * P.sub;
    let x = u32(clamp(cx, 0, i32(cw) - 1));
    let y = u32(clamp(cy, 0, i32(ch) - 1));
    let sx = f32(P.sw) / f32(cw);
    let sy = f32(P.sh) / f32(ch);
    let ax = f32(x) * sx;
    let bx = f32(x + 1u) * sx;
    let ay = f32(y) * sy;
    let by = f32(y + 1u) * sy;
    var acc = vec3<f32>(0.0);
    for (var yy = u32(floor(ay)); yy < min(u32(ceil(by)), P.sh); yy++) {
        let wy = min(by, f32(yy + 1u)) - max(ay, f32(yy));
        for (var xx = u32(floor(ax)); xx < min(u32(ceil(bx)), P.sw); xx++) {
            let w = wy * (min(bx, f32(xx + 1u)) - max(ax, f32(xx)));
            let k = 3u * (yy * P.sw + xx);
            acc += w * vec3<f32>(rgb_byte(k), rgb_byte(k + 1u), rgb_byte(k + 2u));
        }
    }
    return round(acc / (sx * sy));
}

fn linf(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = abs(a - b);
    return max(d.x, max(d.y, d.z));
}

// Sharp step centred at p along (dx, dy).
fn step_at(px: i32, py: i32, dx: i32, dy: i32) -> bool {
    let a = cue(px - 2 * dx, py - 2 * dy);
    let b = cue(px + 2 * dx, py + 2 * dy);
    let con = linf(a, b);
    if (con < P.t_step) {
        return false;
    }
    if (linf(cue(px - 3 * dx, py - 3 * dy), a) >= P.t_flat || linf(cue(px + 3 * dx, py + 3 * dy), b) >= P.t_flat) {
        return false;
    }
    return linf(cue(px - dx, py - dy), a) + linf(cue(px + dx, py + dy), b) < P.ramp * con;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    if (ox >= P.dw || oy >= P.dh) {
        return;
    }
    var flat = 0u;
    var steps = 0u;
    var chroma = 0.0;
    let s = i32(P.sub);
    for (var j = 0; j < s; j++) {
        for (var i = 0; i < s; i++) {
            let px = i32(ox) * s + i;
            let py = i32(oy) * s + j;
            let c = cue(px, py);
            let d = max(max(linf(c, cue(px - 1, py)), linf(c, cue(px + 1, py))), max(linf(c, cue(px, py - 1)), linf(c, cue(px, py + 1))));
            if (d < P.t_flat) {
                flat++;
                chroma = max(chroma, max(c.x, max(c.y, c.z)) - min(c.x, min(c.y, c.z)));
            }
            if (step_at(px, py, 1, 0) || step_at(px, py, 0, 1)) {
                steps++;
            }
        }
    }
    let n = f32(P.sub * P.sub);
    let plane = P.dw * P.dh;
    let i = P.offset + oy * P.dw + ox;
    dst[i] = round(255.0 * f32(flat) / n) * P.scale + P.shift;
    dst[i + plane] = round(255.0 * f32(steps) / n) * P.scale + P.shift;
    dst[i + 2u * plane] = chroma * P.scale + P.shift;
}

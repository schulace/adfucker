// Mask upsampling, step 2 (full resolution, one invocation per output word = 4 packed px).
// Per pixel, with k = the low-res cell containing the pixel centre:
// - 5x5 cells around k share one alpha (prep flag): copy it (the whole frame but the band).
// - base: bilinear over cell k between its corner values, each corner = max of the 4 cells
//   sharing it. Fully covered cells stay 255 everywhere and a step gets a one-cell ramp
//   outwards: a conservative, smooth (C0, monotone) anti-aliased edge.
// - edge snap: two-colour model of the 5x5 window (tent weights, radius 2.5 cells): inside
//   mean / outside mean colour over the mostly covered / mostly clear cells (weights 2a - 1
//   and 1 - 2a, so half-covered cells count for neither), and their spreads. Where the two
//   populations are well separated (contrast and Fisher ratio sep^2 / (var_in + var_out +
//   noise^2)) the pixel takes t = 0.5 + 0.5 (|I - mu_out| - |I - mu_in|) / sep (its position
//   between the two colours, = linear coverage on an anti-aliased edge), blended with base by
//   that confidence.
// - cap: bilinear of corner maxima over 4x4 cells (base of the once-dilated low mask), so a
//   snap reaches at most one cell past the low-res mask, ramping out over the next.
// - floor: 255 where the pixel overlaps any fully covered low-res cell (never uncovered).

struct Params {
    gw: u32,
    gh: u32,
    lw: u32,
    lh: u32,
    sx: f32, // cells per guide px, x
    sy: f32,
    noise2: f32,
    _a: f32,
    contrast_lo: f32,
    contrast_hi: f32,
    fisher_lo: f32,
    fisher_hi: f32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> guide: array<u32>;
@group(0) @binding(2) var<storage, read> low: array<u32>;
@group(0) @binding(3) var<storage, read> cells: array<u32>;
@group(0) @binding(4) var<storage, read_write> dst: array<u32>;

const REACH: f32 = 2.5;

fn guide_byte(k: u32) -> f32 {
    return f32((guide[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu);
}

fn cell_index(x: i32, y: i32) -> u32 {
    let cx = u32(clamp(x, 0, i32(P.lw) - 1));
    let cy = u32(clamp(y, 0, i32(P.lh) - 1));
    return cy * P.lw + cx;
}

fn low_byte(i: u32) -> u32 {
    return (low[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

fn unpack_rgb(v: u32) -> vec3<f32> {
    return vec3<f32>(f32(v & 0xffu), f32((v >> 8u) & 0xffu), f32((v >> 16u) & 0xffu));
}

fn bilerp(c00: f32, c10: f32, c01: f32, c11: f32, fx: f32, fy: f32) -> f32 {
    return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

fn pixel(px: u32, py: u32) -> u32 {
    let ux = (f32(px) + 0.5) * P.sx;
    let uy = (f32(py) + 0.5) * P.sy;
    let kx = i32(min(u32(floor(ux)), P.lw - 1u));
    let ky = i32(min(u32(floor(uy)), P.lh - 1u));
    let ki = cell_index(kx, ky);
    if ((cells[ki] & (1u << 24u)) != 0u) {
        return low_byte(ki);
    }
    let fx = clamp(ux - f32(kx), 0.0, 1.0);
    let fy = clamp(uy - f32(ky), 0.0, 1.0);

    // Load the 5x5 alphas and accumulate the two-colour model of the window.
    var a: array<f32, 25>;
    var w_in = 0.0;
    var w_out = 0.0;
    var s_in = vec3<f32>(0.0);
    var s_out = vec3<f32>(0.0);
    var q_in = 0.0;
    var q_out = 0.0;
    for (var j = 0; j < 5; j++) {
        let wy = max(0.0, 1.0 - abs(f32(j - 2) + 0.5 - fy) / REACH);
        for (var i = 0; i < 5; i++) {
            let ci = cell_index(kx + i - 2, ky + j - 2);
            let v = f32(low_byte(ci)) / 255.0;
            a[j * 5 + i] = v;
            let w = wy * max(0.0, 1.0 - abs(f32(i - 2) + 0.5 - fx) / REACH);
            // Partial cells (feather, area coverage) count less towards either population.
            let wi = w * clamp(2.0 * v - 1.0, 0.0, 1.0);
            let wo = w * clamp(1.0 - 2.0 * v, 0.0, 1.0);
            let c = unpack_rgb(cells[ci]);
            w_in += wi;
            w_out += wo;
            s_in += wi * c;
            s_out += wo * c;
            q_in += wi * dot(c, c);
            q_out += wo * dot(c, c);
        }
    }

    // Corner maxima: base over the 2x2 cells sharing each corner of cell k, cap over 4x4.
    var base_c: array<f32, 4>;
    var cap_c: array<f32, 4>;
    for (var cy = 0; cy < 2; cy++) {
        for (var cx = 0; cx < 2; cx++) {
            var b = 0.0;
            var c = 0.0;
            for (var dy = cy - 2; dy <= cy + 1; dy++) {
                for (var dx = cx - 2; dx <= cx + 1; dx++) {
                    let v = a[(dy + 2) * 5 + dx + 2];
                    c = max(c, v);
                    if (dx >= cx - 1 && dx <= cx && dy >= cy - 1 && dy <= cy) {
                        b = max(b, v);
                    }
                }
            }
            base_c[cy * 2 + cx] = b;
            cap_c[cy * 2 + cx] = c;
        }
    }
    let base = bilerp(base_c[0], base_c[1], base_c[2], base_c[3], fx, fy);
    let cap = bilerp(cap_c[0], cap_c[1], cap_c[2], cap_c[3], fx, fy);

    // Floor: any fully covered cell under the pixel's footprint.
    let x0 = clamp(i32(floor(f32(px) * P.sx)) - kx, -2, 2);
    let x1 = clamp(i32(ceil(f32(px + 1u) * P.sx)) - 1 - kx, x0, 2);
    let y0 = clamp(i32(floor(f32(py) * P.sy)) - ky, -2, 2);
    let y1 = clamp(i32(ceil(f32(py + 1u) * P.sy)) - 1 - ky, y0, 2);
    var floor_v = 0.0;
    for (var dy = y0; dy <= y1; dy++) {
        for (var dx = x0; dx <= x1; dx++) {
            if (a[(dy + 2) * 5 + dx + 2] > 0.999) {
                floor_v = 1.0;
            }
        }
    }

    var v = base;
    if (w_in > 1e-3 && w_out > 1e-3) {
        let mu_in = s_in / w_in;
        let mu_out = s_out / w_out;
        let var_in = max(q_in / w_in - dot(mu_in, mu_in), 0.0);
        let var_out = max(q_out / w_out - dot(mu_out, mu_out), 0.0);
        let sep = distance(mu_in, mu_out);
        let fisher = sep * sep / (var_in + var_out + P.noise2);
        let conf = smoothstep(P.contrast_lo, P.contrast_hi, sep) * smoothstep(P.fisher_lo, P.fisher_hi, fisher);
        if (conf > 0.0) {
            let g = 3u * (py * P.gw + px);
            let c = vec3<f32>(guide_byte(g), guide_byte(g + 1u), guide_byte(g + 2u));
            let t = clamp(0.5 + 0.5 * (distance(c, mu_out) - distance(c, mu_in)) / sep, 0.0, 1.0);
            v = mix(base, t, conf);
        }
    }
    v = max(min(v, cap), floor_v);
    return u32(clamp(floor(v * 255.0 + 0.5), 0.0, 255.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word = gid.x + gid.y * 65535u * 256u;
    let n = P.gw * P.gh;
    if (word * 4u >= n) {
        return;
    }
    var out = 0u;
    for (var j = 0u; j < 4u; j++) {
        let p = word * 4u + j;
        if (p < n) {
            out |= pixel(p % P.gw, p / P.gw) << (8u * j);
        }
    }
    dst[word] = out;
}

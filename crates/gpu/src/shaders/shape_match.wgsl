// LINE-2D-style template scoring. Workgroup = 8x8 anchor positions (stride apart) of one
// template (workgroup_id.z); the template's features are staged in workgroup memory.
// Each feature scores 10 when the spread map has its own orientation bit, 7 for a
// neighbouring bin, else 0, times min(9 - k, 9 - free_bits) where k = orientations set at that
// spread pixel: pixels with up to `free_bits` orientations (edges, corners) count fully, and
// the weight then falls to 1 / (9 - free_bits) for a pixel holding every orientation (fine
// texture such as dashes or dots, or noise, which matches any template). Features outside the
// image score 0. Max 10 * (9 - free_bits) per feature. A position whose best
// possible total can no longer reach `need` exits early. Hits are appended atomically, tagged
// with the pyramid level (`level`, high 8 bits of the template word).

const MAX_FEATURES: u32 = {{MAX_FEATURES}}u;

struct Params {
    w: u32,
    h: u32,
    stride: u32,
    gw: u32,
    gh: u32,
    template_base: u32,
    cap: u32,
    level: u32,
    free_bits: u32,
    bands: u32,
    threshold: f32,
    // Score fraction the bands start at (>= threshold): zoomed passes only band the top of
    // the range and drop everything below it.
    band_lo: f32,
}

struct Template {
    offset: u32,
    count: u32,
    need: u32,
    _pad: u32,
}


@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> spread: array<u32>;
@group(0) @binding(2) var<storage, read> templates: array<Template>;
@group(0) @binding(3) var<storage, read> features: array<u32>; // dx+2048 | (dy+2048)<<12 | bin<<24
// Hits are kept per score band (threshold..1 split into `bands`), each band `cap` long with
// its own counter, so the host can take the best hits when more pass than fit.
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> hits: array<vec4<u32>>; // (template | level << 24, x, y, score)

var<workgroup> feats: array<u32, MAX_FEATURES>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    let t = P.template_base + wid.z;
    let tp = templates[t];
    for (var i = li; i < tp.count; i += 64u) {
        feats[i] = features[tp.offset + i];
    }
    workgroupBarrier();
    if (gid.x >= P.gw || gid.y >= P.gh) {
        return;
    }
    let ax = gid.x * P.stride;
    let ay = gid.y * P.stride;
    var s = 0u;
    for (var k = 0u; k < tp.count; k++) {
        let f = feats[k];
        let xx = i32(ax) + i32(f & 0xfffu) - 2048;
        let yy = i32(ay) + i32((f >> 12u) & 0xfffu) - 2048;
        let bin = (f >> 24u) & 7u;
        if (xx >= 0 && yy >= 0 && xx < i32(P.w) && yy < i32(P.h)) {
            let b = spread[u32(yy) * P.w + u32(xx)];
            let bits = countOneBits(b);
            let nb = (1u << ((bin + 1u) % 8u)) | (1u << ((bin + 7u) % 8u));
            let wgt = min(9u - bits, 9u - P.free_bits);
            if ((b & (1u << bin)) != 0u) {
                s += 10u * wgt;
            } else if ((b & nb) != 0u) {
                s += 7u * wgt;
            }
        }
        if (s + 10u * (9u - P.free_bits) * (tp.count - k - 1u) < tp.need) {
            return;
        }
    }
    if (s >= tp.need) {
        let frac = f32(s) / f32(10u * (9u - P.free_bits) * tp.count);
        if (frac < P.band_lo) {
            return;
        }
        let band = u32(clamp((frac - P.band_lo) / max(1.0 - P.band_lo, 1e-6), 0.0, 0.99999) * f32(P.bands));
        let i = atomicAdd(&counters[band], 1u);
        if (i < P.cap) {
            hits[band * P.cap + i] = vec4<u32>(t | (P.level << 24u), ax, ay, s);
        }
    }
}

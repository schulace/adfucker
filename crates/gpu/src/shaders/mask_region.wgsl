// Mask region, step 1: per pixel of the object's ROI, bit 0 = solid (inside a hull polygon,
// within that polygon's margin of it, or inside a minimum-size rectangle, and not excluded
// by the occlusion indent), bit 1 = core (inside a hull polygon). Pixel centres; polygons
// and rectangles in frame coordinates.

struct Params {
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    n_polys: u32,
    n_rects: u32,
    has_excl: u32,
    _pad: u32,
}

struct Poly {
    offset: u32,
    count: u32,
    margin: f32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> polys: array<Poly>;
@group(0) @binding(2) var<storage, read> verts: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> rects: array<vec4<f32>>; // x0, y0, x1, y1
@group(0) @binding(4) var<storage, read> excl: array<u32>;
@group(0) @binding(5) var<storage, read_write> bits: array<u32>;

fn seg_dist2(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let l2 = dot(ab, ab);
    var t = 0.0;
    if (l2 > 0.0) {
        t = clamp(dot(p - a, ab) / l2, 0.0, 1.0);
    }
    let d = p - (a + t * ab);
    return dot(d, d);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= P.w || gid.y >= P.h) {
        return;
    }
    let p = vec2<f32>(f32(P.x0 + gid.x) + 0.5, f32(P.y0 + gid.y) + 0.5);
    var solid = false;
    var core = false;
    for (var k = 0u; k < P.n_polys; k++) {
        let poly = polys[k];
        var inside = false;
        var best = 3.4e38;
        for (var i = 0u; i < poly.count; i++) {
            let a = verts[poly.offset + i];
            let b = verts[poly.offset + (i + 1u) % poly.count];
            if ((a.y <= p.y && b.y > p.y) || (b.y <= p.y && a.y > p.y)) {
                let xi = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
                if (xi <= p.x) {
                    inside = !inside;
                }
            }
            best = min(best, seg_dist2(p, a, b));
        }
        if (inside) {
            core = true;
            solid = true;
        } else if (best <= poly.margin * poly.margin + 1e-3) {
            solid = true;
        }
    }
    for (var r = 0u; r < P.n_rects; r++) {
        let q = rects[r];
        if (p.x >= q.x && p.x < q.z && p.y >= q.y && p.y < q.w) {
            solid = true;
        }
    }
    let i = gid.y * P.w + gid.x;
    if (P.has_excl != 0u && excl[i] != 0u) {
        solid = false;
    }
    bits[i] = select(0u, 1u, solid) | select(0u, 2u, core);
}

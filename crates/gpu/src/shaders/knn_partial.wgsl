// Brute-force Hamming k-NN, pass 1: per (query, index slice) top-K.
// One invocation per query; each workgroup walks one slice of one index chunk, staging
// TILE descriptors at a time in workgroup memory. Ties keep the lower index.
// WORDS (u32 words per descriptor) is substituted by the host.

const WORDS: u32 = {{WORDS}}u;
const MAX_K: u32 = 16u;
const TILE: u32 = 64u;
const NONE: u32 = 0xffffffffu;

struct Params {
    n_query: u32,
    n_train: u32,      // entries in this chunk
    k: u32,
    slice_len: u32,    // entries per slice (workgroup y)
    slice_base: u32,   // first global slice index of this chunk
    total_slices: u32,
    train_base: u32,   // global index of this chunk's first entry
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> query: array<u32>;
@group(0) @binding(2) var<storage, read> train: array<u32>;
@group(0) @binding(3) var<storage, read_write> partial: array<vec2<u32>>;

var<workgroup> tile: array<u32, {{TILE_WORDS}}>; // TILE * WORDS (host checks it fits)

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {
    let q = gid.x;
    let is_live = q < P.n_query;
    var qd: array<u32, WORDS>;
    if (is_live) {
        for (var w = 0u; w < WORDS; w++) {
            qd[w] = query[q * WORDS + w];
        }
    }
    var bd: array<u32, MAX_K>;
    var bi: array<u32, MAX_K>;
    for (var j = 0u; j < MAX_K; j++) {
        bd[j] = NONE;
        bi[j] = NONE;
    }
    let start = wid.y * P.slice_len;
    let end = min(start + P.slice_len, P.n_train);
    for (var t0 = start; t0 < end; t0 += TILE) {
        let cnt = min(TILE, end - t0);
        for (var i = lid.x; i < TILE * WORDS; i += 64u) {
            let e = i / WORDS;
            if (e < cnt) {
                tile[i] = train[(t0 + e) * WORDS + i % WORDS];
            }
        }
        workgroupBarrier();
        if (is_live) {
            for (var e = 0u; e < cnt; e++) {
                var d = 0u;
                for (var w = 0u; w < WORDS; w++) {
                    d += countOneBits(qd[w] ^ tile[e * WORDS + w]);
                }
                if (d < bd[P.k - 1u]) {
                    var j = P.k - 1u;
                    loop {
                        if (j == 0u || bd[j - 1u] <= d) {
                            break;
                        }
                        bd[j] = bd[j - 1u];
                        bi[j] = bi[j - 1u];
                        j--;
                    }
                    bd[j] = d;
                    bi[j] = P.train_base + t0 + e;
                }
            }
        }
        workgroupBarrier();
    }
    if (is_live) {
        let base = (q * P.total_slices + P.slice_base + wid.y) * MAX_K;
        for (var j = 0u; j < MAX_K; j++) {
            partial[base + j] = vec2<u32>(bi[j], bd[j]);
        }
    }
}

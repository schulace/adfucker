// Brute-force Hamming k-NN, pass 2: merge each query's per-slice top-K lists.
// Slices are visited in index order, so ties keep the lower index (same rule as pass 1).

const MAX_K: u32 = 16u;
const NONE: u32 = 0xffffffffu;

struct Params {
    n_query: u32,
    total_slices: u32,
    k: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> partial: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> result: array<vec2<u32>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q = gid.x;
    if (q >= P.n_query) {
        return;
    }
    var bd: array<u32, MAX_K>;
    var bi: array<u32, MAX_K>;
    for (var j = 0u; j < MAX_K; j++) {
        bd[j] = NONE;
        bi[j] = NONE;
    }
    let n = P.total_slices * MAX_K;
    let base = q * n;
    for (var c = 0u; c < n; c++) {
        let cand = partial[base + c];
        if (cand.x == NONE || cand.y >= bd[P.k - 1u]) {
            continue;
        }
        var j = P.k - 1u;
        loop {
            if (j == 0u || bd[j - 1u] <= cand.y) {
                break;
            }
            bd[j] = bd[j - 1u];
            bi[j] = bi[j - 1u];
            j--;
        }
        bd[j] = cand.y;
        bi[j] = cand.x;
    }
    for (var j = 0u; j < MAX_K; j++) {
        result[q * MAX_K + j] = vec2<u32>(bi[j], bd[j]);
    }
}

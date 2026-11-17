// Hashing shape matcher, one workgroup per anchor (window) of one pyramid level:
//   1. stage the window's G x G cell masks (from the cell map) in workgroup memory; masks with
//      more than `max_bins` orientations are clutter ("saturated") and never form keys;
//   2. for every hash table (K cells each): enumerate the orientation combinations present in
//      the K cells, look each key up (direct-addressed CSR buckets) and vote for the bucket's
//      templates in a workgroup-memory hash map;
//   3. pick the NCAND templates with the best vote ratio (weighted votes / the weight of all the
//      keys the template owns, where a key's vote is weighted by how clean its cells are;
//      ties: lower template id), or all eligible ones when there are no more than NCAND;
//   4. score those exactly as shape_match.wgsl does (per feature: 10 for its own bin in the
//      spread map, 7 for a neighbouring bin, times min(9 - orientations at that pixel,
//      9 - free_bits); 0 outside the image) and append the ones >= need.
//
// db layout (u32): per template [feature offset, count, need, keys] at 4*t; packed features
// (dx+2048 | (dy+2048)<<12 | bin<<24); per table at table_base, TABLE_WORDS words: cell codes
// (K x 8 bits), the bins its keys use at each position (K x 8 bits), the rank of its first key,
// TRIE_WORDS words of key-prefix bitmaps (level j: 8^(j+1) bits), and per word of the last
// level the number of keys in earlier words; CSR bucket offsets by key rank at off_base;
// template ids at id_base.

const G: u32 = {{G}}u;
const R: i32 = {{R}};
const NC: u32 = {{NC}}u;
const K: u32 = {{K}}u;
const NCAND: u32 = {{NCAND}}u;
const PER_CAND: u32 = {{PER_CAND}}u;
const SLOTS: u32 = 1024u;
const SLOT_SHIFT: u32 = 22u;
const PER_THREAD: u32 = 16u; // SLOTS / 64
const MAX_PROBES: u32 = 64u;
const SAT: u32 = 0x80000000u;
const TABLE_WORDS: u32 = {{TABLE_WORDS}}u;
const TRIE_WORDS: u32 = {{TRIE_WORDS}}u;

// Word offset of prefix level j (8^(j+1) bits, at least one word) in a table's trie.
fn level_offset(j: u32) -> u32 {
    return select(select(select(19u, 3u, j == 2u), 1u, j == 1u), 0u, j == 0u);
}

struct Params {
    w: u32,
    h: u32,
    gw: u32,
    gh: u32,
    row0: u32,
    level: u32,
    cap: u32,
    max_bins: u32,
    n_tables: u32,
    table_base: u32,
    off_base: u32,
    id_base: u32,
    full_weight: u32, // vote weight of a key whose K cells are all clean: (9 - free_bits)^K
    ratio_q: u32,
    stride: u32,
    free_bits: u32,
}

struct Counter {
    n: atomic<u32>,
    // windows past the empty check, active tables, key lookups, votes, eligible candidates,
    // windows with more than NCAND eligible, verified hits (before the cap)
    stats: array<atomic<u32>, 7>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> spread: array<u32>;
@group(0) @binding(2) var<storage, read> cellmap: array<u32>;
@group(0) @binding(3) var<storage, read> db: array<u32>;
@group(0) @binding(4) var<storage, read_write> counter: Counter;
@group(0) @binding(5) var<storage, read_write> hits: array<vec4<u32>>; // (template | level<<24, x, y, score)

var<workgroup> cells: array<u32, NC>;
var<workgroup> hkey: array<atomic<u32>, SLOTS>; // template id + 1; 0 = empty
var<workgroup> hval: array<atomic<u32>, SLOTS>; // votes
var<workgroup> live: atomic<u32>;
var<workgroup> live_u: u32;
var<workgroup> best: array<atomic<u32>, 3>; // per round, round-robin
var<workgroup> cand: array<u32, NCAND>; // template id + 1; 0 = none
var<workgroup> score: array<atomic<u32>, NCAND>;
var<workgroup> n_elig: atomic<u32>;
var<workgroup> elig_u: u32;
var<workgroup> n_cand: atomic<u32>;
var<workgroup> st_tables: atomic<u32>;
var<workgroup> st_lookups: atomic<u32>;
var<workgroup> st_votes: atomic<u32>;

fn vote(t: u32, w: u32) {
    var h = (t * 2654435761u) >> SLOT_SHIFT;
    for (var probe = 0u; probe < MAX_PROBES; probe++) {
        let r = atomicCompareExchangeWeak(&hkey[h], 0u, t + 1u);
        if (r.exchanged || r.old_value == t + 1u) {
            atomicAdd(&hval[h], w);
            return;
        }
        // old_value == 0 without an exchange is a spurious weak failure: retry the slot.
        if (r.old_value != 0u) {
            h = (h + 1u) & (SLOTS - 1u);
        }
    }
    // Map full (heavy clutter): the vote is dropped.
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let gx = wid.x;
    let gy = wid.y + P.row0;

    // 1. Clear the vote map, stage the window's cells.
    if (li == 0u) {
        atomicStore(&live, 0u);
        atomicStore(&best[0], 0u);
        atomicStore(&best[1], 0u);
        atomicStore(&best[2], 0u);
        atomicStore(&n_elig, 0u);
        atomicStore(&n_cand, 0u);
        atomicStore(&st_tables, 0u);
        atomicStore(&st_lookups, 0u);
        atomicStore(&st_votes, 0u);
    }
    if (li < NCAND) {
        atomicStore(&score[li], 0u);
    }
    for (var i = li; i < SLOTS; i += 64u) {
        atomicStore(&hkey[i], 0u);
        atomicStore(&hval[i], 0u);
    }
    workgroupBarrier();
    for (var i = li; i < NC; i += 64u) {
        let cx = i32(gx) + i32(i % G) - R;
        let cy = i32(gy) + i32(i / G) - R;
        var m = 0u;
        if (cx >= 0 && cy >= 0 && cx < i32(P.gw) && cy < i32(P.gh)) {
            m = cellmap[u32(cy) * P.gw + u32(cx)];
        }
        if (countOneBits(m) > P.max_bins) {
            m = SAT;
        }
        if (m != 0u && m != SAT) {
            atomicAdd(&live, 1u);
        }
        cells[i] = m;
    }
    workgroupBarrier();
    if (li == 0u) {
        live_u = atomicLoad(&live);
    }
    if (workgroupUniformLoad(&live_u) < K) {
        return;
    }

    // 2. Vote.
    var my_tables = 0u;
    var my_lookups = 0u;
    var my_votes = 0u;
    for (var l = li; l < P.n_tables; l += 64u) {
        let tb = P.table_base + l * TABLE_WORDS;
        let code = db[tb];
        let used = db[tb + 1u];
        var m: array<u32, 4>;
        var ok = true;
        var w = 1u;
        for (var k = 0u; k < K; k++) {
            let c = cells[(code >> (8u * k)) & 0xffu];
            // Only bins some key of this table uses at position k.
            let mk = c & (used >> (8u * k)) & 0xffu;
            if (c == SAT || mk == 0u) {
                ok = false;
                break;
            }
            m[k] = mk;
            // IDF-like weight, as the score's per-pixel weight: a cell holding many
            // orientations matches almost any key.
            w *= min(9u - countOneBits(c), 9u - P.free_bits);
        }
        if (!ok) {
            continue;
        }
        my_tables++;
        // Depth-first over the key prefixes present in both the image cells and the table's
        // prefix bitmaps (a trie per table), so only keys that exist are looked up.
        let trie = tb + 3u;
        let cum = trie + TRIE_WORDS;
        let rank0 = db[tb + 2u];
        var rem: array<u32, 4>;
        var pre: array<u32, 4>;
        var lv = 0u;
        rem[0] = m[0];
        loop {
            if (rem[lv] == 0u) {
                if (lv == 0u) {
                    break;
                }
                lv--;
                continue;
            }
            let b = firstTrailingBit(rem[lv]);
            rem[lv] &= rem[lv] - 1u;
            var p = b << (3u * lv);
            if (lv > 0u) {
                p |= pre[lv - 1u];
            }
            let wi = level_offset(lv) + (p >> 5u);
            let word = db[trie + wi];
            if ((word & (1u << (p & 31u))) == 0u) {
                continue;
            }
            if (lv + 1u < K) {
                pre[lv] = p;
                lv++;
                rem[lv] = m[lv];
                continue;
            }
            // Bucket = rank of the key among the table's keys (popcount of the bitmap below it).
            let r = rank0 + db[cum + (p >> 5u)] + countOneBits(word & ((1u << (p & 31u)) - 1u));
            let s = db[P.off_base + r];
            let e = db[P.off_base + r + 1u];
            my_lookups++;
            my_votes += e - s;
            for (var j = s; j < e; j++) {
                vote(db[P.id_base + j], w);
            }
        }
    }
    workgroupBarrier();

    // 3. Candidates: eligible templates ranked by (vote ratio, lower id). Keys are unique, so
    //    the top NCAND set is deterministic.
    var mine: array<u32, PER_THREAD>;
    var n_mine = 0u;
    for (var j = 0u; j < PER_THREAD; j++) {
        let s = li * PER_THREAD + j;
        let tk = atomicLoad(&hkey[s]);
        var rank = 0u;
        if (tk != 0u) {
            let v = atomicLoad(&hval[s]);
            let full = max(db[(tk - 1u) * 4u + 3u], 1u) * P.full_weight;
            if (v * 1024u >= P.ratio_q * full) {
                rank = (min(v * 255u / full, 255u) << 24u) | (0xffffffu - (tk - 1u));
                n_mine++;
            }
        }
        mine[j] = rank;
    }
    if (n_mine > 0u) {
        atomicAdd(&n_elig, n_mine);
    }
    atomicAdd(&st_lookups, my_lookups);
    atomicAdd(&st_votes, my_votes);
    atomicAdd(&st_tables, my_tables);
    workgroupBarrier();
    if (li == 0u) {
        elig_u = atomicLoad(&n_elig);
        atomicAdd(&counter.stats[0], 1u);
        atomicAdd(&counter.stats[1], atomicLoad(&st_tables));
        atomicAdd(&counter.stats[2], atomicLoad(&st_lookups));
        atomicAdd(&counter.stats[3], atomicLoad(&st_votes));
        atomicAdd(&counter.stats[4], elig_u);
        if (elig_u > NCAND) {
            atomicAdd(&counter.stats[5], 1u);
        }
    }
    let elig = workgroupUniformLoad(&elig_u);
    if (elig == 0u) {
        return;
    }
    if (li < NCAND) {
        cand[li] = 0u;
    }
    workgroupBarrier();
    if (elig <= NCAND) {
        // Everyone eligible is verified (order is irrelevant: hits are sorted on the host).
        for (var j = 0u; j < PER_THREAD; j++) {
            if (mine[j] != 0u) {
                cand[atomicAdd(&n_cand, 1u)] = 0x1000000u - (mine[j] & 0xffffffu);
            }
        }
    } else {
        for (var n = 0u; n < NCAND; n++) {
            let cur = n % 3u;
            var lb = 0u;
            for (var j = 0u; j < PER_THREAD; j++) {
                lb = max(lb, mine[j]);
            }
            if (lb != 0u) {
                atomicMax(&best[cur], lb);
            }
            workgroupBarrier();
            let b = atomicLoad(&best[cur]);
            for (var j = 0u; j < PER_THREAD; j++) {
                if (mine[j] == b) {
                    mine[j] = 0u;
                }
            }
            if (li == 0u) {
                // template id + 1 (b != 0: more than NCAND are eligible).
                cand[n] = 0x1000000u - (b & 0xffffffu);
                // Round n + 2's slot: last read in round n - 1 (before this round's barrier),
                // next written after round n + 1's barrier.
                atomicStore(&best[(n + 2u) % 3u], 0u);
            }
        }
    }
    workgroupBarrier();

    // 4. Exact LINE-2D score of each candidate, PER_CAND threads each.
    let ci = li / PER_CAND;
    let ax = gx * P.stride;
    let ay = gy * P.stride;
    let tk = cand[ci];
    if (tk != 0u) {
        let off = db[(tk - 1u) * 4u];
        let count = db[(tk - 1u) * 4u + 1u];
        var s = 0u;
        for (var k = li % PER_CAND; k < count; k += PER_CAND) {
            let f = db[off + k];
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
        }
        atomicAdd(&score[ci], s);
    }
    workgroupBarrier();
    if (li < NCAND) {
        let t = cand[li];
        if (t != 0u) {
            let sc = atomicLoad(&score[li]);
            if (sc >= db[(t - 1u) * 4u + 2u]) {
                atomicAdd(&counter.stats[6], 1u);
                let i = atomicAdd(&counter.n, 1u);
                if (i < P.cap) {
                    hits[i] = vec4<u32>((t - 1u) | (P.level << 24u), ax, ay, sc);
                }
            }
        }
    }
}

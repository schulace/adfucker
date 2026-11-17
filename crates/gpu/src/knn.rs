//! Brute-force Hamming k-NN on the GPU against the shared library index.
//!
//! The index is uploaded once, split into chunks that fit one storage binding (128 MiB under
//! WebGPU baseline limits). Each chunk is further split into slices so a few hundred
//! queries still fill the GPU. Pass 1 writes a top-K per (query, slice); pass 2 merges them.

use std::mem;
use std::sync::Arc;

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};

use brandmask_core::features::BinaryDescriptors;

use crate::context::GpuContext;

/// Largest k supported by the kernels.
pub const MAX_K: usize = 16;
const TILE: usize = 64;
const WG: u32 = 64;
const NONE: u32 = u32::MAX;
/// Slices per chunk (workgroups along y).
const SLICES_PER_CHUNK: usize = 32;
/// Upper bound on index entries per chunk. Each chunk's partial pass is its own queue
/// submission, so this bounds how long one submission runs: Windows resets the device (TDR)
/// when a submission runs past ~2 s, which a whole-index pass can on a small iGPU.
const MAX_CHUNK_ENTRIES: usize = 1 << 20;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PartialParams {
    n_query: u32,
    n_train: u32,
    k: u32,
    slice_len: u32,
    slice_base: u32,
    total_slices: u32,
    train_base: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MergeParams {
    n_query: u32,
    total_slices: u32,
    k: u32,
    _pad: u32,
}

struct Chunk {
    buffer: wgpu::Buffer,
    base: usize,
    len: usize,
}

pub struct GpuHammingIndex {
    ctx: Arc<GpuContext>,
    words: usize,
    bytes_per: usize,
    n: usize,
    chunks: Vec<Chunk>,
    slice_len: Vec<usize>,
    partial: wgpu::ComputePipeline,
    merge: wgpu::ComputePipeline,
}

/// Pack fixed-size byte descriptors into little-endian u32 words (zero padded).
fn pack(desc: &BinaryDescriptors, words: usize) -> Vec<u32> {
    let mut out = vec![0u32; desc.len() * words];
    for i in 0..desc.len() {
        for (b, &byte) in desc.get(i).iter().enumerate() {
            out[i * words + b / 4] |= (byte as u32) << (8 * (b % 4));
        }
    }
    out
}

impl GpuHammingIndex {
    pub fn new(ctx: Arc<GpuContext>, desc: &BinaryDescriptors) -> Result<GpuHammingIndex> {
        let limit = ctx.limits.max_storage_buffer_binding_size.min(ctx.limits.max_buffer_size) as usize;
        let bytes_per = desc.bytes_per.max(1);
        let entries = (limit / (bytes_per.div_ceil(4) * 4)).min(MAX_CHUNK_ENTRIES);
        GpuHammingIndex::with_chunk_entries(ctx, desc, entries)
    }

    /// Like [`GpuHammingIndex::new`] with an explicit chunk size (entries per chunk).
    pub fn with_chunk_entries(ctx: Arc<GpuContext>, desc: &BinaryDescriptors, chunk_entries: usize) -> Result<GpuHammingIndex> {
        let bytes_per = desc.bytes_per;
        if bytes_per == 0 && !desc.is_empty() {
            bail!("descriptors have no size");
        }
        let words = bytes_per.div_ceil(4).max(1);
        if TILE * words * 4 > ctx.limits.max_compute_workgroup_storage_size as usize {
            bail!("{bytes_per}-byte descriptors do not fit the k-NN workgroup tile");
        }
        let packed = pack(desc, words);
        let n = desc.len();
        let chunk_entries = chunk_entries.max(TILE);
        let mut chunks = Vec::new();
        let mut slice_len = Vec::new();
        for base in (0..n).step_by(chunk_entries) {
            let len = chunk_entries.min(n - base);
            let buffer = ctx.storage_init("knn-index", &packed[base * words..(base + len) * words]);
            chunks.push(Chunk { buffer, base, len });
            slice_len.push(len.div_ceil(SLICES_PER_CHUNK).next_multiple_of(TILE));
        }
        let src = include_str!("shaders/knn_partial.wgsl").replace("{{WORDS}}", &words.to_string()).replace("{{TILE_WORDS}}", &(TILE * words).to_string());
        let partial = ctx.pipeline("knn-partial", &src);
        let merge = ctx.pipeline("knn-merge", include_str!("shaders/knn_merge.wgsl"));
        Ok(GpuHammingIndex { ctx, words, bytes_per, n, chunks, slice_len, partial, merge })
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    fn slices_of(&self, c: usize) -> usize {
        self.chunks[c].len.div_ceil(self.slice_len[c])
    }

    /// Up to `k` nearest index entries per query, ascending distance (ties: lower index).
    pub fn knn(&self, query: &BinaryDescriptors, k: usize) -> Result<Vec<Vec<(usize, u32)>>> {
        if k == 0 || query.is_empty() || self.n == 0 {
            return Ok(vec![Vec::new(); query.len()]);
        }
        if k > MAX_K {
            bail!("k = {k} exceeds the GPU k-NN maximum of {MAX_K}");
        }
        if query.bytes_per != self.bytes_per {
            bail!("query descriptors are {} bytes, index descriptors {}", query.bytes_per, self.bytes_per);
        }
        let total_slices: usize = (0..self.chunks.len()).map(|c| self.slices_of(c)).sum();
        // Keep the per-batch partial buffer inside one storage binding.
        let per_query = total_slices * MAX_K * 8;
        let limit = self.ctx.limits.max_storage_buffer_binding_size as usize;
        let batch = (limit / per_query).clamp(1, (self.ctx.limits.max_compute_workgroups_per_dimension * WG) as usize);
        let packed = pack(query, self.words);
        let mut out = Vec::with_capacity(query.len());
        for q0 in (0..query.len()).step_by(batch) {
            let nq = batch.min(query.len() - q0);
            out.extend(self.knn_batch(&packed[q0 * self.words..(q0 + nq) * self.words], nq, k, total_slices)?);
        }
        Ok(out)
    }

    fn knn_batch(&self, packed: &[u32], nq: usize, k: usize, total_slices: usize) -> Result<Vec<Vec<(usize, u32)>>> {
        let ctx = &self.ctx;
        let qbuf = ctx.storage_init("knn-query", packed);
        let partial = ctx.storage_rw("knn-partial", (nq * total_slices * MAX_K * 8) as u64);
        let result = ctx.storage_rw("knn-result", (nq * MAX_K * 8) as u64);
        let groups_x = (nq as u32).div_ceil(WG);
        let mut slice_base = 0usize;
        let mut keep = Vec::new();
        // One submission per chunk (see MAX_CHUNK_ENTRIES); the merge rides with the last.
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("knn") });
        for (c, chunk) in self.chunks.iter().enumerate() {
            if c > 0 {
                let done = mem::replace(&mut enc, ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("knn") }));
                ctx.queue.submit([done.finish()]);
            }
            let p = PartialParams {
                n_query: nq as u32,
                n_train: chunk.len as u32,
                k: k as u32,
                slice_len: self.slice_len[c] as u32,
                slice_base: slice_base as u32,
                total_slices: total_slices as u32,
                train_base: chunk.base as u32,
                _pad: 0,
            };
            let ubuf = ctx.uniform("knn-params", &p);
            let bg = ctx.bind_group(&self.partial, &[&ubuf, &qbuf, &chunk.buffer, &partial]);
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("knn-partial"), timestamp_writes: None });
                pass.set_pipeline(&self.partial);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(groups_x, self.slices_of(c) as u32, 1);
            }
            slice_base += self.slices_of(c);
            keep.push(ubuf);
        }
        let mp = MergeParams { n_query: nq as u32, total_slices: total_slices as u32, k: k as u32, _pad: 0 };
        let mbuf = ctx.uniform("knn-merge-params", &mp);
        let bg = ctx.bind_group(&self.merge, &[&mbuf, &partial, &result]);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("knn-merge"), timestamp_writes: None });
            pass.set_pipeline(&self.merge);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups_x, 1, 1);
        }
        ctx.queue.submit([enc.finish()]);
        let raw: Vec<[u32; 2]> = ctx.read_back(&result, nq * MAX_K)?;
        Ok(raw.chunks(MAX_K).map(|row| row.iter().take(k).filter(|e| e[0] != NONE).map(|e| (e[0] as usize, e[1])).collect()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64* so the tests need nothing beyond this crate.
    struct Prng(u64);

    impl Prng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn random_descriptors(rng: &mut Prng, n: usize, bytes_per: usize) -> BinaryDescriptors {
        let mut d = BinaryDescriptors::new(bytes_per);
        for _ in 0..n {
            let row: Vec<u8> = (0..bytes_per).map(|_| rng.next() as u8).collect();
            d.push(&row);
        }
        d
    }

    /// Query i is index entry `planted[i]` with exactly `flips[i]` distinct bits flipped, so
    /// its nearest neighbour and distance are known by construction (random entries sit
    /// ~bytes_per*4 bits away, far beyond the flip counts used).
    fn planted_queries(rng: &mut Prng, index: &BinaryDescriptors, nq: usize, max_flips: usize) -> (BinaryDescriptors, Vec<usize>, Vec<u32>) {
        let bits = index.bytes_per * 8;
        let mut q = BinaryDescriptors::new(index.bytes_per);
        let (mut planted, mut flips) = (Vec::new(), Vec::new());
        for i in 0..nq {
            let src = rng.below(index.len());
            let f = i % (max_flips + 1);
            let mut row = index.get(src).to_vec();
            let mut chosen: Vec<usize> = Vec::new();
            while chosen.len() < f {
                let b = rng.below(bits);
                if !chosen.contains(&b) {
                    chosen.push(b);
                    row[b / 8] ^= 1 << (b % 8);
                }
            }
            q.push(&row);
            planted.push(src);
            flips.push(f as u32);
        }
        (q, planted, flips)
    }

    fn ctx() -> Arc<GpuContext> {
        Arc::new(GpuContext::new().expect("GPU adapter"))
    }

    fn check_planted(index: &GpuHammingIndex, q: &BinaryDescriptors, planted: &[usize], flips: &[u32], k: usize) {
        let res = index.knn(q, k).unwrap();
        assert_eq!(res.len(), q.len());
        for (i, r) in res.iter().enumerate() {
            assert_eq!(r.len(), k, "query {i} returned {} neighbours", r.len());
            assert_eq!(r[0], (planted[i], flips[i]), "query {i}");
            assert!(r.windows(2).all(|w| w[0].1 <= w[1].1), "query {i} not sorted: {r:?}");
            assert!(r[1].1 > flips[i] + 40, "query {i}: runner-up {:?} too close", r[1]);
        }
    }

    #[test]
    fn finds_planted_neighbours_32_byte_descriptors() {
        let mut rng = Prng(0x9E37_79B9_7F4A_7C15);
        let index = random_descriptors(&mut rng, 5000, 32);
        let (q, planted, flips) = planted_queries(&mut rng, &index, 300, 24);
        let gpu = GpuHammingIndex::new(ctx(), &index).unwrap();
        check_planted(&gpu, &q, &planted, &flips, 12);
    }

    #[test]
    fn chunked_index_and_odd_descriptor_size_merge_correctly() {
        let mut rng = Prng(42);
        // 61-byte (AKAZE-sized) descriptors, 7 chunks of 1000 entries with a partial last one.
        let index = random_descriptors(&mut rng, 6500, 61);
        let (q, planted, flips) = planted_queries(&mut rng, &index, 200, 40);
        let gpu = GpuHammingIndex::with_chunk_entries(ctx(), &index, 1000).unwrap();
        assert_eq!(gpu.chunks.len(), 7);
        check_planted(&gpu, &q, &planted, &flips, 16);
    }

    #[test]
    fn exact_duplicates_rank_by_lower_index_and_k_caps_results() {
        let mut rng = Prng(7);
        let mut index = random_descriptors(&mut rng, 300, 32);
        let row = index.get(10).to_vec();
        // Same descriptor at 10, 150, 299 (different chunks with chunk size 100).
        index.data[150 * 32..151 * 32].copy_from_slice(&row);
        index.data[299 * 32..300 * 32].copy_from_slice(&row);
        let mut q = BinaryDescriptors::new(32);
        q.push(&row);
        let gpu = GpuHammingIndex::with_chunk_entries(ctx(), &index, 100).unwrap();
        let r = gpu.knn(&q, 3).unwrap();
        assert_eq!(r[0], vec![(10, 0), (150, 0), (299, 0)]);
        assert!(gpu.knn(&q, MAX_K + 1).is_err());
        assert_eq!(gpu.knn(&BinaryDescriptors::new(32), 3).unwrap().len(), 0);
    }
}

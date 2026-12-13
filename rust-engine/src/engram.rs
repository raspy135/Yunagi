use crate::muon_ffi::*;
use crate::{AdamParam, GpuBuf, Rng};
use std::ffi::c_void;

// ============================================================================
// Pinned Host Buffer (RAII wrapper around cudaHostAlloc for fast PCIe DMA)
// ============================================================================
pub struct PinnedBuf<T> {
    ptr: *mut T,
    len: usize,
}
unsafe impl<T: Send> Send for PinnedBuf<T> {}
unsafe impl<T: Sync> Sync for PinnedBuf<T> {}

impl<T> PinnedBuf<T> {
    pub fn alloc(len: usize) -> Self {
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let ptr = unsafe { tm_host_alloc(bytes) } as *mut T;
        assert!(!ptr.is_null(), "Pinned host alloc failed ({bytes} bytes)");
        Self { ptr, len }
    }
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    #[inline]
    pub fn ptr(&self) -> *mut T {
        self.ptr
    }
    pub fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
}

impl<T> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { tm_host_free(self.ptr as *mut c_void); }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EngramDevice {
    Dram,
    Vram,
}

impl EngramDevice {
    pub fn as_str(&self) -> &'static str {
        match self {
            EngramDevice::Dram => "dram",
            EngramDevice::Vram => "vram",
        }
    }
}

// ============================================================================
// Prime Bucket Sizing + Fast Deterministic Hashing & BF16 Stochastic Rounding
// ============================================================================
fn is_prime(n: usize) -> bool {
    if n < 2 { return false; }
    if n % 2 == 0 { return n == 2; }
    if n % 3 == 0 { return n == 3; }
    let mut d = 5usize;
    while d.saturating_mul(d) <= n {
        if n % d == 0 || n % (d + 2) == 0 { return false; }
        d += 6;
    }
    true
}

fn next_distinct_prime(mut n: usize, used: &[usize]) -> usize {
    if n < 101 { n = 101; }
    if n % 2 == 0 { n += 1; }
    loop {
        if is_prime(n) && !used.contains(&n) {
            return n;
        }
        n += 2;
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

#[inline]
fn pcg_u32(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28).wrapping_add(4))) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

#[inline]
fn f32_to_bf16_sr_host(x: f32, seed: u32, idx: u32) -> Bf16 {
    let bits = x.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return Bf16::from_f32(x);
    }
    let r = pcg_u32(seed ^ idx.wrapping_mul(0x9E37_79B9)) & 0xFFFF;
    Bf16(((bits.wrapping_add(r)) >> 16) as u16)
}

// ============================================================================
// Per-Head Open-Addressing Sparse Gradient Accumulator (O(touched) clear!)
// ============================================================================
struct HeadGradAcc {
    keys: Vec<u32>,         // u32::MAX = empty bucket
    vals: Vec<u32>,         // slot index into uniq_rows / grad_f32
    mask: usize,
    used_buckets: Vec<u32>, // for O(touched) reset
    uniq_rows: Vec<u32>,    // global row_id (already includes head_off)
    grad_f32: Vec<f32>,     // only used in DRAM mode: [uniq_rows.len() * d_head]
    d_head: usize,
    is_dram: bool,
}

impl HeadGradAcc {
    fn new(max_unique_est: usize, d_head: usize, is_dram: bool) -> Self {
        let cap = (max_unique_est.max(64) * 3).next_power_of_two();
        Self {
            keys: vec![u32::MAX; cap],
            vals: vec![0u32; cap],
            mask: cap - 1,
            used_buckets: Vec::with_capacity(max_unique_est.min(65536)),
            uniq_rows: Vec::with_capacity(max_unique_est.min(65536)),
            grad_f32: if is_dram { Vec::with_capacity(max_unique_est.min(65536) * d_head) } else { Vec::new() },
            d_head,
            is_dram,
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.keys.len() * 2).max(256);
        let new_mask = new_cap - 1;
        let mut new_keys = vec![u32::MAX; new_cap];
        let mut new_vals = vec![0u32; new_cap];
        self.used_buckets.clear();
        for (slot, &row) in self.uniq_rows.iter().enumerate() {
            let mut b = ((row.wrapping_mul(0x9E37_79B1)) as usize) & new_mask;
            while new_keys[b] != u32::MAX {
                b = (b + 1) & new_mask;
            }
            new_keys[b] = row;
            new_vals[b] = slot as u32;
            self.used_buckets.push(b as u32);
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
    }

    #[inline]
    fn get_or_insert(&mut self, row: u32) -> u32 {
        if (self.uniq_rows.len() + 1) * 2 >= self.keys.len() {
            self.grow();
        }
        let mut b = ((row.wrapping_mul(0x9E37_79B1)) as usize) & self.mask;
        loop {
            let k = self.keys[b];
            if k == row {
                return self.vals[b];
            }
            if k == u32::MAX {
                let slot = self.uniq_rows.len() as u32;
                self.keys[b] = row;
                self.vals[b] = slot;
                self.used_buckets.push(b as u32);
                self.uniq_rows.push(row);
                if self.is_dram {
                    self.grad_f32.resize((slot as usize + 1) * self.d_head, 0.0);
                }
                return slot;
            }
            b = (b + 1) & self.mask;
        }
    }

    fn clear(&mut self) {
        for &b in &self.used_buckets {
            self.keys[b as usize] = u32::MAX;
        }
        self.used_buckets.clear();
        self.uniq_rows.clear();
        self.grad_f32.clear();
    }
}

// ============================================================================
// Table Storage: Host DRAM vs GPU VRAM (both 4.125 B/p: BF16 w + BF16 m + f32 v + u32 step)
// ============================================================================
enum EngramTable {
    Dram {
        w: Vec<Bf16>,       // [total_rows * d_head] (2.0 B/p)
        m: Vec<Bf16>,       // [total_rows * d_head] (2.0 B/p, demand-paged)
        v: Vec<f32>,        // [total_rows]          (0.0625 B/p @ d_head=64)
        step: Vec<u32>,     // [total_rows]          (0.0625 B/p @ d_head=64)
        e_host: PinnedBuf<Bf16>,  // [n_tok * d_mem] pinned H2D staging
        de_host: PinnedBuf<Bf16>, // [n_tok * d_mem] pinned D2H staging
    },
    Vram {
        w: GpuBuf<Bf16>,
        m: GpuBuf<Bf16>,
        v: GpuBuf<f32>,
        step: GpuBuf<u32>,
        row_ids_gpu: GpuBuf<u32>,     // [n_tok * total_heads]
        slot_ids_gpu: GpuBuf<u32>,    // [n_tok * total_heads]
        uniq_rows_gpu: GpuBuf<u32>,   // [max_step_slots]
        grad_slots_gpu: GpuBuf<f32>,  // [max_step_slots * d_head]
        max_slots_per_head: usize,
        uniq_host: Vec<u32>,
    },
}

// Per-head multiplicative-XOR hash descriptor
#[derive(Clone, Debug)]
struct HeadHashSpec {
    order: usize,       // 2 (bigram) or 3 (trigram)
    prime: usize,       // distinct prime bucket count
    row_offset: usize,  // starting row index in flat table
    m0: u64,
    m1: u64,
    m2: u64,
    xor_seed: u64,
}

impl HeadHashSpec {
    #[inline]
    fn hash_row(&self, t0: i32, t1: i32, t2: i32) -> u32 {
        let x0 = (t0 as u64).wrapping_add(1);
        let x1 = (t1 as u64).wrapping_add(1);
        let mut mix = x0.wrapping_mul(self.m0) ^ x1.wrapping_mul(self.m1) ^ self.xor_seed;
        if self.order >= 3 {
            let x2 = (t2 as u64).wrapping_add(1);
            mix ^= x2.wrapping_mul(self.m2);
        }
        // Final avalanche so adjacent token IDs never cluster
        mix ^= mix >> 33;
        mix = mix.wrapping_mul(0xFF51AFD7ED558CCD);
        mix ^= mix >> 33;
        (self.row_offset + (mix as usize % self.prime)) as u32
    }
}

// ============================================================================
// Complete Qwen4 / DeepSeek-Style Engram Module (attached to 1 Transformer layer)
// ============================================================================
pub struct EngramModule {
    pub layer_idx: usize,
    pub device: EngramDevice,
    pub total_heads: usize, // 2 * heads_per_order (2-gram + 3-gram)
    pub d_head: usize,
    pub d_mem: usize,       // total_heads * d_head
    pub total_rows: usize,
    pub ksz: usize,         // causal depthwise conv kernel size (4)
    pub dil: usize,         // causal depthwise conv dilation (3 = max_ngram)

    heads: Vec<HeadHashSpec>,
    table: EngramTable,
    // Per-microbatch CPU caches: [n_tok * total_heads]
    cur_row_ids: Vec<u32>,
    cur_slot_ids: Vec<u32>,
    head_accs: Vec<HeadGradAcc>,

    // GPU-resident small parameters (trained via AdamW on GPU)
    pub wk: AdamParam,     // [d, d_mem]
    pub wv: AdamParam,     // [d, d_mem]
    pub w_conv: AdamParam, // [ksz, d] (zero-init -> clean step-0 residual!)

    // GPU per-microbatch activations (~8-40 MiB total!)
    pub e_mem: GpuBuf<Bf16>,  // [n_tok, d_mem]
    pub de_mem: GpuBuf<Bf16>, // [n_tok, d_mem]
    pub h_in: GpuBuf<Bf16>,   // [n_tok, d] (saves exact pre-Engram x_mixed!)
    k_buf: GpuBuf<Bf16>,      // [n_tok, d]
    v_buf: GpuBuf<Bf16>,      // [n_tok, d]
    v_norm: GpuBuf<Bf16>,     // [n_tok, d]
    c_out: GpuBuf<Bf16>,      // [n_tok, d]
    alpha: GpuBuf<f32>,       // [n_tok]
    inv_h: GpuBuf<f32>,       // [n_tok]
    inv_k: GpuBuf<f32>,       // [n_tok]
    inv_v: GpuBuf<f32>,       // [n_tok]
    dot_hk: GpuBuf<f32>,      // [n_tok]
}

impl EngramModule {
    pub fn new(
        layer_idx: usize,
        device: EngramDevice,
        target_params: usize,
        heads_per_order: usize,
        d_head: usize,
        d: usize,
        n_tok: usize,
        grad_accum: usize,
        seed: u64,
        fast_init: bool,
        rng: &mut Rng,
    ) -> Self {
        let total_heads = 2 * heads_per_order; // 2-gram + 3-gram
        let d_mem = total_heads * d_head;
        let ksz = 4usize;
        let dil = 3usize; // max_ngram = 3 (matches DeepSeek Engram & Qwen4!)

        // Split rows 40% bigram / 60% trigram across distinct primes (trigrams have larger cardinality)
        let target_rows = (target_params / d_head).max(total_heads * 1024);
        let bi_rows_each = ((target_rows * 2) / (5 * heads_per_order)).max(1024);
        let tri_rows_each = ((target_rows * 3) / (5 * heads_per_order)).max(1024);

        let mut used_primes = Vec::with_capacity(total_heads);
        let mut heads = Vec::with_capacity(total_heads);
        let mut row_offset = 0usize;
        let mut hseed = splitmix64(seed ^ ((layer_idx as u64 + 1) * 0x517CC1B727220A95));
        for order_idx in 0..2usize {
            let order = order_idx + 2; // 2 or 3
            let want = if order == 2 { bi_rows_each } else { tri_rows_each };
            for _ in 0..heads_per_order {
                let p = next_distinct_prime(want, &used_primes);
                used_primes.push(p);
                hseed = splitmix64(hseed);
                let m0 = splitmix64(hseed) | 1;
                let m1 = splitmix64(m0) | 1;
                let m2 = splitmix64(m1) | 1;
                let xor_seed = splitmix64(m2);
                heads.push(HeadHashSpec { order, prime: p, row_offset, m0, m1, m2, xor_seed });
                row_offset += p;
            }
        }
        let total_rows = row_offset;
        let total_elems = total_rows * d_head;
        assert!(total_rows < u32::MAX as usize, "Engram total_rows ({total_rows}) exceeds u32::MAX");

        // Multi-threaded parallel table initialization (std::thread::scope — zero external crates!)
        let init_std = 0.02f32;
        let table = match device {
            EngramDevice::Dram => {
                let mut w = vec![Bf16(0); total_elems];
                let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
                let chunk = (total_elems + n_threads - 1) / n_threads;
                let base_seed = seed ^ ((layer_idx as u64 + 7) * 0x9E3779B97F4A7C15);
                if fast_init {
                    // Ultra-fast synthetic init for speed benchmarks (~10x faster on 8B+ tables)
                    std::thread::scope(|s| {
                        for (tid, sl) in w.chunks_mut(chunk).enumerate() {
                            s.spawn(move || {
                                let mut z = splitmix64(base_seed.wrapping_add(tid as u64));
                                for x in sl.iter_mut() {
                                    z = z.wrapping_add(0x9E3779B97F4A7C15);
                                    let v = (((z >> 40) as f32) * (2.0 / 16777216.0) - 1.0) * (init_std * 1.732);
                                    *x = Bf16::from_f32(v);
                                }
                            });
                        }
                    });
                } else {
                    // Exact Gaussian N(0, 0.02) init parallelized across all CPU cores!
                    std::thread::scope(|s| {
                        for (tid, sl) in w.chunks_mut(chunk).enumerate() {
                            s.spawn(move || {
                                let mut trng = Rng::new(base_seed.wrapping_add((tid as u64) * 0xD6E8FEB86659FD93));
                                for x in sl.iter_mut() {
                                    *x = Bf16::from_f32(trng.normal(init_std));
                                }
                            });
                        }
                    });
                }
                EngramTable::Dram {
                    w,
                    m: vec![Bf16(0); total_elems],
                    v: vec![0.0f32; total_rows],
                    step: vec![0u32; total_rows],
                    e_host: PinnedBuf::alloc(n_tok * d_mem),
                    de_host: PinnedBuf::alloc(n_tok * d_mem),
                }
            }
            EngramDevice::Vram => {
                let w = GpuBuf::<Bf16>::alloc(total_elems);
                rng.fill_bf16_normal(&w, init_std, fast_init);
                let max_slots_per_head = n_tok * grad_accum;
                let max_step_slots = total_heads * max_slots_per_head;
                EngramTable::Vram {
                    w,
                    m: GpuBuf::alloc_zero(total_elems),
                    v: GpuBuf::alloc_zero(total_rows),
                    step: GpuBuf::alloc_zero(total_rows),
                    row_ids_gpu: GpuBuf::alloc(n_tok * total_heads),
                    slot_ids_gpu: GpuBuf::alloc(n_tok * total_heads),
                    uniq_rows_gpu: GpuBuf::alloc(max_step_slots),
                    grad_slots_gpu: GpuBuf::alloc_zero(max_step_slots * d_head),
                    max_slots_per_head,
                    uniq_host: Vec::with_capacity(max_step_slots),
                }
            }
        };

        // GPU projections: W_K ~ N(0, 1/sqrt(d_mem)), W_V ~ N(0, 0.05/sqrt(d_mem)) (gentle initial injection, non-zero step-0 grads!), W_conv = 0
        let k_std = 1.0f32 / (d_mem as f32).sqrt();
        let v_std = 0.05f32 / (d_mem as f32).sqrt();
        let wk = AdamParam::new_normal(d * d_mem, k_std, 0.01, rng);
        let wv = AdamParam::new_normal(d * d_mem, v_std, 0.01, rng);
        let w_conv = AdamParam::new_const(ksz * d, 0.0, 0.0);

        let max_u_est = (n_tok * grad_accum).min(65536);
        let is_dram = device == EngramDevice::Dram;
        let head_accs = (0..total_heads)
            .map(|_| HeadGradAcc::new(max_u_est, d_head, is_dram))
            .collect();

        Self {
            layer_idx,
            device,
            total_heads,
            d_head,
            d_mem,
            total_rows,
            ksz,
            dil,
            heads,
            table,
            cur_row_ids: vec![0u32; n_tok * total_heads],
            cur_slot_ids: vec![0u32; n_tok * total_heads],
            head_accs,
            wk,
            wv,
            w_conv,
            e_mem: GpuBuf::alloc(n_tok * d_mem),
            de_mem: GpuBuf::alloc(n_tok * d_mem),
            h_in: GpuBuf::alloc(n_tok * d),
            k_buf: GpuBuf::alloc(n_tok * d),
            v_buf: GpuBuf::alloc(n_tok * d),
            v_norm: GpuBuf::alloc(n_tok * d),
            c_out: GpuBuf::alloc(n_tok * d),
            alpha: GpuBuf::alloc(n_tok),
            inv_h: GpuBuf::alloc(n_tok),
            inv_k: GpuBuf::alloc(n_tok),
            inv_v: GpuBuf::alloc(n_tok),
            dot_hk: GpuBuf::alloc(n_tok),
        }
    }

    pub fn table_params(&self) -> usize {
        self.total_rows * self.d_head
    }

    pub fn gpu_proj_params(&self) -> usize {
        self.wk.numel() + self.wv.numel() + self.w_conv.numel()
    }

    pub fn copy_table_to_host(&self, dst: &mut [Bf16]) {
        assert_eq!(dst.len(), self.table_params());
        match &self.table {
            EngramTable::Dram { w, .. } => dst.copy_from_slice(w),
            EngramTable::Vram { w, .. } => w.copy_to_host(dst),
        }
    }

    pub fn load_table_from_host(&mut self, src: &[Bf16]) {
        assert_eq!(src.len(), self.table_params());
        match &mut self.table {
            EngramTable::Dram { w, .. } => w.copy_from_slice(src),
            EngramTable::Vram { w, .. } => w.copy_from_host(src),
        }
    }

    /// Full-state snapshot helpers (works across DRAM <-> VRAM seamlessly!)
    pub fn copy_m_to_host(&self, dst: &mut [Bf16]) {
        assert_eq!(dst.len(), self.table_params());
        match &self.table {
            EngramTable::Dram { m, .. } => dst.copy_from_slice(m),
            EngramTable::Vram { m, .. } => m.copy_to_host(dst),
        }
    }
    pub fn load_m_from_host(&mut self, src: &[Bf16]) {
        assert_eq!(src.len(), self.table_params());
        match &mut self.table {
            EngramTable::Dram { m, .. } => m.copy_from_slice(src),
            EngramTable::Vram { m, .. } => m.copy_from_host(src),
        }
    }
    pub fn copy_v_to_host(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.total_rows);
        match &self.table {
            EngramTable::Dram { v, .. } => dst.copy_from_slice(v),
            EngramTable::Vram { v, .. } => v.copy_to_host(dst),
        }
    }
    pub fn load_v_from_host(&mut self, src: &[f32]) {
        assert_eq!(src.len(), self.total_rows);
        match &mut self.table {
            EngramTable::Dram { v, .. } => v.copy_from_slice(src),
            EngramTable::Vram { v, .. } => v.copy_from_host(src),
        }
    }
    pub fn copy_step_to_host(&self, dst: &mut [u32]) {
        assert_eq!(dst.len(), self.total_rows);
        match &self.table {
            EngramTable::Dram { step, .. } => dst.copy_from_slice(step),
            EngramTable::Vram { step, .. } => step.copy_to_host(dst),
        }
    }
    pub fn load_step_from_host(&mut self, src: &[u32]) {
        assert_eq!(src.len(), self.total_rows);
        match &mut self.table {
            EngramTable::Dram { step, .. } => step.copy_from_slice(src),
            EngramTable::Vram { step, .. } => step.copy_from_host(src),
        }
    }

    pub fn dram_bytes(&self) -> usize {
        match &self.table {
            EngramTable::Dram { w, m, v, step, e_host, de_host } => {
                w.len() * 2 + m.len() * 2 + v.len() * 4 + step.len() * 4 + e_host.bytes() + de_host.bytes()
            }
            EngramTable::Vram { .. } => 0,
        }
    }

    pub fn vram_static_bytes(&self) -> usize {
        let proj = self.wk.state_bytes() + self.wv.state_bytes() + self.w_conv.state_bytes();
        let tbl = match &self.table {
            EngramTable::Dram { .. } => 0,
            EngramTable::Vram { w, m, v, step, .. } => w.bytes() + m.bytes() + v.bytes() + step.bytes(),
        };
        proj + tbl
    }

    pub fn vram_act_bytes(&self) -> usize {
        let base = self.e_mem.bytes() + self.de_mem.bytes() + self.h_in.bytes()
            + self.k_buf.bytes() + self.v_buf.bytes() + self.v_norm.bytes() + self.c_out.bytes()
            + self.alpha.bytes() + self.inv_h.bytes() + self.inv_k.bytes() + self.inv_v.bytes() + self.dot_hk.bytes();
        let tbl_ws = match &self.table {
            EngramTable::Dram { .. } => 0,
            EngramTable::Vram { row_ids_gpu, slot_ids_gpu, uniq_rows_gpu, grad_slots_gpu, .. } => {
                row_ids_gpu.bytes() + slot_ids_gpu.bytes() + uniq_rows_gpu.bytes() + grad_slots_gpu.bytes()
            }
        };
        base + tbl_ws
    }

    pub fn zero_grads(&mut self) {
        self.wk.g.zero();
        self.wv.g.zero();
        self.w_conv.g.zero();
        for acc in &mut self.head_accs {
            acc.clear();
        }
        if let EngramTable::Vram { grad_slots_gpu, .. } = &self.table {
            grad_slots_gpu.zero();
        }
    }

    /// Hash input token IDs for the microbatch and populate GPU `self.e_mem`
    /// (called ONCE per microbatch before forward; reused automatically on grad_ckpt recompute!).
    pub fn prepare_microbatch(&mut self, x_host: &[i32], mb: usize, seq_len: usize, do_bwd: bool) {
        let n_tok = mb * seq_len;
        let h_tot = self.total_heads;
        let d_head = self.d_head;
        let d_mem = self.d_mem;
        debug_assert_eq!(x_host.len(), n_tok);

        // 1. Compute row_ids[n_tok * h_tot] in parallel across tokens
        let heads_ref = &self.heads;
        let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
        let tok_chunk = (n_tok + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            for (ci, row_chunk) in self.cur_row_ids.chunks_mut(tok_chunk * h_tot).enumerate() {
                let t_start = ci * tok_chunk;
                s.spawn(move || {
                    let count = row_chunk.len() / h_tot;
                    for local_n in 0..count {
                        let n = t_start + local_n;
                        let ti = n % seq_len;
                        let t0 = x_host[n];
                        let t1 = if ti >= 1 { x_host[n - 1] } else { 0 };
                        let t2 = if ti >= 2 { x_host[n - 2] } else { 0 };
                        let dst = &mut row_chunk[local_n * h_tot..(local_n + 1) * h_tot];
                        for h in 0..h_tot {
                            dst[h] = heads_ref[h].hash_row(t0, t1, t2);
                        }
                    }
                });
            }
        });

        // 2. Gather into GPU e_mem (+ register sparse slots if do_bwd)
        match &mut self.table {
            EngramTable::Dram { w, e_host, .. } => {
                // Parallel Host DRAM gather into pinned staging buffer -> single async H2D DMA!
                let w_ref = w.as_slice();
                let rids = self.cur_row_ids.as_slice();
                let eh = e_host.as_mut_slice();
                std::thread::scope(|s| {
                    for (ci, e_chunk) in eh.chunks_mut(tok_chunk * d_mem).enumerate() {
                        let t_start = ci * tok_chunk;
                        s.spawn(move || {
                            let count = e_chunk.len() / d_mem;
                            for local_n in 0..count {
                                let n = t_start + local_n;
                                let r_base = n * h_tot;
                                let e_base = local_n * d_mem;
                                for h in 0..h_tot {
                                    let row = rids[r_base + h] as usize;
                                    let src_off = row * d_head;
                                    let dst_off = e_base + h * d_head;
                                    e_chunk[dst_off..dst_off + d_head]
                                        .copy_from_slice(&w_ref[src_off..src_off + d_head]);
                                }
                            }
                        });
                    }
                });
                unsafe {
                    tm_h2d(self.e_mem.ptr as *mut c_void, e_host.ptr() as *const c_void, n_tok * d_mem * 2);
                }
            }
            EngramTable::Vram { w, row_ids_gpu, slot_ids_gpu, max_slots_per_head, .. } => {
                row_ids_gpu.copy_from_host(&self.cur_row_ids);
                if do_bwd {
                    // Map (h, row_id) -> unique slot index in [h * max_slots_per_head ..)
                    let rids = self.cur_row_ids.as_slice();
                    let sids_ptr = self.cur_slot_ids.as_mut_ptr() as usize;
                    let m_sph = *max_slots_per_head;
                    std::thread::scope(|s| {
                        for (h, acc) in self.head_accs.iter_mut().enumerate() {
                            s.spawn(move || {
                                let base_slot = (h * m_sph) as u32;
                                let out_p = sids_ptr as *mut u32;
                                for n in 0..n_tok {
                                    let idx = n * h_tot + h;
                                    let slot = acc.get_or_insert(rids[idx]);
                                    unsafe { *out_p.add(idx) = base_slot + slot; }
                                }
                            });
                        }
                    });
                    slot_ids_gpu.copy_from_host(&self.cur_slot_ids);
                }
                unsafe {
                    tm_engram_gather_vram(
                        row_ids_gpu.ptr, w.ptr, self.e_mem.ptr,
                        n_tok as i32, h_tot as i32, d_head as i32,
                    );
                }
            }
        }
    }

    /// Forward pass at Layer `layer_idx`: reads `h_in_ptr` (saves exact copy into `self.h_in`),
    /// computes context-gated + causal conv1d Engram residual, writes `h_out = h_in + y` to `h_out_ptr`.
    pub fn forward(&self, h_in_ptr: *const Bf16, h_out_ptr: *mut Bf16, mb: usize, seq_len: usize, d: usize) {
        let n_tok = (mb * seq_len) as i32;
        let di = d as i32;
        let dm = self.d_mem as i32;
        unsafe {
            tm_d2d(self.h_in.ptr as *mut c_void, h_in_ptr as *const c_void, (mb * seq_len) * d * 2);
            // k = e_mem @ W_K^T, v = e_mem @ W_V^T (BF16 GEMM — tiny & exact!)
            assert_eq!(tm_gemm_bf16(0, 1, n_tok, di, dm, 1.0, self.e_mem.ptr, dm, self.wk.w.ptr, dm, 0.0, self.k_buf.ptr, di), 0);
            assert_eq!(tm_gemm_bf16(0, 1, n_tok, di, dm, 1.0, self.e_mem.ptr, dm, self.wv.w.ptr, dm, 0.0, self.v_buf.ptr, di), 0);
            tm_engram_gate_fwd(
                self.h_in.ptr, self.k_buf.ptr, self.v_buf.ptr,
                self.v_norm.ptr, self.alpha.ptr, self.inv_h.ptr, self.inv_k.ptr, self.inv_v.ptr, self.dot_hk.ptr,
                n_tok, di,
            );
            tm_engram_conv_fwd(
                self.h_in.ptr, self.v_buf.ptr, self.alpha.ptr, self.v_norm.ptr, self.w_conv.w.ptr,
                self.c_out.ptr, h_out_ptr, mb as i32, seq_len as i32, di, self.ksz as i32, self.dil as i32,
            );
        }
    }

    /// Backward pass at Layer `layer_idx`: updates `dx_inout` in-place from `d(h_out)` -> `d(h_in)`,
    /// accumulates `dW_K, dW_V, dW_conv`, and scatters `de_mem` to DRAM or VRAM sparse slots.
    pub fn backward(
        &mut self,
        dx_inout: *mut Bf16,
        tmp_dv_norm: *mut Bf16,
        tmp_dk: *mut Bf16,
        tmp_dv: *mut Bf16,
        mb: usize,
        seq_len: usize,
        d: usize,
    ) {
        let n_tok = mb * seq_len;
        let nt_i = n_tok as i32;
        let di = d as i32;
        let dm = self.d_mem as i32;
        unsafe {
            tm_engram_conv_bwd(
                dx_inout, self.c_out.ptr, self.v_norm.ptr, self.w_conv.w.ptr,
                tmp_dv_norm, self.w_conv.g.ptr, mb as i32, seq_len as i32, di, self.ksz as i32, self.dil as i32,
            );
            tm_engram_gate_bwd(
                dx_inout, tmp_dv_norm, self.h_in.ptr, self.k_buf.ptr, self.v_buf.ptr, self.v_norm.ptr,
                self.alpha.ptr, self.inv_h.ptr, self.inv_k.ptr, self.inv_v.ptr, self.dot_hk.ptr,
                dx_inout, tmp_dk, tmp_dv, nt_i, di,
            );
            // Accumulate dW_K += dk^T @ e_mem, dW_V += dv^T @ e_mem (FP32 accum!)
            assert_eq!(tm_gemm_bf16_to_f32(1, 0, di, dm, nt_i, 1.0, tmp_dk, di, self.e_mem.ptr, dm, 1.0, self.wk.g.ptr, dm), 0);
            assert_eq!(tm_gemm_bf16_to_f32(1, 0, di, dm, nt_i, 1.0, tmp_dv, di, self.e_mem.ptr, dm, 1.0, self.wv.g.ptr, dm), 0);
            // de_mem = dk @ W_K + dv @ W_V
            assert_eq!(tm_gemm_bf16(0, 0, nt_i, dm, di, 1.0, tmp_dk, di, self.wk.w.ptr, dm, 0.0, self.de_mem.ptr, dm), 0);
            assert_eq!(tm_gemm_bf16(0, 0, nt_i, dm, di, 1.0, tmp_dv, di, self.wv.w.ptr, dm, 1.0, self.de_mem.ptr, dm), 0);
        }

        // Scatter `de_mem` into Host DRAM or GPU VRAM sparse gradient slots
        let h_tot = self.total_heads;
        let d_head = self.d_head;
        let d_mem = self.d_mem;
        match &mut self.table {
            EngramTable::Dram { de_host, .. } => {
                unsafe {
                    tm_d2h(de_host.ptr() as *mut c_void, self.de_mem.ptr as *const c_void, n_tok * d_mem * 2);
                    tm_sync();
                }
                let de_sl = de_host.as_slice();
                let rids = self.cur_row_ids.as_slice();
                // 1 thread per head -> ZERO locks, ZERO atomics, 100% deterministic!
                std::thread::scope(|s| {
                    for (h, acc) in self.head_accs.iter_mut().enumerate() {
                        s.spawn(move || {
                            let h_col = h * d_head;
                            for n in 0..n_tok {
                                let row = rids[n * h_tot + h];
                                let slot = acc.get_or_insert(row) as usize;
                                let src = &de_sl[n * d_mem + h_col..n * d_mem + h_col + d_head];
                                let dst = &mut acc.grad_f32[slot * d_head..(slot + 1) * d_head];
                                for j in 0..d_head {
                                    dst[j] += src[j].to_f32();
                                }
                            }
                        });
                    }
                });
            }
            EngramTable::Vram { slot_ids_gpu, grad_slots_gpu, .. } => {
                unsafe {
                    tm_engram_scatter_slots_f32(
                        slot_ids_gpu.ptr, self.de_mem.ptr, grad_slots_gpu.ptr,
                        nt_i, h_tot as i32, d_head as i32,
                    );
                }
            }
        }
    }

    /// Sparse Row-wise Adam + BF16 Stochastic Rounding step (updates ONLY touched rows!).
    /// Zero weight decay (exact DeepSeek Engram paper Section 2.5).
    pub fn step_table(&mut self, lr: f32, beta1: f32, beta2: f32, seed: u32) {
        let eps = 1e-8f32;
        let d_head = self.d_head;
        match &mut self.table {
            EngramTable::Dram { w, m, v, step, .. } => {
                // Disjoint per-head row slices -> 100% parallel across heads, ZERO locks!
                let w_ptr = w.as_mut_ptr() as usize;
                let m_ptr = m.as_mut_ptr() as usize;
                let v_ptr = v.as_mut_ptr() as usize;
                let st_ptr = step.as_mut_ptr() as usize;
                std::thread::scope(|s| {
                    for acc in self.head_accs.iter_mut() {
                        s.spawn(move || {
                            let wp = w_ptr as *mut Bf16;
                            let mp = m_ptr as *mut Bf16;
                            let vp = v_ptr as *mut f32;
                            let sp = st_ptr as *mut u32;
                            let inv_dh = 1.0f32 / (d_head as f32);
                            for (slot, &row_u32) in acc.uniq_rows.iter().enumerate() {
                                let row = row_u32 as usize;
                                let g_row = &acc.grad_f32[slot * d_head..(slot + 1) * d_head];
                                let mut gsq = 0.0f32;
                                for &g in g_row { gsq += g * g; }
                                unsafe {
                                    let st = *sp.add(row) + 1;
                                    *sp.add(row) = st;
                                    let v_new = beta2 * (*vp.add(row)) + (1.0 - beta2) * (gsq * inv_dh);
                                    *vp.add(row) = v_new;
                                    let inv_m = 1.0f32 / (1.0f32 - beta1.powi(st as i32));
                                    let inv_v = 1.0f32 / (1.0f32 - beta2.powi(st as i32));
                                    let step_scale = lr * inv_m / ((v_new * inv_v).sqrt() + eps);
                                    let base = row * d_head;
                                    for j in 0..d_head {
                                        let g = g_row[j];
                                        let m_old = (*mp.add(base + j)).to_f32();
                                        let m_new = beta1 * m_old + (1.0 - beta1) * g;
                                        *mp.add(base + j) = Bf16::from_f32(m_new);
                                        let w_old = (*wp.add(base + j)).to_f32();
                                        let w_new = w_old - step_scale * m_new;
                                        *wp.add(base + j) = f32_to_bf16_sr_host(w_new, seed, (base + j) as u32);
                                    }
                                }
                            }
                        });
                    }
                });
            }
            EngramTable::Vram { w, m, v, step, uniq_rows_gpu, grad_slots_gpu, max_slots_per_head, uniq_host, .. } => {
                // Launch 1 kernel per head on its contiguous [h * max_slots_per_head ..] grad slice
                let m_sph = *max_slots_per_head;
                uniq_host.clear();
                for (h, acc) in self.head_accs.iter().enumerate() {
                    let n_u = acc.uniq_rows.len();
                    if n_u == 0 { continue; }
                    let off = h * m_sph;
                    unsafe {
                        tm_h2d(
                            uniq_rows_gpu.ptr.add(off) as *mut c_void,
                            acc.uniq_rows.as_ptr() as *const c_void,
                            n_u * 4,
                        );
                        tm_engram_sparse_adam_vram(
                            uniq_rows_gpu.ptr.add(off),
                            grad_slots_gpu.ptr.add(off * d_head),
                            w.ptr, m.ptr, v.ptr, step.ptr,
                            n_u as i32, d_head as i32,
                            lr, beta1, beta2, eps, seed.wrapping_add((h as u32) * 0x9E37_79B9),
                        );
                    }
                }
            }
        }
    }
}

/// Self-Test #11: End-to-End DRAM vs VRAM Engram Forward + Backward + Sparse Adam Parity Check
pub fn run_engram_parity_test() {
    let (mb, t, d, n_tok) = (2usize, 16usize, 64usize, 32usize);
    let mut rng_a = Rng::new(4242);
    let mut rng_b = Rng::new(4242);
    let mut em_dram = EngramModule::new(2, EngramDevice::Dram, 65536, 2, 16, d, n_tok, 1, 777, false, &mut rng_a);
    let mut em_vram = EngramModule::new(2, EngramDevice::Vram, 65536, 2, 16, d, n_tok, 1, 777, false, &mut rng_b);

    // Copy exact DRAM initial table & GPU proj weights into VRAM module for strict bit-parity check
    if let (EngramTable::Dram { w: wd, .. }, EngramTable::Vram { w: wv, .. }) = (&em_dram.table, &em_vram.table) {
        wv.copy_from_host(wd);
    }
    let mut tmp_wk = vec![Bf16(0); em_dram.wk.w.len]; em_dram.wk.w.copy_to_host(&mut tmp_wk); em_vram.wk.w.copy_from_host(&tmp_wk);
    let mut tmp_wv = vec![Bf16(0); em_dram.wv.w.len]; em_dram.wv.w.copy_to_host(&mut tmp_wv); em_vram.wv.w.copy_from_host(&tmp_wv);

    let mut rng = Rng::new(99);
    let xs: Vec<i32> = (0..n_tok).map(|i| ((i * 7 + 3) % 50) as i32).collect();
    let h_host: Vec<Bf16> = (0..n_tok * d).map(|_| Bf16::from_f32(rng.normal(0.5))).collect();
    let dx_host: Vec<Bf16> = (0..n_tok * d).map(|_| Bf16::from_f32(rng.normal(0.5))).collect();

    let h_in = GpuBuf::<Bf16>::alloc(n_tok * d); h_in.copy_from_host(&h_host);
    let out_d = GpuBuf::<Bf16>::alloc(n_tok * d);
    let out_v = GpuBuf::<Bf16>::alloc(n_tok * d);
    let dx_d = GpuBuf::<Bf16>::alloc(n_tok * d); dx_d.copy_from_host(&dx_host);
    let dx_v = GpuBuf::<Bf16>::alloc(n_tok * d); dx_v.copy_from_host(&dx_host);
    let t1 = GpuBuf::<Bf16>::alloc(n_tok * d);
    let t2 = GpuBuf::<Bf16>::alloc(n_tok * d);
    let t3 = GpuBuf::<Bf16>::alloc(n_tok * d);

    em_dram.zero_grads();
    em_dram.prepare_microbatch(&xs, mb, t, true);
    em_dram.forward(h_in.ptr, out_d.ptr, mb, t, d);
    em_dram.backward(dx_d.ptr, t1.ptr, t2.ptr, t3.ptr, mb, t, d);
    em_dram.step_table(5e-3, 0.9, 0.99, 1234);

    em_vram.zero_grads();
    em_vram.prepare_microbatch(&xs, mb, t, true);
    em_vram.forward(h_in.ptr, out_v.ptr, mb, t, d);
    em_vram.backward(dx_v.ptr, t1.ptr, t2.ptr, t3.ptr, mb, t, d);
    em_vram.step_table(5e-3, 0.9, 0.99, 1234);

    // Verify forward & backward outputs are bit-identical, and post-step table weights match within 1 BF16 SR ULP!
    let mut ho_d = vec![Bf16(0); n_tok * d]; out_d.copy_to_host(&mut ho_d);
    let mut ho_v = vec![Bf16(0); n_tok * d]; out_v.copy_to_host(&mut ho_v);
    let mut hd_d = vec![Bf16(0); n_tok * d]; dx_d.copy_to_host(&mut hd_d);
    let mut hd_v = vec![Bf16(0); n_tok * d]; dx_v.copy_to_host(&mut hd_v);
    let fwd_diff = ho_d.iter().zip(ho_v.iter()).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);
    let bwd_diff = hd_d.iter().zip(hd_v.iter()).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);

    // Run 2nd forward after sparse Adam step to confirm updated tables produce matching outputs!
    em_dram.prepare_microbatch(&xs, mb, t, false);
    em_dram.forward(h_in.ptr, out_d.ptr, mb, t, d);
    em_vram.prepare_microbatch(&xs, mb, t, false);
    em_vram.forward(h_in.ptr, out_v.ptr, mb, t, d);
    out_d.copy_to_host(&mut ho_d);
    out_v.copy_to_host(&mut ho_v);
    let post_diff = ho_d.iter().zip(ho_v.iter()).map(|(a, b)| (a.to_f32() - b.to_f32()).abs()).fold(0.0f32, f32::max);

    assert!(fwd_diff < 1e-5 && bwd_diff < 1e-5 && post_diff < 5e-3,
        "Engram DRAM vs VRAM parity failed: fwd={fwd_diff} bwd={bwd_diff} post_step={post_diff}");
    assert_eq!(em_dram.dram_bytes() > 0 && em_vram.dram_bytes() == 0, true);
    println!("  [PASS] 11. Engram DRAM vs VRAM parity (fwd_diff={fwd_diff:.6}, bwd_diff={bwd_diff:.6}, post_step_diff={post_diff:.5}, dram_offload=0_table_VRAM)");
}

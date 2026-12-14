mod engram;
mod muon_ffi;

use engram::{EngramDevice, EngramModule};
use muon_ffi::*;
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

// ============================================================================
// Minimal RAII GPU Buffer + Fast Deterministic PRNG (xoshiro256** + Box-Muller)
// ============================================================================
pub(crate) struct GpuBuf<T> {
    pub(crate) ptr: *mut T,
    pub(crate) len: usize,
}

impl<T> GpuBuf<T> {
    pub(crate) fn alloc(len: usize) -> Self {
        let bytes = len.max(1) * std::mem::size_of::<T>();
        let ptr = unsafe { tm_malloc(bytes) } as *mut T;
        assert!(!ptr.is_null(), "GPU alloc failed ({bytes} bytes)");
        Self { ptr, len }
    }
    pub(crate) fn alloc_zero(len: usize) -> Self {
        let b = Self::alloc(len);
        b.zero();
        b
    }
    pub(crate) fn zero(&self) {
        if self.len > 0 {
            unsafe {
                tm_memset_zero(self.ptr as *mut c_void, self.len * std::mem::size_of::<T>());
            }
        }
    }
    pub(crate) fn copy_from_host(&self, src: &[T]) {
        assert!(src.len() <= self.len);
        if !src.is_empty() {
            unsafe {
                tm_h2d(
                    self.ptr as *mut c_void,
                    src.as_ptr() as *const c_void,
                    src.len() * std::mem::size_of::<T>(),
                );
            }
        }
    }
    pub(crate) fn copy_to_host(&self, dst: &mut [T]) {
        assert!(dst.len() <= self.len);
        if !dst.is_empty() {
            unsafe {
                tm_d2h(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr as *const c_void,
                    dst.len() * std::mem::size_of::<T>(),
                );
                tm_sync();
            }
        }
    }
    pub(crate) fn bytes(&self) -> usize {
        self.len * std::mem::size_of::<T>()
    }
}

impl<T> Drop for GpuBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { tm_free(self.ptr as *mut c_void); }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub(crate) struct Rng {
    s: u64,
}
impl Rng {
    pub(crate) fn new(seed: u64) -> Self { Self { s: seed.wrapping_add(0x9E3779B97F4A7C15) } }
    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut z = self.s;
        self.s = self.s.wrapping_add(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    #[inline]
    pub(crate) fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) * (1.0 / 16777216.0)
    }
    #[inline]
    pub(crate) fn normal(&mut self, std: f32) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * std
    }
    pub(crate) fn fill_bf16_uniform(&mut self, buf: &GpuBuf<Bf16>, lo: f32, hi: f32, fast: bool) {
        let chunk = 4_000_000usize.min(buf.len);
        let mut host = vec![Bf16(0); chunk];
        let span = hi - lo;
        if fast {
            for x in &mut host { *x = Bf16::from_f32(lo + self.next_f32() * span); }
        }
        let mut off = 0usize;
        while off < buf.len {
            let n = (buf.len - off).min(chunk);
            if !fast {
                for i in 0..n { host[i] = Bf16::from_f32(lo + self.next_f32() * span); }
            }
            unsafe {
                tm_h2d(buf.ptr.add(off) as *mut c_void, host.as_ptr() as *const c_void, n * 2);
            }
            off += n;
        }
    }
    pub(crate) fn fill_bf16_normal(&mut self, buf: &GpuBuf<Bf16>, std: f32, fast: bool) {
        let chunk = 4_000_000usize.min(buf.len);
        let mut host = vec![Bf16(0); chunk];
        if fast {
            for x in &mut host { *x = Bf16::from_f32(self.normal(std)); }
        }
        let mut off = 0usize;
        while off < buf.len {
            let n = (buf.len - off).min(chunk);
            if !fast {
                for i in 0..n {
                    host[i] = Bf16::from_f32(self.normal(std));
                }
            }
            unsafe {
                tm_h2d(
                    buf.ptr.add(off) as *mut c_void,
                    host.as_ptr() as *const c_void,
                    n * 2,
                );
            }
            off += n;
        }
    }
}

// ============================================================================
// Parameter Containers: Zero-G Muon (BF16 3.016 B/p | Native FP8-SR 2.016 B/p) + Adam
// ============================================================================
struct MuonParam {
    w: GpuBuf<Bf16>,     // 2.0 B/p
    m_q: GpuBuf<i8>,     // 1.0 B/p
    m_s: GpuBuf<Bf16>,   // 0.0156 B/p (block=128)
    v_state: GpuBuf<f32>, // NorMuon factored 2nd moment (~0.004 B/p)
    rows: usize,
    cols: usize,
    #[allow(dead_code)]
    chunks: usize,
}
impl MuonParam {
    fn new(rows: usize, cols: usize, chunks: usize, std: f32, fast: bool, rng: &mut Rng) -> Self {
        let n = rows * cols;
        let w = GpuBuf::<Bf16>::alloc(n);
        rng.fill_bf16_normal(&w, std, fast);
        let n_blk = (n + 127) / 128;
        let m_full = rows / chunks;
        let v_len = chunks * m_full.max(cols);
        Self {
            w,
            m_q: GpuBuf::alloc_zero(n),
            m_s: GpuBuf::alloc_zero(n_blk),
            v_state: GpuBuf::alloc_zero(v_len),
            rows,
            cols,
            chunks,
        }
    }
    fn new_uniform(rows: usize, cols: usize, chunks: usize, bound: f32, fast: bool, rng: &mut Rng) -> Self {
        let n = rows * cols;
        let w = GpuBuf::<Bf16>::alloc(n);
        if bound == 0.0 {
            w.zero();
        } else {
            rng.fill_bf16_uniform(&w, -bound, bound, fast);
        }
        let n_blk = (n + 127) / 128;
        let m_full = rows / chunks;
        let v_len = chunks * m_full.max(cols);
        Self {
            w,
            m_q: GpuBuf::alloc_zero(n),
            m_s: GpuBuf::alloc_zero(n_blk),
            v_state: GpuBuf::alloc_zero(v_len),
            rows,
            cols,
            chunks,
        }
    }
    fn state_bytes(&self) -> usize { self.w.bytes() + self.m_q.bytes() + self.m_s.bytes() + self.v_state.bytes() }
    fn numel(&self) -> usize { self.rows * self.cols }
}

struct Nvfp4ExpertCache {
    w_fp4: GpuBuf<u8>,
    sf_w: GpuBuf<u8>,
    wt_fp4: GpuBuf<u8>,
    sf_wt: GpuBuf<u8>,
}
impl Nvfp4ExpertCache {
    fn bytes(&self) -> usize {
        self.w_fp4.bytes() + self.sf_w.bytes() + self.wt_fp4.bytes() + self.sf_wt.bytes()
    }
}

enum ExpertWeights {
    Bf16(GpuBuf<Bf16>), // 2.0 B/p
    Fp8 {
        w: GpuBuf<u8>,
        w_t: Option<GpuBuf<u8>>,
        fp4_cache: Option<Nvfp4ExpertCache>,
        scales: GpuBuf<f32>,
    }, // 1.0001 B/p (+1.0 B/p optional FP8 W^T or +1.125 B/p optional NVFP4 W+W^T cache)
}

struct MuonExpertParam {
    weights: ExpertWeights,
    m_q: GpuBuf<i8>,     // 1.0 B/p
    m_s: GpuBuf<Bf16>,   // 0.0156 B/p
    v_state: GpuBuf<f32>, // NorMuon factored 2nd moment (~0.004 B/p)
    n_experts: usize,
    rows_per_exp: usize,
    cols_per_exp: usize,
    chunks_per_exp: usize,
}
impl MuonExpertParam {
    fn new(
        n_experts: usize, rows_per_exp: usize, cols_per_exp: usize, chunks_per_exp: usize,
        std: f32, fp8_experts: bool, fast: bool, rng: &mut Rng, tmp_amax: &GpuBuf<f32>,
    ) -> Self {
        let e_elems = rows_per_exp * cols_per_exp;
        let total = n_experts * e_elems;
        let weights = if fp8_experts {
            let w_fp8 = GpuBuf::<u8>::alloc(total);
            let scales = GpuBuf::<f32>::alloc(n_experts);
            // Init expert-by-expert (or small batch) so we NEVER allocate a full BF16 copy!
            let batch_e = (16_000_000usize / e_elems).clamp(1, n_experts);
            let tmp_bf16 = GpuBuf::<Bf16>::alloc(batch_e * e_elems);
            let mut host = vec![Bf16(0); batch_e * e_elems];
            if fast {
                for x in &mut host { *x = Bf16::from_f32(rng.normal(std)); }
                unsafe {
                    tm_h2d(tmp_bf16.ptr as *mut c_void, host.as_ptr() as *const c_void, host.len() * 2);
                }
            }
            let mut e0 = 0;
            while e0 < n_experts {
                let ne = (n_experts - e0).min(batch_e);
                let slice_elems = ne * e_elems;
                if !fast {
                    for x in &mut host[..slice_elems] { *x = Bf16::from_f32(rng.normal(std)); }
                    unsafe {
                        tm_h2d(tmp_bf16.ptr as *mut c_void, host.as_ptr() as *const c_void, slice_elems * 2);
                    }
                }
                unsafe {
                    tm_init_fp8_experts_from_bf16(
                        tmp_bf16.ptr,
                        w_fp8.ptr.add(e0 * e_elems),
                        scales.ptr.add(e0),
                        tmp_amax.ptr,
                        ne as i32,
                        e_elems as i64,
                    );
                    tm_sync();
                }
                e0 += ne;
            }
            ExpertWeights::Fp8 { w: w_fp8, w_t: None, fp4_cache: None, scales }
        } else {
            let w = GpuBuf::<Bf16>::alloc(total);
            rng.fill_bf16_normal(&w, std, fast);
            ExpertWeights::Bf16(w)
        };
        let n_blk = (total + 127) / 128;
        let m_full = rows_per_exp / chunks_per_exp;
        let v_len = n_experts * chunks_per_exp * m_full.max(cols_per_exp);
        Self {
            weights,
            m_q: GpuBuf::alloc_zero(total),
            m_s: GpuBuf::alloc_zero(n_blk),
            v_state: GpuBuf::alloc_zero(v_len),
            n_experts,
            rows_per_exp,
            cols_per_exp,
            chunks_per_exp,
        }
    }
    fn enable_wt_cache(&mut self) {
        let total = self.numel();
        let (e, r, c) = (self.n_experts as i32, self.rows_per_exp as i32, self.cols_per_exp as i32);
        if let ExpertWeights::Fp8 { w, w_t, .. } = &mut self.weights {
            if w_t.is_none() {
                let buf = GpuBuf::<u8>::alloc(total);
                unsafe { tm_transpose_fp8_experts(w.ptr, buf.ptr, e, r, c); }
                *w_t = Some(buf);
            }
        }
    }
    fn enable_fp4_cache(&mut self) {
        let (e, r, c) = (self.n_experts, self.rows_per_exp, self.cols_per_exp);
        if let ExpertWeights::Fp8 { w, fp4_cache, .. } = &mut self.weights {
            if fp4_cache.is_none() {
                let w_bytes = e * ((r * c) / 2);
                let sfw_bytes = e * unsafe { tm_nvfp4_sf_bytes(r as i32, c as i32) };
                let sfwt_bytes = e * unsafe { tm_nvfp4_sf_bytes(c as i32, r as i32) };
                let cache = Nvfp4ExpertCache {
                    w_fp4: GpuBuf::<u8>::alloc(w_bytes),
                    sf_w: GpuBuf::<u8>::alloc(sfw_bytes),
                    wt_fp4: GpuBuf::<u8>::alloc(w_bytes),
                    sf_wt: GpuBuf::<u8>::alloc(sfwt_bytes),
                };
                unsafe {
                    tm_quant_fp8_to_nvfp4_experts(
                        w.ptr, cache.w_fp4.ptr, cache.sf_w.ptr, cache.wt_fp4.ptr, cache.sf_wt.ptr,
                        e as i32, r as i32, c as i32,
                    );
                }
                *fp4_cache = Some(cache);
            }
        }
    }
    fn fp4_cache_bytes(&self) -> usize {
        let (e, r, c) = (self.n_experts, self.rows_per_exp, self.cols_per_exp);
        let w_bytes = e * ((r * c) / 2);
        let sfw_bytes = e * unsafe { tm_nvfp4_sf_bytes(r as i32, c as i32) };
        let sfwt_bytes = e * unsafe { tm_nvfp4_sf_bytes(c as i32, r as i32) };
        2 * w_bytes + sfw_bytes + sfwt_bytes
    }
    fn refresh_wt_cache(&self) {
        if let ExpertWeights::Fp8 { w, w_t, fp4_cache, .. } = &self.weights {
            if let Some(wt) = w_t {
                unsafe {
                    tm_transpose_fp8_experts(
                        w.ptr, wt.ptr, self.n_experts as i32, self.rows_per_exp as i32, self.cols_per_exp as i32,
                    );
                }
            }
            if let Some(fc) = fp4_cache {
                unsafe {
                    tm_quant_fp8_to_nvfp4_experts(
                        w.ptr, fc.w_fp4.ptr, fc.sf_w.ptr, fc.wt_fp4.ptr, fc.sf_wt.ptr,
                        self.n_experts as i32, self.rows_per_exp as i32, self.cols_per_exp as i32,
                    );
                }
            }
        }
    }
    fn numel(&self) -> usize { self.n_experts * self.rows_per_exp * self.cols_per_exp }
    fn state_bytes(&self) -> usize {
        let wb = match &self.weights {
            ExpertWeights::Bf16(b) => b.bytes(),
            ExpertWeights::Fp8 { w, w_t, fp4_cache, scales } => {
                w.bytes()
                    + w_t.as_ref().map(|b| b.bytes()).unwrap_or(0)
                    + fp4_cache.as_ref().map(|c| c.bytes()).unwrap_or(0)
                    + scales.bytes()
            }
        };
        wb + self.m_q.bytes() + self.m_s.bytes() + self.v_state.bytes()
    }
}

pub(crate) struct AdamParam {
    pub(crate) w: GpuBuf<Bf16>,
    pub(crate) g: GpuBuf<f32>,  // f32 grad accum (only for small embed/head/router/1D params)
    pub(crate) m: GpuBuf<Bf16>,
    pub(crate) v: GpuBuf<Bf16>,
    pub(crate) wd: f32,
}
impl AdamParam {
    pub(crate) fn new_normal(len: usize, std: f32, wd: f32, rng: &mut Rng) -> Self {
        let w = GpuBuf::<Bf16>::alloc(len);
        rng.fill_bf16_normal(&w, std, false);
        Self { w, g: GpuBuf::alloc_zero(len), m: GpuBuf::alloc_zero(len), v: GpuBuf::alloc_zero(len), wd }
    }
    pub(crate) fn new_const(len: usize, val: f32, wd: f32) -> Self {
        let w = GpuBuf::<Bf16>::alloc(len);
        let host = vec![Bf16::from_f32(val); len];
        w.copy_from_host(&host);
        Self { w, g: GpuBuf::alloc_zero(len), m: GpuBuf::alloc_zero(len), v: GpuBuf::alloc_zero(len), wd }
    }
    pub(crate) fn new_uniform(len: usize, lo: f32, hi: f32, wd: f32, rng: &mut Rng) -> Self {
        let w = GpuBuf::<Bf16>::alloc(len);
        rng.fill_bf16_uniform(&w, lo, hi, false);
        Self { w, g: GpuBuf::alloc_zero(len), m: GpuBuf::alloc_zero(len), v: GpuBuf::alloc_zero(len), wd }
    }
    pub(crate) fn state_bytes(&self) -> usize { self.w.bytes() + self.g.bytes() + self.m.bytes() + self.v.bytes() }
    pub(crate) fn numel(&self) -> usize { self.w.len }
}

// ============================================================================
// Model Config & Architecture (Loaded from --config <FILE>)
// ============================================================================
#[derive(Clone, Debug)]
struct Config {
    name: String,
    vocab: usize,
    d: usize,
    l: usize,
    h: usize,
    hd: usize,
    d_ff: usize,        // dense FFN width (when n_experts == 0)
    d_shared: usize,    // MoE shared expert width
    d_exp: usize,       // MoE routed expert width
    n_experts: usize,   // 0 = dense
    top_k: usize,
    seq_len: usize,
    mb: usize,
    grad_accum: usize,
    tied_embed: bool,
    qk_norm: bool,
    v_resid: bool,
    fp8_gemm: bool,
    fp8_experts: bool,
    nvfp4_experts: bool,
    grad_ckpt: bool,
    ckpt_layers: Option<usize>, // None -> uses grad_ckpt (L or 0); Some(K) -> selective ckpt 0..K!
    cache_fp8_wt: bool,
    cache_fp4_wt: bool,
    auto_vram: bool,
    turbo_aol: bool,
    dion_div: usize,
    profile_detail: bool,
    lr: f32,
    min_lr: f32,
    embed_lr: Option<f32>,
    head_lr: Option<f32>,
    muon_lr: f32,
    muon_wd: f32,
    muon_beta: f32,
    normuon_beta2: f32,
    use_wsd: bool,
    final_lr_frac: f32,
    no_grad_clip: bool,
    sota_arch: bool,    // 0 B/p SOTA arch: zero-init proj, post-embed norm, smear_gate, resid/x0/backout lambdas, softcap=15
    use_ogate: bool,    // Per-head input-dependent attention output gate (NeurIPS 2025 "Gated Attention", 0 extra act VRAM!)
    use_unet: bool,     // U-Net encoder->decoder skip connections (0 B/p static, active when ckpt_n == 0)
    relu2: bool,        // ReLU^2 MLP (2 GEMMs, 0 per-layer z_ff buffer -> lower peak VRAM & faster!)
    softcap: f32,
    use_lm_bias: bool,
    init_gamma: Option<f32>, // arXiv:2606.17945 gamma-init: std = d_in^(-gamma) (e.g. gamma=1.0)
    load_init: Option<String>, // CIDI: optional binary weight override file ("TSKI" v1)
    dump_init: Option<String>, // CIDI: dump exact seed-matched baseline weights ("TSKI" v1) and exit
    momentum_sr: bool,
    bias_gamma: f32,
    warmup: usize,
    steps: usize,
    seed: u64,
    // Qwen4 / DeepSeek-style Engram conditional memory (configurable DRAM or VRAM!)
    engram: bool,
    engram_device: EngramDevice,
    engram_params: usize,
    engram_layers: Vec<usize>,
    engram_heads: usize,  // heads per n-gram order (2-gram + 3-gram -> 2*engram_heads total)
    engram_dhead: usize,  // embedding dim per head
    engram_lr: Option<f32>,
    // Frontier Architecture Extensions (all optional in .conf, default = off / standard)
    kv_sconv: usize,         // 0 = off; e.g. 4 = causal depthwise short-conv on K and V (Inkling-2 / Qwen3.5)
    kv_heads: usize,         // 0 = MHA (= heads); > 0 = GQA KV heads (must divide heads)
    swa_window: usize,       // 0 = full causal everywhere; > 0 = sliding window size on local layers
    swa_global_every: usize, // every N-th layer (+ last layer) uses full global attention (default 4 -> 3:1 SWA)
    attn_res_block: usize,   // 0 = off; > 0 = Block Attention Residuals block size B (Kimi / Inkling-2)
    loop_start: usize,       // Looped Transformer Core start layer (inclusive, >= 1 when loop_passes > 1)
    loop_end: usize,         // Looped Transformer Core end layer (exclusive, <= l)
    loop_passes: usize,      // 1 = standard (no loop); 2..=4 = repeat [loop_start..loop_end) K times (0 B/p depth!)
    mtp_depth: usize,        // 0 = off; 1 = Multi-Token Prediction (DeepSeek-V3 / Qwen4 t+2 auxiliary head)
    mtp_weight: f32,         // MTP auxiliary loss weight (default 0.3)
}

impl Config {
    #[inline] fn h_kv(&self) -> usize { if self.kv_heads == 0 { self.h } else { self.kv_heads } }
    #[inline] fn kv_d(&self) -> usize { self.h_kv() * self.hd }
    #[inline] fn qkv_d(&self) -> usize { self.d + 2 * self.kv_d() }
    #[inline] fn qkv_chunks(&self) -> usize { if self.h_kv() == self.h { 3 } else { 1 } }
    fn exec_layers(&self) -> Vec<usize> {
        if self.loop_passes <= 1 {
            return (0..self.l).collect();
        }
        let mut out = Vec::with_capacity(self.l + (self.loop_passes - 1) * (self.loop_end - self.loop_start));
        for i in 0..self.loop_start { out.push(i); }
        for _ in 0..self.loop_passes {
            for i in self.loop_start..self.loop_end { out.push(i); }
        }
        for i in self.loop_end..self.l { out.push(i); }
        out
    }
    #[inline] fn n_exec(&self) -> usize {
        if self.loop_passes <= 1 { self.l } else { self.l + (self.loop_passes - 1) * (self.loop_end - self.loop_start) }
    }
    #[inline] fn layer_window(&self, exec_idx: usize) -> i32 {
        if self.swa_window == 0 { return 0; }
        let ge = self.swa_global_every.max(1);
        let n_exec = self.n_exec();
        if (exec_idx + 1) % ge == 0 || exec_idx + 1 == n_exec { 0 } else { self.swa_window as i32 }
    }

    fn default_base() -> Self {
        Self {
            name: "custom".into(),
            vocab: 32768, d: 768, l: 12, h: 12, hd: 64,
            d_ff: 2048, d_shared: 0, d_exp: 0, n_experts: 0, top_k: 0,
            seq_len: 512, mb: 16, grad_accum: 4,
            tied_embed: false, qk_norm: true, v_resid: true,
            fp8_gemm: false, fp8_experts: false, nvfp4_experts: false, grad_ckpt: false, ckpt_layers: None,
            cache_fp8_wt: false, cache_fp4_wt: false, auto_vram: false, turbo_aol: false, dion_div: 1, profile_detail: false,
            lr: 6e-4, min_lr: 6e-5, embed_lr: None, head_lr: None, muon_lr: 4.8e-3, muon_wd: 0.1,
            muon_beta: 0.90, normuon_beta2: 0.90, use_wsd: false, final_lr_frac: 0.05, no_grad_clip: false,
            sota_arch: false, use_ogate: false, use_unet: false, relu2: false, softcap: 0.0, use_lm_bias: true,
            init_gamma: None, load_init: None, dump_init: None,
            momentum_sr: false, bias_gamma: 0.002, warmup: 300, steps: 1221, seed: 12345,
            engram: false, engram_device: EngramDevice::Dram, engram_params: 256_000_000,
            engram_layers: vec![2], engram_heads: 4, engram_dhead: 64, engram_lr: None,
            kv_sconv: 0, kv_heads: 0, swa_window: 0, swa_global_every: 4, attn_res_block: 0,
            loop_start: 0, loop_end: 0, loop_passes: 1,
            mtp_depth: 0, mtp_weight: 0.3,
        }
    }

    fn apply_sota_defaults(&mut self, keep_d_ff: bool) {
        // SOTA v4 (0 B/p extra static VRAM): Polar Express (Gram NS5) + MuonEq + Muon+ + NorMuon + Cautious WD + WSD
        // + 0 B/p Arch: zero-init proj, post-embed norm, smear_gate, per-head v_gate + attn o_gate, U-Net skips,
        //   resid/x0/backout lambdas, BF16 lm_head, FP8 E5M2 paired bwd, RoPE 100K, 1.44x QK-Norm scale, softcap=15, ReLU^2, gamma=0.75
        self.warmup = 40;
        self.use_wsd = true;
        self.final_lr_frac = 0.05;
        self.no_grad_clip = true;
        self.embed_lr = Some(0.075);
        self.head_lr = Some(0.002);
        self.muon_lr *= 0.50;
        self.muon_wd = 0.07;
        self.sota_arch = true;
        self.use_ogate = true;
        self.use_unet = true;
        self.softcap = 15.0;
        self.use_lm_bias = false;
        self.init_gamma = Some(0.75);
        if self.n_experts == 0 {
            self.relu2 = true;
            if !keep_d_ff {
                self.d_ff = 4 * self.d;
            }
        } else {
            self.bias_gamma = 0.01;
        }
    }

    fn from_file(path: &str) -> (Self, bool) {
        let content = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("Failed to read --config '{path}': {e}"));
        let mut cfg = Self::default_base();
        if let Some(stem) = Path::new(path).file_stem().and_then(|s| s.to_str()) {
            cfg.name = stem.to_string();
        }
        let mut has_d = false;
        let mut has_heads = false;
        let mut has_hd = false;
        let mut has_d_ff = false;
        let mut has_min_lr = false;
        let mut sota_in_cfg = false;
        // Track explicit overrides that should survive sota_in_cfg
        let mut ov_warmup: Option<usize> = None;
        let mut ov_muon_wd: Option<f32> = None;
        let mut ov_final_lr_frac: Option<f32> = None;
        let mut ov_embed_lr: Option<f32> = None;
        let mut ov_head_lr: Option<f32> = None;
        let mut ov_bias_gamma: Option<f32> = None;
        let mut ov_relu2: Option<bool> = None;
        let mut ov_use_ogate: Option<bool> = None;
        let mut ov_use_unet: Option<bool> = None;
        let mut ov_use_lm_bias: Option<bool> = None;
        let mut ov_softcap: Option<f32> = None;
        let mut ov_init_gamma: Option<f32> = None;

        for (lineno, raw_line) in content.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with('[') { continue; }
            let (k_raw, v_raw) = line.split_once('=').or_else(|| line.split_once(':'))
                .unwrap_or_else(|| panic!("Invalid line {} in '{path}': '{raw_line}' (expected key = value)", lineno + 1));
            let key = k_raw.trim().to_lowercase().replace('-', "_");
            let val = v_raw.trim().trim_matches('"').trim_matches('\'');
            let p_usize = || val.parse::<usize>().unwrap_or_else(|_| panic!("Invalid integer for '{key}' at line {} in '{path}': '{val}'", lineno + 1));
            let p_f32 = || val.parse::<f32>().unwrap_or_else(|_| panic!("Invalid float for '{key}' at line {} in '{path}': '{val}'", lineno + 1));
            match key.as_str() {
                "name" => cfg.name = val.to_string(),
                "vocab" | "vocab_size" => cfg.vocab = p_usize(),
                "d" | "d_model" | "hidden" => { cfg.d = p_usize(); has_d = true; }
                "l" | "layers" | "n_layers" => cfg.l = p_usize(),
                "h" | "heads" | "n_heads" => { cfg.h = p_usize(); has_heads = true; }
                "hd" | "head_dim" => { cfg.hd = p_usize(); has_hd = true; }
                "d_ff" => { cfg.d_ff = p_usize(); has_d_ff = true; }
                "n_experts" => cfg.n_experts = p_usize(),
                "top_k" => cfg.top_k = p_usize(),
                "d_exp" => cfg.d_exp = p_usize(),
                "d_shared" => cfg.d_shared = p_usize(),
                "seq_len" | "context" | "ctx" => cfg.seq_len = p_usize(),
                "mb" => cfg.mb = p_usize(),
                "grad_accum" => cfg.grad_accum = p_usize(),
                "tied_embed" => cfg.tied_embed = parse_bool_val(val),
                "qk_norm" => cfg.qk_norm = parse_bool_val(val),
                "v_resid" => cfg.v_resid = parse_bool_val(val),
                "fp8_gemm" => cfg.fp8_gemm = parse_bool_val(val),
                "fp8_experts" => cfg.fp8_experts = parse_bool_val(val),
                "nvfp4_experts" => {
                    cfg.nvfp4_experts = parse_bool_val(val);
                    if cfg.nvfp4_experts { cfg.fp8_experts = true; }
                }
                "grad_ckpt" => cfg.grad_ckpt = parse_bool_val(val),
                "ckpt_layers" => { let k = p_usize(); cfg.ckpt_layers = Some(k); cfg.grad_ckpt = k > 0; }
                "cache_fp8_wt" => cfg.cache_fp8_wt = parse_bool_val(val),
                "cache_fp4_wt" => cfg.cache_fp4_wt = parse_bool_val(val),
                "auto_vram" => cfg.auto_vram = parse_bool_val(val),
                "turbo_aol" => cfg.turbo_aol = parse_bool_val(val),
                "dion_div" => cfg.dion_div = p_usize(),
                "lr" => { cfg.lr = p_f32(); if !has_min_lr { cfg.min_lr = cfg.lr * 0.1; } }
                "min_lr" => { cfg.min_lr = p_f32(); has_min_lr = true; }
                "muon_lr" => cfg.muon_lr = p_f32(),
                "muon_wd" => { let v = p_f32(); cfg.muon_wd = v; ov_muon_wd = Some(v); }
                "muon_beta" => cfg.muon_beta = p_f32(),
                "normuon_beta2" => cfg.normuon_beta2 = p_f32(),
                "embed_lr" => { let v = p_f32(); cfg.embed_lr = Some(v); ov_embed_lr = Some(v); }
                "head_lr" => { let v = p_f32(); cfg.head_lr = Some(v); ov_head_lr = Some(v); }
                "warmup" => { let v = p_usize(); cfg.warmup = v; ov_warmup = Some(v); }
                "steps" => cfg.steps = p_usize(),
                "seed" => cfg.seed = val.parse::<u64>().unwrap_or_else(|_| panic!("Invalid u64 for 'seed' in '{path}'")),
                "sota" => sota_in_cfg = parse_bool_val(val),
                "wsd" | "use_wsd" => cfg.use_wsd = parse_bool_val(val),
                "final_lr_frac" => { let v = p_f32(); cfg.final_lr_frac = v; ov_final_lr_frac = Some(v); }
                "no_grad_clip" => cfg.no_grad_clip = parse_bool_val(val),
                "sota_arch" => cfg.sota_arch = parse_bool_val(val),
                "use_ogate" => { let v = parse_bool_val(val); cfg.use_ogate = v; ov_use_ogate = Some(v); }
                "use_unet" => { let v = parse_bool_val(val); cfg.use_unet = v; ov_use_unet = Some(v); }
                "relu2" => { let v = parse_bool_val(val); cfg.relu2 = v; ov_relu2 = Some(v); }
                "softcap" => { let v = p_f32(); cfg.softcap = v; ov_softcap = Some(v); }
                "use_lm_bias" => { let v = parse_bool_val(val); cfg.use_lm_bias = v; ov_use_lm_bias = Some(v); }
                "init_gamma" => { let v = p_f32(); cfg.init_gamma = Some(v); ov_init_gamma = Some(v); }
                "bias_gamma" => { let v = p_f32(); cfg.bias_gamma = v; ov_bias_gamma = Some(v); }
                "engram" => cfg.engram = parse_bool_val(val),
                "engram_device" => {
                    cfg.engram = true;
                    cfg.engram_device = match val.to_lowercase().as_str() {
                        "dram" | "cpu" | "ram" => EngramDevice::Dram,
                        "vram" | "gpu" | "cuda" => EngramDevice::Vram,
                        other => panic!("Unknown engram_device '{other}' in '{path}'. Use: dram | vram"),
                    };
                }
                "engram_params" => { cfg.engram = true; cfg.engram_params = parse_param_count(val); }
                "engram_layers" => {
                    cfg.engram = true;
                    cfg.engram_layers = val.split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect();
                }
                "engram_heads" => { cfg.engram = true; cfg.engram_heads = p_usize(); }
                "engram_dhead" => { cfg.engram = true; cfg.engram_dhead = p_usize(); }
                "engram_lr" => { cfg.engram = true; cfg.engram_lr = Some(p_f32()); }
                "kv_sconv" => cfg.kv_sconv = p_usize(),
                "kv_heads" | "n_kv_heads" => cfg.kv_heads = p_usize(),
                "swa_window" | "sliding_window" => cfg.swa_window = p_usize(),
                "swa_global_every" => cfg.swa_global_every = p_usize(),
                "attn_res_block" | "attn_res" => cfg.attn_res_block = p_usize(),
                "loop_start" => cfg.loop_start = p_usize(),
                "loop_end" => cfg.loop_end = p_usize(),
                "loop_passes" => cfg.loop_passes = p_usize(),
                "mtp_depth" | "mtp" => cfg.mtp_depth = p_usize(),
                "mtp_weight" => cfg.mtp_weight = p_f32(),
                other => panic!("Unknown key '{other}' at line {} in '{path}'", lineno + 1),
            }
        }

        // Derive heads / head-dim when only a subset is specified
        match (has_heads, has_hd) {
            (true, true) => {}
            (true, false) => {
                assert!(cfg.h > 0 && cfg.d % cfg.h == 0, "d ({}) must be divisible by heads ({}) in '{path}'", cfg.d, cfg.h);
                cfg.hd = cfg.d / cfg.h;
            }
            (false, true) => {
                assert!(cfg.hd > 0 && cfg.d % cfg.hd == 0, "d ({}) must be divisible by hd ({}) in '{path}'", cfg.d, cfg.hd);
                cfg.h = cfg.d / cfg.hd;
            }
            (false, false) if has_d => {
                if cfg.d % 128 == 0 { cfg.hd = 128; cfg.h = cfg.d / 128; }
                else if cfg.d % 64 == 0 { cfg.hd = 64; cfg.h = cfg.d / 64; }
                else { panic!("d ({}) not divisible by 64 or 128 in '{path}'; specify heads or hd", cfg.d); }
            }
            (false, false) => {}
        }

        if cfg.n_experts > 0 {
            cfg.d_ff = 0;
            if cfg.top_k == 0 { cfg.top_k = 2.min(cfg.n_experts); }
            if cfg.d_shared == 0 { cfg.d_shared = 512.min(cfg.d); }
            if cfg.d_exp == 0 { cfg.d_exp = cfg.d; }
        } else {
            cfg.top_k = 0;
            cfg.d_exp = 0;
            cfg.d_shared = 0;
            if !has_d_ff && has_d {
                cfg.d_ff = ((8 * cfg.d / 3 + 127) / 128) * 128;
            }
        }

        if sota_in_cfg {
            cfg.apply_sota_defaults(has_d_ff);
            if let Some(v) = ov_warmup { cfg.warmup = v; }
            if let Some(v) = ov_muon_wd { cfg.muon_wd = v; }
            if let Some(v) = ov_final_lr_frac { cfg.final_lr_frac = v; }
            if let Some(v) = ov_embed_lr { cfg.embed_lr = Some(v); }
            if let Some(v) = ov_head_lr { cfg.head_lr = Some(v); }
            if let Some(v) = ov_bias_gamma { cfg.bias_gamma = v; }
            if let Some(v) = ov_relu2 { cfg.relu2 = v; }
            if let Some(v) = ov_use_ogate { cfg.use_ogate = v; }
            if let Some(v) = ov_use_unet { cfg.use_unet = v; }
            if let Some(v) = ov_use_lm_bias { cfg.use_lm_bias = v; }
            if let Some(v) = ov_softcap { cfg.softcap = v; }
            if let Some(v) = ov_init_gamma { cfg.init_gamma = Some(v); }
        }
        (cfg, sota_in_cfg)
    }

    fn validate(&self) {
        assert!(self.l > 0, "layers must be > 0");
        assert!(self.d > 0 && self.d % 16 == 0, "d ({}) must be a positive multiple of 16", self.d);
        assert!(self.h > 0 && self.hd > 0 && self.h * self.hd == self.d,
            "Invalid attention shape: heads ({}) * hd ({}) != d ({})", self.h, self.hd, self.d);
        assert!(self.hd == 64 || self.hd == 128,
            "hd ({}) must be 64 or 128 (required by fused RoPE/QK-Norm and FlashAttention-2 MMA kernels)", self.hd);
        assert!(self.vocab > 0, "vocab must be > 0");
        assert!(self.seq_len > 0, "seq_len must be > 0");
        if self.n_experts == 0 {
            assert!(self.d_ff > 0 && self.d_ff % 16 == 0, "d_ff ({}) must be a positive multiple of 16", self.d_ff);
        } else {
            assert!(self.n_experts <= 128, "n_experts ({}) exceeds CUDA router limit (128)", self.n_experts);
            assert!(self.top_k > 0 && self.top_k <= 8 && self.top_k <= self.n_experts,
                "top_k ({}) must be in 1..=min(8, n_experts={})", self.top_k, self.n_experts);
            assert!(self.d_exp > 0 && self.d_exp % 16 == 0, "d_exp ({}) must be a positive multiple of 16", self.d_exp);
            assert!(self.d_shared > 0 && self.d_shared % 16 == 0, "d_shared ({}) must be a positive multiple of 16", self.d_shared);
        }
        if self.engram {
            for &el in &self.engram_layers {
                assert!(el < self.l, "engram_layers contains layer {el} >= layers ({})", self.l);
            }
        }
        assert!(self.kv_sconv <= 8, "kv_sconv ({}) must be in 0..=8", self.kv_sconv);
        let h_kv = self.h_kv();
        assert!(h_kv > 0 && h_kv <= self.h && self.h % h_kv == 0,
            "kv_heads ({}) must divide heads ({})", h_kv, self.h);
        if self.swa_window > 0 {
            assert!(self.swa_global_every > 0, "swa_global_every must be > 0 when swa_window > 0");
        }
        if self.loop_passes > 1 {
            assert!(self.loop_passes <= 4, "loop_passes ({}) must be in 1..=4", self.loop_passes);
            assert!(self.loop_start >= 1 && self.loop_start < self.loop_end && self.loop_end <= self.l,
                "Invalid loop range [{}..{}) for layers={} (require 1 <= loop_start < loop_end <= layers)",
                self.loop_start, self.loop_end, self.l);
            if self.engram {
                for &el in &self.engram_layers {
                    assert!(el < self.loop_start || el >= self.loop_end,
                        "engram layer L{el} cannot sit inside looped core [{}..{})", self.loop_start, self.loop_end);
                }
            }
        }
        if self.attn_res_block > 0 {
            let max_cands = (self.n_exec() / self.attn_res_block) + 2;
            assert!(max_cands <= 16, "attn_res_block ({}) yields {} candidates > max 16 (increase attn_res_block)", self.attn_res_block, max_cands);
        }
        assert!(self.mtp_depth <= 1, "mtp_depth ({}) must be 0 or 1", self.mtp_depth);
        assert!(self.mtp_weight >= 0.0, "mtp_weight ({}) must be >= 0", self.mtp_weight);
    }
}

struct LayerParams {
    n1: AdamParam,
    wqkv: MuonParam,
    wo: MuonParam,
    k_sconv: Option<AdamParam>, // Causal depthwise conv1d [ksz, kv_d] on K (identity init)
    v_sconv: Option<AdamParam>, // Causal depthwise conv1d [ksz, kv_d] on V (identity init)
    v_lam: Option<AdamParam>,
    v_gate: Option<AdamParam>, // Per-head input-dependent gate [H * 33] (32 weights + 1 bias/head)
    o_gate: Option<AdamParam>, // Per-head input-dependent attn output gate [H * 33]
    resid_lam: Option<AdamParam>,
    x0_lam: Option<AdamParam>,
    skip_lam: Option<AdamParam>, // U-Net encoder->decoder skip scalar [1]
    attn_res_q: Option<AdamParam>, // Block Attention Residuals depth query [d] (Kimi / Inkling-2)
    n2: AdamParam,
    // Dense FFN (when n_experts == 0)
    w13: Option<MuonParam>,
    w2: Option<MuonParam>,
    // MoE FFN (when n_experts > 0)
    sh_w13: Option<MuonParam>,
    sh_w2: Option<MuonParam>,
    router: Option<AdamParam>,
    expert_bias: Option<GpuBuf<f32>>,
    step_counts: Option<GpuBuf<f32>>,
    exp_up: Option<MuonExpertParam>,
    exp_down: Option<MuonExpertParam>,
}

struct LayerActs {
    x_in: GpuBuf<Bf16>,
    ar_prev: Option<GpuBuf<Bf16>>, // Pre-AttnRes input when attn_res_block > 0
    ar_w: Option<GpuBuf<f32>>,     // [n_tok * 16] AttnRes softmax weights
    ar_inv: Option<GpuBuf<f32>>,   // [n_tok * 16] AttnRes candidate RMS inv
    h_n1: GpuBuf<Bf16>,
    n1_inv: GpuBuf<f32>,
    qkv: GpuBuf<Bf16>,
    kv_raw: Option<GpuBuf<Bf16>>, // Pre-sconv [n_tok, 2*kv_d] when kv_sconv > 0
    q: GpuBuf<Bf16>,
    k: GpuBuf<Bf16>,
    v: GpuBuf<Bf16>,
    q_inv: GpuBuf<f32>,
    k_inv: GpuBuf<f32>,
    attn_o: GpuBuf<Bf16>,
    lse: GpuBuf<f32>,
    x_mid: GpuBuf<Bf16>,
    h_n2: GpuBuf<Bf16>,
    n2_inv: GpuBuf<f32>,
    // Dense or Shared FFN acts
    gu: GpuBuf<Bf16>,
    z_ff: GpuBuf<Bf16>,
    // MoE routing acts (empty if dense)
    router_logits: Option<GpuBuf<f32>>,
    topk_idx: Option<GpuBuf<i32>>,
    topk_gates: Option<GpuBuf<f32>>,
    raw_scores: Option<GpuBuf<f32>>,
    meta_2e: Option<GpuBuf<i32>>,     // [0..E] counts, [E..2E] padded end offsets (1 single D2H!)
    cursors: Option<GpuBuf<i32>>,
    sorted_toks: Option<GpuBuf<i32>>,
    sorted_slot: Option<GpuBuf<i32>>,
    sorted_gates: Option<GpuBuf<f32>>,
    tok_to_pos: Option<GpuBuf<i32>>,  // [n_tok * K] -> row in padded expert buffer (zero-atomic scatter!)
    z_in_exp: Option<GpuBuf<Bf16>>,   // BF16 path (or None when fp8_experts)
    z_in_fp8: Option<GpuBuf<u8>>,     // Tensor-wide FP8 z_in (reused in fwd up + bwd dW_up!)
    z_in_s3: Option<GpuBuf<f32>>,
    gu_exp: Option<GpuBuf<Bf16>>,
    h_exp: Option<GpuBuf<Bf16>>,      // BF16 path (or None when fp8_experts)
    h_fp8: Option<GpuBuf<u8>>,        // Tensor-wide FP8 h_exp (reused in fwd down + bwd dW_down!)
    h_s3: Option<GpuBuf<f32>>,
    y_exp: Option<GpuBuf<Bf16>>,
    meta_host: Vec<i32>,
    n_pad_cap: usize,
    n_pad_cur: usize,
}

impl LayerActs {
    fn new(cfg: &Config) -> Self {
        let n_tok = cfg.mb * cfg.seq_len;
        let bht = cfg.mb * cfg.h * cfg.seq_len;
        let bht_kv = cfg.mb * cfg.h_kv() * cfg.seq_len;
        let kv_d = cfg.kv_d();
        let qkv_d = cfg.qkv_d();
        let d_ff_act = if cfg.n_experts > 0 { cfg.d_shared } else { cfg.d_ff };
        let is_moe = cfg.n_experts > 0;
        let n_assign = n_tok * cfg.top_k;
        let exp_align = if cfg.fp8_experts || cfg.nvfp4_experts { 16 } else { 1 };
        let n_pad_cap = if is_moe && exp_align > 1 { n_assign + exp_align * cfg.n_experts } else { n_assign };
        let use_fp8_act = is_moe && cfg.fp8_experts && !cfg.nvfp4_experts;
        let use_bf16_act = is_moe && !cfg.fp8_experts && !cfg.nvfp4_experts;
        let exp_up_mult = if cfg.relu2 { 1 } else { 2 };
        let use_relu2_dense = !is_moe && cfg.relu2;
        Self {
            x_in: GpuBuf::alloc(n_tok * cfg.d),
            ar_prev: (cfg.attn_res_block > 0).then(|| GpuBuf::alloc(n_tok * cfg.d)),
            ar_w: (cfg.attn_res_block > 0).then(|| GpuBuf::alloc(n_tok * 16)),
            ar_inv: (cfg.attn_res_block > 0).then(|| GpuBuf::alloc(n_tok * 16)),
            h_n1: GpuBuf::alloc(n_tok * cfg.d),
            n1_inv: GpuBuf::alloc(n_tok),
            qkv: GpuBuf::alloc(n_tok * qkv_d),
            kv_raw: (cfg.kv_sconv > 0).then(|| GpuBuf::alloc(n_tok * 2 * kv_d)),
            q: GpuBuf::alloc(n_tok * cfg.d),
            k: GpuBuf::alloc(n_tok * kv_d),
            v: GpuBuf::alloc(n_tok * kv_d),
            q_inv: GpuBuf::alloc(bht),
            k_inv: GpuBuf::alloc(bht_kv),
            attn_o: GpuBuf::alloc(n_tok * cfg.d),
            lse: GpuBuf::alloc(bht),
            x_mid: GpuBuf::alloc(n_tok * cfg.d),
            h_n2: GpuBuf::alloc(n_tok * cfg.d),
            n2_inv: GpuBuf::alloc(n_tok),
            gu: GpuBuf::alloc(n_tok * (if use_relu2_dense { d_ff_act } else { 2 * d_ff_act })),
            z_ff: GpuBuf::alloc(if use_relu2_dense { 1 } else { n_tok * d_ff_act }),
            router_logits: is_moe.then(|| GpuBuf::alloc(n_tok * cfg.n_experts)),
            topk_idx: is_moe.then(|| GpuBuf::alloc(n_assign)),
            topk_gates: is_moe.then(|| GpuBuf::alloc(n_assign)),
            raw_scores: is_moe.then(|| GpuBuf::alloc(n_assign)),
            meta_2e: is_moe.then(|| GpuBuf::alloc(2 * cfg.n_experts)),
            cursors: is_moe.then(|| GpuBuf::alloc(cfg.n_experts)),
            sorted_toks: is_moe.then(|| GpuBuf::alloc(n_pad_cap)),
            sorted_slot: is_moe.then(|| GpuBuf::alloc(n_pad_cap)),
            sorted_gates: is_moe.then(|| GpuBuf::alloc(n_pad_cap)),
            tok_to_pos: is_moe.then(|| GpuBuf::alloc(n_assign)),
            z_in_exp: use_bf16_act.then(|| GpuBuf::alloc(n_pad_cap * cfg.d)),
            z_in_fp8: use_fp8_act.then(|| GpuBuf::alloc(n_pad_cap * cfg.d)),
            z_in_s3: use_fp8_act.then(|| GpuBuf::alloc(4)),
            gu_exp: is_moe.then(|| GpuBuf::alloc(n_pad_cap * exp_up_mult * cfg.d_exp)),
            h_exp: use_bf16_act.then(|| GpuBuf::alloc(n_pad_cap * cfg.d_exp)),
            h_fp8: use_fp8_act.then(|| GpuBuf::alloc(n_pad_cap * cfg.d_exp)),
            h_s3: use_fp8_act.then(|| GpuBuf::alloc(4)),
            y_exp: is_moe.then(|| GpuBuf::alloc(n_pad_cap * cfg.d)),
            meta_host: vec![0; 2 * cfg.n_experts],
            n_pad_cap,
            n_pad_cur: n_assign,
        }
    }
    fn bytes(&self) -> usize {
        let opt_b = |o: &Option<GpuBuf<Bf16>>| o.as_ref().map(|b| b.bytes()).unwrap_or(0);
        let opt_u = |o: &Option<GpuBuf<u8>>| o.as_ref().map(|b| b.bytes()).unwrap_or(0);
        let opt_i = |o: &Option<GpuBuf<i32>>| o.as_ref().map(|b| b.bytes()).unwrap_or(0);
        let opt_f = |o: &Option<GpuBuf<f32>>| o.as_ref().map(|b| b.bytes()).unwrap_or(0);
        self.x_in.bytes() + opt_b(&self.ar_prev) + opt_f(&self.ar_w) + opt_f(&self.ar_inv)
            + self.h_n1.bytes() + self.n1_inv.bytes() + self.qkv.bytes()
            + opt_b(&self.kv_raw)
            + self.q.bytes() + self.k.bytes() + self.v.bytes() + self.q_inv.bytes()
            + self.k_inv.bytes() + self.attn_o.bytes() + self.lse.bytes() + self.x_mid.bytes()
            + self.h_n2.bytes() + self.n2_inv.bytes() + self.gu.bytes() + self.z_ff.bytes()
            + opt_f(&self.router_logits) + opt_i(&self.topk_idx) + opt_f(&self.topk_gates)
            + opt_f(&self.raw_scores) + opt_i(&self.meta_2e) + opt_i(&self.cursors)
            + opt_i(&self.sorted_toks) + opt_i(&self.sorted_slot) + opt_f(&self.sorted_gates)
            + opt_i(&self.tok_to_pos) + opt_b(&self.z_in_exp) + opt_u(&self.z_in_fp8)
            + opt_f(&self.z_in_s3) + opt_b(&self.gu_exp) + opt_b(&self.h_exp)
            + opt_u(&self.h_fp8) + opt_f(&self.h_s3) + opt_b(&self.y_exp)
    }
}

struct Workspace {
    x_cur: GpuBuf<Bf16>,
    h_final: GpuBuf<Bf16>,
    norm_f_inv: GpuBuf<f32>,
    v0: GpuBuf<Bf16>,
    dv0_acc: GpuBuf<f32>,
    dx: GpuBuf<Bf16>,
    tmp1: GpuBuf<Bf16>,
    #[allow(dead_code)]
    tmp2: GpuBuf<Bf16>,
    dq: GpuBuf<Bf16>,
    dk: GpuBuf<Bf16>,
    dv: GpuBuf<Bf16>,
    dqkv: GpuBuf<Bf16>,
    attn_d_tmp: GpuBuf<f32>,
    dgu: GpuBuf<Bf16>,
    dz_ff: GpuBuf<Bf16>,
    // Shared transient single-matrix grad buffer (reused for ALL Muon weights -> ZERO persistent G!)
    dw_scratch: GpuBuf<Bf16>,
    // MoE transient workspaces (reused across all layers -> minimal VRAM, zero atomic buffers!)
    dy_exp: Option<GpuBuf<Bf16>>,
    dh_exp: Option<GpuBuf<Bf16>>,
    dgu_exp: Option<GpuBuf<Bf16>>,
    dx_exp: Option<GpuBuf<Bf16>>,
    d_topk_gates: Option<GpuBuf<f32>>,
    d_router_logits: Option<GpuBuf<Bf16>>,
    // Tensor-wide FP8 transient staging for MoE forward & backward
    moe_bf16_stage: Option<GpuBuf<Bf16>>,
    moe_fp8_dy: Option<GpuBuf<u8>>,
    moe_s3_dy: Option<GpuBuf<f32>>,
    moe_fp8_dgu: Option<GpuBuf<u8>>,
    moe_s3_dgu: Option<GpuBuf<f32>>,
    // Chunked CE logits scratch (2048 x V)
    ce_chunk: usize,
    ce_logits: GpuBuf<Bf16>,
    loss_sum: GpuBuf<f32>,
    grad_norm_sq: GpuBuf<f32>,
    // Newton-Schulz bounded scratch (< 64 MiB even on 10B MoE!)
    ns_max_elems: usize,
    ns_u: GpuBuf<Bf16>,
    ns_x: GpuBuf<Bf16>,
    ns_a: GpuBuf<Bf16>,
    ns_a2: GpuBuf<Bf16>,
    tmp_amax: GpuBuf<f32>,
    // SOTA 0 B/p arch transient buffers (only allocated when cfg.sota_arch)
    embed_pre: Option<GpuBuf<Bf16>>,
    embed_norm: Option<GpuBuf<Bf16>>,
    embed_inv: Option<GpuBuf<f32>>,
    smear_sig: Option<GpuBuf<f32>>,
    smear_dpre: Option<GpuBuf<f32>>,
    x0: Option<GpuBuf<Bf16>>,
    dx0_acc: Option<GpuBuf<f32>>,
    x_backout: Option<GpuBuf<Bf16>>,
    dx_backout: Option<GpuBuf<Bf16>>,
    dh_n1_gate: Option<GpuBuf<f32>>, // [n_tok * 32] tiny 1 MiB scratch for per-head v_gate + o_gate input grad
    tmp_dkv: Option<GpuBuf<Bf16>>,   // [n_tok * 2*kv_d] transient scratch for kv_sconv backward
    dx_unet: Vec<GpuBuf<Bf16>>,      // U-Net skip gradients (only allocated when use_unet && ckpt_n == 0)
    ar_blocks: Vec<GpuBuf<Bf16>>,    // Block Attention Residuals saved block states [M_blk, n_tok * d]
    ar_dblocks: Vec<GpuBuf<f32>>,    // Block Attention Residuals f32 grad accumulators [M_blk, n_tok * d]
    ar_dx_cur: Option<GpuBuf<f32>>,  // Block Attention Residuals transient live-stream grad [n_tok * d]
    // Token ID buffers
    ids_x: GpuBuf<i32>,
    ids_y: GpuBuf<i32>,
}

/// DeepSeek-V3 / Qwen4 Multi-Token Prediction (MTP) auxiliary head (depth 1 -> t+2).
/// Shares `embed` and `lm_head` with the backbone; only runs during training (`do_bwd == true`).
struct MtpModule {
    d_ff: usize,
    // Parameters
    proj: MuonParam,     // [d, 2*d] mixing [RMSNorm(h_t) || RMSNorm(embed(y_t))]
    n1: AdamParam,       // [d]
    wqkv: MuonParam,     // [qkv_d, d]
    wo: MuonParam,       // [d, d]
    n2: AdamParam,       // [d]
    w13: MuonParam,      // [d_ff or 2*d_ff, d]
    w2: MuonParam,       // [d, d_ff]
    norm_out: AdamParam, // [d] (used when !sota_arch)
    // Reusable activations (allocated once when mtp_depth > 0)
    ids_emb: GpuBuf<i32>,
    ids_y: GpuBuf<i32>,
    emb_raw: GpuBuf<Bf16>,
    emb_norm: GpuBuf<Bf16>,
    emb_inv: GpuBuf<f32>,
    concat_in: GpuBuf<Bf16>,
    d_concat: GpuBuf<Bf16>,
    x_in: GpuBuf<Bf16>,
    h_n1: GpuBuf<Bf16>,
    n1_inv: GpuBuf<f32>,
    qkv: GpuBuf<Bf16>,
    q: GpuBuf<Bf16>,
    k: GpuBuf<Bf16>,
    v: GpuBuf<Bf16>,
    q_inv: GpuBuf<f32>,
    k_inv: GpuBuf<f32>,
    attn_o: GpuBuf<Bf16>,
    lse: GpuBuf<f32>,
    x_mid: GpuBuf<Bf16>,
    h_n2: GpuBuf<Bf16>,
    n2_inv: GpuBuf<f32>,
    gu: GpuBuf<Bf16>,
    z_ff: GpuBuf<Bf16>,
    x_out: GpuBuf<Bf16>,
    h_out: GpuBuf<Bf16>,
    h_out_inv: GpuBuf<f32>,
    tmp: GpuBuf<Bf16>,
    loss_sum: GpuBuf<f32>,
}

impl MtpModule {
    fn new(cfg: &Config, u_bound: f32, res_std: f32, fast_init: bool, rng: &mut Rng) -> Self {
        let sota = cfg.sota_arch;
        let d_ff = if cfg.n_experts == 0 { cfg.d_ff } else { cfg.d_shared.max(cfg.d * 2) };
        let qkv_d = cfg.qkv_d();
        let kv_d = cfg.kv_d();
        let h_kv = cfg.h_kv();
        let qkv_ch = cfg.qkv_chunks();
        let (w13_rows, w13_ch) = if cfg.relu2 { (d_ff, 1) } else { (2 * d_ff, 2) };
        let proj = if sota {
            MuonParam::new_uniform(cfg.d, 2 * cfg.d, 1, u_bound * 0.7, fast_init, rng)
        } else {
            MuonParam::new(cfg.d, 2 * cfg.d, 1, 0.02, fast_init, rng)
        };
        let n1 = AdamParam::new_const(cfg.d, 1.0, 0.0);
        let wqkv = if sota {
            MuonParam::new_uniform(qkv_d, cfg.d, qkv_ch, u_bound, fast_init, rng)
        } else {
            MuonParam::new(qkv_d, cfg.d, qkv_ch, 0.02, fast_init, rng)
        };
        let wo = if sota {
            MuonParam::new_uniform(cfg.d, cfg.d, 1, 0.0, fast_init, rng)
        } else {
            MuonParam::new(cfg.d, cfg.d, 1, res_std, fast_init, rng)
        };
        let n2 = AdamParam::new_const(cfg.d, 1.0, 0.0);
        let w13 = if sota {
            MuonParam::new_uniform(w13_rows, cfg.d, w13_ch, u_bound * 0.4, fast_init, rng)
        } else {
            MuonParam::new(w13_rows, cfg.d, w13_ch, 0.02, fast_init, rng)
        };
        let w2 = if sota {
            MuonParam::new_uniform(cfg.d, d_ff, 1, 0.0, fast_init, rng)
        } else {
            MuonParam::new(cfg.d, d_ff, 1, res_std, fast_init, rng)
        };
        let norm_out = AdamParam::new_const(cfg.d, 1.0, 0.0);

        let n_tok = cfg.mb * cfg.seq_len;
        let bht = cfg.mb * cfg.h * cfg.seq_len;
        let bht_kv = cfg.mb * h_kv * cfg.seq_len;
        Self {
            d_ff, proj, n1, wqkv, wo, n2, w13, w2, norm_out,
            ids_emb: GpuBuf::alloc(n_tok),
            ids_y: GpuBuf::alloc(n_tok),
            emb_raw: GpuBuf::alloc(n_tok * cfg.d),
            emb_norm: GpuBuf::alloc(n_tok * cfg.d),
            emb_inv: GpuBuf::alloc(n_tok),
            concat_in: GpuBuf::alloc(n_tok * 2 * cfg.d),
            d_concat: GpuBuf::alloc(n_tok * 2 * cfg.d),
            x_in: GpuBuf::alloc(n_tok * cfg.d),
            h_n1: GpuBuf::alloc(n_tok * cfg.d),
            n1_inv: GpuBuf::alloc(n_tok),
            qkv: GpuBuf::alloc(n_tok * qkv_d),
            q: GpuBuf::alloc(n_tok * cfg.d),
            k: GpuBuf::alloc(n_tok * kv_d),
            v: GpuBuf::alloc(n_tok * kv_d),
            q_inv: GpuBuf::alloc(bht),
            k_inv: GpuBuf::alloc(bht_kv),
            attn_o: GpuBuf::alloc(n_tok * cfg.d),
            lse: GpuBuf::alloc(bht),
            x_mid: GpuBuf::alloc(n_tok * cfg.d),
            h_n2: GpuBuf::alloc(n_tok * cfg.d),
            n2_inv: GpuBuf::alloc(n_tok),
            gu: GpuBuf::alloc(n_tok * w13_rows),
            z_ff: GpuBuf::alloc(if cfg.relu2 { 1 } else { n_tok * d_ff }),
            x_out: GpuBuf::alloc(n_tok * cfg.d),
            h_out: GpuBuf::alloc(n_tok * cfg.d),
            h_out_inv: GpuBuf::alloc(n_tok),
            tmp: GpuBuf::alloc(n_tok * cfg.d),
            loss_sum: GpuBuf::alloc_zero(1),
        }
    }
}

struct Model {
    cfg: Config,
    embed: AdamParam,
    lm_head: Option<AdamParam>, // None if tied_embed
    lm_bias: AdamParam,
    norm_f: AdamParam,
    smear_w: Option<AdamParam>,
    smear_lam: Option<AdamParam>,
    backout_lam: Option<AdamParam>,
    layers: Vec<LayerParams>,
    exec_layers: Vec<usize>, // Execution schedule (length L normally, > L when loop_passes > 1)
    engrams: Vec<EngramModule>,
    engram_at_layer: Vec<Option<usize>>,
    mtp: Option<MtpModule>,
    // Either n_exec full LayerActs (no grad_ckpt) OR 1 shared LayerActs + ckpt_n saved x_in checkpoints!
    acts: Vec<LayerActs>,
    ckpt_x_in: Vec<GpuBuf<Bf16>>,
    ws: Workspace,
    sr_seed: u32,
    adam_step: usize,
}

impl Model {
    fn new(cfg: Config, fast_init: bool) -> Self {
        let mut rng = Rng::new(cfg.seed);
        let n_tok = cfg.mb * cfg.seq_len;
        let bht = cfg.mb * cfg.h * cfg.seq_len;
        let res_std = 0.02f32 / ((2 * cfg.l) as f32).sqrt();
        let tmp_amax = GpuBuf::<f32>::alloc(cfg.n_experts.max(64));

        let sota = cfg.sota_arch;
        let g_std = |din: usize| -> f32 {
            if let Some(g) = cfg.init_gamma { (din as f32).powf(-g) } else { (1.0f32 / din as f32).sqrt() }
        };
        let u_bound = 3.0f32.sqrt() * g_std(cfg.d);
        let embed = if sota {
            AdamParam::new_normal(cfg.vocab * cfg.d, 0.8, 0.001, &mut rng)
        } else if let Some(g) = cfg.init_gamma {
            AdamParam::new_normal(cfg.vocab * cfg.d, (cfg.d as f32).powf(-g) * 10.0, 0.001, &mut rng)
        } else {
            AdamParam::new_normal(cfg.vocab * cfg.d, 0.02, 0.1, &mut rng)
        };
        let lm_head = (!cfg.tied_embed).then(|| {
            if sota {
                AdamParam::new_normal(cfg.vocab * cfg.d, 0.001, 0.01, &mut rng)
            } else {
                AdamParam::new_normal(cfg.vocab * cfg.d, 0.02, 0.1, &mut rng)
            }
        });
        let lm_bias = AdamParam::new_const(cfg.vocab, 0.0, 0.0);
        let norm_f = AdamParam::new_const(cfg.d, 1.0, 0.0);
        let smear_w = sota.then(|| AdamParam::new_uniform(24, 0.0, 0.02, 0.0, &mut rng));
        let smear_lam = sota.then(|| AdamParam::new_const(1, 0.0, 0.0));
        let backout_lam = sota.then(|| AdamParam::new_const(1, 0.2, 0.0));

        let mut layers = Vec::with_capacity(cfg.l);
        for i in 0..cfg.l {
            let n1 = AdamParam::new_const(cfg.d, 1.0, 0.0);
            let h_kv = cfg.h_kv();
            let kv_d = cfg.kv_d();
            let qkv_d = cfg.qkv_d();
            let qkv_ch = cfg.qkv_chunks();
            let wqkv = if sota {
                MuonParam::new_uniform(qkv_d, cfg.d, qkv_ch, u_bound, fast_init, &mut rng)
            } else {
                MuonParam::new(qkv_d, cfg.d, qkv_ch, 0.02, fast_init, &mut rng)
            };
            let wo = if sota {
                MuonParam::new_uniform(cfg.d, cfg.d, 1, 0.0, fast_init, &mut rng)
            } else {
                MuonParam::new(cfg.d, cfg.d, 1, res_std, fast_init, &mut rng)
            };
            let make_sconv = |ksz: usize, kv_dim: usize| -> AdamParam {
                let mut h = vec![Bf16(0); ksz * kv_dim];
                for c in 0..kv_dim { h[c] = Bf16::from_f32(1.0); } // Identity init: tap 0 = 1.0, taps 1.. = 0.0!
                let p = AdamParam::new_const(ksz * kv_dim, 0.0, 0.0);
                p.w.copy_from_host(&h);
                p
            };
            let k_sconv = (cfg.kv_sconv > 0).then(|| make_sconv(cfg.kv_sconv, kv_d));
            let v_sconv = (cfg.kv_sconv > 0).then(|| make_sconv(cfg.kv_sconv, kv_d));
            let v_lam = (!sota && cfg.v_resid && i > 0).then(|| AdamParam::new_const(1, 0.0, 0.0));
            let v_gate = (sota && cfg.v_resid && i > 0).then(|| {
                let mut h = vec![Bf16(0); h_kv * 33];
                for hi in 0..h_kv {
                    for c in 0..32 {
                        h[hi * 33 + c] = Bf16::from_f32(rng.next_f32() * 0.02);
                    }
                    h[hi * 33 + 32] = Bf16::from_f32(0.0); // bias=0 -> initial sigmoid ~ 0.5
                }
                let p = AdamParam::new_const(h_kv * 33, 0.0, 0.0);
                p.w.copy_from_host(&h);
                p
            });
            let o_gate = (sota && cfg.use_ogate).then(|| {
                let mut h = vec![Bf16(0); cfg.h * 33];
                for hi in 0..cfg.h {
                    for c in 0..32 {
                        h[hi * 33 + c] = Bf16::from_f32(rng.next_f32() * 0.02);
                    }
                    h[hi * 33 + 32] = Bf16::from_f32(0.0); // bias=0 -> initial 2*sigmoid(0) = 1.0 (identity!)
                }
                let p = AdamParam::new_const(cfg.h * 33, 0.0, 0.0);
                p.w.copy_from_host(&h);
                p
            });
            let denom_l = cfg.l.saturating_sub(1).max(1) as f32;
            let resid_lam = sota.then(|| AdamParam::new_const(1, 1.15 - 0.10 * (i as f32) / denom_l, 0.05));
            let x0_lam = sota.then(|| AdamParam::new_const(1, 0.20 - 0.15 * (i as f32) / denom_l, 0.0));
            let n_unet_cand = if sota && cfg.use_unet && cfg.attn_res_block == 0 && cfg.loop_passes <= 1 && cfg.l >= 4 { cfg.l / 2 - 1 } else { 0 };
            let is_unet_dst = n_unet_cand > 0 && i >= cfg.l - 1 - n_unet_cand && i <= cfg.l - 2;
            let skip_lam = is_unet_dst.then(|| AdamParam::new_const(1, 0.0, 0.0));
            let attn_res_q = (cfg.attn_res_block > 0 && i > 0).then(|| AdamParam::new_const(cfg.d, 0.0, 0.0));
            let n2 = AdamParam::new_const(cfg.d, 1.0, 0.0);
            if cfg.n_experts == 0 {
                let (w13_rows, w13_chunks) = if cfg.relu2 { (cfg.d_ff, 1) } else { (2 * cfg.d_ff, 2) };
                let w13 = if sota {
                    MuonParam::new_uniform(w13_rows, cfg.d, w13_chunks, u_bound * 0.4, fast_init, &mut rng)
                } else {
                    MuonParam::new(w13_rows, cfg.d, w13_chunks, 0.02, fast_init, &mut rng)
                };
                let w2 = if sota {
                    MuonParam::new_uniform(cfg.d, cfg.d_ff, 1, 0.0, fast_init, &mut rng)
                } else {
                    MuonParam::new(cfg.d, cfg.d_ff, 1, res_std, fast_init, &mut rng)
                };
                layers.push(LayerParams {
                    n1, wqkv, wo, k_sconv, v_sconv, v_lam, v_gate, o_gate, resid_lam, x0_lam, skip_lam, attn_res_q, n2,
                    w13: Some(w13), w2: Some(w2),
                    sh_w13: None, sh_w2: None, router: None, expert_bias: None, step_counts: None,
                    exp_up: None, exp_down: None,
                });
            } else {
                let sh_w13 = if sota {
                    MuonParam::new_uniform(2 * cfg.d_shared, cfg.d, 2, u_bound * 0.4, fast_init, &mut rng)
                } else {
                    MuonParam::new(2 * cfg.d_shared, cfg.d, 2, 0.02, fast_init, &mut rng)
                };
                let sh_w2 = if sota {
                    MuonParam::new_uniform(cfg.d, cfg.d_shared, 1, 0.0, fast_init, &mut rng)
                } else {
                    MuonParam::new(cfg.d, cfg.d_shared, 1, res_std, fast_init, &mut rng)
                };
                let router = AdamParam::new_normal(cfg.n_experts * cfg.d, 0.02, 0.1, &mut rng);
                let expert_bias = GpuBuf::alloc_zero(cfg.n_experts);
                let step_counts = GpuBuf::alloc_zero(cfg.n_experts);
                let exp_up_std = if sota { g_std(cfg.d) * 0.4 } else { 0.02 };
                let exp_dn_std = res_std;
                let (exp_up_rows, exp_up_chunks) = if cfg.relu2 { (cfg.d_exp, 1) } else { (2 * cfg.d_exp, 2) };
                let exp_up = MuonExpertParam::new(
                    cfg.n_experts, exp_up_rows, cfg.d, exp_up_chunks, exp_up_std, cfg.fp8_experts, fast_init, &mut rng, &tmp_amax
                );
                let exp_down = MuonExpertParam::new(
                    cfg.n_experts, cfg.d, cfg.d_exp, 1, exp_dn_std, cfg.fp8_experts, fast_init, &mut rng, &tmp_amax
                );
                layers.push(LayerParams {
                    n1, wqkv, wo, k_sconv, v_sconv, v_lam, v_gate, o_gate, resid_lam, x0_lam, skip_lam, attn_res_q, n2,
                    w13: None, w2: None,
                    sh_w13: Some(sh_w13), sh_w2: Some(sh_w2),
                    router: Some(router), expert_bias: Some(expert_bias), step_counts: Some(step_counts),
                    exp_up: Some(exp_up), exp_down: Some(exp_down),
                });
            }
        }

        let mut cfg = cfg;
        let exec_layers = cfg.exec_layers();
        let n_exec = exec_layers.len();
        let mtp = (cfg.mtp_depth > 0).then(|| MtpModule::new(&cfg, u_bound, res_std, fast_init, &mut rng));
        let d_ff_mtp = mtp.as_ref().map(|m| m.d_ff).unwrap_or(0);
        let d_ff_act = (if cfg.n_experts > 0 { cfg.d_shared } else { cfg.d_ff }).max(d_ff_mtp);
        let max_dw = (3 * cfg.d * cfg.d)
            .max(2 * cfg.d_ff * cfg.d)
            .max(2 * cfg.d_exp * cfg.d)
            .max(2 * cfg.d_shared * cfg.d)
            .max(2 * d_ff_mtp * cfg.d);
        let is_moe = cfg.n_experts > 0;
        let n_assign = n_tok * cfg.top_k;
        let exp_align = if cfg.fp8_experts || cfg.nvfp4_experts { 16 } else { 1 };
        let n_pad_cap = if is_moe && exp_align > 1 { n_assign + exp_align * cfg.n_experts } else { n_assign };
        let use_fp8_exp = is_moe && cfg.fp8_experts && !cfg.nvfp4_experts;
        let use_nvfp4_exp = is_moe && cfg.nvfp4_experts;
        let use_lowp_exp = is_moe && (cfg.fp8_experts || cfg.nvfp4_experts);
        let exp_up_mult = if cfg.relu2 { 1 } else { 2 };
        let ce_chunk = if cfg.d <= 1024 { 4096usize.min(n_tok) } else { 2048usize.min(n_tok) };
        let ns_max_elems = 16_000_000usize.max(max_dw);
        // NS5 A/A2 buffer: worst-case 1 item's chunks * min(m, c)^2 (3*d^2 for wqkv)
        let ns_a_elems = 16_000_000usize.max(3 * cfg.d * cfg.d);

        let mut ws = Workspace {
            x_cur: GpuBuf::alloc(n_tok * cfg.d),
            h_final: GpuBuf::alloc(n_tok * cfg.d),
            norm_f_inv: GpuBuf::alloc(n_tok),
            v0: GpuBuf::alloc(n_tok * cfg.kv_d()),
            dv0_acc: GpuBuf::alloc_zero(n_tok * cfg.kv_d()),
            dx: GpuBuf::alloc(n_tok * cfg.d),
            tmp1: GpuBuf::alloc(n_tok * cfg.d),
            tmp2: GpuBuf::alloc(1),
            dq: GpuBuf::alloc(n_tok * cfg.d),
            dk: GpuBuf::alloc(n_tok * cfg.d),
            dv: GpuBuf::alloc(n_tok * cfg.d),
            dqkv: GpuBuf::alloc(n_tok * cfg.qkv_d()),
            attn_d_tmp: GpuBuf::alloc(bht),
            dgu: GpuBuf::alloc(n_tok * 2 * d_ff_act),
            dz_ff: GpuBuf::alloc(n_tok * d_ff_act),
            dw_scratch: GpuBuf::alloc(max_dw),
            dy_exp: is_moe.then(|| GpuBuf::alloc(n_pad_cap * cfg.d)),
            dh_exp: is_moe.then(|| GpuBuf::alloc(n_pad_cap * cfg.d_exp)),
            dgu_exp: is_moe.then(|| GpuBuf::alloc(n_pad_cap * exp_up_mult * cfg.d_exp)),
            dx_exp: is_moe.then(|| GpuBuf::alloc(n_pad_cap * cfg.d)),
            d_topk_gates: is_moe.then(|| GpuBuf::alloc(n_assign)),
            d_router_logits: is_moe.then(|| GpuBuf::alloc(n_tok * cfg.n_experts)),
            moe_bf16_stage: use_lowp_exp.then(|| GpuBuf::alloc(n_pad_cap * cfg.d.max(cfg.d_exp))),
            moe_fp8_dy: use_fp8_exp.then(|| GpuBuf::alloc(n_pad_cap * cfg.d)),
            moe_s3_dy: use_fp8_exp.then(|| GpuBuf::alloc(4)),
            moe_fp8_dgu: use_fp8_exp.then(|| GpuBuf::alloc(n_pad_cap * exp_up_mult * cfg.d_exp)),
            moe_s3_dgu: use_fp8_exp.then(|| GpuBuf::alloc(4)),
            ce_chunk,
            ce_logits: GpuBuf::alloc(ce_chunk * cfg.vocab),
            loss_sum: GpuBuf::alloc_zero(1),
            grad_norm_sq: GpuBuf::alloc_zero(1),
            ns_max_elems,
            ns_u: GpuBuf::alloc(ns_max_elems),
            ns_x: GpuBuf::alloc(ns_max_elems),
            ns_a: GpuBuf::alloc(ns_a_elems),
            ns_a2: GpuBuf::alloc(ns_a_elems),
            tmp_amax,
            embed_pre: sota.then(|| GpuBuf::alloc(n_tok * cfg.d)),
            embed_norm: sota.then(|| GpuBuf::alloc(n_tok * cfg.d)),
            embed_inv: sota.then(|| GpuBuf::alloc(n_tok)),
            smear_sig: sota.then(|| GpuBuf::alloc(n_tok)),
            smear_dpre: sota.then(|| GpuBuf::alloc(n_tok)),
            x0: sota.then(|| GpuBuf::alloc(n_tok * cfg.d)),
            dx0_acc: sota.then(|| GpuBuf::alloc(n_tok * cfg.d)),
            x_backout: sota.then(|| GpuBuf::alloc(n_tok * cfg.d)),
            dx_backout: sota.then(|| GpuBuf::alloc(n_tok * cfg.d)),
            dh_n1_gate: (sota && (cfg.v_resid || cfg.use_ogate)).then(|| GpuBuf::alloc_zero(n_tok * 32)),
            tmp_dkv: (cfg.kv_sconv > 0).then(|| GpuBuf::alloc(n_tok * 2 * cfg.kv_d())),
            dx_unet: Vec::new(),
            ar_blocks: if cfg.attn_res_block > 0 {
                let nb = (n_exec + cfg.attn_res_block - 1) / cfg.attn_res_block;
                (0..nb).map(|_| GpuBuf::alloc(n_tok * cfg.d)).collect()
            } else { Vec::new() },
            ar_dblocks: if cfg.attn_res_block > 0 {
                let nb = (n_exec + cfg.attn_res_block - 1) / cfg.attn_res_block;
                (0..nb).map(|_| GpuBuf::alloc_zero(n_tok * cfg.d)).collect()
            } else { Vec::new() },
            ar_dx_cur: (cfg.attn_res_block > 0).then(|| GpuBuf::alloc_zero(n_tok * cfg.d)),
            ids_x: GpuBuf::alloc(n_tok),
            ids_y: GpuBuf::alloc(n_tok),
        };

        // Allocate Qwen4/DeepSeek-style Engram modules BEFORE Auto-VRAM check so VRAM mode is accounted for!
        let mut engrams = Vec::new();
        let mut engram_at_layer = vec![None; cfg.l];
        if cfg.engram {
            let valid_layers: Vec<usize> = cfg.engram_layers.iter().copied().filter(|&li| li < cfg.l).collect();
            assert!(!valid_layers.is_empty(), "--engram-layers has no valid layer < {}", cfg.l);
            let per_layer_params = (cfg.engram_params / valid_layers.len()).max(1);
            for &li in &valid_layers {
                if engram_at_layer[li].is_some() { continue; }
                let em = EngramModule::new(
                    li, cfg.engram_device, per_layer_params,
                    cfg.engram_heads, cfg.engram_dhead, cfg.d, n_tok, cfg.grad_accum,
                    cfg.seed, fast_init, &mut rng,
                );
                engram_at_layer[li] = Some(engrams.len());
                engrams.push(em);
            }
        }

        // Allocate 1st LayerActs to know exact byte cost per layer, then auto-tune VRAM if requested!
        let act0 = LayerActs::new(&cfg);
        let act_bytes = act0.bytes();
        let wt_cache_bytes: usize = if use_nvfp4_exp {
            layers.iter().map(|l| l.exp_up.as_ref().unwrap().fp4_cache_bytes() + l.exp_down.as_ref().unwrap().fp4_cache_bytes()).sum()
        } else if use_fp8_exp {
            layers.iter().map(|l| l.exp_up.as_ref().unwrap().numel() + l.exp_down.as_ref().unwrap().numel()).sum()
        } else { 0 };

        let mut ckpt_n = cfg.ckpt_layers.unwrap_or(if cfg.grad_ckpt { n_exec } else { 0 }).min(n_exec);
        if cfg.auto_vram {
            let mut free_b = 0usize;
            let mut tot_b = 0usize;
            unsafe { tm_sync(); tm_mem_info(&mut free_b, &mut tot_b); }
            let margin = 4_500_000_000usize; // 4.2 GiB safety headroom for OS/CUDA/WDDM/FA2
            let avail = free_b.saturating_sub(margin);
            let all_acts_extra = (n_exec.saturating_sub(1)) * act_bytes;
            if use_lowp_exp && avail >= all_acts_extra + wt_cache_bytes {
                ckpt_n = 0;
                if use_nvfp4_exp { cfg.cache_fp4_wt = true; } else { cfg.cache_fp8_wt = true; }
            } else if avail >= all_acts_extra {
                ckpt_n = 0;
                cfg.cache_fp8_wt = false;
                cfg.cache_fp4_wt = false;
            } else {
                // Prioritize un-checkpointing layers first (~21% speed), then wt_cache if extra room remains
                let x_in_b = n_tok * cfg.d * 2;
                let extra_unckpt = if act_bytes > x_in_b { (avail / (act_bytes - x_in_b)).min(n_exec - 1) } else { 0 };
                ckpt_n = (n_exec - extra_unckpt).min(n_exec);
                let used_acts = extra_unckpt * act_bytes + ckpt_n * x_in_b;
                if use_lowp_exp && avail.saturating_sub(used_acts) >= wt_cache_bytes {
                    if use_nvfp4_exp { cfg.cache_fp4_wt = true; } else { cfg.cache_fp8_wt = true; }
                }
            }
            println!(
                "  [Auto-VRAM] free={:.2} GiB | act/layer={:.1} MiB | wt_cache={:.2} GiB -> ckpt_layers={}/{} | cache_fp8_wt={} cache_fp4_wt={}",
                free_b as f64 / 1073741824.0, act_bytes as f64 / 1048576.0, wt_cache_bytes as f64 / 1073741824.0,
                ckpt_n, n_exec, cfg.cache_fp8_wt, cfg.cache_fp4_wt
            );
        }
        cfg.ckpt_layers = Some(ckpt_n);
        cfg.grad_ckpt = ckpt_n > 0;
        if sota && cfg.use_unet && cfg.attn_res_block == 0 && cfg.loop_passes <= 1 && ckpt_n == 0 && cfg.l >= 4 {
            let n_unet = cfg.l / 2 - 1;
            ws.dx_unet = (0..n_unet).map(|_| GpuBuf::alloc(n_tok * cfg.d)).collect();
        } else {
            cfg.use_unet = false;
        }

        if cfg.cache_fp4_wt && use_nvfp4_exp {
            for l in &mut layers {
                l.exp_up.as_mut().unwrap().enable_fp4_cache();
                l.exp_down.as_mut().unwrap().enable_fp4_cache();
            }
            unsafe { tm_sync(); }
        } else if cfg.cache_fp8_wt && use_fp8_exp {
            for l in &mut layers {
                l.exp_up.as_mut().unwrap().enable_wt_cache();
                l.exp_down.as_mut().unwrap().enable_wt_cache();
            }
            unsafe { tm_sync(); }
        }

        // acts layout: if ckpt_n == 0 -> n_exec buffers [0..n_exec]; if ckpt_n > 0 -> acts[0] shared by 0..ckpt_n, acts[1..] live for ckpt_n..n_exec!
        let n_acts_needed = if ckpt_n == 0 { n_exec } else { 1 + (n_exec - ckpt_n) };
        let mut acts = Vec::with_capacity(n_acts_needed);
        acts.push(act0);
        for _ in 1..n_acts_needed {
            acts.push(LayerActs::new(&cfg));
        }
        let ckpt_x_in: Vec<_> = (0..ckpt_n).map(|_| GpuBuf::alloc(n_tok * cfg.d)).collect();

        let sr_seed = cfg.seed as u32;
        Self { cfg, embed, lm_head, lm_bias, norm_f, smear_w, smear_lam, backout_lam, layers, exec_layers, engrams, engram_at_layer, mtp, acts, ckpt_x_in, ws, sr_seed, adam_step: 0 }
    }

    #[inline]
    fn next_seed(&mut self) -> u32 {
        self.sr_seed = self.sr_seed.wrapping_add(0x9E3779B9);
        self.sr_seed
    }

    fn gemm(&self, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32,
            a: *const Bf16, lda: i32, b: *const Bf16, ldb: i32, beta: f32, c: *mut Bf16, ldc: i32) {
        let rc = unsafe {
            if self.cfg.fp8_gemm {
                tm_gemm_fp8_bf16(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
            } else {
                tm_gemm_bf16(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
            }
        };
        assert_eq!(rc, 0, "GEMM failed (rc={rc}, m={m}, n={n}, k={k})");
    }

    #[allow(dead_code)]
    fn gemm_bwd(&self, ta: i32, tb: i32, m: i32, n: i32, k: i32, alpha: f32,
                a: *const Bf16, lda: i32, b: *const Bf16, ldb: i32, beta: f32, c: *mut Bf16, ldc: i32) {
        let rc = unsafe {
            if self.cfg.fp8_gemm {
                tm_gemm_fp8_e5m2_bf16(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
            } else {
                tm_gemm_bf16(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
            }
        };
        assert_eq!(rc, 0, "GEMM bwd failed (rc={rc}, m={m}, n={n}, k={k})");
    }

    fn gemm_bwd_pair(&self, m: i32, n_out: i32, k_in: i32,
                     g: *const Bf16, w: *const Bf16, x: *const Bf16,
                     dx_out: *mut Bf16, dw_out: *mut Bf16, dw_first: bool) {
        let rc = unsafe {
            if self.cfg.fp8_gemm {
                tm_gemm_fp8_e5m2_pair(m, n_out, k_in, g, w, x, dx_out, dw_out, dw_first as i32)
            } else if dw_first {
                let r1 = tm_gemm_bf16(1, 0, n_out, k_in, m, 1.0, g, n_out, x, k_in, 0.0, dw_out, k_in);
                let r2 = tm_gemm_bf16(0, 0, m, k_in, n_out, 1.0, g, n_out, w, k_in, 0.0, dx_out, k_in);
                if r1 != 0 { r1 } else { r2 }
            } else {
                let r1 = tm_gemm_bf16(0, 0, m, k_in, n_out, 1.0, g, n_out, w, k_in, 0.0, dx_out, k_in);
                let r2 = tm_gemm_bf16(1, 0, n_out, k_in, m, 1.0, g, n_out, x, k_in, 0.0, dw_out, k_in);
                if r1 != 0 { r1 } else { r2 }
            }
        };
        assert_eq!(rc, 0, "GEMM bwd pair failed (rc={rc}, m={m}, n_out={n_out}, k_in={k_in})");
    }

    fn print_memory_summary(&self) {
        let mut muon_n = 0usize;
        let mut muon_b = 0usize;
        let mut exp_n = 0usize;
        let mut exp_b = 0usize;
        let mut adam_n = self.embed.numel() + self.lm_bias.numel() + self.norm_f.numel();
        let mut adam_b = self.embed.state_bytes() + self.lm_bias.state_bytes() + self.norm_f.state_bytes();
        if let Some(h) = &self.lm_head { adam_n += h.numel(); adam_b += h.state_bytes(); }
        for l in &self.layers {
            adam_n += l.n1.numel() + l.n2.numel();
            adam_b += l.n1.state_bytes() + l.n2.state_bytes();
            if let Some(v) = &l.v_lam { adam_n += v.numel(); adam_b += v.state_bytes(); }
            if let Some(v) = &l.v_gate { adam_n += v.numel(); adam_b += v.state_bytes(); }
            if let Some(v) = &l.k_sconv { adam_n += v.numel(); adam_b += v.state_bytes(); }
            if let Some(v) = &l.v_sconv { adam_n += v.numel(); adam_b += v.state_bytes(); }
            if let Some(v) = &l.o_gate { adam_n += v.numel(); adam_b += v.state_bytes(); }
            if let Some(v) = &l.skip_lam { adam_n += v.numel(); adam_b += v.state_bytes(); }
            if let Some(v) = &l.attn_res_q { adam_n += v.numel(); adam_b += v.state_bytes(); }
            if let Some(r) = &l.router { adam_n += r.numel(); adam_b += r.state_bytes(); }
            for mp in [&l.wqkv, &l.wo] { muon_n += mp.numel(); muon_b += mp.state_bytes(); }
            if let Some(w) = &l.w13 { muon_n += w.numel(); muon_b += w.state_bytes(); }
            if let Some(w) = &l.w2  { muon_n += w.numel(); muon_b += w.state_bytes(); }
            if let Some(w) = &l.sh_w13 { muon_n += w.numel(); muon_b += w.state_bytes(); }
            if let Some(w) = &l.sh_w2  { muon_n += w.numel(); muon_b += w.state_bytes(); }
            if let Some(e) = &l.exp_up   { exp_n += e.numel(); exp_b += e.state_bytes(); }
            if let Some(e) = &l.exp_down { exp_n += e.numel(); exp_b += e.state_bytes(); }
        }
        if let Some(m) = &self.mtp {
            for mp in [&m.proj, &m.wqkv, &m.wo, &m.w13, &m.w2] { muon_n += mp.numel(); muon_b += mp.state_bytes(); }
            for ap in [&m.n1, &m.n2, &m.norm_out] { adam_n += ap.numel(); adam_b += ap.state_bytes(); }
        }
        let eng_tbl_p: usize = self.engrams.iter().map(|e| e.table_params()).sum();
        let eng_proj_p: usize = self.engrams.iter().map(|e| e.gpu_proj_params()).sum();
        let eng_dram_b: usize = self.engrams.iter().map(|e| e.dram_bytes()).sum();
        let eng_vram_s: usize = self.engrams.iter().map(|e| e.vram_static_bytes()).sum();
        let eng_vram_a: usize = self.engrams.iter().map(|e| e.vram_act_bytes()).sum();
        let total_p = adam_n + muon_n + exp_n + eng_tbl_p + eng_proj_p;
        let active_p = if self.cfg.n_experts > 0 {
            (adam_n + muon_n + exp_n) - exp_n + (exp_n * self.cfg.top_k / self.cfg.n_experts) + eng_proj_p
        } else {
            adam_n + muon_n + exp_n + eng_proj_p
        };
        let mut free_b = 0usize;
        let mut tot_b = 0usize;
        unsafe { tm_mem_info(&mut free_b, &mut tot_b); }
        let used_gib = (tot_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[yunagi {}] total={:.2}M active={:.2}M | fp8_gemm={} fp8_experts={} nvfp4_experts={} relu2={} grad_ckpt={}",
            self.cfg.name, total_p as f64 / 1e6, active_p as f64 / 1e6,
            self.cfg.fp8_gemm, self.cfg.fp8_experts, self.cfg.nvfp4_experts, self.cfg.relu2, self.cfg.grad_ckpt
        );
        println!(
            "  [Static VRAM] DenseMuon={:.3} B/p ({:.2}M) | Experts={:.3} B/p ({:.2}M) | Adam={:.2} MiB | TotalStatic={:.2} GiB | LiveGPUUsed={:.2} GiB",
            muon_b as f64 / muon_n.max(1) as f64, muon_n as f64 / 1e6,
            if exp_n > 0 { exp_b as f64 / exp_n as f64 } else { 0.0 }, exp_n as f64 / 1e6,
            adam_b as f64 / 1048576.0,
            (muon_b + exp_b + adam_b + eng_vram_s) as f64 / (1024.0 * 1024.0 * 1024.0),
            used_gib,
        );
        if !self.engrams.is_empty() {
            let ls: Vec<String> = self.engrams.iter().map(|e| format!("L{}", e.layer_idx)).collect();
            let e0 = &self.engrams[0];
            println!(
                "  [Engram]      layers=[{}] device={} table={:.2}M ({}x{}={}, {:.3} B/p) | HostDRAM={:.2} GiB | EngramVRAM={:.2} GiB (static={:.2} MiB, act={:.2} MiB)",
                ls.join(","), e0.device.as_str(), eng_tbl_p as f64 / 1e6,
                e0.total_heads, e0.d_head, e0.d_mem,
                (eng_dram_b + if e0.device == EngramDevice::Vram { eng_vram_s } else { 0 }) as f64 / eng_tbl_p.max(1) as f64,
                eng_dram_b as f64 / 1073741824.0,
                (eng_vram_s + eng_vram_a) as f64 / 1073741824.0,
                eng_vram_s as f64 / 1048576.0,
                eng_vram_a as f64 / 1048576.0,
            );
        }
        let mut ext: Vec<String> = Vec::new();
        if self.cfg.kv_sconv > 0 { ext.push(format!("kv_sconv={}", self.cfg.kv_sconv)); }
        if self.cfg.h_kv() < self.cfg.h { ext.push(format!("GQA={}Q/{}KV", self.cfg.h, self.cfg.h_kv())); }
        if self.cfg.swa_window > 0 { ext.push(format!("SWA=W{}(global/{})", self.cfg.swa_window, self.cfg.swa_global_every)); }
        if self.cfg.attn_res_block > 0 { ext.push(format!("AttnRes(B={})", self.cfg.attn_res_block)); }
        if self.cfg.loop_passes > 1 {
            ext.push(format!("Loop(L{}..L{} x{} -> {} eff layers)", self.cfg.loop_start, self.cfg.loop_end, self.cfg.loop_passes, self.exec_layers.len()));
        }
        if self.cfg.mtp_depth > 0 {
            ext.push(format!("MTP(depth={}, w={:.2})", self.cfg.mtp_depth, self.cfg.mtp_weight));
        }
        if !ext.is_empty() {
            println!("  [Frontier]    {}", ext.join(" | "));
        }
    }

    fn load_init_bin(&mut self, path: &str) {
        let mut f = File::open(path).unwrap_or_else(|e| panic!("Failed to open --load-init '{path}': {e}"));
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, b"TSKI", "Invalid CIDI init magic in {path}");
        let mut hdr = [0u8; 8];
        f.read_exact(&mut hdr).unwrap();
        let ver = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let n_tensors = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        assert_eq!(ver, 1, "Unsupported CIDI init version {ver}");
        let mut loaded = 0usize;
        for _ in 0..n_tensors {
            let mut nlen_b = [0u8; 4];
            f.read_exact(&mut nlen_b).unwrap();
            let nlen = u32::from_le_bytes(nlen_b) as usize;
            let mut name_b = vec![0u8; nlen];
            f.read_exact(&mut name_b).unwrap();
            let name = String::from_utf8(name_b).unwrap();
            let mut nel_b = [0u8; 8];
            f.read_exact(&mut nel_b).unwrap();
            let nel = u64::from_le_bytes(nel_b) as usize;
            let mut raw = vec![Bf16(0); nel];
            let raw_u8 = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, nel * 2) };
            f.read_exact(raw_u8).unwrap();

            let dst: &GpuBuf<Bf16> = match name.as_str() {
                "embed" => &self.embed.w,
                "lm_head" => &self.lm_head.as_ref().expect("lm_head tied").w,
                "lm_bias" => &self.lm_bias.w,
                "norm_f" => &self.norm_f.w,
                "smear_w" => &self.smear_w.as_ref().expect("no smear_w").w,
                "smear_lam" => &self.smear_lam.as_ref().expect("no smear_lam").w,
                "backout_lam" => &self.backout_lam.as_ref().expect("no backout_lam").w,
                "mtp.proj" => &self.mtp.as_ref().expect("no mtp").proj.w,
                "mtp.n1" => &self.mtp.as_ref().expect("no mtp").n1.w,
                "mtp.wqkv" => &self.mtp.as_ref().expect("no mtp").wqkv.w,
                "mtp.wo" => &self.mtp.as_ref().expect("no mtp").wo.w,
                "mtp.n2" => &self.mtp.as_ref().expect("no mtp").n2.w,
                "mtp.w13" => &self.mtp.as_ref().expect("no mtp").w13.w,
                "mtp.w2" => &self.mtp.as_ref().expect("no mtp").w2.w,
                "mtp.norm_out" => &self.mtp.as_ref().expect("no mtp").norm_out.w,
                other => {
                    let mut parts = other.split('.');
                    let l_str = parts.next().unwrap();
                    let w_str = parts.next().unwrap();
                    assert!(l_str.starts_with('l'), "Unknown tensor name '{other}'");
                    let li: usize = l_str[1..].parse().unwrap();
                    let l = &self.layers[li];
                    match w_str {
                        "wqkv" => &l.wqkv.w,
                        "wo" => &l.wo.w,
                        "n1" => &l.n1.w,
                        "n2" => &l.n2.w,
                        "w13" => &l.w13.as_ref().expect("no dense w13").w,
                        "w2" => &l.w2.as_ref().expect("no dense w2").w,
                        "sh_w13" => &l.sh_w13.as_ref().expect("no sh_w13").w,
                        "sh_w2" => &l.sh_w2.as_ref().expect("no sh_w2").w,
                        "router" => &l.router.as_ref().expect("no router").w,
                        "expert_bias" => {
                            let eb = l.expert_bias.as_ref().expect("no expert_bias");
                            assert_eq!(eb.len, nel, "Shape mismatch for '{name}'");
                            let hf: Vec<f32> = raw.iter().map(|b| b.to_f32()).collect();
                            eb.copy_from_host(&hf);
                            loaded += 1;
                            continue;
                        }
                        "exp_up" | "exp_down" => {
                            let ep = if w_str == "exp_up" {
                                l.exp_up.as_ref().expect("no exp_up")
                            } else {
                                l.exp_down.as_ref().expect("no exp_down")
                            };
                            assert_eq!(ep.numel(), nel, "Shape mismatch for '{name}': model={}, file={nel}", ep.numel());
                            match &ep.weights {
                                ExpertWeights::Bf16(b) => b.copy_from_host(&raw),
                                ExpertWeights::Fp8 { w, scales, .. } => {
                                    let e_elems = ep.rows_per_exp * ep.cols_per_exp;
                                    let batch_e = (16_000_000usize / e_elems).clamp(1, ep.n_experts);
                                    let tmp_bf = GpuBuf::<Bf16>::alloc(batch_e * e_elems);
                                    let mut e0 = 0;
                                    while e0 < ep.n_experts {
                                        let ne = (ep.n_experts - e0).min(batch_e);
                                        let sl = &raw[e0 * e_elems..(e0 + ne) * e_elems];
                                        unsafe {
                                            tm_h2d(tmp_bf.ptr as *mut c_void, sl.as_ptr() as *const c_void, sl.len() * 2);
                                            tm_init_fp8_experts_from_bf16(
                                                tmp_bf.ptr, w.ptr.add(e0 * e_elems), scales.ptr.add(e0),
                                                self.ws.tmp_amax.ptr, ne as i32, e_elems as i64,
                                            );
                                        }
                                        e0 += ne;
                                    }
                                    ep.refresh_wt_cache();
                                }
                            }
                            loaded += 1;
                            continue;
                        }
                        "v_lam" => &l.v_lam.as_ref().expect("no v_lam").w,
                        "v_gate" => &l.v_gate.as_ref().expect("no v_gate").w,
                        "k_sconv" => &l.k_sconv.as_ref().expect("no k_sconv").w,
                        "v_sconv" => &l.v_sconv.as_ref().expect("no v_sconv").w,
                        "o_gate" => &l.o_gate.as_ref().expect("no o_gate").w,
                        "resid_lam" => &l.resid_lam.as_ref().expect("no resid_lam").w,
                        "x0_lam" => &l.x0_lam.as_ref().expect("no x0_lam").w,
                        "skip_lam" => &l.skip_lam.as_ref().expect("no skip_lam").w,
                        "attn_res_q" => &l.attn_res_q.as_ref().expect("no attn_res_q").w,
                        "eng_wk" => &self.engrams[self.engram_at_layer[li].expect("no engram")].wk.w,
                        "eng_wv" => &self.engrams[self.engram_at_layer[li].expect("no engram")].wv.w,
                        "eng_wconv" => &self.engrams[self.engram_at_layer[li].expect("no engram")].w_conv.w,
                        "eng_table" => {
                            let ei = self.engram_at_layer[li].expect("no engram");
                            self.engrams[ei].load_table_from_host(&raw);
                            loaded += 1;
                            continue;
                        }
                        _ => panic!("Unknown layer tensor '{other}'"),
                    }
                }
            };
            assert_eq!(dst.len, nel, "Shape mismatch for '{name}': model={}, file={nel}", dst.len);
            dst.copy_from_host(&raw);
            loaded += 1;
        }
        unsafe { tm_sync(); }
        println!("  [CIDI] Loaded {loaded} tensors from {path}");
    }

    fn dump_init_bin(&self, path: &str) {
        if let Some(p) = Path::new(path).parent() { let _ = std::fs::create_dir_all(p); }
        let mut items: Vec<(String, &GpuBuf<Bf16>)> = vec![
            ("embed".into(), &self.embed.w),
            ("lm_bias".into(), &self.lm_bias.w),
        ];
        if let Some(h) = &self.lm_head { items.push(("lm_head".into(), &h.w)); }
        for (li, l) in self.layers.iter().enumerate() {
            items.push((format!("l{li}.wqkv"), &l.wqkv.w));
            items.push((format!("l{li}.wo"), &l.wo.w));
            if let Some(w) = &l.w13 { items.push((format!("l{li}.w13"), &w.w)); }
            if let Some(w) = &l.w2  { items.push((format!("l{li}.w2"), &w.w)); }
        }
        let mut f = File::create(path).unwrap();
        f.write_all(b"TSKI").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&(items.len() as u32).to_le_bytes()).unwrap();
        for (name, buf) in &items {
            let nb = name.as_bytes();
            f.write_all(&(nb.len() as u32).to_le_bytes()).unwrap();
            f.write_all(nb).unwrap();
            f.write_all(&(buf.len as u64).to_le_bytes()).unwrap();
            let mut host = vec![Bf16(0); buf.len];
            buf.copy_to_host(&mut host);
            let raw_u8 = unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, buf.len * 2) };
            f.write_all(raw_u8).unwrap();
        }
        println!("  [CIDI] Dumped {} tensors to {path}", items.len());
    }

    fn save_checkpoint_bin(&self, path: &str) {
        if let Some(p) = Path::new(path).parent() { let _ = std::fs::create_dir_all(p); }
        let mut items: Vec<(String, &GpuBuf<Bf16>)> = vec![
            ("embed".into(), &self.embed.w),
            ("lm_bias".into(), &self.lm_bias.w),
            ("norm_f".into(), &self.norm_f.w),
        ];
        if let Some(h) = &self.lm_head { items.push(("lm_head".into(), &h.w)); }
        if let Some(p) = &self.smear_w { items.push(("smear_w".into(), &p.w)); }
        if let Some(p) = &self.smear_lam { items.push(("smear_lam".into(), &p.w)); }
        if let Some(p) = &self.backout_lam { items.push(("backout_lam".into(), &p.w)); }
        if let Some(m) = &self.mtp {
            items.push(("mtp.proj".into(), &m.proj.w));
            items.push(("mtp.n1".into(), &m.n1.w));
            items.push(("mtp.wqkv".into(), &m.wqkv.w));
            items.push(("mtp.wo".into(), &m.wo.w));
            items.push(("mtp.n2".into(), &m.n2.w));
            items.push(("mtp.w13".into(), &m.w13.w));
            items.push(("mtp.w2".into(), &m.w2.w));
            items.push(("mtp.norm_out".into(), &m.norm_out.w));
        }
        for (li, l) in self.layers.iter().enumerate() {
            items.push((format!("l{li}.n1"), &l.n1.w));
            items.push((format!("l{li}.n2"), &l.n2.w));
            items.push((format!("l{li}.wqkv"), &l.wqkv.w));
            items.push((format!("l{li}.wo"), &l.wo.w));
            if let Some(w) = &l.w13 { items.push((format!("l{li}.w13"), &w.w)); }
            if let Some(w) = &l.w2  { items.push((format!("l{li}.w2"), &w.w)); }
            if let Some(w) = &l.sh_w13 { items.push((format!("l{li}.sh_w13"), &w.w)); }
            if let Some(w) = &l.sh_w2  { items.push((format!("l{li}.sh_w2"), &w.w)); }
            if let Some(p) = &l.router { items.push((format!("l{li}.router"), &p.w)); }
            if let Some(p) = &l.v_lam { items.push((format!("l{li}.v_lam"), &p.w)); }
            if let Some(p) = &l.v_gate { items.push((format!("l{li}.v_gate"), &p.w)); }
            if let Some(p) = &l.k_sconv { items.push((format!("l{li}.k_sconv"), &p.w)); }
            if let Some(p) = &l.v_sconv { items.push((format!("l{li}.v_sconv"), &p.w)); }
            if let Some(p) = &l.o_gate { items.push((format!("l{li}.o_gate"), &p.w)); }
            if let Some(p) = &l.resid_lam { items.push((format!("l{li}.resid_lam"), &p.w)); }
            if let Some(p) = &l.x0_lam { items.push((format!("l{li}.x0_lam"), &p.w)); }
            if let Some(p) = &l.skip_lam { items.push((format!("l{li}.skip_lam"), &p.w)); }
            if let Some(p) = &l.attn_res_q { items.push((format!("l{li}.attn_res_q"), &p.w)); }
        }
        for em in &self.engrams {
            let li = em.layer_idx;
            items.push((format!("l{li}.eng_wk"), &em.wk.w));
            items.push((format!("l{li}.eng_wv"), &em.wv.w));
            items.push((format!("l{li}.eng_wconv"), &em.w_conv.w));
        }
        let n_moe_extra: usize = self.layers.iter().map(|l| {
            (l.expert_bias.is_some() as usize) + (l.exp_up.is_some() as usize) + (l.exp_down.is_some() as usize)
        }).sum();
        let total_tensors = items.len() + n_moe_extra + self.engrams.len();
        let mut f = File::create(path).unwrap_or_else(|e| panic!("Failed to create checkpoint '{path}': {e}"));
        f.write_all(b"TSKI").unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&(total_tensors as u32).to_le_bytes()).unwrap();
        let mut write_bf16_slice = |name: &str, host: &[Bf16]| {
            let nb = name.as_bytes();
            f.write_all(&(nb.len() as u32).to_le_bytes()).unwrap();
            f.write_all(nb).unwrap();
            f.write_all(&(host.len() as u64).to_le_bytes()).unwrap();
            let raw_u8 = unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, host.len() * 2) };
            f.write_all(raw_u8).unwrap();
        };
        for (name, buf) in &items {
            let mut host = vec![Bf16(0); buf.len];
            buf.copy_to_host(&mut host);
            write_bf16_slice(name, &host);
        }
        let fp8_e4m3_to_f32 = |b: u8| -> f32 {
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = ((b >> 3) & 0x0F) as i32;
            let man = (b & 0x07) as f32;
            if exp == 0 {
                sign * (man / 8.0) * 2.0f32.powi(-6)
            } else if exp == 15 && (b & 0x07) == 7 {
                0.0
            } else {
                sign * (1.0 + man / 8.0) * 2.0f32.powi(exp - 7)
            }
        };
        for (li, l) in self.layers.iter().enumerate() {
            if let Some(eb) = &l.expert_bias {
                let mut hf = vec![0.0f32; eb.len];
                eb.copy_to_host(&mut hf);
                let hb: Vec<Bf16> = hf.iter().map(|&v| Bf16::from_f32(v)).collect();
                write_bf16_slice(&format!("l{li}.expert_bias"), &hb);
            }
            for (tag, ep_opt) in [("exp_up", &l.exp_up), ("exp_down", &l.exp_down)] {
                if let Some(ep) = ep_opt {
                    let nel = ep.numel();
                    let host: Vec<Bf16> = match &ep.weights {
                        ExpertWeights::Bf16(b) => {
                            let mut h = vec![Bf16(0); nel];
                            b.copy_to_host(&mut h);
                            h
                        }
                        ExpertWeights::Fp8 { w, scales, .. } => {
                            let mut hw = vec![0u8; nel];
                            let mut hs = vec![0.0f32; ep.n_experts];
                            w.copy_to_host(&mut hw);
                            scales.copy_to_host(&mut hs);
                            let e_elems = ep.rows_per_exp * ep.cols_per_exp;
                            let mut h = vec![Bf16(0); nel];
                            for e in 0..ep.n_experts {
                                let sc = hs[e];
                                let base = e * e_elems;
                                for j in 0..e_elems {
                                    h[base + j] = Bf16::from_f32(fp8_e4m3_to_f32(hw[base + j]) * sc);
                                }
                            }
                            h
                        }
                    };
                    write_bf16_slice(&format!("l{li}.{tag}"), &host);
                }
            }
        }
        for em in &self.engrams {
            let name = format!("l{}.eng_table", em.layer_idx);
            let nel = em.table_params();
            let mut host = vec![Bf16(0); nel];
            em.copy_table_to_host(&mut host);
            write_bf16_slice(&name, &host);
        }
        println!("  [CKPT] Saved {total_tensors} tensors (incl. {} Engram table(s)) to {path}", self.engrams.len());
    }

    /// Atomic full-state resumable snapshot (TSK2 v2): weights + ALL optimizer states (Muon int8 m_q/m_s/NorMuon v,
    /// Adam m/v, FP8-SR scales, MoE expert_bias, Engram w/m/v/step, sr_seed, adam_step, completed_step) -> ZERO-TAX RESUME!
    fn save_resume_ckpt(&self, path: &str, completed_step: usize) {
        if let Some(p) = Path::new(path).parent() {
            if !p.as_os_str().is_empty() { let _ = std::fs::create_dir_all(p); }
        }
        let tmp_path = format!("{path}.tmp");
        let mut f = File::create(&tmp_path).unwrap_or_else(|e| panic!("Failed to create '{tmp_path}': {e}"));

        // Write TSK2 v2 header (patch n_entries at end so count is always exact!)
        f.write_all(b"TSK2").unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&(completed_step as u64).to_le_bytes()).unwrap();
        f.write_all(&(self.adam_step as u64).to_le_bytes()).unwrap();
        f.write_all(&self.sr_seed.to_le_bytes()).unwrap();
        let n_entries_pos = 4 + 4 + 8 + 8 + 4;
        f.write_all(&0u32.to_le_bytes()).unwrap();
        let mut n_entries = 0u32;

        let mut write_raw = |name: &str, raw: &[u8]| {
            let nb = name.as_bytes();
            f.write_all(&(nb.len() as u32).to_le_bytes()).unwrap();
            f.write_all(nb).unwrap();
            f.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
            f.write_all(raw).unwrap();
            n_entries += 1;
        };
        let write_gpu_raw = |write_raw: &mut dyn FnMut(&str, &[u8]), name: &str, ptr: *const c_void, bytes: usize| {
            let mut host = vec![0u8; bytes];
            if bytes > 0 {
                unsafe {
                    tm_d2h(host.as_mut_ptr() as *mut c_void, ptr, bytes);
                    tm_sync();
                }
            }
            write_raw(name, &host);
        };
        let write_adam = |write_raw: &mut dyn FnMut(&str, &[u8]), pfx: &str, p: &AdamParam| {
            write_gpu_raw(write_raw, &format!("{pfx}.w"), p.w.ptr as *const c_void, p.w.bytes());
            write_gpu_raw(write_raw, &format!("{pfx}.m"), p.m.ptr as *const c_void, p.m.bytes());
            write_gpu_raw(write_raw, &format!("{pfx}.v"), p.v.ptr as *const c_void, p.v.bytes());
        };
        let write_muon = |write_raw: &mut dyn FnMut(&str, &[u8]), pfx: &str, p: &MuonParam| {
            write_gpu_raw(write_raw, &format!("{pfx}.w"), p.w.ptr as *const c_void, p.w.bytes());
            write_gpu_raw(write_raw, &format!("{pfx}.mq"), p.m_q.ptr as *const c_void, p.m_q.bytes());
            write_gpu_raw(write_raw, &format!("{pfx}.ms"), p.m_s.ptr as *const c_void, p.m_s.bytes());
            write_gpu_raw(write_raw, &format!("{pfx}.vs"), p.v_state.ptr as *const c_void, p.v_state.bytes());
        };
        let write_exp = |write_raw: &mut dyn FnMut(&str, &[u8]), pfx: &str, p: &MuonExpertParam| {
            match &p.weights {
                ExpertWeights::Bf16(b) => write_gpu_raw(write_raw, &format!("{pfx}.w"), b.ptr as *const c_void, b.bytes()),
                ExpertWeights::Fp8 { w, scales, .. } => {
                    write_gpu_raw(write_raw, &format!("{pfx}.w"), w.ptr as *const c_void, w.bytes());
                    write_gpu_raw(write_raw, &format!("{pfx}.sc"), scales.ptr as *const c_void, scales.bytes());
                }
            }
            write_gpu_raw(write_raw, &format!("{pfx}.mq"), p.m_q.ptr as *const c_void, p.m_q.bytes());
            write_gpu_raw(write_raw, &format!("{pfx}.ms"), p.m_s.ptr as *const c_void, p.m_s.bytes());
            write_gpu_raw(write_raw, &format!("{pfx}.vs"), p.v_state.ptr as *const c_void, p.v_state.bytes());
        };

        write_adam(&mut write_raw, "embed", &self.embed);
        if let Some(h) = &self.lm_head { write_adam(&mut write_raw, "lm_head", h); }
        write_adam(&mut write_raw, "lm_bias", &self.lm_bias);
        write_adam(&mut write_raw, "norm_f", &self.norm_f);
        if let Some(p) = &self.smear_w { write_adam(&mut write_raw, "smear_w", p); }
        if let Some(p) = &self.smear_lam { write_adam(&mut write_raw, "smear_lam", p); }
        if let Some(p) = &self.backout_lam { write_adam(&mut write_raw, "backout_lam", p); }
        if let Some(m) = &self.mtp {
            write_muon(&mut write_raw, "mtp_proj", &m.proj);
            write_adam(&mut write_raw, "mtp_n1", &m.n1);
            write_muon(&mut write_raw, "mtp_wqkv", &m.wqkv);
            write_muon(&mut write_raw, "mtp_wo", &m.wo);
            write_adam(&mut write_raw, "mtp_n2", &m.n2);
            write_muon(&mut write_raw, "mtp_w13", &m.w13);
            write_muon(&mut write_raw, "mtp_w2", &m.w2);
            write_adam(&mut write_raw, "mtp_norm_out", &m.norm_out);
        }

        for (li, l) in self.layers.iter().enumerate() {
            write_adam(&mut write_raw, &format!("l{li}.n1"), &l.n1);
            write_adam(&mut write_raw, &format!("l{li}.n2"), &l.n2);
            write_muon(&mut write_raw, &format!("l{li}.wqkv"), &l.wqkv);
            write_muon(&mut write_raw, &format!("l{li}.wo"), &l.wo);
            if let Some(p) = &l.v_lam { write_adam(&mut write_raw, &format!("l{li}.v_lam"), p); }
            if let Some(p) = &l.v_gate { write_adam(&mut write_raw, &format!("l{li}.v_gate"), p); }
            if let Some(p) = &l.k_sconv { write_adam(&mut write_raw, &format!("l{li}.k_sconv"), p); }
            if let Some(p) = &l.v_sconv { write_adam(&mut write_raw, &format!("l{li}.v_sconv"), p); }
            if let Some(p) = &l.o_gate { write_adam(&mut write_raw, &format!("l{li}.o_gate"), p); }
            if let Some(p) = &l.resid_lam { write_adam(&mut write_raw, &format!("l{li}.resid_lam"), p); }
            if let Some(p) = &l.x0_lam { write_adam(&mut write_raw, &format!("l{li}.x0_lam"), p); }
            if let Some(p) = &l.skip_lam { write_adam(&mut write_raw, &format!("l{li}.skip_lam"), p); }
            if let Some(p) = &l.attn_res_q { write_adam(&mut write_raw, &format!("l{li}.attn_res_q"), p); }
            if let Some(p) = &l.w13 { write_muon(&mut write_raw, &format!("l{li}.w13"), p); }
            if let Some(p) = &l.w2 { write_muon(&mut write_raw, &format!("l{li}.w2"), p); }
            if let Some(p) = &l.sh_w13 { write_muon(&mut write_raw, &format!("l{li}.sh_w13"), p); }
            if let Some(p) = &l.sh_w2 { write_muon(&mut write_raw, &format!("l{li}.sh_w2"), p); }
            if let Some(p) = &l.router { write_adam(&mut write_raw, &format!("l{li}.router"), p); }
            if let Some(b) = &l.expert_bias { write_gpu_raw(&mut write_raw, &format!("l{li}.expert_bias"), b.ptr as *const c_void, b.bytes()); }
            if let Some(e) = &l.exp_up { write_exp(&mut write_raw, &format!("l{li}.exp_up"), e); }
            if let Some(e) = &l.exp_down { write_exp(&mut write_raw, &format!("l{li}.exp_down"), e); }
        }

        for em in &self.engrams {
            let li = em.layer_idx;
            write_adam(&mut write_raw, &format!("l{li}.eng_wk"), &em.wk);
            write_adam(&mut write_raw, &format!("l{li}.eng_wv"), &em.wv);
            write_adam(&mut write_raw, &format!("l{li}.eng_wconv"), &em.w_conv);
            let np = em.table_params();
            let nr = em.total_rows;
            let mut hw = vec![Bf16(0); np]; em.copy_table_to_host(&mut hw);
            write_raw(&format!("l{li}.eng_w"), unsafe { std::slice::from_raw_parts(hw.as_ptr() as *const u8, np * 2) });
            let mut hm = vec![Bf16(0); np]; em.copy_m_to_host(&mut hm);
            write_raw(&format!("l{li}.eng_m"), unsafe { std::slice::from_raw_parts(hm.as_ptr() as *const u8, np * 2) });
            let mut hv = vec![0.0f32; nr]; em.copy_v_to_host(&mut hv);
            write_raw(&format!("l{li}.eng_v"), unsafe { std::slice::from_raw_parts(hv.as_ptr() as *const u8, nr * 4) });
            let mut hs = vec![0u32; nr]; em.copy_step_to_host(&mut hs);
            write_raw(&format!("l{li}.eng_step"), unsafe { std::slice::from_raw_parts(hs.as_ptr() as *const u8, nr * 4) });
        }

        // Patch exact entry count, sync to disk, and atomically replace target file
        use std::io::{Seek, SeekFrom};
        f.seek(SeekFrom::Start(n_entries_pos as u64)).unwrap();
        f.write_all(&n_entries.to_le_bytes()).unwrap();
        f.sync_all().unwrap();
        drop(f);
        if Path::new(path).exists() { let _ = std::fs::remove_file(path); }
        std::fs::rename(&tmp_path, path).unwrap_or_else(|e| panic!("Atomic rename '{tmp_path}' -> '{path}' failed: {e}"));
        let sz_mb = std::fs::metadata(path).map(|m| m.len() as f64 / 1048576.0).unwrap_or(0.0);
        println!("  [RESUME-CKPT] Atomic full-state snapshot saved @ step {completed_step} ({n_entries} entries, {sz_mb:.1} MiB) -> {path}");
    }

    fn load_resume_ckpt(&mut self, path: &str) -> usize {
        let mut f = File::open(path).unwrap_or_else(|e| panic!("Failed to open --resume '{path}': {e}"));
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).unwrap();
        assert_eq!(&magic, b"TSK2", "Invalid --resume magic in '{path}' (expected TSK2 full-state checkpoint; use --load-init for weights-only TSKI)");
        let mut hdr = [0u8; 28];
        f.read_exact(&mut hdr).unwrap();
        let ver = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        assert_eq!(ver, 2, "Unsupported TSK2 version {ver}");
        let completed_step = u64::from_le_bytes(hdr[4..12].try_into().unwrap()) as usize;
        self.adam_step = u64::from_le_bytes(hdr[12..20].try_into().unwrap()) as usize;
        self.sr_seed = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
        let n_entries = u32::from_le_bytes(hdr[24..28].try_into().unwrap());

        let load_gpu = |ptr: *mut c_void, expected_bytes: usize, raw: &[u8], name: &str| {
            assert_eq!(raw.len(), expected_bytes, "Byte size mismatch for '{name}': model={expected_bytes}, file={}", raw.len());
            if expected_bytes > 0 {
                unsafe { tm_h2d(ptr, raw.as_ptr() as *const c_void, expected_bytes); }
            }
        };
        let load_adam = |p: &AdamParam, field: &str, raw: &[u8], name: &str| match field {
            "w" => load_gpu(p.w.ptr as *mut c_void, p.w.bytes(), raw, name),
            "m" => load_gpu(p.m.ptr as *mut c_void, p.m.bytes(), raw, name),
            "v" => load_gpu(p.v.ptr as *mut c_void, p.v.bytes(), raw, name),
            _ => panic!("Unknown Adam field '{field}' in '{name}'"),
        };
        let load_muon = |p: &MuonParam, field: &str, raw: &[u8], name: &str| match field {
            "w" => load_gpu(p.w.ptr as *mut c_void, p.w.bytes(), raw, name),
            "mq" => load_gpu(p.m_q.ptr as *mut c_void, p.m_q.bytes(), raw, name),
            "ms" => load_gpu(p.m_s.ptr as *mut c_void, p.m_s.bytes(), raw, name),
            "vs" => load_gpu(p.v_state.ptr as *mut c_void, p.v_state.bytes(), raw, name),
            _ => panic!("Unknown Muon field '{field}' in '{name}'"),
        };
        let load_exp = |p: &MuonExpertParam, field: &str, raw: &[u8], name: &str| match field {
            "w" => match &p.weights {
                ExpertWeights::Bf16(b) => load_gpu(b.ptr as *mut c_void, b.bytes(), raw, name),
                ExpertWeights::Fp8 { w, .. } => load_gpu(w.ptr as *mut c_void, w.bytes(), raw, name),
            },
            "sc" => match &p.weights {
                ExpertWeights::Fp8 { scales, .. } => load_gpu(scales.ptr as *mut c_void, scales.bytes(), raw, name),
                _ => panic!("Unexpected FP8 scales in BF16 expert '{name}'"),
            },
            "mq" => load_gpu(p.m_q.ptr as *mut c_void, p.m_q.bytes(), raw, name),
            "ms" => load_gpu(p.m_s.ptr as *mut c_void, p.m_s.bytes(), raw, name),
            "vs" => load_gpu(p.v_state.ptr as *mut c_void, p.v_state.bytes(), raw, name),
            _ => panic!("Unknown Expert field '{field}' in '{name}'"),
        };

        for _ in 0..n_entries {
            let mut nlen_b = [0u8; 4]; f.read_exact(&mut nlen_b).unwrap();
            let nlen = u32::from_le_bytes(nlen_b) as usize;
            let mut name_b = vec![0u8; nlen]; f.read_exact(&mut name_b).unwrap();
            let name = String::from_utf8(name_b).unwrap();
            let mut blen_b = [0u8; 8]; f.read_exact(&mut blen_b).unwrap();
            let blen = u64::from_le_bytes(blen_b) as usize;
            let mut raw = vec![0u8; blen];
            f.read_exact(&mut raw).unwrap();

            let parts: Vec<&str> = name.split('.').collect();
            if parts[0].starts_with('l') && parts[0].len() >= 2 && parts[0][1..].chars().all(|c| c.is_ascii_digit()) {
                let li: usize = parts[0][1..].parse().unwrap();
                match parts[1] {
                    "n1" => load_adam(&self.layers[li].n1, parts[2], &raw, &name),
                    "n2" => load_adam(&self.layers[li].n2, parts[2], &raw, &name),
                    "wqkv" => load_muon(&self.layers[li].wqkv, parts[2], &raw, &name),
                    "wo" => load_muon(&self.layers[li].wo, parts[2], &raw, &name),
                    "v_lam" => load_adam(self.layers[li].v_lam.as_ref().unwrap(), parts[2], &raw, &name),
                    "v_gate" => load_adam(self.layers[li].v_gate.as_ref().unwrap(), parts[2], &raw, &name),
                    "k_sconv" => load_adam(self.layers[li].k_sconv.as_ref().unwrap(), parts[2], &raw, &name),
                    "v_sconv" => load_adam(self.layers[li].v_sconv.as_ref().unwrap(), parts[2], &raw, &name),
                    "o_gate" => load_adam(self.layers[li].o_gate.as_ref().unwrap(), parts[2], &raw, &name),
                    "resid_lam" => load_adam(self.layers[li].resid_lam.as_ref().unwrap(), parts[2], &raw, &name),
                    "x0_lam" => load_adam(self.layers[li].x0_lam.as_ref().unwrap(), parts[2], &raw, &name),
                    "skip_lam" => load_adam(self.layers[li].skip_lam.as_ref().unwrap(), parts[2], &raw, &name),
                    "attn_res_q" => load_adam(self.layers[li].attn_res_q.as_ref().unwrap(), parts[2], &raw, &name),
                    "w13" => load_muon(self.layers[li].w13.as_ref().unwrap(), parts[2], &raw, &name),
                    "w2" => load_muon(self.layers[li].w2.as_ref().unwrap(), parts[2], &raw, &name),
                    "sh_w13" => load_muon(self.layers[li].sh_w13.as_ref().unwrap(), parts[2], &raw, &name),
                    "sh_w2" => load_muon(self.layers[li].sh_w2.as_ref().unwrap(), parts[2], &raw, &name),
                    "router" => load_adam(self.layers[li].router.as_ref().unwrap(), parts[2], &raw, &name),
                    "expert_bias" => {
                        let eb = self.layers[li].expert_bias.as_ref().unwrap();
                        load_gpu(eb.ptr as *mut c_void, eb.bytes(), &raw, &name);
                    }
                    "exp_up" => load_exp(self.layers[li].exp_up.as_ref().unwrap(), parts[2], &raw, &name),
                    "exp_down" => load_exp(self.layers[li].exp_down.as_ref().unwrap(), parts[2], &raw, &name),
                    "eng_wk" => load_adam(&self.engrams[self.engram_at_layer[li].unwrap()].wk, parts[2], &raw, &name),
                    "eng_wv" => load_adam(&self.engrams[self.engram_at_layer[li].unwrap()].wv, parts[2], &raw, &name),
                    "eng_wconv" => load_adam(&self.engrams[self.engram_at_layer[li].unwrap()].w_conv, parts[2], &raw, &name),
                    "eng_w" => {
                        let ei = self.engram_at_layer[li].unwrap();
                        let sl = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const Bf16, raw.len() / 2) };
                        self.engrams[ei].load_table_from_host(sl);
                    }
                    "eng_m" => {
                        let ei = self.engram_at_layer[li].unwrap();
                        let sl = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const Bf16, raw.len() / 2) };
                        self.engrams[ei].load_m_from_host(sl);
                    }
                    "eng_v" => {
                        let ei = self.engram_at_layer[li].unwrap();
                        let sl = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const f32, raw.len() / 4) };
                        self.engrams[ei].load_v_from_host(sl);
                    }
                    "eng_step" => {
                        let ei = self.engram_at_layer[li].unwrap();
                        let sl = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u32, raw.len() / 4) };
                        self.engrams[ei].load_step_from_host(sl);
                    }
                    other => panic!("Unknown layer resume entry '{name}' ({other})"),
                }
            } else {
                match parts[0] {
                    "embed" => load_adam(&self.embed, parts[1], &raw, &name),
                    "lm_head" => load_adam(self.lm_head.as_ref().unwrap(), parts[1], &raw, &name),
                    "lm_bias" => load_adam(&self.lm_bias, parts[1], &raw, &name),
                    "norm_f" => load_adam(&self.norm_f, parts[1], &raw, &name),
                    "smear_w" => load_adam(self.smear_w.as_ref().unwrap(), parts[1], &raw, &name),
                    "smear_lam" => load_adam(self.smear_lam.as_ref().unwrap(), parts[1], &raw, &name),
                    "backout_lam" => load_adam(self.backout_lam.as_ref().unwrap(), parts[1], &raw, &name),
                    "mtp_proj" => load_muon(&self.mtp.as_ref().unwrap().proj, parts[1], &raw, &name),
                    "mtp_n1" => load_adam(&self.mtp.as_ref().unwrap().n1, parts[1], &raw, &name),
                    "mtp_wqkv" => load_muon(&self.mtp.as_ref().unwrap().wqkv, parts[1], &raw, &name),
                    "mtp_wo" => load_muon(&self.mtp.as_ref().unwrap().wo, parts[1], &raw, &name),
                    "mtp_n2" => load_adam(&self.mtp.as_ref().unwrap().n2, parts[1], &raw, &name),
                    "mtp_w13" => load_muon(&self.mtp.as_ref().unwrap().w13, parts[1], &raw, &name),
                    "mtp_w2" => load_muon(&self.mtp.as_ref().unwrap().w2, parts[1], &raw, &name),
                    "mtp_norm_out" => load_adam(&self.mtp.as_ref().unwrap().norm_out, parts[1], &raw, &name),
                    other => panic!("Unknown top-level resume entry '{name}' ({other})"),
                }
            }
        }
        // Refresh cached FP8/NVFP4 expert transposes after restoring FP8 weights + scales!
        if self.cfg.cache_fp8_wt || self.cfg.cache_fp4_wt {
            for l in &self.layers {
                if let Some(e) = &l.exp_up { e.refresh_wt_cache(); }
                if let Some(e) = &l.exp_down { e.refresh_wt_cache(); }
            }
        }
        unsafe { tm_sync(); }
        println!("  [RESUME-CKPT] Restored {n_entries} full-state entries @ step {completed_step} (adam_step={}, sr_seed={:#x}) from {path}", self.adam_step, self.sr_seed);
        completed_step
    }

    fn zero_adam_grads(&mut self) {
        self.embed.g.zero();
        if let Some(h) = &self.lm_head { h.g.zero(); }
        self.lm_bias.g.zero();
        self.norm_f.g.zero();
        if let Some(p) = &self.smear_w { p.g.zero(); }
        if let Some(p) = &self.smear_lam { p.g.zero(); }
        if let Some(p) = &self.backout_lam { p.g.zero(); }
        for l in &self.layers {
            l.n1.g.zero();
            l.n2.g.zero();
            if let Some(v) = &l.v_lam { v.g.zero(); }
            if let Some(v) = &l.v_gate { v.g.zero(); }
            if let Some(v) = &l.k_sconv { v.g.zero(); }
            if let Some(v) = &l.v_sconv { v.g.zero(); }
            if let Some(v) = &l.o_gate { v.g.zero(); }
            if let Some(v) = &l.resid_lam { v.g.zero(); }
            if let Some(v) = &l.x0_lam { v.g.zero(); }
            if let Some(v) = &l.skip_lam { v.g.zero(); }
            if let Some(v) = &l.attn_res_q { v.g.zero(); }
            if let Some(r) = &l.router { r.g.zero(); }
        }
        for em in &mut self.engrams {
            em.zero_grads();
        }
        if let Some(m) = &self.mtp {
            m.n1.g.zero();
            m.n2.g.zero();
            m.norm_out.g.zero();
        }
    }

    fn forward_layer(&mut self, exec_idx: usize, act_idx: usize, x_in_ptr: *const Bf16, x_out_ptr: *mut Bf16, record_moe_counts: bool) {
        let li = self.exec_layers[exec_idx];
        let cfg = &self.cfg;
        let n_tok = (cfg.mb * cfg.seq_len) as i32;
        let d = cfg.d as i32;
        let prof = cfg.profile_detail && exec_idx == 0 && self.adam_step == 1 && record_moe_counts;
        let t_f0 = if prof { unsafe { tm_sync(); } Instant::now() } else { Instant::now() };
        let (hn1_p, wqkv_p, qkv_p) = {
            let l = &self.layers[li];
            let a = &self.acts[act_idx];
            let n_unet = self.ws.dx_unet.len();
            let unet_src = if n_unet > 0 && li >= cfg.l - 1 - n_unet && li <= cfg.l - 2 {
                Some(cfg.l - 1 - li)
            } else {
                None
            };
            unsafe {
                if cfg.attn_res_block > 0 {
                    let b_sz = cfg.attn_res_block;
                    let bytes = (n_tok as usize) * cfg.d * 2;
                    if exec_idx == 0 {
                        tm_d2d(self.ws.ar_blocks[0].ptr as *mut c_void, x_in_ptr as *const c_void, bytes);
                        tm_d2d(a.x_in.ptr as *mut c_void, x_in_ptr as *const c_void, bytes);
                    } else {
                        let k_blk = exec_idx / b_sz;
                        let mut ptrs: [*const Bf16; 16] = [std::ptr::null(); 16];
                        let m: usize;
                        if exec_idx % b_sz == 0 {
                            tm_d2d(self.ws.ar_blocks[k_blk].ptr as *mut c_void, x_in_ptr as *const c_void, bytes);
                            for j in 0..=k_blk { ptrs[j] = self.ws.ar_blocks[j].ptr; }
                            m = k_blk + 1;
                        } else {
                            let prev_p = a.ar_prev.as_ref().unwrap().ptr;
                            tm_d2d(prev_p as *mut c_void, x_in_ptr as *const c_void, bytes);
                            for j in 0..=k_blk { ptrs[j] = self.ws.ar_blocks[j].ptr; }
                            ptrs[k_blk + 1] = prev_p;
                            m = k_blk + 2;
                        }
                        tm_attn_res_fwd(
                            ptrs.as_ptr(), l.attn_res_q.as_ref().unwrap().w.ptr, a.x_in.ptr,
                            a.ar_w.as_ref().unwrap().ptr, a.ar_inv.as_ref().unwrap().ptr,
                            n_tok, d, m as i32,
                        );
                    }
                } else if let Some(src) = unet_src {
                    tm_resid_x0_skip_fwd(
                        x_in_ptr, self.ws.x0.as_ref().unwrap().ptr, self.acts[src].x_in.ptr, a.x_in.ptr,
                        l.resid_lam.as_ref().unwrap().w.ptr, l.x0_lam.as_ref().unwrap().w.ptr,
                        l.skip_lam.as_ref().unwrap().w.ptr, (n_tok as i64) * (d as i64),
                    );
                } else if cfg.sota_arch {
                    tm_resid_x0_fwd(
                        x_in_ptr, self.ws.x0.as_ref().unwrap().ptr, a.x_in.ptr,
                        l.resid_lam.as_ref().unwrap().w.ptr, l.x0_lam.as_ref().unwrap().w.ptr,
                        (n_tok as i64) * (d as i64),
                    );
                } else {
                    tm_d2d(a.x_in.ptr as *mut c_void, x_in_ptr as *const c_void, (n_tok as usize) * cfg.d * 2);
                }
            }
            if let Some(ei) = self.engram_at_layer[li] {
                self.engrams[ei].forward(a.x_in.ptr, a.x_in.ptr, cfg.mb, cfg.seq_len, cfg.d);
            }
            unsafe {
                if cfg.sota_arch {
                    tm_rmsnorm_noparam_fwd(a.x_in.ptr, a.h_n1.ptr, a.n1_inv.ptr, n_tok, d);
                } else {
                    tm_rmsnorm_fwd(a.x_in.ptr, l.n1.w.ptr, a.h_n1.ptr, a.n1_inv.ptr, n_tok, d);
                }
            }
            (a.h_n1.ptr, l.wqkv.w.ptr, a.qkv.ptr)
        };
        // qkv = h_n1 @ wqkv^T (supports both MHA 3*D and GQA D + 2*kv_d!)
        let qkv_d = cfg.qkv_d() as i32;
        let kv_d = cfg.kv_d() as i32;
        let h_kv = cfg.h_kv() as i32;
        let win = cfg.layer_window(exec_idx);
        self.gemm(0, 1, n_tok, qkv_d, d, 1.0, hn1_p, d, wqkv_p, d, 0.0, qkv_p, qkv_d);
        let t_f_qkv = if prof { unsafe { tm_sync(); } t_f0.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        let t_fa0 = if prof { Instant::now() } else { t_f0 };
        let a = &mut self.acts[act_idx];
        let l = &self.layers[li];
        let v_lam_ptr = l.v_lam.as_ref().map(|p| p.w.ptr as *const Bf16).unwrap_or(std::ptr::null());
        let v_gate_ptr = l.v_gate.as_ref().map(|p| p.w.ptr as *const Bf16).unwrap_or(std::ptr::null());
        let rope_base = if cfg.sota_arch { 100000.0f32 } else { 10000.0f32 };
        let scale_mult = if cfg.sota_arch { 1.44f32 } else { 1.0f32 };
        unsafe {
            if cfg.kv_sconv > 0 {
                tm_qkv_sconv_fwd(
                    a.qkv.ptr, a.kv_raw.as_ref().unwrap().ptr,
                    l.k_sconv.as_ref().unwrap().w.ptr, l.v_sconv.as_ref().unwrap().w.ptr,
                    cfg.mb as i32, cfg.seq_len as i32, d, kv_d, cfg.kv_sconv as i32,
                );
            }
            tm_qkv_rope_qknorm_vresid_gqa_fwd(
                a.qkv.ptr, a.q.ptr, a.k.ptr, a.v.ptr, self.ws.v0.ptr, v_lam_ptr,
                a.h_n1.ptr, v_gate_ptr,
                a.q_inv.ptr, a.k_inv.ptr,
                cfg.mb as i32, cfg.h as i32, h_kv, cfg.seq_len as i32, cfg.hd as i32,
                if exec_idx == 0 { 1 } else { 0 }, cfg.qk_norm as i32, cfg.v_resid as i32, rope_base,
            );
            tm_flash_attn_gqa_swa_fwd(
                a.q.ptr, a.k.ptr, a.v.ptr, a.attn_o.ptr, a.lse.ptr,
                cfg.mb as i32, cfg.h as i32, h_kv, cfg.seq_len as i32, cfg.hd as i32, scale_mult, win,
            );
            if let Some(og) = &l.o_gate {
                tm_attn_ogate_fwd(a.attn_o.ptr, a.h_n1.ptr, og.w.ptr, n_tok, cfg.h as i32, cfg.hd as i32);
            }
        }
        let t_f_fa = if prof { unsafe { tm_sync(); } t_fa0.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        // x_mid = x_in + attn_o @ wo^T
        let a_ptr = self.acts[act_idx].attn_o.ptr;
        let wo_ptr = self.layers[li].wo.w.ptr;
        let xmid_ptr = self.acts[act_idx].x_mid.ptr;
        let xin_ptr = self.acts[act_idx].x_in.ptr;
        self.gemm(0, 1, n_tok, d, d, 1.0, a_ptr, d, wo_ptr, d, 0.0, self.ws.tmp1.ptr, d);
        unsafe {
            tm_add_bf16(xin_ptr, self.ws.tmp1.ptr, xmid_ptr, (n_tok as i64) * (d as i64));
            if cfg.sota_arch {
                tm_rmsnorm_noparam_fwd(xmid_ptr, self.acts[act_idx].h_n2.ptr, self.acts[act_idx].n2_inv.ptr, n_tok, d);
            } else {
                tm_rmsnorm_fwd(xmid_ptr, self.layers[li].n2.w.ptr, self.acts[act_idx].h_n2.ptr, self.acts[act_idx].n2_inv.ptr, n_tok, d);
            }
        }
        let t_f_attn = if prof { unsafe { tm_sync(); } t_f0.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        if prof {
            println!("    [L0 FWD attn split] qkv={:.2}ms | rope+fa={:.2}ms ({:.1}ms x24) | wo+norm={:.2}ms",
                t_f_qkv, t_f_fa, t_f_fa * cfg.l as f64, t_f_attn - t_f_qkv - t_f_fa);
        }
        let t_f1 = if prof { Instant::now() } else { t_f0 };

        if cfg.n_experts == 0 {
            let d_ff = cfg.d_ff as i32;
            let hn2 = self.acts[act_idx].h_n2.ptr;
            let gu = self.acts[act_idx].gu.ptr;
            let w13 = self.layers[li].w13.as_ref().unwrap().w.ptr;
            let w2 = self.layers[li].w2.as_ref().unwrap().w.ptr;
            if cfg.relu2 {
                // ReLU^2 MLP: 2 GEMMs, recomputes z_ff in shared ws.dz_ff (saves 100% per-layer z_ff VRAM!)
                self.gemm(0, 1, n_tok, d_ff, d, 1.0, hn2, d, w13, d, 0.0, gu, d_ff);
                unsafe { tm_relu2_fwd(gu, self.ws.dz_ff.ptr, (n_tok as i64) * (d_ff as i64)); }
                self.gemm(0, 1, n_tok, d, d_ff, 1.0, self.ws.dz_ff.ptr, d_ff, w2, d_ff, 0.0, self.ws.tmp1.ptr, d);
            } else {
                let zff = self.acts[act_idx].z_ff.ptr;
                self.gemm(0, 1, n_tok, 2 * d_ff, d, 1.0, hn2, d, w13, d, 0.0, gu, 2 * d_ff);
                unsafe { tm_swiglu_fwd(gu, zff, n_tok, d_ff); }
                self.gemm(0, 1, n_tok, d, d_ff, 1.0, zff, d_ff, w2, d_ff, 0.0, self.ws.tmp1.ptr, d);
            }
            unsafe { tm_add_bf16(xmid_ptr, self.ws.tmp1.ptr, x_out_ptr, (n_tok as i64) * (d as i64)); }
        } else {
            // Shared expert
            let ds = cfg.d_shared as i32;
            let hn2 = self.acts[act_idx].h_n2.ptr;
            let gu = self.acts[act_idx].gu.ptr;
            let zff = self.acts[act_idx].z_ff.ptr;
            let sh13 = self.layers[li].sh_w13.as_ref().unwrap().w.ptr;
            let sh2 = self.layers[li].sh_w2.as_ref().unwrap().w.ptr;
            self.gemm(0, 1, n_tok, 2 * ds, d, 1.0, hn2, d, sh13, d, 0.0, gu, 2 * ds);
            unsafe { tm_swiglu_fwd(gu, zff, n_tok, ds); }
            self.gemm(0, 1, n_tok, d, ds, 1.0, zff, ds, sh2, ds, 0.0, self.ws.tmp1.ptr, d);
            let t_f_sh = if prof { unsafe { tm_sync(); } t_f1.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
            let t_f2 = if prof { Instant::now() } else { t_f0 };

            // Router logits [n_tok, E] in FP32 + 16-aligned padded routing (1 single D2H transfer!)
            let e_cnt = cfg.n_experts as i32;
            let k_top = cfg.top_k as i32;
            let r_w = self.layers[li].router.as_ref().unwrap().w.ptr;
            let r_log = self.acts[act_idx].router_logits.as_ref().unwrap().ptr;
            let align = if cfg.fp8_experts || cfg.nvfp4_experts { 16 } else { 1 };
            let n_pad_cap = self.acts[act_idx].n_pad_cap as i32;
            unsafe {
                tm_gemm_bf16_to_f32(0, 1, n_tok, e_cnt, d, 1.0, hn2, d, r_w, d, 0.0, r_log, e_cnt);
                let a = &self.acts[act_idx];
                let l = &self.layers[li];
                tm_moe_route_fwd_pad(
                    r_log, l.expert_bias.as_ref().unwrap().ptr,
                    a.topk_idx.as_ref().unwrap().ptr, a.topk_gates.as_ref().unwrap().ptr,
                    a.raw_scores.as_ref().unwrap().ptr, a.meta_2e.as_ref().unwrap().ptr,
                    a.cursors.as_ref().unwrap().ptr, l.step_counts.as_ref().unwrap().ptr,
                    a.sorted_toks.as_ref().unwrap().ptr, a.sorted_slot.as_ref().unwrap().ptr,
                    a.sorted_gates.as_ref().unwrap().ptr, a.tok_to_pos.as_ref().unwrap().ptr,
                    n_tok, e_cnt, k_top, align, n_pad_cap, record_moe_counts as i32,
                );
            }
            // Single D2H copy of [counts[0..E], pad_offs[0..E]] (~256-512 bytes)
            let n_pad = {
                let a = &mut self.acts[act_idx];
                a.meta_2e.as_ref().unwrap().copy_to_host(&mut a.meta_host);
                let np = a.meta_host[2 * cfg.n_experts - 1] as usize;
                a.n_pad_cur = np;
                np
            };
            let t_f_rt = if prof { unsafe { tm_sync(); } t_f2.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
            let t_f3 = if prof { Instant::now() } else { t_f0 };
            let d_exp = cfg.d_exp as i32;
            let up_mult = if cfg.relu2 { 1usize } else { 2usize };
            let up_rows = (up_mult * cfg.d_exp) as i32;
            let gu_e_p = self.acts[act_idx].gu_exp.as_ref().unwrap().ptr;
            let y_e_p = self.acts[act_idx].y_exp.as_ref().unwrap().ptr;
            let up_elems = (up_mult * cfg.d_exp) * cfg.d;
            let dn_elems = cfg.d * cfg.d_exp;

            if cfg.nvfp4_experts {
                // 8-STREAM CONCURRENT GROUPED BLACKWELL NVFP4 FORWARD (zero z_in_fp8/h_fp8 act buffers!)
                let stage = self.ws.moe_bf16_stage.as_ref().unwrap().ptr;
                let stoks = self.acts[act_idx].sorted_toks.as_ref().unwrap().ptr;
                let pad_offs_ptr = self.acts[act_idx].meta_host[cfg.n_experts..].as_ptr();
                unsafe {
                    tm_moe_gather_bf16_pad(hn2, stoks, stage, n_pad as i32, d);
                    if let ExpertWeights::Fp8 { w, fp4_cache, scales, .. } = &self.layers[li].exp_up.as_ref().unwrap().weights {
                        let (wf4, sfw) = fp4_cache.as_ref().map(|c| (c.w_fp4.ptr as *const u8, c.sf_w.ptr as *const u8))
                            .unwrap_or((std::ptr::null(), std::ptr::null()));
                        let rc = tm_moe_nvfp4_fwd_group(
                            e_cnt, pad_offs_ptr, up_rows, d,
                            stage, w.ptr, wf4, sfw, scales.ptr, gu_e_p,
                        );
                        assert_eq!(rc, 0, "tm_moe_nvfp4_fwd_group up failed (rc={rc})");
                    }
                    if cfg.relu2 {
                        tm_relu2_fwd(gu_e_p, stage, (n_pad * cfg.d_exp) as i64);
                    } else {
                        tm_swiglu_fwd(gu_e_p, stage, n_pad as i32, d_exp);
                    }
                    if let ExpertWeights::Fp8 { w, fp4_cache, scales, .. } = &self.layers[li].exp_down.as_ref().unwrap().weights {
                        let (wf4, sfw) = fp4_cache.as_ref().map(|c| (c.w_fp4.ptr as *const u8, c.sf_w.ptr as *const u8))
                            .unwrap_or((std::ptr::null(), std::ptr::null()));
                        let rc = tm_moe_nvfp4_fwd_group(
                            e_cnt, pad_offs_ptr, d, d_exp,
                            stage, w.ptr, wf4, sfw, scales.ptr, y_e_p,
                        );
                        assert_eq!(rc, 0, "tm_moe_nvfp4_fwd_group down failed (rc={rc})");
                    }
                }
                if prof {
                    unsafe { tm_sync(); }
                    let t_f_exp = t_f3.elapsed().as_secs_f64() * 1e3;
                    println!("    [L0 FWD detail x{}L] attn={:.2}ms ({:.1}ms) | shared={:.2}ms ({:.1}ms) | route={:.2}ms ({:.1}ms) | exp_nvfp4={:.2}ms ({:.1}ms)",
                        cfg.l, t_f_attn, t_f_attn*cfg.l as f64, t_f_sh, t_f_sh*cfg.l as f64, t_f_rt, t_f_rt*cfg.l as f64, t_f_exp, t_f_exp*cfg.l as f64);
                }
            } else if cfg.fp8_experts {
                // 8-STREAM CONCURRENT GROUPED FP8 FORWARD (1 single C++ call for all E experts!)
                let stage = self.ws.moe_bf16_stage.as_ref().unwrap().ptr;
                let z_fp8 = self.acts[act_idx].z_in_fp8.as_ref().unwrap().ptr;
                let z_s3 = self.acts[act_idx].z_in_s3.as_ref().unwrap().ptr;
                let h_fp8 = self.acts[act_idx].h_fp8.as_ref().unwrap().ptr;
                let h_s3 = self.acts[act_idx].h_s3.as_ref().unwrap().ptr;
                let stoks = self.acts[act_idx].sorted_toks.as_ref().unwrap().ptr;
                let pad_offs_ptr = self.acts[act_idx].meta_host[cfg.n_experts..].as_ptr();
                unsafe {
                    tm_moe_gather_bf16_pad(hn2, stoks, stage, n_pad as i32, d);
                    tm_quant_bf16_to_fp8(stage, z_fp8, z_s3, (n_pad * cfg.d) as i64);
                    if let ExpertWeights::Fp8 { w, scales, .. } = &self.layers[li].exp_up.as_ref().unwrap().weights {
                        let rc = tm_moe_fp8_fwd_group(
                            e_cnt, pad_offs_ptr, up_rows, d,
                            z_fp8, z_s3.add(1), w.ptr, scales.ptr, gu_e_p,
                        );
                        assert_eq!(rc, 0, "tm_moe_fp8_fwd_group up failed (rc={rc})");
                    }
                    if cfg.relu2 {
                        tm_relu2_fwd(gu_e_p, stage, (n_pad * cfg.d_exp) as i64);
                    } else {
                        tm_swiglu_fwd(gu_e_p, stage, n_pad as i32, d_exp);
                    }
                    tm_quant_bf16_to_fp8(stage, h_fp8, h_s3, (n_pad * cfg.d_exp) as i64);
                    if let ExpertWeights::Fp8 { w, scales, .. } = &self.layers[li].exp_down.as_ref().unwrap().weights {
                        let rc = tm_moe_fp8_fwd_group(
                            e_cnt, pad_offs_ptr, d, d_exp,
                            h_fp8, h_s3.add(1), w.ptr, scales.ptr, y_e_p,
                        );
                        assert_eq!(rc, 0, "tm_moe_fp8_fwd_group down failed (rc={rc})");
                    }
                }
                if prof {
                    unsafe { tm_sync(); }
                    let t_f_exp = t_f3.elapsed().as_secs_f64() * 1e3;
                    println!("    [L0 FWD detail x{}L] attn={:.2}ms ({:.1}ms) | shared={:.2}ms ({:.1}ms) | route={:.2}ms ({:.1}ms) | exp_fp8={:.2}ms ({:.1}ms)",
                        cfg.l, t_f_attn, t_f_attn*cfg.l as f64, t_f_sh, t_f_sh*cfg.l as f64, t_f_rt, t_f_rt*cfg.l as f64, t_f_exp, t_f_exp*cfg.l as f64);
                }
            } else {
                let z_in_p = self.acts[act_idx].z_in_exp.as_ref().unwrap().ptr;
                let h_e_p = self.acts[act_idx].h_exp.as_ref().unwrap().ptr;
                let stoks = self.acts[act_idx].sorted_toks.as_ref().unwrap().ptr;
                unsafe { tm_moe_gather_bf16_pad(hn2, stoks, z_in_p, n_pad as i32, d); }
                let mut start_e = 0usize;
                for e in 0..cfg.n_experts {
                    let end_e = self.acts[act_idx].meta_host[cfg.n_experts + e] as usize;
                    let c = (end_e - start_e) as i32;
                    if c > 0 {
                        if let ExpertWeights::Bf16(w) = &self.layers[li].exp_up.as_ref().unwrap().weights {
                            unsafe {
                                tm_gemm_bf16(0, 1, c, up_rows, d, 1.0,
                                    z_in_p.add(start_e * cfg.d), d, w.ptr.add(e * up_elems), d,
                                    0.0, gu_e_p.add(start_e * up_mult * cfg.d_exp), up_rows);
                            }
                        }
                    }
                    start_e = end_e;
                }
                unsafe {
                    if cfg.relu2 {
                        tm_relu2_fwd(gu_e_p, h_e_p, (n_pad * cfg.d_exp) as i64);
                    } else {
                        tm_swiglu_fwd(gu_e_p, h_e_p, n_pad as i32, d_exp);
                    }
                }
                let mut start_e = 0usize;
                for e in 0..cfg.n_experts {
                    let end_e = self.acts[act_idx].meta_host[cfg.n_experts + e] as usize;
                    let c = (end_e - start_e) as i32;
                    if c > 0 {
                        if let ExpertWeights::Bf16(w) = &self.layers[li].exp_down.as_ref().unwrap().weights {
                            unsafe {
                                tm_gemm_bf16(0, 1, c, d, d_exp, 1.0,
                                    h_e_p.add(start_e * cfg.d_exp), d_exp, w.ptr.add(e * dn_elems), d_exp,
                                    0.0, y_e_p.add(start_e * cfg.d), d);
                            }
                        }
                    }
                    start_e = end_e;
                }
            }
            // ZERO-ATOMIC token-parallel scatter-add directly onto shared expert output (ws.tmp1) + residual!
            unsafe {
                let a = &self.acts[act_idx];
                tm_moe_scatter_add_tok(
                    y_e_p, a.tok_to_pos.as_ref().unwrap().ptr, a.topk_gates.as_ref().unwrap().ptr,
                    self.ws.tmp1.ptr, n_tok, k_top, d,
                );
                tm_add_bf16(xmid_ptr, self.ws.tmp1.ptr, x_out_ptr, (n_tok as i64) * (d as i64));
            }
        }
    }

    #[inline]
    fn accum_muon_grad(&mut self, mp_mq: *mut i8, mp_ms: *mut Bf16, n: usize, is_first: bool) {
        let seed = self.next_seed();
        unsafe {
            tm_muon_accum_q8(
                self.ws.dw_scratch.ptr, mp_mq, mp_ms, n as i64,
                self.cfg.muon_beta, is_first as i32, self.cfg.momentum_sr as i32, seed,
            );
        }
    }

    fn backward_layer(&mut self, exec_idx: usize, is_first: bool) {
        let li = self.exec_layers[exec_idx];
        let n_exec = self.exec_layers.len();
        let prof = self.cfg.profile_detail && exec_idx == 0 && self.adam_step == 1;
        let t_b0 = if prof { unsafe { tm_sync(); } Instant::now() } else { Instant::now() };
        let ckpt_n = self.cfg.ckpt_layers.unwrap_or(if self.cfg.grad_ckpt { n_exec } else { 0 });
        let act_idx = if exec_idx < ckpt_n {
            // Recompute this execution step's activations inside acts[0] from ckpt_x_in[exec_idx]!
            let xin = self.ckpt_x_in[exec_idx].ptr;
            let xout_dummy = self.ws.x_cur.ptr;
            self.forward_layer(exec_idx, 0, xin, xout_dummy, false);
            0
        } else if ckpt_n > 0 {
            1 + (exec_idx - ckpt_n)
        } else {
            exec_idx
        };
        let t_b_re = if prof { unsafe { tm_sync(); } t_b0.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        let t_b1 = if prof { Instant::now() } else { t_b0 };
        let cfg = self.cfg.clone();
        let n_tok = (cfg.mb * cfg.seq_len) as i32;
        let d = cfg.d as i32;

        // dx currently holds d(x_out) -> split to residual (stays in ws.dx) + FFN branch!
        if cfg.n_experts == 0 {
            let d_ff = cfg.d_ff as i32;
            let gu = self.acts[act_idx].gu.ptr;
            let hn2 = self.acts[act_idx].h_n2.ptr;
            let w2_ptr = self.layers[li].w2.as_ref().unwrap().w.ptr;
            let w13_ptr = self.layers[li].w13.as_ref().unwrap().w.ptr;
            if cfg.relu2 {
                // Recompute z_ff = relu2(gu) in shared ws.dz_ff -> paired (dW2, dz_ff) with dw_first=true so z_ff isn't clobbered!
                unsafe { tm_relu2_fwd(gu, self.ws.dz_ff.ptr, (n_tok as i64) * (d_ff as i64)); }
                self.gemm_bwd_pair(n_tok, d, d_ff, self.ws.dx.ptr, w2_ptr, self.ws.dz_ff.ptr, self.ws.dz_ff.ptr, self.ws.dw_scratch.ptr, true);
                let (mq, ms, n) = {
                    let p = self.layers[li].w2.as_ref().unwrap();
                    (p.m_q.ptr, p.m_s.ptr, p.numel())
                };
                self.accum_muon_grad(mq, ms, n, is_first);
                unsafe { tm_relu2_bwd(self.ws.dz_ff.ptr, gu, self.ws.dgu.ptr, (n_tok as i64) * (d_ff as i64)); }
                self.gemm_bwd_pair(n_tok, d_ff, d, self.ws.dgu.ptr, w13_ptr, hn2, self.ws.tmp1.ptr, self.ws.dw_scratch.ptr, false);
                let (mq, ms, n) = {
                    let p = self.layers[li].w13.as_ref().unwrap();
                    (p.m_q.ptr, p.m_s.ptr, p.numel())
                };
                self.accum_muon_grad(mq, ms, n, is_first);
            } else {
                let zff = self.acts[act_idx].z_ff.ptr;
                self.gemm_bwd_pair(n_tok, d, d_ff, self.ws.dx.ptr, w2_ptr, zff, self.ws.dz_ff.ptr, self.ws.dw_scratch.ptr, false);
                let (mq, ms, n) = {
                    let p = self.layers[li].w2.as_ref().unwrap();
                    (p.m_q.ptr, p.m_s.ptr, p.numel())
                };
                self.accum_muon_grad(mq, ms, n, is_first);

                unsafe { tm_swiglu_bwd(self.ws.dz_ff.ptr, gu, self.ws.dgu.ptr, n_tok, d_ff); }
                self.gemm_bwd_pair(n_tok, 2 * d_ff, d, self.ws.dgu.ptr, w13_ptr, hn2, self.ws.tmp1.ptr, self.ws.dw_scratch.ptr, false);
                let (mq, ms, n) = {
                    let p = self.layers[li].w13.as_ref().unwrap();
                    (p.m_q.ptr, p.m_s.ptr, p.numel())
                };
                self.accum_muon_grad(mq, ms, n, is_first);
            }
        } else {
            // Shared expert backward
            let ds = cfg.d_shared as i32;
            let zff = self.acts[act_idx].z_ff.ptr;
            let gu = self.acts[act_idx].gu.ptr;
            let hn2 = self.acts[act_idx].h_n2.ptr;
            let sh2_ptr = self.layers[li].sh_w2.as_ref().unwrap().w.ptr;
            let sh13_ptr = self.layers[li].sh_w13.as_ref().unwrap().w.ptr;
            self.gemm(0, 0, n_tok, ds, d, 1.0, self.ws.dx.ptr, d, sh2_ptr, ds, 0.0, self.ws.dz_ff.ptr, ds);
            self.gemm(1, 0, d, ds, n_tok, 1.0, self.ws.dx.ptr, d, zff, ds, 0.0, self.ws.dw_scratch.ptr, ds);
            let (mq, ms, n) = { let p = self.layers[li].sh_w2.as_ref().unwrap(); (p.m_q.ptr, p.m_s.ptr, p.numel()) };
            self.accum_muon_grad(mq, ms, n, is_first);
            unsafe { tm_swiglu_bwd(self.ws.dz_ff.ptr, gu, self.ws.dgu.ptr, n_tok, ds); }
            self.gemm(0, 0, n_tok, d, 2 * ds, 1.0, self.ws.dgu.ptr, 2 * ds, sh13_ptr, d, 0.0, self.ws.tmp1.ptr, d);
            self.gemm(1, 0, 2 * ds, d, n_tok, 1.0, self.ws.dgu.ptr, 2 * ds, hn2, d, 0.0, self.ws.dw_scratch.ptr, d);
            let (mq, ms, n) = { let p = self.layers[li].sh_w13.as_ref().unwrap(); (p.m_q.ptr, p.m_s.ptr, p.numel()) };
            self.accum_muon_grad(mq, ms, n, is_first);
            let t_b_sh = if prof { unsafe { tm_sync(); } t_b1.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
            let t_b2 = if prof { Instant::now() } else { t_b0 };

            // Routed experts backward!
            let d_exp = cfg.d_exp as i32;
            let n_pad = self.acts[act_idx].n_pad_cur;
            let dy_e = self.ws.dy_exp.as_ref().unwrap().ptr;
            let dh_e = self.ws.dh_exp.as_ref().unwrap().ptr;
            let dgu_e = self.ws.dgu_exp.as_ref().unwrap().ptr;
            let dx_e = self.ws.dx_exp.as_ref().unwrap().ptr;
            let gu_e = self.acts[act_idx].gu_exp.as_ref().unwrap().ptr;
            let y_e = self.acts[act_idx].y_exp.as_ref().unwrap().ptr;

            unsafe {
                let a = &self.acts[act_idx];
                tm_moe_scatter_bwd_pad(
                    self.ws.dx.ptr, y_e,
                    a.sorted_toks.as_ref().unwrap().ptr, a.sorted_slot.as_ref().unwrap().ptr,
                    a.sorted_gates.as_ref().unwrap().ptr, dy_e, self.ws.d_topk_gates.as_ref().unwrap().ptr,
                    n_pad as i32, d,
                );
            }
            let up_mult = if cfg.relu2 { 1usize } else { 2usize };
            let up_rows = (up_mult * cfg.d_exp) as i32;
            let dn_elems = cfg.d * cfg.d_exp;
            let up_elems = (up_mult * cfg.d_exp) * cfg.d;

            if cfg.nvfp4_experts {
                // 8-STREAM CONCURRENT GROUPED BLACKWELL NVFP4 BACKWARD (recomputes h & z_in cleanly into stage!)
                let stage = self.ws.moe_bf16_stage.as_ref().unwrap().ptr;
                let stoks = self.acts[act_idx].sorted_toks.as_ref().unwrap().ptr;
                let pad_offs_ptr = self.acts[act_idx].meta_host[cfg.n_experts..].as_ptr();
                let seed_dn = self.next_seed();
                let seed_up = self.next_seed();
                let is_first_exp = (is_first && cfg.dion_div <= 1) as i32;
                unsafe {
                    // 1. Recompute clean BF16 h_exp into stage, run exp_down NVFP4 bwd (dX + RHT/SR dW + int8 fold)
                    if cfg.relu2 {
                        tm_relu2_fwd(gu_e, stage, (n_pad * cfg.d_exp) as i64);
                    } else {
                        tm_swiglu_fwd(gu_e, stage, n_pad as i32, d_exp);
                    }
                    let ep_dn = self.layers[li].exp_down.as_ref().unwrap();
                    if let ExpertWeights::Fp8 { w, fp4_cache, scales, .. } = &ep_dn.weights {
                        let (wtf4, sfwt) = fp4_cache.as_ref().map(|c| (c.wt_fp4.ptr as *const u8, c.sf_wt.ptr as *const u8))
                            .unwrap_or((std::ptr::null(), std::ptr::null()));
                        let rc = tm_moe_nvfp4_bwd_group(
                            cfg.n_experts as i32, pad_offs_ptr, d, d_exp,
                            dy_e, stage, w.ptr, wtf4, sfwt, scales.ptr,
                            dh_e, ep_dn.m_q.ptr, ep_dn.m_s.ptr,
                            cfg.muon_beta, is_first_exp, cfg.momentum_sr as i32, seed_dn,
                        );
                        assert_eq!(rc, 0, "tm_moe_nvfp4_bwd_group down failed (rc={rc})");
                    }
                    // 2. Nonlinearity backward -> dgu_e
                    if cfg.relu2 {
                        tm_relu2_bwd(dh_e, gu_e, dgu_e, (n_pad * cfg.d_exp) as i64);
                    } else {
                        tm_swiglu_bwd(dh_e, gu_e, dgu_e, n_pad as i32, d_exp);
                    }
                    // 3. Re-gather clean BF16 z_in into stage, run exp_up NVFP4 bwd
                    tm_moe_gather_bf16_pad(hn2, stoks, stage, n_pad as i32, d);
                    let ep_up = self.layers[li].exp_up.as_ref().unwrap();
                    if let ExpertWeights::Fp8 { w, fp4_cache, scales, .. } = &ep_up.weights {
                        let (wtf4, sfwt) = fp4_cache.as_ref().map(|c| (c.wt_fp4.ptr as *const u8, c.sf_wt.ptr as *const u8))
                            .unwrap_or((std::ptr::null(), std::ptr::null()));
                        let rc = tm_moe_nvfp4_bwd_group(
                            cfg.n_experts as i32, pad_offs_ptr, up_rows, d,
                            dgu_e, stage, w.ptr, wtf4, sfwt, scales.ptr,
                            dx_e, ep_up.m_q.ptr, ep_up.m_s.ptr,
                            cfg.muon_beta, is_first_exp, cfg.momentum_sr as i32, seed_up,
                        );
                        assert_eq!(rc, 0, "tm_moe_nvfp4_bwd_group up failed (rc={rc})");
                    }
                }
                if prof {
                    unsafe { tm_sync(); }
                    let t_b_exp = t_b2.elapsed().as_secs_f64() * 1e3;
                    println!("    [L0 BWD detail x{}L] recompute={:.2}ms ({:.1}ms) | shared_bwd={:.2}ms ({:.1}ms) | exp_nvfp4_bwd={:.2}ms ({:.1}ms)",
                        cfg.l, t_b_re, t_b_re*cfg.l as f64, t_b_sh, t_b_sh*cfg.l as f64, t_b_exp, t_b_exp*cfg.l as f64);
                }
            } else if cfg.fp8_experts {
                // 8-STREAM CONCURRENT GROUPED FP8 BACKWARD (dX + dW + Zero-G accum_q8 across 8 streams in 1 call!)
                let dy_fp8 = self.ws.moe_fp8_dy.as_ref().unwrap().ptr;
                let dy_s3 = self.ws.moe_s3_dy.as_ref().unwrap().ptr;
                let dgu_fp8 = self.ws.moe_fp8_dgu.as_ref().unwrap().ptr;
                let dgu_s3 = self.ws.moe_s3_dgu.as_ref().unwrap().ptr;
                let h_fp8 = self.acts[act_idx].h_fp8.as_ref().unwrap().ptr;
                let h_s3 = self.acts[act_idx].h_s3.as_ref().unwrap().ptr;
                let z_fp8 = self.acts[act_idx].z_in_fp8.as_ref().unwrap().ptr;
                let z_s3 = self.acts[act_idx].z_in_s3.as_ref().unwrap().ptr;
                let pad_offs_ptr = self.acts[act_idx].meta_host[cfg.n_experts..].as_ptr();
                let seed_dn = self.next_seed();
                let seed_up = self.next_seed();
                unsafe {
                    tm_quant_bf16_to_fp8(dy_e, dy_fp8, dy_s3, (n_pad * cfg.d) as i64);
                    let is_first_exp = (is_first && cfg.dion_div <= 1) as i32;
                    let ep_dn = self.layers[li].exp_down.as_ref().unwrap();
                    if let ExpertWeights::Fp8 { w, w_t, scales, .. } = &ep_dn.weights {
                        let wt_ptr = w_t.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                        let rc = tm_moe_fp8_bwd_group(
                            cfg.n_experts as i32, pad_offs_ptr, d, d_exp,
                            dy_fp8, dy_s3.add(1), h_fp8, h_s3.add(1), w.ptr, wt_ptr, scales.ptr,
                            dh_e, ep_dn.m_q.ptr, ep_dn.m_s.ptr,
                            cfg.muon_beta, is_first_exp, cfg.momentum_sr as i32, seed_dn,
                        );
                        assert_eq!(rc, 0, "tm_moe_fp8_bwd_group down failed (rc={rc})");
                    }
                    if cfg.relu2 {
                        tm_relu2_bwd(dh_e, gu_e, dgu_e, (n_pad * cfg.d_exp) as i64);
                    } else {
                        tm_swiglu_bwd(dh_e, gu_e, dgu_e, n_pad as i32, d_exp);
                    }
                    tm_quant_bf16_to_fp8(dgu_e, dgu_fp8, dgu_s3, (n_pad * up_mult * cfg.d_exp) as i64);
                    let ep_up = self.layers[li].exp_up.as_ref().unwrap();
                    if let ExpertWeights::Fp8 { w, w_t, scales, .. } = &ep_up.weights {
                        let wt_ptr = w_t.as_ref().map(|b| b.ptr as *const u8).unwrap_or(std::ptr::null());
                        let rc = tm_moe_fp8_bwd_group(
                            cfg.n_experts as i32, pad_offs_ptr, up_rows, d,
                            dgu_fp8, dgu_s3.add(1), z_fp8, z_s3.add(1), w.ptr, wt_ptr, scales.ptr,
                            dx_e, ep_up.m_q.ptr, ep_up.m_s.ptr,
                            cfg.muon_beta, is_first_exp, cfg.momentum_sr as i32, seed_up,
                        );
                        assert_eq!(rc, 0, "tm_moe_fp8_bwd_group up failed (rc={rc})");
                    }
                }
                if prof {
                    unsafe { tm_sync(); }
                    let t_b_exp = t_b2.elapsed().as_secs_f64() * 1e3;
                    println!("    [L0 BWD detail x{}L] recompute={:.2}ms ({:.1}ms) | shared_bwd={:.2}ms ({:.1}ms) | exp_fp8_bwd={:.2}ms ({:.1}ms)",
                        cfg.l, t_b_re, t_b_re*cfg.l as f64, t_b_sh, t_b_sh*cfg.l as f64, t_b_exp, t_b_exp*cfg.l as f64);
                }
            } else {
                let is_first_exp = is_first && cfg.dion_div <= 1;
                let z_in_e = self.acts[act_idx].z_in_exp.as_ref().unwrap().ptr;
                let h_e = self.acts[act_idx].h_exp.as_ref().unwrap().ptr;
                let mut start_e = 0usize;
                for e in 0..cfg.n_experts {
                    let end_e = self.acts[act_idx].meta_host[cfg.n_experts + e] as usize;
                    let c = (end_e - start_e) as i32;
                    if c == 0 {
                        if is_first_exp {
                            unsafe { tm_memset_zero(self.ws.dw_scratch.ptr as *mut c_void, dn_elems * 2); }
                            let (mq, ms) = {
                                let p = self.layers[li].exp_down.as_ref().unwrap();
                                unsafe { (p.m_q.ptr.add(e * dn_elems), p.m_s.ptr.add((e * dn_elems) / 128)) }
                            };
                            self.accum_muon_grad(mq, ms, dn_elems, true);
                        }
                        continue;
                    }
                    if let ExpertWeights::Bf16(w) = &self.layers[li].exp_down.as_ref().unwrap().weights {
                        unsafe {
                            tm_gemm_bf16(0, 0, c, d_exp, d, 1.0, dy_e.add(start_e * cfg.d), d,
                                w.ptr.add(e * dn_elems), d_exp, 0.0, dh_e.add(start_e * cfg.d_exp), d_exp);
                            tm_gemm_bf16(1, 0, d, d_exp, c, 1.0, dy_e.add(start_e * cfg.d), d,
                                h_e.add(start_e * cfg.d_exp), d_exp, 0.0, self.ws.dw_scratch.ptr, d_exp);
                        }
                    }
                    let (mq, ms) = {
                        let p = self.layers[li].exp_down.as_ref().unwrap();
                        unsafe { (p.m_q.ptr.add(e * dn_elems), p.m_s.ptr.add((e * dn_elems) / 128)) }
                    };
                    self.accum_muon_grad(mq, ms, dn_elems, is_first_exp);
                    start_e = end_e;
                }
                unsafe {
                    if cfg.relu2 {
                        tm_relu2_bwd(dh_e, gu_e, dgu_e, (n_pad * cfg.d_exp) as i64);
                    } else {
                        tm_swiglu_bwd(dh_e, gu_e, dgu_e, n_pad as i32, d_exp);
                    }
                }
                let mut start_e = 0usize;
                for e in 0..cfg.n_experts {
                    let end_e = self.acts[act_idx].meta_host[cfg.n_experts + e] as usize;
                    let c = (end_e - start_e) as i32;
                    if c == 0 {
                        if is_first_exp {
                            unsafe { tm_memset_zero(self.ws.dw_scratch.ptr as *mut c_void, up_elems * 2); }
                            let (mq, ms) = {
                                let p = self.layers[li].exp_up.as_ref().unwrap();
                                unsafe { (p.m_q.ptr.add(e * up_elems), p.m_s.ptr.add((e * up_elems) / 128)) }
                            };
                            self.accum_muon_grad(mq, ms, up_elems, true);
                        }
                        continue;
                    }
                    if let ExpertWeights::Bf16(w) = &self.layers[li].exp_up.as_ref().unwrap().weights {
                        unsafe {
                            tm_gemm_bf16(0, 0, c, d, up_rows, 1.0, dgu_e.add(start_e * up_mult * cfg.d_exp), up_rows,
                                w.ptr.add(e * up_elems), d, 0.0, dx_e.add(start_e * cfg.d), d);
                            tm_gemm_bf16(1, 0, up_rows, d, c, 1.0, dgu_e.add(start_e * up_mult * cfg.d_exp), up_rows,
                                z_in_e.add(start_e * cfg.d), d, 0.0, self.ws.dw_scratch.ptr, d);
                        }
                    }
                    let (mq, ms) = {
                        let p = self.layers[li].exp_up.as_ref().unwrap();
                        unsafe { (p.m_q.ptr.add(e * up_elems), p.m_s.ptr.add((e * up_elems) / 128)) }
                    };
                    self.accum_muon_grad(mq, ms, up_elems, is_first_exp);
                    start_e = end_e;
                }
            }

            // ZERO-ATOMIC token-parallel gather backward + router backward!
            unsafe {
                let a = &self.acts[act_idx];
                let e_cnt = cfg.n_experts as i32;
                let k_top = cfg.top_k as i32;
                tm_moe_gather_bwd_tok(dx_e, a.tok_to_pos.as_ref().unwrap().ptr, self.ws.tmp1.ptr, n_tok, k_top, d);
                let dlog = self.ws.d_router_logits.as_ref().unwrap().ptr;
                tm_moe_router_bwd(
                    a.topk_idx.as_ref().unwrap().ptr, a.raw_scores.as_ref().unwrap().ptr,
                    a.topk_gates.as_ref().unwrap().ptr, self.ws.d_topk_gates.as_ref().unwrap().ptr,
                    dlog, n_tok, e_cnt, k_top,
                );
                let r = self.layers[li].router.as_ref().unwrap();
                tm_gemm_bf16_to_f32(1, 0, e_cnt, d, n_tok, 1.0, dlog, e_cnt, hn2, d, 1.0, r.g.ptr, d);
                tm_gemm_bf16(0, 0, n_tok, d, e_cnt, 1.0, dlog, e_cnt, r.w.ptr, d, 1.0, self.ws.tmp1.ptr, d);
            }
        }

        // RMSNorm2 backward: adds into ws.dx (so ws.dx now holds d(x_mid)!)
        let t_b3 = if prof { unsafe { tm_sync(); } Instant::now() } else { t_b0 };
        unsafe {
            let a = &self.acts[act_idx];
            let l = &self.layers[li];
            if cfg.sota_arch {
                tm_rmsnorm_noparam_bwd(self.ws.tmp1.ptr, a.x_mid.ptr, a.n2_inv.ptr, self.ws.dx.ptr, n_tok, d, 1);
            } else {
                tm_rmsnorm_bwd(self.ws.tmp1.ptr, a.x_mid.ptr, l.n2.w.ptr, a.n2_inv.ptr, self.ws.dx.ptr, l.n2.g.ptr, n_tok, d, 1);
            }
        }

        // Attention backward: paired (d_attn_o = dx @ wo, dWo = dx^T @ attn_o)
        let wo_ptr = self.layers[li].wo.w.ptr;
        let attn_o = self.acts[act_idx].attn_o.ptr;
        self.gemm_bwd_pair(n_tok, d, d, self.ws.dx.ptr, wo_ptr, attn_o, self.ws.tmp1.ptr, self.ws.dw_scratch.ptr, false);
        let (mq, ms, n) = { let p = &self.layers[li].wo; (p.m_q.ptr, p.m_s.ptr, p.numel()) };
        self.accum_muon_grad(mq, ms, n, is_first);

        let t_bfa0 = if prof { unsafe { tm_sync(); } Instant::now() } else { t_b0 };
        let rope_base = if cfg.sota_arch { 100000.0f32 } else { 10000.0f32 };
        let scale_mult = if cfg.sota_arch { 1.44f32 } else { 1.0f32 };
        let has_vgate = self.layers[li].v_gate.is_some();
        let has_ogate = self.layers[li].o_gate.is_some();
        let qkv_d = cfg.qkv_d() as i32;
        let kv_d = cfg.kv_d() as i32;
        let h_kv = cfg.h_kv() as i32;
        let win = cfg.layer_window(exec_idx);
        unsafe {
            let a = &self.acts[act_idx];
            let l = &self.layers[li];
            let dh_gate = if has_vgate || has_ogate {
                self.ws.dh_n1_gate.as_ref().map(|b| b.ptr).unwrap_or(std::ptr::null_mut())
            } else {
                std::ptr::null_mut()
            };
            if let Some(og) = &l.o_gate {
                tm_attn_ogate_bwd(
                    a.attn_o.ptr, self.ws.tmp1.ptr, a.h_n1.ptr, og.w.ptr,
                    og.g.ptr, dh_gate, n_tok, cfg.h as i32, cfg.hd as i32,
                );
            }
            tm_flash_attn_gqa_swa_bwd(
                a.q.ptr, a.k.ptr, a.v.ptr, a.attn_o.ptr, self.ws.tmp1.ptr,
                a.lse.ptr, self.ws.attn_d_tmp.ptr,
                self.ws.dq.ptr, self.ws.dk.ptr, self.ws.dv.ptr,
                cfg.mb as i32, cfg.h as i32, h_kv, cfg.seq_len as i32, cfg.hd as i32, scale_mult, win,
            );
            let v_lam_w = l.v_lam.as_ref().map(|p| p.w.ptr as *const Bf16).unwrap_or(std::ptr::null());
            let v_lam_g = l.v_lam.as_ref().map(|p| p.g.ptr).unwrap_or(std::ptr::null_mut());
            let v_gate_w = l.v_gate.as_ref().map(|p| p.w.ptr as *const Bf16).unwrap_or(std::ptr::null());
            let v_gate_g = l.v_gate.as_ref().map(|p| p.g.ptr).unwrap_or(std::ptr::null_mut());
            tm_qkv_rope_qknorm_vresid_gqa_bwd(
                self.ws.dq.ptr, self.ws.dk.ptr, self.ws.dv.ptr,
                a.q.ptr, a.k.ptr, a.qkv.ptr, self.ws.v0.ptr, v_lam_w,
                a.h_n1.ptr, v_gate_w,
                a.q_inv.ptr, a.k_inv.ptr,
                self.ws.dqkv.ptr, self.ws.dv0_acc.ptr, v_lam_g,
                v_gate_g, if has_vgate { dh_gate } else { std::ptr::null_mut() },
                cfg.mb as i32, cfg.h as i32, h_kv, cfg.seq_len as i32, cfg.hd as i32,
                if exec_idx == 0 { 1 } else { 0 }, cfg.qk_norm as i32, cfg.v_resid as i32, rope_base,
            );
            if cfg.kv_sconv > 0 {
                tm_qkv_sconv_bwd(
                    self.ws.dqkv.ptr, a.kv_raw.as_ref().unwrap().ptr,
                    l.k_sconv.as_ref().unwrap().w.ptr, l.v_sconv.as_ref().unwrap().w.ptr,
                    l.k_sconv.as_ref().unwrap().g.ptr, l.v_sconv.as_ref().unwrap().g.ptr,
                    self.ws.tmp_dkv.as_ref().unwrap().ptr,
                    cfg.mb as i32, cfg.seq_len as i32, d, kv_d, cfg.kv_sconv as i32,
                );
            }
        }
        let t_b_fa = if prof { unsafe { tm_sync(); } t_bfa0.elapsed().as_secs_f64() * 1e3 } else { 0.0 };
        // Paired (d_hn1 = dqkv @ wqkv, dWqkv = dqkv^T @ h_n1)
        let wqkv_ptr = self.layers[li].wqkv.w.ptr;
        let hn1 = self.acts[act_idx].h_n1.ptr;
        self.gemm_bwd_pair(n_tok, qkv_d, d, self.ws.dqkv.ptr, wqkv_ptr, hn1, self.ws.tmp1.ptr, self.ws.dw_scratch.ptr, false);
        if has_vgate || has_ogate {
            if let Some(dhg) = &self.ws.dh_n1_gate {
                unsafe { tm_add_hn1_gate_grad(self.ws.tmp1.ptr, dhg.ptr, n_tok, d); }
            }
        }
        let (mq, ms, n) = { let p = &self.layers[li].wqkv; (p.m_q.ptr, p.m_s.ptr, p.numel()) };
        self.accum_muon_grad(mq, ms, n, is_first);
        if prof {
            unsafe { tm_sync(); }
            let t_b_attn = t_b3.elapsed().as_secs_f64() * 1e3;
            println!("    [L0 BWD attn   x24L] attn_bwd={:.2}ms ({:.1}ms) [fa+rope_bwd={:.2}ms ({:.1}ms x24), gemms={:.2}ms ({:.1}ms x24)]",
                t_b_attn, t_b_attn * cfg.l as f64, t_b_fa, t_b_fa * cfg.l as f64, t_b_attn - t_b_fa, (t_b_attn - t_b_fa) * cfg.l as f64);
        }

        // RMSNorm1 backward: adds into ws.dx (so ws.dx now holds d(a.x_in)!)
        let n_unet = self.ws.dx_unet.len();
        let unet_src = if n_unet > 0 && li >= cfg.l - 1 - n_unet && li <= cfg.l - 2 {
            Some(cfg.l - 1 - li)
        } else {
            None
        };
        let eng_idx = self.engram_at_layer[li];
        unsafe {
            let a = &self.acts[act_idx];
            let l = &self.layers[li];
            if cfg.sota_arch {
                tm_rmsnorm_noparam_bwd(self.ws.tmp1.ptr, a.x_in.ptr, a.n1_inv.ptr, self.ws.dx.ptr, n_tok, d, 1);
                if n_unet > 0 && li >= 1 && li <= n_unet {
                    tm_add_bf16(self.ws.dx.ptr, self.ws.dx_unet[li - 1].ptr, self.ws.dx.ptr, (n_tok as i64) * (d as i64));
                }
            } else {
                tm_rmsnorm_bwd(self.ws.tmp1.ptr, a.x_in.ptr, l.n1.w.ptr, a.n1_inv.ptr, self.ws.dx.ptr, l.n1.g.ptr, n_tok, d, 1);
            }
        }
        if let Some(ei) = eng_idx {
            self.engrams[ei].backward(
                self.ws.dx.ptr, self.ws.tmp1.ptr, self.ws.dq.ptr, self.ws.dk.ptr,
                cfg.mb, cfg.seq_len, cfg.d,
            );
        }
        if cfg.attn_res_block > 0 {
            let b_sz = cfg.attn_res_block;
            let n_el = (n_tok as i64) * (d as i64);
            unsafe {
                if exec_idx == 0 {
                    tm_add_f32_to_bf16(self.ws.dx.ptr, self.ws.ar_dblocks[0].ptr, n_el);
                } else {
                    let a = &self.acts[act_idx];
                    let l = &self.layers[li];
                    let k_blk = exec_idx / b_sz;
                    let mut c_ptrs: [*const Bf16; 16] = [std::ptr::null(); 16];
                    let mut dc_ptrs: [*mut f32; 16] = [std::ptr::null_mut(); 16];
                    let m: usize;
                    if exec_idx % b_sz == 0 {
                        for j in 0..=k_blk {
                            c_ptrs[j] = self.ws.ar_blocks[j].ptr;
                            dc_ptrs[j] = self.ws.ar_dblocks[j].ptr;
                        }
                        m = k_blk + 1;
                    } else {
                        let dx_cur = self.ws.ar_dx_cur.as_ref().unwrap();
                        dx_cur.zero();
                        for j in 0..=k_blk {
                            c_ptrs[j] = self.ws.ar_blocks[j].ptr;
                            dc_ptrs[j] = self.ws.ar_dblocks[j].ptr;
                        }
                        c_ptrs[k_blk + 1] = a.ar_prev.as_ref().unwrap().ptr;
                        dc_ptrs[k_blk + 1] = dx_cur.ptr;
                        m = k_blk + 2;
                    }
                    tm_attn_res_bwd(
                        self.ws.dx.ptr, c_ptrs.as_ptr(), l.attn_res_q.as_ref().unwrap().w.ptr,
                        a.ar_w.as_ref().unwrap().ptr, a.ar_inv.as_ref().unwrap().ptr,
                        dc_ptrs.as_ptr(), l.attn_res_q.as_ref().unwrap().g.ptr,
                        n_tok, d, m as i32,
                    );
                    self.ws.dx.zero();
                    let next_dx_f32 = if exec_idx % b_sz == 0 {
                        self.ws.ar_dblocks[k_blk].ptr
                    } else {
                        self.ws.ar_dx_cur.as_ref().unwrap().ptr
                    };
                    tm_add_f32_to_bf16(self.ws.dx.ptr, next_dx_f32, n_el);
                }
            }
        } else if cfg.sota_arch {
            let x_mixed_ptr = if let Some(ei) = eng_idx {
                self.engrams[ei].h_in.ptr
            } else {
                self.acts[act_idx].x_in.ptr
            };
            unsafe {
                let l = &self.layers[li];
                if let Some(src) = unet_src {
                    tm_resid_x0_skip_bwd(
                        self.ws.dx.ptr, x_mixed_ptr,
                        self.ws.x0.as_ref().unwrap().ptr, self.acts[src].x_in.ptr,
                        self.ws.dx0_acc.as_ref().unwrap().ptr, self.ws.dx_unet[src - 1].ptr,
                        l.resid_lam.as_ref().unwrap().w.ptr, l.x0_lam.as_ref().unwrap().w.ptr,
                        l.skip_lam.as_ref().unwrap().w.ptr,
                        l.resid_lam.as_ref().unwrap().g.ptr, l.x0_lam.as_ref().unwrap().g.ptr,
                        l.skip_lam.as_ref().unwrap().g.ptr,
                        (n_tok as i64) * (d as i64),
                    );
                } else {
                    tm_resid_x0_bwd(
                        self.ws.dx.ptr, x_mixed_ptr,
                        self.ws.x0.as_ref().unwrap().ptr, self.ws.dx0_acc.as_ref().unwrap().ptr,
                        l.resid_lam.as_ref().unwrap().w.ptr, l.x0_lam.as_ref().unwrap().w.ptr,
                        l.resid_lam.as_ref().unwrap().g.ptr, l.x0_lam.as_ref().unwrap().g.ptr,
                        (n_tok as i64) * (d as i64),
                    );
                }
            }
        }
    }

    /// DeepSeek-V3 / Qwen4 Multi-Token Prediction (t+2) forward + backward.
    /// Runs right after main CE while `ws.h_final` is live and `ws.tmp1` holds `d_h_final` from main CE.
    /// Accumulates `mtp_weight`-scaled gradients into `ws.tmp1` (`d_h_final`), `embed.g`, `lm_head.g`, `lm_bias.g`, and `mtp` params!
    fn mtp_forward_and_backward(&mut self, x_host: &[i32], y_host: &[i32], is_first: bool, denom_tokens: usize) {
        let cfg = self.cfg.clone();
        if cfg.mtp_depth == 0 || cfg.mtp_weight <= 0.0 || self.mtp.is_none() { return; }
        let n_tok = cfg.mb * cfg.seq_len;
        let d = cfg.d;
        let qkv_d = cfg.qkv_d() as i32;
        let h_kv = cfg.h_kv() as i32;
        let rope_base = if cfg.sota_arch { 100000.0f32 } else { 10000.0f32 };
        let scale_mult = if cfg.sota_arch { 1.44f32 } else { 1.0f32 };
        let d_ff = self.mtp.as_ref().unwrap().d_ff;

        // 1. Build shifted teacher-forced token IDs (t+1) and MTP targets (t+2, masked at t == T-1 or SFT masked)
        let mut h_emb = vec![0i32; n_tok];
        let mut h_tgt = vec![-100i32; n_tok];
        for b in 0..cfg.mb {
            let base = b * cfg.seq_len;
            for t in 0..cfg.seq_len {
                let idx = base + t;
                if t + 1 < cfg.seq_len {
                    h_emb[idx] = x_host[idx + 1];
                    h_tgt[idx] = y_host[idx + 1];
                } else {
                    h_emb[idx] = y_host[idx].max(0);
                    h_tgt[idx] = -100;
                }
            }
        }
        {
            let m = self.mtp.as_ref().unwrap();
            m.ids_emb.copy_from_host(&h_emb);
            m.ids_y.copy_from_host(&h_tgt);
            m.loss_sum.zero();
        }

        // Extract raw pointers (borrows split cleanly so we can call self.gemm / self.gemm_bwd_pair / self.accum_muon_grad!)
        let (
            ids_emb_p, ids_y_p, emb_raw_p, emb_norm_p, emb_inv_p,
            concat_p, d_concat_p, x_in_p, h_n1_p, n1_inv_p,
            qkv_p, q_p, k_p, v_p, q_inv_p, k_inv_p, attn_o_p, lse_p,
            x_mid_p, h_n2_p, n2_inv_p, gu_p, z_ff_p, x_out_p, h_out_p, h_out_inv_p,
            tmp_p, loss_sum_p,
            proj_w, proj_mq, proj_ms, proj_n,
            n1_w, n1_g, wqkv_w, wqkv_mq, wqkv_ms, wqkv_n,
            wo_w, wo_mq, wo_ms, wo_n,
            n2_w, n2_g, w13_w, w13_mq, w13_ms, w13_n,
            w2_w, w2_mq, w2_ms, w2_n,
            norm_out_w, norm_out_g,
        ) = {
            let m = self.mtp.as_ref().unwrap();
            (
                m.ids_emb.ptr, m.ids_y.ptr, m.emb_raw.ptr, m.emb_norm.ptr, m.emb_inv.ptr,
                m.concat_in.ptr, m.d_concat.ptr, m.x_in.ptr, m.h_n1.ptr, m.n1_inv.ptr,
                m.qkv.ptr, m.q.ptr, m.k.ptr, m.v.ptr, m.q_inv.ptr, m.k_inv.ptr, m.attn_o.ptr, m.lse.ptr,
                m.x_mid.ptr, m.h_n2.ptr, m.n2_inv.ptr, m.gu.ptr, m.z_ff.ptr, m.x_out.ptr, m.h_out.ptr, m.h_out_inv.ptr,
                m.tmp.ptr, m.loss_sum.ptr,
                m.proj.w.ptr, m.proj.m_q.ptr, m.proj.m_s.ptr, m.proj.numel(),
                m.n1.w.ptr, m.n1.g.ptr, m.wqkv.w.ptr, m.wqkv.m_q.ptr, m.wqkv.m_s.ptr, m.wqkv.numel(),
                m.wo.w.ptr, m.wo.m_q.ptr, m.wo.m_s.ptr, m.wo.numel(),
                m.n2.w.ptr, m.n2.g.ptr, m.w13.w.ptr, m.w13.m_q.ptr, m.w13.m_s.ptr, m.w13.numel(),
                m.w2.w.ptr, m.w2.m_q.ptr, m.w2.m_s.ptr, m.w2.numel(),
                m.norm_out.w.ptr, m.norm_out.g.ptr,
            )
        };

        // 2. MTP Forward: embed(y_t) -> RMSNorm -> concat([h_final, emb_norm]) -> proj -> 1 Transformer block -> RMSNorm
        unsafe {
            tm_embed_fwd(ids_emb_p, self.embed.w.ptr, emb_raw_p, n_tok as i32, d as i32);
            tm_rmsnorm_noparam_fwd(emb_raw_p, emb_norm_p, emb_inv_p, n_tok as i32, d as i32);
            tm_concat2_bf16(self.ws.h_final.ptr, emb_norm_p, concat_p, n_tok as i32, d as i32);
        }
        self.gemm(0, 1, n_tok as i32, d as i32, (2 * d) as i32, 1.0, concat_p, (2 * d) as i32, proj_w, (2 * d) as i32, 0.0, x_in_p, d as i32);
        unsafe {
            if cfg.sota_arch {
                tm_rmsnorm_noparam_fwd(x_in_p, h_n1_p, n1_inv_p, n_tok as i32, d as i32);
            } else {
                tm_rmsnorm_fwd(x_in_p, n1_w, h_n1_p, n1_inv_p, n_tok as i32, d as i32);
            }
        }
        self.gemm(0, 1, n_tok as i32, qkv_d, d as i32, 1.0, h_n1_p, d as i32, wqkv_w, d as i32, 0.0, qkv_p, qkv_d);
        unsafe {
            tm_qkv_rope_qknorm_vresid_gqa_fwd(
                qkv_p, q_p, k_p, v_p, self.ws.v0.ptr, std::ptr::null(),
                h_n1_p, std::ptr::null(),
                q_inv_p, k_inv_p,
                cfg.mb as i32, cfg.h as i32, h_kv, cfg.seq_len as i32, cfg.hd as i32,
                0, cfg.qk_norm as i32, 0, rope_base,
            );
            tm_flash_attn_gqa_swa_fwd(
                q_p, k_p, v_p, attn_o_p, lse_p,
                cfg.mb as i32, cfg.h as i32, h_kv, cfg.seq_len as i32, cfg.hd as i32, scale_mult, 0,
            );
        }
        self.gemm(0, 1, n_tok as i32, d as i32, d as i32, 1.0, attn_o_p, d as i32, wo_w, d as i32, 0.0, tmp_p, d as i32);
        unsafe {
            tm_add_bf16(x_in_p, tmp_p, x_mid_p, (n_tok * d) as i64);
            if cfg.sota_arch {
                tm_rmsnorm_noparam_fwd(x_mid_p, h_n2_p, n2_inv_p, n_tok as i32, d as i32);
            } else {
                tm_rmsnorm_fwd(x_mid_p, n2_w, h_n2_p, n2_inv_p, n_tok as i32, d as i32);
            }
        }
        if cfg.relu2 {
            self.gemm(0, 1, n_tok as i32, d_ff as i32, d as i32, 1.0, h_n2_p, d as i32, w13_w, d as i32, 0.0, gu_p, d_ff as i32);
            unsafe { tm_relu2_fwd(gu_p, self.ws.dz_ff.ptr, (n_tok * d_ff) as i64); }
            self.gemm(0, 1, n_tok as i32, d as i32, d_ff as i32, 1.0, self.ws.dz_ff.ptr, d_ff as i32, w2_w, d_ff as i32, 0.0, tmp_p, d as i32);
        } else {
            self.gemm(0, 1, n_tok as i32, (2 * d_ff) as i32, d as i32, 1.0, h_n2_p, d as i32, w13_w, d as i32, 0.0, gu_p, (2 * d_ff) as i32);
            unsafe { tm_swiglu_fwd(gu_p, z_ff_p, n_tok as i32, d_ff as i32); }
            self.gemm(0, 1, n_tok as i32, d as i32, d_ff as i32, 1.0, z_ff_p, d_ff as i32, w2_w, d_ff as i32, 0.0, tmp_p, d as i32);
        }
        unsafe {
            tm_add_bf16(x_mid_p, tmp_p, x_out_p, (n_tok * d) as i64);
            if cfg.sota_arch {
                tm_rmsnorm_noparam_fwd(x_out_p, h_out_p, h_out_inv_p, n_tok as i32, d as i32);
            } else {
                tm_rmsnorm_fwd(x_out_p, norm_out_w, h_out_p, h_out_inv_p, n_tok as i32, d as i32);
            }
        }

        // 3. Chunked Linear-CE with shared lm_head & lm_bias (scaled by mtp_weight / denom_mtp!)
        let denom_mtp = ((denom_tokens * cfg.seq_len.saturating_sub(1)) / cfg.seq_len.max(1)).max(1);
        let inv_scale_mtp = cfg.mtp_weight / (denom_mtp as f32);
        let lm_w = self.lm_head.as_ref().map(|p| p.w.ptr).unwrap_or(self.embed.w.ptr);
        let lm_g = self.lm_head.as_ref().map(|p| p.g.ptr).unwrap_or(self.embed.g.ptr);
        let mut s = 0usize;
        while s < n_tok {
            let c = (n_tok - s).min(self.ws.ce_chunk);
            if cfg.sota_arch {
                unsafe {
                    assert_eq!(tm_gemm_bf16(
                        0, 1, c as i32, cfg.vocab as i32, d as i32, 1.0,
                        h_out_p.add(s * d), d as i32, lm_w, d as i32,
                        0.0, self.ws.ce_logits.ptr, cfg.vocab as i32,
                    ), 0);
                }
            } else {
                self.gemm(
                    0, 1, c as i32, cfg.vocab as i32, d as i32, 1.0,
                    unsafe { h_out_p.add(s * d) }, d as i32, lm_w, d as i32,
                    0.0, self.ws.ce_logits.ptr, cfg.vocab as i32,
                );
            }
            unsafe {
                let bias_w = if cfg.use_lm_bias { self.lm_bias.w.ptr as *const Bf16 } else { std::ptr::null() };
                let bias_g = if cfg.use_lm_bias { self.lm_bias.g.ptr } else { std::ptr::null_mut() };
                tm_ce_chunk_inplace(
                    self.ws.ce_logits.ptr, bias_w, ids_y_p.add(s),
                    bias_g, loss_sum_p, c as i32, cfg.vocab as i32, inv_scale_mtp, cfg.softcap, 1,
                );
            }
            if cfg.sota_arch {
                unsafe {
                    assert_eq!(tm_gemm_bf16(
                        0, 0, c as i32, d as i32, cfg.vocab as i32, 1.0,
                        self.ws.ce_logits.ptr, cfg.vocab as i32, lm_w, d as i32,
                        0.0, tmp_p.add(s * d), d as i32,
                    ), 0);
                }
            } else {
                self.gemm(
                    0, 0, c as i32, d as i32, cfg.vocab as i32, 1.0,
                    self.ws.ce_logits.ptr, cfg.vocab as i32, lm_w, d as i32,
                    0.0, unsafe { tmp_p.add(s * d) }, d as i32,
                );
            }
            unsafe {
                tm_gemm_bf16_to_f32(
                    1, 0, cfg.vocab as i32, d as i32, c as i32, 1.0,
                    self.ws.ce_logits.ptr, cfg.vocab as i32,
                    h_out_p.add(s * d), d as i32,
                    1.0, lm_g, d as i32,
                );
            }
            s += c;
        }

        // 4. MTP Backward (uses ws.dx + mtp.tmp so ws.tmp1 stays intact until final accumulate!)
        unsafe {
            if cfg.sota_arch {
                tm_rmsnorm_noparam_bwd(tmp_p, x_out_p, h_out_inv_p, self.ws.dx.ptr, n_tok as i32, d as i32, 0);
            } else {
                tm_rmsnorm_bwd(tmp_p, x_out_p, norm_out_w, h_out_inv_p, self.ws.dx.ptr, norm_out_g, n_tok as i32, d as i32, 0);
            }
        }
        // FFN bwd
        if cfg.relu2 {
            unsafe { tm_relu2_fwd(gu_p, self.ws.dz_ff.ptr, (n_tok * d_ff) as i64); }
            self.gemm_bwd_pair(n_tok as i32, d as i32, d_ff as i32, self.ws.dx.ptr, w2_w, self.ws.dz_ff.ptr, self.ws.dz_ff.ptr, self.ws.dw_scratch.ptr, true);
            self.accum_muon_grad(w2_mq, w2_ms, w2_n, is_first);
            unsafe { tm_relu2_bwd(self.ws.dz_ff.ptr, gu_p, self.ws.dgu.ptr, (n_tok * d_ff) as i64); }
            self.gemm_bwd_pair(n_tok as i32, d_ff as i32, d as i32, self.ws.dgu.ptr, w13_w, h_n2_p, tmp_p, self.ws.dw_scratch.ptr, false);
            self.accum_muon_grad(w13_mq, w13_ms, w13_n, is_first);
        } else {
            self.gemm_bwd_pair(n_tok as i32, d as i32, d_ff as i32, self.ws.dx.ptr, w2_w, z_ff_p, self.ws.dz_ff.ptr, self.ws.dw_scratch.ptr, false);
            self.accum_muon_grad(w2_mq, w2_ms, w2_n, is_first);
            unsafe { tm_swiglu_bwd(self.ws.dz_ff.ptr, gu_p, self.ws.dgu.ptr, n_tok as i32, d_ff as i32); }
            self.gemm_bwd_pair(n_tok as i32, (2 * d_ff) as i32, d as i32, self.ws.dgu.ptr, w13_w, h_n2_p, tmp_p, self.ws.dw_scratch.ptr, false);
            self.accum_muon_grad(w13_mq, w13_ms, w13_n, is_first);
        }
        unsafe {
            if cfg.sota_arch {
                tm_rmsnorm_noparam_bwd(tmp_p, x_mid_p, n2_inv_p, self.ws.dx.ptr, n_tok as i32, d as i32, 1);
            } else {
                tm_rmsnorm_bwd(tmp_p, x_mid_p, n2_w, n2_inv_p, self.ws.dx.ptr, n2_g, n_tok as i32, d as i32, 1);
            }
        }
        // Attn bwd
        self.gemm_bwd_pair(n_tok as i32, d as i32, d as i32, self.ws.dx.ptr, wo_w, attn_o_p, tmp_p, self.ws.dw_scratch.ptr, false);
        self.accum_muon_grad(wo_mq, wo_ms, wo_n, is_first);
        unsafe {
            tm_flash_attn_gqa_swa_bwd(
                q_p, k_p, v_p, attn_o_p, tmp_p, lse_p, self.ws.attn_d_tmp.ptr,
                self.ws.dq.ptr, self.ws.dk.ptr, self.ws.dv.ptr,
                cfg.mb as i32, cfg.h as i32, h_kv, cfg.seq_len as i32, cfg.hd as i32, scale_mult, 0,
            );
            tm_qkv_rope_qknorm_vresid_gqa_bwd(
                self.ws.dq.ptr, self.ws.dk.ptr, self.ws.dv.ptr,
                q_p, k_p, qkv_p, self.ws.v0.ptr, std::ptr::null(),
                h_n1_p, std::ptr::null(), q_inv_p, k_inv_p,
                self.ws.dqkv.ptr, self.ws.dv0_acc.ptr, std::ptr::null_mut(),
                std::ptr::null_mut(), std::ptr::null_mut(),
                cfg.mb as i32, cfg.h as i32, h_kv, cfg.seq_len as i32, cfg.hd as i32,
                0, cfg.qk_norm as i32, 0, rope_base,
            );
        }
        self.gemm_bwd_pair(n_tok as i32, qkv_d, d as i32, self.ws.dqkv.ptr, wqkv_w, h_n1_p, tmp_p, self.ws.dw_scratch.ptr, false);
        self.accum_muon_grad(wqkv_mq, wqkv_ms, wqkv_n, is_first);
        unsafe {
            if cfg.sota_arch {
                tm_rmsnorm_noparam_bwd(tmp_p, x_in_p, n1_inv_p, self.ws.dx.ptr, n_tok as i32, d as i32, 1);
            } else {
                tm_rmsnorm_bwd(tmp_p, x_in_p, n1_w, n1_inv_p, self.ws.dx.ptr, n1_g, n_tok as i32, d as i32, 1);
            }
        }
        // Proj bwd: d_concat = dx @ proj, d_proj = dx^T @ concat
        self.gemm_bwd_pair(n_tok as i32, d as i32, (2 * d) as i32, self.ws.dx.ptr, proj_w, concat_p, d_concat_p, self.ws.dw_scratch.ptr, false);
        self.accum_muon_grad(proj_mq, proj_ms, proj_n, is_first);
        // Split d_concat -> add d_h_final into ws.tmp1, propagate d_emb_norm back into embed.g!
        unsafe {
            tm_split_add_bf16(d_concat_p, self.ws.tmp1.ptr, tmp_p, n_tok as i32, d as i32);
            tm_rmsnorm_noparam_bwd(tmp_p, emb_raw_p, emb_inv_p, self.ws.dx.ptr, n_tok as i32, d as i32, 0);
            tm_embed_bwd(ids_emb_p, self.ws.dx.ptr, self.embed.g.ptr, n_tok as i32, d as i32);
        }
    }

    fn forward_and_backward_microbatch(&mut self, x_host: &[i32], y_host: &[i32], bi: usize, do_bwd: bool, read_loss: bool, denom_tokens: usize) -> f32 {
        let cfg = self.cfg.clone();
        let n_tok = cfg.mb * cfg.seq_len;
        let d = cfg.d;
        let n_exec = self.exec_layers.len();
        let bo_exec = n_exec / 2;
        self.ws.ids_x.copy_from_host(x_host);
        self.ws.ids_y.copy_from_host(y_host);
        // Prefetch Engram memory vectors for this microbatch (1x per microbatch, reused on grad_ckpt recompute!)
        for em in &mut self.engrams {
            em.prepare_microbatch(x_host, cfg.mb, cfg.seq_len, do_bwd);
        }

        let prof = cfg.steps <= 5 && bi == 0;
        let tp0 = Instant::now();
        if cfg.sota_arch {
            unsafe {
                let e_pre = self.ws.embed_pre.as_ref().unwrap().ptr;
                let e_nrm = self.ws.embed_norm.as_ref().unwrap().ptr;
                let e_inv = self.ws.embed_inv.as_ref().unwrap().ptr;
                let x0_p  = self.ws.x0.as_ref().unwrap().ptr;
                tm_embed_fwd(self.ws.ids_x.ptr, self.embed.w.ptr, e_pre, n_tok as i32, d as i32);
                tm_rmsnorm_noparam_fwd(e_pre, e_nrm, e_inv, n_tok as i32, d as i32);
                tm_smear_fwd(
                    e_nrm, self.smear_w.as_ref().unwrap().w.ptr, self.smear_lam.as_ref().unwrap().w.ptr,
                    x0_p, self.ws.smear_sig.as_ref().unwrap().ptr, cfg.mb as i32, cfg.seq_len as i32, d as i32,
                );
                tm_d2d(self.ws.x_cur.ptr as *mut c_void, x0_p as *const c_void, n_tok * d * 2);
            }
        } else {
            unsafe { tm_embed_fwd(self.ws.ids_x.ptr, self.embed.w.ptr, self.ws.x_cur.ptr, n_tok as i32, d as i32); }
        }
        let ckpt_n = cfg.ckpt_layers.unwrap_or(if cfg.grad_ckpt { n_exec } else { 0 });
        for exec_idx in 0..n_exec {
            if exec_idx < ckpt_n {
                unsafe { tm_d2d(self.ckpt_x_in[exec_idx].ptr as *mut c_void, self.ws.x_cur.ptr as *const c_void, n_tok * d * 2); }
                let x_in = self.ckpt_x_in[exec_idx].ptr;
                let x_out = self.ws.x_cur.ptr;
                self.forward_layer(exec_idx, 0, x_in, x_out, do_bwd);
            } else {
                let act_idx = if ckpt_n > 0 { 1 + (exec_idx - ckpt_n) } else { exec_idx };
                let x_in = self.ws.x_cur.ptr;
                let x_out = self.ws.x_cur.ptr;
                self.forward_layer(exec_idx, act_idx, x_in, x_out, do_bwd);
            }
            if cfg.sota_arch && exec_idx == bo_exec {
                unsafe {
                    tm_d2d(self.ws.x_backout.as_ref().unwrap().ptr as *mut c_void, self.ws.x_cur.ptr as *const c_void, n_tok * d * 2);
                }
            }
        }
        unsafe {
            if cfg.sota_arch {
                tm_backout_fwd(
                    self.ws.x_cur.ptr, self.ws.x_backout.as_ref().unwrap().ptr,
                    self.backout_lam.as_ref().unwrap().w.ptr, (n_tok * d) as i64,
                );
                tm_rmsnorm_noparam_fwd(self.ws.x_cur.ptr, self.ws.h_final.ptr, self.ws.norm_f_inv.ptr, n_tok as i32, d as i32);
            } else {
                tm_rmsnorm_fwd(self.ws.x_cur.ptr, self.norm_f.w.ptr, self.ws.h_final.ptr, self.ws.norm_f_inv.ptr, n_tok as i32, d as i32);
            }
            if prof { tm_sync(); }
        }
        let dt_fwd = tp0.elapsed().as_secs_f64() * 1e3;
        let tp1 = Instant::now();

        // Single-pass Chunked Linear-CE (keep lm_head in BF16 under sota_arch so logits never suffer FP8 E4M3 noise!)
        if bi == 0 || !do_bwd { self.ws.loss_sum.zero(); }
        let inv_scale = 1.0f32 / (denom_tokens.max(1) as f32);
        let lm_w = self.lm_head.as_ref().map(|p| p.w.ptr).unwrap_or(self.embed.w.ptr);
        let lm_g = self.lm_head.as_ref().map(|p| p.g.ptr).unwrap_or(self.embed.g.ptr);
        let mut s = 0usize;
        while s < n_tok {
            let c = (n_tok - s).min(self.ws.ce_chunk);
            if cfg.sota_arch {
                unsafe {
                    assert_eq!(tm_gemm_bf16(
                        0, 1, c as i32, cfg.vocab as i32, d as i32, 1.0,
                        self.ws.h_final.ptr.add(s * d), d as i32,
                        lm_w, d as i32, 0.0, self.ws.ce_logits.ptr, cfg.vocab as i32,
                    ), 0);
                }
            } else {
                self.gemm(
                    0, 1, c as i32, cfg.vocab as i32, d as i32, 1.0,
                    unsafe { self.ws.h_final.ptr.add(s * d) }, d as i32,
                    lm_w, d as i32, 0.0, self.ws.ce_logits.ptr, cfg.vocab as i32,
                );
            }
            unsafe {
                let bias_w = if cfg.use_lm_bias { self.lm_bias.w.ptr as *const Bf16 } else { std::ptr::null() };
                let bias_g = if do_bwd && cfg.use_lm_bias { self.lm_bias.g.ptr } else { std::ptr::null_mut() };
                tm_ce_chunk_inplace(
                    self.ws.ce_logits.ptr, bias_w, self.ws.ids_y.ptr.add(s),
                    bias_g, self.ws.loss_sum.ptr, c as i32, cfg.vocab as i32, inv_scale, cfg.softcap, do_bwd as i32,
                );
            }
            if do_bwd {
                // d_h_final[s..s+c] = dlogits @ lm_w (BF16 under sota_arch!)
                if cfg.sota_arch {
                    unsafe {
                        assert_eq!(tm_gemm_bf16(
                            0, 0, c as i32, d as i32, cfg.vocab as i32, 1.0,
                            self.ws.ce_logits.ptr, cfg.vocab as i32, lm_w, d as i32,
                            0.0, self.ws.tmp1.ptr.add(s * d), d as i32,
                        ), 0);
                    }
                } else {
                    self.gemm(
                        0, 0, c as i32, d as i32, cfg.vocab as i32, 1.0,
                        self.ws.ce_logits.ptr, cfg.vocab as i32, lm_w, d as i32,
                        0.0, unsafe { self.ws.tmp1.ptr.add(s * d) }, d as i32,
                    );
                }
                // d_lm_w += dlogits^T @ h_final[s..s+c]  (accumulate into f32 lm_g)
                unsafe {
                    tm_gemm_bf16_to_f32(
                        1, 0, cfg.vocab as i32, d as i32, c as i32, 1.0,
                        self.ws.ce_logits.ptr, cfg.vocab as i32,
                        self.ws.h_final.ptr.add(s * d), d as i32,
                        1.0, lm_g, d as i32,
                    );
                }
            }
            s += c;
        }

        if prof { unsafe { tm_sync(); } }
        let dt_ce = tp1.elapsed().as_secs_f64() * 1e3;
        let tp2 = Instant::now();
        if do_bwd {
            if self.mtp.is_some() {
                self.mtp_forward_and_backward(x_host, y_host, bi == 0, denom_tokens);
            }
            self.ws.dv0_acc.zero();
            if let Some(dx0) = &self.ws.dx0_acc { dx0.zero(); }
            for db in &self.ws.ar_dblocks { db.zero(); }
            unsafe {
                if cfg.sota_arch {
                    tm_rmsnorm_noparam_bwd(
                        self.ws.tmp1.ptr, self.ws.x_cur.ptr, self.ws.norm_f_inv.ptr,
                        self.ws.dx.ptr, n_tok as i32, d as i32, 0,
                    );
                    tm_backout_bwd(
                        self.ws.dx.ptr, self.ws.x_backout.as_ref().unwrap().ptr,
                        self.backout_lam.as_ref().unwrap().w.ptr,
                        self.ws.dx_backout.as_ref().unwrap().ptr,
                        self.backout_lam.as_ref().unwrap().g.ptr,
                        (n_tok * d) as i64,
                    );
                } else {
                    tm_rmsnorm_bwd(
                        self.ws.tmp1.ptr, self.ws.x_cur.ptr, self.norm_f.w.ptr, self.ws.norm_f_inv.ptr,
                        self.ws.dx.ptr, self.norm_f.g.ptr, n_tok as i32, d as i32, 0,
                    );
                }
            }
            let mut layer_seen_bwd = vec![false; cfg.l];
            for exec_idx in (0..n_exec).rev() {
                if cfg.sota_arch && exec_idx == bo_exec {
                    unsafe {
                        tm_add_bf16(self.ws.dx.ptr, self.ws.dx_backout.as_ref().unwrap().ptr, self.ws.dx.ptr, (n_tok * d) as i64);
                    }
                }
                let li = self.exec_layers[exec_idx];
                let is_first = (bi == 0) && !layer_seen_bwd[li];
                layer_seen_bwd[li] = true;
                self.backward_layer(exec_idx, is_first);
            }
            unsafe {
                if cfg.sota_arch {
                    tm_add_f32_to_bf16(self.ws.dx.ptr, self.ws.dx0_acc.as_ref().unwrap().ptr, (n_tok * d) as i64);
                    tm_smear_bwd(
                        self.ws.dx.ptr, self.ws.embed_norm.as_ref().unwrap().ptr,
                        self.smear_w.as_ref().unwrap().w.ptr, self.smear_lam.as_ref().unwrap().w.ptr,
                        self.ws.smear_sig.as_ref().unwrap().ptr, self.ws.smear_dpre.as_ref().unwrap().ptr,
                        self.ws.tmp1.ptr, self.smear_w.as_ref().unwrap().g.ptr, self.smear_lam.as_ref().unwrap().g.ptr,
                        cfg.mb as i32, cfg.seq_len as i32, d as i32,
                    );
                    tm_rmsnorm_noparam_bwd(
                        self.ws.tmp1.ptr, self.ws.embed_pre.as_ref().unwrap().ptr,
                        self.ws.embed_inv.as_ref().unwrap().ptr, self.ws.dx.ptr, n_tok as i32, d as i32, 0,
                    );
                }
                tm_embed_bwd(self.ws.ids_x.ptr, self.ws.dx.ptr, self.embed.g.ptr, n_tok as i32, d as i32);
                if prof { tm_sync(); }
            }
        }
        if prof {
            let dt_bwd = tp2.elapsed().as_secs_f64() * 1e3;
            println!("    [microbatch 0 profile] fwd={dt_fwd:.1}ms | ce={dt_ce:.1}ms | bwd={dt_bwd:.1}ms");
        }

        if !read_loss { return 0.0; }
        let mut lsum = [0.0f32];
        self.ws.loss_sum.copy_to_host(&mut lsum);
        lsum[0] / (denom_tokens.max(1) as f32)
    }

    fn step_muon_batch(&mut self, items: &[(*mut Bf16, *const i8, *mut Bf16, *mut f32)], rows: usize, cols: usize, chunks: usize, lr: f32, wd_cur: f32) {
        if items.is_empty() { return; }
        let m_full = rows / chunks;
        // Keep dense / attention / shared layers at FULL exact alpha=1.0 Muon (only 5% of 10B MoE opt!)
        let ddiv = 1usize;
        let r_sub = m_full / ddiv;
        let chunk_elems = m_full * cols;
        let slice_elems = r_sub * cols;
        let n_sub = chunks * slice_elems;
        let slot = self.adam_step % ddiv;
        let slice_off = slot * slice_elems;
        let rms = if self.cfg.sota_arch {
            // Exact uP aspect-ratio Muon scaling: sqrt(max(1, rows/cols)) -> RMS(dW) ~ 1/sqrt(fan_in) for both tall & wide!
            0.2f32 * (self.cfg.d as f32).sqrt() * ((m_full as f32 / cols as f32).max(1.0)).sqrt()
        } else {
            0.2f32 * (m_full.max(cols) as f32).sqrt()
        };
        let mm = r_sub.min(cols) * r_sub.min(cols);
        let by_u = (self.ws.ns_max_elems / n_sub).max(1);
        let by_a = (self.ws.ns_a.len / (chunks * mm).max(1)).max(1);
        let per_batch = by_u.min(by_a).min(items.len()).max(1);
        let ns_steps = if self.cfg.turbo_aol { -4 } else { 5 };
        let wd_eff = wd_cur * (ddiv as f32);
        let red_row = (m_full >= cols) as i32;
        let v_stride = m_full.max(cols) as i32;
        let v_off = if red_row != 0 { (slot * r_sub) as i32 } else { 0 };

        let mut start = 0usize;
        while start < items.len() {
            let end = (start + per_batch).min(items.len());
            let nb = end - start;
            unsafe {
                for (bi, &(_, mq, ms, _)) in items[start..end].iter().enumerate() {
                    if ddiv == 1 {
                        tm_muon_dequant_q8(mq, ms, self.ws.ns_u.ptr.add(bi * n_sub), n_sub as i64);
                    } else {
                        tm_muon_dion_dequant_decay(
                            mq, ms, self.ws.ns_u.ptr.add(bi * n_sub),
                            chunks as i32, chunk_elems as i64, slice_off as i64, slice_elems as i64, self.cfg.muon_beta,
                        );
                    }
                }
                let rc = tm_muon_ns5_bf16(
                    self.ws.ns_u.ptr, self.ws.ns_x.ptr, self.ws.ns_a.ptr, self.ws.ns_a2.ptr,
                    (nb * chunks) as i32, r_sub as i32, cols as i32, ns_steps,
                );
                assert_eq!(rc, 0, "Batched NS5 failed (rc={rc})");
                if self.cfg.normuon_beta2 > 0.0 {
                    for (bi, &(_, _, _, v_ptr)) in items[start..end].iter().enumerate() {
                        tm_normuon_bf16(
                            self.ws.ns_u.ptr.add(bi * n_sub), v_ptr,
                            chunks as i32, r_sub as i32, cols as i32,
                            red_row, v_stride, v_off, self.cfg.normuon_beta2,
                        );
                    }
                }
                for (bi, &(w, _, _, _)) in items[start..end].iter().enumerate() {
                    let seed = self.next_seed();
                    if ddiv == 1 {
                        tm_sr_apply_bf16(w, self.ws.ns_u.ptr.add(bi * n_sub), n_sub as i64, lr, wd_cur, rms, seed);
                    } else {
                        tm_dion_apply_bf16(
                            w, self.ws.ns_u.ptr.add(bi * n_sub),
                            chunks as i32, chunk_elems as i64, slice_off as i64, slice_elems as i64,
                            lr, wd_eff, rms, seed,
                        );
                    }
                }
            }
            start = end;
        }
    }

    fn step_muon_experts(&mut self, li: usize, is_up: bool, lr: f32, wd_cur: f32) {
        let (n_exp, r_pe, c_pe, ch_pe) = {
            let ep = if is_up { self.layers[li].exp_up.as_ref().unwrap() } else { self.layers[li].exp_down.as_ref().unwrap() };
            (ep.n_experts, ep.rows_per_exp, ep.cols_per_exp, ep.chunks_per_exp)
        };
        let e_elems = r_pe * c_pe;
        let m_full = r_pe / ch_pe;
        let ddiv = if self.cfg.dion_div > 1 && m_full % self.cfg.dion_div == 0 { self.cfg.dion_div } else { 1 };
        let r_sub = m_full / ddiv;
        let chunk_elems = m_full * c_pe;
        let slice_elems = r_sub * c_pe;
        let e_sub_elems = ch_pe * slice_elems;
        let slot = self.adam_step % ddiv;
        let slice_off = slot * slice_elems;
        let rms = if self.cfg.sota_arch {
            0.2f32 * (self.cfg.d as f32).sqrt() * ((m_full as f32 / c_pe as f32).max(1.0)).sqrt()
        } else {
            0.2f32 * (m_full.max(c_pe) as f32).sqrt()
        };
        // Scale expert-only step size by sqrt(ddiv) so per-row RMS update rate matches full alpha=1.0 Muon!
        let lr = lr * (ddiv as f32).sqrt();
        // Bound experts per slice so both ns_u and ns_a stay inside scratch!
        let mm = r_sub.min(c_pe) * r_sub.min(c_pe);
        let by_u = (self.ws.ns_max_elems / e_sub_elems).max(1);
        let by_a = (self.ws.ns_a.len / (ch_pe * mm).max(1)).max(1);
        let per_slice = by_u.min(by_a).min(n_exp).max(1);
        let ns_steps = if self.cfg.turbo_aol { -4 } else { 5 };
        let wd_eff = wd_cur * (ddiv as f32);
        let red_row = (m_full >= c_pe) as i32;
        let v_stride = m_full.max(c_pe);
        let v_off = if red_row != 0 { (slot * r_sub) as i32 } else { 0 };

        let prof = self.cfg.profile_detail && li == 0 && self.adam_step == 1;
        let (mut t_dq, mut t_ns, mut t_ap) = (0.0f64, 0.0f64, 0.0f64);
        let mut e0 = 0usize;
        while e0 < n_exp {
            let ne = (n_exp - e0).min(per_slice);
            let sn = ne * e_sub_elems;
            let s_off = e0 * e_elems;
            let seed = self.next_seed();
            let ep = if is_up { self.layers[li].exp_up.as_ref().unwrap() } else { self.layers[li].exp_down.as_ref().unwrap() };
            unsafe {
                let t0 = if prof { tm_sync(); Instant::now() } else { Instant::now() };
                if ddiv == 1 {
                    tm_muon_dequant_q8(ep.m_q.ptr.add(s_off), ep.m_s.ptr.add(s_off / 128), self.ws.ns_u.ptr, sn as i64);
                } else {
                    tm_muon_dion_dequant_decay(
                        ep.m_q.ptr.add(s_off), ep.m_s.ptr.add(s_off / 128), self.ws.ns_u.ptr,
                        (ne * ch_pe) as i32, chunk_elems as i64, slice_off as i64, slice_elems as i64,
                        self.cfg.muon_beta.powi(ddiv as i32),
                    );
                }
                let t1 = if prof { tm_sync(); t_dq += t0.elapsed().as_secs_f64() * 1e3; Instant::now() } else { t0 };
                let rc = tm_muon_ns5_bf16(
                    self.ws.ns_u.ptr, self.ws.ns_x.ptr, self.ws.ns_a.ptr, self.ws.ns_a2.ptr,
                    (ne * ch_pe) as i32, r_sub as i32, c_pe as i32, ns_steps,
                );
                assert_eq!(rc, 0, "Expert NS5 failed (rc={rc})");
                if self.cfg.normuon_beta2 > 0.0 {
                    tm_normuon_bf16(
                        self.ws.ns_u.ptr, ep.v_state.ptr.add(e0 * ch_pe * v_stride),
                        (ne * ch_pe) as i32, r_sub as i32, c_pe as i32,
                        red_row, v_stride as i32, v_off, self.cfg.normuon_beta2,
                    );
                }
                let t2 = if prof { tm_sync(); t_ns += t1.elapsed().as_secs_f64() * 1e3; Instant::now() } else { t0 };
                match &ep.weights {
                    ExpertWeights::Bf16(wb) => {
                        if ddiv == 1 {
                            tm_sr_apply_bf16(wb.ptr.add(s_off), self.ws.ns_u.ptr, sn as i64, lr, wd_cur, rms, seed);
                        } else {
                            tm_dion_apply_bf16(
                                wb.ptr.add(s_off), self.ws.ns_u.ptr,
                                (ne * ch_pe) as i32, chunk_elems as i64, slice_off as i64, slice_elems as i64,
                                lr, wd_eff, rms, seed,
                            );
                        }
                    }
                    ExpertWeights::Fp8 { w, scales, .. } => {
                        if ddiv == 1 {
                            tm_sr_apply_fp8_experts(
                                w.ptr.add(s_off), scales.ptr.add(e0), self.ws.ns_u.ptr, self.ws.tmp_amax.ptr,
                                ne as i32, e_elems as i64, lr, wd_cur, rms, seed,
                            );
                        } else {
                            tm_dion_apply_fp8_experts(
                                w.ptr.add(s_off), scales.ptr.add(e0), self.ws.ns_u.ptr, self.ws.tmp_amax.ptr,
                                ne as i32, ch_pe as i32, chunk_elems as i64, slice_off as i64, slice_elems as i64,
                                lr, wd_eff, rms, seed,
                            );
                        }
                    }
                }
                if prof { tm_sync(); t_ap += t2.elapsed().as_secs_f64() * 1e3; }
            }
            e0 += ne;
        }
        // Refresh cached W_fp8^T / NVFP4 W+W^T once after this expert tensor's optimizer update (amortized over grad_accum!)
        if self.cfg.cache_fp8_wt || self.cfg.cache_fp4_wt {
            let ep = if is_up { self.layers[li].exp_up.as_ref().unwrap() } else { self.layers[li].exp_down.as_ref().unwrap() };
            ep.refresh_wt_cache();
        }
        if prof {
            let tag = if is_up { "exp_up" } else { "exp_dn" };
            let l = self.cfg.l as f64;
            println!("    [L0 OPT {tag} dion_div={ddiv} per_slice={per_slice} x24L] dq={:.1}ms | ns5={:.1}ms | sr_apply={:.1}ms | tot={:.1}ms",
                t_dq * l, t_ns * l, t_ap * l, (t_dq + t_ns + t_ap) * l);
        }
    }

    fn optimizer_step(&mut self, lr: f32, muon_lr: f32, wd_cur: f32) -> f32 {
        // 1. Batched Muon updates across all L layers (4 batched NS5 calls instead of 48 serial!)
        let qkv_items: Vec<_> = self.layers.iter().map(|l| (l.wqkv.w.ptr, l.wqkv.m_q.ptr as *const i8, l.wqkv.m_s.ptr, l.wqkv.v_state.ptr)).collect();
        let wo_items: Vec<_>  = self.layers.iter().map(|l| (l.wo.w.ptr, l.wo.m_q.ptr as *const i8, l.wo.m_s.ptr, l.wo.v_state.ptr)).collect();
        self.step_muon_batch(&qkv_items, self.cfg.qkv_d(), self.cfg.d, self.cfg.qkv_chunks(), muon_lr, wd_cur);
        self.step_muon_batch(&wo_items, self.cfg.d, self.cfg.d, 1, muon_lr, wd_cur);
        if self.cfg.n_experts == 0 {
            let w13_items: Vec<_> = self.layers.iter().map(|l| { let p = l.w13.as_ref().unwrap(); (p.w.ptr, p.m_q.ptr as *const i8, p.m_s.ptr, p.v_state.ptr) }).collect();
            let w2_items: Vec<_>  = self.layers.iter().map(|l| { let p = l.w2.as_ref().unwrap();  (p.w.ptr, p.m_q.ptr as *const i8, p.m_s.ptr, p.v_state.ptr) }).collect();
            let (w13_r, w13_ch) = if self.cfg.relu2 { (self.cfg.d_ff, 1) } else { (2 * self.cfg.d_ff, 2) };
            self.step_muon_batch(&w13_items, w13_r, self.cfg.d, w13_ch, muon_lr, wd_cur);
            self.step_muon_batch(&w2_items, self.cfg.d, self.cfg.d_ff, 1, muon_lr, wd_cur);
        } else {
            let sh13_items: Vec<_> = self.layers.iter().map(|l| { let p = l.sh_w13.as_ref().unwrap(); (p.w.ptr, p.m_q.ptr as *const i8, p.m_s.ptr, p.v_state.ptr) }).collect();
            let sh2_items: Vec<_>  = self.layers.iter().map(|l| { let p = l.sh_w2.as_ref().unwrap();  (p.w.ptr, p.m_q.ptr as *const i8, p.m_s.ptr, p.v_state.ptr) }).collect();
            self.step_muon_batch(&sh13_items, 2 * self.cfg.d_shared, self.cfg.d, 2, muon_lr, wd_cur);
            self.step_muon_batch(&sh2_items, self.cfg.d, self.cfg.d_shared, 1, muon_lr, wd_cur);
            for li in 0..self.cfg.l {
                self.step_muon_experts(li, true, muon_lr, wd_cur);
                self.step_muon_experts(li, false, muon_lr, wd_cur);
            }
        }
        if let Some(m) = &self.mtp {
            let proj_item = [(m.proj.w.ptr, m.proj.m_q.ptr as *const i8, m.proj.m_s.ptr, m.proj.v_state.ptr)];
            let qkv_item  = [(m.wqkv.w.ptr, m.wqkv.m_q.ptr as *const i8, m.wqkv.m_s.ptr, m.wqkv.v_state.ptr)];
            let wo_item   = [(m.wo.w.ptr, m.wo.m_q.ptr as *const i8, m.wo.m_s.ptr, m.wo.v_state.ptr)];
            let w13_item  = [(m.w13.w.ptr, m.w13.m_q.ptr as *const i8, m.w13.m_s.ptr, m.w13.v_state.ptr)];
            let w2_item   = [(m.w2.w.ptr, m.w2.m_q.ptr as *const i8, m.w2.m_s.ptr, m.w2.v_state.ptr)];
            let d_ff_m = m.d_ff;
            let (w13_r, w13_ch) = if self.cfg.relu2 { (d_ff_m, 1) } else { (2 * d_ff_m, 2) };
            self.step_muon_batch(&proj_item, self.cfg.d, 2 * self.cfg.d, 1, muon_lr, wd_cur);
            self.step_muon_batch(&qkv_item, self.cfg.qkv_d(), self.cfg.d, self.cfg.qkv_chunks(), muon_lr, wd_cur);
            self.step_muon_batch(&wo_item, self.cfg.d, self.cfg.d, 1, muon_lr, wd_cur);
            self.step_muon_batch(&w13_item, w13_r, self.cfg.d, w13_ch, muon_lr, wd_cur);
            self.step_muon_batch(&w2_item, self.cfg.d, d_ff_m, 1, muon_lr, wd_cur);
        }

        // 2. Adam-group global grad clip (optional) + Compact-NAG SR updates (with dedicated embed/head LRs & betas!)
        let gscale = if self.cfg.no_grad_clip {
            1.0f32
        } else {
            self.ws.grad_norm_sq.zero();
            let acc = self.ws.grad_norm_sq.ptr;
            unsafe {
                tm_sum_sq_f32(self.embed.g.ptr, self.embed.g.len as i64, acc);
                if let Some(h) = &self.lm_head { tm_sum_sq_f32(h.g.ptr, h.g.len as i64, acc); }
                tm_sum_sq_f32(self.lm_bias.g.ptr, self.lm_bias.g.len as i64, acc);
                tm_sum_sq_f32(self.norm_f.g.ptr, self.norm_f.g.len as i64, acc);
                for l in &self.layers {
                    tm_sum_sq_f32(l.n1.g.ptr, l.n1.g.len as i64, acc);
                    tm_sum_sq_f32(l.n2.g.ptr, l.n2.g.len as i64, acc);
                    if let Some(v) = &l.v_lam { tm_sum_sq_f32(v.g.ptr, v.g.len as i64, acc); }
                    if let Some(v) = &l.v_gate { tm_sum_sq_f32(v.g.ptr, v.g.len as i64, acc); }
                    if let Some(v) = &l.k_sconv { tm_sum_sq_f32(v.g.ptr, v.g.len as i64, acc); }
                    if let Some(v) = &l.v_sconv { tm_sum_sq_f32(v.g.ptr, v.g.len as i64, acc); }
                    if let Some(v) = &l.o_gate { tm_sum_sq_f32(v.g.ptr, v.g.len as i64, acc); }
                    if let Some(v) = &l.skip_lam { tm_sum_sq_f32(v.g.ptr, v.g.len as i64, acc); }
                    if let Some(v) = &l.attn_res_q { tm_sum_sq_f32(v.g.ptr, v.g.len as i64, acc); }
                    if let Some(r) = &l.router { tm_sum_sq_f32(r.g.ptr, r.g.len as i64, acc); }
                }
                for em in &self.engrams {
                    tm_sum_sq_f32(em.wk.g.ptr, em.wk.g.len as i64, acc);
                    tm_sum_sq_f32(em.wv.g.ptr, em.wv.g.len as i64, acc);
                    tm_sum_sq_f32(em.w_conv.g.ptr, em.w_conv.g.len as i64, acc);
                }
                if let Some(m) = &self.mtp {
                    tm_sum_sq_f32(m.n1.g.ptr, m.n1.g.len as i64, acc);
                    tm_sum_sq_f32(m.n2.g.ptr, m.n2.g.len as i64, acc);
                    tm_sum_sq_f32(m.norm_out.g.ptr, m.norm_out.g.len as i64, acc);
                }
            }
            let mut gsq = [0.0f32];
            self.ws.grad_norm_sq.copy_to_host(&mut gsq);
            let gnorm = gsq[0].sqrt();
            if gnorm > 1.0 { 1.0 / (gnorm + 1e-6) } else { 1.0 }
        };

        self.adam_step += 1;
        let t = self.adam_step as i32;
        let lr_ratio = lr / self.cfg.lr.max(1e-12);

        let apply_adam = |p: &AdamParam, eff_lr: f32, wd_ov: f32, b1: f32, b2: f32, lookahead: i32, seed: u32| unsafe {
            let im = 1.0 / (1.0 - b1.powi(if lookahead != 0 { t + 1 } else { t }));
            let iv = 1.0 / (1.0 - b2.powi(t));
            tm_compact_adam_f32_grad(
                p.w.ptr, p.g.ptr, p.m.ptr, p.v.ptr, p.w.len as i64,
                eff_lr, wd_ov, b1, b2, im, iv, lookahead, seed, gscale,
            );
        };
        let (e_lr, e_wd, e_b1, e_b2, e_la) = if let Some(elr) = self.cfg.embed_lr {
            (elr * lr_ratio, 0.001, 0.80, 0.995, 0)
        } else {
            (lr, self.embed.wd, 0.90, 0.95, 1)
        };
        let (h_lr, h_wd, h_b1, h_b2, h_la) = if let Some(hlr) = self.cfg.head_lr {
            (hlr * lr_ratio, 0.01, 0.80, 0.96, 0)
        } else {
            (lr, self.lm_head.as_ref().map(|h| h.wd).unwrap_or(0.1), 0.90, 0.95, 1)
        };
        let s0 = self.next_seed(); apply_adam(&self.embed, e_lr, e_wd, e_b1, e_b2, e_la, s0);
        if self.lm_head.is_some() { let s = self.next_seed(); apply_adam(self.lm_head.as_ref().unwrap(), h_lr, h_wd, h_b1, h_b2, h_la, s); }
        let s1 = self.next_seed(); apply_adam(&self.lm_bias, lr, self.lm_bias.wd, 0.90, 0.95, 1, s1);
        let s2 = self.next_seed(); apply_adam(&self.norm_f, lr, self.norm_f.wd, 0.90, 0.95, 1, s2);
        let scalar_lr = 0.125 * lr_ratio;
        let smear_lr = 0.05 * lr_ratio;
        if self.smear_w.is_some() { let s = self.next_seed(); apply_adam(self.smear_w.as_ref().unwrap(), smear_lr, 0.0, 0.80, 0.95, 0, s); }
        if self.smear_lam.is_some() { let s = self.next_seed(); apply_adam(self.smear_lam.as_ref().unwrap(), smear_lr, 0.0, 0.80, 0.95, 0, s); }
        if self.backout_lam.is_some() { let s = self.next_seed(); apply_adam(self.backout_lam.as_ref().unwrap(), smear_lr, 0.0, 0.80, 0.95, 0, s); }
        for li in 0..self.cfg.l {
            let sa = self.next_seed(); apply_adam(&self.layers[li].n1, lr, self.layers[li].n1.wd, 0.90, 0.95, 1, sa);
            let sb = self.next_seed(); apply_adam(&self.layers[li].n2, lr, self.layers[li].n2.wd, 0.90, 0.95, 1, sb);
            if self.layers[li].v_lam.is_some() { let sc = self.next_seed(); apply_adam(self.layers[li].v_lam.as_ref().unwrap(), lr * 10.0, 0.0, 0.90, 0.95, 1, sc); }
            if self.layers[li].v_gate.is_some() { let sc = self.next_seed(); apply_adam(self.layers[li].v_gate.as_ref().unwrap(), smear_lr, 0.0, 0.80, 0.95, 0, sc); }
            if self.layers[li].k_sconv.is_some() { let sc = self.next_seed(); apply_adam(self.layers[li].k_sconv.as_ref().unwrap(), if self.cfg.sota_arch { 0.002 * lr_ratio } else { lr }, 0.0, 0.90, 0.95, 1, sc); }
            if self.layers[li].v_sconv.is_some() { let sc = self.next_seed(); apply_adam(self.layers[li].v_sconv.as_ref().unwrap(), if self.cfg.sota_arch { 0.002 * lr_ratio } else { lr }, 0.0, 0.90, 0.95, 1, sc); }
            if self.layers[li].o_gate.is_some() { let sc = self.next_seed(); apply_adam(self.layers[li].o_gate.as_ref().unwrap(), smear_lr, 0.0, 0.80, 0.95, 0, sc); }
            if self.layers[li].resid_lam.is_some() { let sc = self.next_seed(); apply_adam(self.layers[li].resid_lam.as_ref().unwrap(), scalar_lr * 0.01, 0.05, 0.80, 0.95, 0, sc); }
            if self.layers[li].x0_lam.is_some() { let sc = self.next_seed(); apply_adam(self.layers[li].x0_lam.as_ref().unwrap(), scalar_lr, 0.0, 0.96, 0.95, 0, sc); }
            if self.layers[li].skip_lam.is_some() { let sc = self.next_seed(); apply_adam(self.layers[li].skip_lam.as_ref().unwrap(), smear_lr, 0.0, 0.80, 0.95, 0, sc); }
            if self.layers[li].attn_res_q.is_some() { let sc = self.next_seed(); apply_adam(self.layers[li].attn_res_q.as_ref().unwrap(), if self.cfg.sota_arch { 0.005 * lr_ratio } else { lr }, 0.0, 0.80, 0.95, 0, sc); }
            if self.layers[li].router.is_some() { let sd = self.next_seed(); apply_adam(self.layers[li].router.as_ref().unwrap(), lr, self.layers[li].router.as_ref().unwrap().wd, 0.90, 0.95, 1, sd); }
        }
        // Engram GPU projections (W_K, W_V, W_conv) + Sparse Row-wise Adam on DRAM/VRAM Engram tables
        let eng_base_lr = self.cfg.engram_lr.unwrap_or_else(|| if self.cfg.sota_arch { 0.03 } else { self.cfg.lr * 5.0 });
        let eng_lr_cur = eng_base_lr * lr_ratio;
        let eng_proj_lr = if self.cfg.sota_arch { 0.002 * lr_ratio } else { lr };
        for ei in 0..self.engrams.len() {
            let s1 = self.next_seed(); apply_adam(&self.engrams[ei].wk, eng_proj_lr, self.engrams[ei].wk.wd, 0.90, 0.95, 0, s1);
            let s2 = self.next_seed(); apply_adam(&self.engrams[ei].wv, eng_proj_lr, self.engrams[ei].wv.wd, 0.90, 0.95, 0, s2);
            let s3 = self.next_seed(); apply_adam(&self.engrams[ei].w_conv, eng_proj_lr, 0.0, 0.90, 0.95, 0, s3);
            let s4 = self.next_seed();
            self.engrams[ei].step_table(eng_lr_cur, 0.90, 0.99, s4);
        }
        if self.mtp.is_some() {
            let s1 = self.next_seed(); apply_adam(&self.mtp.as_ref().unwrap().n1, lr, 0.0, 0.90, 0.95, 1, s1);
            let s2 = self.next_seed(); apply_adam(&self.mtp.as_ref().unwrap().n2, lr, 0.0, 0.90, 0.95, 1, s2);
            let s3 = self.next_seed(); apply_adam(&self.mtp.as_ref().unwrap().norm_out, lr, 0.0, 0.90, 0.95, 1, s3);
        }

        // 3. DeepSeek-V3 aux-loss-free MoE router bias balancing
        let mut max_imb = 1.0f32;
        if self.cfg.n_experts > 0 {
            let e_cnt = self.cfg.n_experts;
            let mut cnts = vec![0.0f32; e_cnt];
            let mut bias = vec![0.0f32; e_cnt];
            for l in &self.layers {
                let sc = l.step_counts.as_ref().unwrap();
                let eb = l.expert_bias.as_ref().unwrap();
                sc.copy_to_host(&mut cnts);
                eb.copy_to_host(&mut bias);
                let mean = (cnts.iter().sum::<f32>() / e_cnt as f32).max(1.0);
                let mx = cnts.iter().cloned().fold(0.0f32, f32::max);
                max_imb = max_imb.max(mx / mean);
                let mut bsum = 0.0f32;
                for i in 0..e_cnt {
                    let diff = mean - cnts[i];
                    if diff > 0.0 { bias[i] += self.cfg.bias_gamma; }
                    else if diff < 0.0 { bias[i] -= self.cfg.bias_gamma; }
                    bsum += bias[i];
                }
                let bmean = bsum / e_cnt as f32;
                for b in &mut bias { *b -= bmean; }
                eb.copy_from_host(&bias);
                sc.zero();
            }
        }
        max_imb
    }
}

// ============================================================================
// Built-in CUDA Self-Tests (--self-test)
// ============================================================================
fn run_self_tests() {
    println!("=== Yunagi Rust/CUDA Self-Tests ===");
    unsafe { assert_eq!(tm_init(64), 0); }

    // 1. BF16 SR sub-ULP unbiasedness (1.0 - 40 * 1e-4 = 0.996)
    {
        let n = 65536usize;
        let p = GpuBuf::<Bf16>::alloc(n);
        let u = GpuBuf::<Bf16>::alloc(n);
        p.copy_from_host(&vec![Bf16::from_f32(1.0); n]);
        u.copy_from_host(&vec![Bf16::from_f32(1.0); n]);
        for s in 0..40u32 {
            unsafe { tm_sr_apply_bf16(p.ptr, u.ptr, n as i64, 1e-4, 0.0, 1.0, 12345u32.wrapping_add(s * 0x9E3779B9)); }
        }
        let mut h = vec![Bf16(0); n];
        p.copy_to_host(&mut h);
        let mean: f64 = h.iter().map(|v| v.to_f32() as f64).sum::<f64>() / n as f64;
        assert!((mean - 0.996).abs() < 5e-4, "BF16 SR failed: mean={mean}");
        println!("  [PASS] BF16 Philox SR sub-ULP unbiasedness (mean={mean:.6}, expected=0.996000)");
    }

    // 2. Native FP8 E4M3 Philox SR sub-ULP unbiasedness!
    // At w=1.0 (amax=1.0 -> scale=1/448 -> y=448, ULP at 448 is 32 -> 32/448 = 0.0714!),
    // a tiny step lr=2e-3 (35x smaller than 1 FP8 ULP!) x 20 steps -> exact mean 0.960!
    {
        let n_exp = 2usize;
        let e_elems = 32768usize;
        let src = GpuBuf::<Bf16>::alloc(n_exp * e_elems);
        src.copy_from_host(&vec![Bf16::from_f32(1.0); n_exp * e_elems]);
        let w_fp8 = GpuBuf::<u8>::alloc(n_exp * e_elems);
        let w_s = GpuBuf::<f32>::alloc(n_exp);
        let tmp_a = GpuBuf::<f32>::alloc(n_exp);
        unsafe { tm_init_fp8_experts_from_bf16(src.ptr, w_fp8.ptr, w_s.ptr, tmp_a.ptr, n_exp as i32, e_elems as i64); }
        let u = GpuBuf::<Bf16>::alloc(n_exp * e_elems);
        u.copy_from_host(&vec![Bf16::from_f32(1.0); n_exp * e_elems]);
        for s in 0..20u32 {
            unsafe {
                tm_sr_apply_fp8_experts(
                    w_fp8.ptr, w_s.ptr, u.ptr, tmp_a.ptr,
                    n_exp as i32, e_elems as i64, 2e-3, 0.0, 1.0, 777u32.wrapping_add(s * 0x9E3779B9),
                );
            }
        }
        // Check via FP8 GEMM with ones vector [16, e_elems] -> sum / e_elems == 0.960!
        // Easier: use 1xN dequant check via fallback_w!
        let mut s_host = vec![0.0f32; n_exp];
        w_s.copy_to_host(&mut s_host);
        let mut raw = vec![0u8; n_exp * e_elems];
        w_fp8.copy_to_host(&mut raw);
        let fp8_to_f32 = |b: u8| -> f32 {
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = ((b >> 3) & 0x0F) as i32;
            let mant = (b & 0x07) as f32;
            if exp == 0 { sign * (mant / 8.0) * 2.0f32.powi(-6) }
            else { sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7) }
        };
        let mean: f64 = raw[..e_elems].iter().map(|&b| (fp8_to_f32(b) * s_host[0]) as f64).sum::<f64>() / e_elems as f64;
        assert!((mean - 0.960).abs() < 3e-3, "FP8 SR failed: mean={mean} (expected 0.960)");
        println!("  [PASS] Native FP8 E4M3 Philox SR sub-ULP unbiasedness (mean={mean:.5}, expected=0.96000, step=1/35 ULP!)");
    }

    // 3. Native FP8 Expert GEMM (aligned m=64 & unaligned m=37, forward w_trans=1 & backward w_trans=0)
    {
        let mut rng = Rng::new(42);
        let n = 128usize;
        let k = 256usize;
        let w_bf16 = GpuBuf::<Bf16>::alloc(n * k);
        rng.fill_bf16_normal(&w_bf16, 0.2, false);
        let w_fp8 = GpuBuf::<u8>::alloc(n * k);
        let w_s = GpuBuf::<f32>::alloc(1);
        let tmp_a = GpuBuf::<f32>::alloc(1);
        unsafe { tm_init_fp8_experts_from_bf16(w_bf16.ptr, w_fp8.ptr, w_s.ptr, tmp_a.ptr, 1, (n * k) as i64); }

        for &(m, w_trans) in &[(64usize, 1i32), (37usize, 1i32), (64usize, 0i32), (37usize, 0i32)] {
            let (out_n, in_k) = if w_trans == 1 { (n, k) } else { (k, n) };
            let a = GpuBuf::<Bf16>::alloc(m * in_k);
            rng.fill_bf16_normal(&a, 0.5, false);
            let c_ref = GpuBuf::<Bf16>::alloc(m * out_n);
            let c_fp8 = GpuBuf::<Bf16>::alloc(m * out_n);
            let c_pad = GpuBuf::<Bf16>::alloc((m + 16) * out_n);
            let fb_w = GpuBuf::<Bf16>::alloc(n * k);
            unsafe {
                let ldb = if w_trans == 1 { k as i32 } else { out_n as i32 };
                assert_eq!(tm_gemm_bf16(0, w_trans, m as i32, out_n as i32, in_k as i32, 1.0, a.ptr, in_k as i32, w_bf16.ptr, ldb, 0.0, c_ref.ptr, out_n as i32), 0);
                assert_eq!(tm_gemm_bf16_x_fp8w_pad(w_trans, m as i32, out_n as i32, in_k as i32, 1.0, a.ptr, w_fp8.ptr, w_s.ptr, c_fp8.ptr, c_pad.ptr, fb_w.ptr), 0);
            }
            let mut hr = vec![Bf16(0); m * out_n];
            let mut hf = vec![Bf16(0); m * out_n];
            c_ref.copy_to_host(&mut hr);
            c_fp8.copy_to_host(&mut hf);
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for i in 0..hr.len() {
                let d = (hf[i].to_f32() - hr[i].to_f32()) as f64;
                num += d * d;
                den += (hr[i].to_f32() as f64).powi(2);
            }
            let rel = (num / den.max(1e-12)).sqrt();
            assert!(rel < 0.04, "FP8 expert GEMM mismatch (m={m}, wt={w_trans}): rel={rel}");
            println!("  [PASS] Native FP8 Expert GEMM (m={m:2}, w_trans={w_trans}): rel_err={rel:.4}");
        }
    }

    // 4. Batched Orthogonality check (Polar Express + MuonEq + Muon+ 5-step + NorMuon norm preservation + Turbo-Muon AOL 4-step!)
    for &(ns_arg, label) in &[(5i32, "Polar Express + MuonEq + Muon+ (5 steps)"), (-4i32, "Turbo-Muon AOL (4 steps)")] {
        let mut rng = Rng::new(9);
        let b = 3usize;
        let r = 128usize;
        let c = 64usize;
        let u = GpuBuf::<Bf16>::alloc(b * r * c);
        rng.fill_bf16_normal(&u, 1.0, false);
        let x = GpuBuf::<Bf16>::alloc(b * r * c);
        let a = GpuBuf::<Bf16>::alloc(b * c * c);
        let a2 = GpuBuf::<Bf16>::alloc(b * c * c);
        unsafe { assert_eq!(tm_muon_ns5_bf16(u.ptr, x.ptr, a.ptr, a2.ptr, b as i32, r as i32, c as i32, ns_arg), 0); }
        let mut h = vec![Bf16(0); b * r * c];
        u.copy_to_host(&mut h);
        let mut diag_err = 0.0f64;
        let mut off_err = 0.0f64;
        let mut frob_sq = 0.0f64;
        for i in 0..c {
            for j in 0..c {
                let mut dot = 0.0f64;
                for row in 0..r {
                    dot += (h[row * c + i].to_f32() as f64) * (h[row * c + j].to_f32() as f64);
                }
                if i == j { diag_err += (dot - 1.0).abs(); frob_sq += dot; } else { off_err += dot.abs(); }
            }
        }
        diag_err /= c as f64;
        off_err /= (c * (c - 1)) as f64;
        assert!(diag_err < 0.25 && off_err < 0.05, "{label} orthogonality failed: diag={diag_err} off={off_err}");
        if ns_arg > 0 {
            let frob = frob_sq.sqrt();
            let target = (c as f64).sqrt();
            assert!((frob - target).abs() / target < 0.02, "Muon+ Frobenius norm failed: got {frob}, expected {target}");
            // Verify NorMuon preserves Frobenius norm exactly!
            let v_st = GpuBuf::<f32>::alloc_zero(b * r);
            unsafe { tm_normuon_bf16(u.ptr, v_st.ptr, b as i32, r as i32, c as i32, 1, r as i32, 0, 0.90); }
            u.copy_to_host(&mut h);
            let frob_after: f64 = h[..r * c].iter().map(|v| (v.to_f32() as f64).powi(2)).sum::<f64>().sqrt();
            assert!((frob_after - frob).abs() / frob < 0.02, "NorMuon broke Frobenius norm: before={frob} after={frob_after}");
            println!("  [PASS] {label} + NorMuon (diag_err={diag_err:.4}, off_err={off_err:.4}, frob={frob:.2}->{frob_after:.2})");
        } else {
            println!("  [PASS] {label} orthogonality (diag_err={diag_err:.4}, off_err={off_err:.4})");
        }
    }

    // 5. FlashAttention exact backward finite-difference check
    {
        let mut rng = Rng::new(123);
        let (b, h, t, hd) = (1usize, 2usize, 16usize, 64usize);
        let tot = b * h * t * hd;
        let mut qh = (0..tot).map(|_| rng.normal(0.5)).collect::<Vec<f32>>();
        let kh = (0..tot).map(|_| rng.normal(0.5)).collect::<Vec<f32>>();
        let vh = (0..tot).map(|_| rng.normal(0.5)).collect::<Vec<f32>>();
        let doh = (0..tot).map(|_| rng.normal(0.5)).collect::<Vec<f32>>();
        let qg = GpuBuf::<Bf16>::alloc(tot);
        let kg = GpuBuf::<Bf16>::alloc(tot);
        let vg = GpuBuf::<Bf16>::alloc(tot);
        let og = GpuBuf::<Bf16>::alloc(tot);
        let dog = GpuBuf::<Bf16>::alloc(tot);
        let lse = GpuBuf::<f32>::alloc(b * h * t);
        let dtmp = GpuBuf::<f32>::alloc(b * h * t);
        let dqg = GpuBuf::<Bf16>::alloc(tot);
        let dkg = GpuBuf::<Bf16>::alloc(tot);
        let dvg = GpuBuf::<Bf16>::alloc(tot);
        let to_bf = |v: &[f32]| v.iter().map(|&x| Bf16::from_f32(x)).collect::<Vec<_>>();
        qg.copy_from_host(&to_bf(&qh));
        kg.copy_from_host(&to_bf(&kh));
        vg.copy_from_host(&to_bf(&vh));
        dog.copy_from_host(&to_bf(&doh));
        unsafe {
            tm_flash_attn_fwd(qg.ptr, kg.ptr, vg.ptr, og.ptr, lse.ptr, b as i32, h as i32, t as i32, hd as i32, 1.0);
            tm_flash_attn_bwd(qg.ptr, kg.ptr, vg.ptr, og.ptr, dog.ptr, lse.ptr, dtmp.ptr, dqg.ptr, dkg.ptr, dvg.ptr, b as i32, h as i32, t as i32, hd as i32, 1.0);
        }
        let mut dq_h = vec![Bf16(0); tot];
        dqg.copy_to_host(&mut dq_h);
        // Finite-diff on 4 elements of Q (eps=0.1 avoids BF16 finite-diff quantization floor)
        let eps = 0.1f32;
        let eval_loss = |qv: &[f32]| -> f64 {
            qg.copy_from_host(&to_bf(qv));
            unsafe { tm_flash_attn_fwd(qg.ptr, kg.ptr, vg.ptr, og.ptr, lse.ptr, b as i32, h as i32, t as i32, hd as i32, 1.0); }
            let mut oh = vec![Bf16(0); tot];
            og.copy_to_host(&mut oh);
            oh.iter().zip(doh.iter()).map(|(o, &d)| (o.to_f32() as f64) * (d as f64)).sum()
        };
        let mut max_err = 0.0f64;
        for &idx in &[10usize, 100, 500, 1200] {
            let orig = qh[idx];
            qh[idx] = orig + eps; let lp = eval_loss(&qh);
            qh[idx] = orig - eps; let lm = eval_loss(&qh);
            qh[idx] = orig;
            let fd = (lp - lm) / (2.0 * eps as f64);
            let an = dq_h[idx].to_f32() as f64;
            max_err = max_err.max((fd - an).abs());
        }
        assert!(max_err < 0.03, "FlashAttn bwd grad check failed: max_err={max_err}");
        println!("  [PASS] Tensor-Core FlashAttention exact backward finite-diff check (max_err={max_err:.5})");
    }

    // 6. Finite-diff backward verification for 0 B/p SOTA arch kernels (Smear, Resid/x0, ReLU^2, CE Softcap)
    {
        let mut rng = Rng::new(777);
        let (b, t, d) = (2usize, 8usize, 32usize);
        let n = b * t * d;
        let mut xh: Vec<f32> = (0..n).map(|_| rng.normal(0.5)).collect();
        let mut wh: Vec<f32> = (0..24).map(|_| rng.normal(0.3)).collect();
        let lam_v = 0.4f32;
        let doh: Vec<f32> = (0..n).map(|_| rng.normal(0.5)).collect();
        let to_bf = |v: &[f32]| v.iter().map(|&x| Bf16::from_f32(x)).collect::<Vec<_>>();
        let xg = GpuBuf::<Bf16>::alloc(n);
        let wg = GpuBuf::<Bf16>::alloc(24);
        let lg = GpuBuf::<Bf16>::alloc(1);
        let og = GpuBuf::<Bf16>::alloc(n);
        let dog = GpuBuf::<Bf16>::alloc(n);
        let dxg = GpuBuf::<Bf16>::alloc(n);
        let dwg = GpuBuf::<f32>::alloc_zero(24);
        let dlg = GpuBuf::<f32>::alloc_zero(1);
        let sig = GpuBuf::<f32>::alloc(b * t);
        let dpre = GpuBuf::<f32>::alloc(b * t);
        xg.copy_from_host(&to_bf(&xh));
        wg.copy_from_host(&to_bf(&wh));
        lg.copy_from_host(&[Bf16::from_f32(lam_v)]);
        dog.copy_from_host(&to_bf(&doh));
        unsafe {
            tm_smear_fwd(xg.ptr, wg.ptr, lg.ptr, og.ptr, sig.ptr, b as i32, t as i32, d as i32);
            tm_smear_bwd(dog.ptr, xg.ptr, wg.ptr, lg.ptr, sig.ptr, dpre.ptr, dxg.ptr, dwg.ptr, dlg.ptr, b as i32, t as i32, d as i32);
        }
        let mut dx_h = vec![Bf16(0); n]; dxg.copy_to_host(&mut dx_h);
        let mut dw_h = vec![0.0f32; 24]; dwg.copy_to_host(&mut dw_h);
        let mut dl_h = [0.0f32]; dlg.copy_to_host(&mut dl_h);
        let eval_smear = |xv: &[f32], wv: &[f32], lv: f32| -> f64 {
            xg.copy_from_host(&to_bf(xv));
            wg.copy_from_host(&to_bf(wv));
            lg.copy_from_host(&[Bf16::from_f32(lv)]);
            unsafe { tm_smear_fwd(xg.ptr, wg.ptr, lg.ptr, og.ptr, sig.ptr, b as i32, t as i32, d as i32); }
            let mut oh = vec![Bf16(0); n]; og.copy_to_host(&mut oh);
            oh.iter().zip(doh.iter()).map(|(o, &dv)| (o.to_f32() as f64) * (dv as f64)).sum()
        };
        let eps = 0.1f32;
        let mut dx_err = 0.0f64;
        for &idx in &[5usize, 37, 100, 260] {
            let orig = xh[idx];
            xh[idx] = orig + eps; let lp = eval_smear(&xh, &wh, lam_v);
            xh[idx] = orig - eps; let lm = eval_smear(&xh, &wh, lam_v);
            xh[idx] = orig;
            dx_err = dx_err.max(((lp - lm) / (2.0 * eps as f64) - dx_h[idx].to_f32() as f64).abs());
        }
        let eps_w = 0.25f32;
        let mut dw_err = 0.0f64;
        for &wi in &[0usize, 7, 23] {
            let orig = wh[wi];
            wh[wi] = orig + eps_w; let lp = eval_smear(&xh, &wh, lam_v);
            wh[wi] = orig - eps_w; let lm = eval_smear(&xh, &wh, lam_v);
            wh[wi] = orig;
            let fd = (lp - lm) / (2.0 * eps_w as f64);
            dw_err = dw_err.max((fd - dw_h[wi] as f64).abs() / fd.abs().max(1.0));
        }
        let eps_l = 0.2f32;
        let lp = eval_smear(&xh, &wh, lam_v + eps_l);
        let lm = eval_smear(&xh, &wh, lam_v - eps_l);
        let dl_fd = (lp - lm) / (2.0 * eps_l as f64);
        let dl_err = (dl_fd - dl_h[0] as f64).abs() / dl_fd.abs().max(1.0);
        assert!(dx_err < 0.05 && dw_err < 0.05 && dl_err < 0.02, "Smear bwd failed: dx={dx_err} dw_rel={dw_err} dl_rel={dl_err}");
        let max_err = dx_err.max(dw_err).max(dl_err);

        // Resid/x0 algebraic-recovery bwd finite-diff check
        let x0h: Vec<f32> = (0..n).map(|_| rng.normal(0.5)).collect();
        let x0g = GpuBuf::<Bf16>::alloc(n); x0g.copy_from_host(&to_bf(&x0h));
        let rl_g = GpuBuf::<Bf16>::alloc(1); rl_g.copy_from_host(&[Bf16::from_f32(1.12)]);
        let xl_g = GpuBuf::<Bf16>::alloc(1); xl_g.copy_from_host(&[Bf16::from_f32(0.18)]);
        let drl_g = GpuBuf::<f32>::alloc_zero(1);
        let dxl_g = GpuBuf::<f32>::alloc_zero(1);
        let dx0_g = GpuBuf::<f32>::alloc_zero(n);
        xg.copy_from_host(&to_bf(&xh));
        unsafe {
            tm_resid_x0_fwd(xg.ptr, x0g.ptr, og.ptr, rl_g.ptr, xl_g.ptr, n as i64);
            tm_d2d(dxg.ptr as *mut c_void, dog.ptr as *const c_void, n * 2);
            tm_resid_x0_bwd(dxg.ptr, og.ptr, x0g.ptr, dx0_g.ptr, rl_g.ptr, xl_g.ptr, drl_g.ptr, dxl_g.ptr, n as i64);
        }
        let mut drl_h = [0.0f32]; drl_g.copy_to_host(&mut drl_h);
        let mut dxl_h = [0.0f32]; dxl_g.copy_to_host(&mut dxl_h);
        let exp_drl: f64 = doh.iter().zip(xh.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let exp_dxl: f64 = doh.iter().zip(x0h.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let r_err = (drl_h[0] as f64 - exp_drl).abs().max((dxl_h[0] as f64 - exp_dxl).abs());
        assert!(r_err < 0.25, "Resid/x0 bwd check failed: r_err={r_err} (got {}, exp {})", drl_h[0], exp_drl);
        println!("  [PASS] 0 B/p SOTA Arch (Smear + Resid/x0 algebraic bwd) finite-diff check (smear_err={max_err:.5}, resid_err={r_err:.5})");
    }

    // 7. Per-head input-dependent v_gate exact finite-diff + Paired E5M2 backward GEMM accuracy check
    {
        let (b, h, t, hd) = (2usize, 4usize, 8usize, 64usize);
        let d = h * hd;
        let nt = b * t;
        let mut rng = Rng::new(777);
        let to_bf = |v: &[f32]| v.iter().map(|&x| Bf16::from_f32(x)).collect::<Vec<_>>();
        let qkv_h: Vec<f32> = (0..nt * 3 * d).map(|_| rng.normal(0.5)).collect();
        let v0_h: Vec<f32> = (0..nt * d).map(|_| rng.normal(0.5)).collect();
        let hn1_h: Vec<f32> = (0..nt * d).map(|_| rng.normal(0.6)).collect();
        let vg_h: Vec<f32> = (0..h * 33).map(|_| rng.normal(0.3)).collect();
        let dv_h: Vec<f32> = (0..nt * d).map(|_| rng.normal(0.5)).collect();
        let zero_q: Vec<f32> = vec![0.0; nt * d];

        let qkv_g = GpuBuf::<Bf16>::alloc(nt * 3 * d); qkv_g.copy_from_host(&to_bf(&qkv_h));
        let q_g = GpuBuf::<Bf16>::alloc(nt * d);
        let k_g = GpuBuf::<Bf16>::alloc(nt * d);
        let v_g = GpuBuf::<Bf16>::alloc(nt * d);
        let v0_g = GpuBuf::<Bf16>::alloc(nt * d); v0_g.copy_from_host(&to_bf(&v0_h));
        let hn1_g = GpuBuf::<Bf16>::alloc(nt * d); hn1_g.copy_from_host(&to_bf(&hn1_h));
        let vg_g = GpuBuf::<Bf16>::alloc(h * 33); vg_g.copy_from_host(&to_bf(&vg_h));
        let qinv = GpuBuf::<f32>::alloc(b * h * t);
        let kinv = GpuBuf::<f32>::alloc(b * h * t);
        let dq_g = GpuBuf::<Bf16>::alloc(nt * d); dq_g.copy_from_host(&to_bf(&zero_q));
        let dk_g = GpuBuf::<Bf16>::alloc(nt * d); dk_g.copy_from_host(&to_bf(&zero_q));
        let dv_g = GpuBuf::<Bf16>::alloc(nt * d); dv_g.copy_from_host(&to_bf(&dv_h));
        let dqkv_g = GpuBuf::<Bf16>::alloc(nt * 3 * d);
        let dv0_g = GpuBuf::<f32>::alloc_zero(nt * d);
        let dvg_g = GpuBuf::<f32>::alloc_zero(h * 33);
        let dhn1_g = GpuBuf::<f32>::alloc_zero(nt * 32);

        unsafe {
            tm_qkv_rope_qknorm_vresid_fwd(
                qkv_g.ptr, q_g.ptr, k_g.ptr, v_g.ptr, v0_g.ptr, std::ptr::null(),
                hn1_g.ptr, vg_g.ptr, qinv.ptr, kinv.ptr,
                b as i32, h as i32, t as i32, hd as i32, 0, 1, 1, 100000.0,
            );
            tm_qkv_rope_qknorm_vresid_bwd(
                dq_g.ptr, dk_g.ptr, dv_g.ptr, q_g.ptr, k_g.ptr, qkv_g.ptr, v0_g.ptr, std::ptr::null(),
                hn1_g.ptr, vg_g.ptr, qinv.ptr, kinv.ptr,
                dqkv_g.ptr, dv0_g.ptr, std::ptr::null_mut(), dvg_g.ptr, dhn1_g.ptr,
                b as i32, h as i32, t as i32, hd as i32, 0, 1, 1, 100000.0,
            );
        }
        let mut dvg_out = vec![0.0f32; h * 33]; dvg_g.copy_to_host(&mut dvg_out);
        let mut dhn1_out = vec![0.0f32; nt * 32]; dhn1_g.copy_to_host(&mut dhn1_out);

        // Exact FP32 analytical reference check (zero BF16 finite-diff rounding noise!)
        let mut ref_dvg = vec![0.0f64; h * 33];
        let mut ref_dhn1 = vec![0.0f64; nt * 32];
        for bi in 0..b {
            for hi in 0..h {
                for ti in 0..t {
                    let bt = bi * t + ti;
                    let off = ((bi * h + hi) * t + ti) * hd;
                    let mut dot = 0.0f64;
                    for c in 0..32 {
                        let xv = Bf16::from_f32(hn1_h[bt * d + c]).to_f32() as f64;
                        let wv = Bf16::from_f32(vg_h[hi * 33 + c]).to_f32() as f64;
                        dot += xv * wv;
                    }
                    dot += Bf16::from_f32(vg_h[hi * 33 + 32]).to_f32() as f64;
                    let lam = 1.0 / (1.0 + (-dot).exp());
                    let mut dlam = 0.0f64;
                    for e in 0..hd {
                        let dv = Bf16::from_f32(dv_h[off + e]).to_f32() as f64;
                        let vo = Bf16::from_f32(qkv_h[bt * 3 * d + 2 * d + hi * hd + e]).to_f32() as f64;
                        let r0 = Bf16::from_f32(v0_h[off + e]).to_f32() as f64;
                        dlam += dv * (r0 - vo);
                    }
                    let dz = dlam * lam * (1.0 - lam);
                    ref_dvg[hi * 33 + 32] += dz;
                    for c in 0..32 {
                        let xv = Bf16::from_f32(hn1_h[bt * d + c]).to_f32() as f64;
                        let wv = Bf16::from_f32(vg_h[hi * 33 + c]).to_f32() as f64;
                        ref_dvg[hi * 33 + c] += dz * xv;
                        ref_dhn1[bt * 32 + c] += dz * wv;
                    }
                }
            }
        }
        let vg_err = dvg_out.iter().zip(ref_dvg.iter()).map(|(&g, &r)| (g as f64 - r).abs()).fold(0.0f64, f64::max);
        let x_err = dhn1_out.iter().zip(ref_dhn1.iter()).map(|(&g, &r)| (g as f64 - r).abs()).fold(0.0f64, f64::max);
        assert!(vg_err < 1e-4 && x_err < 1e-4, "v_gate analytical check failed: vg_err={vg_err} x_err={x_err}");

        // Paired E5M2 backward GEMM vs BF16 reference (both dw_first=0 and dw_first=1)
        let (m, n_out, k_in) = (64usize, 128usize, 64usize);
        let gh: Vec<Bf16> = (0..m * n_out).map(|_| Bf16::from_f32(rng.normal(0.5))).collect();
        let wh: Vec<Bf16> = (0..n_out * k_in).map(|_| Bf16::from_f32(rng.normal(0.5))).collect();
        let xh: Vec<Bf16> = (0..m * k_in).map(|_| Bf16::from_f32(rng.normal(0.5))).collect();
        let gg = GpuBuf::<Bf16>::alloc(m * n_out); gg.copy_from_host(&gh);
        let wg = GpuBuf::<Bf16>::alloc(n_out * k_in); wg.copy_from_host(&wh);
        let xg = GpuBuf::<Bf16>::alloc(m * k_in); xg.copy_from_host(&xh);
        let dx_ref = GpuBuf::<Bf16>::alloc(m * k_in);
        let dw_ref = GpuBuf::<Bf16>::alloc(n_out * k_in);
        let dx_fp8 = GpuBuf::<Bf16>::alloc(m * k_in);
        let dw_fp8 = GpuBuf::<Bf16>::alloc(n_out * k_in);
        unsafe {
            assert_eq!(tm_gemm_bf16(0, 0, m as i32, k_in as i32, n_out as i32, 1.0, gg.ptr, n_out as i32, wg.ptr, k_in as i32, 0.0, dx_ref.ptr, k_in as i32), 0);
            assert_eq!(tm_gemm_bf16(1, 0, n_out as i32, k_in as i32, m as i32, 1.0, gg.ptr, n_out as i32, xg.ptr, k_in as i32, 0.0, dw_ref.ptr, k_in as i32), 0);
            assert_eq!(tm_gemm_fp8_e5m2_pair(m as i32, n_out as i32, k_in as i32, gg.ptr, wg.ptr, xg.ptr, dx_fp8.ptr, dw_fp8.ptr, 1), 0);
        }
        let rel = |a: &GpuBuf<Bf16>, b: &GpuBuf<Bf16>| -> f64 {
            let mut ha = vec![Bf16(0); a.len]; let mut hb = vec![Bf16(0); b.len];
            a.copy_to_host(&mut ha); b.copy_to_host(&mut hb);
            let mut num = 0.0f64; let mut den = 0.0f64;
            for (x, y) in ha.iter().zip(hb.iter()) {
                let d = x.to_f32() as f64 - y.to_f32() as f64;
                num += d * d; den += (x.to_f32() as f64).powi(2);
            }
            (num / den.max(1e-12)).sqrt()
        };
        let rdx = rel(&dx_ref, &dx_fp8);
        let rdw = rel(&dw_ref, &dw_fp8);
        assert!(rdx < 0.08 && rdw < 0.08, "Paired E5M2 GEMM err too high: dx={rdx} dw={rdw}");
        println!("  [PASS] Per-head v_gate finite-diff (vg={vg_err:.5}, x={x_err:.5}) + Paired E5M2 bwd GEMM (dx={rdx:.4}, dw={rdw:.4})");
    }

    // 8. Per-head Attention Output Gate (ogate) + U-Net Resid/x0/Skip algebraic recovery exact analytical check
    {
        let (nt, h, hd) = (16usize, 4usize, 64usize);
        let d = h * hd;
        let mut rng = Rng::new(888);
        let to_bf = |v: &[f32]| v.iter().map(|&x| Bf16::from_f32(x)).collect::<Vec<_>>();
        let o_h: Vec<f32> = (0..nt * d).map(|_| rng.normal(0.6)).collect();
        let do_h: Vec<f32> = (0..nt * d).map(|_| rng.normal(0.5)).collect();
        let hn1_h: Vec<f32> = (0..nt * d).map(|_| rng.normal(0.6)).collect();
        let og_h: Vec<f32> = (0..h * 33).map(|_| rng.normal(0.25)).collect();

        let o_g = GpuBuf::<Bf16>::alloc(nt * d); o_g.copy_from_host(&to_bf(&o_h));
        let do_g = GpuBuf::<Bf16>::alloc(nt * d); do_g.copy_from_host(&to_bf(&do_h));
        let hn1_g = GpuBuf::<Bf16>::alloc(nt * d); hn1_g.copy_from_host(&to_bf(&hn1_h));
        let og_g = GpuBuf::<Bf16>::alloc(h * 33); og_g.copy_from_host(&to_bf(&og_h));
        let dog_g = GpuBuf::<f32>::alloc_zero(h * 33);
        let dhn1_g = GpuBuf::<f32>::alloc_zero(nt * 32);

        unsafe {
            tm_attn_ogate_fwd(o_g.ptr, hn1_g.ptr, og_g.ptr, nt as i32, h as i32, hd as i32);
            tm_attn_ogate_bwd(o_g.ptr, do_g.ptr, hn1_g.ptr, og_g.ptr, dog_g.ptr, dhn1_g.ptr, nt as i32, h as i32, hd as i32);
        }
        let mut o_rec = vec![Bf16(0); nt * d]; o_g.copy_to_host(&mut o_rec);
        let mut do_out = vec![Bf16(0); nt * d]; do_g.copy_to_host(&mut do_out);
        let mut dog_out = vec![0.0f32; h * 33]; dog_g.copy_to_host(&mut dog_out);
        let mut dhn1_out = vec![0.0f32; nt * 32]; dhn1_g.copy_to_host(&mut dhn1_out);

        let mut ref_dog = vec![0.0f64; h * 33];
        let mut ref_dhn1 = vec![0.0f64; nt * 32];
        let mut rec_err = 0.0f64;
        let mut do_err = 0.0f64;
        for bt in 0..nt {
            for hi in 0..h {
                let mut dot = 0.0f64;
                for c in 0..32 {
                    dot += (Bf16::from_f32(hn1_h[bt * d + c]).to_f32() as f64) * (Bf16::from_f32(og_h[hi * 33 + c]).to_f32() as f64);
                }
                dot += Bf16::from_f32(og_h[hi * 33 + 32]).to_f32() as f64;
                let sig = 1.0 / (1.0 + (-dot).exp());
                let g = 2.0 * sig;
                let mut dg = 0.0f64;
                for e in 0..hd {
                    let idx = bt * d + hi * hd + e;
                    let ov = Bf16::from_f32(o_h[idx]).to_f32() as f64;
                    let dy = Bf16::from_f32(do_h[idx]).to_f32() as f64;
                    let yv = Bf16::from_f32((ov * g) as f32).to_f32() as f64;
                    let o_back = yv / g;
                    dg += dy * o_back;
                    rec_err = rec_err.max((o_rec[idx].to_f32() as f64 - ov).abs());
                    do_err = do_err.max((do_out[idx].to_f32() as f64 - dy * g).abs());
                }
                let dz = dg * g * (1.0 - sig);
                ref_dog[hi * 33 + 32] += dz;
                for c in 0..32 {
                    let xv = Bf16::from_f32(hn1_h[bt * d + c]).to_f32() as f64;
                    let wv = Bf16::from_f32(og_h[hi * 33 + c]).to_f32() as f64;
                    ref_dog[hi * 33 + c] += dz * xv;
                    ref_dhn1[bt * 32 + c] += dz * wv;
                }
            }
        }
        let og_err = dog_out.iter().zip(ref_dog.iter()).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0f64, f64::max);
        let ox_err = dhn1_out.iter().zip(ref_dhn1.iter()).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0f64, f64::max);
        assert!(og_err < 1e-3 && ox_err < 1e-3 && rec_err < 0.03 && do_err < 0.03,
            "ogate check failed: og={og_err} ox={ox_err} rec={rec_err} do={do_err}");

        // U-Net resid_x0_skip algebraic recovery check
        let n = nt * d;
        let xh: Vec<f32> = (0..n).map(|_| rng.normal(0.5)).collect();
        let x0h: Vec<f32> = (0..n).map(|_| rng.normal(0.5)).collect();
        let xsh: Vec<f32> = (0..n).map(|_| rng.normal(0.5)).collect();
        let dxh: Vec<f32> = (0..n).map(|_| rng.normal(0.5)).collect();
        let xg = GpuBuf::<Bf16>::alloc(n); xg.copy_from_host(&to_bf(&xh));
        let x0g = GpuBuf::<Bf16>::alloc(n); x0g.copy_from_host(&to_bf(&x0h));
        let xsg = GpuBuf::<Bf16>::alloc(n); xsg.copy_from_host(&to_bf(&xsh));
        let xmg = GpuBuf::<Bf16>::alloc(n);
        let dxg = GpuBuf::<Bf16>::alloc(n); dxg.copy_from_host(&to_bf(&dxh));
        let dx0g = GpuBuf::<f32>::alloc_zero(n);
        let dxsg = GpuBuf::<Bf16>::alloc(n);
        let rlg = GpuBuf::<Bf16>::alloc(1); rlg.copy_from_host(&[Bf16::from_f32(1.08)]);
        let xlg = GpuBuf::<Bf16>::alloc(1); xlg.copy_from_host(&[Bf16::from_f32(0.15)]);
        let slg = GpuBuf::<Bf16>::alloc(1); slg.copy_from_host(&[Bf16::from_f32(0.25)]);
        let drl = GpuBuf::<f32>::alloc_zero(1);
        let dxl = GpuBuf::<f32>::alloc_zero(1);
        let dsl = GpuBuf::<f32>::alloc_zero(1);
        unsafe {
            tm_resid_x0_skip_fwd(xg.ptr, x0g.ptr, xsg.ptr, xmg.ptr, rlg.ptr, xlg.ptr, slg.ptr, n as i64);
            tm_resid_x0_skip_bwd(dxg.ptr, xmg.ptr, x0g.ptr, xsg.ptr, dx0g.ptr, dxsg.ptr, rlg.ptr, xlg.ptr, slg.ptr, drl.ptr, dxl.ptr, dsl.ptr, n as i64);
        }
        let mut drl_h = [0.0f32]; drl.copy_to_host(&mut drl_h);
        let mut dsl_h = [0.0f32]; dsl.copy_to_host(&mut dsl_h);
        let exp_drl: f64 = dxh.iter().zip(xh.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let exp_dsl: f64 = dxh.iter().zip(xsh.iter()).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let u_err = (drl_h[0] as f64 - exp_drl).abs().max((dsl_h[0] as f64 - exp_dsl).abs());
        assert!(u_err < 0.25, "U-Net resid_x0_skip bwd failed: u_err={u_err}");
        println!("  [PASS] Attn ogate (og={og_err:.5}, x={ox_err:.5}, rec={rec_err:.4}) + U-Net resid_x0_skip bwd (err={u_err:.4})");
    }

    // 9. Blackwell NVFP4 MoE Experts (E2M1 SR unbiasedness + 128x4 swizzle Fwd/dX + 16x16 RHT dW with 100x outlier)
    unsafe {
        assert_eq!(tm_nvfp4_self_test(), 0, "NVFP4 MoE expert self-test failed");
        assert_eq!(tm_engram_self_test(), 0, "Engram Gate+Conv FD & Sparse Adam SR self-test failed");
    }
    // 11. End-to-End Engram DRAM vs VRAM parity check
    engram::run_engram_parity_test();

    // 12. SFT ignore_index (-100) masked Cross-Entropy exact zero-grad & exact loss check
    {
        let (n_rows, v) = (4usize, 64usize);
        let mut h_log = vec![Bf16(0); n_rows * v];
        let mut rng = Rng::new(314);
        for x in &mut h_log { *x = Bf16::from_f32(rng.normal(0.8)); }
        let g_log = GpuBuf::<Bf16>::alloc(n_rows * v); g_log.copy_from_host(&h_log);
        let g_tgt = GpuBuf::<i32>::alloc(n_rows); g_tgt.copy_from_host(&[-100, 5, -100, 17]);
        let g_ls = GpuBuf::<f32>::alloc_zero(1);
        unsafe {
            tm_ce_chunk_inplace(g_log.ptr, std::ptr::null(), g_tgt.ptr, std::ptr::null_mut(), g_ls.ptr, n_rows as i32, v as i32, 0.5, 15.0, 1);
        }
        let mut out_g = vec![Bf16(0); n_rows * v]; g_log.copy_to_host(&mut out_g);
        let mut out_l = [0.0f32]; g_ls.copy_to_host(&mut out_l);
        let masked_max = out_g[0..v].iter().chain(out_g[2*v..3*v].iter()).map(|x| x.to_f32().abs()).fold(0.0f32, f32::max);
        let active_max = out_g[v..2*v].iter().map(|x| x.to_f32().abs()).fold(0.0f32, f32::max);
        assert!(masked_max == 0.0 && active_max > 0.01 && out_l[0] > 0.5,
            "SFT masked CE check failed: masked_max={masked_max} active_max={active_max} loss={}", out_l[0]);
        println!("  [PASS] 12. SFT masked Cross-Entropy (ignore_index=-100: masked_grad={masked_max:.6}, active_grad={active_max:.4}, loss_sum={:.3})", out_l[0]);
    }

    // 13. Zero-Tax Full-State Resume exactness (4 continuous steps vs 2 -> save TSK2 -> resume -> 2 steps)
    {
        let mut cfg = Config::default_base();
        cfg.d = 256; cfg.l = 4; cfg.h = 4; cfg.kv_heads = 2; cfg.hd = 64; cfg.d_ff = 256; cfg.vocab = 256;
        cfg.seq_len = 64; cfg.mb = 2; cfg.grad_accum = 1; cfg.apply_sota_defaults(true);
        cfg.engram = true; cfg.engram_device = EngramDevice::Dram; cfg.engram_params = 65536; cfg.engram_heads = 2; cfg.engram_dhead = 16;
        cfg.kv_sconv = 4; cfg.swa_window = 32; cfg.swa_global_every = 2; cfg.attn_res_block = 2;
        cfg.fp8_gemm = false; cfg.no_grad_clip = true;
        cfg.validate();
        let mut rng = Rng::new(2026);
        let n_tok = cfg.mb * cfg.seq_len;
        let batches: Vec<(Vec<i32>, Vec<i32>)> = (0..4).map(|_| {
            let x = (0..n_tok).map(|_| (rng.next_u64() % cfg.vocab as u64) as i32).collect();
            let y = (0..n_tok).map(|_| (rng.next_u64() % cfg.vocab as u64) as i32).collect();
            (x, y)
        }).collect();

        // Reference: 4 continuous steps
        let mut m_ref = Model::new(cfg.clone(), false);
        let mut ref_losses = [0.0f32; 4];
        for s in 0..4 {
            m_ref.zero_adam_grads();
            ref_losses[s] = m_ref.forward_and_backward_microbatch(&batches[s].0, &batches[s].1, 0, true, true, n_tok);
            m_ref.optimizer_step(6e-4, 2.4e-3, 0.05);
        }

        // Split: 2 steps -> save TSK2 -> fresh Model::new -> load_resume_ckpt -> 2 steps
        let tmp_p = std::env::temp_dir().join("yunagi_selftest_resume.tsk2");
        let tmp_s = tmp_p.to_string_lossy().to_string();
        let mut m1_losses = [0.0f32; 2];
        {
            let mut m1 = Model::new(cfg.clone(), false);
            for s in 0..2 {
                m1.zero_adam_grads();
                m1_losses[s] = m1.forward_and_backward_microbatch(&batches[s].0, &batches[s].1, 0, true, true, n_tok);
                m1.optimizer_step(6e-4, 2.4e-3, 0.05);
            }
            m1.save_resume_ckpt(&tmp_s, 2);
        }
        let mut m2 = Model::new(cfg.clone(), false);
        let resumed_step = m2.load_resume_ckpt(&tmp_s);
        assert_eq!(resumed_step, 2);
        let _ = std::fs::remove_file(&tmp_s);
        let mut res_losses = [0.0f32; 4];
        res_losses[0] = m1_losses[0];
        res_losses[1] = m1_losses[1];
        for s in 2..4 {
            m2.zero_adam_grads();
            res_losses[s] = m2.forward_and_backward_microbatch(&batches[s].0, &batches[s].1, 0, true, true, n_tok);
            m2.optimizer_step(6e-4, 2.4e-3, 0.05);
        }
        let d2 = (res_losses[2] - ref_losses[2]).abs();
        let d3 = (res_losses[3] - ref_losses[3]).abs();
        assert!(d2 < 1e-4 && d3 < 1e-4, "Zero-tax resume mismatch: ref={:?} res={:?}", ref_losses, res_losses);
        println!("  [PASS] 13. Zero-Tax Full-State Resume (TSK2 v2, incl. SOTA v4 + DRAM Engram): step3_diff={d2:.6}, step4_diff={d3:.6}");
    }

    // 14. Causal KV Short-Conv (k_sconv + v_sconv) exact FP64 FD check (incl. GQA shape)
    // 15. GQA (8Q/2KV) + Sliding-Window Attention (W=32, T=96) FA2 exact FP64 FD check
    // 16. Block Attention Residuals (AttnRes, Kimi/Inkling-2) exact FP64 FD check
    unsafe {
        assert_eq!(tm_qkv_sconv_self_test(), 0, "KV short-conv self-test failed");
        assert_eq!(tm_gqa_swa_self_test(), 0, "GQA + SWA FA2 self-test failed");
        assert_eq!(tm_attn_res_self_test(), 0, "Block AttnRes self-test failed");
    }

    // 17. Looped Transformer Core (L=4, loop [1..3) x2 -> 6 eff layers) grad_ckpt=false vs grad_ckpt=true + grad_accum=2 parity
    {
        let mut cfg = Config::default_base();
        cfg.d = 256; cfg.l = 4; cfg.h = 4; cfg.kv_heads = 2; cfg.hd = 64; cfg.d_ff = 256; cfg.vocab = 256;
        cfg.seq_len = 64; cfg.mb = 2; cfg.grad_accum = 2; cfg.apply_sota_defaults(true);
        cfg.kv_sconv = 4; cfg.swa_window = 32; cfg.swa_global_every = 3; cfg.attn_res_block = 2;
        cfg.loop_start = 1; cfg.loop_end = 3; cfg.loop_passes = 2;
        cfg.fp8_gemm = false; cfg.no_grad_clip = true;
        cfg.validate();
        assert_eq!(cfg.exec_layers(), vec![0, 1, 2, 1, 2, 3]);

        let mut rng = Rng::new(4096);
        let n_tok = cfg.mb * cfg.seq_len;
        let batches: Vec<(Vec<i32>, Vec<i32>)> = (0..6).map(|_| {
            let x = (0..n_tok).map(|_| (rng.next_u64() % cfg.vocab as u64) as i32).collect();
            let y = (0..n_tok).map(|_| (rng.next_u64() % cfg.vocab as u64) as i32).collect();
            (x, y)
        }).collect();

        let run_3_steps = |grad_ckpt: bool| -> [f32; 3] {
            let mut c = cfg.clone();
            c.grad_ckpt = grad_ckpt;
            let mut m = Model::new(c, false);
            let mut losses = [0.0f32; 3];
            for s in 0..3 {
                m.zero_adam_grads();
                m.forward_and_backward_microbatch(&batches[0].0, &batches[0].1, 0, true, false, n_tok * 2);
                losses[s] = m.forward_and_backward_microbatch(&batches[1].0, &batches[1].1, 1, true, true, n_tok * 2);
                m.optimizer_step(6e-4, 2.4e-3, 0.05);
            }
            losses
        };
        let l_full = run_3_steps(false);
        let l_ckpt = run_3_steps(true);
        let max_diff = l_full.iter().zip(l_ckpt.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4 && l_full[2] < l_full[0] - 0.1,
            "Looped Core parity/convergence failed: full={:?} ckpt={:?} max_diff={max_diff}", l_full, l_ckpt);
        println!("  [PASS] 17. Looped Core (L=4->6 eff, grad_accum=2, AttnRes+GQA+SWA+sconv): full vs ckpt max_diff={max_diff:.6}, loss {:.3}->{:.3}", l_full[0], l_full[2]);
    }

    // 18. Multi-Token Prediction (MTP depth=1, w=0.3) convergence + TSK2 zero-tax resume with ALL 5 frontier extensions active!
    {
        let mut cfg = Config::default_base();
        cfg.d = 256; cfg.l = 4; cfg.h = 4; cfg.kv_heads = 2; cfg.hd = 64; cfg.d_ff = 256; cfg.vocab = 256;
        cfg.seq_len = 64; cfg.mb = 2; cfg.grad_accum = 2; cfg.apply_sota_defaults(true);
        cfg.kv_sconv = 4; cfg.swa_window = 32; cfg.swa_global_every = 3; cfg.attn_res_block = 2;
        cfg.loop_start = 1; cfg.loop_end = 3; cfg.loop_passes = 2;
        cfg.mtp_depth = 1; cfg.mtp_weight = 0.3;
        cfg.fp8_gemm = false; cfg.no_grad_clip = true;
        cfg.validate();

        let mut rng = Rng::new(7777);
        let n_tok = cfg.mb * cfg.seq_len;
        let x0: Vec<i32> = (0..n_tok).map(|_| (rng.next_u64() % cfg.vocab as u64) as i32).collect();
        let y0: Vec<i32> = (0..n_tok).map(|i| if (i + 1) % cfg.seq_len != 0 { x0[i + 1] } else { (rng.next_u64() % cfg.vocab as u64) as i32 }).collect();
        let x1: Vec<i32> = (0..n_tok).map(|_| (rng.next_u64() % cfg.vocab as u64) as i32).collect();
        let y1: Vec<i32> = (0..n_tok).map(|i| if (i + 1) % cfg.seq_len != 0 { x1[i + 1] } else { (rng.next_u64() % cfg.vocab as u64) as i32 }).collect();

        // Reference: 4 continuous steps
        let mut m_ref = Model::new(cfg.clone(), false);
        let mut ref_ntp = [0.0f32; 4];
        let mut ref_mtp = [0.0f32; 4];
        let denom_mtp = ((n_tok * 2 * (cfg.seq_len - 1)) / cfg.seq_len).max(1) as f32;
        for s in 0..4 {
            m_ref.zero_adam_grads();
            m_ref.forward_and_backward_microbatch(&x0, &y0, 0, true, false, n_tok * 2);
            ref_ntp[s] = m_ref.forward_and_backward_microbatch(&x1, &y1, 1, true, true, n_tok * 2);
            let mut ml = [0.0f32];
            m_ref.mtp.as_ref().unwrap().loss_sum.copy_to_host(&mut ml);
            ref_mtp[s] = ml[0] / (denom_mtp * 0.5);
            m_ref.optimizer_step(6e-4, 2.4e-3, 0.05);
        }

        // Split: 2 steps -> TSK2 save -> fresh Model -> resume -> 2 steps
        let tmp_p = std::env::temp_dir().join("yunagi_selftest_mtp.tsk2");
        let tmp_s = tmp_p.to_string_lossy().to_string();
        {
            let mut m1 = Model::new(cfg.clone(), false);
            for _ in 0..2 {
                m1.zero_adam_grads();
                m1.forward_and_backward_microbatch(&x0, &y0, 0, true, false, n_tok * 2);
                m1.forward_and_backward_microbatch(&x1, &y1, 1, true, false, n_tok * 2);
                m1.optimizer_step(6e-4, 2.4e-3, 0.05);
            }
            m1.save_resume_ckpt(&tmp_s, 2);
        }
        let mut m2 = Model::new(cfg.clone(), false);
        assert_eq!(m2.load_resume_ckpt(&tmp_s), 2);
        let _ = std::fs::remove_file(&tmp_s);
        let mut res_ntp = [0.0f32; 2];
        for s in 0..2 {
            m2.zero_adam_grads();
            m2.forward_and_backward_microbatch(&x0, &y0, 0, true, false, n_tok * 2);
            res_ntp[s] = m2.forward_and_backward_microbatch(&x1, &y1, 1, true, true, n_tok * 2);
            m2.optimizer_step(6e-4, 2.4e-3, 0.05);
        }
        let d2 = (res_ntp[0] - ref_ntp[2]).abs();
        let d3 = (res_ntp[1] - ref_ntp[3]).abs();
        assert!(ref_ntp[3] < ref_ntp[0] - 0.1 && ref_mtp[3] < ref_mtp[0] - 0.05 && d2 < 1e-4 && d3 < 1e-4,
            "MTP test failed: ntp={:?} mtp={:?} resume_diff=({d2},{d3})", ref_ntp, ref_mtp);
        println!("  [PASS] 18. Multi-Token Prediction (MTP depth=1, w=0.3 + ALL 5 frontier features): ntp {:.3}->{:.3}, mtp {:.3}->{:.3}, resume_diff=({d2:.6},{d3:.6})",
            ref_ntp[0], ref_ntp[3], ref_mtp[0], ref_mtp[3]);
    }

    println!("ALL 18 CUDA SELF-TESTS PASSED!");
}

// ============================================================================
// Binary Token Shard Reader (supports optional SFT .mask companion byte file!)
// ============================================================================
struct TokenShard {
    tokens: Vec<u16>,
    mask: Option<Vec<u8>>, // 1 = train on target token (Assistant), 0 = ignore (-100, User/Pad)
    n_tokens: usize,
}
impl TokenShard {
    fn open(path: &str, use_mask: bool) -> Self {
        let mut f = File::open(path).unwrap_or_else(|e| panic!("Failed to open {path}: {e}"));
        let len = f.metadata().unwrap().len() as usize;
        let n_tokens = len / 2;
        let mut tokens = vec![0u16; n_tokens];
        let raw = unsafe { std::slice::from_raw_parts_mut(tokens.as_mut_ptr() as *mut u8, n_tokens * 2) };
        f.read_exact(raw).unwrap();
        let mask_path = format!("{path}.mask");
        let mask = if use_mask && Path::new(&mask_path).exists() {
            let mut mf = File::open(&mask_path).unwrap_or_else(|e| panic!("Failed to open {mask_path}: {e}"));
            let mut m = vec![0u8; n_tokens];
            mf.read_exact(&mut m).unwrap();
            let active = m.iter().filter(|&&b| b != 0).count();
            println!("  [SFT] Loaded loss mask {mask_path} ({active}/{n_tokens} = {:.1}% assistant target tokens)", 100.0 * active as f64 / n_tokens.max(1) as f64);
            Some(m)
        } else {
            None
        };
        Self { tokens, mask, n_tokens }
    }
    fn read_batch(&mut self, starts: &[usize], seq_len: usize, xs: &mut [i32], ys: &mut [i32]) -> usize {
        let mut valid = 0usize;
        if let Some(ref m) = self.mask {
            for (j, &s) in starts.iter().enumerate() {
                let base = j * seq_len;
                let slice = &self.tokens[s..s + seq_len + 1];
                let mslice = &m[s..s + seq_len + 1];
                for t in 0..seq_len {
                    xs[base + t] = slice[t] as i32;
                    if mslice[t + 1] != 0 {
                        ys[base + t] = slice[t + 1] as i32;
                        valid += 1;
                    } else {
                        ys[base + t] = -100;
                    }
                }
            }
        } else {
            for (j, &s) in starts.iter().enumerate() {
                let base = j * seq_len;
                let slice = &self.tokens[s..s + seq_len + 1];
                for t in 0..seq_len {
                    xs[base + t] = slice[t] as i32;
                    ys[base + t] = slice[t + 1] as i32;
                }
                valid += seq_len;
            }
        }
        valid
    }
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 { let t = a % b; a = b; b = t; }
    a
}

fn eval_val_ppl(model: &mut Model, val: &mut TokenShard) -> f64 {
    let mb = model.cfg.mb;
    let t = model.cfg.seq_len;
    let n_seq = (val.n_tokens - 1) / t;
    let n_b = (384 / mb).min(n_seq / mb).max(1);
    let mut xs = vec![0i32; mb * t];
    let mut ys = vec![0i32; mb * t];
    let mut loss_tot = 0.0f64;
    let mut tok_tot = 0usize;
    for bi in 0..n_b {
        let starts: Vec<usize> = (0..mb).map(|j| ((bi * mb + j) % n_seq.max(1)) * t).collect();
        let valid = val.read_batch(&starts, t, &mut xs, &mut ys);
        if valid == 0 { continue; }
        let avg_l = model.forward_and_backward_microbatch(&xs, &ys, 0, false, true, valid) as f64;
        loss_tot += avg_l * (valid as f64);
        tok_tot += valid;
    }
    (loss_tot / tok_tot.max(1) as f64).min(20.0).exp()
}

fn parse_param_count(s: &str) -> usize {
    let s = s.trim().to_lowercase();
    let (num_s, mult) = if let Some(x) = s.strip_suffix('b') { (x, 1_000_000_000.0f64) }
        else if let Some(x) = s.strip_suffix('m') { (x, 1_000_000.0f64) }
        else if let Some(x) = s.strip_suffix('k') { (x, 1_000.0f64) }
        else { (s.as_str(), 1.0f64) };
    (num_s.trim().parse::<f64>().unwrap_or_else(|_| panic!("Invalid parameter count '{s}'")) * mult).round() as usize
}

fn parse_bool_val(s: &str) -> bool {
    match s.trim().to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        other => panic!("Invalid boolean value '{other}' in config file (use true/false)"),
    }
}

fn print_usage() {
    println!(r#"Yunagi — Memory-efficient LLM pretraining & SFT engine (Rust + CUDA)

USAGE:
  yunagi --config <FILE> [OPTIONS]

MODEL PROFILE:
  --config <FILE>        Model config file (see configs/*.conf for dense & MoE profiles)
                         Edit or copy any .conf file to define custom model architectures.

TRAINING & SCHEDULE:
  --sota                 Apply SOTA v4 recipe (WSD, NorMuon, ReLU^2, gates, U-Net, softcap)
  --sft                  Supervised fine-tuning mode (assistant-only .mask, 0.15x LR, 0 WD)
  --mb <N>               Override micro-batch size
  --grad-accum <N>       Override gradient accumulation steps
  --steps <N>            Override total optimizer steps
  --lr <F>               Override base Adam LR (also: --muon-lr, --muon-lr-scale, --embed-lr, --head-lr, --muon-wd, --warmup)
  --seed <N>             Override PRNG seed

PRECISION & VRAM ACCELERATION:
  --fp8-gemm / --no-fp8-gemm            FP8 Tensor Core dense GEMMs (sm_89+)
  --fp8-experts / --no-fp8-experts      FP8-SR MoE expert weights (2.02 B/p, sm_89+)
  --nvfp4-experts / --no-nvfp4-experts  NVFP4 Blackwell MoE experts (sm_100+/120)
  --grad-ckpt / --no-grad-ckpt          Activation checkpointing (or --ckpt-layers <K>)
  --auto-vram                           Auto-enable VRAM-maxed speed options for free GPU memory
  --cache-fp8-wt / --cache-fp4-wt       Cache transposed expert weights in spare VRAM

ENGRAM RUNTIME OVERRIDES (architecture keys live in --config):
  --engram               Enable Engram conditional memory
  --engram-device <D>    dram (Host RAM + pinned DMA) | vram (on-GPU)
  --engram-params <N>    Override total Engram params (e.g. 150m, 4b)
  --engram-lr <F>        Override Engram sparse Adam LR

DATA, CHECKPOINTS & ZERO-TAX RESUME:
  --train <BIN>          Training uint16 token shard (+ optional .mask for SFT)
  --val <BIN>            Validation uint16 token shard (+ optional .mask for SFT)
  --log <JSONL>          JSONL metrics output path
  --load-init <BIN>      Load weights-only checkpoint (TSKI v1)
  --save-ckpt <BIN>      Save weights-only checkpoint (TSKI v1)
  --save-resume <PATH>   Save full-state resumable snapshot (TSK2 v2, atomic rename)
  --resume <PATH>        Resume exact step/RNG/optimizer/Engram state (TSK2 v2)
  --ckpt-every <N>       Periodic checkpoint interval in steps
  --keep-last <N>        Rolling snapshot retention count (default: 3)
  --start-step <N>       Starting data cursor offset (for weights-only continuation)
  --synth                Synthetic benchmark mode (no dataset required)
  --self-test            Run all 13 CUDA/engine self-tests and exit
  -h, --help             Show this help message"#);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() <= 1 || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return;
    }

    let mut config_path: Option<String> = None;
    let mut train_path = String::new();
    let mut val_path = String::new();
    let mut log_path = String::new();
    let mut self_test = false;
    let mut synth = false;
    let mut ov_fp8_gemm: Option<bool> = None;
    let mut ov_fp8_experts: Option<bool> = None;
    let mut ov_nvfp4_experts: Option<bool> = None;
    let mut ov_grad_ckpt: Option<bool> = None;
    let mut ov_turbo_aol: Option<bool> = None;
    let mut ov_steps: Option<usize> = None;
    let mut ov_mb: Option<usize> = None;
    let mut ov_ga: Option<usize> = None;
    let mut ov_seed: Option<u64> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--self-test" => self_test = true,
            "--synth" => synth = true,
            "--config" => { i += 1; config_path = Some(args[i].clone()); }
            "--train" => { i += 1; train_path = args[i].clone(); }
            "--val" => { i += 1; val_path = args[i].clone(); }
            "--log" => { i += 1; log_path = args[i].clone(); }
            "--fp8-gemm" => ov_fp8_gemm = Some(true),
            "--no-fp8-gemm" => ov_fp8_gemm = Some(false),
            "--fp8-experts" => ov_fp8_experts = Some(true),
            "--no-fp8-experts" => ov_fp8_experts = Some(false),
            "--nvfp4-experts" => ov_nvfp4_experts = Some(true),
            "--no-nvfp4-experts" => ov_nvfp4_experts = Some(false),
            "--grad-ckpt" => ov_grad_ckpt = Some(true),
            "--no-grad-ckpt" => ov_grad_ckpt = Some(false),
            "--turbo-aol" => ov_turbo_aol = Some(true),
            "--no-turbo-aol" => ov_turbo_aol = Some(false),
            "--steps" => { i += 1; ov_steps = Some(args[i].parse().unwrap()); }
            "--mb" => { i += 1; ov_mb = Some(args[i].parse().unwrap()); }
            "--grad-accum" => { i += 1; ov_ga = Some(args[i].parse().unwrap()); }
            "--seed" => { i += 1; ov_seed = Some(args[i].parse().unwrap()); }
            "--lr" | "--muon-lr" | "--muon-lr-scale" | "--embed-lr" | "--head-lr" | "--warmup"
            | "--muon-wd" | "--final-lr-frac" | "--load-init" | "--dump-init" | "--save-ckpt"
            | "--save-resume" | "--resume" | "--ckpt-every" | "--keep-last" | "--start-step"
            | "--ckpt-layers" | "--engram-device" | "--engram-params" | "--engram-lr" => {
                i += 1; /* handled below */
            }
            "--cache-fp8-wt" | "--cache-fp4-wt" | "--auto-vram" | "--sota" | "--sft"
            | "--wsd" | "--no-normuon" | "--no-grad-clip" | "--engram" | "--no-engram" | "--profile" => {
                /* handled below */
            }
            other => {
                eprintln!("[yunagi] ERROR: Unknown argument '{other}'.");
                eprintln!("         Model architecture options (d, layers, heads, d_ff, experts, etc.) are configured via --config <FILE>.");
                eprintln!("         Run with --help to see supported CLI flags.");
                std::process::exit(1);
            }
        }
        i += 1;
    }

    if self_test {
        run_self_tests();
        return;
    }

    let cfg_file = match config_path {
        Some(p) => p,
        None => {
            eprintln!("[yunagi] ERROR: --config <FILE> is required (e.g. --config configs/dense-135m.conf).");
            eprintln!("         See configs/ for built-in dense & MoE model profiles, or run --help.");
            std::process::exit(1);
        }
    };
    let (mut cfg, sota_in_cfg) = Config::from_file(&cfg_file);

    if let Some(v) = ov_fp8_gemm { cfg.fp8_gemm = v; }
    if let Some(v) = ov_fp8_experts { cfg.fp8_experts = v; }
    if let Some(v) = ov_nvfp4_experts {
        cfg.nvfp4_experts = v;
        if v { cfg.fp8_experts = true; } // NVFP4 experts keep FP8-SR master weights (2.02 B/p)
    }
    if let Some(v) = ov_grad_ckpt { cfg.grad_ckpt = v; }
    if let Some(v) = ov_turbo_aol { cfg.turbo_aol = v; }
    if let Some(v) = ov_seed { cfg.seed = v; }
    if args.iter().any(|a| a == "--profile") { cfg.profile_detail = true; }
    if args.iter().any(|a| a == "--no-normuon") { cfg.normuon_beta2 = -1.0; }
    if args.iter().any(|a| a == "--sota") && !sota_in_cfg {
        cfg.apply_sota_defaults(false);
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--final-lr-frac") {
        cfg.final_lr_frac = args[pos + 1].parse().unwrap();
    }
    if args.iter().any(|a| a == "--wsd") { cfg.use_wsd = true; }
    if args.iter().any(|a| a == "--no-grad-clip") { cfg.no_grad_clip = true; }

    let is_sft = args.iter().any(|a| a == "--sft");
    if is_sft {
        // Supervised Fine-Tuning defaults: assistant-only loss mask (.mask), gentle 0.15x LR, 0 WD, short warmup
        cfg.lr *= 0.15;
        cfg.min_lr *= 0.15;
        cfg.muon_lr *= 0.15;
        cfg.muon_wd = 0.0;
        if let Some(elr) = cfg.embed_lr { cfg.embed_lr = Some(elr * 0.15); }
        if let Some(hlr) = cfg.head_lr { cfg.head_lr = Some(hlr * 0.15); }
        if cfg.engram_lr.is_none() {
            cfg.engram_lr = Some(if cfg.sota_arch { 0.004 } else { cfg.lr * 5.0 });
        }
        cfg.warmup = 10;
        cfg.final_lr_frac = 0.05;
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--lr") {
        let v: f32 = args[pos + 1].parse().unwrap();
        cfg.lr = v;
        cfg.min_lr = v * 0.1;
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--muon-lr") {
        cfg.muon_lr = args[pos + 1].parse().unwrap();
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--muon-lr-scale") {
        let s: f32 = args[pos + 1].parse().unwrap();
        cfg.muon_lr *= s;
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--embed-lr") {
        cfg.embed_lr = Some(args[pos + 1].parse().unwrap());
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--head-lr") {
        cfg.head_lr = Some(args[pos + 1].parse().unwrap());
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--warmup") {
        cfg.warmup = args[pos + 1].parse().unwrap();
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--muon-wd") {
        cfg.muon_wd = args[pos + 1].parse().unwrap();
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--load-init") {
        cfg.load_init = Some(args[pos + 1].clone());
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--dump-init") {
        cfg.dump_init = Some(args[pos + 1].clone());
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--ckpt-layers") {
        let k: usize = args[pos + 1].parse().unwrap();
        cfg.ckpt_layers = Some(k);
        cfg.grad_ckpt = k > 0;
    }
    if args.iter().any(|a| a == "--cache-fp8-wt") { cfg.cache_fp8_wt = true; }
    if args.iter().any(|a| a == "--cache-fp4-wt") { cfg.cache_fp4_wt = true; }
    if args.iter().any(|a| a == "--auto-vram") { cfg.auto_vram = true; }
    if args.iter().any(|a| a == "--engram") { cfg.engram = true; }
    if args.iter().any(|a| a == "--no-engram") { cfg.engram = false; }
    if let Some(pos) = args.iter().rposition(|a| a == "--engram-device") {
        cfg.engram = true;
        cfg.engram_device = match args[pos + 1].to_lowercase().as_str() {
            "dram" | "cpu" | "ram" => EngramDevice::Dram,
            "vram" | "gpu" | "cuda" => EngramDevice::Vram,
            other => panic!("Unknown --engram-device '{other}'. Use: dram | vram"),
        };
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--engram-params") {
        cfg.engram = true;
        cfg.engram_params = parse_param_count(&args[pos + 1]);
    }
    if let Some(pos) = args.iter().rposition(|a| a == "--engram-lr") {
        cfg.engram = true;
        cfg.engram_lr = Some(args[pos + 1].parse().unwrap());
    }
    if let Some(v) = ov_steps { cfg.steps = v; }
    if let Some(v) = ov_mb { cfg.mb = v; }
    if let Some(v) = ov_ga { cfg.grad_accum = v; }

    cfg.validate();

    let n_tok_cfg = cfg.mb * cfg.seq_len;
    let max_act_cols = (3 * cfg.d).max(2 * cfg.d_ff).max(2 * cfg.d_shared).max(2 * cfg.d_exp);
    let max_w_elems = (3 * cfg.d * cfg.d).max(2 * cfg.d_ff * cfg.d);
    let fp8_need_mb = (((n_tok_cfg * max_act_cols).max(max_w_elems) + 1_048_575) / 1_048_576 + 16).max(64);
    let fp8_mb = if cfg.fp8_gemm || cfg.fp8_experts { fp8_need_mb as i32 } else { 8 };
    unsafe { assert_eq!(tm_init(fp8_mb), 0); }
    let has_fp8_tc = unsafe { tm_has_fp8_tc() != 0 };
    let has_fp4_tc = unsafe { tm_has_fp4_tc() != 0 };
    let sm_ver = unsafe { tm_sm_version() };
    if cfg.nvfp4_experts && !has_fp4_tc {
        eprintln!("[yunagi] ERROR: --nvfp4-experts requires Blackwell sm_100+/sm_120 (CUDA 12.8+), detected sm_{sm_ver}.");
        eprintln!("         Use --fp8-experts on Ada/Hopper (sm_89/90) or BF16 Zero-G (--no-fp8-experts) on Ampere (sm_80/86).");
        std::process::exit(1);
    }
    if !has_fp8_tc {
        if cfg.fp8_experts {
            eprintln!("[yunagi] ERROR: --fp8-experts requires sm_89+ (Ada/Hopper/Blackwell FP8 Tensor Cores), detected sm_{sm_ver}.");
            eprintln!("         Use BF16 Zero-G (--no-fp8-experts, 3.02 B/p) on Ampere sm_80/86 GPUs.");
            std::process::exit(1);
        }
        if cfg.fp8_gemm {
            println!("  [yunagi] GPU is sm_{sm_ver} (< sm_89): auto-disabling --fp8-gemm -> native BF16 Tensor Cores (zero FP8 fallback overhead)");
            cfg.fp8_gemm = false;
        }
    }

    let mut model = Model::new(cfg.clone(), synth);
    if let Some(ref dump_path) = cfg.dump_init {
        model.dump_init_bin(dump_path);
        return;
    }
    if let Some(ref init_path) = cfg.load_init {
        model.load_init_bin(init_path);
    }
    model.print_memory_summary();

    let n_tok = cfg.mb * cfg.seq_len;
    let toks_per_step = n_tok * cfg.grad_accum;

    if synth {
        // Synthetic speed + live VRAM proof (ideal for 10B-A1B MoE benchmark!)
        let mut rng = Rng::new(777);
        let xs: Vec<i32> = (0..n_tok).map(|_| (rng.next_u64() % cfg.vocab as u64) as i32).collect();
        let ys: Vec<i32> = (0..n_tok).map(|_| (rng.next_u64() % cfg.vocab as u64) as i32).collect();
        for step in 1..=cfg.steps {
            unsafe { tm_sync(); }
            let ts = Instant::now();
            model.zero_adam_grads();
            let mut loss_acc = 0.0f32;
            for bi in 0..cfg.grad_accum {
                let is_last = bi + 1 == cfg.grad_accum;
                loss_acc = model.forward_and_backward_microbatch(&xs, &ys, bi, true, is_last, toks_per_step);
            }
            unsafe { tm_sync(); }
            let t_fb = ts.elapsed().as_secs_f64();
            let to = Instant::now();
            let imb = model.optimizer_step(cfg.lr, cfg.muon_lr, cfg.muon_wd);
            unsafe { tm_sync(); }
            let t_opt = to.elapsed().as_secs_f64();
            let dt = t_fb + t_opt;
            let mut free_b = 0usize;
            let mut tot_b = 0usize;
            unsafe { tm_mem_info(&mut free_b, &mut tot_b); }
            let used_gib = (tot_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "  [synth step {:2}/{}] loss={:.3} | fwd+bwd={:6.1}ms opt={:6.1}ms | {:7.1}K tok/s | imb={:.2} | GPUUsed={:.2} GiB",
                step, cfg.steps, loss_acc, t_fb * 1e3, t_opt * 1e3,
                (toks_per_step as f64 / dt) / 1e3, imb, used_gib
            );
        }
        return;
    }

    let mut train = TokenShard::open(&train_path, is_sft || Path::new(&format!("{train_path}.mask")).exists());
    let mut val = TokenShard::open(&val_path, is_sft || Path::new(&format!("{val_path}.mask")).exists());
    let n_seq = (train.n_tokens - 1) / cfg.seq_len;
    let mut stride = 999_983 % n_seq.max(1);
    if stride == 0 { stride = 1; }
    while n_seq > 1 && gcd(stride, n_seq) != 1 {
        stride = (stride + 2) % n_seq;
        if stride == 0 { stride = 1; }
    }

    let save_ckpt: Option<String> = args.iter().rposition(|a| a == "--save-ckpt").map(|p| args[p + 1].clone());
    let save_resume: Option<String> = args.iter().rposition(|a| a == "--save-resume").map(|p| args[p + 1].clone());
    let resume_path: Option<String> = args.iter().rposition(|a| a == "--resume").map(|p| args[p + 1].clone());
    let ckpt_every: usize = args.iter().rposition(|a| a == "--ckpt-every").map(|p| args[p + 1].parse().unwrap()).unwrap_or(0);
    let keep_last: usize = args.iter().rposition(|a| a == "--keep-last").map(|p| args[p + 1].parse().unwrap()).unwrap_or(3);
    let start_step: usize = args.iter().rposition(|a| a == "--start-step").map(|p| args[p + 1].parse().unwrap()).unwrap_or(0);

    let resumed_step = if let Some(ref rp) = resume_path {
        model.load_resume_ckpt(rp)
    } else {
        0
    };
    let mut log_f = if !log_path.is_empty() {
        if let Some(p) = Path::new(&log_path).parent() { let _ = std::fs::create_dir_all(p); }
        let f = if resumed_step > 0 {
            OpenOptions::new().create(true).append(true).open(&log_path).unwrap()
        } else {
            OpenOptions::new().create(true).write(true).truncate(true).open(&log_path).unwrap()
        };
        Some(f)
    } else { None };

    let p0 = eval_val_ppl(&mut model, &mut val);
    let t0 = Instant::now();
    let mut eval_sec_acc = 0.0f64;
    println!("  step={:5} ({:5.1}M tok) | val_ppl={p0:8.2}{}", resumed_step, (resumed_step * toks_per_step) as f64 / 1e6, if resumed_step > 0 { " (resumed)" } else { "" });
    if resumed_step == 0 {
        if let Some(f) = &mut log_f {
            let _ = writeln!(f, "{{\"step\": 0, \"tokens\": 0, \"elapsed_sec\": 0.0, \"train_sec\": 0.0, \"tok_per_sec\": 0.0, \"val_ppl\": {p0:.3}}}");
        }
    }

    let mut xs = vec![0i32; n_tok];
    let mut ys = vec![0i32; n_tok];
    let mut last_ppl = p0;
    let mut steady_t0: Option<Instant> = None;
    let mut steady_toks = 0usize;
    let mut saved_resume_steps: Vec<String> = Vec::new();
    let first_step = resumed_step + 1;

    let base_wd = cfg.muon_wd;
    for step in first_step..=cfg.steps {
        let lr = if cfg.use_wsd {
            // WSD trapezoidal schedule (matches nanochat: linear warmup -> constant -> 65% linear warmdown to 0.05x)
            let it = step - 1;
            let wd_iters = ((0.65 * cfg.steps as f64).round() as usize).max(1);
            let mult = if it < cfg.warmup {
                (it + 1) as f32 / cfg.warmup.max(1) as f32
            } else if it <= cfg.steps.saturating_sub(wd_iters) {
                1.0f32
            } else {
                let prog = (cfg.steps - it) as f32 / wd_iters as f32;
                prog * 1.0 + (1.0 - prog) * cfg.final_lr_frac
            };
            cfg.lr * mult
        } else if step <= cfg.warmup {
            cfg.lr * (step as f32 / cfg.warmup.max(1) as f32)
        } else {
            let prog = ((step - cfg.warmup) as f32 / (cfg.steps.saturating_sub(cfg.warmup).max(1)) as f32).min(1.0);
            cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let muon_lr = cfg.muon_lr * (lr / cfg.lr.max(1e-12));
        let wd_cur = if cfg.use_wsd {
            base_wd * 0.5 * (1.0 + (std::f32::consts::PI * (step - 1) as f32 / cfg.steps.max(1) as f32).cos())
        } else {
            base_wd
        };
        if cfg.use_wsd {
            // Momentum warmup 0.85 -> 0.97 (first 400 steps), warmdown 0.97 -> 0.90 over last 65% (matches nanochat!)
            let it = step - 1;
            let wd_iters = ((0.65 * cfg.steps as f64).round() as usize).max(1);
            let wd_start = cfg.steps.saturating_sub(wd_iters);
            model.cfg.muon_beta = if it < 400 {
                let f = it as f32 / 400.0;
                (1.0 - f) * 0.85 + f * 0.97
            } else if it >= wd_start {
                let f = (it - wd_start) as f32 / wd_iters as f32;
                (1.0 - f) * 0.97 + f * 0.90
            } else {
                0.97
            };
        }

        if step == resumed_step + 10 { steady_t0 = Some(Instant::now()); steady_toks = 0; }

        let do_eval = matches!(step, 25 | 50 | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 | 1100 | 1200)
            || (step > 1200 && step % 1000 == 0)
            || step == cfg.steps;
        let do_print = step <= resumed_step + 5 || do_eval || step % 50 == 0;

        model.zero_adam_grads();
        let seq_base = (start_step + step - 1) * (cfg.grad_accum * cfg.mb);
        let mut loss_acc = 0.0f32;
        if train.mask.is_some() {
            // Exact assistant-only token count across all grad_accum microbatches in this step
            let mut mbs_x = vec![vec![0i32; n_tok]; cfg.grad_accum];
            let mut mbs_y = vec![vec![0i32; n_tok]; cfg.grad_accum];
            let mut step_valid = 0usize;
            for bi in 0..cfg.grad_accum {
                let starts: Vec<usize> = (0..cfg.mb)
                    .map(|j| (((seq_base + bi * cfg.mb + j) * stride + 12345) % n_seq) * cfg.seq_len)
                    .collect();
                step_valid += train.read_batch(&starts, cfg.seq_len, &mut mbs_x[bi], &mut mbs_y[bi]);
            }
            let denom = step_valid.max(1);
            for bi in 0..cfg.grad_accum {
                let is_last = bi + 1 == cfg.grad_accum;
                loss_acc = model.forward_and_backward_microbatch(&mbs_x[bi], &mbs_y[bi], bi, true, is_last && do_print, denom);
            }
        } else {
            for bi in 0..cfg.grad_accum {
                let starts: Vec<usize> = (0..cfg.mb)
                    .map(|j| (((seq_base + bi * cfg.mb + j) * stride + 12345) % n_seq) * cfg.seq_len)
                    .collect();
                train.read_batch(&starts, cfg.seq_len, &mut xs, &mut ys);
                let is_last = bi + 1 == cfg.grad_accum;
                loss_acc = model.forward_and_backward_microbatch(&xs, &ys, bi, true, is_last && do_print, toks_per_step);
            }
        }
        let imb = model.optimizer_step(lr, muon_lr, wd_cur);
        if step >= resumed_step + 10 { steady_toks += toks_per_step; }

        let tok_n = step * toks_per_step;
        let session_tok_n = (step - resumed_step) * toks_per_step;
        let dt_wall = t0.elapsed().as_secs_f64();
        let dt_train = (dt_wall - eval_sec_acc).max(1e-3);
        let tps = session_tok_n as f64 / dt_train;
        if do_print {
            println!(
                "  [step {:5}/{} | {:6.1}M | {:6.1}s | {:6.1}K tok/s] lr={:.2e} loss={:.3}{}",
                step, cfg.steps, tok_n as f64 / 1e6, dt_train, tps / 1e3, lr, loss_acc,
                if cfg.n_experts > 0 { format!(" imb={imb:.2}") } else { String::new() }
            );
        }
        if do_eval {
            let te0 = Instant::now();
            let vp = eval_val_ppl(&mut model, &mut val);
            eval_sec_acc += te0.elapsed().as_secs_f64();
            last_ppl = vp;
            let mut free_b = 0usize;
            let mut tot_b = 0usize;
            unsafe { tm_mem_info(&mut free_b, &mut tot_b); }
            let used_gib = (tot_b - free_b) as f64 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "  >>> VAL @ step {:5} ({:6.1}M tok, train={:6.1}s, wall={:6.1}s): val_ppl={:7.2} | GPUUsed={:.2} GiB",
                step, tok_n as f64 / 1e6, dt_train, dt_wall, vp, used_gib
            );
            assert!(vp.is_finite() && loss_acc.is_finite(), "Healthcheck FAILED: non-finite loss/ppl at step {step} (loss={loss_acc}, val_ppl={vp})");
            if let Some(f) = &mut log_f {
                let _ = writeln!(
                    f,
                    "{{\"step\": {step}, \"tokens\": {tok_n}, \"elapsed_sec\": {:.2}, \"train_sec\": {:.2}, \"tok_per_sec\": {:.1}, \"val_ppl\": {vp:.3}}}",
                    dt_wall, dt_train, tps
                );
                let _ = f.flush();
            }
        }
        if let Some(ref ckpt_path) = save_ckpt {
            if ckpt_every > 0 && step % ckpt_every == 0 && step < cfg.steps {
                let p = format!("{ckpt_path}.step{step}");
                model.save_checkpoint_bin(&p);
            }
        }
        if let Some(ref res_path) = save_resume {
            if ckpt_every > 0 && step % ckpt_every == 0 && step < cfg.steps {
                // Atomic latest + optional rolling step archive pruned to keep_last!
                model.save_resume_ckpt(res_path, step);
                if keep_last > 1 {
                    let arch = format!("{res_path}.step{step}");
                    let _ = std::fs::copy(res_path, &arch);
                    saved_resume_steps.push(arch);
                    while saved_resume_steps.len() > keep_last {
                        let old = saved_resume_steps.remove(0);
                        let _ = std::fs::remove_file(&old);
                    }
                }
            }
        }
        // Graceful on-demand pause: touch 'PAUSE' (or '<save_resume>.pause') to snapshot cleanly and exit!
        let pause_hit = Path::new("PAUSE").exists()
            || save_resume.as_ref().map(|p| Path::new(&format!("{p}.pause")).exists()).unwrap_or(false);
        if pause_hit {
            let out_p = save_resume.clone().unwrap_or_else(|| format!("checkpoints/{}_pause.tsk2", cfg.name));
            println!("\n  [PAUSE] Graceful pause trigger detected at step {step} — saving atomic zero-tax snapshot -> {out_p}");
            model.save_resume_ckpt(&out_p, step);
            let _ = std::fs::remove_file("PAUSE");
            if let Some(ref p) = save_resume { let _ = std::fs::remove_file(format!("{p}.pause")); }
            println!("  [PAUSE] Exited cleanly! Resume with zero tax via: --resume {out_p}");
            return;
        }
    }
    if let Some(ref ckpt_path) = save_ckpt {
        model.save_checkpoint_bin(ckpt_path);
    }
    if let Some(ref res_path) = save_resume {
        model.save_resume_ckpt(res_path, cfg.steps);
    }
    let wall_tot = t0.elapsed().as_secs_f64();
    let train_tot = (wall_tot - eval_sec_acc).max(1e-3);
    let steady_tps = steady_t0.map(|s| steady_toks as f64 / (s.elapsed().as_secs_f64() - eval_sec_acc).max(1e-3)).unwrap_or(0.0);
    println!(
        "\nDONE [yunagi {}] train={:.1}s (wall={:.1}s, eval={:.1}s) | steady={:.1}K tok/s | final_val_ppl={:.2}",
        cfg.name, train_tot, wall_tot, eval_sec_acc, steady_tps / 1e3, last_ppl
    );
}

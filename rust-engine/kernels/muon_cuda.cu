// Tsuki-Muon V2: Pure Blackwell CUDA 13.5 + cublasLt FP8 E4M3 + Zero-G Muon (3.02 B/p BF16 / 2.02 B/p FP8 Experts)
// Zero Python, zero PyTorch — clean standalone C ABI for tsuki-muon Rust engine.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <unordered_map>
#include <algorithm>

static cudaStream_t s_stream = nullptr;
static cublasHandle_t s_cublas = nullptr;
static cublasLtHandle_t s_cublaslt = nullptr;
static void* s_lt_ws = nullptr;
static const size_t S_LT_WS_BYTES = 32ULL * 1024ULL * 1024ULL;

static __nv_fp8_e4m3* s_fp8_a = nullptr;
static __nv_fp8_e4m3* s_fp8_b = nullptr;
static size_t s_fp8_cap = 0;
static float* s_fp8_scales = nullptr; // [0:amax_a, 1:scale_a, 2:inv_scale_a, 3:amax_b, 4:scale_b, 5:inv_scale_b]
static __nv_bfloat16* s_attn_sp = nullptr;
static __nv_bfloat16* s_attn_dp = nullptr;
static __nv_bfloat16* s_attn_bhtd = nullptr;
static size_t s_attn_sp_cap = 0;
static size_t s_attn_bhtd_cap = 0;

static const int N_EXP_STREAMS = 8;
static cudaStream_t s_exp_streams[N_EXP_STREAMS] = {nullptr};
static cudaEvent_t s_exp_start = nullptr;
static cudaEvent_t s_exp_done[N_EXP_STREAMS] = {nullptr};
static void* s_exp_lt_ws[N_EXP_STREAMS] = {nullptr};
static const size_t S_EXP_LT_WS_BYTES = 8ULL * 1024ULL * 1024ULL;
static __nv_fp8_e4m3* s_exp_a[N_EXP_STREAMS] = {nullptr};
static __nv_fp8_e4m3* s_exp_b[N_EXP_STREAMS] = {nullptr};
static __nv_bfloat16* s_exp_dw[N_EXP_STREAMS] = {nullptr};
static size_t s_exp_buf_cap = 0;

struct TmFp8Plan {
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDesc_t stream_desc[N_EXP_STREAMS]; // race-free per-stream descriptors!
    cublasLtMatrixLayout_t layA;
    cublasLtMatrixLayout_t layB;
    cublasLtMatrixLayout_t layC;
    cublasLtMatmulAlgo_t algo;
    bool valid;
};
static std::unordered_map<uint64_t, TmFp8Plan> s_fp8_cache;

#define TM_CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "[tsuki-muon] CUDA error %d (%s) at %s:%d\n", (int)e, cudaGetErrorString(e), __FILE__, __LINE__); return (int)e; } } while(0)

// ============================================================================
// 0. Runtime Init & Memory Management
// ============================================================================
extern "C" int tm_init(int fp8_scratch_mb) {
    if (!s_stream) {
        TM_CHECK_CUDA(cudaStreamCreateWithFlags(&s_stream, cudaStreamNonBlocking));
    }
    if (!s_cublas) {
        cublasStatus_t st = cublasCreate(&s_cublas);
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        cublasSetMathMode(s_cublas, CUBLAS_DEFAULT_MATH);
        cublasSetStream(s_cublas, s_stream);
    }
    if (!s_cublaslt) {
        cublasStatus_t st = cublasLtCreate(&s_cublaslt);
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        TM_CHECK_CUDA(cudaMalloc(&s_lt_ws, S_LT_WS_BYTES));
        TM_CHECK_CUDA(cudaMalloc(&s_fp8_scales, 8 * sizeof(float)));
        TM_CHECK_CUDA(cudaEventCreateWithFlags(&s_exp_start, cudaEventDisableTiming));
        for (int i = 0; i < N_EXP_STREAMS; ++i) {
            TM_CHECK_CUDA(cudaStreamCreateWithFlags(&s_exp_streams[i], cudaStreamNonBlocking));
            TM_CHECK_CUDA(cudaEventCreateWithFlags(&s_exp_done[i], cudaEventDisableTiming));
            TM_CHECK_CUDA(cudaMalloc(&s_exp_lt_ws[i], S_EXP_LT_WS_BYTES));
        }
    }
    size_t want = (size_t)(fp8_scratch_mb > 0 ? fp8_scratch_mb : 32) * 1024ULL * 1024ULL;
    if (want > s_fp8_cap) {
        if (s_fp8_a) cudaFree(s_fp8_a);
        if (s_fp8_b) cudaFree(s_fp8_b);
        TM_CHECK_CUDA(cudaMalloc(&s_fp8_a, want));
        TM_CHECK_CUDA(cudaMalloc(&s_fp8_b, want));
        s_fp8_cap = want;
    }
    return 0;
}

extern "C" void* tm_malloc(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0) bytes = 16;
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        fprintf(stderr, "[tsuki-muon] cudaMalloc(%.2f MiB) failed: %s\n", (double)bytes / 1048576.0, cudaGetErrorString(e));
        return nullptr;
    }
    return p;
}

extern "C" void tm_free(void* p) { if (p) cudaFree(p); }
extern "C" int tm_memset_zero(void* p, size_t bytes) { TM_CHECK_CUDA(cudaMemsetAsync(p, 0, bytes, s_stream)); return 0; }
extern "C" int tm_h2d(void* dst, const void* src, size_t bytes) { TM_CHECK_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s_stream)); return 0; }
extern "C" int tm_d2h(void* dst, const void* src, size_t bytes) { TM_CHECK_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, s_stream)); return 0; }
extern "C" int tm_d2d(void* dst, const void* src, size_t bytes) { TM_CHECK_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s_stream)); return 0; }
extern "C" int tm_sync() { TM_CHECK_CUDA(cudaStreamSynchronize(s_stream)); return 0; }
extern "C" int tm_mem_info(size_t* free_b, size_t* total_b) { TM_CHECK_CUDA(cudaMemGetInfo(free_b, total_b)); return 0; }

// ============================================================================
// 1. Device Helpers: Philox-4x32-7 RNG, Unbiased BF16 SR & Unbiased FP8 E4M3 SR
// ============================================================================
__device__ __forceinline__ uint32_t philox_u32(uint32_t seed, uint32_t idx) {
    uint32_t c0 = idx, c1 = seed, c2 = 0x9E3779B9u, c3 = 0xBB67AE85u;
    uint32_t k0 = seed ^ 0xA3C59AC3u, k1 = (seed * 1664525u + 1013904223u);
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

__device__ __forceinline__ float rand_u01(uint32_t seed, uint32_t idx) {
    return (float)(philox_u32(seed, idx) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16_sr(float x, uint32_t seed, uint32_t idx) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7F800000u) == 0x7F800000u) return __float2bfloat16(x);
    uint32_t r = philox_u32(seed, idx) & 0xFFFFu;
    uint32_t rounded = (bits + r) & 0xFFFF0000u;
    return __float2bfloat16(__uint_as_float(rounded));
}

// Exact unbiased FP32 -> FP8 E4M3 stochastic rounding (valid for all normals, subnormals, zero, +/-448)
__device__ __forceinline__ uint8_t fp8_step_mag(uint8_t raw, int delta) {
    uint8_t sign = raw & 0x80u;
    int mag = (int)(raw & 0x7Fu) + delta;
    if (mag < 0) return (uint8_t)((sign ^ 0x80u) | 1u); // cross zero into opposite sign min subnormal
    if (mag > 0x7Eu) mag = 0x7Eu; // max finite E4M3 = 448.0 (0x7E; 0x7F is NaN!)
    if (mag == 0) return 0u;
    return (uint8_t)(sign | (uint8_t)mag);
}

__device__ __forceinline__ __nv_fp8_e4m3 f32_to_fp8_e4m3_sr(float y, uint32_t seed, uint32_t idx) {
    y = fminf(fmaxf(y, -448.0f), 448.0f);
    __nv_fp8_e4m3 q_near(y);
    float v_near = (float)q_near;
    if (v_near == y) return q_near;
    uint8_t raw_near = q_near.__x;
    uint8_t raw_other;
    float v_lo, v_hi;
    uint8_t raw_lo, raw_hi;
    if (v_near < y) {
        // Need next higher representable value toward +inf
        int dir = (v_near >= 0.0f) ? +1 : -1;
        raw_other = (v_near == 0.0f) ? 0x01u : fp8_step_mag(raw_near, dir);
        raw_lo = raw_near; v_lo = v_near;
        raw_hi = raw_other;
        __nv_fp8_e4m3 qh; qh.__x = raw_hi; v_hi = (float)qh;
    } else {
        // v_near > y: need next lower representable value toward -inf
        int dir = (v_near <= 0.0f) ? +1 : -1;
        raw_other = (v_near == 0.0f) ? 0x81u : fp8_step_mag(raw_near, dir);
        raw_hi = raw_near; v_hi = v_near;
        raw_lo = raw_other;
        __nv_fp8_e4m3 ql; ql.__x = raw_lo; v_lo = (float)ql;
    }
    float span = v_hi - v_lo;
    float p_hi = (span > 1e-12f) ? ((y - v_lo) / span) : 0.0f;
    __nv_fp8_e4m3 out;
    out.__x = (rand_u01(seed, idx) < p_hi) ? raw_hi : raw_lo;
    return out;
}

// ============================================================================
// 2. cuBLAS BF16 & Blackwell cublasLt FP8 E4M3 GEMMs (Row-Major!)
// ============================================================================
extern "C" int tm_gemm_bf16(
    int trans_a, int trans_b, int m, int n, int k,
    float alpha, const __nv_bfloat16* a, int lda,
    const __nv_bfloat16* b, int ldb,
    float beta, __nv_bfloat16* c, int ldc
) {
    // Row-major C[m,n] = op(A)*op(B) <=> Col-major C^T[n,m] = op(B)^T * op(A)^T
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = cublasGemmEx(
        s_cublas, op_b, op_a, n, m, k,
        &alpha, b, CUDA_R_16BF, ldb, a, CUDA_R_16BF, lda,
        &beta, c, CUDA_R_16BF, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

extern "C" int tm_gemm_bf16_to_f32(
    int trans_a, int trans_b, int m, int n, int k,
    float alpha, const __nv_bfloat16* a, int lda,
    const __nv_bfloat16* b, int ldb,
    float beta, float* c, int ldc
) {
    cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t st = cublasGemmEx(
        s_cublas, op_b, op_a, n, m, k,
        &alpha, b, CUDA_R_16BF, ldb, a, CUDA_R_16BF, lda,
        &beta, c, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

__global__ void k_tm_zero2(float* s) { if (threadIdx.x == 0) { s[0] = 0.0f; s[3] = 0.0f; } }
__global__ void k_tm_zero1(float* s) { if (threadIdx.x == 0) { s[0] = 0.0f; } }

__global__ void k_tm_bf16_amax(const __nv_bfloat16* __restrict__ x, int64_t n, float* __restrict__ amax_out) {
    float mx = 0.0f;
    int64_t n8 = n >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (int64_t)gridDim.x * blockDim.x) {
        uint4 v = x8[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    int64_t tail = (n8 << 3) + (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tail < n) mx = fmaxf(mx, fabsf(__bfloat162float(x[tail])));
    for (int sh = 16; sh > 0; sh >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, sh));
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, sh));
        if (lane == 0 && v > 0.0f) atomicMax((int*)amax_out, __float_as_int(v));
    }
}

__global__ void k_tm_finalize2(float* s) {
    if (threadIdx.x == 0) {
        float aa = fmaxf(s[0], 1e-6f), ab = fmaxf(s[3], 1e-6f);
        s[1] = aa / 448.0f; s[2] = 448.0f / aa;
        s[4] = ab / 448.0f; s[5] = 448.0f / ab;
    }
}

__global__ void k_tm_finalize1(float* s) {
    if (threadIdx.x == 0) {
        float aa = fmaxf(s[0], 1e-6f);
        s[1] = aa / 448.0f; s[2] = 448.0f / aa;
    }
}

__global__ void k_tm_bf16_to_fp8(const __nv_bfloat16* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst,
                                 const float* __restrict__ inv_s_ptr, int64_t n) {
    float inv_s = *inv_s_ptr;
    int64_t n8 = n >> 3;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        uint4 v = reinterpret_cast<const uint4*>(src)[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint2 out8;
        __nv_fp8_e4m3* o = reinterpret_cast<__nv_fp8_e4m3*>(&out8);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            o[2 * j]     = __nv_fp8_e4m3(f.x * inv_s);
            o[2 * j + 1] = __nv_fp8_e4m3(f.y * inv_s);
        }
        reinterpret_cast<uint2*>(dst)[i] = out8;
    } else {
        int64_t idx = (n8 << 3) + (i - n8);
        if (idx < n) dst[idx] = __nv_fp8_e4m3(__bfloat162float(src[idx]) * inv_s);
    }
}

__global__ void k_tm_bf16_to_fp8_trans32(const __nv_bfloat16* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst,
                                         const float* __restrict__ inv_s_ptr, int rows, int cols) {
    __shared__ __nv_fp8_e4m3 tile[32][33];
    float inv_s = *inv_s_ptr;
    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * 32, by = blockIdx.y * 32;
    int x = bx + tx;
    if (x < cols) {
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            int y = by + ty + k;
            if (y < rows) tile[ty + k][tx] = __nv_fp8_e4m3(__bfloat162float(src[(int64_t)y * cols + x]) * inv_s);
        }
    }
    __syncthreads();
    int ox = by + tx;
    if (ox < rows) {
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            int oy = bx + ty + k;
            if (oy < cols) dst[(int64_t)oy * rows + ox] = tile[tx][ty + k];
        }
    }
}

// Fast 32x32 shared-memory FP8 transpose (for native FP8 expert weight dX backward!)
__global__ void k_tm_fp8_trans32(const __nv_fp8_e4m3* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst,
                                 int rows, int cols) {
    __shared__ __nv_fp8_e4m3 tile[32][33];
    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * 32, by = blockIdx.y * 32;
    int x = bx + tx;
    if (x < cols) {
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            int y = by + ty + k;
            if (y < rows) tile[ty + k][tx] = src[(int64_t)y * cols + x];
        }
    }
    __syncthreads();
    int ox = by + tx;
    if (ox < rows) {
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            int oy = bx + ty + k;
            if (oy < cols) dst[(int64_t)oy * rows + ox] = tile[tx][ty + k];
        }
    }
}

static TmFp8Plan* tm_get_fp8_plan(int M, int N, int K, int ldc, bool out_is_f32,
                                  const void* sample_a = nullptr, const void* sample_b = nullptr, void* sample_c = nullptr) {
    uint64_t key = ((uint64_t)M * 0x9e3779b97f4a7c15ULL)
        ^ ((uint64_t)N * 0xbf58476d1ce4e5b9ULL)
        ^ ((uint64_t)K * 0x94d049bb133111ebULL)
        ^ ((uint64_t)ldc * 0x2545f4914f6cdd1dULL)
        ^ (out_is_f32 ? 1ULL : 0ULL);
    auto it = s_fp8_cache.find(key);
    if (it != s_fp8_cache.end()) return &it->second;

    TmFp8Plan p{};
    p.valid = false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cudaDataType_t outType = out_is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    int8_t fast_accum = 1;
    if (cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
        const float* sa_init = &s_fp8_scales[1];
        const float* sb_init = &s_fp8_scales[4];
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb_init, sizeof(sb_init));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa_init, sizeof(sa_init));
        cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&p.layC, outType, N, M, ldc);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = (sample_a != nullptr) ? S_LT_WS_BYTES : S_EXP_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));
        cublasLtMatmulHeuristicResult_t res[8];
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(s_cublaslt, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 8, res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
            int best = 0;
            float best_ms = 1e30f;
            if (returned > 1 && sample_a && sample_b && sample_c) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0); cudaEventCreate(&e1);
                float al = 1.0f, be = 0.0f;
                for (int r = 0; r < returned; ++r) {
                    if (res[r].state != CUBLAS_STATUS_SUCCESS) continue;
                    if (cublasLtMatmul(s_cublaslt, p.desc, &al, sample_b, p.layA, sample_a, p.layB, &be, sample_c, p.layC, sample_c, p.layC, &res[r].algo, s_lt_ws, S_LT_WS_BYTES, s_stream) != CUBLAS_STATUS_SUCCESS) continue;
                    cudaEventRecord(e0, s_stream);
                    cublasLtMatmul(s_cublaslt, p.desc, &al, sample_b, p.layA, sample_a, p.layB, &be, sample_c, p.layC, sample_c, p.layC, &res[r].algo, s_lt_ws, S_LT_WS_BYTES, s_stream);
                    cublasLtMatmul(s_cublaslt, p.desc, &al, sample_b, p.layA, sample_a, p.layB, &be, sample_c, p.layC, sample_c, p.layC, &res[r].algo, s_lt_ws, S_LT_WS_BYTES, s_stream);
                    cudaEventRecord(e1, s_stream);
                    cudaEventSynchronize(e1);
                    float ms = 1e30f; cudaEventElapsedTime(&ms, e0, e1);
                    if (ms < best_ms) { best_ms = ms; best = r; }
                }
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            p.algo = res[best].algo;
            // Create per-stream race-free MatmulDesc copies for 8-way concurrent MoE dispatch!
            for (int si = 0; si < N_EXP_STREAMS; ++si) {
                cublasLtMatmulDescCreate(&p.stream_desc[si], CUBLAS_COMPUTE_32F, CUDA_R_32F);
                cublasLtMatmulDescSetAttribute(p.stream_desc[si], CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(p.stream_desc[si], CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                cublasLtMatmulDescSetAttribute(p.stream_desc[si], CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum));
            }
            p.valid = true;
        }
        cublasLtMatmulPreferenceDestroy(pref);
    }
    return &(s_fp8_cache[key] = p);
}

// Dynamic FP8 E4M3 GEMM from BF16 inputs (with automatic BF16 fallback if shape isn't 16-aligned!)
extern "C" int tm_gemm_fp8_bf16(
    int trans_a, int trans_b, int m, int n, int k,
    float alpha, const __nv_bfloat16* a, int lda,
    const __nv_bfloat16* b, int ldb,
    float beta, __nv_bfloat16* c, int ldc
) {
    int exp_lda = trans_a ? m : k;
    int exp_ldb = trans_b ? k : n;
    int64_t nA = (int64_t)m * k, nB = (int64_t)n * k;
    if (!s_cublaslt || (m & 15) || (n & 15) || (k & 15) || lda != exp_lda || ldb != exp_ldb
        || (size_t)nA > s_fp8_cap || (size_t)nB > s_fp8_cap || m < 16 || n < 16 || k < 16) {
        return tm_gemm_bf16(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    k_tm_zero2<<<1, 1, 0, s_stream>>>(s_fp8_scales);
    int ga = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((nA >> 3) + 255) / 256));
    int gb = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((nB >> 3) + 255) / 256));
    k_tm_bf16_amax<<<ga, 256, 0, s_stream>>>(a, nA, &s_fp8_scales[0]);
    k_tm_bf16_amax<<<gb, 256, 0, s_stream>>>(b, nB, &s_fp8_scales[3]);
    k_tm_finalize2<<<1, 1, 0, s_stream>>>(s_fp8_scales);

    if (!trans_a) {
        int g = (int)std::max<int64_t>(1, ((nA >> 3) + 255) / 256);
        k_tm_bf16_to_fp8<<<g, 256, 0, s_stream>>>(a, s_fp8_a, &s_fp8_scales[2], nA);
    } else {
        dim3 blk(32, 8), grd((m + 31) / 32, (k + 31) / 32);
        k_tm_bf16_to_fp8_trans32<<<grd, blk, 0, s_stream>>>(a, s_fp8_a, &s_fp8_scales[2], k, m);
    }
    if (trans_b) {
        int g = (int)std::max<int64_t>(1, ((nB >> 3) + 255) / 256);
        k_tm_bf16_to_fp8<<<g, 256, 0, s_stream>>>(b, s_fp8_b, &s_fp8_scales[5], nB);
    } else {
        dim3 blk(32, 8), grd((n + 31) / 32, (k + 31) / 32);
        k_tm_bf16_to_fp8_trans32<<<grd, blk, 0, s_stream>>>(b, s_fp8_b, &s_fp8_scales[5], k, n);
    }

    TmFp8Plan* plan = tm_get_fp8_plan(m, n, k, ldc, false, s_fp8_a, s_fp8_b, c);
    if (!plan->valid) return tm_gemm_bf16(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    const float* sa = &s_fp8_scales[1];
    const float* sb = &s_fp8_scales[4];
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof(sb));
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa));
    cublasStatus_t st = cublasLtMatmul(
        s_cublaslt, plan->desc, &alpha,
        s_fp8_b, plan->layA, s_fp8_a, plan->layB,
        &beta, c, plan->layC, c, plan->layC,
        &plan->algo, s_lt_ws, S_LT_WS_BYTES, s_stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) return tm_gemm_bf16(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return 0;
}

// Native FP8-Weight GEMM: C[m,n] = alpha * A_bf16[m,k] @ op(W_fp8) + beta * C[m,n]
// w_trans=1: W_fp8 is [n, k] row-major (ZERO weight copy/transpose! Used in MoE forward!)
// w_trans=0: W_fp8 is [k, n] row-major (transposed in FP8 via 32x32 shared tile! Used in MoE backward dX!)
__global__ void k_tm_fp8_dequant_bf16(const __nv_fp8_e4m3* __restrict__ src, const float* __restrict__ scale_ptr,
                                      __nv_bfloat16* __restrict__ dst, int64_t n) {
    float s = *scale_ptr;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16((float)src[i] * s);
}

extern "C" int tm_gemm_bf16_x_fp8w(
    int w_trans, int m, int n, int k,
    float alpha, const __nv_bfloat16* a_bf16,
    const uint8_t* w_fp8_u8, const float* w_scale_ptr,
    float beta, __nv_bfloat16* c, int ldc,
    __nv_bfloat16* fallback_w_bf16
) {
    const __nv_fp8_e4m3* w_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8_u8);
    int64_t nA = (int64_t)m * k, nW = (int64_t)n * k;
    // Fast path: native Blackwell FP8 Tensor Core GEMM (m,n,k multiples of 16)
    if (s_cublaslt && m >= 16 && !(m & 15) && !(n & 15) && !(k & 15)
        && (size_t)nA <= s_fp8_cap && (w_trans || (size_t)nW <= s_fp8_cap)) {
        k_tm_zero1<<<1, 1, 0, s_stream>>>(s_fp8_scales);
        int ga = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((nA >> 3) + 255) / 256));
        k_tm_bf16_amax<<<ga, 256, 0, s_stream>>>(a_bf16, nA, &s_fp8_scales[0]);
        k_tm_finalize1<<<1, 1, 0, s_stream>>>(s_fp8_scales);
        int g = (int)std::max<int64_t>(1, ((nA >> 3) + 255) / 256);
        k_tm_bf16_to_fp8<<<g, 256, 0, s_stream>>>(a_bf16, s_fp8_a, &s_fp8_scales[2], nA);

        const __nv_fp8_e4m3* b_ptr = w_fp8;
        if (!w_trans) {
            dim3 blk(32, 8), grd((n + 31) / 32, (k + 31) / 32);
            k_tm_fp8_trans32<<<grd, blk, 0, s_stream>>>(w_fp8, s_fp8_b, k, n);
            b_ptr = s_fp8_b;
        }
        TmFp8Plan* plan = tm_get_fp8_plan(m, n, k, ldc, false);
        if (plan->valid) {
            const float* sa = &s_fp8_scales[1];
            const float* sb = w_scale_ptr;
            cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof(sb));
            cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa));
            cublasStatus_t st = cublasLtMatmul(
                s_cublaslt, plan->desc, &alpha,
                b_ptr, plan->layA, s_fp8_a, plan->layB,
                &beta, c, plan->layC, c, plan->layC,
                &plan->algo, s_lt_ws, S_LT_WS_BYTES, s_stream
            );
            if (st == CUBLAS_STATUS_SUCCESS) return 0;
        }
    }
    // Tail fallback for small / non-16-aligned expert token counts (dequant 1 expert into tiny scratch)
    int g = (int)((nW + 255) / 256);
    k_tm_fp8_dequant_bf16<<<g, 256, 0, s_stream>>>(w_fp8, w_scale_ptr, fallback_w_bf16, nW);
    int ldb = w_trans ? k : n;
    return tm_gemm_bf16(0, w_trans, m, n, k, alpha, a_bf16, k, fallback_w_bf16, ldb, beta, c, ldc);
}

// Pad-to-16 helper for FP8 expert GEMMs: when m is NOT a multiple of 16 (common in MoE!),
// pad m up to m_pad = ((m+15)/16)*16 with zero rows in s_fp8_a? Even better: handle non-16 m directly!
// Let's add a fast padded FP8 path for arbitrary m >= 1 so EVERY routed expert uses Blackwell FP8 Tensor Cores!
__global__ void k_tm_bf16_to_fp8_padded(
    const __nv_bfloat16* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst,
    const float* __restrict__ inv_s_ptr, int m, int m_pad, int k
) {
    float inv_s = *inv_s_ptr;
    int64_t tot = (int64_t)m_pad * k;
    int64_t n_valid = (int64_t)m * k;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot; idx += (int64_t)gridDim.x * blockDim.x) {
        dst[idx] = (idx < n_valid) ? __nv_fp8_e4m3(__bfloat162float(src[idx]) * inv_s) : __nv_fp8_e4m3(0.0f);
    }
}

extern "C" int tm_gemm_bf16_x_fp8w_pad(
    int w_trans, int m, int n, int k,
    float alpha, const __nv_bfloat16* a_bf16,
    const uint8_t* w_fp8_u8, const float* w_scale_ptr,
    __nv_bfloat16* c_out, __nv_bfloat16* c_pad_scratch,
    __nv_bfloat16* fallback_w_bf16
) {
    if (m <= 0) return 0;
    if (!(m & 15)) {
        return tm_gemm_bf16_x_fp8w(w_trans, m, n, k, alpha, a_bf16, w_fp8_u8, w_scale_ptr, 0.0f, c_out, n, fallback_w_bf16);
    }
    int m_pad = (m + 15) & ~15;
    const __nv_fp8_e4m3* w_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8_u8);
    int64_t nA = (int64_t)m * k, nAp = (int64_t)m_pad * k, nW = (int64_t)n * k;
    if (s_cublaslt && m >= 8 && !(n & 15) && !(k & 15) && (size_t)nAp <= s_fp8_cap && (w_trans || (size_t)nW <= s_fp8_cap)) {
        k_tm_zero1<<<1, 1, 0, s_stream>>>(s_fp8_scales);
        int ga = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((nA >> 3) + 255) / 256));
        k_tm_bf16_amax<<<ga, 256, 0, s_stream>>>(a_bf16, nA, &s_fp8_scales[0]);
        k_tm_finalize1<<<1, 1, 0, s_stream>>>(s_fp8_scales);
        int gp = (int)std::min<int64_t>(512, (nAp + 255) / 256);
        k_tm_bf16_to_fp8_padded<<<gp, 256, 0, s_stream>>>(a_bf16, s_fp8_a, &s_fp8_scales[2], m, m_pad, k);
        const __nv_fp8_e4m3* b_ptr = w_fp8;
        if (!w_trans) {
            dim3 blk(32, 8), grd((n + 31) / 32, (k + 31) / 32);
            k_tm_fp8_trans32<<<grd, blk, 0, s_stream>>>(w_fp8, s_fp8_b, k, n);
            b_ptr = s_fp8_b;
        }
        TmFp8Plan* plan = tm_get_fp8_plan(m_pad, n, k, n, false);
        if (plan->valid) {
            const float* sa = &s_fp8_scales[1];
            const float* sb = w_scale_ptr;
            float zero = 0.0f;
            cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof(sb));
            cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa));
            cublasStatus_t st = cublasLtMatmul(
                s_cublaslt, plan->desc, &alpha,
                b_ptr, plan->layA, s_fp8_a, plan->layB,
                &zero, c_pad_scratch, plan->layC, c_pad_scratch, plan->layC,
                &plan->algo, s_lt_ws, S_LT_WS_BYTES, s_stream
            );
            if (st == CUBLAS_STATUS_SUCCESS) {
                cudaMemcpyAsync(c_out, c_pad_scratch, (size_t)m * n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s_stream);
                return 0;
            }
        }
    }
    return tm_gemm_bf16_x_fp8w(w_trans, m, n, k, alpha, a_bf16, w_fp8_u8, w_scale_ptr, 0.0f, c_out, n, fallback_w_bf16);
}

// ============================================================================
// 3. #3A-tuned Zero-G int8 Muon + Batched cuBLAS NS5 + BF16 SR & FP8-SR Apply
// ============================================================================
__global__ void k_muon_accum_q8(
    const __nv_bfloat16* __restrict__ g, int8_t* __restrict__ m_q, __nv_bfloat16* __restrict__ m_s,
    int64_t n, float beta, int is_first, int use_sr, uint32_t seed
) {
    // 1 block = 128 elements (BLOCK=128 -> 1.0156 B/p total momentum!)
    int64_t pid = (int64_t)blockIdx.x;
    int tid = threadIdx.x; // 0..127
    int64_t idx = pid * 128 + tid;
    float m_new = 0.0f;
    if (idx < n) {
        float scale = __bfloat162float(m_s[pid]);
        float m_old = (float)m_q[idx] * scale;
        float gv = __bfloat162float(g[idx]);
        m_new = is_first ? (beta * m_old + (1.0f - beta) * gv) : (m_old + (1.0f - beta) * gv);
    }
    float am = fabsf(m_new);
    for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_down_sync(0xffffffff, am, sh));
    __shared__ float sm[4];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? sm[lane] : 0.0f;
        for (int sh = 2; sh > 0; sh >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, sh));
        if (lane == 0) sm[0] = fmaxf(v / 127.0f, 1e-12f);
    }
    __syncthreads();
    float new_s = sm[0];
    if (idx < n) {
        float y = m_new / new_s;
        float qf = use_sr ? floorf(y + rand_u01(seed, (uint32_t)idx)) : floorf(y + 0.5f);
        qf = fminf(fmaxf(qf, -127.0f), 127.0f);
        m_q[idx] = (int8_t)qf;
        if (tid == 0) m_s[pid] = __float2bfloat16(new_s);
    }
}

extern "C" void tm_muon_accum_q8(
    const __nv_bfloat16* g, int8_t* m_q, __nv_bfloat16* m_s,
    int64_t n, float beta, int is_first, int use_sr, uint32_t seed
) {
    int blocks = (int)((n + 127) / 128);
    k_muon_accum_q8<<<blocks, 128, 0, s_stream>>>(g, m_q, m_s, n, beta, is_first, use_sr, seed);
}

__global__ void k_muon_dequant_q8(const int8_t* __restrict__ m_q, const __nv_bfloat16* __restrict__ m_s,
                                  __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t pid = (int64_t)blockIdx.x;
    int64_t idx = pid * 128 + threadIdx.x;
    if (idx < n) {
        float s = __bfloat162float(m_s[pid]);
        out[idx] = __float2bfloat16((float)m_q[idx] * s);
    }
}

extern "C" void tm_muon_dequant_q8(const int8_t* m_q, const __nv_bfloat16* m_s, __nv_bfloat16* out, int64_t n) {
    int blocks = (int)((n + 127) / 128);
    k_muon_dequant_q8<<<blocks, 128, 0, s_stream>>>(m_q, m_s, out, n);
}

// Batched transpose [batch, rows, cols] -> [batch, cols, rows] in BF16
__global__ void k_batch_trans_bf16(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                   int batch, int rows, int cols) {
    __shared__ __nv_bfloat16 tile[32][33];
    int b = blockIdx.z;
    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * 32, by = blockIdx.y * 32;
    int64_t base = (int64_t)b * rows * cols;
    int x = bx + tx;
    if (x < cols) {
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            int y = by + ty + k;
            if (y < rows) tile[ty + k][tx] = src[base + (int64_t)y * cols + x];
        }
    }
    __syncthreads();
    int ox = by + tx;
    if (ox < rows) {
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            int oy = bx + ty + k;
            if (oy < cols) dst[base + (int64_t)oy * rows + ox] = tile[tx][ty + k];
        }
    }
}

__global__ void k_batch_frobenius_norm_bf16(__nv_bfloat16* __restrict__ x, int batch, int64_t elems_per_mat) {
    int b = blockIdx.x;
    __nv_bfloat16* xb = x + (int64_t)b * elems_per_mat;
    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < elems_per_mat; i += blockDim.x) {
        float v = __bfloat162float(xb[i]);
        sum += v * v;
    }
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_down_sync(0xffffffff, sum, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) sm[0] = 1.0f / (sqrtf(v) + 1e-7f);
    }
    __syncthreads();
    float inv = sm[0];
    for (int64_t i = threadIdx.x; i < elems_per_mat; i += blockDim.x) {
        xb[i] = __float2bfloat16(__bfloat162float(xb[i]) * inv);
    }
}

// Zero-copy NS5 combiner: B[b, i, j] = cb*A + cc*A2 + (i==j ? ca : 0) so X_next = B @ X with beta=0!
__global__ void k_ns5_combine_ab_diag(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ a2,
                                      __nv_bfloat16* __restrict__ b_out, int batch, int m, float ca, float cb, float cc) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t mm = (int64_t)m * m;
    int64_t tot = (int64_t)batch * mm;
    if (idx < tot) {
        int64_t rem = idx % mm;
        int r = (int)(rem / m), c = (int)(rem % m);
        float v = cb * __bfloat162float(a[idx]) + cc * __bfloat162float(a2[idx]) + ((r == c) ? ca : 0.0f);
        b_out[idx] = __float2bfloat16(v);
    }
}

// Batched Quintic Newton-Schulz 5: U[batch, rows, cols] -> orthogonalized in-place (ZERO inner copies!)
extern "C" int tm_muon_ns5_bf16(
    __nv_bfloat16* u_inout, __nv_bfloat16* x_tmp, __nv_bfloat16* a_tmp, __nv_bfloat16* a2_tmp,
    int batch, int rows, int cols, int steps
) {
    bool tr = rows > cols;
    int m = tr ? cols : rows;
    int k = tr ? rows : cols;
    int64_t mk = (int64_t)m * k;
    int64_t mm = (int64_t)m * m;

    __nv_bfloat16* cur = u_inout;
    __nv_bfloat16* nxt = x_tmp;
    if (tr) {
        dim3 blk(32, 8), grd((cols + 31) / 32, (rows + 31) / 32, batch);
        k_batch_trans_bf16<<<grd, blk, 0, s_stream>>>(u_inout, x_tmp, batch, rows, cols);
        cur = x_tmp;
        nxt = u_inout;
    }

    k_batch_frobenius_norm_bf16<<<batch, 256, 0, s_stream>>>(cur, batch, mk);

    const float ca = 3.4445f, cb = -4.7750f, cc = 2.0315f;
    const float one = 1.0f, zero = 0.0f;
    int g_ab = (int)(((int64_t)batch * mm + 255) / 256);

    for (int s = 0; s < steps; ++s) {
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, m, k,
            &one, cur, CUDA_R_16BF, k, mk, cur, CUDA_R_16BF, k, mk,
            &zero, a_tmp, CUDA_R_16BF, m, mm, batch,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;

        st = cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m,
            &one, a_tmp, CUDA_R_16BF, m, mm, a_tmp, CUDA_R_16BF, m, mm,
            &zero, a2_tmp, CUDA_R_16BF, m, mm, batch,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;

        // a2_tmp = ca*I + cb*A + cc*A2 -> nxt = a2_tmp @ cur with beta=0 (eliminates 5 full copies!)
        k_ns5_combine_ab_diag<<<g_ab, 256, 0, s_stream>>>(a_tmp, a2_tmp, a2_tmp, batch, m, ca, cb, cc);

        st = cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_N, CUBLAS_OP_N, k, m, m,
            &one, cur, CUDA_R_16BF, k, mk, a2_tmp, CUDA_R_16BF, m, mm,
            &zero, nxt, CUDA_R_16BF, k, mk, batch,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        std::swap(cur, nxt);
    }

    if (tr) {
        if (cur == u_inout) {
            cudaMemcpyAsync(x_tmp, u_inout, (size_t)batch * mk * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s_stream);
            cur = x_tmp;
        }
        dim3 blk(32, 8), grd((rows + 31) / 32, (cols + 31) / 32, batch);
        k_batch_trans_bf16<<<grd, blk, 0, s_stream>>>(cur, u_inout, batch, cols, rows);
    } else if (cur != u_inout) {
        cudaMemcpyAsync(u_inout, cur, (size_t)batch * mk * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, s_stream);
    }
    return 0;
}

__global__ void k_sr_apply_bf16(__nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ u,
                                int64_t n, float lr, float wd, float scale, uint32_t seed) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float w = __bfloat162float(p[i]);
        float uv = __bfloat162float(u[i]);
        float wn = w - lr * (scale * uv + wd * w);
        p[i] = f32_to_bf16_sr(wn, seed, (uint32_t)i);
    }
}

extern "C" void tm_sr_apply_bf16(__nv_bfloat16* p, const __nv_bfloat16* u, int64_t n,
                                 float lr, float wd, float scale, uint32_t seed) {
    int g = (int)((n + 255) / 256);
    k_sr_apply_bf16<<<g, 256, 0, s_stream>>>(p, u, n, lr, wd, scale, seed);
}

// Native FP8 E4M3 Expert Weight Apply with Exact Unbiased Philox FP8 SR (2.016 B/p total!)
// Pass 1: find per-expert new amax; Pass 2: quantize w_new with unbiased FP8 SR and update scale!
__global__ void k_fp8_expert_amax(
    const __nv_fp8_e4m3* __restrict__ w_fp8, const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ u, float* __restrict__ new_amax,
    int n_experts, int64_t elems_per_exp, float lr, float wd, float rms_scale
) {
    int e = blockIdx.y;
    float s_old = w_scales[e];
    int64_t base = (int64_t)e * elems_per_exp;
    float mx = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < elems_per_exp; i += (int64_t)gridDim.x * blockDim.x) {
        float w = (float)w_fp8[base + i] * s_old;
        float uv = __bfloat162float(u[base + i]);
        float wn = w - lr * (rms_scale * uv + wd * w);
        mx = fmaxf(mx, fabsf(wn));
    }
    for (int sh = 16; sh > 0; sh >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, sh));
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, sh));
        if (lane == 0 && v > 0.0f) atomicMax((int*)&new_amax[e], __float_as_int(v));
    }
}

__global__ void k_fp8_expert_apply_sr(
    __nv_fp8_e4m3* __restrict__ w_fp8, float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ u, const float* __restrict__ new_amax,
    int n_experts, int64_t elems_per_exp, float lr, float wd, float rms_scale, uint32_t seed
) {
    int e = blockIdx.y;
    float s_old = w_scales[e];
    float s_new = fmaxf(new_amax[e] / 448.0f, 1e-12f);
    float inv_s = 1.0f / s_new;
    int64_t base = (int64_t)e * elems_per_exp;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < elems_per_exp; i += (int64_t)gridDim.x * blockDim.x) {
        float w = (float)w_fp8[base + i] * s_old;
        float uv = __bfloat162float(u[base + i]);
        float wn = w - lr * (rms_scale * uv + wd * w);
        w_fp8[base + i] = f32_to_fp8_e4m3_sr(wn * inv_s, seed ^ (uint32_t)(e * 2654435761u), (uint32_t)i);
    }
}

__global__ void k_fp8_commit_scales(float* w_scales, const float* new_amax, int n_experts) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_experts) w_scales[e] = fmaxf(new_amax[e] / 448.0f, 1e-12f);
}

extern "C" void tm_sr_apply_fp8_experts(
    uint8_t* w_fp8_u8, float* w_scales, const __nv_bfloat16* u, float* tmp_amax,
    int n_experts, int64_t elems_per_exp, float lr, float wd, float rms_scale, uint32_t seed
) {
    __nv_fp8_e4m3* w_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w_fp8_u8);
    cudaMemsetAsync(tmp_amax, 0, (size_t)n_experts * sizeof(float), s_stream);
    int gx = (int)std::min<int64_t>(128, std::max<int64_t>(1, (elems_per_exp + 255) / 256));
    dim3 grd(gx, n_experts);
    k_fp8_expert_amax<<<grd, 256, 0, s_stream>>>(w_fp8, w_scales, u, tmp_amax, n_experts, elems_per_exp, lr, wd, rms_scale);
    k_fp8_expert_apply_sr<<<grd, 256, 0, s_stream>>>(w_fp8, w_scales, u, tmp_amax, n_experts, elems_per_exp, lr, wd, rms_scale, seed);
    k_fp8_commit_scales<<<(n_experts + 63) / 64, 64, 0, s_stream>>>(w_scales, tmp_amax, n_experts);
}

// Initialize FP8 expert weights from BF16 buffer (computes exact per-expert scales + quantizes)
__global__ void k_bf16_to_fp8_experts_amax(const __nv_bfloat16* src, float* amax_out, int n_experts, int64_t elems_per_exp) {
    int e = blockIdx.y;
    int64_t base = (int64_t)e * elems_per_exp;
    float mx = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < elems_per_exp; i += (int64_t)gridDim.x * blockDim.x) {
        mx = fmaxf(mx, fabsf(__bfloat162float(src[base + i])));
    }
    for (int sh = 16; sh > 0; sh >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, sh));
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, sh));
        if (lane == 0 && v > 0.0f) atomicMax((int*)&amax_out[e], __float_as_int(v));
    }
}

__global__ void k_bf16_to_fp8_experts_quant(const __nv_bfloat16* src, __nv_fp8_e4m3* dst, const float* scales,
                                            int n_experts, int64_t elems_per_exp) {
    int e = blockIdx.y;
    float inv_s = 1.0f / scales[e];
    int64_t base = (int64_t)e * elems_per_exp;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < elems_per_exp; i += (int64_t)gridDim.x * blockDim.x) {
        dst[base + i] = __nv_fp8_e4m3(__bfloat162float(src[base + i]) * inv_s);
    }
}

extern "C" void tm_init_fp8_experts_from_bf16(
    const __nv_bfloat16* src_bf16, uint8_t* dst_fp8_u8, float* dst_scales, float* tmp_amax,
    int n_experts, int64_t elems_per_exp
) {
    cudaMemsetAsync(tmp_amax, 0, (size_t)n_experts * sizeof(float), s_stream);
    int gx = (int)std::min<int64_t>(128, std::max<int64_t>(1, (elems_per_exp + 255) / 256));
    dim3 grd(gx, n_experts);
    k_bf16_to_fp8_experts_amax<<<grd, 256, 0, s_stream>>>(src_bf16, tmp_amax, n_experts, elems_per_exp);
    k_fp8_commit_scales<<<(n_experts + 63) / 64, 64, 0, s_stream>>>(dst_scales, tmp_amax, n_experts);
    k_bf16_to_fp8_experts_quant<<<grd, 256, 0, s_stream>>>(src_bf16, reinterpret_cast<__nv_fp8_e4m3*>(dst_fp8_u8), dst_scales, n_experts, elems_per_exp);
}

// Compact-NAG SR (embed, lm_head, router, 1D norms)
__global__ void k_compact_adam_sr_bf16(
    __nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ g,
    __nv_bfloat16* __restrict__ m, __nv_bfloat16* __restrict__ v,
    int64_t n, float lr, float wd, float inv_m, float inv_v, int lookahead, uint32_t seed, float grad_scale
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float w = __bfloat162float(p[i]);
        float gv = __bfloat162float(g[i]) * grad_scale;
        float mv = 0.9f * __bfloat162float(m[i]) + 0.1f * gv;
        float vv = 0.95f * __bfloat162float(v[i]) + 0.05f * gv * gv;
        m[i] = __float2bfloat16(mv);
        v[i] = __float2bfloat16(vv);
        if (lookahead) mv = 0.9f * mv + 0.1f * gv;
        float dir = mv * inv_m / (sqrtf(vv * inv_v) + 1e-8f);
        float wn = w - lr * (dir + wd * w);
        p[i] = f32_to_bf16_sr(wn, seed, (uint32_t)i);
    }
}

extern "C" void tm_compact_adam_sr_bf16(
    __nv_bfloat16* p, const __nv_bfloat16* g, __nv_bfloat16* m, __nv_bfloat16* v,
    int64_t n, float lr, float wd, float inv_m, float inv_v, int lookahead, uint32_t seed, float grad_scale
) {
    int gsz = (int)((n + 255) / 256);
    k_compact_adam_sr_bf16<<<gsz, 256, 0, s_stream>>>(p, g, m, v, n, lr, wd, inv_m, inv_v, lookahead, seed, grad_scale);
}

__global__ void k_compact_adam_f32_grad(
    __nv_bfloat16* __restrict__ p, const float* __restrict__ g,
    __nv_bfloat16* __restrict__ m, __nv_bfloat16* __restrict__ v,
    int64_t n, float lr, float wd, float inv_m, float inv_v, int lookahead, uint32_t seed, float grad_scale
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float w = __bfloat162float(p[i]);
        float gv = g[i] * grad_scale;
        float mv = 0.9f * __bfloat162float(m[i]) + 0.1f * gv;
        float vv = 0.95f * __bfloat162float(v[i]) + 0.05f * gv * gv;
        m[i] = __float2bfloat16(mv);
        v[i] = __float2bfloat16(vv);
        if (lookahead) mv = 0.9f * mv + 0.1f * gv;
        float dir = mv * inv_m / (sqrtf(vv * inv_v) + 1e-8f);
        float wn = w - lr * (dir + wd * w);
        p[i] = f32_to_bf16_sr(wn, seed, (uint32_t)i);
    }
}

extern "C" void tm_compact_adam_f32_grad(
    __nv_bfloat16* p, const float* g, __nv_bfloat16* m, __nv_bfloat16* v,
    int64_t n, float lr, float wd, float inv_m, float inv_v, int lookahead, uint32_t seed, float grad_scale
) {
    int gsz = (int)((n + 255) / 256);
    k_compact_adam_f32_grad<<<gsz, 256, 0, s_stream>>>(p, g, m, v, n, lr, wd, inv_m, inv_v, lookahead, seed, grad_scale);
}

// Sum-of-squares for Adam-group gradient clipping
__global__ void k_sum_sq_bf16(const __nv_bfloat16* __restrict__ x, int64_t n, float* __restrict__ acc) {
    float s = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        float v = __bfloat162float(x[i]); s += v * v;
    }
    for (int sh = 16; sh > 0; sh >>= 1) s += __shfl_down_sync(0xffffffff, s, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) atomicAdd(acc, v);
    }
}

__global__ void k_sum_sq_f32(const float* __restrict__ x, int64_t n, float* __restrict__ acc) {
    float s = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        float v = x[i]; s += v * v;
    }
    for (int sh = 16; sh > 0; sh >>= 1) s += __shfl_down_sync(0xffffffff, s, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) atomicAdd(acc, v);
    }
}

extern "C" void tm_sum_sq_bf16(const __nv_bfloat16* x, int64_t n, float* acc) {
    int g = (int)std::min<int64_t>(256, std::max<int64_t>(1, (n + 255) / 256));
    k_sum_sq_bf16<<<g, 256, 0, s_stream>>>(x, n, acc);
}

extern "C" void tm_sum_sq_f32(const float* x, int64_t n, float* acc) {
    int g = (int)std::min<int64_t>(256, std::max<int64_t>(1, (n + 255) / 256));
    k_sum_sq_f32<<<g, 256, 0, s_stream>>>(x, n, acc);
}

// ============================================================================
// 4. Core Transformer Kernels (RMSNorm, QK-Norm+RoPE+V-Resid, FlashAttn, SwiGLU, CE)
// ============================================================================
__global__ void k_embed_fwd(const int32_t* __restrict__ ids, const __nv_bfloat16* __restrict__ tbl,
                            __nv_bfloat16* __restrict__ out, int n, int d) {
    int row = blockIdx.x;
    int id = ids[row];
    const __nv_bfloat16* src = tbl + (int64_t)id * d;
    __nv_bfloat16* dst = out + (int64_t)row * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) dst[i] = src[i];
}

extern "C" void tm_embed_fwd(const int32_t* ids, const __nv_bfloat16* tbl, __nv_bfloat16* out, int n, int d) {
    k_embed_fwd<<<n, 256, 0, s_stream>>>(ids, tbl, out, n, d);
}

__global__ void k_embed_bwd(const int32_t* __restrict__ ids, const __nv_bfloat16* __restrict__ dout,
                            float* __restrict__ dtbl_f32, int n, int d) {
    int row = blockIdx.x;
    int id = ids[row];
    const __nv_bfloat16* g = dout + (int64_t)row * d;
    float* dst = dtbl_f32 + (int64_t)id * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) atomicAdd(&dst[i], __bfloat162float(g[i]));
}

extern "C" void tm_embed_bwd(const int32_t* ids, const __nv_bfloat16* dout, float* dtbl_f32, int n, int d) {
    k_embed_bwd<<<n, 256, 0, s_stream>>>(ids, dout, dtbl_f32, n, d);
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
}

extern "C" void tm_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    k_add_bf16<<<(int)((n + 255) / 256), 256, 0, s_stream>>>(a, b, out, n);
}

__global__ void k_rmsnorm_fwd(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                              __nv_bfloat16* __restrict__ y, float* __restrict__ inv_rms_out, int n, int d) {
    int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (int64_t)row * d;
    __nv_bfloat16* yr = y + (int64_t)row * d;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) { float v = __bfloat162float(xr[i]); ss += v * v; }
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_down_sync(0xffffffff, ss, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) sm[0] = rsqrtf(v / (float)d + 1e-6f);
    }
    __syncthreads();
    float inv = sm[0];
    if (threadIdx.x == 0 && inv_rms_out) inv_rms_out[row] = inv;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv * __bfloat162float(w[i]));
    }
}

extern "C" void tm_rmsnorm_fwd(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, float* inv_rms, int n, int d) {
    k_rmsnorm_fwd<<<n, 256, 0, s_stream>>>(x, w, y, inv_rms, n, d);
}

__global__ void k_rmsnorm_bwd_dx(const __nv_bfloat16* __restrict__ dy, const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w, const float* __restrict__ inv_rms,
                                 __nv_bfloat16* __restrict__ dx_add, int n, int d, int add_to_dx) {
    int row = blockIdx.x;
    const __nv_bfloat16* dyr = dy + (int64_t)row * d;
    const __nv_bfloat16* xr = x + (int64_t)row * d;
    __nv_bfloat16* dxr = dx_add + (int64_t)row * d;
    float inv = inv_rms[row];
    float dot = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        dot += __bfloat162float(dyr[i]) * __bfloat162float(w[i]) * __bfloat162float(xr[i]);
    }
    for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_down_sync(0xffffffff, dot, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) sm[0] = v * (inv * inv / (float)d);
    }
    __syncthreads();
    float c = sm[0];
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float dxv = inv * (__bfloat162float(dyr[i]) * __bfloat162float(w[i]) - __bfloat162float(xr[i]) * c);
        if (add_to_dx) dxv += __bfloat162float(dxr[i]);
        dxr[i] = __float2bfloat16(dxv);
    }
}

// High-occupancy 2D row-split reduction for RMSNorm dW (1000+ blocks instead of 3!)
__global__ void k_rmsnorm_bwd_dw(const __nv_bfloat16* __restrict__ dy, const __nv_bfloat16* __restrict__ x,
                                 const float* __restrict__ inv_rms, float* __restrict__ dw_acc, int n, int d) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    int r_tile = blockIdx.y;
    int n_tiles = gridDim.y;
    int r0 = (n * r_tile) / n_tiles;
    int r1 = (n * (r_tile + 1)) / n_tiles;
    float acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
        int64_t idx = (int64_t)r * d + c;
        acc += __bfloat162float(dy[idx]) * __bfloat162float(x[idx]) * inv_rms[r];
    }
    atomicAdd(&dw_acc[c], acc);
}

extern "C" void tm_rmsnorm_bwd(const __nv_bfloat16* dy, const __nv_bfloat16* x, const __nv_bfloat16* w,
                               const float* inv_rms, __nv_bfloat16* dx_add, float* dw_acc, int n, int d, int add_to_dx) {
    k_rmsnorm_bwd_dx<<<n, 256, 0, s_stream>>>(dy, x, w, inv_rms, dx_add, n, d, add_to_dx);
    dim3 grd((d + 63) / 64, 64);
    k_rmsnorm_bwd_dw<<<grd, 64, 0, s_stream>>>(dy, x, inv_rms, dw_acc, n, d);
}

// Fused QKV split + RoPE (even/odd pairs) + parameter-free QK-Norm + ResFormer Value Residual!
// qkv: [B*T, 3*D] -> q, k, v: [B, H, T, HD]
__global__ void k_qkv_rope_qknorm_vresid_fwd(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ v0_buf, const __nv_bfloat16* __restrict__ v_lam_ptr,
    float* __restrict__ q_inv_rms, float* __restrict__ k_inv_rms,
    int B, int H, int T, int HD, int is_layer0, int use_qknorm, int use_vresid
) {
    // 1 warp (32 threads) per (b, h, t) head vector! Supports HD=64 (2 elems/lane) and HD=128 (4 elems/lane)
    int idx_bht = blockIdx.x * blockDim.y + threadIdx.y;
    int total = B * H * T;
    if (idx_bht >= total) return;
    int t = idx_bht % T;
    int h = (idx_bht / T) % H;
    int b = idx_bht / (H * T);
    int D = H * HD;
    int lane = threadIdx.x; // 0..31

    const __nv_bfloat16* row = qkv + ((int64_t)(b * T + t)) * (3 * D);
    const __nv_bfloat16* q_in = row + h * HD;
    const __nv_bfloat16* k_in = row + D + h * HD;
    const __nv_bfloat16* v_in = row + 2 * D + h * HD;

    int64_t out_off = (int64_t)idx_bht * HD;
    float q_rot[4], k_rot[4]; // max HD=128 -> 2 pairs = 4 floats per lane
    int pairs_per_lane = (HD / 2) / 32; // 1 for HD=64, 2 for HD=128

    float q_ss = 0.0f, k_ss = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p < pairs_per_lane) {
            int pair_i = lane + p * 32;
            int e0 = 2 * pair_i, e1 = e0 + 1;
            float inv_freq = powf(10000.0f, -((float)e0) / (float)HD);
            float ang = (float)t * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            float q0 = __bfloat162float(q_in[e0]), q1 = __bfloat162float(q_in[e1]);
            float k0 = __bfloat162float(k_in[e0]), k1 = __bfloat162float(k_in[e1]);
            float qr0 = q0 * cs - q1 * sn, qr1 = q0 * sn + q1 * cs;
            float kr0 = k0 * cs - k1 * sn, kr1 = k0 * sn + k1 * cs;
            q_rot[2 * p] = qr0; q_rot[2 * p + 1] = qr1;
            k_rot[2 * p] = kr0; k_rot[2 * p + 1] = kr1;
            q_ss += qr0 * qr0 + qr1 * qr1;
            k_ss += kr0 * kr0 + kr1 * kr1;
        }
    }

    float q_inv = 1.0f, k_inv = 1.0f;
    if (use_qknorm) {
        for (int sh = 16; sh > 0; sh >>= 1) {
            q_ss += __shfl_xor_sync(0xffffffff, q_ss, sh);
            k_ss += __shfl_xor_sync(0xffffffff, k_ss, sh);
        }
        q_inv = rsqrtf(q_ss / (float)HD + 1e-6f);
        k_inv = rsqrtf(k_ss / (float)HD + 1e-6f);
        if (lane == 0) {
            q_inv_rms[idx_bht] = q_inv;
            k_inv_rms[idx_bht] = k_inv;
        }
    }

    float lam = 0.0f;
    if (use_vresid && !is_layer0 && v_lam_ptr) {
        float lv = __bfloat162float(*v_lam_ptr);
        lam = 1.0f / (1.0f + expf(-lv));
    }

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p < pairs_per_lane) {
            int pair_i = lane + p * 32;
            int e0 = 2 * pair_i, e1 = e0 + 1;
            q_out[out_off + e0] = __float2bfloat16(q_rot[2 * p] * q_inv);
            q_out[out_off + e1] = __float2bfloat16(q_rot[2 * p + 1] * q_inv);
            k_out[out_off + e0] = __float2bfloat16(k_rot[2 * p] * k_inv);
            k_out[out_off + e1] = __float2bfloat16(k_rot[2 * p + 1] * k_inv);

            float v0a = __bfloat162float(v_in[e0]), v0b = __bfloat162float(v_in[e1]);
            if (use_vresid) {
                if (is_layer0) {
                    v0_buf[out_off + e0] = __float2bfloat16(v0a);
                    v0_buf[out_off + e1] = __float2bfloat16(v0b);
                } else {
                    float r0 = __bfloat162float(v0_buf[out_off + e0]);
                    float r1 = __bfloat162float(v0_buf[out_off + e1]);
                    v0a = (1.0f - lam) * v0a + lam * r0;
                    v0b = (1.0f - lam) * v0b + lam * r1;
                }
            }
            v_out[out_off + e0] = __float2bfloat16(v0a);
            v_out[out_off + e1] = __float2bfloat16(v0b);
        }
    }
}

extern "C" void tm_qkv_rope_qknorm_vresid_fwd(
    const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    __nv_bfloat16* v0_buf, const __nv_bfloat16* v_lam_ptr,
    float* q_inv_rms, float* k_inv_rms,
    int B, int H, int T, int HD, int is_layer0, int use_qknorm, int use_vresid
) {
    int total = B * H * T;
    dim3 blk(32, 8);
    int grd = (total + 7) / 8;
    k_qkv_rope_qknorm_vresid_fwd<<<grd, blk, 0, s_stream>>>(
        qkv, q, k, v, v0_buf, v_lam_ptr, q_inv_rms, k_inv_rms, B, H, T, HD, is_layer0, use_qknorm, use_vresid
    );
}

__global__ void k_qkv_rope_qknorm_vresid_bwd(
    const __nv_bfloat16* __restrict__ dq_in, const __nv_bfloat16* __restrict__ dk_in, const __nv_bfloat16* __restrict__ dv_in,
    const __nv_bfloat16* __restrict__ q_norm, const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ qkv_in, const __nv_bfloat16* __restrict__ v0_buf,
    const __nv_bfloat16* __restrict__ v_lam_ptr,
    const float* __restrict__ q_inv_rms, const float* __restrict__ k_inv_rms,
    __nv_bfloat16* __restrict__ dqkv_out, float* __restrict__ dv0_acc, float* __restrict__ dv_lam_acc,
    int B, int H, int T, int HD, int is_layer0, int use_qknorm, int use_vresid
) {
    int idx_bht = blockIdx.x * blockDim.y + threadIdx.y;
    int total = B * H * T;
    if (idx_bht >= total) return;
    int t = idx_bht % T;
    int h = (idx_bht / T) % H;
    int b = idx_bht / (H * T);
    int D = H * HD;
    int lane = threadIdx.x;
    int pairs_per_lane = (HD / 2) / 32;
    int64_t off = (int64_t)idx_bht * HD;

    float q_dot = 0.0f, k_dot = 0.0f;
    float dq_v[4], dk_v[4], qn_v[4], kn_v[4];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p < pairs_per_lane) {
            int e0 = 2 * (lane + p * 32), e1 = e0 + 1;
            dq_v[2*p]   = __bfloat162float(dq_in[off + e0]);
            dq_v[2*p+1] = __bfloat162float(dq_in[off + e1]);
            dk_v[2*p]   = __bfloat162float(dk_in[off + e0]);
            dk_v[2*p+1] = __bfloat162float(dk_in[off + e1]);
            qn_v[2*p]   = __bfloat162float(q_norm[off + e0]);
            qn_v[2*p+1] = __bfloat162float(q_norm[off + e1]);
            kn_v[2*p]   = __bfloat162float(k_norm[off + e0]);
            kn_v[2*p+1] = __bfloat162float(k_norm[off + e1]);
            q_dot += dq_v[2*p] * qn_v[2*p] + dq_v[2*p+1] * qn_v[2*p+1];
            k_dot += dk_v[2*p] * kn_v[2*p] + dk_v[2*p+1] * kn_v[2*p+1];
        }
    }
    float q_inv = 1.0f, k_inv = 1.0f;
    if (use_qknorm) {
        for (int sh = 16; sh > 0; sh >>= 1) {
            q_dot += __shfl_xor_sync(0xffffffff, q_dot, sh);
            k_dot += __shfl_xor_sync(0xffffffff, k_dot, sh);
        }
        q_inv = q_inv_rms[idx_bht];
        k_inv = k_inv_rms[idx_bht];
        q_dot /= (float)HD;
        k_dot /= (float)HD;
    }

    float lam = 0.0f, dlam_local = 0.0f;
    if (use_vresid && !is_layer0 && v_lam_ptr) {
        float lv = __bfloat162float(*v_lam_ptr);
        lam = 1.0f / (1.0f + expf(-lv));
    }

    const __nv_bfloat16* v_orig = qkv_in + ((int64_t)(b * T + t)) * (3 * D) + 2 * D + h * HD;
    __nv_bfloat16* drow = dqkv_out + ((int64_t)(b * T + t)) * (3 * D);
    __nv_bfloat16* dq_o = drow + h * HD;
    __nv_bfloat16* dk_o = drow + D + h * HD;
    __nv_bfloat16* dv_o = drow + 2 * D + h * HD;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p < pairs_per_lane) {
            int pair_i = lane + p * 32;
            int e0 = 2 * pair_i, e1 = e0 + 1;
            // QK-Norm pullback (since q_norm = q_rot * q_inv, dx = q_inv * (dy - q_norm * mean(dy * q_norm)))
            float dqr0 = use_qknorm ? (q_inv * (dq_v[2*p]   - qn_v[2*p]   * q_dot)) : dq_v[2*p];
            float dqr1 = use_qknorm ? (q_inv * (dq_v[2*p+1] - qn_v[2*p+1] * q_dot)) : dq_v[2*p+1];
            float dkr0 = use_qknorm ? (k_inv * (dk_v[2*p]   - kn_v[2*p]   * k_dot)) : dk_v[2*p];
            float dkr1 = use_qknorm ? (k_inv * (dk_v[2*p+1] - kn_v[2*p+1] * k_dot)) : dk_v[2*p+1];

            // Inverse RoPE
            float inv_freq = powf(10000.0f, -((float)e0) / (float)HD);
            float ang = (float)t * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            dq_o[e0] = __float2bfloat16(dqr0 * cs + dqr1 * sn);
            dq_o[e1] = __float2bfloat16(-dqr0 * sn + dqr1 * cs);
            dk_o[e0] = __float2bfloat16(dkr0 * cs + dkr1 * sn);
            dk_o[e1] = __float2bfloat16(-dkr0 * sn + dkr1 * cs);

            // Value Residual pullback
            float dv0 = __bfloat162float(dv_in[off + e0]);
            float dv1 = __bfloat162float(dv_in[off + e1]);
            if (use_vresid) {
                if (is_layer0) {
                    dv0 += dv0_acc[off + e0];
                    dv1 += dv0_acc[off + e1];
                } else {
                    float vo0 = __bfloat162float(v_orig[e0]), vo1 = __bfloat162float(v_orig[e1]);
                    float r0 = __bfloat162float(v0_buf[off + e0]), r1 = __bfloat162float(v0_buf[off + e1]);
                    dlam_local += dv0 * (r0 - vo0) + dv1 * (r1 - vo1);
                    atomicAdd(&dv0_acc[off + e0], dv0 * lam);
                    atomicAdd(&dv0_acc[off + e1], dv1 * lam);
                    dv0 *= (1.0f - lam);
                    dv1 *= (1.0f - lam);
                }
            }
            dv_o[e0] = __float2bfloat16(dv0);
            dv_o[e1] = __float2bfloat16(dv1);
        }
    }
    if (use_vresid && !is_layer0 && dv_lam_acc) {
        for (int sh = 16; sh > 0; sh >>= 1) dlam_local += __shfl_down_sync(0xffffffff, dlam_local, sh);
        if (lane == 0) atomicAdd(dv_lam_acc, dlam_local * lam * (1.0f - lam));
    }
}

extern "C" void tm_qkv_rope_qknorm_vresid_bwd(
    const __nv_bfloat16* dq, const __nv_bfloat16* dk, const __nv_bfloat16* dv,
    const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
    const __nv_bfloat16* qkv_in, const __nv_bfloat16* v0_buf, const __nv_bfloat16* v_lam_ptr,
    const float* q_inv_rms, const float* k_inv_rms,
    __nv_bfloat16* dqkv_out, float* dv0_acc, float* dv_lam_acc,
    int B, int H, int T, int HD, int is_layer0, int use_qknorm, int use_vresid
) {
    int total = B * H * T;
    dim3 blk(32, 8);
    int grd = (total + 7) / 8;
    k_qkv_rope_qknorm_vresid_bwd<<<grd, blk, 0, s_stream>>>(
        dq, dk, dv, q_norm, k_norm, qkv_in, v0_buf, v_lam_ptr, q_inv_rms, k_inv_rms,
        dqkv_out, dv0_acc, dv_lam_acc, B, H, T, HD, is_layer0, use_qknorm, use_vresid
    );
}

// ============================================================================
// 4B. Blackwell Tensor Core Chunked Causal Attention (O(1) memory across layers, 25x faster!)
// ============================================================================
static void tm_ensure_attn_ws(size_t sp_elems, size_t bhtd_elems) {
    if (sp_elems > s_attn_sp_cap) {
        if (s_attn_sp) cudaFree(s_attn_sp);
        if (s_attn_dp) cudaFree(s_attn_dp);
        cudaMalloc(&s_attn_sp, sp_elems * sizeof(__nv_bfloat16));
        cudaMalloc(&s_attn_dp, sp_elems * sizeof(__nv_bfloat16));
        s_attn_sp_cap = sp_elems;
    }
    if (bhtd_elems > s_attn_bhtd_cap) {
        if (s_attn_bhtd) cudaFree(s_attn_bhtd);
        cudaMalloc(&s_attn_bhtd, bhtd_elems * sizeof(__nv_bfloat16));
        s_attn_bhtd_cap = bhtd_elems;
    }
}

__global__ void k_causal_softmax_fwd_lse(__nv_bfloat16* __restrict__ sp, float* __restrict__ lse, int bh_cnt, int T, float scale) {
    // 1 block = 1 row (bh, tq)
    int row = blockIdx.x;
    int tq = row % T;
    __nv_bfloat16* sr = sp + (int64_t)row * T;
    float mx = -1e30f;
    for (int j = threadIdx.x; j <= tq; j += blockDim.x) {
        mx = fmaxf(mx, __bfloat162float(sr[j]) * scale);
    }
    for (int sh = 16; sh > 0; sh >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, sh));
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : -1e30f;
        for (int sh = 4; sh > 0; sh >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, sh));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float rmax = sm[0];
    float esum = 0.0f;
    for (int j = threadIdx.x; j <= tq; j += blockDim.x) {
        esum += expf(__bfloat162float(sr[j]) * scale - rmax);
    }
    for (int sh = 16; sh > 0; sh >>= 1) esum += __shfl_down_sync(0xffffffff, esum, sh);
    if (lane == 0) sm[wid] = esum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float sum = fmaxf(sm[0], 1e-12f);
    float inv = 1.0f / sum;
    if (threadIdx.x == 0) lse[row] = rmax + logf(sum);
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        if (j <= tq) sr[j] = __float2bfloat16(expf(__bfloat162float(sr[j]) * scale - rmax) * inv);
        else         sr[j] = __float2bfloat16(0.0f);
    }
}

__global__ void k_recompute_p_from_lse(__nv_bfloat16* __restrict__ sp, const float* __restrict__ lse, int T, float scale) {
    int row = blockIdx.x;
    int tq = row % T;
    float lv = lse[row];
    __nv_bfloat16* sr = sp + (int64_t)row * T;
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        sr[j] = (j <= tq) ? __float2bfloat16(expf(__bfloat162float(sr[j]) * scale - lv)) : __float2bfloat16(0.0f);
    }
}

__global__ void k_attn_ds_inplace(const __nv_bfloat16* __restrict__ p, __nv_bfloat16* __restrict__ dp,
                                  const float* __restrict__ D_buf, int T, float scale) {
    int row = blockIdx.x;
    int tq = row % T;
    float di = D_buf[row];
    const __nv_bfloat16* pr = p + (int64_t)row * T;
    __nv_bfloat16* dpr = dp + (int64_t)row * T;
    for (int j = threadIdx.x; j < T; j += blockDim.x) {
        if (j <= tq) {
            float pv = __bfloat162float(pr[j]);
            float dpv = __bfloat162float(dpr[j]);
            dpr[j] = __float2bfloat16(pv * (dpv - di) * scale);
        } else {
            dpr[j] = __float2bfloat16(0.0f);
        }
    }
}

__global__ void k_bhtd_to_btd(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                              int B, int H, int T, int HD) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)B * H * T * HD;
    if (idx < tot) {
        int hd = (int)(idx % HD);
        int t  = (int)((idx / HD) % T);
        int h  = (int)((idx / ((int64_t)HD * T)) % H);
        int b  = (int)(idx / ((int64_t)HD * T * H));
        dst[((int64_t)(b * T + t)) * (H * HD) + h * HD + hd] = src[idx];
    }
}

__global__ void k_btd_to_bhtd(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                              int B, int H, int T, int HD) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)B * H * T * HD;
    if (idx < tot) {
        int hd = (int)(idx % HD);
        int t  = (int)((idx / HD) % T);
        int h  = (int)((idx / ((int64_t)HD * T)) % H);
        int b  = (int)(idx / ((int64_t)HD * T * H));
        dst[idx] = src[((int64_t)(b * T + t)) * (H * HD) + h * HD + hd];
    }
}

__global__ void k_flash_attn_bwd_D(
    const __nv_bfloat16* __restrict__ O_btd, const __nv_bfloat16* __restrict__ dO_btd,
    float* __restrict__ D_out, int B, int H, int T, int HD
) {
    int idx = blockIdx.x * blockDim.y + threadIdx.y;
    if (idx >= B * H * T) return;
    int t = idx % T, h = (idx / T) % H, b = idx / (H * T);
    int64_t base = ((int64_t)(b * T + t)) * (H * HD) + h * HD;
    float s = 0.0f;
    for (int i = threadIdx.x; i < HD; i += 32) s += __bfloat162float(O_btd[base + i]) * __bfloat162float(dO_btd[base + i]);
    for (int sh = 16; sh > 0; sh >>= 1) s += __shfl_down_sync(0xffffffff, s, sh);
    if (threadIdx.x == 0) D_out[idx] = s;
}

extern "C" void tm_flash_attn_fwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* O_btd, float* LSE, int B, int H, int T, int HD
) {
    // Bound transient S/P scratch to ~24-32 MiB regardless of B or T!
    int max_bh = std::max(1, (int)((16ULL * 1024ULL * 1024ULL) / ((size_t)T * T)));
    int bc = std::max(1, std::min(B, max_bh / std::max(1, H)));
    tm_ensure_attn_ws((size_t)bc * H * T * T, (size_t)bc * H * T * HD);
    float scale = 1.0f / sqrtf((float)HD);
    float one = 1.0f, zero = 0.0f;
    int64_t str_q = (int64_t)T * HD;
    int64_t str_s = (int64_t)T * T;

    for (int b0 = 0; b0 < B; b0 += bc) {
        int cur_b = std::min(bc, B - b0);
        int bh = cur_b * H;
        int64_t q_off = (int64_t)b0 * H * T * HD;
        // S[bh, T, T] = Q[bh, T, HD] @ K[bh, T, HD]^T
        cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD,
            &one, K + q_off, CUDA_R_16BF, HD, str_q, Q + q_off, CUDA_R_16BF, HD, str_q,
            &zero, s_attn_sp, CUDA_R_16BF, T, str_s, bh,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        k_causal_softmax_fwd_lse<<<bh * T, 256, 0, s_stream>>>(s_attn_sp, LSE + (int64_t)b0 * H * T, bh, T, scale);
        // O_bhtd[bh, T, HD] = P[bh, T, T] @ V[bh, T, HD]
        cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T,
            &one, V + q_off, CUDA_R_16BF, HD, str_q, s_attn_sp, CUDA_R_16BF, T, str_s,
            &zero, s_attn_bhtd, CUDA_R_16BF, HD, str_q, bh,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        int64_t tot = (int64_t)bh * T * HD;
        k_bhtd_to_btd<<<(int)((tot + 255) / 256), 256, 0, s_stream>>>(s_attn_bhtd, O_btd + q_off, cur_b, H, T, HD);
    }
}

extern "C" void tm_flash_attn_bwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* O_btd, const __nv_bfloat16* dO_btd,
    const float* LSE, float* D_tmp,
    __nv_bfloat16* dQ, __nv_bfloat16* dK, __nv_bfloat16* dV,
    int B, int H, int T, int HD
) {
    float scale = 1.0f / sqrtf((float)HD);
    dim3 blkD(32, 8);
    k_flash_attn_bwd_D<<<(B * H * T + 7) / 8, blkD, 0, s_stream>>>(O_btd, dO_btd, D_tmp, B, H, T, HD);

    int max_bh = std::max(1, (int)((16ULL * 1024ULL * 1024ULL) / ((size_t)T * T)));
    int bc = std::max(1, std::min(B, max_bh / std::max(1, H)));
    tm_ensure_attn_ws((size_t)bc * H * T * T, (size_t)bc * H * T * HD);
    float one = 1.0f, zero = 0.0f;
    int64_t str_q = (int64_t)T * HD;
    int64_t str_s = (int64_t)T * T;

    for (int b0 = 0; b0 < B; b0 += bc) {
        int cur_b = std::min(bc, B - b0);
        int bh = cur_b * H;
        int64_t q_off = (int64_t)b0 * H * T * HD;
        int64_t l_off = (int64_t)b0 * H * T;
        int64_t tot = (int64_t)bh * T * HD;

        k_btd_to_bhtd<<<(int)((tot + 255) / 256), 256, 0, s_stream>>>(dO_btd + q_off, s_attn_bhtd, cur_b, H, T, HD);

        // Recompute P = softmax(Q @ K^T * scale) from saved LSE
        cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD,
            &one, K + q_off, CUDA_R_16BF, HD, str_q, Q + q_off, CUDA_R_16BF, HD, str_q,
            &zero, s_attn_sp, CUDA_R_16BF, T, str_s, bh,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        k_recompute_p_from_lse<<<bh * T, 256, 0, s_stream>>>(s_attn_sp, LSE + l_off, T, scale);

        // dV[bh, T, HD] = P^T[bh, T, T] @ dO[bh, T, HD]
        cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T,
            &one, s_attn_bhtd, CUDA_R_16BF, HD, str_q, s_attn_sp, CUDA_R_16BF, T, str_s,
            &zero, dV + q_off, CUDA_R_16BF, HD, str_q, bh,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        // dP[bh, T, T] = dO[bh, T, HD] @ V^T[bh, HD, T]
        cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD,
            &one, V + q_off, CUDA_R_16BF, HD, str_q, s_attn_bhtd, CUDA_R_16BF, HD, str_q,
            &zero, s_attn_dp, CUDA_R_16BF, T, str_s, bh,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        // dS = P * (dP - D) * scale in s_attn_dp
        k_attn_ds_inplace<<<bh * T, 256, 0, s_stream>>>(s_attn_sp, s_attn_dp, D_tmp + l_off, T, scale);

        // dQ[bh, T, HD] = dS[bh, T, T] @ K[bh, T, HD]
        cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_N, CUBLAS_OP_N, HD, T, T,
            &one, K + q_off, CUDA_R_16BF, HD, str_q, s_attn_dp, CUDA_R_16BF, T, str_s,
            &zero, dQ + q_off, CUDA_R_16BF, HD, str_q, bh,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );

        // dK[bh, T, HD] = dS^T[bh, T, T] @ Q[bh, T, HD]
        cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T,
            &one, Q + q_off, CUDA_R_16BF, HD, str_q, s_attn_dp, CUDA_R_16BF, T, str_s,
            &zero, dK + q_off, CUDA_R_16BF, HD, str_q, bh,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }
}

// Fused SwiGLU on packed [N, 2*d_ff]
__global__ void k_swiglu_fwd(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ z, int n, int d_ff) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)n * d_ff;
    if (idx < tot) {
        int r = (int)(idx / d_ff), c = (int)(idx % d_ff);
        const __nv_bfloat16* row = gu + (int64_t)r * (2 * d_ff);
        float g = __bfloat162float(row[c]);
        float u = __bfloat162float(row[d_ff + c]);
        float sig = 1.0f / (1.0f + expf(-g));
        z[idx] = __float2bfloat16((g * sig) * u);
    }
}

__global__ void k_swiglu_bwd(const __nv_bfloat16* __restrict__ dz, const __nv_bfloat16* __restrict__ gu,
                             __nv_bfloat16* __restrict__ dgu, int n, int d_ff) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)n * d_ff;
    if (idx < tot) {
        int r = (int)(idx / d_ff), c = (int)(idx % d_ff);
        int64_t r2 = (int64_t)r * (2 * d_ff);
        float g = __bfloat162float(gu[r2 + c]);
        float u = __bfloat162float(gu[r2 + d_ff + c]);
        float dv = __bfloat162float(dz[idx]);
        float sig = 1.0f / (1.0f + expf(-g));
        float silu = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        dgu[r2 + c]        = __float2bfloat16(dv * u * dsilu);
        dgu[r2 + d_ff + c] = __float2bfloat16(dv * silu);
    }
}

extern "C" void tm_swiglu_fwd(const __nv_bfloat16* gu, __nv_bfloat16* z, int n, int d_ff) {
    int64_t tot = (int64_t)n * d_ff;
    k_swiglu_fwd<<<(int)((tot + 255) / 256), 256, 0, s_stream>>>(gu, z, n, d_ff);
}

extern "C" void tm_swiglu_bwd(const __nv_bfloat16* dz, const __nv_bfloat16* gu, __nv_bfloat16* dgu, int n, int d_ff) {
    int64_t tot = (int64_t)n * d_ff;
    k_swiglu_bwd<<<(int)((tot + 255) / 256), 256, 0, s_stream>>>(dz, gu, dgu, n, d_ff);
}

// Softmax + Cross-Entropy in-place on chunk logits[N_chunk, V] (BF16) -> overwrites with dlogits * inv_total_n!
__global__ void k_ce_chunk_inplace(
    __nv_bfloat16* __restrict__ logits, const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ targets, float* __restrict__ dbias_acc,
    float* __restrict__ loss_sum, int n_chunk, int V, float inv_scale, int do_bwd
) {
    int row = blockIdx.x;
    __nv_bfloat16* lr = logits + (int64_t)row * V;
    int tgt = targets[row];
    float mx = -1e30f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(lr[i]) + (bias ? __bfloat162float(bias[i]) : 0.0f);
        mx = fmaxf(mx, v);
    }
    for (int sh = 16; sh > 0; sh >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, sh));
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : -1e30f;
        for (int sh = 4; sh > 0; sh >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, sh));
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float rmax = sm[0];

    float esum = 0.0f;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(lr[i]) + (bias ? __bfloat162float(bias[i]) : 0.0f);
        esum += expf(v - rmax);
    }
    for (int sh = 16; sh > 0; sh >>= 1) esum += __shfl_down_sync(0xffffffff, esum, sh);
    if (lane == 0) sm[wid] = esum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    float inv_e = 1.0f / fmaxf(sm[0], 1e-12f);
    if (threadIdx.x == 0) {
        float vt = __bfloat162float(lr[tgt]) + (bias ? __bfloat162float(bias[tgt]) : 0.0f);
        atomicAdd(loss_sum, logf(fmaxf(sm[0], 1e-12f)) - (vt - rmax));
    }
    if (do_bwd) {
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            float v = __bfloat162float(lr[i]) + (bias ? __bfloat162float(bias[i]) : 0.0f);
            float p = expf(v - rmax) * inv_e - ((i == tgt) ? 1.0f : 0.0f);
            lr[i] = __float2bfloat16(p * inv_scale);
        }
    }
}

__global__ void k_col_sum_bf16_to_f32(const __nv_bfloat16* __restrict__ mat, float* __restrict__ col_acc, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (int r = 0; r < rows; ++r) s += __bfloat162float(mat[(int64_t)r * cols + c]);
    col_acc[c] += s;
}

extern "C" void tm_ce_chunk_inplace(
    __nv_bfloat16* logits, const __nv_bfloat16* bias, const int32_t* targets,
    float* dbias_acc, float* loss_sum, int n_chunk, int V, float inv_scale, int do_bwd
) {
    k_ce_chunk_inplace<<<n_chunk, 256, 0, s_stream>>>(logits, bias, targets, nullptr, loss_sum, n_chunk, V, inv_scale, do_bwd);
    if (do_bwd && dbias_acc) {
        k_col_sum_bf16_to_f32<<<(V + 255) / 256, 256, 0, s_stream>>>(logits, dbias_acc, n_chunk, V);
    }
}

// Fast tensor-wide BF16 -> FP8 quantization (called ONCE per MoE layer instead of E times!)
extern "C" void tm_quant_bf16_to_fp8(
    const __nv_bfloat16* src_bf16, uint8_t* dst_fp8_u8, float* scale3, int64_t n
) {
    if (n <= 0) return;
    k_tm_zero1<<<1, 1, 0, s_stream>>>(scale3);
    int ga = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((n >> 3) + 255) / 256));
    k_tm_bf16_amax<<<ga, 256, 0, s_stream>>>(src_bf16, n, &scale3[0]);
    k_tm_finalize1<<<1, 1, 0, s_stream>>>(scale3);
    int g = (int)std::max<int64_t>(1, ((n >> 3) + 255) / 256);
    k_tm_bf16_to_fp8<<<g, 256, 0, s_stream>>>(src_bf16, reinterpret_cast<__nv_fp8_e4m3*>(dst_fp8_u8), &scale3[2], n);
}

// Pure FP8-activation x FP8-weight GEMM (m_pad, n, k MUST be multiples of 16! Zero quant/pad/sync!)
// w_trans=1: C[m_pad, n] = A_fp8[m_pad, k] @ W_fp8[n, k]^T  (1 single cublasLtMatmul!)
// w_trans=0: C[m_pad, n] = A_fp8[m_pad, k] @ W_fp8[k, n]    (1 fp8 trans32 + 1 cublasLtMatmul!)
extern "C" int tm_gemm_fp8_pure_w(
    int w_trans, int m_pad, int n, int k,
    const uint8_t* a_fp8_u8, const float* a_scale_ptr,
    const uint8_t* w_fp8_u8, const float* w_scale_ptr,
    __nv_bfloat16* c_bf16
) {
    if (m_pad <= 0) return 0;
    const __nv_fp8_e4m3* a_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(a_fp8_u8);
    const __nv_fp8_e4m3* w_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8_u8);
    const __nv_fp8_e4m3* b_ptr = w_fp8;
    if (!w_trans) {
        dim3 blk(32, 8), grd((n + 31) / 32, (k + 31) / 32);
        k_tm_fp8_trans32<<<grd, blk, 0, s_stream>>>(w_fp8, s_fp8_b, k, n);
        b_ptr = s_fp8_b;
    }
    TmFp8Plan* plan = tm_get_fp8_plan(m_pad, n, k, n, false);
    if (!plan->valid) return -1;
    float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_ptr, sizeof(w_scale_ptr));
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr));
    cublasStatus_t st = cublasLtMatmul(
        s_cublaslt, plan->desc, &alpha,
        b_ptr, plan->layA, a_fp8, plan->layB,
        &beta, c_bf16, plan->layC, c_bf16, plan->layC,
        &plan->algo, s_lt_ws, S_LT_WS_BYTES, s_stream
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// Pure FP8 dW GEMM: C[m_out, n_out] = A_fp8[k_pad, m_out]^T @ B_fp8[k_pad, n_out] (zero amax/quant/autotune sync!)
extern "C" int tm_gemm_fp8_dw_tn(
    int m_out, int n_out, int k_pad,
    const uint8_t* a_fp8_u8, const float* a_scale_ptr,
    const uint8_t* b_fp8_u8, const float* b_scale_ptr,
    __nv_bfloat16* c_bf16
) {
    if (k_pad <= 0) return 0;
    const __nv_fp8_e4m3* a_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(a_fp8_u8);
    const __nv_fp8_e4m3* b_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(b_fp8_u8);
    dim3 blk(32, 8);
    k_tm_fp8_trans32<<<dim3((m_out + 31) / 32, (k_pad + 31) / 32), blk, 0, s_stream>>>(a_fp8, s_fp8_a, k_pad, m_out);
    k_tm_fp8_trans32<<<dim3((n_out + 31) / 32, (k_pad + 31) / 32), blk, 0, s_stream>>>(b_fp8, s_fp8_b, k_pad, n_out);
    TmFp8Plan* plan = tm_get_fp8_plan(m_out, n_out, k_pad, n_out, false);
    if (!plan->valid) return -1;
    float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &b_scale_ptr, sizeof(b_scale_ptr));
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr));
    cublasStatus_t st = cublasLtMatmul(
        s_cublaslt, plan->desc, &alpha,
        s_fp8_b, plan->layA, s_fp8_a, plan->layB,
        &beta, c_bf16, plan->layC, c_bf16, plan->layC,
        &plan->algo, s_lt_ws, S_LT_WS_BYTES, s_stream
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

static void tm_ensure_exp_scratch(size_t elems_need) {
    if (elems_need <= s_exp_buf_cap) return;
    for (int i = 0; i < N_EXP_STREAMS; ++i) {
        if (s_exp_a[i]) cudaFree(s_exp_a[i]);
        if (s_exp_b[i]) cudaFree(s_exp_b[i]);
        if (s_exp_dw[i]) cudaFree(s_exp_dw[i]);
        cudaMalloc(&s_exp_a[i], elems_need * sizeof(__nv_fp8_e4m3));
        cudaMalloc(&s_exp_b[i], elems_need * sizeof(__nv_fp8_e4m3));
        cudaMalloc(&s_exp_dw[i], elems_need * sizeof(__nv_bfloat16));
    }
    s_exp_buf_cap = elems_need;
}

// 8-Stream Concurrent Grouped FP8 MoE Forward (all E experts dispatched across 8 non-blocking streams!)
extern "C" int tm_moe_fp8_fwd_group(
    int E, const int32_t* pad_offs_host, int n_out, int k_in,
    const uint8_t* x_fp8_u8, const float* x_scale_ptr,
    const uint8_t* w_fp8_u8, const float* w_scales,
    __nv_bfloat16* y_bf16
) {
    const __nv_fp8_e4m3* x_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(x_fp8_u8);
    const __nv_fp8_e4m3* w_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8_u8);
    int64_t w_elems = (int64_t)n_out * k_in;
    float alpha = 1.0f, beta = 0.0f;

    cudaEventRecord(s_exp_start, s_stream);
    for (int si = 0; si < N_EXP_STREAMS; ++si) {
        cudaStreamWaitEvent(s_exp_streams[si], s_exp_start, 0);
    }

    int start_e = 0;
    for (int e = 0; e < E; ++e) {
        int end_e = pad_offs_host[e];
        int c_pad = end_e - start_e;
        if (c_pad > 0) {
            int si = e & (N_EXP_STREAMS - 1);
            cudaStream_t strm = s_exp_streams[si];
            TmFp8Plan* plan = tm_get_fp8_plan(c_pad, n_out, k_in, n_out, false);
            if (!plan->valid) return -1;
            cublasLtMatmulDesc_t desc = plan->stream_desc[si];
            const float* ws = w_scales + e;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws, sizeof(ws));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale_ptr, sizeof(x_scale_ptr));
            cublasStatus_t st = cublasLtMatmul(
                s_cublaslt, desc, &alpha,
                w_fp8 + (int64_t)e * w_elems, plan->layA,
                x_fp8 + (int64_t)start_e * k_in, plan->layB,
                &beta, y_bf16 + (int64_t)start_e * n_out, plan->layC,
                y_bf16 + (int64_t)start_e * n_out, plan->layC,
                &plan->algo, s_exp_lt_ws[si], S_EXP_LT_WS_BYTES, strm
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }
        start_e = end_e;
    }

    for (int si = 0; si < N_EXP_STREAMS; ++si) {
        cudaEventRecord(s_exp_done[si], s_exp_streams[si]);
        cudaStreamWaitEvent(s_stream, s_exp_done[si], 0);
    }
    return 0;
}

// 8-Stream Concurrent Grouped FP8 MoE Backward: computes dX + dW + Zero-G int8 Muon accum_q8 across 8 streams!
// For each expert e:
//   dX[c_pad, k_in] = dY_fp8[c_pad, n_out] @ W_fp8[n_out, k_in]
//   dW[n_out, k_in] = dY_fp8[c_pad, n_out]^T @ X_fp8[c_pad, k_in]  -> folded directly into m_q[e] / m_s[e]!
extern "C" int tm_moe_fp8_bwd_group(
    int E, const int32_t* pad_offs_host, int n_out, int k_in,
    const uint8_t* dy_fp8_u8, const float* dy_scale_ptr,
    const uint8_t* x_fp8_u8, const float* x_scale_ptr,
    const uint8_t* w_fp8_u8, const float* w_scales,
    __nv_bfloat16* dx_bf16,
    int8_t* m_q_all, __nv_bfloat16* m_s_all,
    float beta_m, int is_first, int use_sr, uint32_t seed_base
) {
    const __nv_fp8_e4m3* dy_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(dy_fp8_u8);
    const __nv_fp8_e4m3* x_fp8  = reinterpret_cast<const __nv_fp8_e4m3*>(x_fp8_u8);
    const __nv_fp8_e4m3* w_fp8  = reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8_u8);
    int64_t w_elems = (int64_t)n_out * k_in;
    int max_c = 0;
    {
        int prev = 0;
        for (int e = 0; e < E; ++e) { max_c = std::max(max_c, pad_offs_host[e] - prev); prev = pad_offs_host[e]; }
    }
    size_t need = std::max<size_t>((size_t)w_elems, (size_t)max_c * (size_t)std::max(n_out, k_in));
    tm_ensure_exp_scratch(need);

    float alpha = 1.0f, beta = 0.0f;
    cudaEventRecord(s_exp_start, s_stream);
    for (int si = 0; si < N_EXP_STREAMS; ++si) {
        cudaStreamWaitEvent(s_exp_streams[si], s_exp_start, 0);
    }

    int start_e = 0;
    int blocks_q = (int)((w_elems + 127) / 128);
    for (int e = 0; e < E; ++e) {
        int end_e = pad_offs_host[e];
        int c_pad = end_e - start_e;
        int si = e & (N_EXP_STREAMS - 1);
        cudaStream_t strm = s_exp_streams[si];
        int8_t* mq_e = m_q_all + (int64_t)e * w_elems;
        __nv_bfloat16* ms_e = m_s_all + ((int64_t)e * w_elems) / 128;
        uint32_t seed = seed_base ^ (uint32_t)(e * 2654435761u);

        if (c_pad == 0) {
            if (is_first) {
                cudaMemsetAsync(s_exp_dw[si], 0, (size_t)w_elems * sizeof(__nv_bfloat16), strm);
                k_muon_accum_q8<<<blocks_q, 128, 0, strm>>>(s_exp_dw[si], mq_e, ms_e, w_elems, beta_m, 1, use_sr, seed);
            }
            continue;
        }

        // 1. dX[c_pad, k_in] = dY_fp8[c_pad, n_out] @ W_fp8[n_out, k_in]
        {
            dim3 blk(32, 8), grd((k_in + 31) / 32, (n_out + 31) / 32);
            k_tm_fp8_trans32<<<grd, blk, 0, strm>>>(w_fp8 + (int64_t)e * w_elems, s_exp_b[si], n_out, k_in);
            TmFp8Plan* plan = tm_get_fp8_plan(c_pad, k_in, n_out, k_in, false);
            if (!plan->valid) return -1;
            cublasLtMatmulDesc_t desc = plan->stream_desc[si];
            const float* ws = w_scales + e;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws, sizeof(ws));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dy_scale_ptr, sizeof(dy_scale_ptr));
            cublasStatus_t st = cublasLtMatmul(
                s_cublaslt, desc, &alpha,
                s_exp_b[si], plan->layA,
                dy_fp8 + (int64_t)start_e * n_out, plan->layB,
                &beta, dx_bf16 + (int64_t)start_e * k_in, plan->layC,
                dx_bf16 + (int64_t)start_e * k_in, plan->layC,
                &plan->algo, s_exp_lt_ws[si], S_EXP_LT_WS_BYTES, strm
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }

        // 2. dW[n_out, k_in] = dY_fp8[c_pad, n_out]^T @ X_fp8[c_pad, k_in]
        {
            dim3 blk(32, 8);
            k_tm_fp8_trans32<<<dim3((n_out + 31) / 32, (c_pad + 31) / 32), blk, 0, strm>>>(
                dy_fp8 + (int64_t)start_e * n_out, s_exp_a[si], c_pad, n_out
            );
            k_tm_fp8_trans32<<<dim3((k_in + 31) / 32, (c_pad + 31) / 32), blk, 0, strm>>>(
                x_fp8 + (int64_t)start_e * k_in, s_exp_b[si], c_pad, k_in
            );
            TmFp8Plan* plan = tm_get_fp8_plan(n_out, k_in, c_pad, k_in, false);
            if (!plan->valid) return -1;
            cublasLtMatmulDesc_t desc = plan->stream_desc[si];
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &x_scale_ptr, sizeof(x_scale_ptr));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dy_scale_ptr, sizeof(dy_scale_ptr));
            cublasStatus_t st = cublasLtMatmul(
                s_cublaslt, desc, &alpha,
                s_exp_b[si], plan->layA,
                s_exp_a[si], plan->layB,
                &beta, s_exp_dw[si], plan->layC,
                s_exp_dw[si], plan->layC,
                &plan->algo, s_exp_lt_ws[si], S_EXP_LT_WS_BYTES, strm
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }

        // 3. Immediately fold dW into Zero-G int8 momentum m_q[e] on the same stream (zero sync!)
        k_muon_accum_q8<<<blocks_q, 128, 0, strm>>>(s_exp_dw[si], mq_e, ms_e, w_elems, beta_m, is_first, use_sr, seed);

        start_e = end_e;
    }

    for (int si = 0; si < N_EXP_STREAMS; ++si) {
        cudaEventRecord(s_exp_done[si], s_exp_streams[si]);
        cudaStreamWaitEvent(s_stream, s_exp_done[si], 0);
    }
    return 0;
}

// ============================================================================
// 5. Fine-Grained MoE Routing (16-Aligned Padded) & Zero-Atomic Scatter/Gather
// ============================================================================
// Sigmoid + DeepSeek-V3 bias top-k routing (supports E <= 128, top_k <= 8)
__global__ void k_moe_topk_route(
    const float* __restrict__ logits, const float* __restrict__ expert_bias,
    int32_t* __restrict__ topk_idx, float* __restrict__ topk_gates, float* __restrict__ raw_scores,
    int32_t* __restrict__ counts, int n_tok, int E, int K
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    const float* lr = logits + (int64_t)t * E;
    float sc[128];
    float sel[128];
    for (int e = 0; e < E; ++e) {
        float s = 1.0f / (1.0f + expf(-lr[e]));
        sc[e] = s;
        sel[e] = s + expert_bias[e];
    }
    int best_e[8];
    float best_g[8];
    float gsum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int bi = 0;
        float bv = -1e30f;
        for (int e = 0; e < E; ++e) {
            if (sel[e] > bv) { bv = sel[e]; bi = e; }
        }
        best_e[k] = bi;
        best_g[k] = sc[bi];
        gsum += sc[bi];
        sel[bi] = -1e30f;
    }
    float inv = 1.0f / (gsum + 1e-6f);
    for (int k = 0; k < K; ++k) {
        int64_t p = (int64_t)t * K + k;
        topk_idx[p] = best_e[k];
        raw_scores[p] = best_g[k];
        topk_gates[p] = best_g[k] * inv;
        atomicAdd(&counts[best_e[k]], 1);
    }
}

// Compute 16-aligned padded offsets in meta[E..2E] (counts live in meta[0..E] -> single D2H transfer!)
__global__ void k_moe_prefix_padded(
    int32_t* meta_2e, int32_t* cursors, float* step_counts, int E, int align, int record_step
) {
    if (threadIdx.x == 0) {
        int32_t* counts = meta_2e;
        int32_t* pad_offs = meta_2e + E;
        int s = 0;
        for (int e = 0; e < E; ++e) {
            int c = counts[e];
            cursors[e] = s;
            int cp = (c > 0 && align > 1) ? ((c + align - 1) & ~(align - 1)) : c;
            s += cp;
            pad_offs[e] = s;
            if (record_step && step_counts) step_counts[e] += (float)c;
        }
    }
}

__global__ void k_moe_scatter_indices_pad(
    const int32_t* __restrict__ topk_idx, const float* __restrict__ topk_gates,
    int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_toks, int32_t* __restrict__ sorted_slot,
    float* __restrict__ sorted_gates, int32_t* __restrict__ tok_to_pos,
    int n_tok, int K
) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)n_tok * K;
    if (p >= tot) return;
    int e = topk_idx[p];
    int pos = atomicAdd(&cursors[e], 1);
    sorted_toks[pos] = (int32_t)(p / K);
    sorted_slot[pos] = (int32_t)p;
    sorted_gates[pos] = topk_gates[p];
    tok_to_pos[p] = pos;
}

extern "C" void tm_moe_route_fwd_pad(
    const float* logits, const float* expert_bias,
    int32_t* topk_idx, float* topk_gates, float* raw_scores,
    int32_t* meta_2e, int32_t* cursors, float* step_counts,
    int32_t* sorted_toks, int32_t* sorted_slot, float* sorted_gates, int32_t* tok_to_pos,
    int n_tok, int E, int K, int align, int n_pad_cap, int record_step
) {
    cudaMemsetAsync(meta_2e, 0, (size_t)E * sizeof(int32_t), s_stream);
    cudaMemsetAsync(sorted_toks, 0xFF, (size_t)n_pad_cap * sizeof(int32_t), s_stream); // -1 marks padding rows!
    k_moe_topk_route<<<(n_tok + 255) / 256, 256, 0, s_stream>>>(
        logits, expert_bias, topk_idx, topk_gates, raw_scores, meta_2e, n_tok, E, K
    );
    k_moe_prefix_padded<<<1, 1, 0, s_stream>>>(meta_2e, cursors, step_counts, E, align, record_step);
    int64_t tot = (int64_t)n_tok * K;
    k_moe_scatter_indices_pad<<<(int)((tot + 255) / 256), 256, 0, s_stream>>>(
        topk_idx, topk_gates, cursors, sorted_toks, sorted_slot, sorted_gates, tok_to_pos, n_tok, K
    );
}

// Gather with automatic zeroing of padding rows (sorted_toks[row] < 0)
__global__ void k_moe_gather_bf16_pad(const __nv_bfloat16* __restrict__ src, const int32_t* __restrict__ sorted_toks,
                                      __nv_bfloat16* __restrict__ dst, int n_rows, int D) {
    int row = blockIdx.x;
    int tok = sorted_toks[row];
    __nv_bfloat16* d = dst + (int64_t)row * D;
    if (tok >= 0) {
        const __nv_bfloat16* s = src + (int64_t)tok * D;
        for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] = s[i];
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) d[i] = __float2bfloat16(0.0f);
    }
}

extern "C" void tm_moe_gather_bf16_pad(const __nv_bfloat16* src, const int32_t* sorted_toks, __nv_bfloat16* dst, int n_rows, int D) {
    if (n_rows <= 0) return;
    k_moe_gather_bf16_pad<<<n_rows, 256, 0, s_stream>>>(src, sorted_toks, dst, n_rows, D);
}

// ZERO-ATOMIC token-parallel scatter-add: out_bf16[t] += sum_{k=0..K-1} topk_gates[t,k] * y_exp[tok_to_pos[t,k]]
__global__ void k_moe_scatter_add_tok(
    const __nv_bfloat16* __restrict__ y_exp, const int32_t* __restrict__ tok_to_pos,
    const float* __restrict__ topk_gates, __nv_bfloat16* __restrict__ out_bf16,
    int n_tok, int K, int D
) {
    int t = blockIdx.x;
    int pos[8];
    float g[8];
    for (int k = 0; k < K; ++k) {
        pos[k] = tok_to_pos[(int64_t)t * K + k];
        g[k] = topk_gates[(int64_t)t * K + k];
    }
    __nv_bfloat16* out = out_bf16 + (int64_t)t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = __bfloat162float(out[i]);
        for (int k = 0; k < K; ++k) acc += __bfloat162float(y_exp[(int64_t)pos[k] * D + i]) * g[k];
        out[i] = __float2bfloat16(acc);
    }
}

extern "C" void tm_moe_scatter_add_tok(
    const __nv_bfloat16* y_exp, const int32_t* tok_to_pos, const float* topk_gates,
    __nv_bfloat16* out_bf16, int n_tok, int K, int D
) {
    k_moe_scatter_add_tok<<<n_tok, 256, 0, s_stream>>>(y_exp, tok_to_pos, topk_gates, out_bf16, n_tok, K, D);
}

// Backward through scatter-add (handles padding rows cleanly by writing 0.0!)
__global__ void k_moe_scatter_bwd_pad(
    const __nv_bfloat16* __restrict__ drouted, const __nv_bfloat16* __restrict__ y_exp,
    const int32_t* __restrict__ sorted_toks, const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ sorted_gates,
    __nv_bfloat16* __restrict__ dy_exp, float* __restrict__ d_topk_gates, int n_rows, int D
) {
    int row = blockIdx.x;
    int tok = sorted_toks[row];
    __nv_bfloat16* dye = dy_exp + (int64_t)row * D;
    if (tok < 0) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) dye[i] = __float2bfloat16(0.0f);
        return;
    }
    float g = sorted_gates[row];
    const __nv_bfloat16* dr = drouted + (int64_t)tok * D;
    const __nv_bfloat16* ye = y_exp + (int64_t)row * D;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float drv = __bfloat162float(dr[i]);
        dye[i] = __float2bfloat16(drv * g);
        dot += drv * __bfloat162float(ye[i]);
    }
    for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_down_sync(0xffffffff, dot, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) d_topk_gates[sorted_slot[row]] = v;
    }
}

extern "C" void tm_moe_scatter_bwd_pad(
    const __nv_bfloat16* drouted, const __nv_bfloat16* y_exp,
    const int32_t* sorted_toks, const int32_t* sorted_slot, const float* sorted_gates,
    __nv_bfloat16* dy_exp, float* d_topk_gates, int n_rows, int D
) {
    if (n_rows <= 0) return;
    k_moe_scatter_bwd_pad<<<n_rows, 256, 0, s_stream>>>(
        drouted, y_exp, sorted_toks, sorted_slot, sorted_gates, dy_exp, d_topk_gates, n_rows, D
    );
}

// ZERO-ATOMIC token-parallel gather backward: dx_bf16[t] += sum_{k=0..K-1} dx_exp[tok_to_pos[t,k]]
__global__ void k_moe_gather_bwd_tok(
    const __nv_bfloat16* __restrict__ dx_exp, const int32_t* __restrict__ tok_to_pos,
    __nv_bfloat16* __restrict__ dx_bf16, int n_tok, int K, int D
) {
    int t = blockIdx.x;
    int pos[8];
    for (int k = 0; k < K; ++k) pos[k] = tok_to_pos[(int64_t)t * K + k];
    __nv_bfloat16* dst = dx_bf16 + (int64_t)t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = __bfloat162float(dst[i]);
        for (int k = 0; k < K; ++k) acc += __bfloat162float(dx_exp[(int64_t)pos[k] * D + i]);
        dst[i] = __float2bfloat16(acc);
    }
}

extern "C" void tm_moe_gather_bwd_tok(
    const __nv_bfloat16* dx_exp, const int32_t* tok_to_pos,
    __nv_bfloat16* dx_bf16, int n_tok, int K, int D
) {
    k_moe_gather_bwd_tok<<<n_tok, 256, 0, s_stream>>>(dx_exp, tok_to_pos, dx_bf16, n_tok, K, D);
}

// Backward through top-k gate normalization + sigmoid -> d_logits[n_tok, E] in BF16!
__global__ void k_moe_router_bwd(
    const int32_t* __restrict__ topk_idx, const float* __restrict__ raw_scores,
    const float* __restrict__ topk_gates, const float* __restrict__ d_topk_gates,
    __nv_bfloat16* __restrict__ d_logits_bf16, int n_tok, int E, int K
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    __nv_bfloat16* out = d_logits_bf16 + (int64_t)t * E;
    for (int e = 0; e < E; ++e) out[e] = __float2bfloat16(0.0f);
    float s_sum = 0.0f, dot = 0.0f;
    for (int k = 0; k < K; ++k) {
        int64_t p = (int64_t)t * K + k;
        s_sum += raw_scores[p];
        dot += d_topk_gates[p] * topk_gates[p];
    }
    float inv = 1.0f / (s_sum + 1e-6f);
    for (int k = 0; k < K; ++k) {
        int64_t p = (int64_t)t * K + k;
        float s = raw_scores[p];
        float d_s = (d_topk_gates[p] - dot) * inv;
        float d_l = d_s * s * (1.0f - s);
        out[topk_idx[p]] = __float2bfloat16(d_l);
    }
}

extern "C" void tm_moe_router_bwd(
    const int32_t* topk_idx, const float* raw_scores, const float* topk_gates, const float* d_topk_gates,
    __nv_bfloat16* d_logits_bf16, int n_tok, int E, int K
) {
    k_moe_router_bwd<<<(n_tok + 255) / 256, 256, 0, s_stream>>>(
        topk_idx, raw_scores, topk_gates, d_topk_gates, d_logits_bf16, n_tok, E, K
    );
}

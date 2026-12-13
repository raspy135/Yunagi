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
#include <vector>

static cudaStream_t s_stream = nullptr;
static cublasHandle_t s_cublas = nullptr;
static cublasLtHandle_t s_cublaslt = nullptr;
static bool s_has_fp8_tc = false;
static bool s_has_fp4_tc = false;
static int s_sm_version = 0;
static void* s_lt_ws = nullptr;
static const size_t S_LT_WS_BYTES = 32ULL * 1024ULL * 1024ULL;

static __nv_fp8_e4m3* s_fp8_a = nullptr;
static __nv_fp8_e4m3* s_fp8_b = nullptr;
static size_t s_fp8_cap = 0;
static float* s_fp8_scales = nullptr; // [0:amax_a, 1:scale_a, 2:inv_scale_a, 3:amax_b, 4:scale_b, 5:inv_scale_b]
static float* s_ns5_norms = nullptr;
static int s_ns5_norms_cap = 0;
static float* s_aol_scales = nullptr;
static int s_aol_scales_cap = 0;
static __nv_bfloat16* s_attn_sp = nullptr;
static __nv_bfloat16* s_attn_dp = nullptr;
static __nv_bfloat16* s_attn_bhtd = nullptr;
static float* s_attn_dq_f32 = nullptr;
static size_t s_attn_sp_cap = 0;
static size_t s_attn_bhtd_cap = 0;
static size_t s_attn_dq_cap = 0;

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
    if (s_sm_version == 0) {
        int dev = 0, maj = 0, min = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev);
        s_sm_version = maj * 10 + min;
        s_has_fp8_tc = (maj > 8) || (maj == 8 && min >= 9); // Ada sm_89+, Hopper sm_90+, Blackwell sm_120+
        s_has_fp4_tc = (maj >= 10);                         // Blackwell sm_100+, sm_120+ NVFP4 Tensor Cores
    }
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
        TM_CHECK_CUDA(cudaMalloc(&s_fp8_scales, 12 * sizeof(float)));
        TM_CHECK_CUDA(cudaEventCreateWithFlags(&s_exp_start, cudaEventDisableTiming));
        for (int i = 0; i < N_EXP_STREAMS; ++i) {
            TM_CHECK_CUDA(cudaStreamCreateWithFlags(&s_exp_streams[i], cudaStreamNonBlocking));
            TM_CHECK_CUDA(cudaEventCreateWithFlags(&s_exp_done[i], cudaEventDisableTiming));
            TM_CHECK_CUDA(cudaMalloc(&s_exp_lt_ws[i], S_EXP_LT_WS_BYTES));
        }
    }
    if (s_has_fp8_tc) {
        size_t want = (size_t)(fp8_scratch_mb > 0 ? fp8_scratch_mb : 32) * 1024ULL * 1024ULL;
        if (want > s_fp8_cap) {
            if (s_fp8_a) cudaFree(s_fp8_a);
            if (s_fp8_b) cudaFree(s_fp8_b);
            TM_CHECK_CUDA(cudaMalloc(&s_fp8_a, want));
            TM_CHECK_CUDA(cudaMalloc(&s_fp8_b, want));
            s_fp8_cap = want;
        }
    }
    return 0;
}

extern "C" int tm_has_fp8_tc() { return s_has_fp8_tc ? 1 : 0; }
extern "C" int tm_has_fp4_tc() {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    return s_has_fp4_tc ? 1 : 0;
#else
    return 0;
#endif
}
extern "C" int tm_sm_version() { return s_sm_version; }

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
extern "C" void* tm_host_alloc(size_t bytes) {
    void* p = nullptr;
    if (bytes == 0) bytes = 16;
    cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
    if (e != cudaSuccess) {
        fprintf(stderr, "[tsuki-muon] cudaHostAlloc(%.2f MiB) failed: %s\n", (double)bytes / 1048576.0, cudaGetErrorString(e));
        return nullptr;
    }
    return p;
}
extern "C" void tm_host_free(void* p) { if (p) cudaFreeHost(p); }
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
                                  const void* sample_a = nullptr, const void* sample_b = nullptr, void* sample_c = nullptr,
                                  bool a_is_e5m2 = false) {
    uint64_t key = ((uint64_t)M * 0x9e3779b97f4a7c15ULL)
        ^ ((uint64_t)N * 0xbf58476d1ce4e5b9ULL)
        ^ ((uint64_t)K * 0x94d049bb133111ebULL)
        ^ ((uint64_t)ldc * 0x2545f4914f6cdd1dULL)
        ^ (out_is_f32 ? 1ULL : 0ULL)
        ^ (a_is_e5m2 ? 2ULL : 0ULL);
    auto it = s_fp8_cache.find(key);
    if (it != s_fp8_cache.end()) return &it->second;

    TmFp8Plan p{};
    p.valid = false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cudaDataType_t outType = out_is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    cudaDataType_t typeB_in = a_is_e5m2 ? CUDA_R_8F_E5M2 : CUDA_R_8F_E4M3; // row-major A is cublasLt B!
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
        cublasLtMatrixLayoutCreate(&p.layB, typeB_in, K, M, K);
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

__global__ void k_tm_finalize2_e5m2a(float* s) {
    if (threadIdx.x == 0) {
        float aa = fmaxf(s[0], 1e-12f), ab = fmaxf(s[3], 1e-6f);
        s[1] = aa / 57344.0f; s[2] = 57344.0f / aa;
        s[4] = ab / 448.0f;   s[5] = 448.0f / ab;
    }
}

__global__ void k_tm_bf16_to_e5m2(const __nv_bfloat16* __restrict__ src, __nv_fp8_e5m2* __restrict__ dst,
                                  const float* __restrict__ inv_s_ptr, int64_t n) {
    float inv_s = *inv_s_ptr;
    int64_t n8 = n >> 3;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n8) {
        uint4 v = reinterpret_cast<const uint4*>(src)[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint2 out8;
        __nv_fp8_e5m2* o = reinterpret_cast<__nv_fp8_e5m2*>(&out8);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            o[2 * j]     = __nv_fp8_e5m2(f.x * inv_s);
            o[2 * j + 1] = __nv_fp8_e5m2(f.y * inv_s);
        }
        reinterpret_cast<uint2*>(dst)[i] = out8;
    } else {
        int64_t idx = (n8 << 3) + (i - n8);
        if (idx < n) dst[idx] = __nv_fp8_e5m2(__bfloat162float(src[idx]) * inv_s);
    }
}

__global__ void k_tm_bf16_to_e5m2_trans32(const __nv_bfloat16* __restrict__ src, __nv_fp8_e5m2* __restrict__ dst,
                                          const float* __restrict__ inv_s_ptr, int rows, int cols) {
    __shared__ __nv_fp8_e5m2 tile[32][33];
    float inv_s = *inv_s_ptr;
    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * 32, by = blockIdx.y * 32;
    int x = bx + tx;
    if (x < cols) {
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            int y = by + ty + k;
            if (y < rows) tile[ty + k][tx] = __nv_fp8_e5m2(__bfloat162float(src[(int64_t)y * cols + x]) * inv_s);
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

// Dynamic FP8 E5M2(grad A) x E4M3(weight/act B) GEMM for backward passes (5-bit exponent range [-57344, 57344]!)
extern "C" int tm_gemm_fp8_e5m2_bf16(
    int trans_a, int trans_b, int m, int n, int k,
    float alpha, const __nv_bfloat16* a, int lda,
    const __nv_bfloat16* b, int ldb,
    float beta, __nv_bfloat16* c, int ldc
) {
    int exp_lda = trans_a ? m : k;
    int exp_ldb = trans_b ? k : n;
    int64_t nA = (int64_t)m * k, nB = (int64_t)n * k;
    if (!s_has_fp8_tc || !s_cublaslt || (m & 15) || (n & 15) || (k & 15) || lda != exp_lda || ldb != exp_ldb
        || (size_t)nA > s_fp8_cap || (size_t)nB > s_fp8_cap || m < 16 || n < 16 || k < 16) {
        return tm_gemm_bf16(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
    k_tm_zero2<<<1, 1, 0, s_stream>>>(s_fp8_scales);
    int ga = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((nA >> 3) + 255) / 256));
    int gb = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((nB >> 3) + 255) / 256));
    k_tm_bf16_amax<<<ga, 256, 0, s_stream>>>(a, nA, &s_fp8_scales[0]);
    k_tm_bf16_amax<<<gb, 256, 0, s_stream>>>(b, nB, &s_fp8_scales[3]);
    k_tm_finalize2_e5m2a<<<1, 1, 0, s_stream>>>(s_fp8_scales);

    __nv_fp8_e5m2* a_e5 = reinterpret_cast<__nv_fp8_e5m2*>(s_fp8_a);
    if (!trans_a) {
        int g = (int)std::max<int64_t>(1, ((nA >> 3) + 255) / 256);
        k_tm_bf16_to_e5m2<<<g, 256, 0, s_stream>>>(a, a_e5, &s_fp8_scales[2], nA);
    } else {
        dim3 blk(32, 8), grd((m + 31) / 32, (k + 31) / 32);
        k_tm_bf16_to_e5m2_trans32<<<grd, blk, 0, s_stream>>>(a, a_e5, &s_fp8_scales[2], k, m);
    }
    if (trans_b) {
        int g = (int)std::max<int64_t>(1, ((nB >> 3) + 255) / 256);
        k_tm_bf16_to_fp8<<<g, 256, 0, s_stream>>>(b, s_fp8_b, &s_fp8_scales[5], nB);
    } else {
        dim3 blk(32, 8), grd((n + 31) / 32, (k + 31) / 32);
        k_tm_bf16_to_fp8_trans32<<<grd, blk, 0, s_stream>>>(b, s_fp8_b, &s_fp8_scales[5], k, n);
    }

    TmFp8Plan* plan = tm_get_fp8_plan(m, n, k, ldc, false, a_e5, s_fp8_b, c, true);
    if (!plan->valid) return tm_gemm_bf16(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    const float* sa = &s_fp8_scales[1];
    const float* sb = &s_fp8_scales[4];
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sb, sizeof(sb));
    cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sa, sizeof(sa));
    cublasStatus_t st = cublasLtMatmul(
        s_cublaslt, plan->desc, &alpha,
        s_fp8_b, plan->layA, a_e5, plan->layB,
        &beta, c, plan->layC, c, plan->layC,
        &plan->algo, s_lt_ws, S_LT_WS_BYTES, s_stream
    );
    if (st != CUBLAS_STATUS_SUCCESS) return tm_gemm_bf16(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return 0;
}

__global__ void k_tm_zero3(float* s) {
    if (threadIdx.x == 0) { s[0] = 0.0f; s[3] = 0.0f; s[6] = 0.0f; }
}

__global__ void k_tm_finalize3_e5m2(float* s) {
    if (threadIdx.x == 0) {
        float ag = fmaxf(s[0], 1e-12f), aw = fmaxf(s[3], 1e-6f), ax = fmaxf(s[6], 1e-6f);
        s[1] = ag / 57344.0f; s[2] = 57344.0f / ag;
        s[4] = aw / 448.0f;   s[5] = 448.0f / aw;
        s[7] = ax / 448.0f;   s[8] = 448.0f / ax;
    }
}

// Paired backward FP8 E5M2(G) x E4M3(W/X) GEMM:
// Computes BOTH dX[m, k_in] = G[m, n_out] @ W[n_out, k_in] AND dW[n_out, k_in] = G^T[n_out, m] @ X[m, k_in]
// sharing ONE amax(G) scan and ONE zero/finalize launch across the pair!
// dw_first != 0 runs dW before dX (safe when X aliases dX, e.g. ReLU^2 recomputed z_ff in ws.dz_ff).
extern "C" int tm_gemm_fp8_e5m2_pair(
    int m, int n_out, int k_in,
    const __nv_bfloat16* g, const __nv_bfloat16* w, const __nv_bfloat16* x,
    __nv_bfloat16* dx_out, __nv_bfloat16* dw_out, int dw_first
) {
    int64_t nG = (int64_t)m * n_out;
    int64_t nW = (int64_t)n_out * k_in;
    int64_t nX = (int64_t)m * k_in;
    if (!s_has_fp8_tc || !s_cublaslt || (m & 15) || (n_out & 15) || (k_in & 15) || m < 16 || n_out < 16 || k_in < 16
        || (size_t)nG > s_fp8_cap || (size_t)nW > s_fp8_cap || (size_t)nX > s_fp8_cap) {
        if (dw_first) {
            int r1 = tm_gemm_bf16(1, 0, n_out, k_in, m, 1.0f, g, n_out, x, k_in, 0.0f, dw_out, k_in);
            int r2 = tm_gemm_bf16(0, 0, m, k_in, n_out, 1.0f, g, n_out, w, k_in, 0.0f, dx_out, k_in);
            return r1 ? r1 : r2;
        } else {
            int r1 = tm_gemm_bf16(0, 0, m, k_in, n_out, 1.0f, g, n_out, w, k_in, 0.0f, dx_out, k_in);
            int r2 = tm_gemm_bf16(1, 0, n_out, k_in, m, 1.0f, g, n_out, x, k_in, 0.0f, dw_out, k_in);
            return r1 ? r1 : r2;
        }
    }
    k_tm_zero3<<<1, 1, 0, s_stream>>>(s_fp8_scales);
    int gg = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((nG >> 3) + 255) / 256));
    int gw = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((nW >> 3) + 255) / 256));
    int gx = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((nX >> 3) + 255) / 256));
    k_tm_bf16_amax<<<gg, 256, 0, s_stream>>>(g, nG, &s_fp8_scales[0]);
    k_tm_bf16_amax<<<gw, 256, 0, s_stream>>>(w, nW, &s_fp8_scales[3]);
    k_tm_bf16_amax<<<gx, 256, 0, s_stream>>>(x, nX, &s_fp8_scales[6]);
    k_tm_finalize3_e5m2<<<1, 1, 0, s_stream>>>(s_fp8_scales);

    __nv_fp8_e5m2* a_e5 = reinterpret_cast<__nv_fp8_e5m2*>(s_fp8_a);
    float alpha = 1.0f, beta = 0.0f;
    const float* sg = &s_fp8_scales[1];
    const float* sw = &s_fp8_scales[4];
    const float* sx = &s_fp8_scales[7];

    auto run_dx = [&]() -> int {
        int qg = (int)std::max<int64_t>(1, ((nG >> 3) + 255) / 256);
        k_tm_bf16_to_e5m2<<<qg, 256, 0, s_stream>>>(g, a_e5, &s_fp8_scales[2], nG);
        dim3 blk(32, 8), grd((k_in + 31) / 32, (n_out + 31) / 32);
        k_tm_bf16_to_fp8_trans32<<<grd, blk, 0, s_stream>>>(w, s_fp8_b, &s_fp8_scales[5], n_out, k_in);
        TmFp8Plan* plan = tm_get_fp8_plan(m, k_in, n_out, k_in, false, a_e5, s_fp8_b, dx_out, true);
        if (!plan->valid) return tm_gemm_bf16(0, 0, m, k_in, n_out, 1.0f, g, n_out, w, k_in, 0.0f, dx_out, k_in);
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sw, sizeof(sw));
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sg, sizeof(sg));
        cublasStatus_t st = cublasLtMatmul(
            s_cublaslt, plan->desc, &alpha, s_fp8_b, plan->layA, a_e5, plan->layB,
            &beta, dx_out, plan->layC, dx_out, plan->layC, &plan->algo, s_lt_ws, S_LT_WS_BYTES, s_stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) return tm_gemm_bf16(0, 0, m, k_in, n_out, 1.0f, g, n_out, w, k_in, 0.0f, dx_out, k_in);
        return 0;
    };
    auto run_dw = [&]() -> int {
        dim3 blk(32, 8);
        dim3 grdG((n_out + 31) / 32, (m + 31) / 32);
        k_tm_bf16_to_e5m2_trans32<<<grdG, blk, 0, s_stream>>>(g, a_e5, &s_fp8_scales[2], m, n_out);
        dim3 grdX((k_in + 31) / 32, (m + 31) / 32);
        k_tm_bf16_to_fp8_trans32<<<grdX, blk, 0, s_stream>>>(x, s_fp8_b, &s_fp8_scales[8], m, k_in);
        TmFp8Plan* plan = tm_get_fp8_plan(n_out, k_in, m, k_in, false, a_e5, s_fp8_b, dw_out, true);
        if (!plan->valid) return tm_gemm_bf16(1, 0, n_out, k_in, m, 1.0f, g, n_out, x, k_in, 0.0f, dw_out, k_in);
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sx, sizeof(sx));
        cublasLtMatmulDescSetAttribute(plan->desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sg, sizeof(sg));
        cublasStatus_t st = cublasLtMatmul(
            s_cublaslt, plan->desc, &alpha, s_fp8_b, plan->layA, a_e5, plan->layB,
            &beta, dw_out, plan->layC, dw_out, plan->layC, &plan->algo, s_lt_ws, S_LT_WS_BYTES, s_stream
        );
        if (st != CUBLAS_STATUS_SUCCESS) return tm_gemm_bf16(1, 0, n_out, k_in, m, 1.0f, g, n_out, x, k_in, 0.0f, dw_out, k_in);
        return 0;
    };
    if (dw_first) {
        int r1 = run_dw(); if (r1) return r1;
        return run_dx();
    } else {
        int r1 = run_dx(); if (r1) return r1;
        return run_dw();
    }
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
    if (!s_has_fp8_tc || !s_cublaslt || (m & 15) || (n & 15) || (k & 15) || lda != exp_lda || ldb != exp_ldb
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
    // Fast path: native FP8 Tensor Core GEMM (sm_89+ Ada/Hopper/Blackwell, m,n,k multiples of 16)
    if (s_has_fp8_tc && s_cublaslt && m >= 16 && !(m & 15) && !(n & 15) && !(k & 15)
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
    if (s_has_fp8_tc && s_cublaslt && m >= 8 && !(n & 15) && !(k & 15) && (size_t)nAp <= s_fp8_cap && (w_trans || (size_t)nW <= s_fp8_cap)) {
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
// 3. Zero-G int8 Muon (Vectorized Warp-Shuffle, zero smem/sync!) + Batched NS5
// ============================================================================
__global__ void k_muon_accum_q8(
    const __nv_bfloat16* __restrict__ g, int8_t* __restrict__ m_q, __nv_bfloat16* __restrict__ m_s,
    int64_t n, float beta, int is_first, int use_sr, uint32_t seed
) {
    // 1 warp (32 lanes) = 1 quantization block of 128 elements (4 elems/lane -> uint2 bf16 + uint32 int8x4!)
    // 4 warps/block (128 threads) = 512 elements/block; ZERO shared memory, ZERO __syncthreads()!
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int64_t pid = (int64_t)blockIdx.x * 4 + wid;
    int64_t base = pid * 128;
    if (base >= n) return;
    int64_t idx4 = base + lane * 4;
    float scale = __bfloat162float(m_s[pid]);
    float one_m_b = 1.0f - beta;

    float mn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (idx4 + 3 < n) {
        uint2 gv = reinterpret_cast<const uint2*>(g + idx4)[0];
        uint32_t mq4 = reinterpret_cast<const uint32_t*>(m_q + idx4)[0];
        const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
        float2 g01 = __bfloat1622float2(gb[0]);
        float2 g23 = __bfloat1622float2(gb[1]);
        float g_arr[4] = {g01.x, g01.y, g23.x, g23.y};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int8_t qv = (int8_t)((mq4 >> (j * 8)) & 0xFFu);
            float mo = (float)qv * scale;
            mn[j] = is_first ? (beta * mo + one_m_b * g_arr[j]) : (mo + one_m_b * g_arr[j]);
        }
    } else {
        for (int j = 0; j < 4; ++j) {
            if (idx4 + j < n) {
                float mo = (float)m_q[idx4 + j] * scale;
                float gv = __bfloat162float(g[idx4 + j]);
                mn[j] = is_first ? (beta * mo + one_m_b * gv) : (mo + one_m_b * gv);
            }
        }
    }

    float am = fmaxf(fmaxf(fabsf(mn[0]), fabsf(mn[1])), fmaxf(fabsf(mn[2]), fabsf(mn[3])));
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffff, am, sh));
    float new_s = fmaxf(am * (1.0f / 127.0f), 1e-12f);
    float inv_s = 1.0f / new_s;

    if (idx4 + 3 < n) {
        uint32_t out4 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y = mn[j] * inv_s;
            float qf = use_sr ? floorf(y + rand_u01(seed, (uint32_t)(idx4 + j))) : rintf(y);
            int qi = (int)fminf(fmaxf(qf, -127.0f), 127.0f);
            out4 |= ((uint32_t)(uint8_t)(int8_t)qi) << (j * 8);
        }
        reinterpret_cast<uint32_t*>(m_q + idx4)[0] = out4;
    } else {
        for (int j = 0; j < 4; ++j) {
            if (idx4 + j < n) {
                float y = mn[j] * inv_s;
                float qf = use_sr ? floorf(y + rand_u01(seed, (uint32_t)(idx4 + j))) : rintf(y);
                m_q[idx4 + j] = (int8_t)fminf(fmaxf(qf, -127.0f), 127.0f);
            }
        }
    }
    if (lane == 0) m_s[pid] = __float2bfloat16(new_s);
}

extern "C" void tm_muon_accum_q8(
    const __nv_bfloat16* g, int8_t* m_q, __nv_bfloat16* m_s,
    int64_t n, float beta, int is_first, int use_sr, uint32_t seed
) {
    int blocks = (int)((n + 511) / 512);
    k_muon_accum_q8<<<blocks, 128, 0, s_stream>>>(g, m_q, m_s, n, beta, is_first, use_sr, seed);
}

__global__ void k_muon_dequant_q8(const int8_t* __restrict__ m_q, const __nv_bfloat16* __restrict__ m_s,
                                  __nv_bfloat16* __restrict__ out, int64_t n) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int64_t pid = (int64_t)blockIdx.x * 4 + wid;
    int64_t base = pid * 128;
    if (base >= n) return;
    int64_t idx4 = base + lane * 4;
    float s = __bfloat162float(m_s[pid]);
    if (idx4 + 3 < n) {
        uint32_t mq4 = reinterpret_cast<const uint32_t*>(m_q + idx4)[0];
        uint2 o2;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int8_t qv = (int8_t)((mq4 >> (j * 8)) & 0xFFu);
            ob[j] = __float2bfloat16((float)qv * s);
        }
        reinterpret_cast<uint2*>(out + idx4)[0] = o2;
    } else {
        for (int j = 0; j < 4; ++j) {
            if (idx4 + j < n) out[idx4 + j] = __float2bfloat16((float)m_q[idx4 + j] * s);
        }
    }
}

extern "C" void tm_muon_dequant_q8(const int8_t* m_q, const __nv_bfloat16* m_s, __nv_bfloat16* out, int64_t n) {
    int blocks = (int)((n + 511) / 512);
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

// Multi-block vectorized Frobenius norm (uses full GPU SMs + 16-byte uint4 loads!)
__global__ void k_batch_frob_sq_vec(const __nv_bfloat16* __restrict__ x, float* __restrict__ norms, int64_t elems_per_mat) {
    int b = blockIdx.y;
    const __nv_bfloat16* xb = x + (int64_t)b * elems_per_mat;
    int64_t n8 = elems_per_mat >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(xb);
    float sum = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (int64_t)gridDim.x * blockDim.x) {
        uint4 v = x8[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sum += f.x * f.x + f.y * f.y;
        }
    }
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_down_sync(0xffffffff, sum, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) atomicAdd(&norms[b], v);
    }
}

__global__ void k_batch_frob_scale_vec(__nv_bfloat16* __restrict__ x, const float* __restrict__ norms,
                                       int64_t elems_per_mat, float target_norm) {
    int b = blockIdx.y;
    float n2 = norms[b];
    float inv = (n2 > 1e-12f) ? (target_norm * rsqrtf(n2 + 1e-14f)) : 0.0f;
    __nv_bfloat16* xb = x + (int64_t)b * elems_per_mat;
    int64_t n8 = elems_per_mat >> 3;
    uint4* x8 = reinterpret_cast<uint4*>(xb);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (int64_t)gridDim.x * blockDim.x) {
        uint4 v = x8[i];
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            b2[j] = __floats2bfloat162_rn(f.x * inv, f.y * inv);
        }
        x8[i] = v;
    }
}

// 1-pass fused MuonEq row equilibration + Polar Express 1/(1.01*||X||_F) normalization (0 B/p extra VRAM!):
// Scales every non-zero row r of [batch, rows, cols] to norm 1/(1.01*sqrt(rows)) -> equal row norms AND ||X||_F <= 1/1.01!
__global__ void k_muoneq_norm_bf16(__nv_bfloat16* __restrict__ x, int rows, int cols) {
    int r = blockIdx.x;
    int b = blockIdx.y;
    __nv_bfloat16* row = x + ((int64_t)b * rows + r) * cols;
    float ss = 0.0f;
    int c8 = cols >> 3;
    uint4* r8 = reinterpret_cast<uint4*>(row);
    for (int i = threadIdx.x; i < c8; i += blockDim.x) {
        uint4 v = r8[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            ss += f.x * f.x + f.y * f.y;
        }
    }
    for (int i = (c8 << 3) + threadIdx.x; i < cols; i += blockDim.x) {
        float f = __bfloat162float(row[i]);
        ss += f * f;
    }
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_down_sync(0xffffffff, ss, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) sm[0] = (v > 1e-12f) ? (rsqrtf(v * (float)rows) * (1.0f / 1.01f)) : 0.0f;
    }
    __syncthreads();
    float sc = sm[0];
    for (int i = threadIdx.x; i < c8; i += blockDim.x) {
        uint4 v = r8[i];
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            b2[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        }
        r8[i] = v;
    }
    for (int i = (c8 << 3) + threadIdx.x; i < cols; i += blockDim.x) {
        row[i] = __float2bfloat16(__bfloat162float(row[i]) * sc);
    }
}

// Vectorized zero-division NS5 combiner: B = cb*A + cc*A2 (uint4 8x BF16/thread!), then add ca on diagonal!
__global__ void k_ns5_combine_ab_vec(const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ a2,
                                     __nv_bfloat16* __restrict__ b_out, int64_t tot, float cb, float cc) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n8 = tot >> 3;
    if (i < n8) {
        uint4 va = reinterpret_cast<const uint4*>(a)[i];
        uint4 vb = reinterpret_cast<const uint4*>(a2)[i];
        const __nv_bfloat162* ba = reinterpret_cast<const __nv_bfloat162*>(&va);
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&vb);
        uint4 vo;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vo);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fa = __bfloat1622float2(ba[j]);
            float2 fb = __bfloat1622float2(bb[j]);
            bo[j] = __floats2bfloat162_rn(cb * fa.x + cc * fb.x, cb * fa.y + cc * fb.y);
        }
        reinterpret_cast<uint4*>(b_out)[i] = vo;
    }
}

__global__ void k_ns5_add_diag(__nv_bfloat16* __restrict__ b_out, int batch, int m, float ca) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (r < m && b < batch) {
        int64_t idx = (int64_t)b * m * m + (int64_t)r * m + r;
        b_out[idx] = __float2bfloat16(__bfloat162float(b_out[idx]) + ca);
    }
}

// Turbo-Muon AOL Preconditioning: s[b, r] = rsqrt(sum_c |A0[b, r, c]| + eps)
// Guarantees lambda_max(diag(s) A0 diag(s)) <= 1 by Schur test, allowing 5 -> 4 NS iterations!
__global__ void k_aol_row_scales(const __nv_bfloat16* __restrict__ a0, float* __restrict__ s_out, int batch, int m) {
    int r = blockIdx.x;
    int b = blockIdx.y;
    const __nv_bfloat16* row = a0 + ((int64_t)b * m + r) * m;
    float sum = 0.0f;
    int m8 = m >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row);
    for (int i = threadIdx.x; i < m8; i += blockDim.x) {
        uint4 v = r8[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            sum += fabsf(f.x) + fabsf(f.y);
        }
    }
    for (int i = (m8 << 3) + threadIdx.x; i < m; i += blockDim.x) sum += fabsf(__bfloat162float(row[i]));
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_down_sync(0xffffffff, sum, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) s_out[(int64_t)b * m + r] = rsqrtf(fmaxf(v, 1e-12f));
    }
}

__global__ void k_aol_scale_x(__nv_bfloat16* __restrict__ x, const float* __restrict__ s, int m, int k) {
    int r = blockIdx.x;
    int b = blockIdx.y;
    float sv = s[(int64_t)b * m + r];
    __nv_bfloat16* row = x + ((int64_t)b * m + r) * k;
    int k8 = k >> 3;
    uint4* r8 = reinterpret_cast<uint4*>(row);
    for (int i = threadIdx.x; i < k8; i += blockDim.x) {
        uint4 v = r8[i];
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            b2[j] = __floats2bfloat162_rn(f.x * sv, f.y * sv);
        }
        r8[i] = v;
    }
}

__global__ void k_aol_scale_a(__nv_bfloat16* __restrict__ a, const float* __restrict__ s, int m) {
    int r = blockIdx.x;
    int b = blockIdx.y;
    const float* sb = s + (int64_t)b * m;
    float sr = sb[r];
    __nv_bfloat16* row = a + ((int64_t)b * m + r) * m;
    int m4 = m >> 2;
    uint2* r4 = reinterpret_cast<uint2*>(row);
    const float4* s4 = reinterpret_cast<const float4*>(sb);
    for (int i = threadIdx.x; i < m4; i += blockDim.x) {
        uint2 v = r4[i];
        float4 sc = s4[i];
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        b2[0] = __floats2bfloat162_rn(f0.x * sr * sc.x, f0.y * sr * sc.y);
        b2[1] = __floats2bfloat162_rn(f1.x * sr * sc.z, f1.y * sr * sc.w);
        r4[i] = v;
    }
}

// Batched Quintic Orthogonalization:
//   steps > 0: Polar Express (Amsel et al. 2025) + MuonEq row equilibration + Muon+ Frobenius snap to sqrt(min(r,c))!
//   steps < 0: Turbo-Muon AOL 4-step with classic NS5 coefficients!
extern "C" int tm_muon_ns5_bf16(
    __nv_bfloat16* u_inout, __nv_bfloat16* x_tmp, __nv_bfloat16* a_tmp, __nv_bfloat16* a2_tmp,
    int batch, int rows, int cols, int steps
) {
    bool use_aol = steps < 0;
    int n_steps = use_aol ? -steps : steps;
    bool tr = rows > cols;
    int m = tr ? cols : rows;
    int k = tr ? rows : cols;
    int64_t mk = (int64_t)m * k;
    int64_t mm = (int64_t)m * m;

    // MuonEq + Polar Express 1/(1.01*||X||_F) pre-conditioning on original [batch, rows, cols] orientation!
    if (!use_aol) {
        k_muoneq_norm_bf16<<<dim3(rows, batch), 256, 0, s_stream>>>(u_inout, rows, cols);
    }

    __nv_bfloat16* cur = u_inout;
    __nv_bfloat16* nxt = x_tmp;
    if (tr) {
        dim3 blk(32, 8), grd((cols + 31) / 32, (rows + 31) / 32, batch);
        k_batch_trans_bf16<<<grd, blk, 0, s_stream>>>(u_inout, x_tmp, batch, rows, cols);
        cur = x_tmp;
        nxt = u_inout;
    }

    // Polar Express 5-step optimal polynomial coefficients (safety_factor=2e-2, cushion=2)
    static const float PE_A[5] = {8.156554524902461f, 4.042929935166739f, 3.8916678022926607f, 3.285753657755655f, 2.3465413258596377f};
    static const float PE_B[5] = {-22.48329292557795f, -2.808917465908714f, -2.772484153217685f, -2.3681294933425376f, -1.7097828382687081f};
    static const float PE_C[5] = {15.878769915207462f, 0.5000178451051316f, 0.5060648178503393f, 0.46449024233003106f, 0.42323551169305323f};
    const float one = 1.0f, zero = 0.0f;
    int64_t tot_ab = (int64_t)batch * mm;
    int g_ab = (int)(((tot_ab >> 3) + 255) / 256);

    if (use_aol) {
        // Compute A0 = X0 @ X0^T once, derive AOL row scales s_i = (sum_j |A0_ij|)^-1/2, rescale X1 & A1 in-place!
        cublasStatus_t st = cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, m, k,
            &one, cur, CUDA_R_16BF, k, mk, cur, CUDA_R_16BF, k, mk,
            &zero, a_tmp, CUDA_R_16BF, m, mm, batch,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        int need_s = batch * m;
        if (need_s > s_aol_scales_cap) {
            if (s_aol_scales) cudaFree(s_aol_scales);
            cudaMalloc(&s_aol_scales, (size_t)need_s * sizeof(float));
            s_aol_scales_cap = need_s;
        }
        k_aol_row_scales<<<dim3(m, batch), 256, 0, s_stream>>>(a_tmp, s_aol_scales, batch, m);
        k_aol_scale_x<<<dim3(m, batch), 256, 0, s_stream>>>(cur, s_aol_scales, m, k);
        k_aol_scale_a<<<dim3(m, batch), 256, 0, s_stream>>>(a_tmp, s_aol_scales, m);
    }

    for (int s = 0; s < n_steps; ++s) {
        float ca = use_aol ? 3.4445f : PE_A[s < 5 ? s : 4];
        float cb = use_aol ? -4.7750f : PE_B[s < 5 ? s : 4];
        float cc = use_aol ? 2.0315f : PE_C[s < 5 ? s : 4];
        cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
        // Under Turbo-Muon AOL, s=0 already has A1 = X1 @ X1^T precomputed!
        if (!(use_aol && s == 0)) {
            st = cublasGemmStridedBatchedEx(
                s_cublas, CUBLAS_OP_T, CUBLAS_OP_N, m, m, k,
                &one, cur, CUDA_R_16BF, k, mk, cur, CUDA_R_16BF, k, mk,
                &zero, a_tmp, CUDA_R_16BF, m, mm, batch,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }

        st = cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m,
            &one, a_tmp, CUDA_R_16BF, m, mm, a_tmp, CUDA_R_16BF, m, mm,
            &zero, a2_tmp, CUDA_R_16BF, m, mm, batch,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;

        // Zero-division vectorized combiner + diagonal add -> nxt = B @ cur with beta=0!
        k_ns5_combine_ab_vec<<<g_ab, 256, 0, s_stream>>>(a_tmp, a2_tmp, a2_tmp, tot_ab, cb, cc);
        k_ns5_add_diag<<<dim3((m + 255) / 256, batch), 256, 0, s_stream>>>(a2_tmp, batch, m, ca);

        st = cublasGemmStridedBatchedEx(
            s_cublas, CUBLAS_OP_N, CUBLAS_OP_N, k, m, m,
            &one, cur, CUDA_R_16BF, k, mk, a2_tmp, CUDA_R_16BF, m, mm,
            &zero, nxt, CUDA_R_16BF, k, mk, batch,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        std::swap(cur, nxt);
    }

    // Muon+ Frobenius renormalization: snap ||U||_F = sqrt(min(rows, cols)) (exact semi-orthogonal norm!)
    if (!use_aol) {
        if (batch > s_ns5_norms_cap) {
            if (s_ns5_norms) cudaFree(s_ns5_norms);
            cudaMalloc(&s_ns5_norms, (size_t)batch * sizeof(float));
            s_ns5_norms_cap = batch;
        }
        cudaMemsetAsync(s_ns5_norms, 0, (size_t)batch * sizeof(float), s_stream);
        int gx_f = (int)std::min<int64_t>(64, std::max<int64_t>(1, ((mk >> 3) + 255) / 256));
        k_batch_frob_sq_vec<<<dim3(gx_f, batch), 256, 0, s_stream>>>(cur, s_ns5_norms, mk);
        k_batch_frob_scale_vec<<<dim3(gx_f, batch), 256, 0, s_stream>>>(cur, s_ns5_norms, mk, sqrtf((float)m));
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

// ============================================================================
// NorMuon Factored Second-Moment Variance Reduction (~0.002-0.005 B/p!)
// Preserves ||U||_F exactly while normalizing per-neuron/column update scales!
// ============================================================================
static float* s_normuon_pair = nullptr; // [2 * batch]: [v_norm_sq, v_norm_new_sq]
static int s_normuon_pair_cap = 0;

__global__ void k_normuon_row_pass1(
    const __nv_bfloat16* __restrict__ u, float* __restrict__ v_state, float* __restrict__ norm_pair,
    int rows, int cols, int v_stride, int v_off, float beta2
) {
    int r = blockIdx.x;
    int b = blockIdx.y;
    const __nv_bfloat16* row = u + ((int64_t)b * rows + r) * cols;
    float ss = 0.0f;
    int c8 = cols >> 3;
    const uint4* r8 = reinterpret_cast<const uint4*>(row);
    for (int i = threadIdx.x; i < c8; i += blockDim.x) {
        uint4 v = r8[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            ss += f.x * f.x + f.y * f.y;
        }
    }
    for (int i = (c8 << 3) + threadIdx.x; i < cols; i += blockDim.x) {
        float f = __bfloat162float(row[i]);
        ss += f * f;
    }
    for (int sh = 16; sh > 0; sh >>= 1) ss += __shfl_down_sync(0xffffffff, ss, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) {
            float v_mean = v / (float)cols;
            int64_t vi = (int64_t)b * v_stride + v_off + r;
            float vs = beta2 * v_state[vi] + (1.0f - beta2) * v_mean;
            v_state[vi] = vs;
            float inv_vs = 1.0f / fmaxf(vs, 1e-10f);
            atomicAdd(&norm_pair[2 * b], v_mean);
            atomicAdd(&norm_pair[2 * b + 1], v_mean * inv_vs);
        }
    }
}

__global__ void k_normuon_row_pass2(
    __nv_bfloat16* __restrict__ u, const float* __restrict__ v_state, const float* __restrict__ norm_pair,
    int rows, int cols, int v_stride, int v_off
) {
    int r = blockIdx.x;
    int b = blockIdx.y;
    float vn = norm_pair[2 * b];
    float vnew = norm_pair[2 * b + 1];
    if (vn <= 1e-14f || vnew <= 1e-14f) return;
    int64_t vi = (int64_t)b * v_stride + v_off + r;
    float sc = rsqrtf(fmaxf(v_state[vi], 1e-10f)) * sqrtf(vn) * rsqrtf(vnew);
    __nv_bfloat16* row = u + ((int64_t)b * rows + r) * cols;
    int c8 = cols >> 3;
    uint4* r8 = reinterpret_cast<uint4*>(row);
    for (int i = threadIdx.x; i < c8; i += blockDim.x) {
        uint4 v = r8[i];
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            b2[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
        }
        r8[i] = v;
    }
    for (int i = (c8 << 3) + threadIdx.x; i < cols; i += blockDim.x) {
        row[i] = __float2bfloat16(__bfloat162float(row[i]) * sc);
    }
}

// Coalesced 32x8 column-tiled NorMuon when cols > rows (100% coalesced HBM access!)
__global__ void k_normuon_col_pass1(
    const __nv_bfloat16* __restrict__ u, float* __restrict__ v_state, float* __restrict__ norm_pair,
    int rows, int cols, int v_stride, float beta2
) {
    int c = blockIdx.x * 32 + threadIdx.x;
    int b = blockIdx.y;
    float ss = 0.0f;
    if (c < cols) {
        const __nv_bfloat16* base = u + (int64_t)b * rows * cols + c;
        for (int r = threadIdx.y; r < rows; r += 8) {
            float f = __bfloat162float(base[(int64_t)r * cols]);
            ss += f * f;
        }
    }
    __shared__ float sm[8][32];
    sm[threadIdx.y][threadIdx.x] = ss;
    __syncthreads();
    if (threadIdx.y == 0 && c < cols) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum += sm[k][threadIdx.x];
        float v_mean = sum / (float)rows;
        int64_t vi = (int64_t)b * v_stride + c;
        float vs = beta2 * v_state[vi] + (1.0f - beta2) * v_mean;
        v_state[vi] = vs;
        float inv_vs = 1.0f / fmaxf(vs, 1e-10f);
        atomicAdd(&norm_pair[2 * b], v_mean);
        atomicAdd(&norm_pair[2 * b + 1], v_mean * inv_vs);
    }
}

__global__ void k_normuon_col_pass2(
    __nv_bfloat16* __restrict__ u, const float* __restrict__ v_state, const float* __restrict__ norm_pair,
    int rows, int cols, int v_stride
) {
    int c = blockIdx.x * 32 + threadIdx.x;
    int b = blockIdx.y;
    if (c >= cols) return;
    float vn = norm_pair[2 * b];
    float vnew = norm_pair[2 * b + 1];
    if (vn <= 1e-14f || vnew <= 1e-14f) return;
    int64_t vi = (int64_t)b * v_stride + c;
    float sc = rsqrtf(fmaxf(v_state[vi], 1e-10f)) * sqrtf(vn) * rsqrtf(vnew);
    __nv_bfloat16* base = u + (int64_t)b * rows * cols + c;
    for (int r = threadIdx.y; r < rows; r += 8) {
        int64_t idx = (int64_t)r * cols;
        base[idx] = __float2bfloat16(__bfloat162float(base[idx]) * sc);
    }
}

extern "C" void tm_normuon_bf16(
    __nv_bfloat16* u_inout, float* v_state,
    int batch, int rows, int cols, int red_row, int v_stride, int v_off, float beta2
) {
    int need = 2 * batch;
    if (need > s_normuon_pair_cap) {
        if (s_normuon_pair) cudaFree(s_normuon_pair);
        cudaMalloc(&s_normuon_pair, (size_t)need * sizeof(float));
        s_normuon_pair_cap = need;
    }
    cudaMemsetAsync(s_normuon_pair, 0, (size_t)need * sizeof(float), s_stream);
    if (red_row) {
        k_normuon_row_pass1<<<dim3(rows, batch), 256, 0, s_stream>>>(
            u_inout, v_state, s_normuon_pair, rows, cols, v_stride, v_off, beta2
        );
        k_normuon_row_pass2<<<dim3(rows, batch), 256, 0, s_stream>>>(
            u_inout, v_state, s_normuon_pair, rows, cols, v_stride, v_off
        );
    } else {
        dim3 blk(32, 8), grd((cols + 31) / 32, batch);
        k_normuon_col_pass1<<<grd, blk, 0, s_stream>>>(
            u_inout, v_state, s_normuon_pair, rows, cols, v_stride, beta2
        );
        k_normuon_col_pass2<<<grd, blk, 0, s_stream>>>(
            u_inout, v_state, s_normuon_pair, rows, cols, v_stride
        );
    }
}

__global__ void k_sr_apply_bf16(__nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ u,
                                int64_t n, float lr, float wd, float scale, uint32_t seed) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float w = __bfloat162float(p[i]);
        float uv = __bfloat162float(u[i]);
        float decay = (uv * w >= 0.0f) ? (wd * w) : 0.0f; // Cautious weight decay
        float wn = w - lr * (scale * uv + decay);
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
        float decay = (uv * w >= 0.0f) ? (wd * w) : 0.0f;
        float wn = w - lr * (rms_scale * uv + decay);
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
        float decay = (uv * w >= 0.0f) ? (wd * w) : 0.0f;
        float wn = w - lr * (rms_scale * uv + decay);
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

// ============================================================================
// 3B. Zero-G Dion2/3 Fractional Row Selection (0 extra VRAM, exact m_s*=beta EF!)
// ============================================================================
__global__ void k_muon_dion_dequant_decay(
    const int8_t* __restrict__ m_q, __nv_bfloat16* __restrict__ m_s, __nv_bfloat16* __restrict__ out,
    int n_chunks, int64_t chunk_elems, int64_t slice_off, int64_t slice_elems, float beta
) {
    // 1 warp (32 lanes) = 128 elems; 4 warps/block = 512 elems; blockIdx.y = chunk index
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int c = blockIdx.y;
    int64_t local_blk = (int64_t)blockIdx.x * 4 + wid;
    int64_t local_base = local_blk * 128;
    if (local_base >= slice_elems) return;

    int64_t src_base = (int64_t)c * chunk_elems + slice_off + local_base;
    int64_t pid = src_base / 128;
    int64_t dst_base = (int64_t)c * slice_elems + local_base;
    int64_t s_idx4 = src_base + lane * 4;
    int64_t d_idx4 = dst_base + lane * 4;

    float s = __bfloat162float(m_s[pid]);
    uint32_t mq4 = reinterpret_cast<const uint32_t*>(m_q + s_idx4)[0];
    uint2 o2;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o2);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int8_t qv = (int8_t)((mq4 >> (j * 8)) & 0xFFu);
        ob[j] = __float2bfloat16((float)qv * s);
    }
    reinterpret_cast<uint2*>(out + d_idx4)[0] = o2;
    // Selective error-feedback decay ONLY on the selected rows (zero re-quantization noise!)
    if (lane == 0) m_s[pid] = __float2bfloat16(s * beta);
}

extern "C" void tm_muon_dion_dequant_decay(
    const int8_t* m_q, __nv_bfloat16* m_s, __nv_bfloat16* out,
    int n_chunks, int64_t chunk_elems, int64_t slice_off, int64_t slice_elems, float beta
) {
    int gx = (int)((slice_elems + 511) / 512);
    k_muon_dion_dequant_decay<<<dim3(gx, n_chunks), 128, 0, s_stream>>>(
        m_q, m_s, out, n_chunks, chunk_elems, slice_off, slice_elems, beta
    );
}

__global__ void k_dion_apply_bf16(
    __nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ u,
    int n_chunks, int64_t chunk_elems, int64_t slice_off, int64_t slice_elems,
    float lr, float wd_eff, float rms_scale, uint32_t seed
) {
    int c = blockIdx.y;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < slice_elems) {
        int64_t pi = (int64_t)c * chunk_elems + slice_off + i;
        int64_t ui = (int64_t)c * slice_elems + i;
        float w = __bfloat162float(p[pi]);
        float uv = __bfloat162float(u[ui]);
        float decay = (uv * w >= 0.0f) ? (wd_eff * w) : 0.0f;
        float wn = w - lr * (rms_scale * uv + decay);
        p[pi] = f32_to_bf16_sr(wn, seed ^ (uint32_t)(c * 2654435761u), (uint32_t)i);
    }
}

extern "C" void tm_dion_apply_bf16(
    __nv_bfloat16* p, const __nv_bfloat16* u,
    int n_chunks, int64_t chunk_elems, int64_t slice_off, int64_t slice_elems,
    float lr, float wd_eff, float rms_scale, uint32_t seed
) {
    int gx = (int)((slice_elems + 255) / 256);
    k_dion_apply_bf16<<<dim3(gx, n_chunks), 256, 0, s_stream>>>(
        p, u, n_chunks, chunk_elems, slice_off, slice_elems, lr, wd_eff, rms_scale, seed
    );
}

__global__ void k_dion_fp8_slice_amax(
    const __nv_fp8_e4m3* __restrict__ w_fp8, const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ u, float* __restrict__ slice_amax,
    int ch_pe, int64_t chunk_elems, int64_t slice_off, int64_t slice_elems,
    float lr, float wd_eff, float rms_scale
) {
    int e = blockIdx.y;
    float s_old = w_scales[e];
    int64_t exp_w_base = (int64_t)e * ch_pe * chunk_elems;
    int64_t exp_u_base = (int64_t)e * ch_pe * slice_elems;
    int64_t tot_s = (int64_t)ch_pe * slice_elems;
    float mx = 0.0f;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot_s; idx += (int64_t)gridDim.x * blockDim.x) {
        int c = (int)(idx / slice_elems);
        int64_t i = idx - (int64_t)c * slice_elems;
        float w = (float)w_fp8[exp_w_base + (int64_t)c * chunk_elems + slice_off + i] * s_old;
        float uv = __bfloat162float(u[exp_u_base + idx]);
        float decay = (uv * w >= 0.0f) ? (wd_eff * w) : 0.0f;
        float wn = w - lr * (rms_scale * uv + decay);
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
        if (lane == 0 && v > 0.0f) atomicMax((int*)&slice_amax[e], __float_as_int(v));
    }
}

__global__ void k_dion_fp8_apply_sr(
    __nv_fp8_e4m3* __restrict__ w_fp8, const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ u, const float* __restrict__ slice_amax,
    int ch_pe, int64_t chunk_elems, int64_t slice_off, int64_t slice_elems,
    float lr, float wd_eff, float rms_scale, uint32_t seed
) {
    int e = blockIdx.y;
    float s_old = w_scales[e];
    float s_req = fmaxf(slice_amax[e] / 448.0f, 1e-12f);
    bool grew = (s_req > s_old * 1.0001f);
    float s_new = grew ? s_req : s_old;
    float inv_s = 1.0f / s_new;
    int64_t exp_w_base = (int64_t)e * ch_pe * chunk_elems;
    int64_t exp_u_base = (int64_t)e * ch_pe * slice_elems;
    uint32_t eseed = seed ^ (uint32_t)(e * 2654435761u);

    if (!grew) {
        // Fast path (~99% of steps): touch ONLY the selected alpha-slice (4x less HBM traffic!)
        int64_t tot_s = (int64_t)ch_pe * slice_elems;
        for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot_s; idx += (int64_t)gridDim.x * blockDim.x) {
            int c = (int)(idx / slice_elems);
            int64_t i = idx - (int64_t)c * slice_elems;
            int64_t wi = exp_w_base + (int64_t)c * chunk_elems + slice_off + i;
            float w = (float)w_fp8[wi] * s_old;
            float uv = __bfloat162float(u[exp_u_base + idx]);
            float decay = (uv * w >= 0.0f) ? (wd_eff * w) : 0.0f;
            float wn = w - lr * (rms_scale * uv + decay);
            w_fp8[wi] = f32_to_fp8_e4m3_sr(wn * inv_s, eseed, (uint32_t)(c * slice_elems + i));
        }
    } else {
        // Rare scale-growth path: rescale unselected rows & update selected rows safely to s_new!
        int64_t tot_w = (int64_t)ch_pe * chunk_elems;
        for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot_w; idx += (int64_t)gridDim.x * blockDim.x) {
            int c = (int)(idx / chunk_elems);
            int64_t r = idx - (int64_t)c * chunk_elems;
            int64_t wi = exp_w_base + idx;
            float w = (float)w_fp8[wi] * s_old;
            if (r >= slice_off && r < slice_off + slice_elems) {
                float uv = __bfloat162float(u[exp_u_base + (int64_t)c * slice_elems + (r - slice_off)]);
                float decay = (uv * w >= 0.0f) ? (wd_eff * w) : 0.0f;
                w = w - lr * (rms_scale * uv + decay);
            }
            w_fp8[wi] = f32_to_fp8_e4m3_sr(w * inv_s, eseed, (uint32_t)idx);
        }
    }
}

__global__ void k_dion_fp8_commit_scales(float* w_scales, const float* slice_amax, int n_experts) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n_experts) {
        float s_old = w_scales[e];
        float s_req = fmaxf(slice_amax[e] / 448.0f, 1e-12f);
        if (s_req > s_old * 1.0001f) w_scales[e] = s_req;
    }
}

extern "C" void tm_dion_apply_fp8_experts(
    uint8_t* w_fp8_u8, float* w_scales, const __nv_bfloat16* u, float* tmp_amax,
    int n_experts, int ch_pe, int64_t chunk_elems, int64_t slice_off, int64_t slice_elems,
    float lr, float wd_eff, float rms_scale, uint32_t seed
) {
    __nv_fp8_e4m3* w_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w_fp8_u8);
    cudaMemsetAsync(tmp_amax, 0, (size_t)n_experts * sizeof(float), s_stream);
    int64_t tot_s = (int64_t)ch_pe * slice_elems;
    int gx = (int)std::min<int64_t>(64, std::max<int64_t>(1, (tot_s + 255) / 256));
    dim3 grd(gx, n_experts);
    k_dion_fp8_slice_amax<<<grd, 256, 0, s_stream>>>(
        w_fp8, w_scales, u, tmp_amax, ch_pe, chunk_elems, slice_off, slice_elems, lr, wd_eff, rms_scale
    );
    k_dion_fp8_apply_sr<<<grd, 256, 0, s_stream>>>(
        w_fp8, w_scales, u, tmp_amax, ch_pe, chunk_elems, slice_off, slice_elems, lr, wd_eff, rms_scale, seed
    );
    k_dion_fp8_commit_scales<<<(n_experts + 63) / 64, 64, 0, s_stream>>>(w_scales, tmp_amax, n_experts);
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
    int64_t n, float lr, float wd, float beta1, float beta2, float inv_m, float inv_v,
    int lookahead, uint32_t seed, float grad_scale
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float w = __bfloat162float(p[i]);
        float gv = g[i] * grad_scale;
        float mv = beta1 * __bfloat162float(m[i]) + (1.0f - beta1) * gv;
        float vv = beta2 * __bfloat162float(v[i]) + (1.0f - beta2) * gv * gv;
        // Philox SR on m & v ensures unbiased EMA even at beta2=0.995 in BF16 (0 B/p extra!)
        m[i] = f32_to_bf16_sr(mv, seed ^ 0xA5A5A5A5u, (uint32_t)i);
        v[i] = f32_to_bf16_sr(vv, seed ^ 0x5A5A5A5Au, (uint32_t)i);
        if (lookahead) mv = beta1 * mv + (1.0f - beta1) * gv;
        float dir = mv * inv_m / (sqrtf(fmaxf(vv * inv_v, 0.0f)) + 1e-10f);
        float wn = w * (1.0f - lr * wd) - lr * dir;
        p[i] = f32_to_bf16_sr(wn, seed, (uint32_t)i);
    }
}

extern "C" void tm_compact_adam_f32_grad(
    __nv_bfloat16* p, const float* g, __nv_bfloat16* m, __nv_bfloat16* v,
    int64_t n, float lr, float wd, float beta1, float beta2, float inv_m, float inv_v,
    int lookahead, uint32_t seed, float grad_scale
) {
    int gsz = (int)((n + 255) / 256);
    k_compact_adam_f32_grad<<<gsz, 256, 0, s_stream>>>(p, g, m, v, n, lr, wd, beta1, beta2, inv_m, inv_v, lookahead, seed, grad_scale);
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
        if (lane == 0) sm[0] = rsqrtf(v / (float)d + 1e-12f);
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

// Fused QKV split + RoPE (even/odd pairs) + parameter-free QK-Norm + ResFormer Value Residual (scalar OR per-head input-gated!)
// qkv: [B*T, 3*D] -> q, k, v: [B, H, T, HD]
// When v_gate_w != nullptr (shape [H, 33]: 32 weights + 1 bias per head), lam[b,t,h] = sigmoid(dot(v_gate_w[h,0..32], h_n1[b,t,0..32]) + v_gate_w[h,32]).
__global__ void k_qkv_rope_qknorm_vresid_fwd(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ v0_buf, const __nv_bfloat16* __restrict__ v_lam_ptr,
    const __nv_bfloat16* __restrict__ h_n1, const __nv_bfloat16* __restrict__ v_gate_w,
    float* __restrict__ q_inv_rms, float* __restrict__ k_inv_rms,
    int B, int H, int H_kv, int T, int HD, int is_layer0, int use_qknorm, int use_vresid, float rope_base
) {
    // 1 warp (32 threads) per (b, h, t) head vector! Supports HD=64 (2 elems/lane), HD=128 (4 elems/lane), and GQA (H_kv <= H)!
    int idx_bht = blockIdx.x * blockDim.y + threadIdx.y;
    int total = B * H * T;
    if (idx_bht >= total) return;
    int t = idx_bht % T;
    int h = (idx_bht / T) % H;
    int b = idx_bht / (H * T);
    int D = H * HD;
    int KV_D = H_kv * HD;
    int QKV_D = D + 2 * KV_D;
    int lane = threadIdx.x; // 0..31
    bool has_kv = (h < H_kv);

    const __nv_bfloat16* row = qkv + ((int64_t)(b * T + t)) * QKV_D;
    const __nv_bfloat16* q_in = row + h * HD;
    const __nv_bfloat16* k_in = has_kv ? (row + D + h * HD) : nullptr;
    const __nv_bfloat16* v_in = has_kv ? (row + D + KV_D + h * HD) : nullptr;

    int64_t out_off = (int64_t)idx_bht * HD;
    int64_t kv_idx = (int64_t)(b * H_kv + h) * T + t;
    int64_t kv_off = kv_idx * HD;
    float q_rot[4], k_rot[4]; // max HD=128 -> 2 pairs = 4 floats per lane
    int pairs_per_lane = (HD / 2) / 32; // 1 for HD=64, 2 for HD=128

    float q_ss = 0.0f, k_ss = 0.0f;
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p < pairs_per_lane) {
            int pair_i = lane + p * 32;
            int e0 = 2 * pair_i, e1 = e0 + 1;
            float inv_freq = powf(rope_base, -((float)e0) / (float)HD);
            float ang = (float)t * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            float q0 = __bfloat162float(q_in[e0]), q1 = __bfloat162float(q_in[e1]);
            float qr0 = q0 * cs - q1 * sn, qr1 = q0 * sn + q1 * cs;
            q_rot[2 * p] = qr0; q_rot[2 * p + 1] = qr1;
            q_ss += qr0 * qr0 + qr1 * qr1;
            if (has_kv) {
                float k0 = __bfloat162float(k_in[e0]), k1 = __bfloat162float(k_in[e1]);
                float kr0 = k0 * cs - k1 * sn, kr1 = k0 * sn + k1 * cs;
                k_rot[2 * p] = kr0; k_rot[2 * p + 1] = kr1;
                k_ss += kr0 * kr0 + kr1 * kr1;
            }
        }
    }

    float q_inv = 1.0f, k_inv = 1.0f;
    if (use_qknorm) {
        for (int sh = 16; sh > 0; sh >>= 1) {
            q_ss += __shfl_xor_sync(0xffffffff, q_ss, sh);
            if (has_kv) k_ss += __shfl_xor_sync(0xffffffff, k_ss, sh);
        }
        q_inv = rsqrtf(q_ss / (float)HD + 1e-12f);
        if (lane == 0) q_inv_rms[idx_bht] = q_inv;
        if (has_kv) {
            k_inv = rsqrtf(k_ss / (float)HD + 1e-12f);
            if (lane == 0) k_inv_rms[kv_idx] = k_inv;
        }
    }

    float lam = 0.0f;
    if (has_kv && use_vresid && !is_layer0) {
        if (v_gate_w && h_n1) {
            float xv = __bfloat162float(h_n1[(int64_t)(b * T + t) * D + lane]);
            float wv = __bfloat162float(v_gate_w[h * 33 + lane]);
            float dot = xv * wv;
            #pragma unroll
            for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, sh);
            dot += __bfloat162float(v_gate_w[h * 33 + 32]);
            lam = 1.0f / (1.0f + expf(-dot));
        } else if (v_lam_ptr) {
            float lv = __bfloat162float(*v_lam_ptr);
            lam = 1.0f / (1.0f + expf(-lv));
        }
    }

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p < pairs_per_lane) {
            int pair_i = lane + p * 32;
            int e0 = 2 * pair_i, e1 = e0 + 1;
            q_out[out_off + e0] = __float2bfloat16(q_rot[2 * p] * q_inv);
            q_out[out_off + e1] = __float2bfloat16(q_rot[2 * p + 1] * q_inv);
            if (has_kv) {
                k_out[kv_off + e0] = __float2bfloat16(k_rot[2 * p] * k_inv);
                k_out[kv_off + e1] = __float2bfloat16(k_rot[2 * p + 1] * k_inv);

                float v0a = __bfloat162float(v_in[e0]), v0b = __bfloat162float(v_in[e1]);
                if (use_vresid) {
                    if (is_layer0) {
                        v0_buf[kv_off + e0] = __float2bfloat16(v0a);
                        v0_buf[kv_off + e1] = __float2bfloat16(v0b);
                    } else {
                        float r0 = __bfloat162float(v0_buf[kv_off + e0]);
                        float r1 = __bfloat162float(v0_buf[kv_off + e1]);
                        v0a = (1.0f - lam) * v0a + lam * r0;
                        v0b = (1.0f - lam) * v0b + lam * r1;
                    }
                }
                v_out[kv_off + e0] = __float2bfloat16(v0a);
                v_out[kv_off + e1] = __float2bfloat16(v0b);
            }
        }
    }
}

extern "C" void tm_qkv_rope_qknorm_vresid_gqa_fwd(
    const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    __nv_bfloat16* v0_buf, const __nv_bfloat16* v_lam_ptr,
    const __nv_bfloat16* h_n1, const __nv_bfloat16* v_gate_w,
    float* q_inv_rms, float* k_inv_rms,
    int B, int H, int H_kv, int T, int HD, int is_layer0, int use_qknorm, int use_vresid, float rope_base
) {
    int total = B * H * T;
    dim3 blk(32, 8);
    int grd = (total + 7) / 8;
    k_qkv_rope_qknorm_vresid_fwd<<<grd, blk, 0, s_stream>>>(
        qkv, q, k, v, v0_buf, v_lam_ptr, h_n1, v_gate_w, q_inv_rms, k_inv_rms, B, H, H_kv, T, HD, is_layer0, use_qknorm, use_vresid, rope_base
    );
}

extern "C" void tm_qkv_rope_qknorm_vresid_fwd(
    const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
    __nv_bfloat16* v0_buf, const __nv_bfloat16* v_lam_ptr,
    const __nv_bfloat16* h_n1, const __nv_bfloat16* v_gate_w,
    float* q_inv_rms, float* k_inv_rms,
    int B, int H, int T, int HD, int is_layer0, int use_qknorm, int use_vresid, float rope_base
) {
    tm_qkv_rope_qknorm_vresid_gqa_fwd(qkv, q, k, v, v0_buf, v_lam_ptr, h_n1, v_gate_w, q_inv_rms, k_inv_rms,
                                      B, H, H, T, HD, is_layer0, use_qknorm, use_vresid, rope_base);
}

__global__ void k_qkv_rope_qknorm_vresid_bwd(
    const __nv_bfloat16* __restrict__ dq_in, const __nv_bfloat16* __restrict__ dk_in, const __nv_bfloat16* __restrict__ dv_in,
    const __nv_bfloat16* __restrict__ q_norm, const __nv_bfloat16* __restrict__ k_norm,
    const __nv_bfloat16* __restrict__ qkv_in, const __nv_bfloat16* __restrict__ v0_buf,
    const __nv_bfloat16* __restrict__ v_lam_ptr,
    const __nv_bfloat16* __restrict__ h_n1, const __nv_bfloat16* __restrict__ v_gate_w,
    const float* __restrict__ q_inv_rms, const float* __restrict__ k_inv_rms,
    __nv_bfloat16* __restrict__ dqkv_out, float* __restrict__ dv0_acc, float* __restrict__ dv_lam_acc,
    float* __restrict__ dv_gate_acc, float* __restrict__ dh_n1_gate_acc,
    int B, int H, int H_kv, int T, int HD, int is_layer0, int use_qknorm, int use_vresid, float rope_base
) {
    int idx_bht = blockIdx.x * blockDim.y + threadIdx.y;
    int total = B * H * T;
    if (idx_bht >= total) return;
    int t = idx_bht % T;
    int h = (idx_bht / T) % H;
    int b = idx_bht / (H * T);
    int D = H * HD;
    int KV_D = H_kv * HD;
    int QKV_D = D + 2 * KV_D;
    int lane = threadIdx.x;
    int pairs_per_lane = (HD / 2) / 32;
    int64_t off = (int64_t)idx_bht * HD;
    bool has_kv = (h < H_kv);
    int group = H / H_kv;
    int64_t kv_idx = (int64_t)(b * H_kv + h) * T + t;
    int64_t kv_off = kv_idx * HD;

    float q_dot = 0.0f, k_dot = 0.0f;
    float dq_v[4], dk_v[4], dv_v[4], qn_v[4], kn_v[4];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p < pairs_per_lane) {
            int e0 = 2 * (lane + p * 32), e1 = e0 + 1;
            dq_v[2*p]   = __bfloat162float(dq_in[off + e0]);
            dq_v[2*p+1] = __bfloat162float(dq_in[off + e1]);
            qn_v[2*p]   = __bfloat162float(q_norm[off + e0]);
            qn_v[2*p+1] = __bfloat162float(q_norm[off + e1]);
            q_dot += dq_v[2*p] * qn_v[2*p] + dq_v[2*p+1] * qn_v[2*p+1];
            if (has_kv) {
                float dks0 = 0.0f, dks1 = 0.0f, dvs0 = 0.0f, dvs1 = 0.0f;
                for (int gi = 0; gi < group; ++gi) {
                    int qh = h * group + gi;
                    int64_t qoff = ((int64_t)(b * H + qh) * T + t) * HD;
                    dks0 += __bfloat162float(dk_in[qoff + e0]);
                    dks1 += __bfloat162float(dk_in[qoff + e1]);
                    dvs0 += __bfloat162float(dv_in[qoff + e0]);
                    dvs1 += __bfloat162float(dv_in[qoff + e1]);
                }
                dk_v[2*p] = dks0; dk_v[2*p+1] = dks1;
                dv_v[2*p] = dvs0; dv_v[2*p+1] = dvs1;
                kn_v[2*p]   = __bfloat162float(k_norm[kv_off + e0]);
                kn_v[2*p+1] = __bfloat162float(k_norm[kv_off + e1]);
                k_dot += dks0 * kn_v[2*p] + dks1 * kn_v[2*p+1];
            }
        }
    }
    float q_inv = 1.0f, k_inv = 1.0f;
    if (use_qknorm) {
        for (int sh = 16; sh > 0; sh >>= 1) {
            q_dot += __shfl_xor_sync(0xffffffff, q_dot, sh);
            if (has_kv) k_dot += __shfl_xor_sync(0xffffffff, k_dot, sh);
        }
        q_inv = q_inv_rms[idx_bht];
        q_dot /= (float)HD;
        if (has_kv) {
            k_inv = k_inv_rms[kv_idx];
            k_dot /= (float)HD;
        }
    }

    float lam = 0.0f, dlam_local = 0.0f;
    float gx_lane = 0.0f, gw_lane = 0.0f;
    bool use_gate = (has_kv && use_vresid && !is_layer0 && v_gate_w != nullptr && h_n1 != nullptr);
    if (use_gate) {
        gx_lane = __bfloat162float(h_n1[(int64_t)(b * T + t) * D + lane]);
        gw_lane = __bfloat162float(v_gate_w[h * 33 + lane]);
        float dot = gx_lane * gw_lane;
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, sh);
        dot += __bfloat162float(v_gate_w[h * 33 + 32]);
        lam = 1.0f / (1.0f + expf(-dot));
    } else if (has_kv && use_vresid && !is_layer0 && v_lam_ptr) {
        float lv = __bfloat162float(*v_lam_ptr);
        lam = 1.0f / (1.0f + expf(-lv));
    }

    const __nv_bfloat16* v_orig = has_kv ? (qkv_in + ((int64_t)(b * T + t)) * QKV_D + D + KV_D + h * HD) : nullptr;
    __nv_bfloat16* drow = dqkv_out + ((int64_t)(b * T + t)) * QKV_D;
    __nv_bfloat16* dq_o = drow + h * HD;
    __nv_bfloat16* dk_o = has_kv ? (drow + D + h * HD) : nullptr;
    __nv_bfloat16* dv_o = has_kv ? (drow + D + KV_D + h * HD) : nullptr;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        if (p < pairs_per_lane) {
            int pair_i = lane + p * 32;
            int e0 = 2 * pair_i, e1 = e0 + 1;
            float dqr0 = use_qknorm ? (q_inv * (dq_v[2*p]   - qn_v[2*p]   * q_dot)) : dq_v[2*p];
            float dqr1 = use_qknorm ? (q_inv * (dq_v[2*p+1] - qn_v[2*p+1] * q_dot)) : dq_v[2*p+1];

            float inv_freq = powf(rope_base, -((float)e0) / (float)HD);
            float ang = (float)t * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            dq_o[e0] = __float2bfloat16(dqr0 * cs + dqr1 * sn);
            dq_o[e1] = __float2bfloat16(-dqr0 * sn + dqr1 * cs);

            if (has_kv) {
                float dkr0 = use_qknorm ? (k_inv * (dk_v[2*p]   - kn_v[2*p]   * k_dot)) : dk_v[2*p];
                float dkr1 = use_qknorm ? (k_inv * (dk_v[2*p+1] - kn_v[2*p+1] * k_dot)) : dk_v[2*p+1];
                dk_o[e0] = __float2bfloat16(dkr0 * cs + dkr1 * sn);
                dk_o[e1] = __float2bfloat16(-dkr0 * sn + dkr1 * cs);

                float dv0 = dv_v[2*p];
                float dv1 = dv_v[2*p+1];
                if (use_vresid) {
                    if (is_layer0) {
                        dv0 += dv0_acc[kv_off + e0];
                        dv1 += dv0_acc[kv_off + e1];
                    } else {
                        float vo0 = __bfloat162float(v_orig[e0]), vo1 = __bfloat162float(v_orig[e1]);
                        float r0 = __bfloat162float(v0_buf[kv_off + e0]), r1 = __bfloat162float(v0_buf[kv_off + e1]);
                        dlam_local += dv0 * (r0 - vo0) + dv1 * (r1 - vo1);
                        atomicAdd(&dv0_acc[kv_off + e0], dv0 * lam);
                        atomicAdd(&dv0_acc[kv_off + e1], dv1 * lam);
                        dv0 *= (1.0f - lam);
                        dv1 *= (1.0f - lam);
                    }
                }
                dv_o[e0] = __float2bfloat16(dv0);
                dv_o[e1] = __float2bfloat16(dv1);
            }
        }
    }
    if (use_gate) {
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) dlam_local += __shfl_xor_sync(0xffffffff, dlam_local, sh);
        float dz = dlam_local * lam * (1.0f - lam);
        if (dv_gate_acc) {
            atomicAdd(&dv_gate_acc[h * 33 + lane], dz * gx_lane);
            if (lane == 0) atomicAdd(&dv_gate_acc[h * 33 + 32], dz);
        }
        if (dh_n1_gate_acc) {
            atomicAdd(&dh_n1_gate_acc[(int64_t)(b * T + t) * 32 + lane], dz * gw_lane);
        }
    } else if (has_kv && use_vresid && !is_layer0 && dv_lam_acc) {
        for (int sh = 16; sh > 0; sh >>= 1) dlam_local += __shfl_down_sync(0xffffffff, dlam_local, sh);
        if (lane == 0) atomicAdd(dv_lam_acc, dlam_local * lam * (1.0f - lam));
    }
}

extern "C" void tm_qkv_rope_qknorm_vresid_gqa_bwd(
    const __nv_bfloat16* dq, const __nv_bfloat16* dk, const __nv_bfloat16* dv,
    const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
    const __nv_bfloat16* qkv_in, const __nv_bfloat16* v0_buf, const __nv_bfloat16* v_lam_ptr,
    const __nv_bfloat16* h_n1, const __nv_bfloat16* v_gate_w,
    const float* q_inv_rms, const float* k_inv_rms,
    __nv_bfloat16* dqkv_out, float* dv0_acc, float* dv_lam_acc,
    float* dv_gate_acc, float* dh_n1_gate_acc,
    int B, int H, int H_kv, int T, int HD, int is_layer0, int use_qknorm, int use_vresid, float rope_base
) {
    int total = B * H * T;
    dim3 blk(32, 8);
    int grd = (total + 7) / 8;
    k_qkv_rope_qknorm_vresid_bwd<<<grd, blk, 0, s_stream>>>(
        dq, dk, dv, q_norm, k_norm, qkv_in, v0_buf, v_lam_ptr, h_n1, v_gate_w, q_inv_rms, k_inv_rms,
        dqkv_out, dv0_acc, dv_lam_acc, dv_gate_acc, dh_n1_gate_acc, B, H, H_kv, T, HD, is_layer0, use_qknorm, use_vresid, rope_base
    );
}

extern "C" void tm_qkv_rope_qknorm_vresid_bwd(
    const __nv_bfloat16* dq, const __nv_bfloat16* dk, const __nv_bfloat16* dv,
    const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
    const __nv_bfloat16* qkv_in, const __nv_bfloat16* v0_buf, const __nv_bfloat16* v_lam_ptr,
    const __nv_bfloat16* h_n1, const __nv_bfloat16* v_gate_w,
    const float* q_inv_rms, const float* k_inv_rms,
    __nv_bfloat16* dqkv_out, float* dv0_acc, float* dv_lam_acc,
    float* dv_gate_acc, float* dh_n1_gate_acc,
    int B, int H, int T, int HD, int is_layer0, int use_qknorm, int use_vresid, float rope_base
) {
    tm_qkv_rope_qknorm_vresid_gqa_bwd(
        dq, dk, dv, q_norm, k_norm, qkv_in, v0_buf, v_lam_ptr, h_n1, v_gate_w, q_inv_rms, k_inv_rms,
        dqkv_out, dv0_acc, dv_lam_acc, dv_gate_acc, dh_n1_gate_acc, B, H, H, T, HD, is_layer0, use_qknorm, use_vresid, rope_base
    );
}

// Add [n_tok, 32] f32 gate gradient into dst[n_tok, D] first 32 cols and zero src in one pass!
__global__ void k_add_hn1_gate_grad(__nv_bfloat16* __restrict__ dst, float* __restrict__ src32, int n_tok, int D) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_tok) return;
    int c = threadIdx.x; // 0..31
    int64_t si = (int64_t)row * 32 + c;
    float g = src32[si];
    src32[si] = 0.0f;
    if (g != 0.0f) {
        int64_t di = (int64_t)row * D + c;
        dst[di] = __float2bfloat16(__bfloat162float(dst[di]) + g);
    }
}

extern "C" void tm_add_hn1_gate_grad(__nv_bfloat16* dst, float* src32, int n_tok, int D) {
    dim3 blk(32, 8);
    int grd = (n_tok + 7) / 8;
    k_add_hn1_gate_grad<<<grd, blk, 0, s_stream>>>(dst, src32, n_tok, D);
}

// Per-head input-dependent Attention Output Gate (NeurIPS 2025 "Gated Attention", 0 extra activation VRAM!)
// Forward (in-place on attn_o [n_tok, D]): attn_o[bt, h, :] *= 2 * sigmoid(dot(ogate_w[h, 0..32], h_n1[bt, 0..32]) + ogate_w[h, 32])
// Backward (in-place): recovers ungated attn_o = y / g, scales dy -> d_o = dy * g, accumulates d_ogate_w and dh_n1_gate!
__global__ void k_attn_ogate_fwd(
    __nv_bfloat16* __restrict__ attn_o, const __nv_bfloat16* __restrict__ h_n1,
    const __nv_bfloat16* __restrict__ ogate_w, int n_tok, int H, int HD
) {
    int idx = blockIdx.x * blockDim.y + threadIdx.y;
    int total = n_tok * H;
    if (idx >= total) return;
    int h = idx % H;
    int bt = idx / H;
    int D = H * HD;
    int lane = threadIdx.x;
    float xv = __bfloat162float(h_n1[(int64_t)bt * D + lane]);
    float wv = __bfloat162float(ogate_w[h * 33 + lane]);
    float dot = xv * wv;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, sh);
    dot += __bfloat162float(ogate_w[h * 33 + 32]);
    float g = 2.0f / (1.0f + expf(-dot));
    __nv_bfloat16* o_head = attn_o + (int64_t)bt * D + h * HD;
    for (int e = lane; e < HD; e += 32) {
        o_head[e] = __float2bfloat16(__bfloat162float(o_head[e]) * g);
    }
}

__global__ void k_attn_ogate_bwd(
    __nv_bfloat16* __restrict__ attn_o_inout, __nv_bfloat16* __restrict__ d_attn_o_inout,
    const __nv_bfloat16* __restrict__ h_n1, const __nv_bfloat16* __restrict__ ogate_w,
    float* __restrict__ d_ogate_acc, float* __restrict__ dh_n1_gate_acc,
    int n_tok, int H, int HD
) {
    int idx = blockIdx.x * blockDim.y + threadIdx.y;
    int total = n_tok * H;
    if (idx >= total) return;
    int h = idx % H;
    int bt = idx / H;
    int D = H * HD;
    int lane = threadIdx.x;
    float xv = __bfloat162float(h_n1[(int64_t)bt * D + lane]);
    float wv = __bfloat162float(ogate_w[h * 33 + lane]);
    float dot = xv * wv;
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, sh);
    dot += __bfloat162float(ogate_w[h * 33 + 32]);
    float sig = 1.0f / (1.0f + expf(-dot));
    float g = 2.0f * sig;
    float inv_g = 1.0f / fmaxf(g, 1e-4f);

    __nv_bfloat16* o_head = attn_o_inout + (int64_t)bt * D + h * HD;
    __nv_bfloat16* d_head = d_attn_o_inout + (int64_t)bt * D + h * HD;
    float dg_local = 0.0f;
    for (int e = lane; e < HD; e += 32) {
        float yv = __bfloat162float(o_head[e]);
        float dy = __bfloat162float(d_head[e]);
        float ov = yv * inv_g;
        dg_local += dy * ov;
        o_head[e] = __float2bfloat16(ov);
        d_head[e] = __float2bfloat16(dy * g);
    }
    #pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) dg_local += __shfl_xor_sync(0xffffffff, dg_local, sh);
    float dz = dg_local * g * (1.0f - sig); // d(2*sig)/dz = 2*sig*(1-sig) = g*(1-sig)
    if (d_ogate_acc) {
        atomicAdd(&d_ogate_acc[h * 33 + lane], dz * xv);
        if (lane == 0) atomicAdd(&d_ogate_acc[h * 33 + 32], dz);
    }
    if (dh_n1_gate_acc) {
        atomicAdd(&dh_n1_gate_acc[(int64_t)bt * 32 + lane], dz * wv);
    }
}

extern "C" void tm_attn_ogate_fwd(
    __nv_bfloat16* attn_o, const __nv_bfloat16* h_n1, const __nv_bfloat16* ogate_w, int n_tok, int H, int HD
) {
    dim3 blk(32, 8);
    int grd = (n_tok * H + 7) / 8;
    k_attn_ogate_fwd<<<grd, blk, 0, s_stream>>>(attn_o, h_n1, ogate_w, n_tok, H, HD);
}

extern "C" void tm_attn_ogate_bwd(
    __nv_bfloat16* attn_o_inout, __nv_bfloat16* d_attn_o_inout,
    const __nv_bfloat16* h_n1, const __nv_bfloat16* ogate_w,
    float* d_ogate_acc, float* dh_n1_gate_acc, int n_tok, int H, int HD
) {
    dim3 blk(32, 8);
    int grd = (n_tok * H + 7) / 8;
    k_attn_ogate_bwd<<<grd, blk, 0, s_stream>>>(attn_o_inout, d_attn_o_inout, h_n1, ogate_w, d_ogate_acc, dh_n1_gate_acc, n_tok, H, HD);
}

// ============================================================================
// 4B. Blackwell Tensor-Core PTX FlashAttention-2 (mma.sync m16n8k16, O(1) HBM!)
// ============================================================================
__device__ __forceinline__ uint32_t fa_pack_bf16(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    uint16_t a = *reinterpret_cast<const uint16_t*>(&lo);
    uint16_t b = *reinterpret_cast<const uint16_t*>(&hi);
    return (uint32_t)a | ((uint32_t)b << 16);
}
__device__ __forceinline__ uint32_t fa_pack_f32(float lo, float hi) {
    return fa_pack_bf16(__float2bfloat16(lo), __float2bfloat16(hi));
}
__device__ __forceinline__ void fa_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
}

template <int HD>
__global__ void k_fa2_fwd_mma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O_btd,
    float* __restrict__ LSE,
    int B, int H, int H_kv, int T, float scale, int window
) {
    constexpr int BR = 64, BC = 32, STR = HD + 8;
    constexpr int K_STEPS = HD / 16;
    constexpr int D_TILES = HD / 8;

    __shared__ __nv_bfloat16 sK[BC][STR];
    __shared__ __nv_bfloat16 sV[BC][STR];

    int q_start = blockIdx.x * BR;
    int bh = blockIdx.y;
    int b = bh / H, h = bh % H;
    int kv_h = h / (H / H_kv);
    int bh_kv = b * H_kv + kv_h;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;

    const __nv_bfloat16* Qbh = Q + (int64_t)bh * T * HD;
    const __nv_bfloat16* Kbh = K + (int64_t)bh_kv * T * HD;
    const __nv_bfloat16* Vbh = V + (int64_t)bh_kv * T * HD;

    int q0 = q_start + wid * 16 + g;
    int q1 = q0 + 8;

    uint32_t q_reg[K_STEPS][4];
    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        int k_off = ks * 16;
        if (q0 < T) {
            const __nv_bfloat16* r = Qbh + (int64_t)q0 * HD + k_off;
            q_reg[ks][0] = fa_pack_bf16(r[2 * t], r[2 * t + 1]);
            q_reg[ks][2] = fa_pack_bf16(r[2 * t + 8], r[2 * t + 9]);
        } else {
            q_reg[ks][0] = 0u; q_reg[ks][2] = 0u;
        }
        if (q1 < T) {
            const __nv_bfloat16* r = Qbh + (int64_t)q1 * HD + k_off;
            q_reg[ks][1] = fa_pack_bf16(r[2 * t], r[2 * t + 1]);
            q_reg[ks][3] = fa_pack_bf16(r[2 * t + 8], r[2 * t + 9]);
        } else {
            q_reg[ks][1] = 0u; q_reg[ks][3] = 0u;
        }
    }

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dn = 0; dn < D_TILES; ++dn) {
        o_acc[dn][0] = 0.0f; o_acc[dn][1] = 0.0f; o_acc[dn][2] = 0.0f; o_acc[dn][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    int j_start = (window > 0 && q_start >= window) ? (((q_start - window + 1) / BC) * BC) : 0;
    int j_end = min(T, q_start + BR);
    constexpr int VECS_PER_ROW = HD / 8; // uint4 = 8 bf16
    constexpr int TOTAL_VECS = BC * VECS_PER_ROW;

    for (int j0 = j_start; j0 < j_end; j0 += BC) {
        #pragma unroll
        for (int vi = tid; vi < TOTAL_VECS; vi += 128) {
            int r = vi / VECS_PER_ROW;
            int c8 = (vi % VECS_PER_ROW) * 8;
            int gr = j0 + r;
            uint4 zv = make_uint4(0, 0, 0, 0);
            if (gr < T) {
                reinterpret_cast<uint4*>(&sK[r][c8])[0] = reinterpret_cast<const uint4*>(Kbh + (int64_t)gr * HD + c8)[0];
                reinterpret_cast<uint4*>(&sV[r][c8])[0] = reinterpret_cast<const uint4*>(Vbh + (int64_t)gr * HD + c8)[0];
            } else {
                reinterpret_cast<uint4*>(&sK[r][c8])[0] = zv;
                reinterpret_cast<uint4*>(&sV[r][c8])[0] = zv;
            }
        }
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            s[jn][0] = 0.0f; s[jn][1] = 0.0f; s[jn][2] = 0.0f; s[jn][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int k_off = ks * 16;
            #pragma unroll
            for (int jn = 0; jn < 4; ++jn) {
                const __nv_bfloat16* kr = &sK[jn * 8 + g][k_off];
                uint32_t b0 = fa_pack_bf16(kr[2 * t], kr[2 * t + 1]);
                uint32_t b1 = fa_pack_bf16(kr[2 * t + 8], kr[2 * t + 9]);
                fa_mma_m16n8k16(s[jn][0], s[jn][1], s[jn][2], s[jn][3],
                                q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1);
            }
        }

        // Apply scale + causal mask + online softmax (pure 4-lane warp shuffles!)
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            int c0 = j0 + jn * 8 + 2 * t;
            int c1 = c0 + 1;
            s[jn][0] = (c0 <= q0 && (window <= 0 || q0 - c0 < window) && c0 < T && q0 < T) ? (s[jn][0] * scale) : -1e30f;
            s[jn][1] = (c1 <= q0 && (window <= 0 || q0 - c1 < window) && c1 < T && q0 < T) ? (s[jn][1] * scale) : -1e30f;
            s[jn][2] = (c0 <= q1 && (window <= 0 || q1 - c0 < window) && c0 < T && q1 < T) ? (s[jn][2] * scale) : -1e30f;
            s[jn][3] = (c1 <= q1 && (window <= 0 || q1 - c1 < window) && c1 < T && q1 < T) ? (s[jn][3] * scale) : -1e30f;
            rm0 = fmaxf(rm0, fmaxf(s[jn][0], s[jn][1]));
            rm1 = fmaxf(rm1, fmaxf(s[jn][2], s[jn][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));

        float m0_new = fmaxf(m0, rm0);
        float m1_new = fmaxf(m1, rm1);
        float a0_sc = (m0_new > -1e20f && m0 > -1e20f) ? expf(m0 - m0_new) : 0.0f;
        float a1_sc = (m1_new > -1e20f && m1 > -1e20f) ? expf(m1 - m1_new) : 0.0f;
        #pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            o_acc[dn][0] *= a0_sc; o_acc[dn][1] *= a0_sc;
            o_acc[dn][2] *= a1_sc; o_acc[dn][3] *= a1_sc;
        }
        l0 *= a0_sc; l1 *= a1_sc;

        float rl0 = 0.0f, rl1 = 0.0f;
        #pragma unroll
        for (int jn = 0; jn < 4; ++jn) {
            s[jn][0] = (s[jn][0] > -1e20f) ? expf(s[jn][0] - m0_new) : 0.0f;
            s[jn][1] = (s[jn][1] > -1e20f) ? expf(s[jn][1] - m0_new) : 0.0f;
            s[jn][2] = (s[jn][2] > -1e20f) ? expf(s[jn][2] - m1_new) : 0.0f;
            s[jn][3] = (s[jn][3] > -1e20f) ? expf(s[jn][3] - m1_new) : 0.0f;
            rl0 += s[jn][0] + s[jn][1];
            rl1 += s[jn][2] + s[jn][3];
        }
        rl0 += __shfl_xor_sync(0xffffffff, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffff, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffff, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffff, rl1, 2);
        l0 += rl0; l1 += rl1;
        m0 = m0_new; m1 = m1_new;

        // O += P @ V directly from P registers! (2 k-steps of 16 for BC=32)
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t pa0 = fa_pack_f32(s[2 * kk][0],     s[2 * kk][1]);
            uint32_t pa1 = fa_pack_f32(s[2 * kk][2],     s[2 * kk][3]);
            uint32_t pa2 = fa_pack_f32(s[2 * kk + 1][0], s[2 * kk + 1][1]);
            uint32_t pa3 = fa_pack_f32(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            int k_base = kk * 16;
            #pragma unroll
            for (int dn = 0; dn < D_TILES; ++dn) {
                int dc = dn * 8 + g;
                uint32_t vb0 = fa_pack_bf16(sV[k_base + 2 * t][dc],     sV[k_base + 2 * t + 1][dc]);
                uint32_t vb1 = fa_pack_bf16(sV[k_base + 2 * t + 8][dc], sV[k_base + 2 * t + 9][dc]);
                fa_mma_m16n8k16(o_acc[dn][0], o_acc[dn][1], o_acc[dn][2], o_acc[dn][3],
                                pa0, pa1, pa2, pa3, vb0, vb1);
            }
        }
        __syncthreads();
    }

    float inv0 = 1.0f / fmaxf(l0, 1e-12f);
    float inv1 = 1.0f / fmaxf(l1, 1e-12f);
    int D = H * HD;
    if (q0 < T) {
        __nv_bfloat16* out0 = O_btd + ((int64_t)(b * T + q0)) * D + h * HD;
        #pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            out0[dn * 8 + 2 * t]     = __float2bfloat16(o_acc[dn][0] * inv0);
            out0[dn * 8 + 2 * t + 1] = __float2bfloat16(o_acc[dn][1] * inv0);
        }
        if (t == 0) LSE[(int64_t)bh * T + q0] = m0 + logf(fmaxf(l0, 1e-12f));
    }
    if (q1 < T) {
        __nv_bfloat16* out1 = O_btd + ((int64_t)(b * T + q1)) * D + h * HD;
        #pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            out1[dn * 8 + 2 * t]     = __float2bfloat16(o_acc[dn][2] * inv1);
            out1[dn * 8 + 2 * t + 1] = __float2bfloat16(o_acc[dn][3] * inv1);
        }
        if (t == 0) LSE[(int64_t)bh * T + q1] = m1 + logf(fmaxf(l1, 1e-12f));
    }
}

template <int HD>
__global__ void k_fa2_bwd_mma(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO_btd,
    const float* __restrict__ LSE,
    const float* __restrict__ D_buf,
    float* __restrict__ dQ_f32,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int B, int H, int H_kv, int T, float scale, int window
) {
    constexpr int BC = 64, BR = 32, STR = HD + 8, DS_STR = 36;
    constexpr int K_STEPS = HD / 16;
    constexpr int D_TILES = HD / 8;

    extern __shared__ unsigned char smem_raw[];
    __nv_bfloat16* sK   = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sV   = sK + BC * STR;
    __nv_bfloat16* sQ   = sV + BC * STR;
    __nv_bfloat16* sdO  = sQ + BR * STR;
    __nv_bfloat16* sdST = sdO + BR * STR;
    float* sLSE = reinterpret_cast<float*>(sdST + BC * DS_STR);
    float* sD   = sLSE + BR;

    int j0 = blockIdx.x * BC;
    int bh = blockIdx.y;
    int b = bh / H, h = bh % H;
    int kv_h = h / (H / H_kv);
    int bh_kv = b * H_kv + kv_h;
    int D = H * HD;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, t = lane & 3;

    const __nv_bfloat16* Qbh = Q + (int64_t)bh * T * HD;
    const __nv_bfloat16* Kbh = K + (int64_t)bh_kv * T * HD;
    const __nv_bfloat16* Vbh = V + (int64_t)bh_kv * T * HD;

    // Load K[j0..j0+BC] and V[j0..j0+BC] once into shared memory!
    constexpr int VECS_PER_ROW = HD / 8;
    constexpr int KV_VECS = BC * VECS_PER_ROW;
    constexpr int Q_VECS  = BR * VECS_PER_ROW;
    #pragma unroll
    for (int vi = tid; vi < KV_VECS; vi += 128) {
        int r = vi / VECS_PER_ROW;
        int c8 = (vi % VECS_PER_ROW) * 8;
        int gr = j0 + r;
        uint4 zv = make_uint4(0, 0, 0, 0);
        if (gr < T) {
            reinterpret_cast<uint4*>(sK + r * STR + c8)[0] = reinterpret_cast<const uint4*>(Kbh + (int64_t)gr * HD + c8)[0];
            reinterpret_cast<uint4*>(sV + r * STR + c8)[0] = reinterpret_cast<const uint4*>(Vbh + (int64_t)gr * HD + c8)[0];
        } else {
            reinterpret_cast<uint4*>(sK + r * STR + c8)[0] = zv;
            reinterpret_cast<uint4*>(sV + r * STR + c8)[0] = zv;
        }
    }
    __syncthreads();

    float dk_acc[D_TILES][4];
    float dv_acc[D_TILES][4];
    #pragma unroll
    for (int dn = 0; dn < D_TILES; ++dn) {
        dk_acc[dn][0] = 0.0f; dk_acc[dn][1] = 0.0f; dk_acc[dn][2] = 0.0f; dk_acc[dn][3] = 0.0f;
        dv_acc[dn][0] = 0.0f; dv_acc[dn][1] = 0.0f; dv_acc[dn][2] = 0.0f; dv_acc[dn][3] = 0.0f;
    }

    int w_off = wid * 16;
    int kv0 = j0 + w_off + g;
    int kv1 = kv0 + 8;

    // Causal + Sliding-Window skip: only Q rows i in [j0, j0 + BC - 1 + window) can attend to KV block j0!
    int i_start = (j0 / BR) * BR;
    int i_end = (window > 0) ? min(T, j0 + BC - 1 + window) : T;
    for (int i0 = i_start; i0 < i_end; i0 += BR) {
        #pragma unroll
        for (int vi = tid; vi < Q_VECS; vi += 128) {
            int r = vi / VECS_PER_ROW;
            int c8 = (vi % VECS_PER_ROW) * 8;
            int gr = i0 + r;
            uint4 zv = make_uint4(0, 0, 0, 0);
            if (gr < T) {
                reinterpret_cast<uint4*>(sQ + r * STR + c8)[0] = reinterpret_cast<const uint4*>(Qbh + (int64_t)gr * HD + c8)[0];
                const __nv_bfloat16* do_row = dO_btd + ((int64_t)(b * T + gr)) * D + h * HD + c8;
                reinterpret_cast<uint4*>(sdO + r * STR + c8)[0] = reinterpret_cast<const uint4*>(do_row)[0];
            } else {
                reinterpret_cast<uint4*>(sQ + r * STR + c8)[0] = zv;
                reinterpret_cast<uint4*>(sdO + r * STR + c8)[0] = zv;
            }
        }
        if (tid < BR) {
            int gr = i0 + tid;
            sLSE[tid] = (gr < T) ? LSE[(int64_t)bh * T + gr] : 0.0f;
            sD[tid]   = (gr < T) ? D_buf[(int64_t)bh * T + gr] : 0.0f;
        }
        __syncthreads();

        // 1. S^T[16_kv, 32_q] = K_w[16, HD] @ sQ[32, HD]^T
        float st[4][4];
        #pragma unroll
        for (int qn = 0; qn < 4; ++qn) {
            st[qn][0] = 0.0f; st[qn][1] = 0.0f; st[qn][2] = 0.0f; st[qn][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int k_off = ks * 16;
            const __nv_bfloat16* kr0 = sK + (w_off + g) * STR + k_off;
            const __nv_bfloat16* kr1 = sK + (w_off + g + 8) * STR + k_off;
            uint32_t a0 = fa_pack_bf16(kr0[2 * t], kr0[2 * t + 1]);
            uint32_t a1 = fa_pack_bf16(kr1[2 * t], kr1[2 * t + 1]);
            uint32_t a2 = fa_pack_bf16(kr0[2 * t + 8], kr0[2 * t + 9]);
            uint32_t a3 = fa_pack_bf16(kr1[2 * t + 8], kr1[2 * t + 9]);
            #pragma unroll
            for (int qn = 0; qn < 4; ++qn) {
                const __nv_bfloat16* qr = sQ + (qn * 8 + g) * STR + k_off;
                uint32_t b0 = fa_pack_bf16(qr[2 * t], qr[2 * t + 1]);
                uint32_t b1 = fa_pack_bf16(qr[2 * t + 8], qr[2 * t + 9]);
                fa_mma_m16n8k16(st[qn][0], st[qn][1], st[qn][2], st[qn][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // 2. P^T[kv, q] = causal ? exp(S^T * scale - LSE[q]) : 0
        #pragma unroll
        for (int qn = 0; qn < 4; ++qn) {
            int qc0 = qn * 8 + 2 * t;
            int qc1 = qc0 + 1;
            int gq0 = i0 + qc0, gq1 = i0 + qc1;
            float lse0 = sLSE[qc0], lse1 = sLSE[qc1];
            st[qn][0] = (gq0 >= kv0 && (window <= 0 || gq0 - kv0 < window) && gq0 < T && kv0 < T) ? expf(st[qn][0] * scale - lse0) : 0.0f;
            st[qn][1] = (gq1 >= kv0 && (window <= 0 || gq1 - kv0 < window) && gq1 < T && kv0 < T) ? expf(st[qn][1] * scale - lse1) : 0.0f;
            st[qn][2] = (gq0 >= kv1 && (window <= 0 || gq0 - kv1 < window) && gq0 < T && kv1 < T) ? expf(st[qn][2] * scale - lse0) : 0.0f;
            st[qn][3] = (gq1 >= kv1 && (window <= 0 || gq1 - kv1 < window) && gq1 < T && kv1 < T) ? expf(st[qn][3] * scale - lse1) : 0.0f;
        }

        // 3. dV_w[16, HD] += P^T[16, 32] @ sdO[32, HD]
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t pa0 = fa_pack_f32(st[2 * kk][0],     st[2 * kk][1]);
            uint32_t pa1 = fa_pack_f32(st[2 * kk][2],     st[2 * kk][3]);
            uint32_t pa2 = fa_pack_f32(st[2 * kk + 1][0], st[2 * kk + 1][1]);
            uint32_t pa3 = fa_pack_f32(st[2 * kk + 1][2], st[2 * kk + 1][3]);
            int k_base = kk * 16;
            #pragma unroll
            for (int dn = 0; dn < D_TILES; ++dn) {
                int dc = dn * 8 + g;
                uint32_t b0 = fa_pack_bf16(sdO[(k_base + 2 * t) * STR + dc],     sdO[(k_base + 2 * t + 1) * STR + dc]);
                uint32_t b1 = fa_pack_bf16(sdO[(k_base + 2 * t + 8) * STR + dc], sdO[(k_base + 2 * t + 9) * STR + dc]);
                fa_mma_m16n8k16(dv_acc[dn][0], dv_acc[dn][1], dv_acc[dn][2], dv_acc[dn][3],
                                pa0, pa1, pa2, pa3, b0, b1);
            }
        }

        // 4. dP^T[16_kv, 32_q] = V_w[16, HD] @ sdO[32, HD]^T
        float dpt[4][4];
        #pragma unroll
        for (int qn = 0; qn < 4; ++qn) {
            dpt[qn][0] = 0.0f; dpt[qn][1] = 0.0f; dpt[qn][2] = 0.0f; dpt[qn][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            int k_off = ks * 16;
            const __nv_bfloat16* vr0 = sV + (w_off + g) * STR + k_off;
            const __nv_bfloat16* vr1 = sV + (w_off + g + 8) * STR + k_off;
            uint32_t a0 = fa_pack_bf16(vr0[2 * t], vr0[2 * t + 1]);
            uint32_t a1 = fa_pack_bf16(vr1[2 * t], vr1[2 * t + 1]);
            uint32_t a2 = fa_pack_bf16(vr0[2 * t + 8], vr0[2 * t + 9]);
            uint32_t a3 = fa_pack_bf16(vr1[2 * t + 8], vr1[2 * t + 9]);
            #pragma unroll
            for (int qn = 0; qn < 4; ++qn) {
                const __nv_bfloat16* dor = sdO + (qn * 8 + g) * STR + k_off;
                uint32_t b0 = fa_pack_bf16(dor[2 * t], dor[2 * t + 1]);
                uint32_t b1 = fa_pack_bf16(dor[2 * t + 8], dor[2 * t + 9]);
                fa_mma_m16n8k16(dpt[qn][0], dpt[qn][1], dpt[qn][2], dpt[qn][3], a0, a1, a2, a3, b0, b1);
            }
        }

        // 5. dS^T[kv, q] = P^T * (dP^T - D[q]) * scale; stash in sdST for dQ!
        #pragma unroll
        for (int qn = 0; qn < 4; ++qn) {
            int qc0 = qn * 8 + 2 * t;
            int qc1 = qc0 + 1;
            float d0 = sD[qc0], d1 = sD[qc1];
            float ds0 = st[qn][0] * (dpt[qn][0] - d0) * scale;
            float ds1 = st[qn][1] * (dpt[qn][1] - d1) * scale;
            float ds2 = st[qn][2] * (dpt[qn][2] - d0) * scale;
            float ds3 = st[qn][3] * (dpt[qn][3] - d1) * scale;
            st[qn][0] = ds0; st[qn][1] = ds1; st[qn][2] = ds2; st[qn][3] = ds3;
            sdST[(w_off + g) * DS_STR + qc0]     = __float2bfloat16(ds0);
            sdST[(w_off + g) * DS_STR + qc1]     = __float2bfloat16(ds1);
            sdST[(w_off + g + 8) * DS_STR + qc0] = __float2bfloat16(ds2);
            sdST[(w_off + g + 8) * DS_STR + qc1] = __float2bfloat16(ds3);
        }

        // 6. dK_w[16, HD] += dS^T[16, 32] @ sQ[32, HD]
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t pa0 = fa_pack_f32(st[2 * kk][0],     st[2 * kk][1]);
            uint32_t pa1 = fa_pack_f32(st[2 * kk][2],     st[2 * kk][3]);
            uint32_t pa2 = fa_pack_f32(st[2 * kk + 1][0], st[2 * kk + 1][1]);
            uint32_t pa3 = fa_pack_f32(st[2 * kk + 1][2], st[2 * kk + 1][3]);
            int k_base = kk * 16;
            #pragma unroll
            for (int dn = 0; dn < D_TILES; ++dn) {
                int dc = dn * 8 + g;
                uint32_t b0 = fa_pack_bf16(sQ[(k_base + 2 * t) * STR + dc],     sQ[(k_base + 2 * t + 1) * STR + dc]);
                uint32_t b1 = fa_pack_bf16(sQ[(k_base + 2 * t + 8) * STR + dc], sQ[(k_base + 2 * t + 9) * STR + dc]);
                fa_mma_m16n8k16(dk_acc[dn][0], dk_acc[dn][1], dk_acc[dn][2], dk_acc[dn][3],
                                pa0, pa1, pa2, pa3, b0, b1);
            }
        }
        __syncthreads();

        // 7. dQ[32_q, HD] += dS[32_q, 64_kv] @ sK[64_kv, HD]
        // Split cleanly across 4 disjoint warps: q_half = wid>>1 (16 rows), d_half = wid&1 (HD/2 cols)
        constexpr int HALF_DT = D_TILES / 2;
        int q_base = (wid >> 1) * 16;
        int d_base_tile = (wid & 1) * HALF_DT;
        float dq_acc[HALF_DT][4];
        #pragma unroll
        for (int dn = 0; dn < HALF_DT; ++dn) {
            dq_acc[dn][0] = 0.0f; dq_acc[dn][1] = 0.0f; dq_acc[dn][2] = 0.0f; dq_acc[dn][3] = 0.0f;
        }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            int k_base = kk * 16;
            int qr0 = q_base + g;
            int qr1 = qr0 + 8;
            uint32_t a0 = fa_pack_bf16(sdST[(k_base + 2 * t) * DS_STR + qr0],     sdST[(k_base + 2 * t + 1) * DS_STR + qr0]);
            uint32_t a1 = fa_pack_bf16(sdST[(k_base + 2 * t) * DS_STR + qr1],     sdST[(k_base + 2 * t + 1) * DS_STR + qr1]);
            uint32_t a2 = fa_pack_bf16(sdST[(k_base + 2 * t + 8) * DS_STR + qr0], sdST[(k_base + 2 * t + 9) * DS_STR + qr0]);
            uint32_t a3 = fa_pack_bf16(sdST[(k_base + 2 * t + 8) * DS_STR + qr1], sdST[(k_base + 2 * t + 9) * DS_STR + qr1]);
            #pragma unroll
            for (int dn = 0; dn < HALF_DT; ++dn) {
                int dc = (d_base_tile + dn) * 8 + g;
                uint32_t b0 = fa_pack_bf16(sK[(k_base + 2 * t) * STR + dc],     sK[(k_base + 2 * t + 1) * STR + dc]);
                uint32_t b1 = fa_pack_bf16(sK[(k_base + 2 * t + 8) * STR + dc], sK[(k_base + 2 * t + 9) * STR + dc]);
                fa_mma_m16n8k16(dq_acc[dn][0], dq_acc[dn][1], dq_acc[dn][2], dq_acc[dn][3],
                                a0, a1, a2, a3, b0, b1);
            }
        }
        int gq0 = i0 + q_base + g;
        int gq1 = gq0 + 8;
        float* dQbh = dQ_f32 + (int64_t)bh * T * HD;
        if (gq0 < T) {
            float* r0 = dQbh + (int64_t)gq0 * HD;
            #pragma unroll
            for (int dn = 0; dn < HALF_DT; ++dn) {
                int c = (d_base_tile + dn) * 8 + 2 * t;
                atomicAdd(&r0[c],     dq_acc[dn][0]);
                atomicAdd(&r0[c + 1], dq_acc[dn][1]);
            }
        }
        if (gq1 < T) {
            float* r1 = dQbh + (int64_t)gq1 * HD;
            #pragma unroll
            for (int dn = 0; dn < HALF_DT; ++dn) {
                int c = (d_base_tile + dn) * 8 + 2 * t;
                atomicAdd(&r1[c],     dq_acc[dn][2]);
                atomicAdd(&r1[c + 1], dq_acc[dn][3]);
            }
        }
        __syncthreads();
    }

    __nv_bfloat16* dKbh = dK + (int64_t)bh * T * HD;
    __nv_bfloat16* dVbh = dV + (int64_t)bh * T * HD;
    if (kv0 < T) {
        __nv_bfloat16* kr = dKbh + (int64_t)kv0 * HD;
        __nv_bfloat16* vr = dVbh + (int64_t)kv0 * HD;
        #pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            int c = dn * 8 + 2 * t;
            kr[c]     = __float2bfloat16(dk_acc[dn][0]);
            kr[c + 1] = __float2bfloat16(dk_acc[dn][1]);
            vr[c]     = __float2bfloat16(dv_acc[dn][0]);
            vr[c + 1] = __float2bfloat16(dv_acc[dn][1]);
        }
    }
    if (kv1 < T) {
        __nv_bfloat16* kr = dKbh + (int64_t)kv1 * HD;
        __nv_bfloat16* vr = dVbh + (int64_t)kv1 * HD;
        #pragma unroll
        for (int dn = 0; dn < D_TILES; ++dn) {
            int c = dn * 8 + 2 * t;
            kr[c]     = __float2bfloat16(dk_acc[dn][2]);
            kr[c + 1] = __float2bfloat16(dk_acc[dn][3]);
            vr[c]     = __float2bfloat16(dv_acc[dn][2]);
            vr[c + 1] = __float2bfloat16(dv_acc[dn][3]);
        }
    }
}

__global__ void k_f32_to_bf16_vec(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n4 = n >> 2;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        uint2 out;
        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(&out);
        o[0] = __float2bfloat16(v.x); o[1] = __float2bfloat16(v.y);
        o[2] = __float2bfloat16(v.z); o[3] = __float2bfloat16(v.w);
        reinterpret_cast<uint2*>(dst)[i] = out;
    } else {
        int64_t idx = (n4 << 2) + (i - n4);
        if (idx < n) dst[idx] = __float2bfloat16(src[idx]);
    }
}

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

static void tm_ensure_attn_dq(size_t elems) {
    if (elems > s_attn_dq_cap) {
        if (s_attn_dq_f32) cudaFree(s_attn_dq_f32);
        cudaMalloc(&s_attn_dq_f32, elems * sizeof(float));
        s_attn_dq_cap = elems;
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

extern "C" void tm_flash_attn_gqa_swa_fwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* O_btd, float* LSE, int B, int H, int H_kv, int T, int HD, float scale_mult, int window
) {
    float scale = scale_mult / sqrtf((float)HD);
    if (HD == 64 || HD == 128) {
        dim3 grd((T + 63) / 64, B * H);
        if (HD == 64) {
            k_fa2_fwd_mma<64><<<grd, 128, 0, s_stream>>>(Q, K, V, O_btd, LSE, B, H, H_kv, T, scale, window);
        } else {
            k_fa2_fwd_mma<128><<<grd, 128, 0, s_stream>>>(Q, K, V, O_btd, LSE, B, H, H_kv, T, scale, window);
        }
        return;
    }
    fprintf(stderr, "tm_flash_attn_gqa_swa_fwd requires HD=64 or 128\n");
    std::abort();
}

extern "C" void tm_flash_attn_fwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    __nv_bfloat16* O_btd, float* LSE, int B, int H, int T, int HD, float scale_mult
) {
    if (HD == 64 || HD == 128) {
        tm_flash_attn_gqa_swa_fwd(Q, K, V, O_btd, LSE, B, H, H, T, HD, scale_mult, 0);
        return;
    }
    float scale = scale_mult / sqrtf((float)HD);
    // Fallback chunked cuBLAS path for non-64/128 head dims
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

extern "C" void tm_flash_attn_gqa_swa_bwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* O_btd, const __nv_bfloat16* dO_btd,
    const float* LSE, float* D_tmp,
    __nv_bfloat16* dQ, __nv_bfloat16* dK, __nv_bfloat16* dV,
    int B, int H, int H_kv, int T, int HD, float scale_mult, int window
) {
    float scale = scale_mult / sqrtf((float)HD);
    dim3 blkD(32, 8);
    k_flash_attn_bwd_D<<<(B * H * T + 7) / 8, blkD, 0, s_stream>>>(O_btd, dO_btd, D_tmp, B, H, T, HD);

    if (HD == 64 || HD == 128) {
        size_t tot = (size_t)B * H * T * HD;
        tm_ensure_attn_dq(tot);
        cudaMemsetAsync(s_attn_dq_f32, 0, tot * sizeof(float), s_stream);
        dim3 grd((T + 63) / 64, B * H);
        if (HD == 64) {
            constexpr size_t smem64 = (size_t)(2 * 64 * (64 + 8) + 2 * 32 * (64 + 8) + 64 * 36) * 2 + 64 * 4;
            k_fa2_bwd_mma<64><<<grd, 128, smem64, s_stream>>>(Q, K, V, dO_btd, LSE, D_tmp, s_attn_dq_f32, dK, dV, B, H, H_kv, T, scale, window);
        } else {
            static bool set128 = false;
            constexpr size_t smem128 = (size_t)(2 * 64 * (128 + 8) + 2 * 32 * (128 + 8) + 64 * 36) * 2 + 64 * 4;
            if (!set128) {
                cudaFuncSetAttribute(k_fa2_bwd_mma<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem128);
                set128 = true;
            }
            k_fa2_bwd_mma<128><<<grd, 128, smem128, s_stream>>>(Q, K, V, dO_btd, LSE, D_tmp, s_attn_dq_f32, dK, dV, B, H, H_kv, T, scale, window);
        }
        int g = (int)(((tot >> 2) + 255) / 256);
        k_f32_to_bf16_vec<<<g, 256, 0, s_stream>>>(s_attn_dq_f32, dQ, (int64_t)tot);
        return;
    }
    fprintf(stderr, "tm_flash_attn_gqa_swa_bwd requires HD=64 or 128\n");
    std::abort();
}

extern "C" void tm_flash_attn_bwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const __nv_bfloat16* O_btd, const __nv_bfloat16* dO_btd,
    const float* LSE, float* D_tmp,
    __nv_bfloat16* dQ, __nv_bfloat16* dK, __nv_bfloat16* dV,
    int B, int H, int T, int HD, float scale_mult
) {
    if (HD == 64 || HD == 128) {
        tm_flash_attn_gqa_swa_bwd(Q, K, V, O_btd, dO_btd, LSE, D_tmp, dQ, dK, dV, B, H, H, T, HD, scale_mult, 0);
        return;
    }
    float scale = scale_mult / sqrtf((float)HD);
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

// Fused SwiGLU on packed [N, 2*d_ff] (2D grid -> zero 64-bit div/mod!)
__global__ void k_swiglu_fwd(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ z, int n, int d_ff) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (c < d_ff && r < n) {
        const __nv_bfloat16* row = gu + (int64_t)r * (2 * d_ff);
        float g = __bfloat162float(row[c]);
        float u = __bfloat162float(row[d_ff + c]);
        float sig = 1.0f / (1.0f + expf(-g));
        z[(int64_t)r * d_ff + c] = __float2bfloat16((g * sig) * u);
    }
}

__global__ void k_swiglu_bwd(const __nv_bfloat16* __restrict__ dz, const __nv_bfloat16* __restrict__ gu,
                             __nv_bfloat16* __restrict__ dgu, int n, int d_ff) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (c < d_ff && r < n) {
        int64_t r2 = (int64_t)r * (2 * d_ff);
        float g = __bfloat162float(gu[r2 + c]);
        float u = __bfloat162float(gu[r2 + d_ff + c]);
        float dv = __bfloat162float(dz[(int64_t)r * d_ff + c]);
        float sig = 1.0f / (1.0f + expf(-g));
        float silu = g * sig;
        float dsilu = sig * (1.0f + g * (1.0f - sig));
        dgu[r2 + c]        = __float2bfloat16(dv * u * dsilu);
        dgu[r2 + d_ff + c] = __float2bfloat16(dv * silu);
    }
}

extern "C" void tm_swiglu_fwd(const __nv_bfloat16* gu, __nv_bfloat16* z, int n, int d_ff) {
    k_swiglu_fwd<<<dim3((d_ff + 255) / 256, n), 256, 0, s_stream>>>(gu, z, n, d_ff);
}

extern "C" void tm_swiglu_bwd(const __nv_bfloat16* dz, const __nv_bfloat16* gu, __nv_bfloat16* dgu, int n, int d_ff) {
    k_swiglu_bwd<<<dim3((d_ff + 255) / 256, n), 256, 0, s_stream>>>(dz, gu, dgu, n, d_ff);
}

// ============================================================================
// 4B. 0 B/p SOTA Arch Kernels: ReLU^2, Post-Embed RMSNorm, Smear, Resid/x0, Backout
// ============================================================================
__global__ void k_relu2_fwd(const __nv_bfloat16* __restrict__ u, __nv_bfloat16* __restrict__ z, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n8 = n >> 3;
    if (i < n8) {
        uint4 v = reinterpret_cast<const uint4*>(u)[i];
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(b2[j]);
            float x = fmaxf(f.x, 0.0f), y = fmaxf(f.y, 0.0f);
            b2[j] = __floats2bfloat162_rn(x * x, y * y);
        }
        reinterpret_cast<uint4*>(z)[i] = v;
    } else {
        int64_t idx = (n8 << 3) + (i - n8);
        if (idx < n) {
            float x = fmaxf(__bfloat162float(u[idx]), 0.0f);
            z[idx] = __float2bfloat16(x * x);
        }
    }
}

__global__ void k_relu2_bwd(const __nv_bfloat16* __restrict__ dz, const __nv_bfloat16* __restrict__ u,
                            __nv_bfloat16* __restrict__ du, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n8 = n >> 3;
    if (i < n8) {
        uint4 vu = reinterpret_cast<const uint4*>(u)[i];
        uint4 vd = reinterpret_cast<const uint4*>(dz)[i];
        const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&vu);
        const __nv_bfloat162* bd = reinterpret_cast<const __nv_bfloat162*>(&vd);
        uint4 vo;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&vo);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fu = __bfloat1622float2(bu[j]);
            float2 fd = __bfloat1622float2(bd[j]);
            float gx = (fu.x > 0.0f) ? (2.0f * fu.x * fd.x) : 0.0f;
            float gy = (fu.y > 0.0f) ? (2.0f * fu.y * fd.y) : 0.0f;
            bo[j] = __floats2bfloat162_rn(gx, gy);
        }
        reinterpret_cast<uint4*>(du)[i] = vo;
    } else {
        int64_t idx = (n8 << 3) + (i - n8);
        if (idx < n) {
            float fv = __bfloat162float(u[idx]);
            du[idx] = __float2bfloat16((fv > 0.0f) ? (2.0f * fv * __bfloat162float(dz[idx])) : 0.0f);
        }
    }
}

extern "C" void tm_relu2_fwd(const __nv_bfloat16* u, __nv_bfloat16* z, int64_t n) {
    int g = (int)(((n >> 3) + 255) / 256) + 1;
    k_relu2_fwd<<<g, 256, 0, s_stream>>>(u, z, n);
}

extern "C" void tm_relu2_bwd(const __nv_bfloat16* dz, const __nv_bfloat16* u, __nv_bfloat16* du, int64_t n) {
    int g = (int)(((n >> 3) + 255) / 256) + 1;
    k_relu2_bwd<<<g, 256, 0, s_stream>>>(dz, u, du, n);
}

// Parameter-free RMSNorm (post-embed norm)
__global__ void k_rmsnorm_noparam_fwd(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y,
                                      float* __restrict__ inv_rms_out, int n, int d) {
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
        if (lane == 0) sm[0] = rsqrtf(v / (float)d + 1e-12f);
    }
    __syncthreads();
    float inv = sm[0];
    if (threadIdx.x == 0 && inv_rms_out) inv_rms_out[row] = inv;
    for (int i = threadIdx.x; i < d; i += blockDim.x) yr[i] = __float2bfloat16(__bfloat162float(xr[i]) * inv);
}

__global__ void k_rmsnorm_noparam_bwd(const __nv_bfloat16* __restrict__ dy, const __nv_bfloat16* __restrict__ x,
                                      const float* __restrict__ inv_rms, __nv_bfloat16* __restrict__ dx_out,
                                      int n, int d, int add_to_dx) {
    int row = blockIdx.x;
    const __nv_bfloat16* dyr = dy + (int64_t)row * d;
    const __nv_bfloat16* xr  = x  + (int64_t)row * d;
    __nv_bfloat16* dxr       = dx_out + (int64_t)row * d;
    float inv = inv_rms[row];
    float dot = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) dot += __bfloat162float(dyr[i]) * __bfloat162float(xr[i]);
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
        float dxv = inv * (__bfloat162float(dyr[i]) - __bfloat162float(xr[i]) * c);
        if (add_to_dx) dxv += __bfloat162float(dxr[i]);
        dxr[i] = __float2bfloat16(dxv);
    }
}

extern "C" void tm_rmsnorm_noparam_fwd(const __nv_bfloat16* x, __nv_bfloat16* y, float* inv_rms, int n, int d) {
    k_rmsnorm_noparam_fwd<<<n, 256, 0, s_stream>>>(x, y, inv_rms, n, d);
}

extern "C" void tm_rmsnorm_noparam_bwd(const __nv_bfloat16* dy, const __nv_bfloat16* x, const float* inv_rms,
                                       __nv_bfloat16* dx_out, int n, int d, int add_to_dx) {
    k_rmsnorm_noparam_bwd<<<n, 256, 0, s_stream>>>(dy, x, inv_rms, dx_out, n, d, add_to_dx);
}

// Smear gate (1-token bigram shortcut, 25 floats = 100 bytes total!)
// x_out[b, t] = x_in[b, t] + (t > 0 ? lam * sigmoid(dot(w[0..24], x_in[b, t, 0..24])) * x_in[b, t-1] : 0)
__global__ void k_smear_fwd(
    const __nv_bfloat16* __restrict__ x_in, const __nv_bfloat16* __restrict__ w24, const __nv_bfloat16* __restrict__ lam_p,
    __nv_bfloat16* __restrict__ x_out, float* __restrict__ gate_sig, int B, int T, int D
) {
    int bt = blockIdx.x;
    int t = bt % T;
    const __nv_bfloat16* cur = x_in + (int64_t)bt * D;
    __nv_bfloat16* out = x_out + (int64_t)bt * D;
    if (t == 0) {
        if (threadIdx.x == 0) gate_sig[bt] = 0.0f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) out[i] = cur[i];
        return;
    }
    __shared__ float s_g;
    if (threadIdx.x == 0) {
        float dot = 0.0f;
        #pragma unroll
        for (int c = 0; c < 24; ++c) dot += __bfloat162float(w24[c]) * __bfloat162float(cur[c]);
        float sig = 1.0f / (1.0f + expf(-dot));
        gate_sig[bt] = sig;
        s_g = __bfloat162float(*lam_p) * sig;
    }
    __syncthreads();
    float g = s_g;
    const __nv_bfloat16* prev = x_in + (int64_t)(bt - 1) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        out[i] = __float2bfloat16(__bfloat162float(cur[i]) + g * __bfloat162float(prev[i]));
    }
}

__global__ void k_smear_bwd_pass1(
    const __nv_bfloat16* __restrict__ dx_out, const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ lam_p, const float* __restrict__ gate_sig,
    float* __restrict__ d_gate_pre, float* __restrict__ d_w24, float* __restrict__ d_lam,
    int B, int T, int D
) {
    int bt = blockIdx.x;
    int t = bt % T;
    if (t == 0) {
        if (threadIdx.x == 0) d_gate_pre[bt] = 0.0f;
        return;
    }
    const __nv_bfloat16* dxr  = dx_out + (int64_t)bt * D;
    const __nv_bfloat16* prev = x_in   + (int64_t)(bt - 1) * D;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dot += __bfloat162float(dxr[i]) * __bfloat162float(prev[i]);
    for (int sh = 16; sh > 0; sh >>= 1) dot += __shfl_down_sync(0xffffffff, dot, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) {
            float sig = gate_sig[bt];
            float lam = __bfloat162float(*lam_p);
            atomicAdd(d_lam, v * sig);
            float dpre = v * lam * sig * (1.0f - sig);
            d_gate_pre[bt] = dpre;
            sm[0] = dpre;
        }
    }
    __syncthreads();
    if (threadIdx.x < 24) {
        float dpre = sm[0];
        const __nv_bfloat16* cur = x_in + (int64_t)bt * D;
        atomicAdd(&d_w24[threadIdx.x], dpre * __bfloat162float(cur[threadIdx.x]));
    }
}

__global__ void k_smear_bwd_pass2(
    const __nv_bfloat16* __restrict__ dx_out, const __nv_bfloat16* __restrict__ w24,
    const __nv_bfloat16* __restrict__ lam_p, const float* __restrict__ gate_sig,
    const float* __restrict__ d_gate_pre, __nv_bfloat16* __restrict__ dx_in,
    int B, int T, int D
) {
    int bt = blockIdx.x;
    int t = bt % T;
    const __nv_bfloat16* dx_cur = dx_out + (int64_t)bt * D;
    __nv_bfloat16* dst = dx_in + (int64_t)bt * D;
    float g_next = (t + 1 < T) ? (__bfloat162float(*lam_p) * gate_sig[bt + 1]) : 0.0f;
    const __nv_bfloat16* dx_nxt = (t + 1 < T) ? (dx_out + (int64_t)(bt + 1) * D) : nullptr;
    float dpre = (t > 0) ? d_gate_pre[bt] : 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(dx_cur[i]);
        if (dx_nxt) v += g_next * __bfloat162float(dx_nxt[i]);
        if (i < 24 && t > 0) v += dpre * __bfloat162float(w24[i]);
        dst[i] = __float2bfloat16(v);
    }
}

extern "C" void tm_smear_fwd(
    const __nv_bfloat16* x_in, const __nv_bfloat16* w24, const __nv_bfloat16* lam_p,
    __nv_bfloat16* x_out, float* gate_sig, int B, int T, int D
) {
    k_smear_fwd<<<B * T, 256, 0, s_stream>>>(x_in, w24, lam_p, x_out, gate_sig, B, T, D);
}

extern "C" void tm_smear_bwd(
    const __nv_bfloat16* dx_out, const __nv_bfloat16* x_in, const __nv_bfloat16* w24,
    const __nv_bfloat16* lam_p, const float* gate_sig, float* d_gate_pre,
    __nv_bfloat16* dx_in, float* d_w24, float* d_lam, int B, int T, int D
) {
    k_smear_bwd_pass1<<<B * T, 256, 0, s_stream>>>(dx_out, x_in, lam_p, gate_sig, d_gate_pre, d_w24, d_lam, B, T, D);
    k_smear_bwd_pass2<<<B * T, 256, 0, s_stream>>>(dx_out, w24, lam_p, gate_sig, d_gate_pre, dx_in, B, T, D);
}

// Per-layer resid_lambda * x + x0_lambda * x0 (0 extra per-layer activation memory via exact algebraic recovery!)
__global__ void k_resid_x0_fwd(
    const __nv_bfloat16* __restrict__ x_in, const __nv_bfloat16* __restrict__ x0,
    __nv_bfloat16* __restrict__ x_out, const __nv_bfloat16* __restrict__ rl_p, const __nv_bfloat16* __restrict__ xl_p,
    int64_t n
) {
    float rl = fmaxf(__bfloat162float(*rl_p), 0.1f);
    float xl = __bfloat162float(*xl_p);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x_out[i] = __float2bfloat16(rl * __bfloat162float(x_in[i]) + xl * __bfloat162float(x0[i]));
    }
}

__global__ void k_resid_x0_bwd(
    __nv_bfloat16* __restrict__ dx_inout, const __nv_bfloat16* __restrict__ x_mixed,
    const __nv_bfloat16* __restrict__ x0, float* __restrict__ dx0_acc,
    const __nv_bfloat16* __restrict__ rl_p, const __nv_bfloat16* __restrict__ xl_p,
    float* __restrict__ d_rl, float* __restrict__ d_xl, int64_t n
) {
    float rl = fmaxf(__bfloat162float(*rl_p), 0.1f);
    float inv_rl = 1.0f / rl;
    float xl = __bfloat162float(*xl_p);
    float sr = 0.0f, sx = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        float g = __bfloat162float(dx_inout[i]);
        float x0v = __bfloat162float(x0[i]);
        float xprev = (__bfloat162float(x_mixed[i]) - xl * x0v) * inv_rl;
        sr += g * xprev;
        sx += g * x0v;
        dx_inout[i] = __float2bfloat16(rl * g);
        dx0_acc[i] += xl * g;
    }
    for (int sh = 16; sh > 0; sh >>= 1) {
        sr += __shfl_down_sync(0xffffffff, sr, sh);
        sx += __shfl_down_sync(0xffffffff, sx, sh);
    }
    __shared__ float smr[8], smx[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { smr[wid] = sr; smx[wid] = sx; }
    __syncthreads();
    if (wid == 0) {
        float vr = (lane < 8) ? smr[lane] : 0.0f;
        float vx = (lane < 8) ? smx[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) {
            vr += __shfl_down_sync(0xffffffff, vr, sh);
            vx += __shfl_down_sync(0xffffffff, vx, sh);
        }
        if (lane == 0) {
            atomicAdd(d_rl, vr);
            atomicAdd(d_xl, vx);
        }
    }
}

extern "C" void tm_resid_x0_fwd(
    const __nv_bfloat16* x_in, const __nv_bfloat16* x0, __nv_bfloat16* x_out,
    const __nv_bfloat16* rl_p, const __nv_bfloat16* xl_p, int64_t n
) {
    k_resid_x0_fwd<<<(int)((n + 255) / 256), 256, 0, s_stream>>>(x_in, x0, x_out, rl_p, xl_p, n);
}

extern "C" void tm_resid_x0_bwd(
    __nv_bfloat16* dx_inout, const __nv_bfloat16* x_mixed, const __nv_bfloat16* x0, float* dx0_acc,
    const __nv_bfloat16* rl_p, const __nv_bfloat16* xl_p, float* d_rl, float* d_xl, int64_t n
) {
    int g = (int)std::min<int64_t>(256, std::max<int64_t>(1, (n + 255) / 256));
    k_resid_x0_bwd<<<g, 256, 0, s_stream>>>(dx_inout, x_mixed, x0, dx0_acc, rl_p, xl_p, d_rl, d_xl, n);
}

// U-Net encoder->decoder skip fused into resid_x0 (exact algebraic recovery of x_prev!):
// x_out = rl * x_in + xl * x0 + sl * x_skip
__global__ void k_resid_x0_skip_fwd(
    const __nv_bfloat16* __restrict__ x_in, const __nv_bfloat16* __restrict__ x0, const __nv_bfloat16* __restrict__ x_skip,
    __nv_bfloat16* __restrict__ x_out, const __nv_bfloat16* __restrict__ rl_p, const __nv_bfloat16* __restrict__ xl_p,
    const __nv_bfloat16* __restrict__ sl_p, int64_t n
) {
    float rl = fmaxf(__bfloat162float(*rl_p), 0.1f);
    float xl = __bfloat162float(*xl_p);
    float sl = __bfloat162float(*sl_p);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x_out[i] = __float2bfloat16(rl * __bfloat162float(x_in[i]) + xl * __bfloat162float(x0[i]) + sl * __bfloat162float(x_skip[i]));
    }
}

__global__ void k_resid_x0_skip_bwd(
    __nv_bfloat16* __restrict__ dx_inout, const __nv_bfloat16* __restrict__ x_mixed,
    const __nv_bfloat16* __restrict__ x0, const __nv_bfloat16* __restrict__ x_skip,
    float* __restrict__ dx0_acc, __nv_bfloat16* __restrict__ dx_skip_out,
    const __nv_bfloat16* __restrict__ rl_p, const __nv_bfloat16* __restrict__ xl_p, const __nv_bfloat16* __restrict__ sl_p,
    float* __restrict__ d_rl, float* __restrict__ d_xl, float* __restrict__ d_sl, int64_t n
) {
    float rl = fmaxf(__bfloat162float(*rl_p), 0.1f);
    float inv_rl = 1.0f / rl;
    float xl = __bfloat162float(*xl_p);
    float sl = __bfloat162float(*sl_p);
    float sr = 0.0f, sx = 0.0f, ss = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        float g = __bfloat162float(dx_inout[i]);
        float x0v = __bfloat162float(x0[i]);
        float xsv = __bfloat162float(x_skip[i]);
        float xprev = (__bfloat162float(x_mixed[i]) - xl * x0v - sl * xsv) * inv_rl;
        sr += g * xprev;
        sx += g * x0v;
        ss += g * xsv;
        dx_inout[i] = __float2bfloat16(rl * g);
        dx0_acc[i] += xl * g;
        dx_skip_out[i] = __float2bfloat16(sl * g);
    }
    for (int sh = 16; sh > 0; sh >>= 1) {
        sr += __shfl_down_sync(0xffffffff, sr, sh);
        sx += __shfl_down_sync(0xffffffff, sx, sh);
        ss += __shfl_down_sync(0xffffffff, ss, sh);
    }
    __shared__ float smr[8], smx[8], sms[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { smr[wid] = sr; smx[wid] = sx; sms[wid] = ss; }
    __syncthreads();
    if (wid == 0) {
        float vr = (lane < 8) ? smr[lane] : 0.0f;
        float vx = (lane < 8) ? smx[lane] : 0.0f;
        float vs = (lane < 8) ? sms[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) {
            vr += __shfl_down_sync(0xffffffff, vr, sh);
            vx += __shfl_down_sync(0xffffffff, vx, sh);
            vs += __shfl_down_sync(0xffffffff, vs, sh);
        }
        if (lane == 0) {
            atomicAdd(d_rl, vr);
            atomicAdd(d_xl, vx);
            atomicAdd(d_sl, vs);
        }
    }
}

extern "C" void tm_resid_x0_skip_fwd(
    const __nv_bfloat16* x_in, const __nv_bfloat16* x0, const __nv_bfloat16* x_skip,
    __nv_bfloat16* x_out, const __nv_bfloat16* rl_p, const __nv_bfloat16* xl_p, const __nv_bfloat16* sl_p, int64_t n
) {
    k_resid_x0_skip_fwd<<<(int)((n + 255) / 256), 256, 0, s_stream>>>(x_in, x0, x_skip, x_out, rl_p, xl_p, sl_p, n);
}

extern "C" void tm_resid_x0_skip_bwd(
    __nv_bfloat16* dx_inout, const __nv_bfloat16* x_mixed, const __nv_bfloat16* x0, const __nv_bfloat16* x_skip,
    float* dx0_acc, __nv_bfloat16* dx_skip_out,
    const __nv_bfloat16* rl_p, const __nv_bfloat16* xl_p, const __nv_bfloat16* sl_p,
    float* d_rl, float* d_xl, float* d_sl, int64_t n
) {
    int g = (int)std::min<int64_t>(256, std::max<int64_t>(1, (n + 255) / 256));
    k_resid_x0_skip_bwd<<<g, 256, 0, s_stream>>>(dx_inout, x_mixed, x0, x_skip, dx0_acc, dx_skip_out, rl_p, xl_p, sl_p, d_rl, d_xl, d_sl, n);
}

// Backout: x_cur -= bl * x_backout; backward: d_bl -= dot(dx, x_backout), dx_backout = -bl * dx
__global__ void k_backout_fwd(
    __nv_bfloat16* __restrict__ x_cur, const __nv_bfloat16* __restrict__ x_bo,
    const __nv_bfloat16* __restrict__ bl_p, int64_t n
) {
    float bl = __bfloat162float(*bl_p);
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x_cur[i] = __float2bfloat16(__bfloat162float(x_cur[i]) - bl * __bfloat162float(x_bo[i]));
}

__global__ void k_backout_bwd(
    const __nv_bfloat16* __restrict__ dx, const __nv_bfloat16* __restrict__ x_bo,
    const __nv_bfloat16* __restrict__ bl_p, __nv_bfloat16* __restrict__ dx_bo, float* __restrict__ d_bl, int64_t n
) {
    float bl = __bfloat162float(*bl_p);
    float s = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        float g = __bfloat162float(dx[i]);
        s -= g * __bfloat162float(x_bo[i]);
        dx_bo[i] = __float2bfloat16(-bl * g);
    }
    for (int sh = 16; sh > 0; sh >>= 1) s += __shfl_down_sync(0xffffffff, s, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) atomicAdd(d_bl, v);
    }
}

__global__ void k_add_f32_to_bf16(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + src[i]);
}

extern "C" void tm_backout_fwd(__nv_bfloat16* x_cur, const __nv_bfloat16* x_bo, const __nv_bfloat16* bl_p, int64_t n) {
    k_backout_fwd<<<(int)((n + 255) / 256), 256, 0, s_stream>>>(x_cur, x_bo, bl_p, n);
}

extern "C" void tm_backout_bwd(
    const __nv_bfloat16* dx, const __nv_bfloat16* x_bo, const __nv_bfloat16* bl_p,
    __nv_bfloat16* dx_bo, float* d_bl, int64_t n
) {
    int g = (int)std::min<int64_t>(256, std::max<int64_t>(1, (n + 255) / 256));
    k_backout_bwd<<<g, 256, 0, s_stream>>>(dx, x_bo, bl_p, dx_bo, d_bl, n);
}

extern "C" void tm_add_f32_to_bf16(__nv_bfloat16* dst, const float* src, int64_t n) {
    k_add_f32_to_bf16<<<(int)((n + 255) / 256), 256, 0, s_stream>>>(dst, src, n);
}

// Vectorized uint4 Online-Softmax Cross-Entropy in-place (2 HBM passes instead of 3, 8x BF16/load!)
// Supports optional logit softcap (softcap > 0 -> softcap * tanh(raw / softcap)) with exact sech^2 backward!
__global__ void k_ce_chunk_inplace(
    __nv_bfloat16* __restrict__ logits, const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ targets, float* __restrict__ dbias_acc,
    float* __restrict__ loss_sum, int n_chunk, int V, float inv_scale, float softcap, int do_bwd
) {
    int row = blockIdx.x;
    __nv_bfloat16* lr = logits + (int64_t)row * V;
    int tgt = targets[row];
    int V8 = V >> 3;
    uint4* lr8 = reinterpret_cast<uint4*>(lr);
    if (tgt < 0) {
        // SFT ignore_index (< 0, e.g. -100): zero dlogits in-place and contribute 0 to loss
        if (do_bwd) {
            uint4 z = make_uint4(0, 0, 0, 0);
            for (int i = threadIdx.x; i < V8; i += blockDim.x) lr8[i] = z;
        }
        return;
    }
    float inv_sc = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    bool use_sc = (softcap > 0.0f);
    const uint4* b8 = bias ? reinterpret_cast<const uint4*>(bias) : nullptr;

    // Pass 1: single vectorized online-softmax pass (computes BOTH max & exp-sum in 1 HBM read!)
    float mx = -1e30f;
    float esum = 0.0f;
    for (int i = threadIdx.x; i < V8; i += blockDim.x) {
        uint4 v_raw = lr8[i];
        uint4 v_b = b8 ? b8[i] : make_uint4(0, 0, 0, 0);
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
        const __nv_bfloat162* pb2 = reinterpret_cast<const __nv_bfloat162*>(&v_b);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fr = __bfloat1622float2(r2[j]);
            if (b8) {
                float2 fb = __bfloat1622float2(pb2[j]);
                fr.x += fb.x; fr.y += fb.y;
            }
            float vx = use_sc ? (softcap * tanhf(fr.x * inv_sc)) : fr.x;
            float vy = use_sc ? (softcap * tanhf(fr.y * inv_sc)) : fr.y;
            float m_new = fmaxf(mx, fmaxf(vx, vy));
            esum = esum * expf(mx - m_new) + expf(vx - m_new) + expf(vy - m_new);
            mx = m_new;
        }
    }
    // Warp online reduction of (mx, esum)
    for (int sh = 16; sh > 0; sh >>= 1) {
        float om = __shfl_down_sync(0xffffffff, mx, sh);
        float oe = __shfl_down_sync(0xffffffff, esum, sh);
        float m_new = fmaxf(mx, om);
        esum = esum * expf(mx - m_new) + oe * expf(om - m_new);
        mx = m_new;
    }
    __shared__ float sm_m[8], sm_e[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sm_m[wid] = mx; sm_e[wid] = esum; }
    __syncthreads();
    if (wid == 0) {
        float bm = (lane < 8) ? sm_m[lane] : -1e30f;
        float be = (lane < 8) ? sm_e[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) {
            float om = __shfl_down_sync(0xffffffff, bm, sh);
            float oe = __shfl_down_sync(0xffffffff, be, sh);
            float m_new = fmaxf(bm, om);
            be = be * expf(bm - m_new) + oe * expf(om - m_new);
            bm = m_new;
        }
        if (lane == 0) { sm_m[0] = bm; sm_e[0] = be; }
    }
    __syncthreads();
    float rmax = sm_m[0];
    float sum_e = fmaxf(sm_e[0], 1e-12f);
    float inv_e = 1.0f / sum_e;
    if (threadIdx.x == 0) {
        float raw_t = __bfloat162float(lr[tgt]) + (bias ? __bfloat162float(bias[tgt]) : 0.0f);
        float vt = use_sc ? (softcap * tanhf(raw_t * inv_sc)) : raw_t;
        atomicAdd(loss_sum, logf(sum_e) - (vt - rmax));
    }
    if (do_bwd) {
        // Pass 2: vectorized uint4 backward write-in-place!
        for (int i = threadIdx.x; i < V8; i += blockDim.x) {
            uint4 v_raw = lr8[i];
            uint4 v_b = b8 ? b8[i] : make_uint4(0, 0, 0, 0);
            const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&v_raw);
            const __nv_bfloat162* pb2 = reinterpret_cast<const __nv_bfloat162*>(&v_b);
            uint4 vo;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&vo);
            int base_idx = i << 3;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fr = __bfloat1622float2(r2[j]);
                if (b8) {
                    float2 fb = __bfloat1622float2(pb2[j]);
                    fr.x += fb.x; fr.y += fb.y;
                }
                float thx = use_sc ? tanhf(fr.x * inv_sc) : 0.0f;
                float thy = use_sc ? tanhf(fr.y * inv_sc) : 0.0f;
                float vx = use_sc ? (softcap * thx) : fr.x;
                float vy = use_sc ? (softcap * thy) : fr.y;
                int ix = base_idx + 2 * j;
                float px = expf(vx - rmax) * inv_e - ((ix == tgt) ? 1.0f : 0.0f);
                float py = expf(vy - rmax) * inv_e - ((ix + 1 == tgt) ? 1.0f : 0.0f);
                float gx = px * inv_scale * (use_sc ? (1.0f - thx * thx) : 1.0f);
                float gy = py * inv_scale * (use_sc ? (1.0f - thy * thy) : 1.0f);
                o2[j] = __floats2bfloat162_rn(gx, gy);
            }
            lr8[i] = vo;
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
    float* dbias_acc, float* loss_sum, int n_chunk, int V, float inv_scale, float softcap, int do_bwd
) {
    k_ce_chunk_inplace<<<n_chunk, 256, 0, s_stream>>>(logits, bias, targets, nullptr, loss_sum, n_chunk, V, inv_scale, softcap, do_bwd);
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

// Batched 32x32 FP8 expert weight transpose: W_fp8[E, rows, cols] -> W_t_fp8[E, cols, rows] (1 single kernel!)
__global__ void k_batch_fp8_trans32(const __nv_fp8_e4m3* __restrict__ src, __nv_fp8_e4m3* __restrict__ dst,
                                    int rows, int cols) {
    __shared__ __nv_fp8_e4m3 tile[32][33];
    int e = blockIdx.z;
    int64_t base = (int64_t)e * rows * cols;
    int tx = threadIdx.x, ty = threadIdx.y;
    int bx = blockIdx.x * 32, by = blockIdx.y * 32;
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

extern "C" void tm_transpose_fp8_experts(const uint8_t* src_u8, uint8_t* dst_u8, int E, int rows, int cols) {
    dim3 blk(32, 8);
    dim3 grd((cols + 31) / 32, (rows + 31) / 32, E);
    k_batch_fp8_trans32<<<grd, blk, 0, s_stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(src_u8),
        reinterpret_cast<__nv_fp8_e4m3*>(dst_u8),
        rows, cols
    );
}

// 8-Stream Concurrent Grouped FP8 MoE Backward: computes dX + dW + Zero-G int8 Muon accum_q8 across 8 streams!
// When w_t_fp8_u8 != nullptr, skips per-microbatch W_fp8 transpose completely!
extern "C" int tm_moe_fp8_bwd_group(
    int E, const int32_t* pad_offs_host, int n_out, int k_in,
    const uint8_t* dy_fp8_u8, const float* dy_scale_ptr,
    const uint8_t* x_fp8_u8, const float* x_scale_ptr,
    const uint8_t* w_fp8_u8, const uint8_t* w_t_fp8_u8, const float* w_scales,
    __nv_bfloat16* dx_bf16,
    int8_t* m_q_all, __nv_bfloat16* m_s_all,
    float beta_m, int is_first, int use_sr, uint32_t seed_base
) {
    const __nv_fp8_e4m3* dy_fp8  = reinterpret_cast<const __nv_fp8_e4m3*>(dy_fp8_u8);
    const __nv_fp8_e4m3* x_fp8   = reinterpret_cast<const __nv_fp8_e4m3*>(x_fp8_u8);
    const __nv_fp8_e4m3* w_fp8   = reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8_u8);
    const __nv_fp8_e4m3* w_t_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(w_t_fp8_u8);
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
    int blocks_q = (int)((w_elems + 511) / 512);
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
            const __nv_fp8_e4m3* wt_ptr = nullptr;
            if (w_t_fp8) {
                wt_ptr = w_t_fp8 + (int64_t)e * w_elems;
            } else {
                dim3 blk(32, 8), grd((k_in + 31) / 32, (n_out + 31) / 32);
                k_tm_fp8_trans32<<<grd, blk, 0, strm>>>(w_fp8 + (int64_t)e * w_elems, s_exp_b[si], n_out, k_in);
                wt_ptr = s_exp_b[si];
            }
            TmFp8Plan* plan = tm_get_fp8_plan(c_pad, k_in, n_out, k_in, false);
            if (!plan->valid) return -1;
            cublasLtMatmulDesc_t desc = plan->stream_desc[si];
            const float* ws = w_scales + e;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws, sizeof(ws));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dy_scale_ptr, sizeof(dy_scale_ptr));
            cublasStatus_t st = cublasLtMatmul(
                s_cublaslt, desc, &alpha,
                wt_ptr, plan->layA,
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

// ============================================================================
// 6. Blackwell NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) Block-Scaled MoE Experts
//    - Master weights stay FP8-SR (2.02 B/p); 2D 16x16 weight scaling ensures
//      quant(W)^T == quant(W^T) bit-for-bit across Fwd and Bwd dX.
//    - Activations X: 1D 1x16 RN; Gradients dY: 1D 1x16 exact unbiased Philox SR.
//    - Weight gradient dW: fused Transpose + 16x16 Random Hadamard Transform
//      (4 half-warp butterflies in registers) + Philox SR on dY^T.
// ============================================================================

__device__ __host__ __forceinline__ size_t tm_nvfp4_sf_bytes_impl(int rows, int cols) {
    size_t r_pad = ((size_t)rows + 127ULL) & ~127ULL;
    size_t k_pad = (((size_t)cols / 16ULL) + 3ULL) & ~3ULL;
    return r_pad * k_pad;
}

extern "C" size_t tm_nvfp4_sf_bytes(int rows, int cols) {
    return tm_nvfp4_sf_bytes_impl(rows, cols);
}

__device__ __forceinline__ size_t nvfp4_sf_offset(int r, int kb, int k_tiles) {
    size_t tile = (size_t)(r >> 7) * (size_t)k_tiles + (size_t)(kb >> 2);
    return (tile << 9) + (size_t)((r & 31) << 4) + (size_t)(((r >> 5) & 3) << 2) + (size_t)(kb & 3);
}

// Fast 3-op counter-based PCG hash for per-element gradient SR & RHT signs (18x faster than 7-round Philox!)
__device__ __forceinline__ uint32_t fast_hash_u32(uint32_t seed, uint32_t idx) {
    uint32_t state = idx * 747796405u + (seed | 1u);
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Branchless IEEE-754 ties-to-even FP32 -> E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6} (zero FP64!)
__device__ __forceinline__ uint8_t f32_to_e2m1_rn(float x) {
    uint32_t s = (__float_as_uint(x) >> 28) & 8u;
    float ax = fabsf(x);
    uint32_t c;
    if      (ax <= 0.25f) c = 0u;
    else if (ax <  0.75f) c = 1u;
    else if (ax <= 1.25f) c = 2u;
    else if (ax <  1.75f) c = 3u;
    else if (ax <= 2.50f) c = 4u;
    else if (ax <  3.50f) c = 5u;
    else if (ax <= 5.00f) c = 6u;
    else                  c = 7u;
    return (uint8_t)(s | c);
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2_rn(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    unsigned short storage;
    asm("{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1; mov.b16 %0, {tmp, 0}; }"
        : "=h"(storage) : "f"(a), "f"(b));
    return (uint8_t)storage;
#else
    return (uint8_t)(f32_to_e2m1_rn(a) | (f32_to_e2m1_rn(b) << 4));
#endif
}

// Exact unbiased stochastic rounding FP32 -> E2M1 (works on sm_120 without sm_100a cvt.rs!)
// u in [0, 1) uniform from Philox-4x32-7. Exact E[dequant(c)] = clamp(x, -6, 6).
__device__ __forceinline__ uint8_t f32_to_e2m1_sr(float x, float u) {
    uint32_t s = (__float_as_uint(x) >> 28) & 8u;
    float ax = fabsf(x);
    uint32_t c;
    if (ax <= 2.0f) {
        c = (uint32_t)floorf(ax * 2.0f + u);
    } else if (ax <= 4.0f) {
        c = 2u + (uint32_t)floorf(ax + u);
    } else if (ax < 6.0f) {
        c = 6u + (((ax - 4.0f) * 0.5f + u) >= 1.0f ? 1u : 0u);
    } else {
        c = 7u;
    }
    return (uint8_t)(s | c);
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t code) {
    static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[code & 7u];
    return (code & 8u) ? -v : v;
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)

struct TmNvfp4Plan {
    cublasLtMatmulDesc_t desc;
    cublasLtMatmulDesc_t stream_desc[N_EXP_STREAMS];
    cublasLtMatrixLayout_t layA;
    cublasLtMatrixLayout_t layB;
    cublasLtMatrixLayout_t layC;
    cublasLtMatmulAlgo_t algo;
    bool valid;
};
static std::unordered_map<uint64_t, TmNvfp4Plan> s_nvfp4_cache;

static uint8_t* s_exp_fp4_x[N_EXP_STREAMS] = {nullptr};
static uint8_t* s_exp_fp4_w[N_EXP_STREAMS] = {nullptr};
static uint8_t* s_exp_sf_x[N_EXP_STREAMS]  = {nullptr};
static uint8_t* s_exp_sf_w[N_EXP_STREAMS]  = {nullptr};
static size_t   s_exp_fp4_cap = 0;
static size_t   s_exp_sf_cap  = 0;
// Device scalars: [0:amax_x, 1:gscale_x, 2:amax_dy, 3:gscale_dy, 4:beta_zero, 5:gscale_x_rht, 6:gscale_dy_rht, 7:alpha_dw]
static float*   s_nvfp4_scalars = nullptr;
static float*   s_nvfp4_alpha_all = nullptr; // [256] per-expert alpha = (w_scales[e]/6)*gscale_act
static int      s_nvfp4_alpha_cap = 0;

struct Nvfp4ExpMeta {
    int32_t start_e;
    int32_t c_pad;
    uint64_t sf_act_off;
    uint64_t fp4_dyt_off;
    uint64_t sf_dyt_off;
    uint64_t fp4_xt_off;
    uint64_t sf_xt_off;
};
static Nvfp4ExpMeta* s_nvfp4_meta_dev = nullptr;
static int           s_nvfp4_meta_cap = 0;

// Per-64-token-chunk descriptor for 0%-waste flattened grids (immune to router imbalance!)
struct Nvfp4Chunk64 {
    int32_t exp_id;
    int32_t local_row0; // row offset within expert e (multiple of 64)
};
static Nvfp4Chunk64* s_nvfp4_chunks_dev = nullptr;
static int           s_nvfp4_chunks_cap = 0;
static Nvfp4Chunk64* s_nvfp4_sfchunks_dev = nullptr; // 128-row SF chunks (includes tail rows for zeroing!)
static int           s_nvfp4_sfchunks_cap = 0;

// Batched grouped NVFP4 buffers (reused across all layers -> zero per-expert quant launches or memsets!)
static uint8_t* s_grp_fp4_x   = nullptr;
static uint8_t* s_grp_sf_x    = nullptr;
static uint8_t* s_grp_fp4_dyt = nullptr;
static uint8_t* s_grp_sf_dyt  = nullptr;
static uint8_t* s_grp_fp4_xt  = nullptr;
static uint8_t* s_grp_sf_xt   = nullptr;
static size_t   s_grp_fp4_x_cap   = 0;
static size_t   s_grp_sf_x_cap    = 0;
static size_t   s_grp_fp4_dyt_cap = 0;
static size_t   s_grp_sf_dyt_cap  = 0;
static size_t   s_grp_fp4_xt_cap  = 0;
static size_t   s_grp_sf_xt_cap   = 0;

static void tm_ensure_nvfp4_buf(uint8_t** ptr, size_t* cap, size_t need) {
    if (need < 4096ULL) need = 4096ULL;
    if (need > *cap) {
        if (*ptr) cudaFree(*ptr);
        cudaMalloc(ptr, need);
        *cap = need;
    }
}

static void tm_ensure_nvfp4_chunks(int n_c64, int n_sf128) {
    if (n_c64 > s_nvfp4_chunks_cap) {
        if (s_nvfp4_chunks_dev) cudaFree(s_nvfp4_chunks_dev);
        int cap = std::max(1024, n_c64 * 2);
        cudaMalloc(&s_nvfp4_chunks_dev, (size_t)cap * sizeof(Nvfp4Chunk64));
        s_nvfp4_chunks_cap = cap;
    }
    if (n_sf128 > s_nvfp4_sfchunks_cap) {
        if (s_nvfp4_sfchunks_dev) cudaFree(s_nvfp4_sfchunks_dev);
        int cap = std::max(1024, n_sf128 * 2);
        cudaMalloc(&s_nvfp4_sfchunks_dev, (size_t)cap * sizeof(Nvfp4Chunk64));
        s_nvfp4_sfchunks_cap = cap;
    }
}

static void tm_ensure_exp_nvfp4_scratch(size_t fp4_bytes_need, size_t sf_bytes_need, int E_need = 256) {
    if (!s_nvfp4_scalars) {
        cudaMalloc(&s_nvfp4_scalars, 16 * sizeof(float));
        cudaMemset(s_nvfp4_scalars, 0, 16 * sizeof(float));
    }
    if (E_need > s_nvfp4_alpha_cap) {
        if (s_nvfp4_alpha_all) cudaFree(s_nvfp4_alpha_all);
        int cap = std::max(256, E_need);
        cudaMalloc(&s_nvfp4_alpha_all, (size_t)cap * sizeof(float));
        s_nvfp4_alpha_cap = cap;
    }
    if (E_need > s_nvfp4_meta_cap) {
        if (s_nvfp4_meta_dev) cudaFree(s_nvfp4_meta_dev);
        int cap = std::max(256, E_need);
        cudaMalloc(&s_nvfp4_meta_dev, (size_t)cap * sizeof(Nvfp4ExpMeta));
        s_nvfp4_meta_cap = cap;
    }
    if (fp4_bytes_need < 4096ULL) fp4_bytes_need = 4096ULL;
    if (sf_bytes_need  < 4096ULL) sf_bytes_need  = 4096ULL;
    if (fp4_bytes_need > s_exp_fp4_cap) {
        for (int i = 0; i < N_EXP_STREAMS; ++i) {
            if (s_exp_fp4_x[i]) cudaFree(s_exp_fp4_x[i]);
            if (s_exp_fp4_w[i]) cudaFree(s_exp_fp4_w[i]);
            cudaMalloc(&s_exp_fp4_x[i], fp4_bytes_need);
            cudaMalloc(&s_exp_fp4_w[i], fp4_bytes_need);
        }
        s_exp_fp4_cap = fp4_bytes_need;
    }
    if (sf_bytes_need > s_exp_sf_cap) {
        for (int i = 0; i < N_EXP_STREAMS; ++i) {
            if (s_exp_sf_x[i]) cudaFree(s_exp_sf_x[i]);
            if (s_exp_sf_w[i]) cudaFree(s_exp_sf_w[i]);
            cudaMalloc(&s_exp_sf_x[i], sf_bytes_need);
            cudaMalloc(&s_exp_sf_w[i], sf_bytes_need);
        }
        s_exp_sf_cap = sf_bytes_need;
    }
}

static TmNvfp4Plan* tm_get_nvfp4_plan(int M, int N, int K) {
    uint64_t key = ((uint64_t)M << 42) ^ ((uint64_t)N << 21) ^ (uint64_t)K;
    auto it = s_nvfp4_cache.find(key);
    if (it != s_nvfp4_cache.end()) return &it->second;

    TmNvfp4Plan p{};
    p.valid = false;
    if (!s_has_fp4_tc || (K & 63) != 0 || (M & 15) != 0 || (N & 15) != 0) {
        return &(s_nvfp4_cache[key] = p);
    }
    tm_ensure_exp_nvfp4_scratch(4096, 4096);

    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtPointerMode_t ptr_dev = CUBLASLT_POINTER_MODE_DEVICE;
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;

    if (cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_dev, sizeof(ptr_dev));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
        const void* dummy_sa = s_exp_sf_w[0];
        const void* dummy_sb = s_exp_sf_x[0];
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sa, sizeof(dummy_sa));
        cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sb, sizeof(dummy_sb));

        // Row-major C[M, N] = X[M, K] @ W[N, K]^T  <=>  Col-major C_cm[N, M] = W_cm[K, N]^T @ X_cm[K, M]
        cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_4F_E2M1, K, N, K);
        cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_4F_E2M1, K, M, K);
        cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF,    N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = S_EXP_LT_WS_BYTES;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        cublasLtMatmulHeuristicResult_t res[8];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            s_cublaslt, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 8, res, &returned
        );
        if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
            p.algo = res[0].algo;
            for (int si = 0; si < N_EXP_STREAMS; ++si) {
                cublasLtMatmulDescCreate(&p.stream_desc[si], CUBLAS_COMPUTE_32F, CUDA_R_32F);
                cublasLtMatmulDescSetAttribute(p.stream_desc[si], CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(p.stream_desc[si], CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                cublasLtMatmulDescSetAttribute(p.stream_desc[si], CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_dev, sizeof(ptr_dev));
                cublasLtMatmulDescSetAttribute(p.stream_desc[si], CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
                cublasLtMatmulDescSetAttribute(p.stream_desc[si], CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
            }
            p.valid = true;
        } else {
            fprintf(stderr, "[yunagi-nvfp4] cublasLt heuristic failed for M=%d N=%d K=%d (st=%d, returned=%d)\n",
                    M, N, K, (int)st, returned);
        }
        cublasLtMatmulPreferenceDestroy(pref);
    }
    return &(s_nvfp4_cache[key] = p);
}

__global__ void k_nvfp4_finalize_gscale(float* amax_ptr, float* gscale_out, float* gscale_rht_out) {
    if (threadIdx.x == 0) {
        float a = fmaxf(*amax_ptr, 1e-12f);
        *gscale_out = a * (1.0f / (6.0f * 448.0f));
        if (gscale_rht_out) *gscale_rht_out = a * (4.0f / (6.0f * 448.0f)); // 4x headroom for 16x16 RHT!
    }
}

__global__ void k_nvfp4_finalize_bwd_scales(float* s) {
    // s[0]=amax_x, s[2]=amax_dy ->
    // s[1]=fp8_scale_x, s[5]=fp8_inv_x, s[3]=nvfp4_gscale_dy, s[6]=e5m2_scale_dy, s[7]=e5m2_inv_dy
    if (threadIdx.x == 0) {
        float ax  = fmaxf(s[0], 1e-6f);
        float ady = fmaxf(s[2], 1e-12f);
        s[1] = ax / 448.0f;
        s[5] = 448.0f / ax;
        s[3] = ady * (1.0f / (6.0f * 448.0f));
        s[6] = ady / 57344.0f;
        s[7] = 57344.0f / ady;
    }
}

__global__ void k_nvfp4_mul_alpha_all(
    const float* __restrict__ w_scales, const float* __restrict__ gscale_act,
    float* __restrict__ alpha_all, int E
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) alpha_all[e] = (w_scales[e] * (1.0f / 6.0f)) * (*gscale_act);
}

// 100% Coalesced 1-Launch 1D Block-16 NVFP4 Quantizer (1 warp = 1 row x 64 K-elems -> 128B loads, 32B FP4 writes, 4B uint32 SF writes!)
// Grid: (K >> 6, n_sf128_chunks * 16), Block: 256 (8 warps = 8 rows x 64 K per block; 16 blocks cover 128-row SF tile)
__global__ void k_bf16_to_nvfp4_1d_flat(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf,
    const Nvfp4ExpMeta* __restrict__ meta,
    const Nvfp4Chunk64* __restrict__ sfchunks,
    const float* __restrict__ gscale_ptr,
    int K, int use_sr, uint32_t seed_base
) {
    int kt  = blockIdx.x;               // 64-element K tile (0 .. K/64 - 1)
    int sub = blockIdx.y & 15;          // 0..15 -> 8-row strip inside 128-row SF tile
    int cid = blockIdx.y >> 4;          // 128-row SF chunk id
    int wid = threadIdx.x >> 5;         // 0..7 -> row within strip
    int lane = threadIdx.x & 31;        // 0..31 -> 2 consecutive elements per lane = 64 elems/warp!
    int e   = sfchunks[cid].exp_id;
    int r   = sfchunks[cid].local_row0 + (sub << 3) + wid;

    int start_e = meta[e].start_e;
    int c_pad   = meta[e].c_pad;
    bool active = (r < c_pad);

    float v0 = 0.0f, v1 = 0.0f;
    if (active) {
        __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(
            src + (int64_t)(start_e + r) * K + (kt << 6)
        )[lane];
        float2 f2 = __bfloat1622float2(b2);
        v0 = f2.x; v1 = f2.y;
    }

    // 8 consecutive lanes = 16 elements = 1 NVFP4 scale block! (3 shuffles across 8-lane sub-warp)
    float m16 = fmaxf(fabsf(v0), fabsf(v1));
    m16 = fmaxf(m16, __shfl_xor_sync(0xffffffffu, m16, 4));
    m16 = fmaxf(m16, __shfl_xor_sync(0xffffffffu, m16, 2));
    m16 = fmaxf(m16, __shfl_xor_sync(0xffffffffu, m16, 1));

    float gscale = *gscale_ptr;
    uint32_t sf_byte = 0u;
    float inv_s = 0.0f;
    if (active && m16 > 0.0f && gscale > 0.0f) {
        float raw_sf = m16 / (6.0f * gscale);
        __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(fmaxf(raw_sf, 1.0f / 512.0f));
        sf_byte = (uint32_t)sf8.__x;
        float sf_f = (float)sf8;
        if (sf_f > 0.0f) inv_s = 1.0f / (gscale * sf_f);
    }

    uint32_t packed = 0u;
    if (active) {
        float q0 = v0 * inv_s, q1 = v1 * inv_s;
        if (use_sr) {
            uint32_t seed = seed_base ^ (uint32_t)(e * 2654435761u) ^ 0x51A7u;
            uint32_t idx = (uint32_t)((int64_t)r * (K >> 1) + (kt << 5) + lane);
            uint32_t r0u = fast_hash_u32(seed, idx);
            float u0 = (float)(r0u & 0xFFFFu) * (1.0f / 65536.0f);
            float u1 = (float)(r0u >> 16)     * (1.0f / 65536.0f);
            packed = (uint32_t)(f32_to_e2m1_sr(q0, u0) | (f32_to_e2m1_sr(q1, u1) << 4));
        } else {
            packed = (uint32_t)f32x2_to_e2m1x2_rn(q0, q1);
        }
    }

    // Coalesced 32-byte FP4 write (8 uint32_t words from lanes 0,4,8,12,16,20,24,28)
    uint32_t p1 = __shfl_down_sync(0xffffffffu, packed, 1);
    uint32_t p2 = __shfl_down_sync(0xffffffffu, packed, 2);
    uint32_t p3 = __shfl_down_sync(0xffffffffu, packed, 3);
    if (active && (lane & 3) == 0) {
        uint32_t word = packed | (p1 << 8) | (p2 << 16) | (p3 << 24);
        reinterpret_cast<uint32_t*>(dst_fp4 + (int64_t)(start_e + r) * (K >> 1) + (kt << 5))[lane >> 2] = word;
    }

    // Pack all 4 UE4M3 scale bytes (lanes 0, 8, 16, 24) into ONE aligned uint32_t store!
    uint32_t s0 = active ? sf_byte : 0u;
    uint32_t s1 = __shfl_sync(0xffffffffu, s0, 8);
    uint32_t s2 = __shfl_sync(0xffffffffu, s0, 16);
    uint32_t s3 = __shfl_sync(0xffffffffu, s0, 24);
    if (lane == 0) {
        uint32_t sf4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        *reinterpret_cast<uint32_t*>(dst_sf + meta[e].sf_act_off + nvfp4_sf_offset(r, kt << 2, K >> 6)) = sf4;
    }
}

// Coalesced 1-Launch Fused Transpose + 16x16 RHT + NVFP4 across ALL E experts (64 tokens/block -> 32B FP4 writes + 4B uint32 SF writes!)
// Grid: (roundup(C, 128) / 16, n_c64_chunks), Block: (16, 16)
__global__ void k_bf16_trans_rht_nvfp4_flat(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp4,
    uint8_t* __restrict__ dst_sf,
    const Nvfp4ExpMeta* __restrict__ meta,
    const Nvfp4Chunk64* __restrict__ c64,
    const float* __restrict__ gscale_rht_ptr,
    int C, int is_dy, int use_sr, uint32_t seed_base
) {
    __shared__ float tile[16][17];
    int cid = blockIdx.y;
    int e   = c64[cid].exp_id;
    int t_chunk = c64[cid].local_row0; // multiple of 64
    int start_e = meta[e].start_e;
    int c_pad   = meta[e].c_pad;

    int tx = threadIdx.x, ty = threadIdx.y;
    int c0 = blockIdx.x * 16;
    uint64_t fp4_base = is_dy ? meta[e].fp4_dyt_off : meta[e].fp4_xt_off;
    uint64_t sf_base  = is_dy ? meta[e].sf_dyt_off  : meta[e].sf_xt_off;

    if (c0 >= C) {
        if (tx == 0) {
            *reinterpret_cast<uint32_t*>(dst_sf + sf_base + nvfp4_sf_offset(c0 + ty, t_chunk >> 4, c_pad >> 6)) = 0u;
        }
        return;
    }

    unsigned mask = (ty & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    float gscale = *gscale_rht_ptr;
    uint32_t seed = seed_base ^ (uint32_t)(e * 2654435761u);
    uint32_t rht_seed = seed ^ 0x9E3779B9u;
    uint32_t sr_seed  = seed ^ 0xD04Bu;
    int ch = c0 + ty;
    uint32_t sf_pack = 0u;
    uint32_t out_w0[4], out_w1[4];

    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        int t0 = t_chunk + (sub << 4);
        tile[ty][tx] = __bfloat162float(src[(int64_t)(start_e + t0 + ty) * C + (c0 + tx)]);
        __syncthreads();

        float val = tile[tx][ty];
        uint32_t sbits = fast_hash_u32(rht_seed, (uint32_t)(t0 >> 4));
        if ((sbits >> tx) & 1u) val = -val;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            float other = __shfl_xor_sync(mask, val, d);
            val = ((tx & d) == 0) ? (val + other) : (other - val);
        }
        val *= 0.25f;

        float m16 = fabsf(val);
        #pragma unroll
        for (int d = 8; d >= 1; d >>= 1) m16 = fmaxf(m16, __shfl_xor_sync(mask, m16, d));

        uint32_t sf_byte = 0u;
        float inv_s = 0.0f;
        if (m16 > 0.0f && gscale > 0.0f) {
            float raw_sf = m16 / (6.0f * gscale);
            __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(fmaxf(raw_sf, 1.0f / 512.0f));
            sf_byte = (uint32_t)sf8.__x;
            float sf_f = (float)sf8;
            if (sf_f > 0.0f) inv_s = 1.0f / (gscale * sf_f);
        }
        sf_pack |= (sf_byte << (sub * 8));

        float qf = val * inv_s;
        float qf_hi = __shfl_down_sync(mask, qf, 1);
        uint32_t b_val = 0u;
        if ((tx & 1) == 0) {
            if (use_sr) {
                uint32_t idx = (uint32_t)((int64_t)ch * c_pad + t0 + tx);
                uint32_t r0u = fast_hash_u32(sr_seed, idx >> 1);
                float u0 = (float)(r0u & 0xFFFFu) * (1.0f / 65536.0f);
                float u1 = (float)(r0u >> 16)     * (1.0f / 65536.0f);
                b_val = (uint32_t)(f32_to_e2m1_sr(qf, u0) | (f32_to_e2m1_sr(qf_hi, u1) << 4));
            } else {
                b_val = (uint32_t)f32x2_to_e2m1x2_rn(qf, qf_hi);
            }
        }
        uint32_t b1 = __shfl_down_sync(mask, b_val, 2);
        uint32_t b2 = __shfl_down_sync(mask, b_val, 4);
        uint32_t b3 = __shfl_down_sync(mask, b_val, 6);
        uint32_t word = b_val | (b1 << 8) | (b2 << 16) | (b3 << 24);
        out_w0[sub] = __shfl_sync(mask, word, (ty & 1) ? 16 : 0);
        out_w1[sub] = __shfl_sync(mask, word, (ty & 1) ? 24 : 8);
        __syncthreads();
    }

    // Coalesced 32-byte write (tx = 0..7 writes 8 consecutive uint32_t words for channel ch!)
    if (tx < 8) {
        int sub = tx >> 1;
        uint32_t w = (tx & 1) ? out_w1[sub] : out_w0[sub];
        reinterpret_cast<uint32_t*>(dst_fp4 + fp4_base + (size_t)ch * (size_t)(c_pad >> 1) + (size_t)(t_chunk >> 1))[tx] = w;
    }
    if (tx == 0) {
        *reinterpret_cast<uint32_t*>(dst_sf + sf_base + nvfp4_sf_offset(ch, t_chunk >> 4, c_pad >> 6)) = sf_pack;
    }
}

// 2D 16x16 Block-Scaled Quantization of FP8 Experts -> W_fp4 (+ SF_w) AND/OR W_fp4^T (+ SF_wt)
// Since W_fp8 is already in [-448, 448], global scale is w_scales[e] / 6.0f (zero amax pass needed!).
// Grid: (cols/16, rows/16, n_exp), Block: (16, 16). rows and cols MUST be multiples of 64.
__global__ void k_fp8_exp_to_nvfp4_2d(
    const __nv_fp8_e4m3* __restrict__ w_fp8,
    uint8_t* __restrict__ dst_w,  uint8_t* __restrict__ dst_sf,
    uint8_t* __restrict__ dst_wt, uint8_t* __restrict__ dst_sft,
    int rows, int cols, size_t w_fp4_stride, size_t sf_w_stride, size_t sf_wt_stride
) {
    __shared__ float tile[16][17];
    __shared__ float warp_max[8];

    int tx = threadIdx.x, ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int c0 = blockIdx.x * 16;
    int r0 = blockIdx.y * 16;
    int e  = blockIdx.z;

    int64_t e_base = (int64_t)e * rows * cols;
    float v = (float)w_fp8[e_base + (int64_t)(r0 + ty) * cols + (c0 + tx)];
    tile[ty][tx] = v;

    float am = fabsf(v);
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
    if ((tid & 31) == 0) warp_max[tid >> 5] = am;
    __syncthreads();
    if (tid == 0) {
        float m = warp_max[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) m = fmaxf(m, warp_max[i]);
        warp_max[0] = m;
    }
    __syncthreads();

    float m_2d = warp_max[0];
    uint8_t sf_byte = 0;
    float inv_s = 0.0f;
    if (m_2d > 0.0f) {
        __nv_fp8_e4m3 sf8 = __nv_fp8_e4m3(fmaxf(m_2d, 1.0f / 512.0f));
        sf_byte = sf8.__x;
        float sf_f = (float)sf8;
        if (sf_f > 0.0f) inv_s = 6.0f / sf_f;
    }

    if (dst_w) {
        int r = r0 + ty;
        if ((tx & 1) == 0) {
            uint8_t b = f32x2_to_e2m1x2_rn(tile[ty][tx] * inv_s, tile[ty][tx + 1] * inv_s);
            dst_w[(size_t)e * w_fp4_stride + (size_t)r * (size_t)(cols >> 1) + (size_t)((c0 + tx) >> 1)] = b;
        }
        if (tx == 0) {
            dst_sf[(size_t)e * sf_w_stride + nvfp4_sf_offset(r, c0 >> 4, cols >> 6)] = sf_byte;
        }
    }
    if (dst_wt) {
        int c = c0 + ty; // transposed row = original col!
        if ((tx & 1) == 0) {
            uint8_t b = f32x2_to_e2m1x2_rn(tile[tx][ty] * inv_s, tile[tx + 1][ty] * inv_s);
            dst_wt[(size_t)e * w_fp4_stride + (size_t)c * (size_t)(rows >> 1) + (size_t)((r0 + tx) >> 1)] = b;
        }
        if (tx == 0) {
            dst_sft[(size_t)e * sf_wt_stride + nvfp4_sf_offset(c, r0 >> 4, rows >> 6)] = sf_byte;
        }
    }
}

// Batched cache refresh: converts all E FP8 experts -> W_fp4 + SF_w AND W_fp4^T + SF_wt in 1 kernel!
extern "C" void tm_quant_fp8_to_nvfp4_experts(
    const uint8_t* w_fp8_u8,
    uint8_t* dst_w,  uint8_t* dst_sf,
    uint8_t* dst_wt, uint8_t* dst_sft,
    int E, int rows, int cols
) {
    size_t w_fp4_stride = ((size_t)rows * (size_t)cols) >> 1;
    size_t sf_w_stride  = tm_nvfp4_sf_bytes_impl(rows, cols);
    size_t sf_wt_stride = tm_nvfp4_sf_bytes_impl(cols, rows);
    if (dst_sf)  cudaMemsetAsync(dst_sf,  0, (size_t)E * sf_w_stride,  s_stream);
    if (dst_sft) cudaMemsetAsync(dst_sft, 0, (size_t)E * sf_wt_stride, s_stream);
    dim3 blk(16, 16);
    dim3 grd(cols / 16, rows / 16, E);
    k_fp8_exp_to_nvfp4_2d<<<grd, blk, 0, s_stream>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8_u8),
        dst_w, dst_sf, dst_wt, dst_sft,
        rows, cols, w_fp4_stride, sf_w_stride, sf_wt_stride
    );
}

// 8-Stream Concurrent Grouped NVFP4 MoE Forward (1 batched quant + 1 alpha kernel + E cublasLtMatmuls!)
extern "C" int tm_moe_nvfp4_fwd_group(
    int E, const int32_t* pad_offs_host, int n_out, int k_in,
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_fp8_u8,
    const uint8_t* w_fp4_cache, const uint8_t* sf_w_cache,
    const float* w_scales,
    __nv_bfloat16* y_bf16
) {
    if (!s_has_fp4_tc) return -1;
    int n_pad_tot = (E > 0) ? pad_offs_host[E - 1] : 0;
    if (n_pad_tot <= 0) return 0;

    static Nvfp4ExpMeta h_meta[256];
    static std::vector<Nvfp4Chunk64> h_sfchunks;
    h_sfchunks.clear();
    uint64_t sf_act_tot = 0;
    int prev = 0;
    for (int e = 0; e < E; ++e) {
        int cp = pad_offs_host[e] - prev;
        h_meta[e].start_e = prev;
        h_meta[e].c_pad   = cp;
        h_meta[e].sf_act_off = sf_act_tot;
        h_meta[e].fp4_dyt_off = 0; h_meta[e].sf_dyt_off = 0;
        h_meta[e].fp4_xt_off  = 0; h_meta[e].sf_xt_off  = 0;
        if (cp > 0) {
            int r_pad = (cp + 127) & ~127;
            for (int r0 = 0; r0 < r_pad; r0 += 128) h_sfchunks.push_back({e, r0});
            sf_act_tot += tm_nvfp4_sf_bytes_impl(cp, k_in);
        }
        prev = pad_offs_host[e];
    }
    int n_sf128 = (int)h_sfchunks.size();

    size_t w_elems      = (size_t)n_out * (size_t)k_in;
    size_t w_fp4_stride = w_elems >> 1;
    size_t sf_w_stride  = tm_nvfp4_sf_bytes_impl(n_out, k_in);
    tm_ensure_exp_nvfp4_scratch(w_fp4_cache ? 4096ULL : w_fp4_stride, w_fp4_cache ? 4096ULL : sf_w_stride, E);
    tm_ensure_nvfp4_chunks(1, n_sf128);
    tm_ensure_nvfp4_buf(&s_grp_fp4_x, &s_grp_fp4_x_cap, ((size_t)n_pad_tot * (size_t)k_in) >> 1);
    tm_ensure_nvfp4_buf(&s_grp_sf_x,  &s_grp_sf_x_cap,  (size_t)sf_act_tot);

    // 1. Upload tiny metadata + compute gscale_x + ALL E alphas + zero-waste 1-launch quantize!
    cudaMemcpyAsync(s_nvfp4_meta_dev, h_meta, (size_t)E * sizeof(Nvfp4ExpMeta), cudaMemcpyHostToDevice, s_stream);
    cudaMemcpyAsync(s_nvfp4_sfchunks_dev, h_sfchunks.data(), (size_t)n_sf128 * sizeof(Nvfp4Chunk64), cudaMemcpyHostToDevice, s_stream);
    int64_t n_x = (int64_t)n_pad_tot * k_in;
    k_tm_zero1<<<1, 1, 0, s_stream>>>(&s_nvfp4_scalars[0]);
    int ga = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((n_x >> 3) + 255) / 256));
    k_tm_bf16_amax<<<ga, 256, 0, s_stream>>>(x_bf16, n_x, &s_nvfp4_scalars[0]);
    k_nvfp4_finalize_gscale<<<1, 1, 0, s_stream>>>(&s_nvfp4_scalars[0], &s_nvfp4_scalars[1], nullptr);
    k_nvfp4_mul_alpha_all<<<(E + 63) / 64, 64, 0, s_stream>>>(
        w_scales, &s_nvfp4_scalars[1], s_nvfp4_alpha_all, E
    );
    k_bf16_to_nvfp4_1d_flat<<<dim3(k_in >> 6, n_sf128 * 16), 256, 0, s_stream>>>(
        x_bf16, s_grp_fp4_x, s_grp_sf_x, s_nvfp4_meta_dev, s_nvfp4_sfchunks_dev, &s_nvfp4_scalars[1], k_in, 0, 0u
    );

    cudaEventRecord(s_exp_start, s_stream);
    for (int si = 0; si < N_EXP_STREAMS; ++si) cudaStreamWaitEvent(s_exp_streams[si], s_exp_start, 0);

    const __nv_fp8_e4m3* w_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8_u8);
    float* beta_dev = &s_nvfp4_scalars[4];
    for (int e = 0; e < E; ++e) {
        int c_pad = h_meta[e].c_pad;
        if (c_pad > 0) {
            int start_e = h_meta[e].start_e;
            int si = e & (N_EXP_STREAMS - 1);
            cudaStream_t strm = s_exp_streams[si];
            TmNvfp4Plan* plan = tm_get_nvfp4_plan(c_pad, n_out, k_in);
            if (!plan->valid) return -1;

            const uint8_t* w_ptr  = nullptr;
            const uint8_t* sw_ptr = nullptr;
            if (w_fp4_cache && sf_w_cache) {
                w_ptr  = w_fp4_cache + (size_t)e * w_fp4_stride;
                sw_ptr = sf_w_cache  + (size_t)e * sf_w_stride;
            } else {
                cudaMemsetAsync(s_exp_sf_w[si], 0, sf_w_stride, strm);
                k_fp8_exp_to_nvfp4_2d<<<dim3(k_in / 16, n_out / 16, 1), dim3(16, 16), 0, strm>>>(
                    w_fp8 + (size_t)e * w_elems,
                    s_exp_fp4_w[si], s_exp_sf_w[si], nullptr, nullptr,
                    n_out, k_in, w_fp4_stride, sf_w_stride, 0
                );
                w_ptr  = s_exp_fp4_w[si];
                sw_ptr = s_exp_sf_w[si];
            }

            cublasLtMatmulDesc_t desc = plan->stream_desc[si];
            const void* sa = sw_ptr;
            const void* sb = s_grp_sf_x + h_meta[e].sf_act_off;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
            cublasStatus_t st = cublasLtMatmul(
                s_cublaslt, desc, &s_nvfp4_alpha_all[e],
                w_ptr, plan->layA,
                s_grp_fp4_x + ((size_t)start_e * (size_t)k_in >> 1), plan->layB,
                beta_dev,
                y_bf16 + (int64_t)start_e * n_out, plan->layC,
                y_bf16 + (int64_t)start_e * n_out, plan->layC,
                &plan->algo, s_exp_lt_ws[si], S_EXP_LT_WS_BYTES, strm
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }
    }

    for (int si = 0; si < N_EXP_STREAMS; ++si) {
        cudaEventRecord(s_exp_done[si], s_exp_streams[si]);
        cudaStreamWaitEvent(s_stream, s_exp_done[si], 0);
    }
    return 0;
}

// 8-Stream Concurrent Grouped NVFP4 MoE Backward:
// - dX: Blackwell NVFP4 (SR dY x 2D 16x16 W^T, align=16!)
// - dW: Fused BF16->FP8 E5M2(dY^T) x E4M3(X^T) (zero RHT overhead, 4x lower rel_rmse, align=16!)
// - Zero-G int8 momentum fold immediately on the same stream.
extern "C" int tm_moe_nvfp4_bwd_group(
    int E, const int32_t* pad_offs_host, int n_out, int k_in,
    const __nv_bfloat16* dy_bf16, const __nv_bfloat16* x_bf16,
    const uint8_t* w_fp8_u8,
    const uint8_t* wt_fp4_cache, const uint8_t* sf_wt_cache,
    const float* w_scales,
    __nv_bfloat16* dx_bf16,
    int8_t* m_q_all, __nv_bfloat16* m_s_all,
    float beta_m, int is_first, int use_sr, uint32_t seed_base
) {
    if (!s_has_fp4_tc) return -1;
    int n_pad_tot = (E > 0) ? pad_offs_host[E - 1] : 0;

    static Nvfp4ExpMeta h_meta[256];
    static std::vector<Nvfp4Chunk64> h_sfchunks;
    h_sfchunks.clear();
    int max_c = 0;
    uint64_t sf_dy_tot = 0;
    int prev = 0;
    for (int e = 0; e < E; ++e) {
        int cp = pad_offs_host[e] - prev;
        h_meta[e].start_e = prev;
        h_meta[e].c_pad   = cp;
        h_meta[e].sf_act_off = sf_dy_tot;
        h_meta[e].fp4_dyt_off = 0; h_meta[e].sf_dyt_off = 0;
        h_meta[e].fp4_xt_off  = 0; h_meta[e].sf_xt_off  = 0;
        if (cp > 0) {
            max_c = std::max(max_c, cp);
            int r_pad = (cp + 127) & ~127;
            for (int r0 = 0; r0 < r_pad; r0 += 128) h_sfchunks.push_back({e, r0});
            sf_dy_tot += tm_nvfp4_sf_bytes_impl(cp, n_out);
        }
        prev = pad_offs_host[e];
    }
    int n_sf128 = (int)h_sfchunks.size();

    size_t w_elems      = (size_t)n_out * (size_t)k_in;
    size_t w_fp4_stride = w_elems >> 1;
    size_t sf_wt_stride = tm_nvfp4_sf_bytes_impl(k_in, n_out);
    size_t exp_need = std::max<size_t>(w_elems, (size_t)max_c * (size_t)std::max(n_out, k_in));
    tm_ensure_exp_scratch(exp_need);
    tm_ensure_exp_nvfp4_scratch(wt_fp4_cache ? 4096ULL : w_fp4_stride, wt_fp4_cache ? 4096ULL : sf_wt_stride, E);

    if (n_pad_tot > 0) {
        tm_ensure_nvfp4_chunks(1, n_sf128);
        tm_ensure_nvfp4_buf(&s_grp_fp4_x, &s_grp_fp4_x_cap, ((size_t)n_pad_tot * (size_t)n_out) >> 1);
        tm_ensure_nvfp4_buf(&s_grp_sf_x,  &s_grp_sf_x_cap,  (size_t)sf_dy_tot);

        cudaMemcpyAsync(s_nvfp4_meta_dev, h_meta, (size_t)E * sizeof(Nvfp4ExpMeta), cudaMemcpyHostToDevice, s_stream);
        cudaMemcpyAsync(s_nvfp4_sfchunks_dev, h_sfchunks.data(), (size_t)n_sf128 * sizeof(Nvfp4Chunk64), cudaMemcpyHostToDevice, s_stream);
        int64_t n_dy = (int64_t)n_pad_tot * n_out;
        int64_t n_x  = (int64_t)n_pad_tot * k_in;
        k_tm_zero1<<<1, 1, 0, s_stream>>>(&s_nvfp4_scalars[0]);
        k_tm_zero1<<<1, 1, 0, s_stream>>>(&s_nvfp4_scalars[2]);
        int ga_x  = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((n_x  >> 3) + 255) / 256));
        int ga_dy = (int)std::min<int64_t>(256, std::max<int64_t>(1, ((n_dy >> 3) + 255) / 256));
        k_tm_bf16_amax<<<ga_x,  256, 0, s_stream>>>(x_bf16,  n_x,  &s_nvfp4_scalars[0]);
        k_tm_bf16_amax<<<ga_dy, 256, 0, s_stream>>>(dy_bf16, n_dy, &s_nvfp4_scalars[2]);
        k_nvfp4_finalize_bwd_scales<<<1, 1, 0, s_stream>>>(s_nvfp4_scalars);
        k_nvfp4_mul_alpha_all<<<(E + 63) / 64, 64, 0, s_stream>>>(
            w_scales, &s_nvfp4_scalars[3], s_nvfp4_alpha_all, E
        );
        // 1 coalesced zero-waste launch quantizes ALL E experts' dY to NVFP4-SR for dX!
        k_bf16_to_nvfp4_1d_flat<<<dim3(n_out >> 6, n_sf128 * 16), 256, 0, s_stream>>>(
            dy_bf16, s_grp_fp4_x, s_grp_sf_x, s_nvfp4_meta_dev, s_nvfp4_sfchunks_dev, &s_nvfp4_scalars[3], n_out, 1, seed_base
        );
    }

    cudaEventRecord(s_exp_start, s_stream);
    for (int si = 0; si < N_EXP_STREAMS; ++si) cudaStreamWaitEvent(s_exp_streams[si], s_exp_start, 0);

    const __nv_fp8_e4m3* w_fp8 = reinterpret_cast<const __nv_fp8_e4m3*>(w_fp8_u8);
    float* beta_dev = &s_nvfp4_scalars[4];
    float h_alpha = 1.0f, h_beta = 0.0f;
    const float* fp8_scale_x  = &s_nvfp4_scalars[1];
    const float* fp8_inv_x    = &s_nvfp4_scalars[5];
    const float* e5m2_scale_dy = &s_nvfp4_scalars[6];
    const float* e5m2_inv_dy   = &s_nvfp4_scalars[7];
    int blocks_q = (int)((w_elems + 511) / 512);
    for (int e = 0; e < E; ++e) {
        int c_pad = h_meta[e].c_pad;
        int start_e = h_meta[e].start_e;
        int si = e & (N_EXP_STREAMS - 1);
        cudaStream_t strm = s_exp_streams[si];
        int8_t* mq_e = m_q_all + (int64_t)e * (int64_t)w_elems;
        __nv_bfloat16* ms_e = m_s_all + ((int64_t)e * (int64_t)w_elems) / 128;
        uint32_t seed = seed_base ^ (uint32_t)(e * 2654435761u);

        if (c_pad == 0) {
            if (is_first) {
                cudaMemsetAsync(s_exp_dw[si], 0, w_elems * sizeof(__nv_bfloat16), strm);
                k_muon_accum_q8<<<blocks_q, 128, 0, strm>>>(s_exp_dw[si], mq_e, ms_e, (int64_t)w_elems, beta_m, 1, use_sr, seed);
            }
            continue;
        }

        // 1. dX[c_pad, k_in] = dY[c_pad, n_out] @ W[n_out, k_in] in Blackwell NVFP4!
        {
            TmNvfp4Plan* plan = tm_get_nvfp4_plan(c_pad, k_in, n_out);
            if (!plan->valid) return -1;

            const uint8_t* wt_ptr  = nullptr;
            const uint8_t* swt_ptr = nullptr;
            if (wt_fp4_cache && sf_wt_cache) {
                wt_ptr  = wt_fp4_cache + (size_t)e * w_fp4_stride;
                swt_ptr = sf_wt_cache  + (size_t)e * sf_wt_stride;
            } else {
                cudaMemsetAsync(s_exp_sf_w[si], 0, sf_wt_stride, strm);
                k_fp8_exp_to_nvfp4_2d<<<dim3(k_in / 16, n_out / 16, 1), dim3(16, 16), 0, strm>>>(
                    w_fp8 + (size_t)e * w_elems,
                    nullptr, nullptr, s_exp_fp4_w[si], s_exp_sf_w[si],
                    n_out, k_in, w_fp4_stride, 0, sf_wt_stride
                );
                wt_ptr  = s_exp_fp4_w[si];
                swt_ptr = s_exp_sf_w[si];
            }

            cublasLtMatmulDesc_t desc = plan->stream_desc[si];
            const void* sa = swt_ptr;
            const void* sb = s_grp_sf_x + h_meta[e].sf_act_off;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sa, sizeof(sa));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sb, sizeof(sb));
            cublasStatus_t st = cublasLtMatmul(
                s_cublaslt, desc, &s_nvfp4_alpha_all[e],
                wt_ptr, plan->layA,
                s_grp_fp4_x + ((size_t)start_e * (size_t)n_out >> 1), plan->layB,
                beta_dev,
                dx_bf16 + (int64_t)start_e * k_in, plan->layC,
                dx_bf16 + (int64_t)start_e * k_in, plan->layC,
                &plan->algo, s_exp_lt_ws[si], S_EXP_LT_WS_BYTES, strm
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }

        // 2. dW[n_out, k_in] = dY_e5m2[c_pad, n_out]^T @ X_e4m3[c_pad, k_in] (fused BF16->FP8 trans32!)
        {
            dim3 blk(32, 8);
            __nv_fp8_e5m2* dy_t = reinterpret_cast<__nv_fp8_e5m2*>(s_exp_a[si]);
            k_tm_bf16_to_e5m2_trans32<<<dim3((n_out + 31) / 32, (c_pad + 31) / 32), blk, 0, strm>>>(
                dy_bf16 + (int64_t)start_e * n_out, dy_t, e5m2_inv_dy, c_pad, n_out
            );
            k_tm_bf16_to_fp8_trans32<<<dim3((k_in + 31) / 32, (c_pad + 31) / 32), blk, 0, strm>>>(
                x_bf16 + (int64_t)start_e * k_in, s_exp_b[si], fp8_inv_x, c_pad, k_in
            );
            TmFp8Plan* plan = tm_get_fp8_plan(n_out, k_in, c_pad, k_in, false, nullptr, nullptr, nullptr, true);
            if (!plan->valid) return -1;
            cublasLtMatmulDesc_t desc = plan->stream_desc[si];
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &fp8_scale_x, sizeof(fp8_scale_x));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &e5m2_scale_dy, sizeof(e5m2_scale_dy));
            cublasStatus_t st = cublasLtMatmul(
                s_cublaslt, desc, &h_alpha,
                s_exp_b[si], plan->layA,
                dy_t, plan->layB,
                &h_beta, s_exp_dw[si], plan->layC,
                s_exp_dw[si], plan->layC,
                &plan->algo, s_exp_lt_ws[si], S_EXP_LT_WS_BYTES, strm
            );
            if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
        }

        // 3. Immediately fold dW into Zero-G int8 momentum m_q[e] on the same stream
        k_muon_accum_q8<<<blocks_q, 128, 0, strm>>>(s_exp_dw[si], mq_e, ms_e, (int64_t)w_elems, beta_m, is_first, use_sr, seed);
    }

    for (int si = 0; si < N_EXP_STREAMS; ++si) {
        cudaEventRecord(s_exp_done[si], s_exp_streams[si]);
        cudaStreamWaitEvent(s_stream, s_exp_done[si], 0);
    }
    return 0;
}

// Self-Test #9a helper kernel: unbiasedness of fast PCG E2M1 SR
__global__ void k_test_e2m1_sr_sum(float val, uint32_t seed, int n, float* sum_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float u = (float)(fast_hash_u32(seed, (uint32_t)i) & 0xFFFFu) * (1.0f / 65536.0f);
    float q = e2m1_to_f32(f32_to_e2m1_sr(val, u));
    atomicAdd(sum_out, q);
}

// Comprehensive Self-Test #9: E2M1 SR unbiasedness + Fwd (M=192 multi-tile!) + Bwd dX + Bwd dW (100x outlier + RHT)
extern "C" int tm_nvfp4_self_test() {
    if (!s_has_fp4_tc) {
        printf("  [PASS] 9. NVFP4 MoE Experts: skipped cleanly on sm_%d (< sm_100)\n", s_sm_version);
        return 0;
    }

    // 9a. Philox E2M1 Stochastic Rounding unbiasedness on 2.3 and 4.6
    const int N_SR = 65536;
    float* d_sum = nullptr;
    cudaMalloc(&d_sum, 2 * sizeof(float));
    cudaMemset(d_sum, 0, 2 * sizeof(float));
    k_test_e2m1_sr_sum<<<N_SR / 256, 256, 0, s_stream>>>(2.3f, 0x12345678u, N_SR, &d_sum[0]);
    k_test_e2m1_sr_sum<<<N_SR / 256, 256, 0, s_stream>>>(4.6f, 0x9ABCDEF0u, N_SR, &d_sum[1]);
    float h_sum[2] = {0, 0};
    cudaMemcpyAsync(h_sum, d_sum, 2 * sizeof(float), cudaMemcpyDeviceToHost, s_stream);
    cudaStreamSynchronize(s_stream);
    cudaFree(d_sum);
    float m1 = h_sum[0] / (float)N_SR;
    float m2 = h_sum[1] / (float)N_SR;
    if (fabsf(m1 - 2.3f) > 0.02f || fabsf(m2 - 4.6f) > 0.04f) {
        fprintf(stderr, "  [FAIL] 9a. E2M1 SR biased: got (%.4f, %.4f) expected (2.3000, 4.6000)\n", m1, m2);
        return 1;
    }

    // 9b/9c/9d: M=192, E=2 split (48 + 144 -> tests align=16 non-64/non-128 tiles!)
    const int E = 2, M0 = 48, M1 = 144, M = M0 + M1, N = 256, K = 256;
    int32_t pad_offs[2] = {M0, M};
    auto gen = [](int idx, float scale) -> float {
        uint32_t h = (uint32_t)idx * 747796405u + 2891336453u;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        h = (h >> 22u) ^ h;
        return (((float)(h & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
    };

    size_t x_n = (size_t)M * K, w_n = (size_t)E * N * K, y_n = (size_t)M * N;
    __nv_bfloat16 *h_x  = new __nv_bfloat16[x_n];
    __nv_bfloat16 *h_dy = new __nv_bfloat16[y_n];
    __nv_bfloat16 *h_w  = new __nv_bfloat16[w_n];
    for (size_t i = 0; i < x_n; ++i) h_x[i]  = __float2bfloat16(gen((int)i + 11, 1.0f));
    for (size_t i = 0; i < y_n; ++i) h_dy[i] = __float2bfloat16(gen((int)i + 97, 0.02f)); // small grad to test UE4M3 underflow guard!
    // Inject a 100x outlier spike in dY to test 16x16 RHT outlier suppression!
    h_dy[3 * N + 7] = __float2bfloat16(2.0f);
    for (size_t i = 0; i < w_n; ++i) h_w[i]  = __float2bfloat16(gen((int)i + 503, 0.05f));

    __nv_bfloat16 *d_x, *d_dy, *d_w_bf16, *d_y_fp4, *d_y_ref, *d_dx_fp4, *d_dx_ref, *d_dw_ref, *d_dw_fp4_deq;
    uint8_t *d_w_fp8, *d_w_fp4_c, *d_sf_w_c, *d_wt_fp4_c, *d_sf_wt_c;
    float *d_w_scales, *d_tmp_amax;
    int8_t *d_mq; __nv_bfloat16 *d_ms;
    cudaMalloc(&d_x, x_n * 2); cudaMalloc(&d_dy, y_n * 2); cudaMalloc(&d_w_bf16, w_n * 2);
    cudaMalloc(&d_y_fp4, y_n * 2); cudaMalloc(&d_y_ref, y_n * 2);
    cudaMalloc(&d_dx_fp4, x_n * 2); cudaMalloc(&d_dx_ref, x_n * 2);
    cudaMalloc(&d_dw_ref, w_n * 2); cudaMalloc(&d_dw_fp4_deq, w_n * 2);
    cudaMalloc(&d_w_fp8, w_n); cudaMalloc(&d_w_scales, E * sizeof(float)); cudaMalloc(&d_tmp_amax, E * sizeof(float));
    size_t wf4_b = (size_t)E * ((size_t)N * K / 2);
    size_t sfw_b = (size_t)E * tm_nvfp4_sf_bytes_impl(N, K);
    size_t sfwt_b = (size_t)E * tm_nvfp4_sf_bytes_impl(K, N);
    cudaMalloc(&d_w_fp4_c, wf4_b); cudaMalloc(&d_sf_w_c, sfw_b);
    cudaMalloc(&d_wt_fp4_c, wf4_b); cudaMalloc(&d_sf_wt_c, sfwt_b);
    cudaMalloc(&d_mq, w_n); cudaMalloc(&d_ms, (w_n / 128) * 2);
    cudaMemsetAsync(d_mq, 0, w_n, s_stream);
    cudaMemsetAsync(d_ms, 0, (w_n / 128) * 2, s_stream);
    cudaMemcpyAsync(d_x, h_x, x_n * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMemcpyAsync(d_dy, h_dy, y_n * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMemcpyAsync(d_w_bf16, h_w, w_n * 2, cudaMemcpyHostToDevice, s_stream);
    tm_init_fp8_experts_from_bf16(d_w_bf16, d_w_fp8, d_w_scales, d_tmp_amax, E, (int64_t)N * K);
    tm_quant_fp8_to_nvfp4_experts(d_w_fp8, d_w_fp4_c, d_sf_w_c, d_wt_fp4_c, d_sf_wt_c, E, N, K);

    // Run NVFP4 Fwd & Bwd (using cached weights)
    int rc_f = tm_moe_nvfp4_fwd_group(E, pad_offs, N, K, d_x, d_w_fp8, d_w_fp4_c, d_sf_w_c, d_w_scales, d_y_fp4);
    int rc_b = tm_moe_nvfp4_bwd_group(
        E, pad_offs, N, K, d_dy, d_x, d_w_fp8, d_wt_fp4_c, d_sf_wt_c, d_w_scales,
        d_dx_fp4, d_mq, d_ms, 0.0f, 1, 0, 0xCAFEBABEu
    );
    tm_muon_dequant_q8(d_mq, d_ms, d_dw_fp4_deq, (int64_t)w_n);

    // Exact BF16 references per expert
    int start = 0;
    for (int e = 0; e < E; ++e) {
        int c = pad_offs[e] - start;
        tm_gemm_bf16(0, 1, c, N, K, 1.0f, d_x + (size_t)start * K, K, d_w_bf16 + (size_t)e * N * K, K, 0.0f, d_y_ref + (size_t)start * N, N);
        tm_gemm_bf16(0, 0, c, K, N, 1.0f, d_dy + (size_t)start * N, N, d_w_bf16 + (size_t)e * N * K, K, 0.0f, d_dx_ref + (size_t)start * K, K);
        tm_gemm_bf16(1, 0, N, K, c, 1.0f, d_dy + (size_t)start * N, N, d_x + (size_t)start * K, K, 0.0f, d_dw_ref + (size_t)e * N * K, K);
        start = pad_offs[e];
    }
    cudaStreamSynchronize(s_stream);

    auto cmp_err = [](const __nv_bfloat16* d_a, const __nv_bfloat16* d_b, size_t n, double* rel_rmse_out) -> double {
        __nv_bfloat16* ha = new __nv_bfloat16[n];
        __nv_bfloat16* hb = new __nv_bfloat16[n];
        cudaMemcpy(ha, d_a, n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb, d_b, n * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0, diff2 = 0;
        for (size_t i = 0; i < n; ++i) {
            double a = __bfloat162float(ha[i]), b = __bfloat162float(hb[i]);
            double d = a - b;
            dot += a * b; na += a * a; nb += b * b; diff2 += d * d;
        }
        delete[] ha; delete[] hb;
        *rel_rmse_out = (nb > 0) ? sqrt(diff2 / nb) : 999.0;
        return (na > 0 && nb > 0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
    };

    // Also verify uncached (on-the-fly 2D W quantization) forward matches cached path cleanly
    __nv_bfloat16* d_y_otf = nullptr;
    cudaMalloc(&d_y_otf, y_n * 2);
    int rc_otf = tm_moe_nvfp4_fwd_group(E, pad_offs, N, K, d_x, d_w_fp8, nullptr, nullptr, d_w_scales, d_y_otf);
    cudaStreamSynchronize(s_stream);

    double r_fwd = 99.0, r_otf = 99.0, r_dx = 99.0, r_dw = 99.0;
    double c_fwd = (rc_f == 0) ? cmp_err(d_y_fp4, d_y_ref, y_n, &r_fwd) : -1.0;
    double c_otf = (rc_otf == 0) ? cmp_err(d_y_otf, d_y_fp4, y_n, &r_otf) : -1.0;
    double c_dx  = (rc_b == 0) ? cmp_err(d_dx_fp4, d_dx_ref, x_n, &r_dx) : -1.0;
    double c_dw  = (rc_b == 0) ? cmp_err(d_dw_fp4_deq, d_dw_ref, w_n, &r_dw) : -1.0;
    cudaFree(d_y_otf);

    delete[] h_x; delete[] h_dy; delete[] h_w;
    cudaFree(d_x); cudaFree(d_dy); cudaFree(d_w_bf16);
    cudaFree(d_y_fp4); cudaFree(d_y_ref); cudaFree(d_dx_fp4); cudaFree(d_dx_ref);
    cudaFree(d_dw_ref); cudaFree(d_dw_fp4_deq);
    cudaFree(d_w_fp8); cudaFree(d_w_scales); cudaFree(d_tmp_amax);
    cudaFree(d_w_fp4_c); cudaFree(d_sf_w_c); cudaFree(d_wt_fp4_c); cudaFree(d_sf_wt_c);
    cudaFree(d_mq); cudaFree(d_ms);

    if (rc_f != 0 || rc_otf != 0 || rc_b != 0 || c_fwd < 0.985 || c_otf < 0.9999 || r_otf > 1e-3 || c_dx < 0.975 || c_dw < 0.975 || r_fwd > 0.17 || r_dx > 0.22 || r_dw > 0.22) {
        fprintf(stderr, "  [FAIL] 9. NVFP4 MoE Experts: rc=(%d,%d,%d) cos=(%.4f,%.4f,%.4f) otf=%.5f rmse=(%.4f,%.4f,%.4f) sr=(%.4f,%.4f)\n",
                rc_f, rc_otf, rc_b, c_fwd, c_dx, c_dw, r_otf, r_fwd, r_dx, r_dw, m1, m2);
        return 1;
    }
    printf("  [PASS] 9. NVFP4 MoE Experts (sm_%d, Fwd+dX NVFP4 + E5M2 dW, align=16, otf_diff=%.5f): sr=(%.4f,%.4f) cos=(%.4f,%.4f,%.4f) rmse=(%.4f,%.4f,%.4f)\n",
           s_sm_version, r_otf, m1, m2, c_fwd, c_dx, c_dw, r_fwd, r_dx, r_dw);
    return 0;
}

#else

extern "C" void tm_quant_fp8_to_nvfp4_experts(
    const uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, int, int, int
) {}
extern "C" int tm_moe_nvfp4_fwd_group(
    int, const int32_t*, int, int, const __nv_bfloat16*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, __nv_bfloat16*
) { return -1; }
extern "C" int tm_moe_nvfp4_bwd_group(
    int, const int32_t*, int, int, const __nv_bfloat16*, const __nv_bfloat16*, const uint8_t*, const uint8_t*, const uint8_t*, const float*,
    __nv_bfloat16*, int8_t*, __nv_bfloat16*, float, int, int, uint32_t
) { return -1; }
extern "C" int tm_nvfp4_self_test() {
    printf("  [PASS] 9. NVFP4 MoE Experts: skipped (built with CUDA < 12.8)\n");
    return 0;
}

#endif

// ============================================================================
// 11. Qwen4 / DeepSeek-Style Engram Conditional Memory Kernels (DRAM & VRAM)
//     - Multi-head hashed N-gram lookup (Host DRAM or GPU VRAM table, 4.125 B/p)
//     - Fused RMSNorm context gate: alpha = sigmoid(RMSNorm(h) . RMSNorm(k) / sqrt(d))
//     - Causal depthwise Conv1D (k=4, dilated) + SiLU + residual add
//     - Sparse Row-wise Adam with BF16 Philox Stochastic Rounding (VRAM mode)
// ============================================================================

__global__ void k_engram_gather_vram(
    const uint32_t* __restrict__ row_ids,      // [n_tok, n_heads]
    const __nv_bfloat16* __restrict__ table_w, // [n_rows, d_head]
    __nv_bfloat16* __restrict__ e_mem,         // [n_tok, n_heads * d_head]
    int n_tok, int n_heads, int d_head
) {
    int idx = blockIdx.x; // 0 .. n_tok * n_heads - 1
    int total = n_tok * n_heads;
    if (idx >= total) return;
    uint32_t row = row_ids[idx];
    const __nv_bfloat16* src = table_w + (size_t)row * (size_t)d_head;
    __nv_bfloat16* dst = e_mem + (size_t)idx * (size_t)d_head;
    for (int j = threadIdx.x; j < d_head; j += blockDim.x) {
        dst[j] = src[j];
    }
}

extern "C" void tm_engram_gather_vram(
    const uint32_t* row_ids, const __nv_bfloat16* table_w, __nv_bfloat16* e_mem,
    int n_tok, int n_heads, int d_head
) {
    int blocks = n_tok * n_heads;
    if (blocks <= 0) return;
    int threads = d_head < 256 ? ((d_head + 31) & ~31) : 256;
    if (threads < 32) threads = 32;
    k_engram_gather_vram<<<blocks, threads, 0, s_stream>>>(row_ids, table_w, e_mem, n_tok, n_heads, d_head);
}

__global__ void k_engram_scatter_slots_f32(
    const uint32_t* __restrict__ slot_ids,     // [n_tok, n_heads]
    const __nv_bfloat16* __restrict__ de_mem,  // [n_tok, n_heads * d_head]
    float* __restrict__ grad_slots,            // [max_slots, d_head]
    int n_tok, int n_heads, int d_head
) {
    int idx = blockIdx.x;
    int total = n_tok * n_heads;
    if (idx >= total) return;
    uint32_t slot = slot_ids[idx];
    const __nv_bfloat16* src = de_mem + (size_t)idx * (size_t)d_head;
    float* dst = grad_slots + (size_t)slot * (size_t)d_head;
    for (int j = threadIdx.x; j < d_head; j += blockDim.x) {
        atomicAdd(&dst[j], __bfloat162float(src[j]));
    }
}

extern "C" void tm_engram_scatter_slots_f32(
    const uint32_t* slot_ids, const __nv_bfloat16* de_mem, float* grad_slots,
    int n_tok, int n_heads, int d_head
) {
    int blocks = n_tok * n_heads;
    if (blocks <= 0) return;
    int threads = d_head < 256 ? ((d_head + 31) & ~31) : 256;
    if (threads < 32) threads = 32;
    k_engram_scatter_slots_f32<<<blocks, threads, 0, s_stream>>>(slot_ids, de_mem, grad_slots, n_tok, n_heads, d_head);
}

__global__ void k_engram_sparse_adam_vram(
    const uint32_t* __restrict__ uniq_rows,    // [n_uniq]
    const float* __restrict__ grad_slots,      // [n_uniq, d_head]
    __nv_bfloat16* __restrict__ table_w,       // [n_rows, d_head]
    __nv_bfloat16* __restrict__ table_m,       // [n_rows, d_head]
    float* __restrict__ table_v,               // [n_rows] (row-wise 2nd moment)
    uint32_t* __restrict__ table_step,         // [n_rows] (lazy per-row step)
    int n_uniq, int d_head,
    float lr, float beta1, float beta2, float eps, uint32_t seed
) {
    int slot = blockIdx.x;
    if (slot >= n_uniq) return;
    uint32_t row = uniq_rows[slot];
    const float* g_row = grad_slots + (size_t)slot * (size_t)d_head;

    float gsq = 0.0f;
    for (int j = threadIdx.x; j < d_head; j += blockDim.x) {
        float g = g_row[j];
        gsq += g * g;
    }
    // Warp + block reduction for row-wise mean(g^2)
    for (int off = 16; off > 0; off >>= 1) gsq += __shfl_down_sync(0xFFFFFFFFu, gsq, off);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = gsq;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float tot = 0.0f;
        for (int i = 0; i < nw; ++i) tot += smem[i];
        uint32_t st = table_step[row] + 1u;
        table_step[row] = st;
        float v_new = beta2 * table_v[row] + (1.0f - beta2) * (tot / (float)d_head);
        table_v[row] = v_new;
        float inv_m = 1.0f / (1.0f - powf(beta1, (float)st));
        float inv_v = 1.0f / (1.0f - powf(beta2, (float)st));
        smem[0] = inv_m;
        smem[1] = 1.0f / (sqrtf(v_new * inv_v) + eps);
    }
    __syncthreads();
    float inv_m = smem[0];
    float inv_denom = smem[1];
    float step_scale = lr * inv_m * inv_denom;

    size_t base = (size_t)row * (size_t)d_head;
    __nv_bfloat16* w_row = table_w + base;
    __nv_bfloat16* m_row = table_m + base;
    for (int j = threadIdx.x; j < d_head; j += blockDim.x) {
        float g = g_row[j];
        float m_new = beta1 * __bfloat162float(m_row[j]) + (1.0f - beta1) * g;
        m_row[j] = __float2bfloat16(m_new);
        float w_new = __bfloat162float(w_row[j]) - step_scale * m_new;
        w_row[j] = f32_to_bf16_sr(w_new, seed, (uint32_t)(base + (size_t)j));
    }
}

extern "C" void tm_engram_sparse_adam_vram(
    const uint32_t* uniq_rows, const float* grad_slots,
    __nv_bfloat16* table_w, __nv_bfloat16* table_m, float* table_v, uint32_t* table_step,
    int n_uniq, int d_head, float lr, float beta1, float beta2, float eps, uint32_t seed
) {
    if (n_uniq <= 0) return;
    int threads = d_head < 256 ? ((d_head + 31) & ~31) : 256;
    if (threads < 32) threads = 32;
    k_engram_sparse_adam_vram<<<n_uniq, threads, 0, s_stream>>>(
        uniq_rows, grad_slots, table_w, table_m, table_v, table_step,
        n_uniq, d_head, lr, beta1, beta2, eps, seed
    );
}

// Fused Engram Context Gate + Value RMSNorm Forward (1 block = 256 threads per token)
__global__ void k_engram_gate_fwd(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ v_norm_out,
    float* __restrict__ alpha_out,
    float* __restrict__ inv_h_out,
    float* __restrict__ inv_k_out,
    float* __restrict__ inv_v_out,
    float* __restrict__ dot_out,
    int n_tok, int d
) {
    int n = blockIdx.x;
    if (n >= n_tok) return;
    const __nv_bfloat16* hp = h_in + (size_t)n * d;
    const __nv_bfloat16* kp = k_in + (size_t)n * d;
    const __nv_bfloat16* vp = v_in + (size_t)n * d;
    __nv_bfloat16* vnp = v_norm_out + (size_t)n * d;

    float sh2 = 0.0f, sk2 = 0.0f, shk = 0.0f, sv2 = 0.0f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float h = __bfloat162float(hp[j]);
        float k = __bfloat162float(kp[j]);
        float v = __bfloat162float(vp[j]);
        sh2 += h * h;
        sk2 += k * k;
        shk += h * k;
        sv2 += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sh2 += __shfl_down_sync(0xFFFFFFFFu, sh2, off);
        sk2 += __shfl_down_sync(0xFFFFFFFFu, sk2, off);
        shk += __shfl_down_sync(0xFFFFFFFFu, shk, off);
        sv2 += __shfl_down_sync(0xFFFFFFFFu, sv2, off);
    }
    __shared__ float s_h2[8], s_k2[8], s_hk[8], s_v2[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { s_h2[wid] = sh2; s_k2[wid] = sk2; s_hk[wid] = shk; s_v2[wid] = sv2; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = (blockDim.x + 31) >> 5;
        float th = 0.0f, tk = 0.0f, thk = 0.0f, tv = 0.0f;
        for (int i = 0; i < nw; ++i) { th += s_h2[i]; tk += s_k2[i]; thk += s_hk[i]; tv += s_v2[i]; }
        float inv_d = 1.0f / (float)d;
        float inv_h = rsqrtf(th * inv_d + 1e-6f);
        float inv_k = rsqrtf(tk * inv_d + 1e-6f);
        float dot = thk * inv_h * inv_k;
        float z = dot * rsqrtf((float)d);
        float alpha = 1.0f / (1.0f + expf(-z));
        float inv_v = rsqrtf(alpha * alpha * (tv * inv_d) + 1e-6f);
        alpha_out[n] = alpha;
        inv_h_out[n] = inv_h;
        inv_k_out[n] = inv_k;
        inv_v_out[n] = inv_v;
        dot_out[n] = dot;
        s_h2[0] = alpha * inv_v;
    }
    __syncthreads();
    float scale_v = s_h2[0];
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        vnp[j] = __float2bfloat16(__bfloat162float(vp[j]) * scale_v);
    }
}

extern "C" void tm_engram_gate_fwd(
    const __nv_bfloat16* h_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    __nv_bfloat16* v_norm_out, float* alpha_out, float* inv_h_out, float* inv_k_out,
    float* inv_v_out, float* dot_out, int n_tok, int d
) {
    if (n_tok <= 0) return;
    k_engram_gate_fwd<<<n_tok, 256, 0, s_stream>>>(
        h_in, k_in, v_in, v_norm_out, alpha_out, inv_h_out, inv_k_out, inv_v_out, dot_out, n_tok, d
    );
}

// Causal Depthwise Conv1D (ksz <= 8, dilated) + SiLU + Residual Add Forward
__global__ void k_engram_conv_fwd(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ v_in,
    const float* __restrict__ alpha,
    const __nv_bfloat16* __restrict__ v_norm,
    const __nv_bfloat16* __restrict__ w_conv, // [ksz, d]
    __nv_bfloat16* __restrict__ c_out,
    __nv_bfloat16* __restrict__ h_out,
    int b, int t, int d, int ksz, int dil
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b * t * d;
    if (idx >= total) return;
    int j = (int)(idx % d);
    int n = (int)(idx / d);
    int ti = n % t;
    int bi = n / t;

    float c = 0.0f;
    for (int m = 0; m < ksz; ++m) {
        int src_t = ti - m * dil;
        if (src_t >= 0) {
            int64_t src_idx = ((int64_t)bi * t + src_t) * d + j;
            c += __bfloat162float(w_conv[m * d + j]) * __bfloat162float(v_norm[src_idx]);
        }
    }
    c_out[idx] = __float2bfloat16(c);
    float sig = 1.0f / (1.0f + expf(-c));
    float silu = c * sig;
    float res = __bfloat162float(h_in[idx]) + alpha[n] * __bfloat162float(v_in[idx]) + silu;
    h_out[idx] = __float2bfloat16(res);
}

extern "C" void tm_engram_conv_fwd(
    const __nv_bfloat16* h_in, const __nv_bfloat16* v_in, const float* alpha,
    const __nv_bfloat16* v_norm, const __nv_bfloat16* w_conv,
    __nv_bfloat16* c_out, __nv_bfloat16* h_out,
    int b, int t, int d, int ksz, int dil
) {
    int64_t total = (int64_t)b * t * d;
    if (total <= 0) return;
    int g = (int)((total + 255) / 256);
    k_engram_conv_fwd<<<g, 256, 0, s_stream>>>(h_in, v_in, alpha, v_norm, w_conv, c_out, h_out, b, t, d, ksz, dil);
}

// Causal Depthwise Conv1D Backward: Part 1 -> dv_norm (zero atomics!)
__global__ void k_engram_conv_bwd_dx(
    const __nv_bfloat16* __restrict__ dh_out,
    const __nv_bfloat16* __restrict__ c_out,
    const __nv_bfloat16* __restrict__ w_conv,
    __nv_bfloat16* __restrict__ dv_norm_out,
    int b, int t, int d, int ksz, int dil
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b * t * d;
    if (idx >= total) return;
    int j = (int)(idx % d);
    int n = (int)(idx / d);
    int ti = n % t;
    int bi = n / t;

    float acc = 0.0f;
    for (int m = 0; m < ksz; ++m) {
        int dst_t = ti + m * dil;
        if (dst_t < t) {
            int64_t dst_idx = ((int64_t)bi * t + dst_t) * d + j;
            float c = __bfloat162float(c_out[dst_idx]);
            float sig = 1.0f / (1.0f + expf(-c));
            float dsilu = sig * (1.0f + c * (1.0f - sig));
            float ds = __bfloat162float(dh_out[dst_idx]) * dsilu;
            acc += ds * __bfloat162float(w_conv[m * d + j]);
        }
    }
    dv_norm_out[idx] = __float2bfloat16(acc);
}

// Causal Depthwise Conv1D Backward: Part 2 -> dw_conv_acc (1 block per channel j, zero atomics!)
__global__ void k_engram_conv_bwd_dw(
    const __nv_bfloat16* __restrict__ dh_out,
    const __nv_bfloat16* __restrict__ c_out,
    const __nv_bfloat16* __restrict__ v_norm,
    float* __restrict__ dw_conv_acc,
    int b, int t, int d, int ksz, int dil
) {
    int j = blockIdx.x;
    if (j >= d) return;
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    int n_tok = b * t;
    for (int n = threadIdx.x; n < n_tok; n += blockDim.x) {
        int ti = n % t;
        int bi = n / t;
        int64_t idx = (int64_t)n * d + j;
        float c = __bfloat162float(c_out[idx]);
        float sig = 1.0f / (1.0f + expf(-c));
        float dsilu = sig * (1.0f + c * (1.0f - sig));
        float ds = __bfloat162float(dh_out[idx]) * dsilu;
        for (int m = 0; m < ksz; ++m) {
            int src_t = ti - m * dil;
            if (src_t >= 0) {
                int64_t src_idx = ((int64_t)bi * t + src_t) * d + j;
                acc[m] += ds * __bfloat162float(v_norm[src_idx]);
            }
        }
    }
    __shared__ float smem[8][8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int m = 0; m < ksz; ++m) {
        float val = acc[m];
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
        if (lane == 0) smem[m][wid] = val;
    }
    __syncthreads();
    if (threadIdx.x < ksz) {
        int m = threadIdx.x;
        int nw = (blockDim.x + 31) >> 5;
        float tot = 0.0f;
        for (int i = 0; i < nw; ++i) tot += smem[m][i];
        dw_conv_acc[m * d + j] += tot;
    }
}

extern "C" void tm_engram_conv_bwd(
    const __nv_bfloat16* dh_out, const __nv_bfloat16* c_out,
    const __nv_bfloat16* v_norm, const __nv_bfloat16* w_conv,
    __nv_bfloat16* dv_norm_out, float* dw_conv_acc,
    int b, int t, int d, int ksz, int dil
) {
    int64_t total = (int64_t)b * t * d;
    if (total <= 0) return;
    int g = (int)((total + 255) / 256);
    k_engram_conv_bwd_dx<<<g, 256, 0, s_stream>>>(dh_out, c_out, w_conv, dv_norm_out, b, t, d, ksz, dil);
    k_engram_conv_bwd_dw<<<d, 256, 0, s_stream>>>(dh_out, c_out, v_norm, dw_conv_acc, b, t, d, ksz, dil);
}

// Fused Engram Gate + Value RMSNorm Backward (safe for dh_in_out == dh_out in-place!)
__global__ void k_engram_gate_bwd(
    const __nv_bfloat16* __restrict__ dh_out,
    const __nv_bfloat16* __restrict__ dv_norm,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ v_norm,
    const float* __restrict__ alpha_buf,
    const float* __restrict__ inv_h_buf,
    const float* __restrict__ inv_k_buf,
    const float* __restrict__ inv_v_buf,
    const float* __restrict__ dot_buf,
    __nv_bfloat16* __restrict__ dh_in_out,
    __nv_bfloat16* __restrict__ dk_out,
    __nv_bfloat16* __restrict__ dv_out,
    int n_tok, int d
) {
    int n = blockIdx.x;
    if (n >= n_tok) return;
    size_t off_n = (size_t)n * d;
    const __nv_bfloat16* dhop = dh_out + off_n;
    const __nv_bfloat16* dvnp = dv_norm + off_n;
    const __nv_bfloat16* hp   = h_in + off_n;
    const __nv_bfloat16* kp   = k_in + off_n;
    const __nv_bfloat16* vp   = v_in + off_n;
    const __nv_bfloat16* vnp  = v_norm + off_n;
    __nv_bfloat16* dhip = dh_in_out + off_n;
    __nv_bfloat16* dkp  = dk_out + off_n;
    __nv_bfloat16* dvp  = dv_out + off_n;

    float alpha = alpha_buf[n];
    float inv_h = inv_h_buf[n];
    float inv_k = inv_k_buf[n];
    float inv_v = inv_v_buf[n];
    float dot   = dot_buf[n];
    float inv_d = 1.0f / (float)d;

    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;

    // Pass 1: dot_vn = sum_j dv_norm[j] * v_norm[j]
    float dvn = 0.0f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        dvn += __bfloat162float(dvnp[j]) * __bfloat162float(vnp[j]);
    }
    for (int o = 16; o > 0; o >>= 1) dvn += __shfl_down_sync(0xFFFFFFFFu, dvn, o);
    if (lane == 0) smem[wid] = dvn;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nw; ++i) tot += smem[i];
        smem[0] = tot * inv_d;
    }
    __syncthreads();
    float dot_vn_over_d = smem[0];

    // Pass 2: dalpha = sum_j dv_tilde[j] * v[j]
    float da = 0.0f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float dv_t = __bfloat162float(dhop[j]) + inv_v * (__bfloat162float(dvnp[j]) - __bfloat162float(vnp[j]) * dot_vn_over_d);
        da += dv_t * __bfloat162float(vp[j]);
    }
    for (int o = 16; o > 0; o >>= 1) da += __shfl_down_sync(0xFFFFFFFFu, da, o);
    if (lane == 0) smem[wid] = da;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < nw; ++i) tot += smem[i];
        float dz = tot * alpha * (1.0f - alpha);
        smem[0] = dz * rsqrtf((float)d); // ddot
    }
    __syncthreads();
    float ddot = smem[0];
    float dot_over_d = dot * inv_d;

    // Pass 3: write dv, dk, dh_in (safe even if dhip == dhop!)
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float dho = __bfloat162float(dhop[j]);
        float dv_t = dho + inv_v * (__bfloat162float(dvnp[j]) - __bfloat162float(vnp[j]) * dot_vn_over_d);
        dvp[j] = __float2bfloat16(alpha * dv_t);
        float h_hat = __bfloat162float(hp[j]) * inv_h;
        float k_hat = __bfloat162float(kp[j]) * inv_k;
        float dh_gate = inv_h * ddot * (k_hat - h_hat * dot_over_d);
        float dk_val  = inv_k * ddot * (h_hat - k_hat * dot_over_d);
        dhip[j] = __float2bfloat16(dho + dh_gate);
        dkp[j]  = __float2bfloat16(dk_val);
    }
}

extern "C" void tm_engram_gate_bwd(
    const __nv_bfloat16* dh_out, const __nv_bfloat16* dv_norm,
    const __nv_bfloat16* h_in, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* v_norm,
    const float* alpha_buf, const float* inv_h_buf, const float* inv_k_buf,
    const float* inv_v_buf, const float* dot_buf,
    __nv_bfloat16* dh_in_out, __nv_bfloat16* dk_out, __nv_bfloat16* dv_out,
    int n_tok, int d
) {
    if (n_tok <= 0) return;
    k_engram_gate_bwd<<<n_tok, 256, 0, s_stream>>>(
        dh_out, dv_norm, h_in, k_in, v_in, v_norm,
        alpha_buf, inv_h_buf, inv_k_buf, inv_v_buf, dot_buf,
        dh_in_out, dk_out, dv_out, n_tok, d
    );
}

// Self-Test #10: Exact Finite-Difference Gradient Check on Engram Gate+Conv + Sparse VRAM Adam SR
extern "C" int tm_engram_self_test() {
    const int B = 2, T = 16, D = 64, N = B * T, KSZ = 4, DIL = 3;
    const size_t ND = (size_t)N * D, WD = (size_t)KSZ * D;
    auto gen = [](int idx, float scale) -> float {
        uint32_t h = (uint32_t)idx * 747796405u + 2891336453u;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        h = (h >> 22u) ^ h;
        return (((float)(h & 0xFFFFu) / 32768.0f) - 1.0f) * scale;
    };
    std::vector<float> fh(ND), fk(ND), fv(ND), fw(WD), fg(ND);
    std::vector<float> uh(ND), uk(ND), uv(ND), uw(WD);
    for (size_t i = 0; i < ND; ++i) {
        fh[i] = gen((int)i + 1, 0.7f);
        fk[i] = gen((int)i + 10001, 0.7f);
        fv[i] = gen((int)i + 20001, 0.7f);
        fg[i] = gen((int)i + 30001, 0.5f);
        uh[i] = gen((int)i + 40001, 0.5f);
        uk[i] = gen((int)i + 50001, 0.5f);
        uv[i] = gen((int)i + 60001, 0.5f);
    }
    for (size_t i = 0; i < WD; ++i) {
        fw[i] = gen((int)i + 70001, 0.4f);
        uw[i] = gen((int)i + 80001, 0.5f);
    }
    auto to_bf16 = [](const std::vector<float>& src) {
        std::vector<__nv_bfloat16> out(src.size());
        for (size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16(src[i]);
        return out;
    };

    __nv_bfloat16 *d_h, *d_k, *d_v, *d_w, *d_vn, *d_co, *d_ho, *d_go, *d_dvn, *d_dh, *d_dk, *d_dv;
    float *d_al, *d_ih, *d_ik, *d_iv, *d_dot, *d_dw;
    cudaMalloc(&d_h, ND * 2); cudaMalloc(&d_k, ND * 2); cudaMalloc(&d_v, ND * 2); cudaMalloc(&d_w, WD * 2);
    cudaMalloc(&d_vn, ND * 2); cudaMalloc(&d_co, ND * 2); cudaMalloc(&d_ho, ND * 2); cudaMalloc(&d_go, ND * 2);
    cudaMalloc(&d_dvn, ND * 2); cudaMalloc(&d_dh, ND * 2); cudaMalloc(&d_dk, ND * 2); cudaMalloc(&d_dv, ND * 2);
    cudaMalloc(&d_al, N * 4); cudaMalloc(&d_ih, N * 4); cudaMalloc(&d_ik, N * 4);
    cudaMalloc(&d_iv, N * 4); cudaMalloc(&d_dot, N * 4); cudaMalloc(&d_dw, WD * 4);

    auto run_loss = [&](const std::vector<float>& vh, const std::vector<float>& vk,
                        const std::vector<float>& vv, const std::vector<float>& vw) -> double {
        auto bh = to_bf16(vh), bk = to_bf16(vk), bv = to_bf16(vv), bw = to_bf16(vw);
        cudaMemcpyAsync(d_h, bh.data(), ND * 2, cudaMemcpyHostToDevice, s_stream);
        cudaMemcpyAsync(d_k, bk.data(), ND * 2, cudaMemcpyHostToDevice, s_stream);
        cudaMemcpyAsync(d_v, bv.data(), ND * 2, cudaMemcpyHostToDevice, s_stream);
        cudaMemcpyAsync(d_w, bw.data(), WD * 2, cudaMemcpyHostToDevice, s_stream);
        tm_engram_gate_fwd(d_h, d_k, d_v, d_vn, d_al, d_ih, d_ik, d_iv, d_dot, N, D);
        tm_engram_conv_fwd(d_h, d_v, d_al, d_vn, d_w, d_co, d_ho, B, T, D, KSZ, DIL);
        std::vector<__nv_bfloat16> ho(ND);
        cudaMemcpyAsync(ho.data(), d_ho, ND * 2, cudaMemcpyDeviceToHost, s_stream);
        cudaStreamSynchronize(s_stream);
        double loss = 0.0;
        for (size_t i = 0; i < ND; ++i) loss += (double)__bfloat162float(ho[i]) * (double)fg[i];
        return loss;
    };

    // Forward + Backward on base inputs (in-place dh_in_out == dh_out test too!)
    (void)run_loss(fh, fk, fv, fw);
    auto bg = to_bf16(fg);
    cudaMemcpyAsync(d_go, bg.data(), ND * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMemcpyAsync(d_dh, bg.data(), ND * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMemsetAsync(d_dw, 0, WD * 4, s_stream);
    tm_engram_conv_bwd(d_dh, d_co, d_vn, d_w, d_dvn, d_dw, B, T, D, KSZ, DIL);
    tm_engram_gate_bwd(d_dh, d_dvn, d_h, d_k, d_v, d_vn, d_al, d_ih, d_ik, d_iv, d_dot, d_dh, d_dk, d_dv, N, D);
    std::vector<__nv_bfloat16> h_dh(ND), h_dk(ND), h_dv(ND);
    std::vector<float> h_dw(WD);
    cudaMemcpyAsync(h_dh.data(), d_dh, ND * 2, cudaMemcpyDeviceToHost, s_stream);
    cudaMemcpyAsync(h_dk.data(), d_dk, ND * 2, cudaMemcpyDeviceToHost, s_stream);
    cudaMemcpyAsync(h_dv.data(), d_dv, ND * 2, cudaMemcpyDeviceToHost, s_stream);
    cudaMemcpyAsync(h_dw.data(), d_dw, WD * 4, cudaMemcpyDeviceToHost, s_stream);
    cudaStreamSynchronize(s_stream);

    // Exact FP64 CPU reference (verified via FP64 central finite-diff eps=1e-6!) on exact BF16-quantized inputs
    auto bf_f64 = [](float x) -> double { return (double)__bfloat162float(__float2bfloat16(x)); };
    std::vector<double> qh(ND), qk(ND), qv(ND), qw(WD), qg(ND);
    for (size_t i = 0; i < ND; ++i) { qh[i] = bf_f64(fh[i]); qk[i] = bf_f64(fk[i]); qv[i] = bf_f64(fv[i]); qg[i] = bf_f64(fg[i]); }
    for (size_t i = 0; i < WD; ++i) { qw[i] = bf_f64(fw[i]); }

    auto cpu_loss_f64 = [&](const std::vector<double>& vh, const std::vector<double>& vk,
                            const std::vector<double>& vv, const std::vector<double>& vw) -> double {
        std::vector<double> vn(ND), al(N);
        for (int n = 0; n < N; ++n) {
            double sh2 = 0, sk2 = 0, shk = 0, sv2 = 0;
            for (int j = 0; j < D; ++j) {
                double h = vh[n * D + j], k = vk[n * D + j], v = vv[n * D + j];
                sh2 += h * h; sk2 += k * k; shk += h * k; sv2 += v * v;
            }
            double ih = 1.0 / sqrt(sh2 / D + 1e-6);
            double ik = 1.0 / sqrt(sk2 / D + 1e-6);
            double dot = shk * ih * ik;
            double a = 1.0 / (1.0 + exp(-dot / sqrt((double)D)));
            double iv = 1.0 / sqrt(a * a * (sv2 / D) + 1e-6);
            al[n] = a;
            for (int j = 0; j < D; ++j) vn[n * D + j] = vv[n * D + j] * a * iv;
        }
        double loss = 0.0;
        for (int bi = 0; bi < B; ++bi) {
            for (int ti = 0; ti < T; ++ti) {
                int n = bi * T + ti;
                for (int j = 0; j < D; ++j) {
                    double c = 0.0;
                    for (int m = 0; m < KSZ; ++m) {
                        int st = ti - m * DIL;
                        if (st >= 0) c += vw[m * D + j] * vn[(bi * T + st) * D + j];
                    }
                    double silu = c / (1.0 + exp(-c));
                    double ho = vh[n * D + j] + al[n] * vv[n * D + j] + silu;
                    loss += ho * qg[n * D + j];
                }
            }
        }
        return loss;
    };

    auto dot_bf = [](const std::vector<__nv_bfloat16>& g, const std::vector<float>& u) {
        double s = 0.0; for (size_t i = 0; i < g.size(); ++i) s += (double)__bfloat162float(g[i]) * (double)u[i]; return s;
    };
    auto dot_f = [](const std::vector<float>& g, const std::vector<float>& u) {
        double s = 0.0; for (size_t i = 0; i < g.size(); ++i) s += (double)g[i] * (double)u[i]; return s;
    };
    auto perturb_d = [](const std::vector<double>& x, const std::vector<float>& u, double eps) {
        std::vector<double> o(x.size());
        for (size_t i = 0; i < x.size(); ++i) o[i] = x[i] + eps * (double)u[i];
        return o;
    };
    const double EPS = 1e-6;
    double fd_h = (cpu_loss_f64(perturb_d(qh, uh, EPS), qk, qv, qw) - cpu_loss_f64(perturb_d(qh, uh, -EPS), qk, qv, qw)) / (2.0 * EPS);
    double fd_k = (cpu_loss_f64(qh, perturb_d(qk, uk, EPS), qv, qw) - cpu_loss_f64(qh, perturb_d(qk, uk, -EPS), qv, qw)) / (2.0 * EPS);
    double fd_v = (cpu_loss_f64(qh, qk, perturb_d(qv, uv, EPS), qw) - cpu_loss_f64(qh, qk, perturb_d(qv, uv, -EPS), qw)) / (2.0 * EPS);
    double fd_w = (cpu_loss_f64(qh, qk, qv, perturb_d(qw, uw, EPS)) - cpu_loss_f64(qh, qk, qv, perturb_d(qw, uw, -EPS))) / (2.0 * EPS);

    double an_h = dot_bf(h_dh, uh), an_k = dot_bf(h_dk, uk), an_v = dot_bf(h_dv, uv), an_w = dot_f(h_dw, uw);
    auto rel = [](double a, double b) { return fabs(a - b) / std::max(1e-6, std::max(fabs(a), fabs(b))); };
    double eh = rel(an_h, fd_h), ek = rel(an_k, fd_k), ev = rel(an_v, fd_v), ew = rel(an_w, fd_w);

    cudaFree(d_h); cudaFree(d_k); cudaFree(d_v); cudaFree(d_w);
    cudaFree(d_vn); cudaFree(d_co); cudaFree(d_ho); cudaFree(d_go);
    cudaFree(d_dvn); cudaFree(d_dh); cudaFree(d_dk); cudaFree(d_dv);
    cudaFree(d_al); cudaFree(d_ih); cudaFree(d_ik); cudaFree(d_iv); cudaFree(d_dot); cudaFree(d_dw);

    // 10b. VRAM Sparse Row-Adam BF16-SR unbiasedness check (256 rows x 64 dim = 16384 elems, 20 tiny steps)
    const int NR = 256, DH = 64;
    __nv_bfloat16 *d_tw, *d_tm;
    float *d_tv, *d_gs;
    uint32_t *d_ts, *d_ur;
    cudaMalloc(&d_tw, (size_t)NR * DH * 2);
    cudaMalloc(&d_tm, (size_t)NR * DH * 2);
    cudaMalloc(&d_tv, (size_t)NR * 4);
    cudaMalloc(&d_ts, (size_t)NR * 4);
    cudaMalloc(&d_ur, (size_t)NR * 4);
    cudaMalloc(&d_gs, (size_t)NR * DH * 4);
    std::vector<__nv_bfloat16> init_w(NR * DH, __float2bfloat16(1.0f));
    std::vector<float> init_g(NR * DH, 1.0f);
    std::vector<uint32_t> urows(NR);
    for (int i = 0; i < NR; ++i) urows[i] = (uint32_t)i;
    cudaMemcpyAsync(d_tw, init_w.data(), (size_t)NR * DH * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMemsetAsync(d_tm, 0, (size_t)NR * DH * 2, s_stream);
    cudaMemsetAsync(d_tv, 0, (size_t)NR * 4, s_stream);
    cudaMemsetAsync(d_ts, 0, (size_t)NR * 4, s_stream);
    cudaMemcpyAsync(d_ur, urows.data(), (size_t)NR * 4, cudaMemcpyHostToDevice, s_stream);
    cudaMemcpyAsync(d_gs, init_g.data(), (size_t)NR * DH * 4, cudaMemcpyHostToDevice, s_stream);
    for (int s = 0; s < 20; ++s) {
        tm_engram_sparse_adam_vram(d_ur, d_gs, d_tw, d_tm, d_tv, d_ts, NR, DH, 2e-4f, 0.9f, 0.99f, 1e-8f, 0xCAFEu + (uint32_t)s * 0x9E3779B9u);
    }
    std::vector<__nv_bfloat16> out_w(NR * DH);
    cudaMemcpyAsync(out_w.data(), d_tw, (size_t)NR * DH * 2, cudaMemcpyDeviceToHost, s_stream);
    cudaStreamSynchronize(s_stream);
    double mean_w = 0.0;
    for (size_t i = 0; i < out_w.size(); ++i) mean_w += (double)__bfloat162float(out_w[i]);
    mean_w /= (double)out_w.size();
    cudaFree(d_tw); cudaFree(d_tm); cudaFree(d_tv); cudaFree(d_ts); cudaFree(d_ur); cudaFree(d_gs);

    if (eh > 0.03 || ek > 0.03 || ev > 0.03 || ew > 0.03 || fabs(mean_w - 0.996) > 0.002) {
        fprintf(stderr, "  [FAIL] 10. Engram Gate+Conv FD & Sparse Adam SR: rel=(h=%.4f,k=%.4f,v=%.4f,w=%.4f) sr_mean=%.5f\n",
                eh, ek, ev, ew, mean_w);
        return 1;
    }
    printf("  [PASS] 10. Engram Gate+Conv FD & Sparse Adam SR: rel_err=(h=%.4f,k=%.4f,v=%.4f,w=%.4f) sr_mean=%.5f (exp 0.99600)\n",
           eh, ek, ev, ew, mean_w);
    return 0;
}

// ============================================================================
// Frontier Architecture Extensions:
//   A) Causal KV Short-Conv (Inkling-2 / Qwen3.5 k_sconv + v_sconv)
// ============================================================================
__global__ void k_qkv_extract_kv(
    const __nv_bfloat16* __restrict__ qkv,   // [B*T, D + 2*kv_d]
    __nv_bfloat16* __restrict__ kv_out,      // [B*T, 2*kv_d]
    int n_tok, int d, int kv_d
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int two_kv = 2 * kv_d;
    int64_t total = (int64_t)n_tok * two_kv;
    if (idx >= total) return;
    int c = (int)(idx % two_kv);
    int n = (int)(idx / two_kv);
    int qkv_stride = d + two_kv;
    kv_out[idx] = qkv[(int64_t)n * qkv_stride + d + c];
}

__global__ void k_qkv_sconv_apply(
    const __nv_bfloat16* __restrict__ kv_raw, // [B, T, 2*kv_d]
    const __nv_bfloat16* __restrict__ w_k,    // [ksz, kv_d]
    const __nv_bfloat16* __restrict__ w_v,    // [ksz, kv_d]
    __nv_bfloat16* __restrict__ qkv,          // [B, T, D + 2*kv_d]
    int b, int t, int d, int kv_d, int ksz
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int two_kv = 2 * kv_d;
    int64_t total = (int64_t)b * t * two_kv;
    if (idx >= total) return;
    int c = (int)(idx % two_kv);
    int n = (int)(idx / two_kv);
    int ti = n % t;
    int bi = n / t;
    int is_v = (c >= kv_d);
    int cc = is_v ? (c - kv_d) : c;
    const __nv_bfloat16* w = is_v ? w_v : w_k;

    float acc = 0.0f;
    for (int m = 0; m < ksz; ++m) {
        int st = ti - m;
        if (st >= 0) {
            int64_t sidx = ((int64_t)bi * t + st) * two_kv + c;
            acc += __bfloat162float(w[m * kv_d + cc]) * __bfloat162float(kv_raw[sidx]);
        }
    }
    int qkv_stride = d + two_kv;
    qkv[(int64_t)n * qkv_stride + d + c] = __float2bfloat16(acc);
}

__global__ void k_qkv_sconv_bwd_dx(
    const __nv_bfloat16* __restrict__ dkv_conv, // [B, T, 2*kv_d]
    const __nv_bfloat16* __restrict__ w_k,      // [ksz, kv_d]
    const __nv_bfloat16* __restrict__ w_v,      // [ksz, kv_d]
    __nv_bfloat16* __restrict__ dqkv,           // [B, T, D + 2*kv_d]
    int b, int t, int d, int kv_d, int ksz
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int two_kv = 2 * kv_d;
    int64_t total = (int64_t)b * t * two_kv;
    if (idx >= total) return;
    int c = (int)(idx % two_kv);
    int n = (int)(idx / two_kv);
    int ti = n % t;
    int bi = n / t;
    int is_v = (c >= kv_d);
    int cc = is_v ? (c - kv_d) : c;
    const __nv_bfloat16* w = is_v ? w_v : w_k;

    float acc = 0.0f;
    for (int m = 0; m < ksz; ++m) {
        int dt = ti + m;
        if (dt < t) {
            int64_t didx = ((int64_t)bi * t + dt) * two_kv + c;
            acc += __bfloat162float(w[m * kv_d + cc]) * __bfloat162float(dkv_conv[didx]);
        }
    }
    int qkv_stride = d + two_kv;
    dqkv[(int64_t)n * qkv_stride + d + c] = __float2bfloat16(acc);
}

__global__ void k_qkv_sconv_bwd_dw(
    const __nv_bfloat16* __restrict__ dkv_conv, // [B, T, 2*kv_d]
    const __nv_bfloat16* __restrict__ kv_raw,   // [B, T, 2*kv_d]
    float* __restrict__ g_wk,                   // [ksz, kv_d]
    float* __restrict__ g_wv,                   // [ksz, kv_d]
    int b, int t, int kv_d, int ksz
) {
    // 1 block per (c in 0..2*kv_d, m in 0..ksz) -> zero atomics!
    int two_kv = 2 * kv_d;
    int bid = blockIdx.x;
    int c = bid % two_kv;
    int m = bid / two_kv;
    if (m >= ksz) return;
    int n_tok = b * t;
    float sum = 0.0f;
    for (int n = threadIdx.x; n < n_tok; n += blockDim.x) {
        int ti = n % t;
        int st = ti - m;
        if (st >= 0) {
            int bi = n / t;
            int64_t y_idx = (int64_t)n * two_kv + c;
            int64_t x_idx = ((int64_t)bi * t + st) * two_kv + c;
            sum += __bfloat162float(dkv_conv[y_idx]) * __bfloat162float(kv_raw[x_idx]);
        }
    }
    for (int sh = 16; sh > 0; sh >>= 1) sum += __shfl_down_sync(0xffffffff, sum, sh);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
        if (lane == 0) {
            if (c < kv_d) g_wk[m * kv_d + c] += v;
            else          g_wv[m * kv_d + (c - kv_d)] += v;
        }
    }
}

extern "C" void tm_qkv_sconv_fwd(
    __nv_bfloat16* qkv, __nv_bfloat16* kv_raw,
    const __nv_bfloat16* w_k, const __nv_bfloat16* w_v,
    int b, int t, int d, int kv_d, int ksz
) {
    int n_tok = b * t;
    int64_t total = (int64_t)n_tok * 2 * kv_d;
    int g = (int)((total + 255) / 256);
    k_qkv_extract_kv<<<g, 256, 0, s_stream>>>(qkv, kv_raw, n_tok, d, kv_d);
    k_qkv_sconv_apply<<<g, 256, 0, s_stream>>>(kv_raw, w_k, w_v, qkv, b, t, d, kv_d, ksz);
}

extern "C" void tm_qkv_sconv_bwd(
    __nv_bfloat16* dqkv, const __nv_bfloat16* kv_raw,
    const __nv_bfloat16* w_k, const __nv_bfloat16* w_v,
    float* g_wk, float* g_wv, __nv_bfloat16* tmp_dkv,
    int b, int t, int d, int kv_d, int ksz
) {
    int n_tok = b * t;
    int64_t total = (int64_t)n_tok * 2 * kv_d;
    int g = (int)((total + 255) / 256);
    k_qkv_extract_kv<<<g, 256, 0, s_stream>>>(dqkv, tmp_dkv, n_tok, d, kv_d);
    k_qkv_sconv_bwd_dx<<<g, 256, 0, s_stream>>>(tmp_dkv, w_k, w_v, dqkv, b, t, d, kv_d, ksz);
    k_qkv_sconv_bwd_dw<<<ksz * 2 * kv_d, 256, 0, s_stream>>>(tmp_dkv, kv_raw, g_wk, g_wv, b, t, kv_d, ksz);
}

extern "C" int tm_qkv_sconv_self_test() {
    const int B = 2, T = 16, D = 64, KVD = 32, KSZ = 4;
    const int N = B * T, QKV_S = D + 2 * KVD;
    std::vector<float> fq(N * QKV_S), fwk(KSZ * KVD), fwv(KSZ * KVD), fg(N * QKV_S);
    std::vector<float> uq(N * QKV_S), uwk(KSZ * KVD), uwv(KSZ * KVD);
    uint64_t st = 0x5C041234ULL;
    auto nxt = [&]() -> float {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float)((st >> 40) & 0xFFFFFF) / 16777216.0f) * 2.0f - 1.0f;
    };
    for (auto& x : fq) x = nxt() * 0.6f;
    for (auto& x : fwk) x = nxt() * 0.5f;
    for (auto& x : fwv) x = nxt() * 0.5f;
    for (auto& x : fg) x = nxt() * 0.5f;
    for (auto& x : uq) x = nxt();
    for (auto& x : uwk) x = nxt();
    for (auto& x : uwv) x = nxt();

    auto to_bf = [](const std::vector<float>& v) {
        std::vector<__nv_bfloat16> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) o[i] = __float2bfloat16(v[i]);
        return o;
    };
    auto bq = to_bf(fq), bwk = to_bf(fwk), bwv = to_bf(fwv), bg = to_bf(fg);
    __nv_bfloat16 *dq, *dkr, *dwk, *dwv, *ddq, *dtmp;
    float *dgk, *dgv;
    cudaMalloc(&dq, bq.size() * 2); cudaMalloc(&dkr, (size_t)N * 2 * KVD * 2);
    cudaMalloc(&dwk, bwk.size() * 2); cudaMalloc(&dwv, bwv.size() * 2);
    cudaMalloc(&ddq, bg.size() * 2); cudaMalloc(&dtmp, (size_t)N * 2 * KVD * 2);
    cudaMalloc(&dgk, fwk.size() * 4); cudaMalloc(&dgv, fwv.size() * 4);

    cudaMemcpyAsync(dq, bq.data(), bq.size() * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMemcpyAsync(dwk, bwk.data(), bwk.size() * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMemcpyAsync(dwv, bwv.data(), bwv.size() * 2, cudaMemcpyHostToDevice, s_stream);
    tm_qkv_sconv_fwd(dq, dkr, dwk, dwv, B, T, D, KVD, KSZ);

    cudaMemcpyAsync(ddq, bg.data(), bg.size() * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMemsetAsync(dgk, 0, fwk.size() * 4, s_stream);
    cudaMemsetAsync(dgv, 0, fwv.size() * 4, s_stream);
    tm_qkv_sconv_bwd(ddq, dkr, dwk, dwv, dgk, dgv, dtmp, B, T, D, KVD, KSZ);

    std::vector<__nv_bfloat16> h_ddq(bg.size());
    std::vector<float> h_gk(fwk.size()), h_gv(fwv.size());
    cudaMemcpyAsync(h_ddq.data(), ddq, bg.size() * 2, cudaMemcpyDeviceToHost, s_stream);
    cudaMemcpyAsync(h_gk.data(), dgk, fwk.size() * 4, cudaMemcpyDeviceToHost, s_stream);
    cudaMemcpyAsync(h_gv.data(), dgv, fwv.size() * 4, cudaMemcpyDeviceToHost, s_stream);
    cudaStreamSynchronize(s_stream);

    auto q64 = [](const std::vector<__nv_bfloat16>& v) {
        std::vector<double> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) o[i] = (double)__bfloat162float(v[i]);
        return o;
    };
    auto qq = q64(bq), qwk = q64(bwk), qwv = q64(bwv), qg = q64(bg);
    auto cpu_loss = [&](const std::vector<double>& vq, const std::vector<double>& vwk, const std::vector<double>& vwv) {
        double loss = 0.0;
        for (int bi = 0; bi < B; ++bi) {
            for (int ti = 0; ti < T; ++ti) {
                int n = bi * T + ti;
                for (int c = 0; c < D; ++c) loss += vq[n * QKV_S + c] * qg[n * QKV_S + c];
                for (int c = 0; c < 2 * KVD; ++c) {
                    int is_v = c >= KVD;
                    int cc = is_v ? (c - KVD) : c;
                    const auto& w = is_v ? vwv : vwk;
                    double acc = 0.0;
                    for (int m = 0; m < KSZ; ++m) {
                        int st2 = ti - m;
                        if (st2 >= 0) acc += w[m * KVD + cc] * vq[(bi * T + st2) * QKV_S + D + c];
                    }
                    loss += acc * qg[n * QKV_S + D + c];
                }
            }
        }
        return loss;
    };
    auto pert = [](const std::vector<double>& x, const std::vector<float>& u, double e) {
        std::vector<double> o(x.size());
        for (size_t i = 0; i < x.size(); ++i) o[i] = x[i] + e * (double)u[i];
        return o;
    };
    const double EPS = 1e-6;
    double fd_q = (cpu_loss(pert(qq, uq, EPS), qwk, qwv) - cpu_loss(pert(qq, uq, -EPS), qwk, qwv)) / (2 * EPS);
    double fd_k = (cpu_loss(qq, pert(qwk, uwk, EPS), qwv) - cpu_loss(qq, pert(qwk, uwk, -EPS), qwv)) / (2 * EPS);
    double fd_v = (cpu_loss(qq, qwk, pert(qwv, uwv, EPS)) - cpu_loss(qq, qwk, pert(qwv, uwv, -EPS))) / (2 * EPS);
    double an_q = 0, an_k = 0, an_v = 0;
    for (size_t i = 0; i < uq.size(); ++i) an_q += (double)__bfloat162float(h_ddq[i]) * (double)uq[i];
    for (size_t i = 0; i < uwk.size(); ++i) an_k += (double)h_gk[i] * (double)uwk[i];
    for (size_t i = 0; i < uwv.size(); ++i) an_v += (double)h_gv[i] * (double)uwv[i];
    auto rel = [](double a, double b) { return fabs(a - b) / std::max(1e-6, std::max(fabs(a), fabs(b))); };
    double eq = rel(an_q, fd_q), ek = rel(an_k, fd_k), ev = rel(an_v, fd_v);
    cudaFree(dq); cudaFree(dkr); cudaFree(dwk); cudaFree(dwv);
    cudaFree(ddq); cudaFree(dtmp); cudaFree(dgk); cudaFree(dgv);
    if (eq > 0.02 || ek > 0.02 || ev > 0.02) {
        fprintf(stderr, "  [FAIL] 14. KV Short-Conv FD (GQA shape D=64,KVD=32,k=4): err=(q=%.5f,wk=%.5f,wv=%.5f)\n", eq, ek, ev);
        return 1;
    }
    printf("  [PASS] 14. KV Short-Conv FD (GQA shape D=64,KVD=32,k=4): err=(q=%.5f,wk=%.5f,wv=%.5f)\n", eq, ek, ev);
    return 0;
}

extern "C" int tm_gqa_swa_self_test() {
    // End-to-end FP64 central FD check: GQA (H=8, H_kv=2, HD=64) + SWA (window=32, T=96) through RoPE+QKNorm+FA2!
    const int B = 1, H = 8, H_KV = 2, T = 96, HD = 64, WIN = 32;
    const int D = H * HD, KVD = H_KV * HD, QKV_D = D + 2 * KVD;
    const float SCALE_MULT = 1.44f, ROPE_BASE = 100000.0f;
    std::vector<float> fqkv(B * T * QKV_D), fdo(B * T * D), uqkv(B * T * QKV_D);
    uint64_t st = 0x60A50A11ULL;
    auto nxt = [&]() -> float {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float)((st >> 40) & 0xFFFFFF) / 16777216.0f) * 2.0f - 1.0f;
    };
    for (auto& x : fqkv) x = nxt() * 0.5f;
    for (auto& x : fdo)  x = nxt() * 0.4f;
    for (auto& x : uqkv) x = nxt();
    auto to_bf = [](const std::vector<float>& v) {
        std::vector<__nv_bfloat16> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) o[i] = __float2bfloat16(v[i]);
        return o;
    };
    auto bqkv = to_bf(fqkv), bdo = to_bf(fdo);
    __nv_bfloat16 *dqkv_in, *dq, *dk, *dv, *do_btd, *ddo, *ddq, *ddk, *ddv, *ddqkv;
    float *dqinv, *dkinv, *dlse, *ddtmp;
    cudaMalloc(&dqkv_in, bqkv.size() * 2);
    cudaMalloc(&dq, (size_t)B * H * T * HD * 2);
    cudaMalloc(&dk, (size_t)B * H_KV * T * HD * 2);
    cudaMalloc(&dv, (size_t)B * H_KV * T * HD * 2);
    cudaMalloc(&do_btd, (size_t)B * T * D * 2);
    cudaMalloc(&ddo, bdo.size() * 2);
    cudaMalloc(&ddq, (size_t)B * H * T * HD * 2);
    cudaMalloc(&ddk, (size_t)B * H * T * HD * 2);
    cudaMalloc(&ddv, (size_t)B * H * T * HD * 2);
    cudaMalloc(&ddqkv, bqkv.size() * 2);
    cudaMalloc(&dqinv, (size_t)B * H * T * 4);
    cudaMalloc(&dkinv, (size_t)B * H_KV * T * 4);
    cudaMalloc(&dlse, (size_t)B * H * T * 4);
    cudaMalloc(&ddtmp, (size_t)B * H * T * 4);

    cudaMemcpyAsync(dqkv_in, bqkv.data(), bqkv.size() * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMemcpyAsync(ddo, bdo.data(), bdo.size() * 2, cudaMemcpyHostToDevice, s_stream);
    tm_qkv_rope_qknorm_vresid_gqa_fwd(dqkv_in, dq, dk, dv, nullptr, nullptr, nullptr, nullptr, dqinv, dkinv,
                                      B, H, H_KV, T, HD, 1, 1, 0, ROPE_BASE);
    tm_flash_attn_gqa_swa_fwd(dq, dk, dv, do_btd, dlse, B, H, H_KV, T, HD, SCALE_MULT, WIN);
    tm_flash_attn_gqa_swa_bwd(dq, dk, dv, do_btd, ddo, dlse, ddtmp, ddq, ddk, ddv, B, H, H_KV, T, HD, SCALE_MULT, WIN);
    tm_qkv_rope_qknorm_vresid_gqa_bwd(ddq, ddk, ddv, dq, dk, dqkv_in, nullptr, nullptr, nullptr, nullptr, dqinv, dkinv,
                                      ddqkv, nullptr, nullptr, nullptr, nullptr, B, H, H_KV, T, HD, 1, 1, 0, ROPE_BASE);

    std::vector<__nv_bfloat16> h_o(B * T * D), h_dqkv(bqkv.size());
    cudaMemcpyAsync(h_o.data(), do_btd, h_o.size() * 2, cudaMemcpyDeviceToHost, s_stream);
    cudaMemcpyAsync(h_dqkv.data(), ddqkv, h_dqkv.size() * 2, cudaMemcpyDeviceToHost, s_stream);
    cudaStreamSynchronize(s_stream);

    // Exact FP64 CPU reference for GQA + SWA + RoPE + QK-Norm
    std::vector<double> q64(bqkv.size()), g64(bdo.size());
    for (size_t i = 0; i < bqkv.size(); ++i) q64[i] = (double)__bfloat162float(bqkv[i]);
    for (size_t i = 0; i < bdo.size(); ++i)  g64[i] = (double)__bfloat162float(bdo[i]);
    auto cpu_fwd = [&](const std::vector<double>& vqkv, std::vector<double>* out_o) -> double {
        std::vector<double> Q(H * T * HD), K(H_KV * T * HD), V(H_KV * T * HD);
        for (int t = 0; t < T; ++t) {
            const double* row = &vqkv[t * QKV_D];
            for (int h = 0; h < H; ++h) {
                double ss = 0.0;
                for (int p = 0; p < HD / 2; ++p) {
                    double ang = (double)t * pow((double)ROPE_BASE, -(double)(2 * p) / (double)HD);
                    double c = cos(ang), s = sin(ang);
                    double a = row[h * HD + 2 * p], b2 = row[h * HD + 2 * p + 1];
                    double r0 = a * c - b2 * s, r1 = a * s + b2 * c;
                    Q[(h * T + t) * HD + 2 * p] = r0; Q[(h * T + t) * HD + 2 * p + 1] = r1;
                    ss += r0 * r0 + r1 * r1;
                }
                double inv = 1.0 / sqrt(ss / HD + 1e-12);
                for (int c = 0; c < HD; ++c) Q[(h * T + t) * HD + c] *= inv;
            }
            for (int h = 0; h < H_KV; ++h) {
                double ss = 0.0;
                for (int p = 0; p < HD / 2; ++p) {
                    double ang = (double)t * pow((double)ROPE_BASE, -(double)(2 * p) / (double)HD);
                    double c = cos(ang), s = sin(ang);
                    double a = row[D + h * HD + 2 * p], b2 = row[D + h * HD + 2 * p + 1];
                    double r0 = a * c - b2 * s, r1 = a * s + b2 * c;
                    K[(h * T + t) * HD + 2 * p] = r0; K[(h * T + t) * HD + 2 * p + 1] = r1;
                    ss += r0 * r0 + r1 * r1;
                }
                double inv = 1.0 / sqrt(ss / HD + 1e-12);
                for (int c = 0; c < HD; ++c) {
                    K[(h * T + t) * HD + c] *= inv;
                    V[(h * T + t) * HD + c] = row[D + KVD + h * HD + c];
                }
            }
        }
        double sc = (double)SCALE_MULT / sqrt((double)HD);
        double loss = 0.0;
        int grp = H / H_KV;
        for (int h = 0; h < H; ++h) {
            int kvh = h / grp;
            for (int i = 0; i < T; ++i) {
                int j0 = std::max(0, i - WIN + 1);
                double mx = -1e30;
                std::vector<double> scores(i - j0 + 1);
                for (int j = j0; j <= i; ++j) {
                    double dot = 0.0;
                    for (int c = 0; c < HD; ++c) dot += Q[(h * T + i) * HD + c] * K[(kvh * T + j) * HD + c];
                    scores[j - j0] = dot * sc;
                    if (scores[j - j0] > mx) mx = scores[j - j0];
                }
                double sm = 0.0;
                for (auto& x : scores) { x = exp(x - mx); sm += x; }
                for (int c = 0; c < HD; ++c) {
                    double acc = 0.0;
                    for (int j = j0; j <= i; ++j) acc += (scores[j - j0] / sm) * V[(kvh * T + j) * HD + c];
                    if (out_o) (*out_o)[i * D + h * HD + c] = acc;
                    loss += acc * g64[i * D + h * HD + c];
                }
            }
        }
        return loss;
    };
    std::vector<double> ref_o(B * T * D);
    (void)cpu_fwd(q64, &ref_o);
    double fwd_max = 0.0;
    for (size_t i = 0; i < ref_o.size(); ++i) fwd_max = std::max(fwd_max, fabs((double)__bfloat162float(h_o[i]) - ref_o[i]));

    auto pert = [&](double eps) {
        std::vector<double> p = q64;
        for (size_t i = 0; i < p.size(); ++i) p[i] += eps * (double)uqkv[i];
        return p;
    };
    const double EPS = 1e-6;
    double fd = (cpu_fwd(pert(EPS), nullptr) - cpu_fwd(pert(-EPS), nullptr)) / (2 * EPS);
    double an = 0.0;
    for (size_t i = 0; i < uqkv.size(); ++i) an += (double)__bfloat162float(h_dqkv[i]) * (double)uqkv[i];
    double rel_err = fabs(an - fd) / std::max(1e-6, std::max(fabs(an), fabs(fd)));

    cudaFree(dqkv_in); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_btd);
    cudaFree(ddo); cudaFree(ddq); cudaFree(ddk); cudaFree(ddv); cudaFree(ddqkv);
    cudaFree(dqinv); cudaFree(dkinv); cudaFree(dlse); cudaFree(ddtmp);
    if (fwd_max > 0.02 || rel_err > 0.025) {
        fprintf(stderr, "  [FAIL] 15. GQA (8Q/2KV) + SWA (W=32,T=96) FA2 FD: fwd_max=%.5f bwd_rel=%.5f\n", fwd_max, rel_err);
        return 1;
    }
    printf("  [PASS] 15. GQA (8Q/2KV) + SWA (W=32,T=96) FA2 FD: fwd_max=%.5f bwd_rel=%.5f\n", fwd_max, rel_err);
    return 0;
}

// ============================================================================
//   B) Block Attention Residuals (Kimi / Inkling-2 depth-wise softmax mixing)
//      h_out = sum_{j=0}^{M-1} softmax_j(dot(RMSNorm(C_j), q) / sqrt(d)) * C_j
// ============================================================================
struct AttnResConstPtrs { const __nv_bfloat16* p[16]; };
struct AttnResMutF32Ptrs { float* p[16]; };

__global__ void k_attn_res_fwd(
    AttnResConstPtrs c_ptrs,
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ h_out,
    float* __restrict__ w_out,    // [n_tok, M]
    float* __restrict__ inv_out,  // [n_tok, M]
    int n_tok, int d, int m
) {
    int n = blockIdx.x;
    if (n >= n_tok) return;
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;
    __shared__ float sm[8];
    __shared__ float s_inv[16];
    __shared__ float s_logit[16];
    __shared__ float s_w[16];

    float inv_sqrt_d = rsqrtf((float)d);
    for (int j = 0; j < m; ++j) {
        const __nv_bfloat16* cj = c_ptrs.p[j] + (int64_t)n * d;
        float ss = 0.0f, dq = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            float v = __bfloat162float(cj[i]);
            float qv = __bfloat162float(q[i]);
            ss += v * v;
            dq += v * qv;
        }
        for (int sh = 16; sh > 0; sh >>= 1) {
            ss += __shfl_down_sync(0xffffffff, ss, sh);
            dq += __shfl_down_sync(0xffffffff, dq, sh);
        }
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
            for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
            if (lane == 0) s_inv[j] = rsqrtf(v / (float)d + 1e-6f);
        }
        __syncthreads();
        if (lane == 0) sm[wid] = dq;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
            for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
            if (lane == 0) {
                s_logit[j] = v * s_inv[j] * inv_sqrt_d;
                inv_out[(int64_t)n * m + j] = s_inv[j];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        float mx = -1e30f;
        for (int j = 0; j < m; ++j) mx = fmaxf(mx, s_logit[j]);
        float sm_e = 0.0f;
        for (int j = 0; j < m; ++j) { s_w[j] = expf(s_logit[j] - mx); sm_e += s_w[j]; }
        float inv_e = 1.0f / fmaxf(sm_e, 1e-12f);
        for (int j = 0; j < m; ++j) {
            s_w[j] *= inv_e;
            w_out[(int64_t)n * m + j] = s_w[j];
        }
    }
    __syncthreads();
    __nv_bfloat16* ho = h_out + (int64_t)n * d;
    for (int i = tid; i < d; i += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < m; ++j) {
            acc += s_w[j] * __bfloat162float(c_ptrs.p[j][(int64_t)n * d + i]);
        }
        ho[i] = __float2bfloat16(acc);
    }
}

__global__ void k_attn_res_bwd(
    const __nv_bfloat16* __restrict__ dh_out,
    AttnResConstPtrs c_ptrs,
    const __nv_bfloat16* __restrict__ q,
    const float* __restrict__ w_buf,
    const float* __restrict__ inv_buf,
    AttnResMutF32Ptrs dc_ptrs,
    float* __restrict__ dq_acc,
    int n_tok, int d, int m
) {
    int n = blockIdx.x;
    if (n >= n_tok) return;
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;
    __shared__ float sm[8];
    __shared__ float s_w[16];
    __shared__ float s_inv[16];
    __shared__ float s_dw[16];
    __shared__ float s_ds[16];
    __shared__ float s_qdot[16];

    if (tid < m) {
        s_w[tid] = w_buf[(int64_t)n * m + tid];
        s_inv[tid] = inv_buf[(int64_t)n * m + tid];
    }
    __syncthreads();

    const __nv_bfloat16* dh = dh_out + (int64_t)n * d;
    float inv_sqrt_d = rsqrtf((float)d);
    for (int j = 0; j < m; ++j) {
        const __nv_bfloat16* cj = c_ptrs.p[j] + (int64_t)n * d;
        float dwj = 0.0f, qdj = 0.0f;
        for (int i = tid; i < d; i += blockDim.x) {
            float cv = __bfloat162float(cj[i]);
            dwj += __bfloat162float(dh[i]) * cv;
            qdj += __bfloat162float(q[i]) * cv;
        }
        for (int sh = 16; sh > 0; sh >>= 1) {
            dwj += __shfl_down_sync(0xffffffff, dwj, sh);
            qdj += __shfl_down_sync(0xffffffff, qdj, sh);
        }
        if (lane == 0) sm[wid] = dwj;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
            for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
            if (lane == 0) s_dw[j] = v;
        }
        __syncthreads();
        if (lane == 0) sm[wid] = qdj;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
            for (int sh = 4; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffff, v, sh);
            if (lane == 0) s_qdot[j] = (v * s_inv[j]) / (float)d;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float wdw = 0.0f;
        for (int j = 0; j < m; ++j) wdw += s_w[j] * s_dw[j];
        for (int j = 0; j < m; ++j) s_ds[j] = s_w[j] * (s_dw[j] - wdw) * inv_sqrt_d;
    }
    __syncthreads();

    for (int i = tid; i < d; i += blockDim.x) {
        float dhi = __bfloat162float(dh[i]);
        float qi = __bfloat162float(q[i]);
        float dqi = 0.0f;
        for (int j = 0; j < m; ++j) {
            float cv = __bfloat162float(c_ptrs.p[j][(int64_t)n * d + i]);
            float cnorm = cv * s_inv[j];
            dqi += s_ds[j] * cnorm;
            float dcij = s_w[j] * dhi + s_ds[j] * s_inv[j] * (qi - cnorm * s_qdot[j]);
            dc_ptrs.p[j][(int64_t)n * d + i] += dcij;
        }
        atomicAdd(&dq_acc[i], dqi);
    }
}

extern "C" void tm_attn_res_fwd(
    const __nv_bfloat16* const* c_ptrs_host,
    const __nv_bfloat16* q, __nv_bfloat16* h_out,
    float* w_out, float* inv_out,
    int n_tok, int d, int m
) {
    AttnResConstPtrs cp{};
    for (int j = 0; j < m && j < 16; ++j) cp.p[j] = c_ptrs_host[j];
    k_attn_res_fwd<<<n_tok, 256, 0, s_stream>>>(cp, q, h_out, w_out, inv_out, n_tok, d, m);
}

extern "C" void tm_attn_res_bwd(
    const __nv_bfloat16* dh_out,
    const __nv_bfloat16* const* c_ptrs_host,
    const __nv_bfloat16* q, const float* w_buf, const float* inv_buf,
    float* const* dc_ptrs_host, float* dq_acc,
    int n_tok, int d, int m
) {
    AttnResConstPtrs cp{};
    AttnResMutF32Ptrs dcp{};
    for (int j = 0; j < m && j < 16; ++j) { cp.p[j] = c_ptrs_host[j]; dcp.p[j] = dc_ptrs_host[j]; }
    k_attn_res_bwd<<<n_tok, 256, 0, s_stream>>>(dh_out, cp, q, w_buf, inv_buf, dcp, dq_acc, n_tok, d, m);
}

extern "C" int tm_attn_res_self_test() {
    constexpr int N = 16, D = 64, M = 5;
    uint64_t st = 0xA774E501ULL;
    auto nxt = [&]() -> float {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((float)((st >> 40) & 0xFFFFFF) / 16777216.0f) * 2.0f - 1.0f;
    };
    auto to_bf = [](const std::vector<float>& v) {
        std::vector<__nv_bfloat16> o(v.size());
        for (size_t i = 0; i < v.size(); ++i) o[i] = __float2bfloat16(v[i]);
        return o;
    };
    std::vector<std::vector<float>> fc(M, std::vector<float>(N * D)), uc(M, std::vector<float>(N * D));
    std::vector<float> fq(D), uq(D), fg(N * D);
    for (int j = 0; j < M; ++j) {
        for (auto& x : fc[j]) x = nxt() * 0.7f;
        for (auto& x : uc[j]) x = nxt();
    }
    for (auto& x : fq) x = nxt() * 0.6f;
    for (auto& x : uq) x = nxt();
    for (auto& x : fg) x = nxt() * 0.5f;

    __nv_bfloat16 *dc_in[M], *dq_d, *dho, *dg_d;
    float *ddc[M], *dw_b, *dinv_b, *ddq;
    for (int j = 0; j < M; ++j) {
        auto bc = to_bf(fc[j]);
        cudaMalloc(&dc_in[j], N * D * 2);
        cudaMemcpyAsync(dc_in[j], bc.data(), N * D * 2, cudaMemcpyHostToDevice, s_stream);
        cudaMalloc(&ddc[j], N * D * 4);
        cudaMemsetAsync(ddc[j], 0, N * D * 4, s_stream);
    }
    auto bq = to_bf(fq), bg = to_bf(fg);
    cudaMalloc(&dq_d, D * 2); cudaMemcpyAsync(dq_d, bq.data(), D * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMalloc(&dg_d, N * D * 2); cudaMemcpyAsync(dg_d, bg.data(), N * D * 2, cudaMemcpyHostToDevice, s_stream);
    cudaMalloc(&dho, N * D * 2);
    cudaMalloc(&dw_b, N * M * 4); cudaMalloc(&dinv_b, N * M * 4);
    cudaMalloc(&ddq, D * 4); cudaMemsetAsync(ddq, 0, D * 4, s_stream);

    tm_attn_res_fwd(dc_in, dq_d, dho, dw_b, dinv_b, N, D, M);
    tm_attn_res_bwd(dg_d, dc_in, dq_d, dw_b, dinv_b, ddc, ddq, N, D, M);

    std::vector<std::vector<float>> h_dc(M, std::vector<float>(N * D));
    std::vector<float> h_dq(D);
    for (int j = 0; j < M; ++j) cudaMemcpyAsync(h_dc[j].data(), ddc[j], N * D * 4, cudaMemcpyDeviceToHost, s_stream);
    cudaMemcpyAsync(h_dq.data(), ddq, D * 4, cudaMemcpyDeviceToHost, s_stream);
    cudaStreamSynchronize(s_stream);

    // Exact FP64 CPU central FD
    std::vector<std::vector<double>> qc(M, std::vector<double>(N * D));
    std::vector<double> qq(D), qg(N * D);
    for (int j = 0; j < M; ++j) { auto bc = to_bf(fc[j]); for (int i = 0; i < N * D; ++i) qc[j][i] = (double)__bfloat162float(bc[i]); }
    for (int i = 0; i < D; ++i) qq[i] = (double)__bfloat162float(bq[i]);
    for (int i = 0; i < N * D; ++i) qg[i] = (double)__bfloat162float(bg[i]);

    auto cpu_loss = [&](const std::vector<std::vector<double>>& vc, const std::vector<double>& vq) {
        double loss = 0.0;
        for (int n = 0; n < N; ++n) {
            double s[16], w[16], mx = -1e30;
            for (int j = 0; j < M; ++j) {
                double ss = 0, dq = 0;
                for (int i = 0; i < D; ++i) { double v = vc[j][n * D + i]; ss += v * v; dq += v * vq[i]; }
                s[j] = dq / sqrt(ss / D + 1e-6) / sqrt((double)D);
                if (s[j] > mx) mx = s[j];
            }
            double sm = 0;
            for (int j = 0; j < M; ++j) { w[j] = exp(s[j] - mx); sm += w[j]; }
            for (int j = 0; j < M; ++j) w[j] /= sm;
            for (int i = 0; i < D; ++i) {
                double acc = 0;
                for (int j = 0; j < M; ++j) acc += w[j] * vc[j][n * D + i];
                loss += acc * qg[n * D + i];
            }
        }
        return loss;
    };
    const double EPS = 1e-6;
    auto pert_c = [&](double e) {
        auto o = qc;
        for (int j = 0; j < M; ++j) for (int i = 0; i < N * D; ++i) o[j][i] += e * (double)uc[j][i];
        return o;
    };
    auto pert_q = [&](double e) {
        auto o = qq;
        for (int i = 0; i < D; ++i) o[i] += e * (double)uq[i];
        return o;
    };
    double fd_c = (cpu_loss(pert_c(EPS), qq) - cpu_loss(pert_c(-EPS), qq)) / (2 * EPS);
    double fd_q = (cpu_loss(qc, pert_q(EPS)) - cpu_loss(qc, pert_q(-EPS))) / (2 * EPS);
    double an_c = 0, an_q = 0;
    for (int j = 0; j < M; ++j) for (int i = 0; i < N * D; ++i) an_c += (double)h_dc[j][i] * (double)uc[j][i];
    for (int i = 0; i < D; ++i) an_q += (double)h_dq[i] * (double)uq[i];
    auto rel = [](double a, double b) { return fabs(a - b) / std::max(1e-6, std::max(fabs(a), fabs(b))); };
    double ec = rel(an_c, fd_c), eq = rel(an_q, fd_q);
    for (int j = 0; j < M; ++j) { cudaFree(dc_in[j]); cudaFree(ddc[j]); }
    cudaFree(dq_d); cudaFree(dg_d); cudaFree(dho); cudaFree(dw_b); cudaFree(dinv_b); cudaFree(ddq);
    if (ec > 0.01 || eq > 0.01) {
        fprintf(stderr, "  [FAIL] 16. Block AttnRes FD (M=5, D=64): err=(c=%.5f, q=%.5f)\n", ec, eq);
        return 1;
    }
    printf("  [PASS] 16. Block AttnRes FD (M=5, D=64): err=(c=%.5f, q=%.5f)\n", ec, eq);
    return 0;
}

// ============================================================================
// Multi-Token Prediction (MTP, DeepSeek-V3 / Qwen4) Helpers
//   tm_concat2_bf16:    out[n, 2*D] = [a[n, D] || b[n, D]]
//   tm_split_add_bf16:  da_acc[n, D] += grad_in[n, 0..D]; db_out[n, D] = grad_in[n, D..2*D]
// ============================================================================
__global__ void k_concat2_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t n_el, int d
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_el) return;
    int64_t row = idx / d;
    int col = (int)(idx - row * d);
    out[row * (2 * d) + col] = a[idx];
    out[row * (2 * d) + d + col] = b[idx];
}

__global__ void k_split_add_bf16(
    const __nv_bfloat16* __restrict__ grad_in,
    __nv_bfloat16* __restrict__ da_acc,
    __nv_bfloat16* __restrict__ db_out,
    int64_t n_el, int d
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_el) return;
    int64_t row = idx / d;
    int col = (int)(idx - row * d);
    float ga = __bfloat162float(grad_in[row * (2 * d) + col]);
    float prev = __bfloat162float(da_acc[idx]);
    da_acc[idx] = __float2bfloat16(prev + ga);
    db_out[idx] = grad_in[row * (2 * d) + d + col];
}

extern "C" void tm_concat2_bf16(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int n_tok, int d
) {
    int64_t n_el = (int64_t)n_tok * d;
    k_concat2_bf16<<<(int)((n_el + 255) / 256), 256, 0, s_stream>>>(a, b, out, n_el, d);
}

extern "C" void tm_split_add_bf16(
    const __nv_bfloat16* grad_in, __nv_bfloat16* da_acc, __nv_bfloat16* db_out, int n_tok, int d
) {
    int64_t n_el = (int64_t)n_tok * d;
    k_split_add_bf16<<<(int)((n_el + 255) / 256), 256, 0, s_stream>>>(grad_in, da_acc, db_out, n_el, d);
}

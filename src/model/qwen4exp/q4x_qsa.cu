// qwen4exp QSA indexer kernels K22-K23. Owner: T1.3b.
// Built in ntransformer_q4x_precise (no fast math).
//
// Arithmetic follows the llama.cpp CPU graph (qwen4exp.cpp build_qsa_sel, ops.cpp):
// member sums in member order then one scale, RMS sums of squares in double, rope
// angles advanced by repeated float multiplication, ReLU head scores accumulated in
// head order. Explicit _rn intrinsics keep the compiler from contracting into FMAs.

#include "q4x_qsa.h"

#include <cuda_fp16.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace nt::q4x {
namespace {

constexpr int kNormThreads = 128;
constexpr int kScorePools = 64;      // pools per score block
constexpr int kScoreThreads = 256;
constexpr int kSelectThreads = 512;
constexpr int64_t kSelectCachePools = 10240;   // 40 KB of score keys, under 48 KB with statics
constexpr int kAttnThreads = 256;

void check_launch(const char* what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("q4x qsa: ") + what);
}

// ggml rms_norm then the gamma multiply, in place on one row in shared memory.
// Sum of squares in double, scale in float (ops.cpp ggml_compute_forward_rms_norm_f32).
__device__ void rms_norm_row(float* row, int d, float eps, const float* gamma, double* red) {
    double part = 0;
    for (int i = threadIdx.x; i < d; i += blockDim.x) part += double(__fmul_rn(row[i], row[i]));
    red[threadIdx.x] = part;
    __syncthreads();
    for (int width = blockDim.x / 2; width > 0; width /= 2) {
        if (threadIdx.x < width) red[threadIdx.x] += red[threadIdx.x + width];
        __syncthreads();
    }
    const float mean = float(red[0] / d);
    const float scale = 1.0f / sqrtf(__fadd_rn(mean, eps));
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x)
        row[i] = __fmul_rn(__fmul_rn(row[i], scale), gamma[i]);
    __syncthreads();
}

// A product rounded to f32 that the compiler cannot fuse into a neighbouring add: HIP's __fmul_rn
// is a plain a * b carrying the contract flag, so clang fuses it after inlining.
__device__ __forceinline__ float mul_rn(float a, float b) {
#if defined(__clang__) && !defined(__CUDACC__)
    _Pragma("clang fp contract(off)") return a * b;
#else
    return __fmul_rn(a, b);
#endif
}

// NEOX rope of dims [0, n_rot) at `pos`, pairs (k, k + n_rot/2), from `src` to `dst`.
// Angles as ggml_mrope_cache_init with every section at the same position. The pair update is
// what libggml-cpu.so executes for rotate_pairs<float> (gcc contracts it; objdump: vmulss then
// vfmsub231ss / vfmadd132ss): d0 = fma(x0, c, -rn(x1 s)), d1 = fma(x0, s, rn(x1 c)). The plain
// expression gave nvcc no fusion and clang the other operand pair, one f32 ulp off the oracle;
// at an F16 rounding midpoint that is one F16 ulp in a stored pooled key (Q8c, P2's three pools).
__device__ void rope_row(const float* src, float* dst, int d, int n_rot, int64_t pos,
                         float theta_scale) {
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        if (i >= n_rot) {
            dst[i] = src[i];
            continue;
        }
        const int k = i < half ? i : i - half;
        float theta = float(pos);
        for (int step = 0; step < k; ++step) theta = __fmul_rn(theta, theta_scale);
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = src[k], x1 = src[k + half];
        dst[i] = i < half ? fmaf(x0, c, -mul_rn(x1, s)) : fmaf(x0, s, mul_rn(x1, c));
    }
}

// The indexer cache of llama.cpp (llama_memory_hybrid_idx) has the attention K cache's type,
// F16 by default, and holds raw key | pooled key per cell: raw keys are rounded to F16 before
// they are pooled, and pooled keys are rounded to F16 when stored and read back for scoring.
__device__ __forceinline__ float f16_round(float x) { return __half2float(__float2half_rn(x)); }

// K22a: one block per completed pool.
__global__ void k_qsa_pool(const float* k_raw, const float* ring, int64_t p0, int64_t first_pool,
                           int kpool, int d, const float* k_norm, float eps, int n_rot,
                           float theta_scale, float* pooled) {
    extern __shared__ double smem_d[];
    double* red = smem_d;
    float* row = reinterpret_cast<float*>(red + blockDim.x);
    const int64_t j = first_pool + blockIdx.x;
    const float inv = 1.0f / float(kpool);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0;
        for (int m = 0; m < kpool; ++m) {
            const int64_t pos = j * kpool + m;
            const float* src = pos < p0 ? ring + (size_t)(pos % kpool) * d
                                        : k_raw + (size_t)(pos - p0) * d;
            const float v = f16_round(src[i]);
            acc = m == 0 ? v : __fadd_rn(acc, v);
        }
        row[i] = __fmul_rn(acc, inv);
    }
    __syncthreads();
    rms_norm_row(row, d, eps, k_norm, red);
    // Rotated to the pool's first member (llama-memory-hybrid-idx.cpp: new_pool_pos).
    float* out = pooled + (size_t)j * d;
    rope_row(row, out, d, n_rot, j * kpool, theta_scale);
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x) out[i] = f16_round(out[i]);
}

// Keeps the raw keys of the last kpool positions; runs after k_qsa_pool on the stream.
__global__ void k_qsa_ring(const float* k_raw, int64_t p0, int64_t n_tokens, int kpool, int d,
                           float* ring) {
    const int64_t keep = n_tokens < kpool ? n_tokens : kpool;
    const int64_t first = p0 + n_tokens - keep;
    for (int64_t idx = threadIdx.x; idx < keep * d; idx += blockDim.x) {
        const int64_t pos = first + idx / d;
        const int i = int(idx % d);
        ring[(size_t)(pos % kpool) * d + i] = k_raw[(size_t)(pos - p0) * d + i];
    }
}

// K22b: one block per (head, token), in place.
__global__ void k_qsa_query(float* q, int n_head, int d, int64_t p0, const float* q_norm,
                            float eps, int n_rot, float theta_scale) {
    extern __shared__ double smem_d[];
    double* red = smem_d;
    float* row = reinterpret_cast<float*>(red + blockDim.x);
    const int h = blockIdx.x;
    const int64_t t = blockIdx.y;
    float* x = q + ((size_t)t * n_head + h) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) row[i] = x[i];
    __syncthreads();
    rms_norm_row(row, d, eps, q_norm, red);
    rope_row(row, x, d, n_rot, p0 + t, theta_scale);
}

// K22c: kScorePools pools x one token per block; thread (head, pool) runs one ordered dot.
__global__ void k_qsa_scores(const float* q, const float* pooled, int n_head, int d, int kpool,
                             int64_t p0, int64_t score_stride, float weight, float* scores) {
    extern __shared__ float smem_f[];
    constexpr int ld = kScorePools + 1;
    float* qs = smem_f;                        // [n_head][d]
    float* tile = qs + n_head * d;             // [d][ld]
    float* part = tile + (size_t)d * ld;       // [n_head][kScorePools]
    const int64_t t = blockIdx.y;
    const int64_t nv = (p0 + t + 1) / kpool;
    const int64_t first = (int64_t)blockIdx.x * kScorePools;
    const int64_t avail64 = nv - first;
    const int avail = avail64 <= 0 ? 0 : (avail64 < kScorePools ? int(avail64) : kScorePools);
    for (int i = threadIdx.x; i < n_head * d; i += blockDim.x)
        qs[i] = q[(size_t)t * n_head * d + i];
    for (int idx = threadIdx.x; idx < avail * d; idx += blockDim.x) {
        const int row = idx / d, e = idx % d;
        tile[e * ld + row] = pooled[(size_t)(first + row) * d + e];
    }
    __syncthreads();
    for (int pair = threadIdx.x; pair < n_head * kScorePools; pair += blockDim.x) {
        const int h = pair / kScorePools, row = pair % kScorePools;
        if (row >= avail) continue;
        float dot = 0;
        for (int e = 0; e < d; ++e) dot = __fadd_rn(dot, __fmul_rn(qs[h * d + e], tile[e * ld + row]));
        // MAX(qk, 0.0f) as ops.cpp: NaN and -0 give +0.
        part[h * kScorePools + row] = __fmul_rn(dot > 0.0f ? dot : 0.0f, weight);
    }
    __syncthreads();
    for (int row = threadIdx.x; row < kScorePools; row += blockDim.x) {
        const int64_t j = first + row;
        if (j >= score_stride) continue;
        float score = -INFINITY;
        if (row < avail) {
            score = 0.0f;
            for (int h = 0; h < n_head; ++h) score = __fadd_rn(score, part[h * kScorePools + row]);
        }
        scores[(size_t)t * score_stride + j] = score;
    }
}

// Order-preserving map of a score to an unsigned key (larger key = ranks first):
// -0 equals +0, NaN maps below every number.
__device__ __forceinline__ uint32_t score_key(float f) {
    if (isnan(f)) return 0u;
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive block scan of one int per thread (Hillis-Steele over `buf`).
__device__ int32_t block_exclusive_scan(int32_t v, int32_t* buf) {
    buf[threadIdx.x] = v;
    __syncthreads();
    for (int off = 1; off < (int)blockDim.x; off *= 2) {
        const int32_t add = threadIdx.x >= (unsigned)off ? buf[threadIdx.x - off] : 0;
        __syncthreads();
        buf[threadIdx.x] += add;
        __syncthreads();
    }
    const int32_t inclusive = buf[threadIdx.x];
    __syncthreads();
    return inclusive - v;
}

// K23: one block per token row.
//  1. MSB-first radix select (4 x 8 bits) on the score keys finds S, the score of
//     the top_pools-th ranked pool, and `take`, how many pools scoring exactly S
//     make the cut.
//  2. Each thread owns a contiguous chunk of pools; block scans count the ties
//     before each chunk (ties are taken in ascending pool order: the lower index
//     wins) and place the chunk's selected pools, so the list comes out ascending.
//  3. The tail cells follow.
// Keys are cached in dynamic shared memory when the row fits (cache_cap pools).
__global__ void k_qsa_select(const float* scores, int64_t score_stride, int64_t p0, int kpool,
                             int top_pools, int64_t cache_cap, int32_t* cells,
                             int64_t sel_stride, int32_t* n_sel) {
    extern __shared__ uint32_t smem_u[];
    __shared__ uint32_t hist[256];
    __shared__ int32_t scan_buf[kSelectThreads];
    __shared__ uint32_t s_prefix;
    __shared__ int s_remaining;
    const int64_t t = blockIdx.x;
    const int64_t r = p0 + t;
    const int64_t nv = (r + 1) / kpool;
    const int nt = int((r + 1) % kpool);
    const float* row = scores + (size_t)t * score_stride;
    int32_t* out = cells + (size_t)t * sel_stride;

    if (nv <= top_pools) {
        // Dense: every cell 0..r.
        for (int64_t i = threadIdx.x; i <= r; i += blockDim.x) out[i] = int32_t(i);
        if (threadIdx.x == 0) n_sel[t] = int32_t(r + 1);
        return;
    }

    const bool cached = nv <= cache_cap;
    if (cached) {
        for (int64_t j = threadIdx.x; j < nv; j += blockDim.x) smem_u[j] = score_key(row[j]);
        __syncthreads();
    }
    auto key_at = [&](int64_t j) { return cached ? smem_u[j] : score_key(row[j]); };

    uint32_t prefix = 0, mask = 0;
    if (threadIdx.x == 0) s_remaining = top_pools;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = threadIdx.x; b < 256; b += blockDim.x) hist[b] = 0;
        __syncthreads();
        for (int64_t j = threadIdx.x; j < nv; j += blockDim.x) {
            const uint32_t key = key_at(j);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int remaining = s_remaining;
            uint32_t above = 0;
            int digit = 0;
            for (int b = 255; b >= 0; --b) {
                if (above + hist[b] >= uint32_t(remaining)) {
                    digit = b;
                    break;
                }
                above += hist[b];
            }
            s_remaining = remaining - int(above);
            s_prefix = prefix | (uint32_t(digit) << shift);
        }
        __syncthreads();
        prefix = s_prefix;
        mask |= 255u << shift;
    }
    const uint32_t cut = prefix;        // key of the top_pools-th ranked pool
    const int32_t take = s_remaining;   // pools with key == cut that make the cut

    const int64_t chunk = (nv + blockDim.x - 1) / blockDim.x;
    const int64_t lo = (int64_t)threadIdx.x * chunk;
    const int64_t hi = lo + chunk < nv ? lo + chunk : nv;
    int32_t above = 0, ties = 0;
    for (int64_t j = lo; j < hi; ++j) {
        const uint32_t key = key_at(j);
        above += key > cut;
        ties += key == cut;
    }
    const int32_t ties_before = block_exclusive_scan(ties, scan_buf);
    int32_t tie_take = take - ties_before;
    tie_take = tie_take < 0 ? 0 : (tie_take > ties ? ties : tie_take);
    int32_t slot = block_exclusive_scan(above + tie_take, scan_buf);
    for (int64_t j = lo; j < hi; ++j) {
        const uint32_t key = key_at(j);
        bool keep = key > cut;
        if (key == cut && tie_take > 0) {
            keep = true;
            --tie_take;
        }
        if (!keep) continue;
        for (int m = 0; m < kpool; ++m) out[(size_t)slot * kpool + m] = int32_t(j * kpool + m);
        ++slot;
    }
    const int64_t base = (int64_t)top_pools * kpool;
    for (int k = threadIdx.x; k < nt; k += blockDim.x) out[base + k] = int32_t(nv * kpool + k);
    if (threadIdx.x == 0) n_sel[t] = int32_t(base + nt);
}

__device__ __forceinline__ float f16_load(const uint16_t* p) {
    return __half2float(__ushort_as_half(*p));
}

__device__ float block_reduce(float v, float* red, bool is_max) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int width = blockDim.x / 2; width > 0; width /= 2) {
        if (threadIdx.x < width) {
            const float o = red[threadIdx.x + width];
            red[threadIdx.x] = is_max ? fmaxf(red[threadIdx.x], o) : __fadd_rn(red[threadIdx.x], o);
        }
        __syncthreads();
    }
    const float result = red[0];
    __syncthreads();
    return result;
}

// One block per query head: ordered scores, max, exp-sum and value sum over the list.
__global__ void k_qsa_attention(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                int n_q, int n_kv, int d, const int32_t* cells,
                                const int32_t* n_sel_p, float scale, float* out) {
    extern __shared__ float smem_f[];
    const int n = *n_sel_p;
    float* qs = smem_f;               // [d]
    float* red = qs + d;              // [blockDim]
    float* p = red + blockDim.x;      // [n]
    const int h = blockIdx.x;
    const int g = h / (n_q / n_kv);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = blockDim.x >> 5;
    for (int e = threadIdx.x; e < d; e += blockDim.x) qs[e] = q[(size_t)h * d + e];
    __syncthreads();
    for (int i = warp; i < n; i += n_warps) {
        const uint16_t* k = k_cache + ((size_t)cells[i] * n_kv + g) * d;
        float dot = 0;
        for (int e = lane; e < d; e += 32) dot = __fadd_rn(dot, __fmul_rn(qs[e], f16_load(k + e)));
        for (int off = 16; off > 0; off >>= 1) dot = __fadd_rn(dot, __shfl_xor_sync(0xffffffffu, dot, off));
        if (lane == 0) p[i] = __fmul_rn(dot, scale);
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) mx = fmaxf(mx, p[i]);
    mx = block_reduce(mx, red, true);
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(__fsub_rn(p[i], mx));
        p[i] = e;
        sum = __fadd_rn(sum, e);
    }
    sum = block_reduce(sum, red, false);
    const float inv = 1.0f / sum;
    for (int e = threadIdx.x; e < d; e += blockDim.x) {
        float acc = 0;
        for (int i = 0; i < n; ++i)
            acc = __fadd_rn(acc, __fmul_rn(p[i], f16_load(v_cache + ((size_t)cells[i] * n_kv + g) * d + e)));
        out[(size_t)h * d + e] = __fmul_rn(acc, inv);
    }
}

float rope_theta_scale(const QsaShape& s) {
    // ops.cpp: powf(freq_base, -2.0f/n_dims), computed on the host as ggml does.
    return std::pow(s.rope_theta, -2.0f / float(s.n_rot));
}

void require_shape(const QsaShape& s) {
    require(s.n_head > 0 && s.head_dim > 0 && s.kpool > 0 && s.top_pools > 0, "shape");
    require(s.n_rot >= 0 && s.n_rot % 2 == 0 && s.n_rot <= s.head_dim, "n_rot");
}

} // namespace

void qsa_state_alloc(QsaLayerState& st, const QsaShape& s, int64_t max_ctx) {
    require_shape(s);
    require(max_ctx > 0, "max_ctx");
    qsa_state_free(st);
    st.max_pools = max_ctx / s.kpool;
    const size_t ring_bytes = (size_t)s.kpool * s.head_dim * sizeof(float);
    const size_t pooled_bytes = (size_t)(st.max_pools > 0 ? st.max_pools : 1) * s.head_dim * sizeof(float);
    cudaError_t err = cudaMalloc(&st.k_ring, ring_bytes);
    if (err == cudaSuccess) err = cudaMalloc(&st.pooled, pooled_bytes);
    if (err == cudaSuccess) err = cudaMemset(st.k_ring, 0, ring_bytes);
    if (err == cudaSuccess) err = cudaMemset(st.pooled, 0, pooled_bytes);
    if (err != cudaSuccess) {
        qsa_state_free(st);
        throw std::runtime_error(std::string("qsa_state_alloc: ") + cudaGetErrorString(err));
    }
    st.n_tokens = 0;
}

void qsa_state_free(QsaLayerState& st) {
    if (st.k_ring) (void)cudaFree(st.k_ring);
    if (st.pooled) (void)cudaFree(st.pooled);
    st = QsaLayerState{};
}

void launch_qsa_append_keys(const QsaShape& s, QsaLayerState& st, const float* k_raw,
                            int64_t n_tokens, const float* k_norm, cudaStream_t stream) {
    require_shape(s);
    require(n_tokens >= 0, "n_tokens");
    if (n_tokens == 0) return;
    require(st.k_ring && st.pooled && k_raw && k_norm, "null pointer");
    const int64_t p0 = st.n_tokens;
    const QsaPoolRange pools = qsa_new_pools(p0, n_tokens, s.kpool);
    require(pools.first + pools.count <= st.max_pools, "context exceeds max_pools");
    const size_t shmem = kNormThreads * sizeof(double) + (size_t)s.head_dim * sizeof(float);
    if (pools.count > 0) {
        k_qsa_pool<<<(unsigned)pools.count, kNormThreads, shmem, stream>>>(
            k_raw, st.k_ring, p0, pools.first, s.kpool, s.head_dim, k_norm, s.eps, s.n_rot,
            rope_theta_scale(s), st.pooled);
        check_launch("k_qsa_pool");
    }
    k_qsa_ring<<<1, 256, 0, stream>>>(k_raw, p0, n_tokens, s.kpool, s.head_dim, st.k_ring);
    check_launch("k_qsa_ring");
    st.n_tokens = p0 + n_tokens;
}

void launch_qsa_query(const QsaShape& s, float* q, int64_t p0, int64_t n_tokens,
                      const float* q_norm, cudaStream_t stream) {
    require_shape(s);
    require(p0 >= 0 && n_tokens >= 0 && n_tokens <= 65535, "p0/n_tokens");
    if (n_tokens == 0) return;
    require(q && q_norm, "null pointer");
    const size_t shmem = kNormThreads * sizeof(double) + (size_t)s.head_dim * sizeof(float);
    k_qsa_query<<<dim3((unsigned)s.n_head, (unsigned)n_tokens), kNormThreads, shmem, stream>>>(
        q, s.n_head, s.head_dim, p0, q_norm, s.eps, s.n_rot, rope_theta_scale(s));
    check_launch("k_qsa_query");
}

void launch_qsa_scores(const QsaShape& s, const float* q, const float* pooled, int64_t p0,
                       int64_t n_tokens, int64_t score_stride, float* scores,
                       cudaStream_t stream) {
    require_shape(s);
    require(p0 >= 0 && n_tokens >= 0 && n_tokens <= 65535, "p0/n_tokens");
    if (n_tokens == 0) return;
    require(q && pooled && scores, "null pointer");
    require(score_stride >= qsa_visible_pools(p0 + n_tokens - 1, s.kpool) && score_stride > 0,
            "score_stride below the visible pools");
    const size_t shmem = ((size_t)s.n_head * s.head_dim + (size_t)s.head_dim * (kScorePools + 1) +
                          (size_t)s.n_head * kScorePools) * sizeof(float);
    require(shmem <= 48 * 1024, "score tile exceeds 48 KB of shared memory");
    const float weight = 1.0f / std::sqrt(float(s.head_dim));
    const dim3 grid((unsigned)((score_stride + kScorePools - 1) / kScorePools), (unsigned)n_tokens);
    k_qsa_scores<<<grid, kScoreThreads, shmem, stream>>>(q, pooled, s.n_head, s.head_dim, s.kpool,
                                                         p0, score_stride, weight, scores);
    check_launch("k_qsa_scores");
}

void launch_qsa_select(const QsaShape& s, const float* scores, int64_t score_stride,
                       int64_t p0, int64_t n_tokens, int32_t* cells, int64_t sel_stride,
                       int32_t* n_sel, cudaStream_t stream) {
    require_shape(s);
    require(p0 >= 0 && n_tokens >= 0, "p0/n_tokens");
    if (n_tokens == 0) return;
    require(scores && cells && n_sel, "null pointer");
    require(sel_stride >= qsa_max_sel(s), "sel_stride below qsa_max_sel");
    require(score_stride >= qsa_visible_pools(p0 + n_tokens - 1, s.kpool), "score_stride");
    const int64_t nv_max = qsa_visible_pools(p0 + n_tokens - 1, s.kpool);
    require(nv_max < 0x7fffffff / s.kpool, "context");
    const int64_t cache_cap = nv_max < kSelectCachePools ? nv_max : kSelectCachePools;
    k_qsa_select<<<(unsigned)n_tokens, kSelectThreads, (size_t)cache_cap * sizeof(uint32_t), stream>>>(
        scores, score_stride, p0, s.kpool, s.top_pools, cache_cap, cells, sel_stride, n_sel);
    check_launch("k_qsa_select");
}

void launch_qsa_attention_decode(const float* q, const uint16_t* k_cache,
                                 const uint16_t* v_cache, int n_q_heads, int n_kv_heads,
                                 int head_dim, const int32_t* cells, const int32_t* n_sel,
                                 int max_sel, float scale, float* out, cudaStream_t stream) {
    require(n_q_heads > 0 && n_kv_heads > 0 && n_q_heads % n_kv_heads == 0, "GQA heads");
    require(head_dim > 0 && max_sel > 0, "head_dim/max_sel");
    require(q && k_cache && v_cache && cells && n_sel && out, "null pointer");
    const size_t shmem = ((size_t)head_dim + kAttnThreads + (size_t)max_sel) * sizeof(float);
    require(shmem <= 48 * 1024, "cell list exceeds 48 KB of shared memory");
    k_qsa_attention<<<(unsigned)n_q_heads, kAttnThreads, shmem, stream>>>(
        q, k_cache, v_cache, n_q_heads, n_kv_heads, head_dim, cells, n_sel, scale, out);
    check_launch("k_qsa_attention");
}

} // namespace nt::q4x

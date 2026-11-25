// qwen4exp full-attention kernels K18-K21. Owner: T1.3a.
// Built in ntransformer_q4x_precise (no fast math): expf, cosf and sinf are
// the accurate library versions, and products and sums that mirror a ggml
// expression use explicit _rn intrinsics so the compiler cannot fuse them.

#include "q4x_attn.h"

#include <cmath>

// The shared HIP shim (cuda_to_hip.h) does not alias this error code.
#if (defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)) && !defined(cudaErrorInvalidValue)
#define cudaErrorInvalidValue hipErrorInvalidValue
#endif

namespace nt::q4x {
namespace {

constexpr int D = kAttnHeadDim;
constexpr int kThreads = D;          // one thread per head dim
constexpr int kWarps = kThreads / 32;
constexpr int kTileK = 32;           // cells per key tile (one per lane in the softmax step)
constexpr int kTileQPrefill = 16;    // queries per prefill block
constexpr int kKvPitch = D + 8;      // f16 row pitch in shared memory: 4-bank shift per row
constexpr int kDotLanes = 8;         // lanes per q.k dot product
static_assert(kThreads == 256, "the kernels assume 256 threads");

// ---------------------------------------------------------------- K18

// One block per (token, row): rows [0, n_head) are query heads, rows
// [n_head, n_head + n_head_kv) key heads. kTab (Q4X_PREFILL_Q8 prefill, launch_attn_qk_norm_rope_tab):
// the CPU oracle's arithmetic, cos / sin from cs_tab; kTab = false is the decode kernel, unchanged.
template <bool kTab>
__global__ void k_qk_norm_rope(const float* __restrict__ q_full, const float* __restrict__ k_raw,
                               const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                               const int32_t* __restrict__ pos4, int T, int n_head, int n_head_kv,
                               int n_rot, int sec0, int sec1, int sec2, int sec3, float theta_scale,
                               float freq_scale, float mscale, float eps, float* __restrict__ q_out,
                               float* __restrict__ gate_out, float* __restrict__ k_out,
                               const float* __restrict__ cs_tab) {
    __shared__ double red[kThreads];
    __shared__ float y[D];
    const int t = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const bool is_q = r < n_head;
    const int hh = is_q ? r : r - n_head;
    const float* src = is_q ? q_full + ((size_t)t * n_head + hh) * 2 * D : k_raw + ((size_t)t * n_head_kv + hh) * D;
    float* dst = is_q ? q_out + ((size_t)t * n_head + hh) * D : k_out + ((size_t)t * n_head_kv + hh) * D;
    const float* w = is_q ? q_norm : k_norm;

    if (is_q) gate_out[((size_t)t * n_head + hh) * D + d] = src[D + d];

    // ggml rms_norm: float squares summed in double, float mean and scale.
    const float x = src[d];
    red[d] = (double)__fmul_rn(x, x);
    __syncthreads();
    for (int s = kThreads / 2; s > 0; s >>= 1) {
        if (d < s) red[d] += red[d + s];
        __syncthreads();
    }
    const float mean = (float)(red[0] / (double)D);
    // the table form takes the correctly rounded sqrtf: HIP's __fsqrt_rn is the native approximation unless
    // OCML_BASIC_ROUNDED_OPERATIONS is defined (separate instantiations keep the decode kernel's code)
    float scale;
    if constexpr (kTab) scale = __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps)));
    else scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
    y[d] = __fmul_rn(__fmul_rn(x, scale), w[d]);
    __syncthreads();

    const int half = n_rot / 2;
    if (d < half) {
        // ggml_mrope_cache_init with is_imrope: the sector picks the position
        // stream; every stream's theta advances by theta_scale once per pair.
        const int sect_dims = sec0 + sec1 + sec2 + sec3;
        const int sector = d % sect_dims;
        int stream = 3;
        if (sector % 3 == 1 && sector < 3 * sec1) stream = 1;
        else if (sector % 3 == 2 && sector < 3 * sec2) stream = 2;
        else if (sector % 3 == 0 && sector < 3 * sec0) stream = 0;
        float c, s;
        if constexpr (kTab) {   // the host's libm cosf / sinf of the same theta (launch_attn_qk_norm_rope_tab)
            c = __fmul_rn(cs_tab[((size_t)t * half + d) * 2], mscale);
            s = __fmul_rn(cs_tab[((size_t)t * half + d) * 2 + 1], mscale);
        } else {
            float theta = (float)pos4[(size_t)stream * T + t];
            for (int i = 0; i < d; ++i) theta = __fmul_rn(theta, theta_scale);
            // rope_yarn with ext_factor 0: theta = freq_scale * theta; cos/sin * mscale.
            theta = __fmul_rn(freq_scale, theta);
            c = __fmul_rn(cosf(theta), mscale);
            s = __fmul_rn(sinf(theta), mscale);
        }
        const float x0 = y[d], x1 = y[d + half];
        if constexpr (kTab) {   // rotate_pairs as the oracle's libggml-cpu has it: x0*c - x1*s and x0*s + x1*c fused
            dst[d] = __fmaf_rn(x0, c, -__fmul_rn(x1, s));
            dst[d + half] = __fmaf_rn(x0, s, __fmul_rn(x1, c));
        } else {
            dst[d] = __fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s));
            dst[d + half] = __fadd_rn(__fmul_rn(x0, s), __fmul_rn(x1, c));
        }
    } else if (d >= n_rot) {
        dst[d] = y[d];
    }
}

// ---------------------------------------------------------------- K19

__global__ void k_kv_append(const float* __restrict__ k, const float* __restrict__ v, int n_head_kv, int cell0,
                            int capacity, __half* __restrict__ kc, __half* __restrict__ vc) {
    const int t = blockIdx.x, g = blockIdx.y, d = threadIdx.x;
    const size_t src = ((size_t)t * n_head_kv + g) * D + d;
    const size_t dst = ((size_t)g * capacity + cell0 + t) * D + d;
    kc[dst] = __float2half_rn(k[src]);
    vc[dst] = __float2half_rn(v[src]);
}

// ---------------------------------------------------------------- K20 / K21

// Attention of TQ consecutive queries of one head (blockIdx.y) against the
// f16 cache. Query qi of the tile sits at token t0 + qi and attends list
// positions [0, len(qi)): len = n_cells for a cell list (TQ == 1), or
// n_past + t + 1 for the dense causal range. Cells are visited in tiles of
// kTileK list positions with an online softmax.
//
// Bitwise independence from TQ: each (query, cell) score is one fixed-order
// dot product, each query's softmax update runs on its own warp with a fixed
// butterfly, and each output dim is one thread's sequential fma chain. A cell
// a query must not see contributes p = 0 exactly against a finite V, so its
// running max, sum and accumulator are unchanged.
//
// Verify windows (TQ == 1, grid.x = T): with n_cells_dev, query t reads its
// own list cells + t * cell_stride of n_cells_dev[t] entries (clamped to
// [0, cell_stride]); list entries outside the cache read cell 0 instead of
// faulting. Valid lists take exactly the decode path's instructions.
template <int TQ>
__global__ void __launch_bounds__(kThreads)
k_attn(const float* __restrict__ q, const float* __restrict__ gate, const __half* __restrict__ kc,
       const __half* __restrict__ vc, int capacity, const int32_t* __restrict__ cells, int n_cells,
       int cell_stride, const int32_t* __restrict__ n_cells_dev,
       int n_past, int T, int n_head, int group, float kq_scale, float* __restrict__ out) {
    __shared__ float s_q[TQ * D];
    __shared__ __align__(16) __half s_kv[kTileK * kKvPitch];
    __shared__ float s_p[TQ * kTileK];
    __shared__ float s_m[TQ], s_l[TQ], s_corr[TQ];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.y, g = h / group;
    const int t0 = blockIdx.x * TQ;
    const int nq = min(TQ, T - t0);
    const __half* kbase = kc + (size_t)g * capacity * D;
    const __half* vbase = vc + (size_t)g * capacity * D;

    for (int i = tid; i < TQ * D; i += kThreads) {
        const int qi = i / D;
        s_q[i] = qi < nq ? q[((size_t)(t0 + qi) * n_head + h) * D + (i % D)] : 0.0f;
    }
    if (tid < TQ) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    float acc[TQ];
#pragma unroll
    for (int qi = 0; qi < TQ; ++qi) acc[qi] = 0.0f;

    if (cells && n_cells_dev) {
        cells += (size_t)t0 * cell_stride;
        n_cells = min(max(n_cells_dev[t0], 0), cell_stride);
    }
    auto query_len = [&](int qi) { return cells ? n_cells : n_past + t0 + qi + 1; };
    const int max_len = query_len(nq - 1);
    // Loads one tile of f16 rows into s_kv in 16-byte chunks (rows are 512 B
    // in the cache and 528 B in shared memory, both 16-byte aligned). List
    // positions past max_len are zero (finite) and masked by the scores.
    constexpr int kChunks = D / 8;
    auto load_tile = [&](const __half* base, int c0, int tile_n) {
        for (int i = tid; i < kTileK * kChunks; i += kThreads) {
            const int j = i / kChunks, c = i % kChunks;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (j < tile_n) {
                int cell = c0 + j;
                if (cells) {
                    cell = cells[c0 + j];
                    if ((unsigned)cell >= (unsigned)capacity) cell = 0;
                }
                val = *reinterpret_cast<const uint4*>(base + (size_t)cell * D + c * 8);
            }
            *reinterpret_cast<uint4*>(s_kv + j * kKvPitch + c * 8) = val;
        }
    };

    for (int c0 = 0; c0 < max_len; c0 += kTileK) {
        const int tile_n = min(kTileK, max_len - c0);
        load_tile(kbase, c0, tile_n);
        __syncthreads();

        // Scores: kDotLanes lanes per (query, cell) pair. Lane r sums dims
        // r, r + 8, ... in order, then a fixed butterfly over the 8 lanes.
        const int sub = lane % kDotLanes;
        for (int base = 0; base < TQ * kTileK; base += kThreads / kDotLanes) {
            const int pair = base + tid / kDotLanes;
            const int qi = pair / kTileK, j = pair % kTileK;
            const bool live = pair < TQ * kTileK && qi < nq && c0 + j < query_len(qi);
            float part = 0.0f;
            if (live) {
                const float* qr = s_q + qi * D;
                const __half* kr = s_kv + j * kKvPitch;
                for (int dd = sub; dd < D; dd += kDotLanes)
                    part = __fmaf_rn(qr[dd], __half2float(kr[dd]), part);
            }
#pragma unroll
            for (int o = kDotLanes / 2; o > 0; o >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, o));
            if (sub == 0 && pair < TQ * kTileK) s_p[pair] = live ? __fmul_rn(part, kq_scale) : -INFINITY;
        }
        __syncthreads();

        // Online softmax, one warp per query, lane = cell of the tile.
        for (int qi = warp; qi < nq; qi += kWarps) {
            const float s = s_p[qi * kTileK + lane];
            float mt = s;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            const float m_old = s_m[qi];
            const float m_new = fmaxf(m_old, mt);
            float p = 0.0f, corr = 1.0f;
            if (m_new != -INFINITY) {
                p = s == -INFINITY ? 0.0f : expf(__fsub_rn(s, m_new));
                corr = expf(__fsub_rn(m_old, m_new));
            }
            float ps = p;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps = __fadd_rn(ps, __shfl_xor_sync(0xffffffffu, ps, o));
            s_p[qi * kTileK + lane] = p;   // each lane owns its entry: no intra-warp hazard
            if (lane == 0) {
                s_l[qi] = __fadd_rn(__fmul_rn(s_l[qi], corr), ps);
                s_m[qi] = m_new;
                s_corr[qi] = corr;
            }
        }
        __syncthreads();

        // V tile into the same buffer.
        load_tile(vbase, c0, tile_n);
        __syncthreads();

#pragma unroll
        for (int qi = 0; qi < TQ; ++qi) {
            if (qi < nq) {
                float a = __fmul_rn(acc[qi], s_corr[qi]);
                const float* pr = s_p + qi * kTileK;
                for (int j = 0; j < kTileK; ++j) a = __fmaf_rn(pr[j], __half2float(s_kv[j * kKvPitch + tid]), a);
                acc[qi] = a;
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int qi = 0; qi < TQ; ++qi) {
        if (qi < nq) {
            const size_t o = ((size_t)(t0 + qi) * n_head + h) * D + tid;
            const float l = s_l[qi];
            float r = l > 0.0f ? __fmul_rn(acc[qi], __fdiv_rn(1.0f, l)) : 0.0f;
            if (gate) {
                // ggml_vec_sigmoid_f32: 1 / (1 + expf(-x)), then ggml_mul.
                const float sg = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate[o])));
                r = __fmul_rn(r, sg);
            }
            out[o] = r;
        }
    }
}

bool shape_ok(const AttnShape& s) {
    const int sect = s.rope_sections[0] + s.rope_sections[1] + s.rope_sections[2] + s.rope_sections[3];
    return s.head_dim == D && s.n_head > 0 && s.n_head_kv > 0 && s.n_head % s.n_head_kv == 0 &&
           s.n_rot > 0 && s.n_rot % 2 == 0 && s.n_rot <= D && sect > 0;
}

} // namespace

void attn_text_positions(const int32_t* pos, int T, int32_t* pos4) {
    for (int t = 0; t < T; ++t) {
        pos4[t] = pos[t];
        pos4[T + t] = pos[t];
        pos4[2 * T + t] = pos[t];
        pos4[3 * T + t] = 0;
    }
}

cudaError_t launch_attn_qk_norm_rope(const AttnShape& shape, const float* q_full, const float* k_raw,
                                     const float* q_norm, const float* k_norm, const int32_t* pos4,
                                     int T, float* q_out, float* gate_out, float* k_out,
                                     cudaStream_t stream) {
    if (!shape_ok(shape) || T < 0) return cudaErrorInvalidValue;
    if (T == 0) return cudaSuccess;
    // Same host powf as ggml_compute_forward_rope_flt (ops.cpp:6391).
    const float theta_scale = powf(shape.rope_theta, -2.0f / (float)shape.n_rot);
    const dim3 grid(T, shape.n_head + shape.n_head_kv);
    k_qk_norm_rope<false><<<grid, kThreads, 0, stream>>>(
        q_full, k_raw, q_norm, k_norm, pos4, T, shape.n_head, shape.n_head_kv, shape.n_rot,
        shape.rope_sections[0], shape.rope_sections[1], shape.rope_sections[2], shape.rope_sections[3],
        theta_scale, shape.rope_freq_scale, shape.rope_attn_factor, shape.rms_eps, q_out, gate_out, k_out, nullptr);
    return cudaGetLastError();
}

void attn_rope_theta_table(const AttnShape& shape, const int32_t* pos4, int T, float* cs) {
    const int half = shape.n_rot / 2;
    const int sec0 = shape.rope_sections[0], sec1 = shape.rope_sections[1], sec2 = shape.rope_sections[2];
    const int sect_dims = sec0 + sec1 + sec2 + shape.rope_sections[3];
    const float theta_scale = powf(shape.rope_theta, -2.0f / (float)shape.n_rot);
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < half; ++d) {
            const int sector = d % sect_dims;
            int stream = 3;
            if (sector % 3 == 1 && sector < 3 * sec1) stream = 1;
            else if (sector % 3 == 2 && sector < 3 * sec2) stream = 2;
            else if (sector % 3 == 0 && sector < 3 * sec0) stream = 0;
            volatile float theta = (float)pos4[(size_t)stream * T + t];   // one rounded product per step
            for (int i = 0; i < d; ++i) theta = theta * theta_scale;
            const float th = shape.rope_freq_scale * theta;
            cs[((size_t)t * half + d) * 2] = cosf(th);
            cs[((size_t)t * half + d) * 2 + 1] = sinf(th);
        }
}

cudaError_t launch_attn_qk_norm_rope_tab(const AttnShape& shape, const float* q_full, const float* k_raw,
                                         const float* q_norm, const float* k_norm, const int32_t* pos4, const float* cs,
                                         int T, float* q_out, float* gate_out, float* k_out, cudaStream_t stream) {
    if (!shape_ok(shape) || T < 0 || !cs) return cudaErrorInvalidValue;
    if (T == 0) return cudaSuccess;
    const float theta_scale = powf(shape.rope_theta, -2.0f / (float)shape.n_rot);
    const dim3 grid(T, shape.n_head + shape.n_head_kv);
    k_qk_norm_rope<true><<<grid, kThreads, 0, stream>>>(
        q_full, k_raw, q_norm, k_norm, pos4, T, shape.n_head, shape.n_head_kv, shape.n_rot,
        shape.rope_sections[0], shape.rope_sections[1], shape.rope_sections[2], shape.rope_sections[3],
        theta_scale, shape.rope_freq_scale, shape.rope_attn_factor, shape.rms_eps, q_out, gate_out, k_out, cs);
    return cudaGetLastError();
}

cudaError_t launch_attn_kv_append(const AttnShape& shape, const float* k, const float* v, int cell0, int T,
                                  AttnKvCache cache, cudaStream_t stream) {
    if (!shape_ok(shape) || T < 0 || cell0 < 0 || cell0 + T > cache.capacity) return cudaErrorInvalidValue;
    if (T == 0) return cudaSuccess;
    k_kv_append<<<dim3(T, shape.n_head_kv), kThreads, 0, stream>>>(k, v, shape.n_head_kv, cell0, cache.capacity,
                                                                   cache.k, cache.v);
    return cudaGetLastError();
}

cudaError_t launch_attn_decode(const AttnShape& shape, const float* q, const float* gate, AttnKvCache cache,
                               const int32_t* cells, int n_cells, float* out, cudaStream_t stream) {
    if (!shape_ok(shape) || n_cells < 1) return cudaErrorInvalidValue;
    if (!cells && n_cells > cache.capacity) return cudaErrorInvalidValue;
    // Dense decode is prefill of one query at cell n_cells - 1 (same kernel body).
    k_attn<1><<<dim3(1, shape.n_head), kThreads, 0, stream>>>(
        q, gate, cache.k, cache.v, cache.capacity, cells, n_cells, 0, nullptr, cells ? 0 : n_cells - 1, 1,
        shape.n_head, shape.n_head / shape.n_head_kv, shape.kq_scale, out);
    return cudaGetLastError();
}

cudaError_t launch_attn_window(const AttnShape& shape, const float* q, const float* gate, AttnKvCache cache,
                               const int32_t* cells, int cell_stride, const int32_t* n_cells, int n_past, int T,
                               float* out, cudaStream_t stream) {
    if (!shape_ok(shape) || T < 0 || n_past < 0 || n_past + T > cache.capacity) return cudaErrorInvalidValue;
    if (cells && (!n_cells || cell_stride < 1)) return cudaErrorInvalidValue;
    if (T == 0) return cudaSuccess;
    // Query t is the decode of cell n_past + t: same kernel body, one query per block.
    k_attn<1><<<dim3(T, shape.n_head), kThreads, 0, stream>>>(
        q, gate, cache.k, cache.v, cache.capacity, cells, 0, cells ? cell_stride : 0, cells ? n_cells : nullptr,
        n_past, T, shape.n_head, shape.n_head / shape.n_head_kv, shape.kq_scale, out);
    return cudaGetLastError();
}

cudaError_t launch_attn_prefill(const AttnShape& shape, const float* q, const float* gate, AttnKvCache cache,
                                int n_past, int T, float* out, cudaStream_t stream) {
    if (!shape_ok(shape) || T < 0 || n_past < 0 || n_past + T > cache.capacity) return cudaErrorInvalidValue;
    if (T == 0) return cudaSuccess;
    const dim3 grid((T + kTileQPrefill - 1) / kTileQPrefill, shape.n_head);
    k_attn<kTileQPrefill><<<grid, kThreads, 0, stream>>>(
        q, gate, cache.k, cache.v, cache.capacity, nullptr, 0, 0, nullptr, n_past, T, shape.n_head,
        shape.n_head / shape.n_head_kv, shape.kq_scale, out);
    return cudaGetLastError();
}

} // namespace nt::q4x

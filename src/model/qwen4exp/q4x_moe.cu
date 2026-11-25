// qwen4exp router and expert kernels K4-K8 (Phase 4: expert type dispatch).
// Owner: T1.4, then T4.1. Built in ntransformer_q4x_precise (no fast math).
//
// Also hosts the K2 (Q4X_ACT_Q8) and K3 launchers: this is the precise-math
// translation unit, so the parity arithmetic is compiled here only.

#include "q4x_moe.h"
#include "q4x_gemv.cuh"
#include "q4x_iq.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace nt::q4x {
namespace {

constexpr int kThreads = 256;              // 8 warps per CTA
constexpr int kWarps   = kThreads / 32;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("q4x_moe: ") + what);
}

// ------------------------------------------------------------------ K2 ----

// One warp per Q8_0 block of 32 activations.
template<ActQ8Round R>
__global__ void k_q8_act_quantize(const float* __restrict__ x, int nblocks,
                                  int8_t* __restrict__ qs, float* __restrict__ d) {
    Q4X_NO_CONTRACT
    const int blk  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (blk >= nblocks) return;   // whole warps exit together
    const float v = x[(size_t)blk * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float dv = amax / 127.0f;
    int q;
    if constexpr (R == ActQ8Round::X86) {
        // quantize_row_q8_0, AVX: id = 127 / max, _mm256_round_ps nearest-even,
        // saturating packs.
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        q = (int)rintf(gemv::mul_rn(v, id));
        q = q > 127 ? 127 : (q < -128 ? -128 : q);
    } else {
        // quantize_row_q8_0_ref: id = 1 / d, roundf (half away from zero).
        const float id = dv != 0.0f ? 1.0f / dv : 0.0f;
        q = (int)roundf(gemv::mul_rn(v, id));
    }
    qs[(size_t)blk * 32 + lane] = (int8_t)q;
    if (lane == 0) d[blk] = __half2float(__float2half_rn(dv));
}

// Plain matrix, Generic order: warp per row.
__global__ void k_q8q8_generic(const uint8_t* __restrict__ W, const int8_t* __restrict__ aq,
                               const float* __restrict__ ad, float* __restrict__ y,
                               int rows, int cols) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const int nb = cols >> 5;
    const float s = gemv::q8q8_row_generic(W + (size_t)row * nb * 34u, aq, ad, nb, lane);
    if (lane == 0) y[row] = s;
}

// Plain matrix, Avx2 order: four rows per warp (8 lanes each).
__global__ void k_q8q8_avx2(const uint8_t* __restrict__ W, const int8_t* __restrict__ aq,
                            const float* __restrict__ ad, float* __restrict__ y,
                            int rows, int cols) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp * 4 >= rows) return;
    const int row = warp * 4 + (lane >> 3);
    const int nb = cols >> 5;
    const uint8_t* r = row < rows ? W + (size_t)row * nb * 34u : nullptr;
    const float s = gemv::q8q8_row_avx2(r, aq, ad, nb, lane & 7);
    if (row < rows && (lane & 7) == 0) y[row] = s;
}

// ------------------------------------------------------------------ K3 ----

template<typename T>
__global__ void k_dense_gemv(const T* __restrict__ W, const float* __restrict__ x,
                             float* __restrict__ y, int rows, int cols) {
    const int row  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float s = gemv::dense_row<T>(W + (size_t)row * cols, x, cols, lane);
    if (lane == 0) y[row] = s;
}

// ------------------------------------------------------------------ K7 ----

struct Cand {
    float v;
    int   i;
};

// Larger p first; equal p: lower index. NaN never beats anything.
__device__ __forceinline__ bool better(float v, int i, const Cand& c) {
    return v > c.v || (v == c.v && i < c.i);
}

__device__ __forceinline__ Cand warp_best(Cand c) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, c.v, o);
        const int   i = __shfl_xor_sync(0xffffffffu, c.i, o);
        if (better(v, i, c)) { c.v = v; c.i = i; }
    }
    return c;
}

constexpr int kNoIndex = 0x7fffffff;

__global__ void __launch_bounds__(kThreads)
k_router_topk(const float* __restrict__ in, RouterParams p, int32_t* __restrict__ ids,
              float* __restrict__ weights, float* __restrict__ probs_out, RouterMailbox mail) {
    Q4X_NO_CONTRACT
    // One row per CTA (decode launches one; prefill one per token): the same per-row code.
    in += (size_t)blockIdx.x * p.n_expert;
    ids += (size_t)blockIdx.x * p.n_used;
    weights += (size_t)blockIdx.x * p.n_used;
    if (probs_out) probs_out += (size_t)blockIdx.x * p.n_expert;
    __shared__ float  s_p[kRouterMaxExperts];
    __shared__ float  s_s[kRouterMaxExperts];   // Q4X_ROUTE_PRIOR: the selection scores
    __shared__ double s_red[kWarps];
    __shared__ float  s_redf[kWarps];
    __shared__ float  s_run[kRouterMaxExperts / 16];   // RouterParams::ggml_avx512: the run sums
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = p.n_expert;
    const bool prior = p.prior_res && p.prior > 0.0f && !p.input_is_probs;

    for (int e = tid; e < n; e += kThreads) {
        s_p[e] = in[e];
        if (prior) s_s[e] = p.prior_res[e] ? in[e] + p.prior : in[e];
    }
    __syncthreads();

    if (!p.input_is_probs) {
        // ggml_compute_forward_soft_max_f32: max, y = expf(x - max), sum in
        // double, then y *= float(1.0 / sum).
        float m = -INFINITY;
        for (int e = tid; e < n; e += kThreads) m = fmaxf(m, s_p[e]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) s_redf[warp] = m;
        __syncthreads();
        m = s_redf[0];
        for (int w = 1; w < kWarps; ++w) m = fmaxf(m, s_redf[w]);
        if (p.ggml_avx512) {
            // ggml_vec_soft_max_f32, __AVX512F__: y = ggml_v_expf(x - max) per 16-entry run, the run
            // summed by _mm512_reduce_add_ps (float), sum += double(run sum) in run order; the tail
            // (n % 16) as its scalar loop. One thread adds the runs, the order of the CPU loop.
            const int runs = n / 16;
            for (int e = tid; e < n; e += kThreads) {
                const float d = gemv::add_rn(s_p[e], -m);
                s_p[e] = e < runs * 16 ? gemv::expf_ggml_avx512(d) : gemv::expf_glibc(d);
            }
            __syncthreads();
            for (int c = tid; c < runs; c += kThreads) {
                float v[16];
#pragma unroll
                for (int q = 0; q < 16; ++q) v[q] = s_p[c * 16 + q];
#pragma unroll
                for (int q = 0; q < 8; ++q) v[q] = gemv::add_rn(v[q + 8], v[q]);
#pragma unroll
                for (int q = 0; q < 4; ++q) v[q] = gemv::add_rn(v[q + 4], v[q]);
                s_run[c] = gemv::add_rn(gemv::add_rn(v[0], v[2]), gemv::add_rn(v[1], v[3]));
            }
            __syncthreads();
            if (tid == 0) {
                double acc = 0.0;
                for (int c = 0; c < runs; ++c) acc += (double)s_run[c];
                for (int e = runs * 16; e < n; ++e) acc += (double)s_p[e];
                s_red[0] = acc;
            }
            __syncthreads();
            const float scale = (float)(1.0 / s_red[0]);
            for (int e = tid; e < n; e += kThreads) s_p[e] = gemv::mul_rn(s_p[e], scale);
            __syncthreads();
        } else {
            double sum = 0.0;
            for (int e = tid; e < n; e += kThreads) {
                const float y = expf(s_p[e] - m);
                s_p[e] = y;
                sum += (double)y;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (lane == 0) s_red[warp] = sum;
            __syncthreads();
            sum = 0.0;
            for (int w = 0; w < kWarps; ++w) sum += s_red[w];
            const float scale = (float)(1.0 / sum);
            for (int e = tid; e < n; e += kThreads) s_p[e] = gemv::mul_rn(s_p[e], scale);
            __syncthreads();
        }
    }
    if (probs_out)
        for (int e = tid; e < n; e += kThreads) probs_out[e] = s_p[e];

    // ggml_argsort_top_k (descending): n_used rounds of an argmax over the entries not taken yet.
    // `better` is a strict total order on the non-NaN entries (larger p, then lower index) and never
    // prefers a NaN, so each round's winner is unique whatever the reduction tree: one warp scanning
    // every entry from LDS (lane l: entries l + 32 j) gives the rounds of the block-wide version
    // without its 2 n_used barriers. y5: with the entries read from LDS in a loop of n / 32 trips per
    // round it ran 46-52 us per launch on gfx1201 (2.2 ms of each IQ2_XS decode token, on the host's
    // critical path through the mailbox); the unrolled register copy below runs 22.6 us.
    if (warp != 0) return;   // no barrier below
    uint32_t taken = 0;
    int sel_i = -1;      // lane k < n_used: round k's winner
    float sel_w = 0.0f;
    const float* score = prior ? s_s : s_p;
    // The lane's entries l + 32 j in registers, loaded once (constant indices after unrolling, no LDS
    // round trip or branch per entry and round); past n a NaN, which never wins.
    constexpr int kPerLane = kRouterMaxExperts / 32;
    float pv[kPerLane];
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) pv[j] = lane + 32 * j < n ? score[lane + 32 * j] : NAN;
    for (int k = 0; k < p.n_used; ++k) {
        Cand c{-INFINITY, kNoIndex};
#pragma unroll
        for (int j = 0; j < kPerLane; ++j)
            if (!((taken >> j) & 1u) && better(pv[j], lane + 32 * j, c)) { c.v = pv[j]; c.i = lane + 32 * j; }
        c = warp_best(c);
        if (c.i != kNoIndex && (c.i & 31) == lane) taken |= 1u << (c.i >> 5);
        if (lane == k && c.i != kNoIndex) { sel_i = c.i; sel_w = prior ? s_p[c.i] : c.v; }   // only NaN left: -1 / 0
    }

    // Lane k < n_used owns round k's pick. ggml_sum_rows (double accumulate in k order, float result),
    // ggml_clamp, ggml_div: every lane runs the same k-ordered sum over the shuffled weights, so each
    // gets the bits one thread's loop gave, and the n_used divisions and stores run in parallel.
    double acc = 0.0;
    for (int k = 0; k < p.n_used; ++k) acc += (double)__shfl_sync(0xffffffffu, sel_w, k);
    float wsum = (float)acc;
    wsum = fmaxf(fminf(wsum, INFINITY), kRouterSumClamp);
    const bool scaled = p.w_scale != 0.0f && p.w_scale != 1.0f;
    if (mail.host) {
        // Each word carries this launch's tag next to its id, so the host accepts a word only once it
        // holds this launch's value and needs no ordering between the stores (no system-scope fence).
        // One wave-wide store: a volatile host store waits for its PCIe completion, and one store per
        // word from a single thread paid that n_used times (gfx1201 ISA: s_wait_storecnt 0 around each
        // flat_store scope:SCOPE_SYS).
        int seq = 0;
        if (lane == 0) seq = atomicAdd(mail.counter, 1) + 1;   // one increment per launch
        const uint32_t tag = (uint32_t)__shfl_sync(0xffffffffu, seq, 0) & kRouterMailTagMask;
        if (lane < p.n_used) {
            volatile int32_t* h = mail.host;
            h[lane] = (int32_t)(tag << kRouterMailIdBits | (uint32_t)(sel_i + 1));
        }
    }
    if (lane < p.n_used) {
        float w = sel_w / wsum;
        if (scaled) w = gemv::mul_rn(w, p.w_scale);
        ids[lane] = sel_i;
        weights[lane] = w;
    }
}

// --------------------------------------------------------------- K4/K5 ----

enum TabMode : int { kTabF32 = 0, kTabGeneric = 1, kTabAvx2 = 2 };

// Batched Q8_0 GEMV over expert slots through a device pointer table.
// grid.y = count * mats; slot k = first + y / mats, matrix m = y % mats,
// W = tab[tab_off + m * n_used + k], y_m[k][rows] = W . act_k.
// act_k = x + k * act_stride (f32) or the Q8 view at the same element offset;
// act_stride = 0 shares one activation across slots.
template<int MODE>
__global__ void k_q8_tab(const uint8_t* const* __restrict__ tab, int tab_off, int n_used,
                         int first, int mats, const float* __restrict__ x,
                         const int8_t* __restrict__ aq, const float* __restrict__ ad,
                         int act_stride, float* __restrict__ y0, float* __restrict__ y1,
                         int rows, int cols) {
    const int k = first + (int)blockIdx.y / mats;
    const int m = (int)blockIdx.y % mats;
    const uint8_t* W = tab[tab_off + m * n_used + k];
    float* y = (m ? y1 : y0) + (size_t)k * rows;
    const int nb = cols >> 5;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if constexpr (MODE == kTabAvx2) {
        if (warp * 4 >= rows) return;
        const int row = warp * 4 + (lane >> 3);
        const uint8_t* r = row < rows ? W + (size_t)row * nb * 34u : nullptr;
        const float s = gemv::q8q8_row_avx2(r, aq + (size_t)k * act_stride,
                                            ad + (size_t)k * (act_stride >> 5), nb, lane & 7);
        if (row < rows && (lane & 7) == 0) y[row] = s;
    } else {
        if (warp >= rows) return;
        const uint8_t* r = W + (size_t)warp * nb * 34u;
        float s;
        if constexpr (MODE == kTabGeneric)
            s = gemv::q8q8_row_generic(r, aq + (size_t)k * act_stride,
                                       ad + (size_t)k * (act_stride >> 5), nb, lane);
        else
            s = gemv::q8f32_row(r, x + (size_t)k * act_stride, nb, lane);
        if (lane == 0) y[warp] = s;
    }
}

void launch_tab(const uint8_t* const* tab, int tab_off, int n_used, int first, int count,
                int mats, const float* x, const Q8Act* act, Q8DotOrder order, int act_stride,
                float* y0, float* y1, int rows, int cols, cudaStream_t stream) {
    require(n_used >= 1 && n_used <= kMaxExpertUsed, "n_used must be in [1, 16]");
    require(first >= 0 && count >= 0 && first + count <= n_used, "slot range out of bounds");
    require(rows > 0 && cols > 0 && cols % 32 == 0, "rows > 0 and cols % 32 == 0 required");
    if (count == 0) return;
    const dim3 grid_rows((rows + kWarps - 1) / kWarps, count * mats);
    const dim3 grid_quad((rows + 4 * kWarps - 1) / (4 * kWarps), count * mats);
    if (!act) {
        k_q8_tab<kTabF32><<<grid_rows, kThreads, 0, stream>>>(
            tab, tab_off, n_used, first, mats, x, nullptr, nullptr, act_stride, y0, y1, rows, cols);
    } else if (order == Q8DotOrder::Generic) {
        k_q8_tab<kTabGeneric><<<grid_rows, kThreads, 0, stream>>>(
            tab, tab_off, n_used, first, mats, nullptr, act->qs, act->d, act_stride, y0, y1, rows, cols);
    } else {
        k_q8_tab<kTabAvx2><<<grid_quad, kThreads, 0, stream>>>(
            tab, tab_off, n_used, first, mats, nullptr, act->qs, act->d, act_stride, y0, y1, rows, cols);
    }
}

// ------------------------------------------------------------ K5/K6/K8 ----

__global__ void k_silu_glu(const float* __restrict__ g, const float* __restrict__ u,
                           float* __restrict__ h, int n) {
    Q4X_NO_CONTRACT
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gv = g[i];
    h[i] = gemv::mul_rn(gv / (1.0f + expf(-gv)), u[i]);   // ggml_vec_swiglu_f32
}

__global__ void k_weighted_sum(const float* __restrict__ w, const float* __restrict__ yd,
                               int n_used, int hidden, float* __restrict__ out) {
    Q4X_NO_CONTRACT
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hidden) return;
    float acc = gemv::mul_rn(w[0], yd[i]);
    for (int k = 1; k < n_used; ++k)
        acc = gemv::add_rn(acc, gemv::mul_rn(w[k], yd[(size_t)k * hidden + i]));
    out[i] = acc;
}

// Q4X_ROUTE_TAIL_SKIP: thread 0 moves weight keep.idx[i] to slot i (idx increasing, idx[i] >= i,
// so the forward copy never reads a slot it already wrote) and zeroes slots [n_keep, n_used); the
// grid zeroes yd's rows [n_keep, n_used).
__global__ void k_route_tail_compact(float* __restrict__ w, float* __restrict__ yd, RouteKeep keep,
                                     int n_used, int hidden) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) {
        for (int k = 0; k < keep.n; ++k) w[k] = w[keep.idx[k]];
        for (int k = keep.n; k < n_used; ++k) w[k] = 0.0f;
    }
    const size_t tail = (size_t)(n_used - keep.n) * hidden;
    if (i < tail) yd[(size_t)keep.n * hidden + i] = 0.0f;
}

__global__ void k_shared_gate_add(const float* moe, const float* __restrict__ sh,
                                  const float* __restrict__ gate_logit, float* out, int n) {
    Q4X_NO_CONTRACT
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float sig = 1.0f / (1.0f + expf(-gate_logit[0]));   // ggml_vec_sigmoid_f32
    out[i] = gemv::add_rn(moe[i], gemv::mul_rn(sh[i], sig));
}

// ggml_compute_fp32_to_bf16: round to nearest even on the upper 16 bits; NaN stays a quiet NaN.
__global__ void k_round_bf16(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t u = __float_as_uint(x[i]);
    if ((u & 0x7fffffffu) > 0x7f800000u) u = (u >> 16 | 64u) << 16;
    else u = ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16) << 16;
    y[i] = __uint_as_float(u);
}

} // namespace

// ------------------------------------------------------------- public ----

void launch_round_bf16(const float* x, float* y, int n, cudaStream_t stream) {
    if (n <= 0) return;
    k_round_bf16<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(x, y, n);
}

ActQ8Mode parse_act_q8_mode(const char* value, bool* ok) {
    if (ok) *ok = true;
    ActQ8Mode m;
    if (!value || !*value || !std::strcmp(value, "0")) return m;
    if (!std::strcmp(value, "1") || !std::strcmp(value, "avx2")) {
        m.enabled = true; m.round = ActQ8Round::X86; m.order = Q8DotOrder::Avx2;
    } else if (!std::strcmp(value, "generic")) {
        m.enabled = true; m.round = ActQ8Round::X86; m.order = Q8DotOrder::Generic;
    } else if (!std::strcmp(value, "ref")) {
        m.enabled = true; m.round = ActQ8Round::Ref; m.order = Q8DotOrder::Generic;
    } else if (ok) {
        *ok = false;
    }
    return m;
}

ActQ8Mode act_q8_mode_from_env() { return parse_act_q8_mode(std::getenv("Q4X_ACT_Q8")); }

void launch_q8_act_quantize(const float* x, int n, int8_t* qs, float* d, ActQ8Round round,
                            cudaStream_t stream) {
    require(n > 0 && n % 32 == 0, "quantize: n % 32 == 0 required");
    const int nblocks = n / 32;
    const int grid = (nblocks + kWarps - 1) / kWarps;
    if (round == ActQ8Round::X86)
        k_q8_act_quantize<ActQ8Round::X86><<<grid, kThreads, 0, stream>>>(x, nblocks, qs, d);
    else
        k_q8_act_quantize<ActQ8Round::Ref><<<grid, kThreads, 0, stream>>>(x, nblocks, qs, d);
}

void launch_q8q8_gemv(const uint8_t* W, Q8Act act, float* y, int rows, int cols,
                      Q8DotOrder order, cudaStream_t stream) {
    require(rows > 0 && cols > 0 && cols % 32 == 0, "q8q8: rows > 0 and cols % 32 == 0 required");
    if (order == Q8DotOrder::Generic)
        k_q8q8_generic<<<(rows + kWarps - 1) / kWarps, kThreads, 0, stream>>>(
            W, act.qs, act.d, y, rows, cols);
    else
        k_q8q8_avx2<<<(rows + 4 * kWarps - 1) / (4 * kWarps), kThreads, 0, stream>>>(
            W, act.qs, act.d, y, rows, cols);
}

void launch_q8_gemv_act(const uint8_t* W, const float* x, float* y, int rows, int cols,
                        const ActQ8Ctx& act, cudaStream_t stream) {
    require(act.mode.enabled && act.qs && act.d, "q8 gemv act: Q4X_ACT_Q8 context required");
    launch_q8_act_quantize(x, cols, act.qs, act.d, act.mode.round, stream);
    launch_q8q8_gemv(W, Q8Act{act.qs, act.d}, y, rows, cols, act.mode.order, stream);
}

// K3 for f32 weights at DRAM bandwidth, bit-equal to k_dense_gemv<float>: lane l's fma chain over
// c = l, l + 32, ... in increasing c, then the same shfl_down tree. All 256 threads stage chunks of
// RB rows and of x into LDS with 16-byte loads (next chunk prefetched into registers) and warp
// w < RB runs row w's lane chains from LDS; chunks start at multiples of 32 columns, so the order
// is the warp-per-row order (same scheme as q4x_dense.cu's BF16 kernel). Needs W and x 16-byte
// aligned and cols % 4 == 0; launch_f32_gemv falls back to k_dense_gemv<float> otherwise.
constexpr int kF32StageElems = 1024;   // f32 elements of W staged per chunk (4 KiB)

template<int RB>
__global__ void __launch_bounds__(kThreads) k_f32_gemv_staged(const float* __restrict__ W,
                                                             const float* __restrict__ x,
                                                             float* __restrict__ y, int rows, int cols) {
    constexpr int KC = kF32StageElems / RB;   // columns per chunk
    constexpr int WP = RB * KC / 4;           // 16-byte W pieces per chunk
    constexpr int XP = KC / 4;
    constexpr int NW = (WP + kThreads - 1) / kThreads;
    constexpr int NX = (XP + kThreads - 1) / kThreads;
    static_assert(KC % 32 == 0, "chunks must keep the lane order");
    __shared__ __align__(16) float sw[RB * KC];
    __shared__ __align__(16) float sx[KC];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int r0 = blockIdx.x * RB;
    const int nr = min(RB, rows - r0);
    float4 pw[NW] = {};
    float4 px[NX] = {};
    auto fetch = [&](int k0) {
        const int kn = min(KC, cols - k0);
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int idx = t + i * kThreads, r = idx / (KC / 4), j = idx % (KC / 4);
            if (idx < WP && r < nr && j * 4 < kn)
                pw[i] = *reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * cols + k0 + j * 4);
        }
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int idx = t + i * kThreads;
            if (idx < XP && idx * 4 < kn) px[i] = *reinterpret_cast<const float4*>(x + k0 + idx * 4);
        }
    };
    auto store = [&](int k0) {
        const int kn = min(KC, cols - k0);
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int idx = t + i * kThreads, r = idx / (KC / 4), j = idx % (KC / 4);
            if (idx < WP && r < nr && j * 4 < kn) *reinterpret_cast<float4*>(&sw[r * KC + j * 4]) = pw[i];
        }
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int idx = t + i * kThreads;
            if (idx < XP && idx * 4 < kn) *reinterpret_cast<float4*>(&sx[idx * 4]) = px[i];
        }
    };

    float acc = 0.0f;
    fetch(0);
    for (int k0 = 0; k0 < cols; k0 += KC) {
        store(k0);
        __syncthreads();
        if (k0 + KC < cols) fetch(k0 + KC);
        if (warp < nr) {
            const int kn = min(KC, cols - k0);
            const float* w = sw + warp * KC;
#pragma unroll 8
            for (int c = lane; c < kn; c += 32) acc = __fmaf_rn(w[c], sx[c], acc);
        }
        __syncthreads();
    }
    if (warp >= nr) return;   // whole warps
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r0 + warp] = acc;
}

void launch_f32_gemv(const float* W, const float* x, float* y, int rows, int cols,
                     cudaStream_t stream) {
    require(rows > 0 && cols > 0, "f32 gemv: empty shape");
    const bool vec = cols % 4 == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0 &&
                     (reinterpret_cast<uintptr_t>(x) & 15) == 0;
    if (!vec)
        k_dense_gemv<float><<<(rows + kWarps - 1) / kWarps, kThreads, 0, stream>>>(W, x, y, rows, cols);
    else if (rows >= 2048)
        k_f32_gemv_staged<4><<<(rows + 3) / 4, kThreads, 0, stream>>>(W, x, y, rows, cols);
    else
        k_f32_gemv_staged<2><<<(rows + 1) / 2, kThreads, 0, stream>>>(W, x, y, rows, cols);
}

// k_f32_gemv_staged for NC activation columns (x column j at x + j * cols, output column j at
// y + j * ldy): each chunk of W is staged once and every column runs the single-column chain and
// tree on it, so column j has launch_f32_gemv's bits on that column for any NC (verify windows).
template<int RB, int NC>
__global__ void __launch_bounds__(kThreads) k_f32_gemv_staged_n(const float* __restrict__ W,
                                                               const float* __restrict__ x,
                                                               float* __restrict__ y, int rows, int cols, int ldy) {
    constexpr int KC = kF32StageElems / RB;
    constexpr int WP = RB * KC / 4;
    constexpr int XC = KC / 4;   // 16-byte x pieces per column and chunk
    constexpr int XP = NC * XC;
    constexpr int NW = (WP + kThreads - 1) / kThreads;
    constexpr int NX = (XP + kThreads - 1) / kThreads;
    static_assert(KC % 32 == 0, "chunks must keep the lane order");
    __shared__ __align__(16) float sw[RB * KC];
    __shared__ __align__(16) float sx[NC * KC];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int r0 = blockIdx.x * RB;
    const int nr = min(RB, rows - r0);
    float4 pw[NW] = {};
    float4 px[NX] = {};
    auto fetch = [&](int k0) {
        const int kn = min(KC, cols - k0);
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int idx = t + i * kThreads, r = idx / (KC / 4), j = idx % (KC / 4);
            if (idx < WP && r < nr && j * 4 < kn)
                pw[i] = *reinterpret_cast<const float4*>(W + (size_t)(r0 + r) * cols + k0 + j * 4);
        }
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int idx = t + i * kThreads, col = idx / XC, j = idx % XC;
            if (idx < XP && j * 4 < kn) px[i] = *reinterpret_cast<const float4*>(x + (size_t)col * cols + k0 + j * 4);
        }
    };
    auto store = [&](int k0) {
        const int kn = min(KC, cols - k0);
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int idx = t + i * kThreads, r = idx / (KC / 4), j = idx % (KC / 4);
            if (idx < WP && r < nr && j * 4 < kn) *reinterpret_cast<float4*>(&sw[r * KC + j * 4]) = pw[i];
        }
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int idx = t + i * kThreads, col = idx / XC, j = idx % XC;
            if (idx < XP && j * 4 < kn) *reinterpret_cast<float4*>(&sx[col * KC + j * 4]) = px[i];
        }
    };

    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
    fetch(0);
    for (int k0 = 0; k0 < cols; k0 += KC) {
        store(k0);
        __syncthreads();
        if (k0 + KC < cols) fetch(k0 + KC);
        if (warp < nr) {
            const int kn = min(KC, cols - k0);
            const float* w = sw + warp * KC;
#pragma unroll 4
            for (int c = lane; c < kn; c += 32) {
                const float wv = w[c];
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[j] = __fmaf_rn(wv, sx[j * KC + c], acc[j]);
            }
        }
        __syncthreads();
    }
    if (warp >= nr) return;   // whole warps
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        float a = acc[j];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) y[(size_t)j * ldy + r0 + warp] = a;
    }
}

template<int RB>
void f32_cols_launch(int nc, const float* W, const float* x, float* y, int rows, int cols, int ldy, cudaStream_t s) {
    const unsigned grid = (unsigned)((rows + RB - 1) / RB);
    switch (nc) {
        case 2: k_f32_gemv_staged_n<RB, 2><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy); break;
        case 3: k_f32_gemv_staged_n<RB, 3><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy); break;
        case 4: k_f32_gemv_staged_n<RB, 4><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy); break;
        case 5: k_f32_gemv_staged_n<RB, 5><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy); break;
        case 6: k_f32_gemv_staged_n<RB, 6><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy); break;
        case 7: k_f32_gemv_staged_n<RB, 7><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy); break;
        case 8: k_f32_gemv_staged_n<RB, 8><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy); break;
        default: require(false, "f32 gemv: columns outside 2..8");
    }
}

void launch_f32_gemv_cols(const float* W, const float* x, float* y, int rows, int cols, int ncols, int ldy,
                          cudaStream_t stream) {
    if (ldy == 0) ldy = rows;
    require(rows > 0 && cols > 0 && ncols >= 1 && ncols <= 8 && ldy >= rows, "f32 gemv cols: shape");
    const bool vec = cols % 4 == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0 &&
                     (reinterpret_cast<uintptr_t>(x) & 15) == 0;
    if (ncols == 1 || !vec) {   // per column: launch_f32_gemv's own choice
        for (int j = 0; j < ncols; ++j) launch_f32_gemv(W, x + (size_t)j * cols, y + (size_t)j * ldy, rows, cols, stream);
        return;
    }
    if (rows >= 2048) f32_cols_launch<4>(ncols, W, x, y, rows, cols, ldy, stream);
    else f32_cols_launch<2>(ncols, W, x, y, rows, cols, ldy, stream);
}

void launch_f16_gemv(const __half* W, const float* x, float* y, int rows, int cols,
                     cudaStream_t stream) {
    require(rows > 0 && cols > 0, "f16 gemv: empty shape");
    k_dense_gemv<__half><<<(rows + kWarps - 1) / kWarps, kThreads, 0, stream>>>(W, x, y, rows, cols);
}

void launch_router_topk(const float* logits, const RouterParams& p, int32_t* ids,
                        float* weights, float* probs, cudaStream_t stream, const RouterMailbox* mail) {
    require(p.n_expert >= 1 && p.n_expert <= kRouterMaxExperts, "router: n_expert in [1, 1024]");
    require(p.n_used >= 1 && p.n_used <= kMaxExpertUsed && p.n_used <= p.n_expert,
            "router: n_used in [1, min(16, n_expert)]");
    RouterMailbox m;
    if (mail && mail->host) {
        require(mail->counter != nullptr, "router: mailbox needs its device counter");
        m = *mail;
    }
    k_router_topk<<<1, kThreads, 0, stream>>>(logits, p, ids, weights, probs, m);
}

void launch_router_topk_rows(const float* logits, const RouterParams& p, int rows, int32_t* ids,
                             float* weights, cudaStream_t stream) {
    require(p.n_expert >= 1 && p.n_expert <= kRouterMaxExperts, "router: n_expert in [1, 1024]");
    require(p.n_used >= 1 && p.n_used <= kMaxExpertUsed && p.n_used <= p.n_expert,
            "router: n_used in [1, min(16, n_expert)]");
    if (rows <= 0) return;
    k_router_topk<<<rows, kThreads, 0, stream>>>(logits, p, ids, weights, nullptr, RouterMailbox{});
}

void launch_expert_gate_up(const uint8_t* const* tab, int n_used, int first, int count,
                           const float* x, const Q8Act* act, Q8DotOrder order,
                           float* g, float* u, ExpertShape shape, cudaStream_t stream) {
    launch_tab(tab, 0, n_used, first, count, 2, x, act, order, 0, g, u,
               shape.ff, shape.hidden, stream);
}

void launch_expert_silu_glu(const float* g, const float* u, float* h, int n,
                            cudaStream_t stream) {
    if (n <= 0) return;
    k_silu_glu<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(g, u, h, n);
}

void launch_expert_down(const uint8_t* const* tab, int n_used, int first, int count,
                        const float* h, const Q8Act* act, Q8DotOrder order,
                        float* yd, ExpertShape shape, cudaStream_t stream) {
    launch_tab(tab, 2 * n_used, n_used, first, count, 1, h, act, order, shape.ff, yd, yd,
               shape.hidden, shape.ff, stream);
}

void launch_expert_weighted_sum(const float* weights, const float* yd, int n_used,
                                int hidden, float* out, cudaStream_t stream) {
    require(n_used >= 1 && n_used <= kMaxExpertUsed, "weighted sum: n_used in [1, 16]");
    if (hidden <= 0) return;
    k_weighted_sum<<<(hidden + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        weights, yd, n_used, hidden, out);
}

void launch_route_tail_compact(float* weights, float* yd, const RouteKeep& keep, int n_used, int hidden,
                               cudaStream_t stream) {
    require(n_used >= 1 && n_used <= kMaxExpertUsed && keep.n >= 1 && keep.n <= n_used && hidden > 0,
            "route tail compact: n_keep in [1, n_used <= 16]");
    for (int k = 0; k < keep.n; ++k)
        require(keep.idx[k] >= k && keep.idx[k] < n_used && (k == 0 || keep.idx[k] > keep.idx[k - 1]),
                "route tail compact: kept slots increasing in [0, n_used)");
    const size_t n = std::max<size_t>(1, (size_t)(n_used - keep.n) * hidden);
    k_route_tail_compact<<<(unsigned)((n + kThreads - 1) / kThreads), kThreads, 0, stream>>>(weights, yd, keep,
                                                                                            n_used, hidden);
}

void launch_shared_gate_add(const float* moe, const float* sh, const float* gate_logit,
                            float* out, int n, cudaStream_t stream) {
    if (n <= 0) return;
    k_shared_gate_add<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        moe, sh, gate_logit, out, n);
}

} // namespace nt::q4x

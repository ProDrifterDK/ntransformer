// qwen4exp prefill kernels for the FP16 path (DESIGN-v2 6, DESIGN-v2b 6). Owner: Q8a.
// Built in ntransformer_q4x_precise (no fast math): the SwiGLU and the ordered reduce use the
// decode kernels' round-to-nearest arithmetic (q4x_moe.cu k_silu_glu, k_weighted_sum,
// k_shared_gate_add), so the only difference from decode is the FP16 GEMM itself.

#include "q4x_prefill.h"
#include "q4x_gemv.cuh"
#include "quant/gpu/gemv.h"

#include <stdexcept>
#include <string>

namespace nt::q4x {
namespace {

constexpr int kThreads = 256;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("q4x prefill: ") + what);
}

unsigned blocks_for(size_t n) { return (unsigned)((n + kThreads - 1) / kThreads); }

__global__ void k_to_f16(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = __float2half_rn(x[i]);
}

// ggml dequantize_row_q8_0: y = q * d in f32, then one round to f16.
__global__ void k_q8_0_to_f16(const uint8_t* __restrict__ src, int64_t n, __half* __restrict__ dst) {
    Q4X_NO_CONTRACT
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* blk = src + (i / 32) * 34;
    const float d = gemv::q8_scale(blk);
    const float q = (float)(int8_t)blk[2 + (i % 32)];
    dst[i] = __float2half_rn(gemv::mul_rn(q, d));
}

__global__ void k_bf16_to_f16(const uint16_t* __restrict__ src, int64_t n, __half* __restrict__ dst) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half_rn(__uint_as_float((uint32_t)src[i] << 16));
}

__global__ void k_gather_rows(const __half* __restrict__ src, const int32_t* __restrict__ rows, int n_rows,
                              int n, int src_rows, __half* __restrict__ dst) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n_rows * n) return;
    const int r = (int)(i / n), c = (int)(i % n);
    const int s = rows[r];
    if (s < 0 || s >= src_rows) {   // index assert: never read outside the activations; poison the row
        dst[i] = __float2half_rn(__int_as_float(0x7fc00000));
        return;
    }
    dst[i] = src[(size_t)s * n + c];
}

// h = swiglu(g, u) as k_silu_glu, g = gu[r][j], u = gu[r][ff + j]; then one round to f16.
__global__ void k_swiglu_f16(const float* __restrict__ gu, int n_rows, int ff, __half* __restrict__ h) {
    Q4X_NO_CONTRACT
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n_rows * ff) return;
    const size_t r = i / ff, j = i % ff;
    const float gv = gu[r * 2 * ff + j];
    const float uv = gu[r * 2 * ff + ff + j];
    h[i] = __float2half_rn(gemv::mul_rn(gv / (1.0f + expf(-gv)), uv));
}

// ggml_vec_swiglu_f32 over rows of `row` entries, the __AVX512F__ form: entries of a row's 16-wide runs
// take ggml_v_silu (x / (1 + ggml_v_expf(0 - x))) times g, the row's tail (row % 16) ggml_silu_f32's
// x / (1 + expf(-x)) with the oracle's libm expf.
__global__ void k_swiglu_ggml(const float* __restrict__ x, const float* __restrict__ g, float* __restrict__ h,
                              size_t n, int row) {
    Q4X_NO_CONTRACT
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xv = x[i];
    const bool run = (int)(i % (size_t)row) < row / 16 * 16;
    const float e = run ? gemv::expf_ggml_avx512(gemv::add_rn(0.0f, -xv)) : gemv::expf_glibc(-xv);
    h[i] = gemv::mul_rn(__fdiv_rn(xv, gemv::add_rn(1.0f, e)), g[i]);
}

// ---- hyper-connection ops in the CPU oracle's arithmetic (Q4X_PREFILL_Q8; libggml-cpu at e6d624b9a, its
// instructions checked: no FMA in dsv4_hc_pre / dsv4_hc_post) ----

// ggml_rms_norm then ggml_mul: sum += double(x * x) in order (ggml_float), mean = float(sum / n),
// scale = 1 / sqrtf(mean + eps), y = (x * scale) * w. One block per (stream, token); thread 0 adds.
constexpr int kHcMaxEmbd = 4096;
__global__ void k_hc_rmsnorm_ggml(const float* __restrict__ X, const float* __restrict__ norm, float* __restrict__ xn,
                                  int n_embd, int hc, float eps) {
    Q4X_NO_CONTRACT
    __shared__ float sq[kHcMaxEmbd];
    __shared__ float s_scale;
    const int s = blockIdx.x, t = blockIdx.y;
    const size_t base = ((size_t)t * hc + s) * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) sq[i] = gemv::mul_rn(X[base + i], X[base + i]);
    __syncthreads();
    if (threadIdx.x == 0) {
        double sum = 0.0;
        for (int i = 0; i < n_embd; ++i) sum = __dadd_rn(sum, (double)sq[i]);
        const float mean = (float)(sum / (double)n_embd);
        s_scale = __fdiv_rn(1.0f, sqrtf(gemv::add_rn(mean, eps)));
    }
    __syncthreads();
    const float scale = s_scale;
    const float* g = norm + (size_t)s * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) xn[base + i] = gemv::mul_rn(gemv::mul_rn(X[base + i], scale), g[i]);
}

// ggml_scale(1 / hc) of the down|inject rows, then ggml_silu on the lr down columns of each row:
// ggml_vec_silu_f32's 16-wide runs take ggml_v_silu (ggml_v_expf), the row tail ggml_silu_f32 (libm expf).
__global__ void k_hc_split_ggml(float* __restrict__ li, float* __restrict__ lo, float* __restrict__ inject, int lr,
                                int hc, int n_tokens) {
    Q4X_NO_CONTRACT
    const int stride = lr + hc;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * stride) return;
    const int t = idx / stride, r = idx % stride;
    if (r >= lr && !inject) return;
    const float v = gemv::mul_rn(li[idx], 1.0f / (float)hc);
    li[idx] = v;
    if (r < lr) {
        const float e = r < lr / 16 * 16 ? gemv::expf_ggml_avx512(gemv::add_rn(0.0f, -v)) : gemv::expf_glibc(-v);
        lo[(size_t)t * lr + r] = __fdiv_rn(v, gemv::add_rn(1.0f, e));
    } else {
        inject[(size_t)t * hc + (r - lr)] = v;
    }
}

// dsv4_hc_pre (gated): sum = 0; sum += xn * (1 / (1 + expf(-g))) over the streams; mixed = (1 / hc) * sum.
__global__ void k_hc_gated_mean_ggml(const float* __restrict__ xn, const float* __restrict__ gate,
                                     float* __restrict__ mixed, int n_embd, int hc, int n_tokens) {
    Q4X_NO_CONTRACT
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * n_embd) return;
    const int t = idx / n_embd, i = idx % n_embd;
    const size_t base = (size_t)t * hc * n_embd + i;
    float sum = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const size_t k = base + (size_t)s * n_embd;
        sum = gemv::add_rn(sum, gemv::mul_rn(xn[k], gemv::sigmoid_glibc(gate[k])));
    }
    mixed[idx] = gemv::mul_rn(1.0f / (float)hc, sum);
}

// ggml_sigmoid(inject), ggml_scale(2), then dsv4_hc_post with comb NULL: x * post + residual.
__global__ void k_hc_combine_ggml(float* __restrict__ X, const float* __restrict__ b, const float* __restrict__ inject,
                                  int n_embd, int hc, int n_tokens) {
    Q4X_NO_CONTRACT
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * hc * n_embd) return;
    const int i = (int)(idx % n_embd);
    const int s = (int)((idx / n_embd) % hc);
    const int t = (int)(idx / ((size_t)n_embd * hc));
    const float pv = gemv::mul_rn(gemv::sigmoid_glibc(inject[(size_t)t * hc + s]), 2.0f);
    X[idx] = gemv::add_rn(gemv::mul_rn(b[(size_t)t * n_embd + i], pv), X[idx]);
}

// ---- PLE block (build_ple) in the oracle's arithmetic (Q4X_PREFILL_Q8) ----

// sum += double(v[i]) in order over n entries of shared memory, by thread 0 (ggml_rms_norm's ggml_float
// sum of x * x, ggml_vec_sum_f32): out[0] = float(sum), out[1] = float(sum / n), for every thread.
__device__ void ple_seq_sum(const float* sh, int n, float* out) {
    __syncthreads();
    if (threadIdx.x == 0) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s = __dadd_rn(s, (double)sh[i]);
        out[0] = (float)s;
        out[1] = (float)(s / (double)n);
    }
    __syncthreads();
}

// grid (hc, T), one block per stream of a token: key and query grouped rms_norms, s = sum_rows(kn * qn)
// * (1 / sqrtf(n_embd)), gate = sigmoid(sgn(s) * sqrtf(clamp(|s|, 1e-6, inf))), gated = v * gate and its
// grouped rms_norm times the conv norm weight.
__global__ void k_ple_gate_norm_ggml(const float* __restrict__ X, const float* __restrict__ key,
                                     const float* __restrict__ value, const float* __restrict__ nk,
                                     const float* __restrict__ nq, const float* __restrict__ nc, float* __restrict__ gate,
                                     float* __restrict__ gated, float* __restrict__ normed, int n_embd, int hc, float eps) {
    Q4X_NO_CONTRACT
    __shared__ float sh[kHcMaxEmbd];
    __shared__ float red[2];
    const int s = blockIdx.x, t = blockIdx.y;
    const size_t base = ((size_t)t * hc + s) * n_embd;
    const float* k = key + base;
    const float* x = X + base;
    const float* v = value + (size_t)t * n_embd;
    const size_t wo = (size_t)s * n_embd;
    auto rms_scale = [&](const float* a) {
        for (int i = threadIdx.x; i < n_embd; i += blockDim.x) sh[i] = gemv::mul_rn(a[i], a[i]);
        ple_seq_sum(sh, n_embd, red);
        return __fdiv_rn(1.0f, sqrtf(gemv::add_rn(red[1], eps)));
    };
    const float sk = rms_scale(k);
    const float sx = rms_scale(x);
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float kn = gemv::mul_rn(gemv::mul_rn(k[i], sk), nk[wo + i]);
        const float qn = gemv::mul_rn(gemv::mul_rn(x[i], sx), nq[wo + i]);
        sh[i] = gemv::mul_rn(kn, qn);
    }
    ple_seq_sum(sh, n_embd, red);
    const float sc = gemv::mul_rn(red[0], __fdiv_rn(1.0f, sqrtf((float)n_embd)));
    const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    const float mag = sqrtf(fminf(fmaxf(fabsf(sc), 1e-6f), INFINITY));
    const float g = gemv::sigmoid_glibc(gemv::mul_rn(sgn, mag));
    if (threadIdx.x == 0) gate[(size_t)t * hc + s] = g;
    __syncthreads();   // red is reused below
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        const float gv = gemv::mul_rn(v[i], g);
        gated[base + i] = gv;
        sh[i] = gemv::mul_rn(gv, gv);
    }
    ple_seq_sum(sh, n_embd, red);
    const float sg = __fdiv_rn(1.0f, sqrtf(gemv::add_rn(red[1], eps)));
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x)
        normed[base + i] = gemv::mul_rn(gemv::mul_rn(gated[base + i], sg), nc[wo + i]);
}

// The dilated causal conv as ggml's sum of shifted copies (conv = term_0, conv = conv + term_k), ggml_silu
// (ggml_v_silu: hc_dim is whole 16-wide runs), then X + (gated + silu(conv)). The history update is the
// decode path's kernel (k_ple_state_update copies values, no arithmetic).
__global__ void k_ple_conv_add_ggml(float* __restrict__ X, const float* __restrict__ gated,
                                    const float* __restrict__ normed, const float* __restrict__ w,
                                    const float* __restrict__ state, float* __restrict__ conv_out, int hc_dim,
                                    int kernel, int dilation, int n_tokens) {
    Q4X_NO_CONTRACT
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * hc_dim) return;
    const int t = (int)(idx / hc_dim), c = (int)(idx % hc_dim);
    const int hist = (kernel - 1) * dilation;
    float acc = 0.0f;
    for (int k = 0; k < kernel; ++k) {
        const int p = t - (kernel - 1 - k) * dilation;
        const float xv = p >= 0 ? normed[(size_t)p * hc_dim + c] : state[(size_t)(hist + p) * hc_dim + c];
        const float term = gemv::mul_rn(xv, w[(size_t)c * kernel + k]);
        acc = k == 0 ? term : gemv::add_rn(acc, term);
    }
    const float y = __fdiv_rn(acc, gemv::add_rn(1.0f, gemv::expf_ggml_avx512(gemv::add_rn(0.0f, -acc))));
    if (conv_out) conv_out[idx] = y;
    X[idx] = gemv::add_rn(X[idx], gemv::add_rn(gated[idx], y));
}

// ---- dense causal attention as the oracle's ggml_compute_forward_flash_attn_ext_tiled (F16 K/V, F32 Q,
// GGML_FA_TILE_KV 64; the tiled path runs when the ubatch has >= GGML_FA_TILE_Q = 64 queries) ----
// One block of 256 threads per (query t, head h); per KV tile of 64 cells that holds a visible cell:
// kq_j = (sum over d of fma(K_jd, Q_d, acc), d in order from 0) * scale, masked cells -inf; tile max;
// Mnew = max(M, max): if Mnew > M, ms = expf(M - Mnew) (libm) scales VKQ and S; S += the tile's
// ggml_vec_soft_max_f32 (ggml_v_expf per 16-run, run sums in float, added in double); VKQ_d = fma(V_jd, p_j,
// VKQ_d) over j in order. Out = VKQ * (1 / S), times ggml_sigmoid(gate). Cells past the query are skipped,
// which equals ggml's p = 0 terms against finite V.
constexpr int kFaTileKv = 64;
__global__ void __launch_bounds__(kAttnHeadDim)
k_attn_prefill_ggml(const float* __restrict__ q, const float* __restrict__ gate, const __half* __restrict__ kc,
                    const __half* __restrict__ vc, int capacity, int n_past, int n_head, int group, float kq_scale,
                    float* __restrict__ out) {
    Q4X_NO_CONTRACT
    constexpr int D = kAttnHeadDim;
    __shared__ float sq[D];
    __shared__ float sp[kFaTileKv];
    __shared__ float s_m, s_s, s_ms;
    __shared__ int s_rescale;
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, g = h / group;
    const int pos = n_past + t;   // the query sees cells 0..pos
    const __half* kb = kc + (size_t)g * capacity * D;
    const __half* vb = vc + (size_t)g * capacity * D;
    sq[d] = q[((size_t)t * n_head + h) * D + d];
    if (d == 0) { s_m = -INFINITY; s_s = 0.0f; }
    float acc = 0.0f;
    __syncthreads();
    for (int c0 = 0; c0 <= pos; c0 += kFaTileKv) {
        if (d < kFaTileKv) {
            float kq = -INFINITY;
            const int cell = c0 + d;
            if (cell <= pos) {
                const __half* kr = kb + (size_t)cell * D;
                float a = 0.0f;
                for (int i = 0; i < D; ++i) a = __fmaf_rn(__half2float(kr[i]), sq[i], a);
                kq = gemv::add_rn(gemv::mul_rn(a, kq_scale), 0.0f);
            }
            sp[d] = kq;
        }
        __syncthreads();
        if (d == 0) {
            float mx = -INFINITY;
            for (int j = 0; j < kFaTileKv; ++j) mx = fmaxf(mx, sp[j]);
            const float m_old = s_m, m_new = fmaxf(m_old, mx);
            s_rescale = m_new > m_old;
            if (m_new > m_old) {
                s_ms = gemv::expf_glibc(gemv::add_rn(m_old, -m_new));
                s_s = gemv::mul_rn(s_s, s_ms);
            }
            s_m = m_new;
        }
        __syncthreads();
        if (s_rescale) acc = gemv::mul_rn(acc, s_ms);
        if (d < kFaTileKv) sp[d] = gemv::expf_ggml_avx512(gemv::add_rn(sp[d], -s_m));
        __syncthreads();
        if (d == 0) {
            double sum = 0.0;
            for (int r = 0; r < kFaTileKv / 16; ++r) {
                float v[16];
                for (int k = 0; k < 16; ++k) v[k] = sp[r * 16 + k];
                for (int k = 0; k < 8; ++k) v[k] = gemv::add_rn(v[k + 8], v[k]);
                for (int k = 0; k < 4; ++k) v[k] = gemv::add_rn(v[k + 4], v[k]);
                sum = __dadd_rn(sum, (double)gemv::add_rn(gemv::add_rn(v[0], v[2]), gemv::add_rn(v[1], v[3])));
            }
            s_s = (float)__dadd_rn((double)s_s, sum);
        }
        const int n_vis = min(kFaTileKv, pos - c0 + 1);
        for (int j = 0; j < n_vis; ++j) acc = __fmaf_rn(__half2float(vb[(size_t)(c0 + j) * D + d]), sp[j], acc);
        __syncthreads();
    }
    const float S = s_s;
    const float s_inv = S == 0.0f ? 0.0f : __fdiv_rn(1.0f, S);
    const size_t o = ((size_t)t * n_head + h) * D + d;
    out[o] = gemv::mul_rn(gemv::mul_rn(acc, s_inv), gemv::sigmoid_glibc(gate[o]));
}

// The new history: the last hist entries of [state | normed] (k_ple_state_update's copy).
constexpr int kPleMaxHist = 32;
__global__ void k_ple_state_ggml(float* __restrict__ state, const float* __restrict__ normed, int hc_dim, int hist,
                                 int n_tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float v[kPleMaxHist];
    for (int j = 0; j < hist; ++j) {
        const int p = n_tokens + j;
        v[j] = p < hist ? state[(size_t)p * hc_dim + c] : normed[(size_t)(p - hist) * hc_dim + c];
    }
    for (int j = 0; j < hist; ++j) state[(size_t)j * hc_dim + c] = v[j];
}

// Per token t: moe = sum_k w[t][k] * Y[pos[t][k]] in k order (k_weighted_sum), then
// out = moe + sh * sigmoid(gl[t]) (k_shared_gate_add).
// ggml: the shared gate's sigmoid with the oracle's libm expf (Q4X_PREFILL_Q8).
__global__ void k_moe_combine(const float* __restrict__ w, const float* __restrict__ Y,
                              const int32_t* __restrict__ pos, const float* __restrict__ sh,
                              const float* __restrict__ gl, int T, int n_used, int hidden, float* __restrict__ out,
                              bool ggml) {
    Q4X_NO_CONTRACT
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * hidden) return;
    const size_t t = i / hidden, c = i % hidden;
    const float* wt = w + t * n_used;
    const int32_t* pt = pos + t * n_used;
    const int n_pairs = T * n_used;
    float acc = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const int p = pt[k];
        if (p < 0 || p >= n_pairs) {   // index assert: never read outside Y
            out[i] = __int_as_float(0x7fc00000);
            return;
        }
        const float term = gemv::mul_rn(wt[k], Y[(size_t)p * hidden + c]);
        acc = k == 0 ? term : gemv::add_rn(acc, term);
    }
    const float sig = ggml ? gemv::sigmoid_glibc(gl[t]) : 1.0f / (1.0f + expf(-gl[t]));
    out[i] = gemv::add_rn(acc, gemv::mul_rn(sh[i], sig));
}

// Q8_0 W x q8_0 activations for T token columns (Q4X_PREFILL_Q8). Output (r, j) is K2's Avx2 order
// (q4x_gemv.cuh q8q8_row_avx2), the order of the llama.cpp CPU oracle's batched Q8_0 matmuls
// (llamafile tinyBLAS_Q0_AVX: gemm4xN / gemmMx4 / gemm<RM, RN>) and of its mul_mat_id experts
// (ggml_vec_dot_q8_0_q8_0 under __AVX2__): eight lane sums q_bk = sumi of elements 4k..4k+3 of block
// b, acc_k = fma(d_w * d_a, float(q_bk), acc_k) over b in order, then hsum_float_8. The int dots
// are exact, so the bits do not depend on the tile or on T. A CTA of 128 threads owns RT rows x TT
// columns; thread (rg, tg) owns rows rg * RPT + i and
// columns tg * 4 + j. K runs in chunks of kQ8MmKb blocks staged in LDS: weight blocks as 8 packed
// int8x4 words + scale, activation blocks likewise. Column j reads activation row tok[j] (tok null:
// j); a row outside [0, n_act) is not read and its column is written as NaN (index assert).
constexpr int kQ8MmThreads = 128;
constexpr int kQ8MmKb = 4;

template <int TT, int RPT>
__global__ void __launch_bounds__(kQ8MmThreads)
k_q8q8_gemm(const uint8_t* __restrict__ W, int rows, int nb, const int8_t* __restrict__ aq,
            const float* __restrict__ ad, const int32_t* __restrict__ tok, int n_act, int T,
            float* __restrict__ y, int ldy) {
    Q4X_NO_CONTRACT
    constexpr int TG = TT / 4;
    constexpr int RG = kQ8MmThreads / TG;
    constexpr int RT = RG * RPT;
    static_assert(TT % 4 == 0 && kQ8MmThreads % TG == 0, "tile shape");
    __shared__ int sw[RT][kQ8MmKb][8];
    __shared__ float swd[RT][kQ8MmKb];
    __shared__ int sa[TT][kQ8MmKb][8];
    __shared__ float sad[TT][kQ8MmKb];
    __shared__ int stok[TT];
    const int tid = threadIdx.x;
    const int r0 = blockIdx.x * RT, t0 = blockIdx.y * TT;
    if (tid < TT) {
        const int j = t0 + tid;
        int a = -1;   // past T: not read, not written
        if (j < T) {
            a = tok ? tok[j] : j;
            if (a < 0 || a >= n_act) a = -2;   // bad row: not read, NaN written
        }
        stok[tid] = a;
    }
    const int tg = tid % TG, rg = tid / TG;
    float acc[RPT][4][8];   // the eight AVX2 lane accumulators of each output
#pragma unroll
    for (int i = 0; i < RPT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[i][j][k] = 0.0f;
    __syncthreads();
    for (int kb0 = 0; kb0 < nb; kb0 += kQ8MmKb) {
        for (int p = tid; p < RT * kQ8MmKb; p += kQ8MmThreads) {
            const int rr = p / kQ8MmKb, bb = p % kQ8MmKb, r = r0 + rr, b = kb0 + bb;
            float d = 0.0f;
            int v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (r < rows && b < nb) {
                const uint8_t* blk = W + ((size_t)r * nb + b) * 34u;
                d = gemv::q8_scale(blk);
                const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2);   // blocks are 2-byte aligned
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = (int)((uint32_t)q16[2 * k] | ((uint32_t)q16[2 * k + 1] << 16));
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) sw[rr][bb][k] = v[k];
            swd[rr][bb] = d;
        }
        for (int p = tid; p < TT * kQ8MmKb; p += kQ8MmThreads) {
            const int tt = p / kQ8MmKb, bb = p % kQ8MmKb, a = stok[tt], b = kb0 + bb;
            float d = 0.0f;
            int v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (a >= 0 && b < nb) {
                const int* q = reinterpret_cast<const int*>(aq + ((size_t)a * nb + b) * 32u);
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = q[k];
                d = ad[(size_t)a * nb + b];
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) sa[tt][bb][k] = v[k];
            sad[tt][bb] = d;
        }
        __syncthreads();
        const int nkb = min(kQ8MmKb, nb - kb0);
        for (int bb = 0; bb < nkb; ++bb) {
            int av[4][8];
            float da[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                da[j] = sad[tg * 4 + j][bb];
#pragma unroll
                for (int k = 0; k < 8; ++k) av[j][k] = sa[tg * 4 + j][bb][k];
            }
#pragma unroll
            for (int i = 0; i < RPT; ++i) {
                const int rr = rg * RPT + i;
                int wv[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) wv[k] = sw[rr][bb][k];
                const float dw = swd[rr][bb];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float dd = gemv::mul_rn(dw, da[j]);
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        acc[i][j][k] = __fmaf_rn(dd, (float)__dp4a(wv[k], av[j][k], 0), acc[i][j][k]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        const int r = r0 + rg * RPT + i;
        if (r >= rows) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tt = tg * 4 + j, a = stok[tt];
            if (a == -1) continue;
            // hsum_float_8: (a_k + a_{k+4}) for k < 4, then (r0 + r2) + (r1 + r3)
            const float* c = acc[i][j];
            const float r0 = gemv::add_rn(c[0], c[4]), r1 = gemv::add_rn(c[1], c[5]);
            const float r2 = gemv::add_rn(c[2], c[6]), r3 = gemv::add_rn(c[3], c[7]);
            const float sum = gemv::add_rn(gemv::add_rn(r0, r2), gemv::add_rn(r1, r3));
            y[(size_t)(t0 + tt) * ldy + r] = a == -2 ? __int_as_float(0x7fc00000) : sum;
        }
    }
}

// F32 W x f32 activations in the llama.cpp CPU oracle's order (launch_prefill_f32_gemm_ggml). NACC lane
// chains per output: chain q sums W[r][c] * x[t][c] over c = q mod NACC by fma, in c order (NACC 16:
// tinyBLAS<16, __m512>; 64: ggml_vec_dot_f32's four __m512 sums). Then NACC 64 folds lane p of the four
// vectors as (s0 + s2) + (s1 + s3) (GGML_F32x16_REDUCE) and both reduce 16 lanes as gcc's
// _mm512_reduce_add_ps: halves added (p, p + 8), then (p, p + 4), then (0, 2) and (1, 3), then the two.
// A CTA of 256 threads owns 16 rows x 16 columns, one output per thread; K runs in LDS chunks of 64.
// cols % 64 == 0; rows and columns past the tile edge are zero-filled and never written.
constexpr int kF32MmTile = 16;
constexpr int kF32MmKc = 64;

template <int NACC>
__global__ void __launch_bounds__(256)
k_f32_gemm_ggml(const float* __restrict__ W, int rows, int cols, const float* __restrict__ x, int T,
                float* __restrict__ y, int ldy) {
    Q4X_NO_CONTRACT
    static_assert(NACC == 16 || NACC == 64, "lane chains");
    __shared__ float sw[kF32MmTile][kF32MmKc + 1];
    __shared__ float sx[kF32MmTile][kF32MmKc + 1];
    const int tid = threadIdx.x, ri = tid / kF32MmTile, ti = tid % kF32MmTile;
    const int r0 = blockIdx.x * kF32MmTile, t0 = blockIdx.y * kF32MmTile;
    float acc[NACC];
#pragma unroll
    for (int q = 0; q < NACC; ++q) acc[q] = 0.0f;
    for (int c0 = 0; c0 < cols; c0 += kF32MmKc) {
        for (int p = tid; p < kF32MmTile * kF32MmKc; p += 256) {
            const int i = p / kF32MmKc, c = p % kF32MmKc;
            sw[i][c] = r0 + i < rows ? W[(size_t)(r0 + i) * cols + c0 + c] : 0.0f;
            sx[i][c] = t0 + i < T ? x[(size_t)(t0 + i) * cols + c0 + c] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < kF32MmKc; ++c) acc[c % NACC] = __fmaf_rn(sw[ri][c], sx[ti][c], acc[c % NACC]);
        __syncthreads();
    }
    const int r = r0 + ri, t = t0 + ti;
    if (r >= rows || t >= T) return;
    float v[16];
#pragma unroll
    for (int p = 0; p < 16; ++p)
        v[p] = NACC == 16 ? acc[p]
                          : gemv::add_rn(gemv::add_rn(acc[p], acc[(32 + p) % NACC]),
                                         gemv::add_rn(acc[(16 + p) % NACC], acc[(48 + p) % NACC]));
#pragma unroll
    for (int p = 0; p < 8; ++p) v[p] = gemv::add_rn(v[p + 8], v[p]);
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = gemv::add_rn(v[p + 4], v[p]);
    y[(size_t)t * ldy + r] = gemv::add_rn(gemv::add_rn(v[0], v[2]), gemv::add_rn(v[1], v[3]));
}

template <int TT, int RPT>
void q8q8_gemm_as(const uint8_t* W, int rows, int nb, Q8Act a, const int32_t* tok, int n_act, int T, float* y,
                  int ldy, cudaStream_t s) {
    constexpr int RT = kQ8MmThreads / (TT / 4) * RPT;
    const dim3 grid((unsigned)((rows + RT - 1) / RT), (unsigned)((T + TT - 1) / TT));
    k_q8q8_gemm<TT, RPT><<<grid, kQ8MmThreads, 0, s>>>(W, rows, nb, a.qs, a.d, tok, n_act, T, y, ldy);
}

} // namespace

void launch_prefill_q8q8_gemm(const uint8_t* W, int rows, int cols, Q8Act a, const int32_t* tok, int n_act, int T,
                              float* y, int ldy, cudaStream_t s) {
    if (T <= 0) return;
    if (ldy <= 0) ldy = rows;
    require(W && a.qs && a.d && y && rows > 0 && cols > 0 && cols % 32 == 0 && n_act > 0 && ldy >= rows &&
                (tok || T <= n_act) && (uintptr_t)W % 2 == 0 && (uintptr_t)a.qs % 4 == 0,
            "q8q8 gemm: arguments");
    const int nb = cols / 32;
    if (T <= 4)
        q8q8_gemm_as<4, 1>(W, rows, nb, a, tok, n_act, T, y, ldy, s);
    else if (T <= 8)
        q8q8_gemm_as<8, 1>(W, rows, nb, a, tok, n_act, T, y, ldy, s);
    else if (T <= 16)
        q8q8_gemm_as<16, 1>(W, rows, nb, a, tok, n_act, T, y, ldy, s);
    else
        q8q8_gemm_as<32, 2>(W, rows, nb, a, tok, n_act, T, y, ldy, s);
}

void launch_prefill_f32_gemm_ggml(const float* W, int rows, int cols, const float* x, int T, int n_rule, float* y,
                                  int ldy, cudaStream_t s) {
    if (T <= 0) return;
    if (ldy <= 0) ldy = rows;
    require(W && x && y && rows > 0 && cols > 0 && cols % kF32MmKc == 0 && ldy >= rows, "f32 gemm: arguments");
    const dim3 grid((unsigned)((rows + kF32MmTile - 1) / kF32MmTile), (unsigned)((T + kF32MmTile - 1) / kF32MmTile));
    if (rows % 4 == 0 && n_rule >= 2)   // llamafile_sgemm takes it (AVX-512 tinyBLAS)
        k_f32_gemm_ggml<16><<<grid, 256, 0, s>>>(W, rows, cols, x, T, y, ldy);
    else   // ggml's mul_mat falls back to ggml_vec_dot_f32
        k_f32_gemm_ggml<64><<<grid, 256, 0, s>>>(W, rows, cols, x, T, y, ldy);
}

void launch_prefill_swiglu_ggml(const float* g, const float* u, float* h, size_t n, int row, cudaStream_t s) {
    require(g && u && h && row > 0 && n % (size_t)row == 0, "swiglu ggml: arguments");
    if (n == 0) return;
    k_swiglu_ggml<<<blocks_for(n), kThreads, 0, s>>>(g, u, h, n, row);
}

void launch_prefill_hc_rmsnorm_ggml(const float* X, const float* norm, float* xn, int n_embd, int hc, int n_tokens,
                                    float eps, cudaStream_t s) {
    require(X && norm && xn && n_embd > 0 && n_embd <= kHcMaxEmbd && hc > 0, "hc rmsnorm ggml: arguments");
    if (n_tokens <= 0) return;
    k_hc_rmsnorm_ggml<<<dim3(hc, n_tokens), kThreads, 0, s>>>(X, norm, xn, n_embd, hc, eps);
}

void launch_prefill_hc_split_ggml(float* li, float* lo, float* inject, int lr, int hc, int n_tokens, cudaStream_t s) {
    require(li && lo && lr > 0 && hc > 0, "hc split ggml: arguments");
    if (n_tokens <= 0) return;
    k_hc_split_ggml<<<blocks_for((size_t)n_tokens * (lr + hc)), kThreads, 0, s>>>(li, lo, inject, lr, hc, n_tokens);
}

void launch_prefill_hc_gated_mean_ggml(const float* xn, const float* gate, float* mixed, int n_embd, int hc,
                                       int n_tokens, cudaStream_t s) {
    require(xn && gate && mixed && n_embd > 0 && hc > 0, "hc gated mean ggml: arguments");
    if (n_tokens <= 0) return;
    k_hc_gated_mean_ggml<<<blocks_for((size_t)n_tokens * n_embd), kThreads, 0, s>>>(xn, gate, mixed, n_embd, hc,
                                                                                    n_tokens);
}

void launch_prefill_hc_combine_ggml(float* X, const float* b, const float* inject, int n_embd, int hc, int n_tokens,
                                    cudaStream_t s) {
    require(X && b && inject && n_embd > 0 && hc > 0, "hc combine ggml: arguments");
    if (n_tokens <= 0) return;
    k_hc_combine_ggml<<<blocks_for((size_t)n_tokens * hc * n_embd), kThreads, 0, s>>>(X, b, inject, n_embd, hc,
                                                                                      n_tokens);
}

void launch_prefill_ple_ggml(float* X, const float* key, const float* value, const PleWeights& w, const PleDims& d,
                             int n_tokens, float* gate, float* gated, float* normed, float* conv_state,
                             cudaStream_t s, float* conv_out) {
    require(X && key && value && gate && gated && normed && conv_state && d.n_embd > 0 && d.n_embd <= kHcMaxEmbd &&
                d.hist() <= kPleMaxHist && d.kernel >= 1,
            "ple ggml: arguments");
    if (n_tokens <= 0) return;
    const int hd = d.hc_dim();
    k_ple_gate_norm_ggml<<<dim3(d.hc, n_tokens), kThreads, 0, s>>>(X, key, value, w.norm_key, w.norm_query,
                                                                    w.norm_conv, gate, gated, normed, d.n_embd, d.hc,
                                                                    d.eps);
    k_ple_conv_add_ggml<<<blocks_for((size_t)n_tokens * hd), kThreads, 0, s>>>(X, gated, normed, w.conv1d,
                                                                                conv_state, conv_out, hd, d.kernel,
                                                                                d.dilation, n_tokens);
    k_ple_state_ggml<<<blocks_for((size_t)hd), kThreads, 0, s>>>(conv_state, normed, hd, d.hist(), n_tokens);
}

void launch_prefill_attn_ggml(const AttnShape& shape, const float* q, const float* gate, AttnKvCache cache, int n_past,
                              int T, float* out, cudaStream_t s) {
    require(q && gate && out && cache.k && cache.v && shape.head_dim == kAttnHeadDim && shape.n_head_kv > 0 &&
                shape.n_head % shape.n_head_kv == 0 && n_past >= 0 && n_past + T <= cache.capacity,
            "attn ggml: arguments");
    if (T <= 0) return;
    k_attn_prefill_ggml<<<dim3(T, shape.n_head), kAttnHeadDim, 0, s>>>(q, gate, cache.k, cache.v, cache.capacity, n_past,
                                                                       shape.n_head, shape.n_head / shape.n_head_kv,
                                                                       shape.kq_scale, out);
}

void launch_prefill_to_f16(const float* x, __half* y, size_t n, cudaStream_t s) {
    if (n == 0) return;
    k_to_f16<<<blocks_for(n), kThreads, 0, s>>>(x, y, n);
}

bool prefill_dequant_supported(GGMLType t) {
    return t == GGMLType::Q8_0 || t == GGMLType::BF16 || quant::dequant_f16_fn(t) != nullptr;
}

void launch_prefill_dequant_f16(GGMLType t, const void* src, int64_t n, __half* dst, cudaStream_t s) {
    require(src && dst && n > 0, "dequant: null pointer or empty");
    if (t == GGMLType::Q8_0) {
        require(n % 32 == 0, "dequant: Q8_0 needs whole blocks");
        k_q8_0_to_f16<<<blocks_for((size_t)n), kThreads, 0, s>>>(static_cast<const uint8_t*>(src), n, dst);
        return;
    }
    if (t == GGMLType::BF16) {
        k_bf16_to_f16<<<blocks_for((size_t)n), kThreads, 0, s>>>(static_cast<const uint16_t*>(src), n, dst);
        return;
    }
    const quant::DequantF16Fn fn = quant::dequant_f16_fn(t);
    require(fn != nullptr, "dequant: type has no FP16 dequant");
    fn(src, n, dst, s);
}

void launch_prefill_gather_rows(const __half* src, int src_rows, const int32_t* rows, int n_rows, int n, __half* dst,
                                cudaStream_t s) {
    require(src && rows && dst && n > 0 && src_rows > 0, "gather: arguments");
    if (n_rows <= 0) return;
    k_gather_rows<<<blocks_for((size_t)n_rows * n), kThreads, 0, s>>>(src, rows, n_rows, n, src_rows, dst);
}

void launch_prefill_swiglu_f16(const float* gu, int n_rows, int ff, __half* h, cudaStream_t s) {
    require(gu && h && ff > 0, "swiglu: arguments");
    if (n_rows <= 0) return;
    k_swiglu_f16<<<blocks_for((size_t)n_rows * ff), kThreads, 0, s>>>(gu, n_rows, ff, h);
}

void launch_prefill_moe_combine(const float* w, const float* Y, const int32_t* pos, const float* sh, const float* gl,
                                int T, int n_used, int hidden, float* out, cudaStream_t s, bool ggml) {
    require(w && Y && pos && sh && gl && out && n_used >= 1 && n_used <= kMaxExpertUsed && hidden > 0,
            "combine: arguments");
    if (T <= 0) return;
    k_moe_combine<<<blocks_for((size_t)T * hidden), kThreads, 0, s>>>(w, Y, pos, sh, gl, T, n_used, hidden, out, ggml);
}

} // namespace nt::q4x

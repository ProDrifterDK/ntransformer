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

// Per token t: moe = sum_k w[t][k] * Y[pos[t][k]] in k order (k_weighted_sum), then
// out = moe + sh * sigmoid(gl[t]) (k_shared_gate_add).
__global__ void k_moe_combine(const float* __restrict__ w, const float* __restrict__ Y,
                              const int32_t* __restrict__ pos, const float* __restrict__ sh,
                              const float* __restrict__ gl, int T, int n_used, int hidden, float* __restrict__ out) {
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
    const float sig = 1.0f / (1.0f + expf(-gl[t]));
    out[i] = gemv::add_rn(acc, gemv::mul_rn(sh[i], sig));
}

// Q8_0 W x q8_0 activations for T token columns (Q4X_PREFILL_Q8). Output (r, j) is K2's Generic
// order (q4x_gemv.cuh q8q8_row_generic): sumf = 0, then per block b in order
// sumf += float(sumi_b) * (d_w * d_a), the int dot exact, so its bits do not depend on the tile or
// on T. A CTA of 128 threads owns RT rows x TT columns; thread (rg, tg) owns rows rg * RPT + i and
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
    float acc[RPT][4];
#pragma unroll
    for (int i = 0; i < RPT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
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
                    int s = 0;
#pragma unroll
                    for (int k = 0; k < 8; ++k) s = __dp4a(wv[k], av[j][k], s);
                    acc[i][j] = gemv::add_rn(acc[i][j], gemv::mul_rn((float)s, gemv::mul_rn(dw, da[j])));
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
            y[(size_t)(t0 + tt) * ldy + r] = a == -2 ? __int_as_float(0x7fc00000) : acc[i][j];
        }
    }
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
                                int T, int n_used, int hidden, float* out, cudaStream_t s) {
    require(w && Y && pos && sh && gl && out && n_used >= 1 && n_used <= kMaxExpertUsed && hidden > 0,
            "combine: arguments");
    if (T <= 0) return;
    k_moe_combine<<<blocks_for((size_t)T * hidden), kThreads, 0, s>>>(w, Y, pos, sh, gl, T, n_used, hidden, out);
}

} // namespace nt::q4x

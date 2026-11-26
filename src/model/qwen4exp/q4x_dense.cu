// qwen4exp dense GEMV and row dequant per weight format (q4x_dense.h). Owner: Q2.
// Built in ntransformer_q4x_precise (no fast math).
//
// The quantized formats are S3's (quant/gpu): the default path calls its q8_1 GEMV kernels; the
// parity path uses its ggml-exact per-element dequant. The q8_K activation quantizer below is an
// engine-native port of ggml quantize_row_q8_K_ref (llama.cpp e6d624b9a ggml/src/ggml-quants.c,
// the routine the oracle's x86 build calls on every ISA). MIT License, Copyright (c) 2023-2026 The
// ggml authors (third_party/NOTICE-ggml-strata.md).

#include "q4x_dense.h"
#include "q4x_moe.h"

#include "model/ds41/ds41_q8.cuh"
#include "quant/gpu/gemv.h"
#include "quant/gpu/vecdot_q.cuh"
#include "quant/gpu/vecdot_iq.cuh"

#include <cuda_fp16.h>

#include <stdexcept>
#include <string>

namespace nt::q4x {
namespace {

using namespace nt::quant;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kQK_K8 = 256;   // q8_K block

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("q4x_dense: ") + what);
}

unsigned blocks_for(int64_t n, int per) { return (unsigned)((n + per - 1) / per); }

// --------------------------------------------------------------------------- GEMV kernels ----

// BF16 weights, f32 activations; warp per row, lane-strided columns, xor butterfly.
__global__ void __launch_bounds__(kThreads) k_bf16_gemv(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                                       float* __restrict__ y, int rows, int cols) {
    const int row = (int)(((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;   // whole warps
    const uint16_t* w = W + (size_t)row * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc += __uint_as_float((uint32_t)w[c] << 16) * x[c];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// The same row values as k_bf16_gemv, bit for bit, at DRAM bandwidth. k_bf16_gemv's value is fixed
// by its order: lane l sums w[c] * x[c] (one fma per term) for c = l, l + 32, ... in increasing c,
// then the xor butterfly. That chain is serial, but the old kernel issued one 2-byte load per step
// (the 8 x 10240 inject GEMV ran 80 us in one CTA). Here all 256 threads stage a chunk of RB rows
// and of x into LDS with 16-byte loads, prefetching the next chunk into registers while warp w < RB
// runs row w's 32 lane chains over the chunk from LDS. Chunks start at multiples of KC (a multiple
// of 32), so every lane sees its columns in the same increasing order. RB = 2 rows per CTA below
// 2048 rows, 4 above (a scratch sweep of RB 1-8 and stages of 1-8 Ki elements at the model shapes:
// the small stage keeps more CTAs per CU). Needs W and x 16-byte aligned and cols % 8 == 0.
constexpr int kBf16StageElems = 2048;   // bf16 elements of W staged per chunk (4 KiB)

// A second matrix on the same x (W2 / y2 / rows2) may ride in the same grid: CTAs from nb1 on take
// its rows. Every row runs the same chain either way, so a pair launch gives two launches' bits.
template<int RB>
__global__ void __launch_bounds__(kThreads) k_bf16_gemv_staged(const uint16_t* __restrict__ W,
                                                              const float* __restrict__ x,
                                                              float* __restrict__ y, int rows, int cols,
                                                              const uint16_t* __restrict__ W2,
                                                              float* __restrict__ y2, int rows2, int nb1) {
    int bx = blockIdx.x;
    if (bx >= nb1) {
        W = W2;
        y = y2;
        rows = rows2;
        bx -= nb1;
    }
    constexpr int KC = kBf16StageElems / RB;   // columns per chunk
    constexpr int WP = RB * KC / 8;            // 16-byte W pieces per chunk
    constexpr int XP = KC / 4;                 // 16-byte x pieces per chunk
    constexpr int NW = (WP + kThreads - 1) / kThreads;
    constexpr int NX = (XP + kThreads - 1) / kThreads;
    static_assert(KC % 32 == 0 && KC % 8 == 0, "chunks must keep the lane order");
    __shared__ __align__(16) uint16_t sw[RB * KC];
    __shared__ __align__(16) float sx[KC];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int r0 = bx * RB;
    const int nr = min(RB, rows - r0);
    uint4 pw[NW] = {};
    float4 px[NX] = {};
    auto fetch = [&](int k0) {
        const int kn = min(KC, cols - k0);
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int idx = t + i * kThreads, r = idx / (KC / 8), j = idx % (KC / 8);
            if (idx < WP && r < nr && j * 8 < kn)
                pw[i] = *reinterpret_cast<const uint4*>(W + (size_t)(r0 + r) * cols + k0 + j * 8);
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
            const int idx = t + i * kThreads, r = idx / (KC / 8), j = idx % (KC / 8);
            if (idx < WP && r < nr && j * 8 < kn) *reinterpret_cast<uint4*>(&sw[r * KC + j * 8]) = pw[i];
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
            const uint16_t* w = sw + warp * KC;
#pragma unroll 8
            for (int c = lane; c < kn; c += 32) acc = __fmaf_rn(__uint_as_float((uint32_t)w[c] << 16), sx[c], acc);
        }
        __syncthreads();
    }
    if (warp >= nr) return;   // whole warps
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[r0 + warp] = acc;
}

bool bf16_vec(const uint16_t* W, const float* x, int cols) {
    return cols % 8 == 0 && (reinterpret_cast<uintptr_t>(W) & 15) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0;
}

void launch_bf16_gemv(const uint16_t* W, const float* x, float* y, int rows, int cols, cudaStream_t s) {
    if (!bf16_vec(W, x, cols)) {
        k_bf16_gemv<<<blocks_for(rows, kWarps), kThreads, 0, s>>>(W, x, y, rows, cols);
    } else if (rows >= 2048) {
        const unsigned nb = blocks_for(rows, 4);
        k_bf16_gemv_staged<4><<<nb, kThreads, 0, s>>>(W, x, y, rows, cols, W, y, rows, (int)nb);
    } else {
        const unsigned nb = blocks_for(rows, 2);
        k_bf16_gemv_staged<2><<<nb, kThreads, 0, s>>>(W, x, y, rows, cols, W, y, rows, (int)nb);
    }
}

// Two BF16 matrices on one x as one launch when both take the RB = 2 staged kernel (the small
// hc_mix down / inject pair: the 4-row inject GEMV alone is a latency-bound 2-CTA launch).
// Otherwise two launch_bf16_gemv calls.
void launch_bf16_gemv2(const uint16_t* W1, float* y1, int rows1, const uint16_t* W2, float* y2, int rows2,
                       const float* x, int cols, cudaStream_t s) {
    if (rows1 >= 2048 || rows2 >= 2048 || !bf16_vec(W1, x, cols) || !bf16_vec(W2, x, cols)) {
        launch_bf16_gemv(W1, x, y1, rows1, cols, s);
        launch_bf16_gemv(W2, x, y2, rows2, cols, s);
        return;
    }
    const unsigned nb1 = blocks_for(rows1, 2), nb2 = blocks_for(rows2, 2);
    k_bf16_gemv_staged<2><<<nb1 + nb2, kThreads, 0, s>>>(W1, x, y1, rows1, cols, W2, y2, rows2, (int)nb1);
}

// k_bf16_gemv_staged for NC activation columns (x column j at x + j * cols, y column-major
// y[j * rows + r]): each chunk of W is staged once and every column runs k_bf16_gemv_staged's chain
// on it (lane l: one fma per term over c = l, l + 32, ... in increasing c, then the xor butterfly),
// so column j has the single-column launch's bits for any NC. The verify window's dense GEMVs.
template<int RB, int NC>
__global__ void __launch_bounds__(kThreads) k_bf16_gemv_staged_n(const uint16_t* __restrict__ W,
                                                                const float* __restrict__ x,
                                                                float* __restrict__ y, int rows, int cols, int ldy,
                                                                const uint16_t* __restrict__ W2,
                                                                float* __restrict__ y2, int rows2, int ldy2, int nb1) {
    int bx = blockIdx.x;
    if (bx >= nb1) {
        W = W2;
        y = y2;
        rows = rows2;
        ldy = ldy2;
        bx -= nb1;
    }
    constexpr int KC = kBf16StageElems / RB;
    constexpr int WP = RB * KC / 8;
    constexpr int XC = KC / 4;                 // 16-byte x pieces per column and chunk
    constexpr int XP = NC * XC;
    constexpr int NW = (WP + kThreads - 1) / kThreads;
    constexpr int NX = (XP + kThreads - 1) / kThreads;
    static_assert(KC % 32 == 0 && KC % 8 == 0, "chunks must keep the lane order");
    __shared__ __align__(16) uint16_t sw[RB * KC];
    __shared__ __align__(16) float sx[NC * KC];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int r0 = bx * RB;
    const int nr = min(RB, rows - r0);
    uint4 pw[NW] = {};
    float4 px[NX] = {};
    auto fetch = [&](int k0) {
        const int kn = min(KC, cols - k0);
#pragma unroll
        for (int i = 0; i < NW; ++i) {
            const int idx = t + i * kThreads, r = idx / (KC / 8), j = idx % (KC / 8);
            if (idx < WP && r < nr && j * 8 < kn)
                pw[i] = *reinterpret_cast<const uint4*>(W + (size_t)r * cols + (size_t)r0 * cols + k0 + j * 8);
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
            const int idx = t + i * kThreads, r = idx / (KC / 8), j = idx % (KC / 8);
            if (idx < WP && r < nr && j * 8 < kn) *reinterpret_cast<uint4*>(&sw[r * KC + j * 8]) = pw[i];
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
            const uint16_t* w = sw + warp * KC;
#pragma unroll 4
            for (int c = lane; c < kn; c += 32) {
                const float wv = __uint_as_float((uint32_t)w[c] << 16);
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
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) y[(size_t)j * ldy + r0 + warp] = a;
    }
}

template<int RB>
void bf16_cols_launch(int nc, unsigned grid, const uint16_t* W, const float* x, float* y, int rows, int cols, int ldy,
                      const uint16_t* W2, float* y2, int rows2, int ldy2, int nb1, cudaStream_t s) {
    switch (nc) {
        case 2: k_bf16_gemv_staged_n<RB, 2><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy, W2, y2, rows2, ldy2, nb1); break;
        case 3: k_bf16_gemv_staged_n<RB, 3><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy, W2, y2, rows2, ldy2, nb1); break;
        case 4: k_bf16_gemv_staged_n<RB, 4><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy, W2, y2, rows2, ldy2, nb1); break;
        case 5: k_bf16_gemv_staged_n<RB, 5><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy, W2, y2, rows2, ldy2, nb1); break;
        case 6: k_bf16_gemv_staged_n<RB, 6><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy, W2, y2, rows2, ldy2, nb1); break;
        case 7: k_bf16_gemv_staged_n<RB, 7><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy, W2, y2, rows2, ldy2, nb1); break;
        case 8: k_bf16_gemv_staged_n<RB, 8><<<grid, kThreads, 0, s>>>(W, x, y, rows, cols, ldy, W2, y2, rows2, ldy2, nb1); break;
        default: require(false, "BF16 columns outside 2..8");
    }
}

// launch_bf16_gemv for nc columns, output column j at y + j * ldy; column j has launch_bf16_gemv's
// bits on that column.
void launch_bf16_gemv_cols(const uint16_t* W, const float* x, float* y, int rows, int cols, int ldy, int nc,
                           cudaStream_t s) {
    if (nc == 1 || !bf16_vec(W, x, cols) || cols % 4 != 0) {   // per column: launch_bf16_gemv's own choice
        for (int j = 0; j < nc; ++j) launch_bf16_gemv(W, x + (size_t)j * cols, y + (size_t)j * ldy, rows, cols, s);
        return;
    }
    if (rows >= 2048) {
        const unsigned nb = blocks_for(rows, 4);
        bf16_cols_launch<4>(nc, nb, W, x, y, rows, cols, ldy, W, y, rows, ldy, (int)nb, s);
    } else {
        const unsigned nb = blocks_for(rows, 2);
        bf16_cols_launch<2>(nc, nb, W, x, y, rows, cols, ldy, W, y, rows, ldy, (int)nb, s);
    }
}

// launch_bf16_gemv2 for nc columns (the pair as one launch when launch_bf16_gemv2 takes one).
void launch_bf16_gemv2_cols(const uint16_t* W1, float* y1, int rows1, int ldy1, const uint16_t* W2, float* y2,
                            int rows2, int ldy2, const float* x, int cols, int nc, cudaStream_t s) {
    if (nc == 1) {
        launch_bf16_gemv2(W1, y1, rows1, W2, y2, rows2, x, cols, s);
        return;
    }
    if (rows1 >= 2048 || rows2 >= 2048 || !bf16_vec(W1, x, cols) || !bf16_vec(W2, x, cols) || cols % 4 != 0) {
        launch_bf16_gemv_cols(W1, x, y1, rows1, cols, ldy1, nc, s);
        launch_bf16_gemv_cols(W2, x, y2, rows2, cols, ldy2, nc, s);
        return;
    }
    const unsigned nb1 = blocks_for(rows1, 2), nb2 = blocks_for(rows2, 2);
    bf16_cols_launch<2>(nc, nb1 + nb2, W1, x, y1, rows1, cols, ldy1, W2, y2, rows2, ldy2, (int)nb1, s);
}

// Parity path: f32 activations (already the oracle's quantized values) times the format's
// ggml-exact dequantized weights.
template<class F>
__global__ void __launch_bounds__(kThreads) k_gemv_deq(const uint8_t* __restrict__ W, const float* __restrict__ xf,
                                                      float* __restrict__ y, int rows, int cols) {
    const int row = (int)(((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint8_t* w = W + (size_t)row * (size_t)(cols / F::qk) * F::bs;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc += F::dequant(w, c) * xf[c];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

// ------------------------------------------------------------------ activation kernels ----

// xf[i] = float(qs[i]) * d[i / 32]: the value the oracle's q8_0 activation stands for (exact).
__global__ void k_q8_0_values(const int8_t* __restrict__ qs, const float* __restrict__ d, float* __restrict__ xf,
                              int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) xf[i] = (float)qs[i] * d[i / 32];
}

// quantize_row_q8_K_ref, then the represented values: per 256 block, max = the element of largest
// |x| (first one on ties, as the scalar loop's strict >), iscale = -127 / max,
// q = min(127, nearest_int(iscale * x)) (round half to even), d = 1 / iscale, xf = float(q) * d.
// An all-zero block gives zeros. One 256-thread CTA per block.
__global__ void __launch_bounds__(kQK_K8) k_q8_K_values(const float* __restrict__ x, float* __restrict__ xf) {
    __shared__ float s_ax[kQK_K8 / 32];
    __shared__ int s_ix[kQK_K8 / 32];
    const int64_t base = (int64_t)blockIdx.x * kQK_K8;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float v = x[base + t];
    float ax = fabsf(v);
    int ix = t;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float oa = __shfl_xor_sync(0xffffffffu, ax, o);
        const int oi = __shfl_xor_sync(0xffffffffu, ix, o);
        if (oa > ax || (oa == ax && oi < ix)) { ax = oa; ix = oi; }
    }
    if (lane == 0) { s_ax[warp] = ax; s_ix[warp] = ix; }
    __syncthreads();
    float amax = s_ax[0];
    int imax = s_ix[0];
    for (int w = 1; w < kQK_K8 / 32; ++w)
        if (s_ax[w] > amax || (s_ax[w] == amax && s_ix[w] < imax)) { amax = s_ax[w]; imax = s_ix[w]; }
    if (!(amax > 0.0f)) {   // amax == 0 (the oracle zeroes the block)
        xf[base + t] = 0.0f;
        return;
    }
    const float mx = x[base + imax];
    const float iscale = __fdiv_rn(-127.0f, mx);
    const float p = __fmul_rn(iscale, v);
    int q = (int)rintf(p);
    q = q < 127 ? q : 127;
    const float d = __fdiv_rn(1.0f, iscale);
    xf[base + t] = __fmul_rn((float)q, d);
}

// ------------------------------------------------------------------------ row dequant ----

template<class F>
__global__ void k_deq_rows(const void* __restrict__ src, int64_t n, float scale, float* __restrict__ dst) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = F::dequant(src, i);
    dst[i] = scale == 1.0f ? v : __fmul_rn(v, scale);
}

// ggml dequantize_row_q8_0: q * d.
__global__ void k_deq_rows_q8_0(const uint8_t* __restrict__ src, int64_t n, float scale, float* __restrict__ dst) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* blk = src + (size_t)(i / 32) * 34;
    const uint16_t dh = (uint16_t)(blk[0] | (blk[1] << 8));
    const float v = __fmul_rn((float)(int8_t)blk[2 + (i % 32)], __half2float(__ushort_as_half(dh)));
    dst[i] = scale == 1.0f ? v : __fmul_rn(v, scale);
}

// ----------------------------------------------------------------------------- dispatch ----

using DeqGemvFn = void (*)(const void*, const float*, float*, int, int, cudaStream_t);
using DeqRowsFn = void (*)(const void*, int64_t, float, float*, cudaStream_t);

template<class F>
void deq_gemv(const void* W, const float* xf, float* y, int rows, int cols, cudaStream_t s) {
    require(cols % F::qk == 0, "cols must be whole blocks");
    k_gemv_deq<F><<<blocks_for(rows, kWarps), kThreads, 0, s>>>(static_cast<const uint8_t*>(W), xf, y, rows, cols);
}

template<class F>
void deq_rows(const void* src, int64_t n, float scale, float* dst, cudaStream_t s) {
    require(n % F::qk == 0, "rows must be whole blocks");
    k_deq_rows<F><<<blocks_for(n, kThreads), kThreads, 0, s>>>(src, n, scale, dst);
}

template<class F>
constexpr int fmt_qk() { return F::qk; }

// The S3 formats; Fmt-generic helpers receive the format through f(F{}).
template<class Fn>
bool with_fmt(GGMLType t, Fn&& f) {
    switch ((int)t) {
        case (int)GGMLType::Q2_0:    f(FmtQ2_0{});    return true;
        case (int)GGMLType::IQ4_NL:  f(FmtIQ4_NL{});  return true;
        case (int)GGMLType::IQ4_XS:  f(FmtIQ4_XS{});  return true;
        case (int)GGMLType::Q6_K:    f(FmtQ6_K{});    return true;
        case (int)GGMLType::Q4_K:    f(FmtQ4_K{});    return true;
        case (int)GGMLType::Q5_1:    f(FmtQ5_1{});    return true;
        case (int)GGMLType::Q5_K:    f(FmtQ5_K{});    return true;
        case (int)GGMLType::IQ3_S:   f(FmtIQ3_S{});   return true;
        case (int)GGMLType::IQ2_S:   f(FmtIQ2_S{});   return true;
        case (int)GGMLType::IQ2_XXS: f(FmtIQ2_XXS{}); return true;
        case (int)GGMLType::IQ1_M:   f(FmtIQ1_M{});   return true;
        default:                     return false;
    }
}

bool is_s3(GGMLType t) { return with_fmt(t, [](auto) {}); }

// ggml-cpu vec_dot_type of an S3 format: q8_0 for Q2_0 and IQ4_NL, q8_K for the rest. Q5_1's is q8_1,
// whose values (d = amax / 127, q = round(x / d)) are q8_0's; only its fp16 sum term differs (srv).
bool q8_K_act(GGMLType t) { return t != GGMLType::Q2_0 && t != GGMLType::IQ4_NL && t != GGMLType::Q5_1; }

bool parity(const ActQ8Ctx* act) { return act && act->mode.enabled; }

} // namespace

bool dense_gemv_supported(GGMLType t) {
    return t == GGMLType::Q8_0 || t == GGMLType::BF16 || t == GGMLType::F32 || is_s3(t);
}

int dense_block_elems(GGMLType t) {
    if (t == GGMLType::Q8_0) return 32;
    if (t == GGMLType::BF16 || t == GGMLType::F32) return 1;
    int qk = 0;
    with_fmt(t, [&](auto f) { qk = decltype(f)::qk; });
    return qk;
}

size_t dense_row_bytes(GGMLType t, int64_t cols) {
    const int qk = dense_block_elems(t);
    if (qk <= 0 || cols <= 0 || cols % qk != 0) return 0;
    if (t == GGMLType::Q8_0) return (size_t)cols / 32 * 34;
    if (t == GGMLType::BF16) return (size_t)cols * 2;
    if (t == GGMLType::F32) return (size_t)cols * 4;
    size_t bs = 0;
    with_fmt(t, [&](auto f) { bs = (size_t)decltype(f)::bs; });
    return (size_t)cols / (size_t)qk * bs;
}

void launch_dense_prepare(GGMLType t, const float* x, int n, const ActQ8Ctx* act, void* xq, float* xf,
                          cudaStream_t stream) {
    require(n > 0 && n % 32 == 0, "activation length must be a positive multiple of 32");
    if (t == GGMLType::F32) return;   // f32 activations in both modes (ggml-cpu's vec_dot_type for F32)
    if (t == GGMLType::Q8_0) {
        if (parity(act)) {
            require(act->qs && act->d, "Q4X_ACT_Q8 needs the q8_0 scratch");
            launch_q8_act_quantize(x, n, act->qs, act->d, act->mode.round, stream);
        }
        return;
    }
    if (t == GGMLType::BF16) {
        if (parity(act)) {
            require(xf != nullptr, "BF16 parity needs the f32 scratch");
            launch_round_bf16(x, xf, n, stream);
        }
        return;
    }
    require(is_s3(t), "unsupported weight type");
    if (!parity(act)) {
        require(xq != nullptr, "q8_1 scratch required");
        quantize_q8_1(x, xq, n, 1, stream);
        return;
    }
    require(xf != nullptr, "parity needs the f32 scratch");
    if (q8_K_act(t)) {
        require(n % kQK_K8 == 0, "q8_K activations need whole 256 blocks");
        k_q8_K_values<<<(unsigned)(n / kQK_K8), kQK_K8, 0, stream>>>(x, xf);
    } else {
        require(act->qs && act->d, "Q4X_ACT_Q8 needs the q8_0 scratch");
        launch_q8_act_quantize(x, n, act->qs, act->d, act->mode.round, stream);
        k_q8_0_values<<<blocks_for(n, kThreads), kThreads, 0, stream>>>(act->qs, act->d, xf, n);
    }
}

void launch_dense_gemv_prepared(const DenseW& W, const float* x, const void* xq, const float* xf, float* y,
                                int rows, int cols, const ActQ8Ctx* act, cudaStream_t stream) {
    require(W.w != nullptr && rows > 0 && cols > 0, "empty GEMV");
    const uint8_t* w8 = static_cast<const uint8_t*>(W.w);
    if (W.type == GGMLType::Q8_0) {
        require(cols % 32 == 0, "Q8_0 cols must be whole blocks");
        if (parity(act)) launch_q8q8_gemv(w8, Q8Act{act->qs, act->d}, y, rows, cols, act->mode.order, stream);
        else ds41::detail::launch_q8_projection(w8, x, y, rows, cols, 1, true, stream);
        return;
    }
    if (W.type == GGMLType::BF16) {
        launch_bf16_gemv(static_cast<const uint16_t*>(W.w), parity(act) ? xf : x, y, rows, cols, stream);
        return;
    }
    if (W.type == GGMLType::F32) {   // K3 (srv: UD-Q4_K_XL keeps hc inject and ssm_alpha/beta in F32)
        launch_f32_gemv(static_cast<const float*>(W.w), x, y, rows, cols, stream);
        return;
    }
    if (!parity(act)) {
        const GemvFn fn = gemv_fn(W.type);
        require(fn != nullptr, "unsupported weight type");
        fn(W.w, xq, y, rows, cols, 1, stream);
        return;
    }
    const bool ok = with_fmt(W.type, [&](auto f) { deq_gemv<decltype(f)>(W.w, xf, y, rows, cols, stream); });
    require(ok, "unsupported weight type");
}

bool dense_prepare_shared(GGMLType a, GGMLType b, const ActQ8Ctx* act) {
    if (a == b) return true;
    if (!is_s3(a) || !is_s3(b)) return false;
    return !parity(act) || q8_K_act(a) == q8_K_act(b);
}

void launch_dense_gemv(const DenseW& W, const float* x, float* y, int rows, int cols, const ActQ8Ctx* act,
                       cudaStream_t stream) {
    launch_dense_prepare(W.type, x, cols, act, act ? act->xq : nullptr, act ? act->xf : nullptr, stream);
    launch_dense_gemv_prepared(W, x, act ? act->xq : nullptr, act ? act->xf : nullptr, y, rows, cols, act, stream);
}

void launch_dense_gemv2(const DenseW& W1, float* y1, int rows1, const DenseW& W2, float* y2, int rows2,
                        const float* x, int cols, const ActQ8Ctx* act, cudaStream_t stream) {
    void* xq = act ? act->xq : nullptr;
    float* xf = act ? act->xf : nullptr;
    launch_dense_prepare(W1.type, x, cols, act, xq, xf, stream);
    if (W1.type == GGMLType::BF16 && W2.type == GGMLType::BF16) {
        require(W1.w && W2.w && rows1 > 0 && rows2 > 0 && cols > 0, "empty GEMV");
        launch_bf16_gemv2(static_cast<const uint16_t*>(W1.w), y1, rows1, static_cast<const uint16_t*>(W2.w), y2, rows2,
                          parity(act) ? xf : x, cols, stream);
        return;
    }
    launch_dense_gemv_prepared(W1, x, xq, xf, y1, rows1, cols, act, stream);
    if (!dense_prepare_shared(W1.type, W2.type, act)) launch_dense_prepare(W2.type, x, cols, act, xq, xf, stream);
    launch_dense_gemv_prepared(W2, x, xq, xf, y2, rows2, cols, act, stream);
}

void launch_dense_prepare_cols(GGMLType t, const float* x, int n, int ncols, void* xq, cudaStream_t stream) {
    require(n > 0 && n % 32 == 0 && ncols >= 1 && ncols <= kGemvMaxCols, "activation shape");
    if (t == GGMLType::Q8_0 || t == GGMLType::BF16 || t == GGMLType::F32) return;   // f32 activations
    require(is_s3(t) && xq != nullptr, "unsupported weight type or no q8_1 scratch");
    quantize_q8_1(x, xq, n, ncols, stream);
}

void launch_dense_gemv_cols(const DenseW& W, const float* x, const void* xq, float* y, int rows, int cols, int ncols,
                            cudaStream_t stream, int ldy) {
    if (ldy == 0) ldy = rows;
    require(W.w != nullptr && rows > 0 && cols > 0 && ldy >= rows && ncols >= 1 && ncols <= kGemvMaxCols, "empty GEMV");
    if (W.type == GGMLType::Q8_0) {
        require(cols % 32 == 0, "Q8_0 cols must be whole blocks");
        for (int j = 0; j < ncols; ++j)
            ds41::detail::launch_q8_projection(static_cast<const uint8_t*>(W.w), x + (size_t)j * cols,
                                               y + (size_t)j * ldy, rows, cols, 1, true, stream);
        return;
    }
    if (W.type == GGMLType::BF16) {
        launch_bf16_gemv_cols(static_cast<const uint16_t*>(W.w), x, y, rows, cols, ldy, ncols, stream);
        return;
    }
    if (W.type == GGMLType::F32) {
        launch_f32_gemv_cols(static_cast<const float*>(W.w), x, y, rows, cols, ncols, ldy, stream);
        return;
    }
    const GemvFn fn = gemv_fn(W.type);
    require(fn != nullptr, "unsupported weight type");
    if (ldy == rows) {
        fn(W.w, xq, y, rows, cols, ncols, stream);
        return;
    }
    for (int j = 0; j < ncols; ++j)   // strided output: one column per launch (the same bits)
        fn(W.w, static_cast<const uint8_t*>(xq) + (size_t)j * dense_xq_bytes((size_t)cols), y + (size_t)j * ldy, rows,
           cols, 1, stream);
}

void launch_dense_gemv2_cols(const DenseW& W1, float* y1, int rows1, int ldy1, const DenseW& W2, float* y2, int rows2,
                             int ldy2, const float* x, void* xq, int cols, int ncols, cudaStream_t stream) {
    if (W1.type == GGMLType::BF16 && W2.type == GGMLType::BF16) {
        require(W1.w && W2.w && rows1 > 0 && rows2 > 0 && ldy1 >= rows1 && ldy2 >= rows2 && cols > 0 && ncols >= 1 &&
                    ncols <= kGemvMaxCols,
                "empty GEMV");
        launch_bf16_gemv2_cols(static_cast<const uint16_t*>(W1.w), y1, rows1, ldy1, static_cast<const uint16_t*>(W2.w),
                               y2, rows2, ldy2, x, cols, ncols, stream);
        return;
    }
    launch_dense_prepare_cols(W1.type, x, cols, ncols, xq, stream);
    launch_dense_gemv_cols(W1, x, xq, y1, rows1, cols, ncols, stream, ldy1);
    if (!dense_prepare_shared(W1.type, W2.type, nullptr)) launch_dense_prepare_cols(W2.type, x, cols, ncols, xq, stream);
    launch_dense_gemv_cols(W2, x, xq, y2, rows2, cols, ncols, stream, ldy2);
}

bool dense_dequant_supported(GGMLType t) { return t == GGMLType::Q8_0 || is_s3(t); }

void launch_dequant_rows_f32(GGMLType t, const void* src, int64_t n, float scale, float* dst,
                             cudaStream_t stream) {
    require(src && dst && n > 0, "empty dequant");
    if (t == GGMLType::Q8_0) {
        require(n % 32 == 0, "rows must be whole blocks");
        k_deq_rows_q8_0<<<blocks_for(n, kThreads), kThreads, 0, stream>>>(static_cast<const uint8_t*>(src), n, scale,
                                                                          dst);
        return;
    }
    const bool ok = with_fmt(t, [&](auto f) { deq_rows<decltype(f)>(src, n, scale, dst, stream); });
    require(ok, "unsupported row type");
}

} // namespace nt::q4x

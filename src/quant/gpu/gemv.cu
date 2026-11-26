// GPU dense GEMV kernels per present format (DESIGN-v2b 2.3). Owners: S3a, S3b.
// Built in ntransformer_q4x_precise (no fast math).
//
// Engine-native port of llama.cpp e6d624b9a ggml/src/ggml-cuda/mmvq.cu (mul_mat_vec_q) and quantize.cu
// (quantize_q8_1). MIT License, Copyright (c) 2023-2026 The ggml authors.
//
// Thread layout, fixed per type: one warp per R rows (R per type, 1 or 2), eight warps per 256-thread
// CTA. Lane l handles quant ints kqs = vdr * (l % (qi / vdr)) of weight blocks l / (qi / vdr),
// l / (qi / vdr) + 32 * vdr / qi, ... in that order, accumulating each row and column in its own float; a
// xor butterfly then sums the 32 lanes. The layout and the order never depend on ncols, so every column
// of a multi-column launch has the bits of the single-column launch (verify windows), and R only changes
// which warp computes a row, not its arithmetic. llama.cpp's mmvq picks warps and rows per CTA by ncols,
// which would break that; it is the only structural change.

#include "gemv.h"
#include "vecdot_q.cuh"
#include "vecdot_iq.cuh"

#include <stdexcept>
#include <string>

namespace nt::quant {
namespace {

constexpr int kRowsPerCta = 8;
constexpr int kThreads    = 32 * kRowsPerCta;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("quant gemv: ") + what);
}

// One warp per 32-float block: x and y have the same block order (column j, block b at j * cols / 32 + b).
__global__ void __launch_bounds__(256) k_quantize_q8_1(const float* __restrict__ x, BlockQ8_1* __restrict__ y,
                                                       int64_t n) {
    NT_QUANT_NO_CONTRACT
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n % 32 == 0: whole warps exit together
    const int lane = threadIdx.x & 31;
    const float xi = x[i];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int)roundf(xi / d);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    BlockQ8_1* b = y + i / 32;
    b->qs[lane] = (int8_t)q;
    if (lane == 0) {
        b->d = __float2half_rn(d);
        b->s = __float2half_rn(mul_rn(d, (float)sum));
    }
}

// Lane iterations issued together (U) and rows per warp (R). A lane's blocks kbx, kbx + bstep, ... are
// computed U at a time with every load in one basic block, so their memory latencies overlap; the sums
// are then added to acc in kbx order, exactly as a plain loop would. Out-of-range iterations load the
// row's last block (always in bounds) and are not added. A warp handles R consecutive rows with the same
// lane layout, so each q8_1 load serves R rows; a row past the end is computed on the last row and not
// stored. U and R change speed only, never bits; gemv_fn picks them per type.
template<class F, int NC, int U, int R>
__global__ void __launch_bounds__(kThreads) k_gemv_q8_1(const uint8_t* __restrict__ W,
                                                        const BlockQ8_1* __restrict__ xq, float* __restrict__ y,
                                                        int rows, int nbx, int nby) {
    NT_QUANT_NO_CONTRACT
    constexpr int tpb   = F::qi / F::vdr;   // lanes per weight block
    constexpr int bstep = 32 / tpb;         // weight blocks per warp iteration
    static_assert(32 % tpb == 0, "lanes per block must divide the warp");
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kRowsPerCta + (threadIdx.x >> 5)) * R;
    if (row0 >= rows) return;               // whole warps
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = W + (size_t)min(row0 + r, rows - 1) * nbx * F::bs;
    const int kqs = F::vdr * (lane % tpb);
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
    for (int kb0 = lane / tpb; kb0 < nbx; kb0 += U * bstep) {
        float v[U][R][NC];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kbx = min(kb0 + u * bstep, nbx - 1);
            const int kby = kbx * (F::qk / 32);
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int j = 0; j < NC; ++j) v[u][r][j] = F::vec_dot(wr[r], xq + (size_t)j * nby + kby, kbx, kqs);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (kb0 + u * bstep < nbx) {
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int j = 0; j < NC; ++j) acc[r][j] = add_rn(acc[r][j], v[u][r][j]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[r][j] = add_rn(acc[r][j], __shfl_xor_sync(0xffffffffu, acc[r][j], o));
        }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r < rows) {
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) y[(size_t)j * rows + row0 + r] = acc[r][j];
        }
    }
}

template<class F, int U, int R>
void gemv_launch(const void* W, const void* xq, float* y, int rows, int cols, int ncols, cudaStream_t stream) {
    require(rows >= 0 && cols > 0 && cols % F::qk == 0, "cols must be a positive multiple of the block size");
    require(ncols >= 1 && ncols <= kGemvMaxCols, "ncols must be in 1..8");
    if (rows == 0) return;
    const uint8_t* w = static_cast<const uint8_t*>(W);
    const BlockQ8_1* x = static_cast<const BlockQ8_1*>(xq);
    const int nbx = cols / F::qk, nby = cols / 32;
    const unsigned grid = (unsigned)(((int64_t)rows + kRowsPerCta * R - 1) / (kRowsPerCta * R));
    switch (ncols) {
        case 1: k_gemv_q8_1<F, 1, U, R><<<grid, kThreads, 0, stream>>>(w, x, y, rows, nbx, nby); break;
        case 2: k_gemv_q8_1<F, 2, U, R><<<grid, kThreads, 0, stream>>>(w, x, y, rows, nbx, nby); break;
        case 3: k_gemv_q8_1<F, 3, U, R><<<grid, kThreads, 0, stream>>>(w, x, y, rows, nbx, nby); break;
        case 4: k_gemv_q8_1<F, 4, U, R><<<grid, kThreads, 0, stream>>>(w, x, y, rows, nbx, nby); break;
        case 5: k_gemv_q8_1<F, 5, U, R><<<grid, kThreads, 0, stream>>>(w, x, y, rows, nbx, nby); break;
        case 6: k_gemv_q8_1<F, 6, U, R><<<grid, kThreads, 0, stream>>>(w, x, y, rows, nbx, nby); break;
        case 7: k_gemv_q8_1<F, 7, U, R><<<grid, kThreads, 0, stream>>>(w, x, y, rows, nbx, nby); break;
        default: k_gemv_q8_1<F, 8, U, R><<<grid, kThreads, 0, stream>>>(w, x, y, rows, nbx, nby); break;
    }
}

} // namespace

void quantize_q8_1(const float* x, void* xq, int cols, int ncols, cudaStream_t stream) {
    require(cols > 0 && cols % kQ8_1BlockElems == 0, "q8_1 cols must be a positive multiple of 32");
    require(ncols >= 1, "q8_1 ncols must be >= 1");
    const int64_t n = (int64_t)cols * ncols;
    k_quantize_q8_1<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(x, static_cast<BlockQ8_1*>(xq), n);
}

// Batch size U and rows per warp R per type, measured at 10240 x 2560 on the RX 9070 XT, ncols 1 and 8:
// S3a types the best of U = 1..6 with R = 1; S3b types the best of U = 1..3 x R = 1..2 (ncols 1 first,
// R = 2 when ncols 1 is within 3 %, since it gains 15-30 % at ncols 8).
GemvFn gemv_fn(GGMLType type) {
    switch ((int)type) {
        case (int)kGGMLTypeQ2_0:     return gemv_launch<FmtQ2_0, 3, 1>;
        case (int)GGMLType::IQ4_NL:  return gemv_launch<FmtIQ4_NL, 3, 1>;
        case (int)GGMLType::IQ4_XS:  return gemv_launch<FmtIQ4_XS, 1, 1>;
        case (int)GGMLType::Q6_K:    return gemv_launch<FmtQ6_K, 2, 1>;
        case (int)GGMLType::Q4_K:    return gemv_launch<FmtQ4_K, 2, 1>;   // srv: untuned, Q6_K's U/R
        case (int)GGMLType::Q5_1:    return gemv_launch<FmtQ5_1, 3, 1>;   // srv: untuned, IQ4_NL's U/R
        case (int)GGMLType::Q5_K:    return gemv_launch<FmtQ5_K, 2, 1>;   // srv: untuned, Q6_K's U/R
        case (int)GGMLType::IQ3_S:   return gemv_launch<FmtIQ3_S, 1, 2>;
        case (int)GGMLType::IQ2_S:   return gemv_launch<FmtIQ2_S, 1, 2>;
        case (int)GGMLType::IQ2_XXS: return gemv_launch<FmtIQ2_XXS, 3, 1>;
        case (int)GGMLType::IQ1_M:   return gemv_launch<FmtIQ1_M, 1, 2>;
        default:                     return nullptr;
    }
}

} // namespace nt::quant

#pragma once

// GPU dense GEMV (q8_1 activations, ncols 1..8) and FP16 dequant entry points for the formats present in
// the supported files (DESIGN-v2b 2.2, 2.3). Owners: S3a (Q2_0, IQ4_NL, IQ4_XS, Q6_K), S3b (IQ3_S, IQ2_S,
// IQ2_XXS, IQ1_M).
//
// Layouts (ggml): a weight matrix of `rows` rows x `cols` columns is stored row after row, each row
// cols / qk blocks of the type (GGUF shape [cols, rows]). Activations are `ncols` columns of `cols`
// floats, column j at x + j * cols; their q8_1 form is ncols * cols / 32 blocks of 36 bytes, column j
// starting at block j * cols / 32. The result is column-major: y[j * rows + r].
//
// Exactness. The GEMV of column j has the same bits for every ncols in 1..8 (each column runs the
// single-column arithmetic; the thread layout depends only on the type), so a verify window equals the
// tokens computed one at a time. Results are repeatable run to run.
//
// Dispatch is a switch on the type at load (DESIGN-v2b 2.2): a null function means the type has no
// kernel here and the caller refuses the tensor by name. Every launcher is asynchronous on `stream`,
// never synchronizes, and throws std::invalid_argument on a shape it cannot handle.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

#include "../../core/types.h"

namespace nt::quant {

// GGML type 42 (Q2_0, block of 64 with one fp16 scale) has no GGMLType enumerator yet.
constexpr GGMLType kGGMLTypeQ2_0 = static_cast<GGMLType>(42);

constexpr int kQ8_1BlockElems = 32;
constexpr int kQ8_1BlockBytes = 36;
constexpr int kGemvMaxCols    = 8;

// Quantizes ncols columns of cols floats (cols % 32 == 0) to q8_1 as llama.cpp's quantize_q8_1 does:
// d = amax / 127, q = roundf(x / d) (0 when amax == 0), ds = (fp16(d), fp16(d * sum q)).
void quantize_q8_1(const float* x, void* xq, int cols, int ncols, cudaStream_t stream);

// y[j * rows + r] = dot(row r of W, column j of the q8_1 activations), j < ncols <= kGemvMaxCols.
using GemvFn = void (*)(const void* W, const void* xq, float* y, int rows, int cols, int ncols,
                        cudaStream_t stream);
GemvFn gemv_fn(GGMLType type);

// dst[i] = fp16(dequantized element i) for i < n (n a multiple of the block size), with the float
// arithmetic of ggml's dequantize_row_<type>, then one round to nearest fp16.
using DequantF16Fn = void (*)(const void* src, int64_t n, __half* dst, cudaStream_t stream);
DequantF16Fn dequant_f16_fn(GGMLType type);

} // namespace nt::quant

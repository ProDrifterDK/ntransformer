#pragma once

// qwen4exp dense GEMV and row dequant for every weight format a supported file holds
// (DESIGN-v2b 2.2: Q8_0, BF16 and the S3 formats Q2_0, IQ4_NL, IQ4_XS, Q6_K, IQ3_S, IQ2_S,
// IQ2_XXS, IQ1_M). Owner: Q2. The type is read at load (a switch, no registry); a tensor whose
// type has no GEMV here is refused at load by name (dense_gemv_supported).
//
// Arithmetic per type and mode:
//   Q8_0   default: the ds41 projection (f32 activations); Q4X_ACT_Q8: K2 (q4x_moe.h). These are
//          the calls the forward, hc_mix and the PLE block made before Q2, so the Q8_0 file's bits
//          do not change.
//   BF16   default: f32 activations; Q4X_ACT_Q8: activations rounded to BF16 first (ggml-cpu
//          vec_dot_type BF16).
//   S3 formats, default: activations quantized to q8_1 once per GEMV, then the S3 kernel
//          (quant/gpu/gemv.h, the llama.cpp CUDA contract).
//   S3 formats, Q4X_ACT_Q8 (parity with the llama.cpp CPU oracle): the activations are quantized
//          exactly as ggml-cpu does for the type's vec_dot_type (q8_0 for Q2_0 and IQ4_NL, q8_K for
//          the others), dequantized to f32, and dotted in f32 with the weights dequantized by the
//          S3 format's ggml-exact dequant. The products equal the oracle's integer dots times its
//          scales up to f32 rounding (about 1e-7 relative), so a single GEMV on equal inputs meets
//          the 7.2 parity column (1e-4). The S3 q8_1 kernels cannot hold q8_K's f32 block scale.
//
// Scratch: act.qs / act.d (Q8_0 K2), act.xq (q8_1 blocks, cols / 32 * 36 bytes) and act.xf
// (cols floats) must hold the longest activation a caller passes. act may be null only for
// Q8_0 and BF16 weights in default mode (the unit tests' hc_mix / PLE calls).
//
// Every launcher is asynchronous on `stream`, never synchronizes, and throws
// std::invalid_argument on a shape or type it cannot handle.

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "core/types.h"

namespace nt::q4x {

struct ActQ8Ctx;  // q4x_moe.h

// A dense weight matrix on the device, ggml layout: rows = ne[1], cols = ne[0].
struct DenseW {
    const void* w = nullptr;
    GGMLType type = GGMLType::Q8_0;
};

// Types with a GEMV here.
bool dense_gemv_supported(GGMLType t);
// Weights per block of t (1 for BF16); 0 when unsupported.
int dense_block_elems(GGMLType t);
// Bytes of one row of `cols` weights of type t; 0 when unsupported or cols is not whole blocks.
size_t dense_row_bytes(GGMLType t, int64_t cols);
// Bytes of act.xq needed for an activation of n floats.
inline size_t dense_xq_bytes(size_t n) { return (n + 31) / 32 * 36; }

// y[r] = W . x for r < rows.
void launch_dense_gemv(const DenseW& W, const float* x, float* y, int rows, int cols,
                       const ActQ8Ctx* act, cudaStream_t stream);

// The same GEMV split in two, so that one activation serves several matrices of one type (the
// routed experts' gate and up): launch_dense_prepare writes the activation form W's type needs
// into xq / xf (and act's qs / d for Q8_0), launch_dense_gemv_prepared consumes it. For a given
// (type, mode) the pair gives the bits of launch_dense_gemv.
void launch_dense_prepare(GGMLType t, const float* x, int n, const ActQ8Ctx* act, void* xq,
                          float* xf, cudaStream_t stream);
void launch_dense_gemv_prepared(const DenseW& W, const float* x, const void* xq, const float* xf,
                                float* y, int rows, int cols, const ActQ8Ctx* act,
                                cudaStream_t stream);
// True when launch_dense_prepare writes the same activation form for weight types a and b in
// act's mode (the same type; or two S3 formats, whose default form is q8_1 and whose parity form
// is their common vec_dot_type), so one prepare can feed both GEMVs, with the same bits.
bool dense_prepare_shared(GGMLType a, GGMLType b, const ActQ8Ctx* act);
// y1 = W1 . x and y2 = W2 . x with the bits of two launch_dense_gemv calls: the activation is
// prepared once when the forms are shared, and two small BF16 matrices run as one launch.
void launch_dense_gemv2(const DenseW& W1, float* y1, int rows1, const DenseW& W2, float* y2, int rows2,
                        const float* x, int cols, const ActQ8Ctx* act, cudaStream_t stream);

// The default arithmetic (no Q4X_ACT_Q8) for ncols (1..8) activation columns at once, x column j
// at x + j * cols, y column-major (y[j * rows + r]): column j has the bits of launch_dense_gemv on
// that column alone (S3 formats: quant::gemv_fn's ncols path on q8_1 columns; BF16: the staged
// kernel with every column's chain on one staged weight chunk; Q8_0: the ds41 projection per
// column). The verify window's dense GEMVs (Engine::window). launch_dense_prepare_cols writes the
// q8_1 columns of S3 types into xq (ncols * dense_xq_bytes(n) bytes) and nothing for Q8_0 / BF16.
void launch_dense_prepare_cols(GGMLType t, const float* x, int n, int ncols, void* xq, cudaStream_t stream);
// ldy (0 = rows): output column j at y + j * ldy.
void launch_dense_gemv_cols(const DenseW& W, const float* x, const void* xq, float* y, int rows, int cols,
                            int ncols, cudaStream_t stream, int ldy = 0);
// launch_dense_gemv2 for ncols columns (prepares x itself into xq); ldy1 / ldy2 >= rows1 / rows2.
void launch_dense_gemv2_cols(const DenseW& W1, float* y1, int rows1, int ldy1, const DenseW& W2, float* y2, int rows2,
                             int ldy2, const float* x, void* xq, int cols, int ncols, cudaStream_t stream);

// Types with a row dequant here: Q8_0 and the S3 formats.
bool dense_dequant_supported(GGMLType t);
// dst[i] = scale * dequant(src)[i] for i < n (n whole blocks), ggml's dequantize_row_<type>
// float arithmetic (get_rows of the oracle), then one product by scale (skipped when 1).
void launch_dequant_rows_f32(GGMLType t, const void* src, int64_t n, float scale, float* dst,
                             cudaStream_t stream);

} // namespace nt::q4x

// GPU dequantization to FP16 for the prefill GEMM path (DESIGN-v2b 2.3, 6). Owners: S3a, S3b.
// Built in ntransformer_q4x_precise (no fast math).
//
// One thread per element with ggml's dequantize_row_<type> arithmetic (the format's dequant member in
// vecdot_q.cuh / vecdot_iq.cuh), then one round to nearest fp16: the output equals ggml's float dequant
// rounded to fp16, bit for bit. Engine-native port of llama.cpp e6d624b9a ggml/src/ggml-quants.c
// dequantize_row_*; MIT License, Copyright (c) 2023-2026 The ggml authors.

#include "gemv.h"
#include "vecdot_q.cuh"
#include "vecdot_iq.cuh"

#include <stdexcept>
#include <string>

namespace nt::quant {
namespace {

template<class F>
__global__ void __launch_bounds__(256) k_dequant_f16(const void* __restrict__ src, int64_t n, __half* __restrict__ dst) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(F::dequant(src, i));
}

template<class F>
void dequant_launch(const void* src, int64_t n, __half* dst, cudaStream_t stream) {
    if (!(n >= 0 && n % F::qk == 0))
        throw std::invalid_argument("quant dequant_f16: n must be a non-negative multiple of the block size");
    if (n == 0) return;
    k_dequant_f16<F><<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(src, n, dst);
}

} // namespace

DequantF16Fn dequant_f16_fn(GGMLType type) {
    switch ((int)type) {
        case (int)kGGMLTypeQ2_0:     return dequant_launch<FmtQ2_0>;
        case (int)GGMLType::IQ4_NL:  return dequant_launch<FmtIQ4_NL>;
        case (int)GGMLType::IQ4_XS:  return dequant_launch<FmtIQ4_XS>;
        case (int)GGMLType::Q6_K:    return dequant_launch<FmtQ6_K>;
        case (int)GGMLType::Q4_K:    return dequant_launch<FmtQ4_K>;
        case (int)GGMLType::Q5_1:    return dequant_launch<FmtQ5_1>;
        case (int)GGMLType::Q5_K:    return dequant_launch<FmtQ5_K>;
        case (int)GGMLType::IQ3_S:   return dequant_launch<FmtIQ3_S>;
        case (int)GGMLType::IQ2_S:   return dequant_launch<FmtIQ2_S>;
        case (int)GGMLType::IQ2_XXS: return dequant_launch<FmtIQ2_XXS>;
        case (int)GGMLType::IQ1_M:   return dequant_launch<FmtIQ1_M>;
        default:                     return nullptr;
    }
}

} // namespace nt::quant

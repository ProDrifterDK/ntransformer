// CPU activation quantizers quantize_row_q8_0 and quantize_row_q8_K, scalar tier (DESIGN-v2b 2.4). Owner: S2.
//
// Engine-native port of ggml (llama.cpp e6d624b9a) with the oracle's bits:
// - q8_0 follows the AVX2 quantize_row_q8_0 of ggml/src/ggml-cpu/arch/x86/quants.c (id = 127/amax, round
//   half to even, F16C round-to-nearest-even scale), not ggml's quantize_row_q8_0_ref (roundf, 1/d);
// - q8_K is quantize_row_q8_K_ref of ggml/src/ggml-quants.c, which the x86 build calls on every ISA.
// No a*b+c expressions: a contracting compiler could fuse them.
//
// ggml: MIT License, Copyright (c) 2023-2026 The ggml authors (third_party/NOTICE-ggml-strata.md).

#include "quant_cpu.h"

#include <cmath>
#include <cstring>

namespace nt::quant {

namespace {

// fp32 -> fp16, round to nearest even, integer only (what F16C _cvtss_sh(x, 0) returns).
uint16_t f2h_rne(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = (uint16_t)((x >> 16) & 0x8000);
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return sign | (ax > 0x7f800000u ? 0x7e00 : 0x7c00);
    if (ax >= 0x477ff000u) return sign | 0x7c00;   // >= 65520 rounds to inf
    if (ax < 0x38800000u) {                         // below 2^-14: half subnormal or zero
        const int e = (int)(ax >> 23);
        if (e < 102) return sign;                   // below 2^-25 (exactly 2^-25 ties to 0 below)
        const uint32_t m = (ax & 0x7fffffu) | 0x800000u;
        const int shift = 126 - e;                  // 14..24
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return sign | (uint16_t)r;
    }
    uint32_t r = (ax >> 13) - ((127 - 15) << 10);
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return sign | (uint16_t)r;
}

} // namespace

void quantize_row_q8_0_scalar(const float* x, void* vy, int64_t k) {
    block_q8_0* y = (block_q8_0*)vy;
    for (int64_t i = 0; i < k / QK8_0; ++i, x += QK8_0) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; ++j) amax = std::fmax(amax, std::fabs(x[j]));
        y[i].d = f2h_rne(amax / 127.f);
        const float id = amax != 0.0f ? 127.f / amax : 0.0f;
        for (int j = 0; j < QK8_0; ++j) {
            const float v = std::nearbyint(x[j] * id);   // default rounding mode: half to even
            y[i].qs[j] = (int8_t)(v > 127.f ? 127 : v < -128.f ? -128 : (int)v);
        }
    }
}

void quantize_row_q8_K_scalar(const float* x, void* vy, int64_t k) {
    block_q8_K* y = (block_q8_K*)vy;
    for (int64_t i = 0; i < k / QK_K; ++i, x += QK_K) {
        float max = 0, amax = 0;
        for (int j = 0; j < QK_K; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (!amax) {
            std::memset(&y[i], 0, sizeof(block_q8_K));
            continue;
        }
        const float iscale = -127.f / max;
        for (int j = 0; j < QK_K; ++j) {
            // ggml's nearest_int: |iscale * x| <= 127 here, where the magic-number trick is round half to even
            const int v = (int)std::nearbyint(iscale * x[j]);
            y[i].qs[j] = (int8_t)(v < 127 ? v : 127);
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int t = 0; t < 16; ++t) sum += y[i].qs[16 * j + t];
            y[i].bsums[j] = (int16_t)sum;
        }
        y[i].d = 1 / iscale;
    }
}

} // namespace nt::quant

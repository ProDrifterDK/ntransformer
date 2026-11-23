#pragma once

// Device dot products for the Q/K formats against q8_1, transcribed from llama.cpp vecdotq.cuh at the
// oracle pin (DESIGN-v2b 2.3). Owner: S3a.
//
// Engine-native port of llama.cpp e6d624b9a: ggml/src/ggml-cuda/vecdotq.cuh (vec_dot_{q2_0,q6_K,iq4_nl,
// iq4_xs}_q8_1, get_int_b2/b4, get_int_from_table_16), ggml/src/ggml-common.h (block layouts,
// kvalues_iq4nl) and ggml/src/ggml-quants.c (dequantize_row_<type>, for the per-element dequant).
// MIT License, Copyright (c) 2023-2026 The ggml authors.
//
// Each format is a traits struct: qk weights per block, qi 32-bit quant ints per block, vdr ints per
// vec_dot call, bs bytes per block; vec_dot(row, q8_1 blocks aligned with block kbx, kbx, iqs) and
// dequant(blocks, i) (element i, ggml's float expression order).
//
// Arithmetic contract. Every integer dot is exact. The float steps follow llama.cpp's expressions in the
// same order, written with the round-to-nearest helpers below so neither nvcc (fmad is on outside fast
// math) nor clang (HIP contracts across statements) fuses them into FMAs. A result therefore depends only
// on the data and the summation order the caller chooses.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#if defined(__clang__)
#define NT_QUANT_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define NT_QUANT_NO_CONTRACT
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(USE_HIP)
#define NT_QUANT_HIP 1
#endif

namespace nt::quant {

// ---------------------------------------------------------------- block layouts (ggml-common.h) ----

constexpr int kQK_K = 256;

struct BlockQ8_1 {          // QK8_1 = 32; ds = (d, d * sum(qs)) as two fp16
    __half d;
    __half s;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 36, "q8_1 block");

struct BlockQ2_0 {          // QK2_0 = 64; 2 bits per weight, value (q - 1) * d
    __half  d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ2_0) == 18, "q2_0 block");

struct BlockIQ4_NL {        // QK4_NL = 32
    __half  d;
    uint8_t qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18, "iq4_nl block");

struct BlockIQ4_XS {        // QK_K = 256
    __half   d;
    uint16_t scales_h;
    uint8_t  scales_l[kQK_K / 64];
    uint8_t  qs[kQK_K / 2];
};
static_assert(sizeof(BlockIQ4_XS) == 136, "iq4_xs block");

struct BlockQ6_K {          // QK_K = 256
    uint8_t ql[kQK_K / 2];
    uint8_t qh[kQK_K / 4];
    int8_t  scales[kQK_K / 16];
    __half  d;
};
static_assert(sizeof(BlockQ6_K) == 210, "q6_K block");

// kvalues_iq4nl {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113} as four
// little-endian words: the byte-permute lookup uses them as immediates, the dequant extracts bytes.
constexpr uint32_t kIQ4NLWord0 = 0xBFAD9881u;
constexpr uint32_t kIQ4NLWord1 = 0xF6EADDCFu;
constexpr uint32_t kIQ4NLWord2 = 0x26190D01u;
constexpr uint32_t kIQ4NLWord3 = 0x71594535u;

__device__ __forceinline__ int iq4nl_value(int i) {
    const uint32_t w = i < 4 ? kIQ4NLWord0 : i < 8 ? kIQ4NLWord1 : i < 12 ? kIQ4NLWord2 : kIQ4NLWord3;
    return (int)(int8_t)(uint8_t)(w >> (8 * (i & 3)));
}

// ---------------------------------------------------------------- arithmetic helpers ----

#if defined(__clang__)
__device__ __forceinline__ float mul_rn(float a, float b) { NT_QUANT_NO_CONTRACT return a * b; }
__device__ __forceinline__ float add_rn(float a, float b) { NT_QUANT_NO_CONTRACT return a + b; }
#else
__device__ __forceinline__ float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a, b); }
#endif

#if defined(NT_QUANT_HIP)
// v_perm_b32 with selector bytes in [0, 7]: 0-3 pick bytes of lo, 4-7 bytes of hi.
__device__ __forceinline__ uint32_t perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
    return __builtin_amdgcn_perm(hi, lo, sel);
}
#endif

__device__ __forceinline__ int get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = static_cast<const uint16_t*>(x);   // 2-byte aligned at least
    return (int)((uint32_t)x16[2 * i32] | ((uint32_t)x16[2 * i32 + 1] << 16));
}

__device__ __forceinline__ int get_int_b4(const void* x, int i32) {
    return static_cast<const int*>(x)[i32];                   // 4-byte aligned
}

// Eight 4-bit indices of q4 looked up in kvalues_iq4nl: .x holds the values of the low nibbles of the four
// bytes, .y those of the high nibbles (get_int_from_table_16).
__device__ __forceinline__ int2 iq4nl_lookup(int q4) {
#if defined(NT_QUANT_HIP)
    const uint32_t q_even = (uint32_t)q4;
    const uint32_t q_odd  = (uint32_t)q4 >> 4;
    const uint32_t v_even_low  = perm_b32(kIQ4NLWord1, kIQ4NLWord0, q_even & 0x07070707u);
    const uint32_t v_odd_low   = perm_b32(kIQ4NLWord1, kIQ4NLWord0, q_odd & 0x07070707u);
    const uint32_t v_even_high = perm_b32(kIQ4NLWord3, kIQ4NLWord2, q_even & 0x07070707u);
    const uint32_t v_odd_high  = perm_b32(kIQ4NLWord3, kIQ4NLWord2, q_odd & 0x07070707u);
    const uint32_t mask_even = 0x03020100u | ((q_even & 0x08080808u) >> 1);
    const uint32_t mask_odd  = 0x03020100u | ((q_odd & 0x08080808u) >> 1);
    return make_int2((int)perm_b32(v_even_high, v_even_low, mask_even),
                     (int)perm_b32(v_odd_high, v_odd_low, mask_odd));
#else
    uint32_t tmp[2];
    const uint32_t sel_hi = 0x32103210u | (((uint32_t)q4 & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low  = __byte_perm(kIQ4NLWord0, kIQ4NLWord1, (uint32_t)q4 >> shift);
        const uint32_t high = __byte_perm(kIQ4NLWord2, kIQ4NLWord3, (uint32_t)q4 >> shift);
        tmp[i] = __byte_perm(low, high, sel_hi >> shift);
    }
    return make_int2((int)__byte_perm(tmp[0], tmp[1], 0x6420), (int)__byte_perm(tmp[0], tmp[1], 0x7531));
#endif
}

// ---------------------------------------------------------------- formats ----

struct FmtQ2_0 {
    static constexpr int qk = 64, qi = 2, vdr = 1, bs = sizeof(BlockQ2_0);

    __device__ static __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
        NT_QUANT_NO_CONTRACT
        const BlockQ2_0* b = static_cast<const BlockQ2_0*>(vbq) + kbx;
        const BlockQ8_1* y = bq8_1 + iqs;
#if defined(NT_QUANT_HIP)
        // Crumb planes instead of llama.cpp's per-byte selector build (half the ALU work on gfx1201, same
        // integer sum, so the same bits). Weight 4b + c of a 16-weight word w is crumb c of byte b; plane
        // p_c = (w >> 2c) & 0x03030303 holds crumb c of every byte and meets activation byte c of words
        // u_0..u_3, gathered by a 4x4 byte transpose t_c. sum (q - 1) a = sum q a - sum a.
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(b->qs) + iqs * 4;  // the 32 weights of chunk iqs
        int sumi = 0, suma = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w  = (uint32_t)qs[2 * h] | ((uint32_t)qs[2 * h + 1] << 16);
            const uint32_t u0 = get_int_b4(y->qs, 4 * h + 0), u1 = get_int_b4(y->qs, 4 * h + 1);
            const uint32_t u2 = get_int_b4(y->qs, 4 * h + 2), u3 = get_int_b4(y->qs, 4 * h + 3);
            const uint32_t a01l = perm_b32(u1, u0, 0x05010400u);   // u0.0 u1.0 u0.1 u1.1
            const uint32_t a01h = perm_b32(u1, u0, 0x07030602u);   // u0.2 u1.2 u0.3 u1.3
            const uint32_t a23l = perm_b32(u3, u2, 0x05010400u);
            const uint32_t a23h = perm_b32(u3, u2, 0x07030602u);
            sumi = __dp4a((int)(w & 0x03030303u),        (int)perm_b32(a23l, a01l, 0x05040100u), sumi);  // t_0
            sumi = __dp4a((int)((w >> 2) & 0x03030303u), (int)perm_b32(a23l, a01l, 0x07060302u), sumi);  // t_1
            sumi = __dp4a((int)((w >> 4) & 0x03030303u), (int)perm_b32(a23h, a01h, 0x05040100u), sumi);  // t_2
            sumi = __dp4a((int)((w >> 6) & 0x03030303u), (int)perm_b32(a23h, a01h, 0x07060302u), sumi);  // t_3
            suma = __dp4a(0x01010101, (int)u0, suma);
            suma = __dp4a(0x01010101, (int)u1, suma);
            suma = __dp4a(0x01010101, (int)u2, suma);
            suma = __dp4a(0x01010101, (int)u3, suma);
        }
        sumi -= suma;
#else
        const int16_t* qs = reinterpret_cast<const int16_t*>(b->qs) + iqs * 4;   // the 32 weights of chunk iqs
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int u = get_int_b4(y->qs, 2 * j + 0);
            const int v = get_int_b4(y->qs, 2 * j + 1);
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, (uint32_t)q >> 0);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (uint32_t)q >> 2);
            const int qx = (int)__byte_perm(qe, qo, 0x5140);
            const int qy = (int)__byte_perm(qe, qo, 0x7362);
            sumi = __dp4a(u, qx, sumi);
            sumi = __dp4a(v, qy, sumi);
        }
#endif
        return mul_rn(mul_rn(__half2float(b->d), __half2float(y->d)), (float)sumi);
    }

    __device__ static __forceinline__ float dequant(const void* blocks, int64_t i) {
        NT_QUANT_NO_CONTRACT
        const BlockQ2_0* b = static_cast<const BlockQ2_0*>(blocks) + i / qk;
        const int j = (int)(i % qk);
        const int q = (b->qs[j / 4] >> ((j % 4) * 2)) & 0x03;   // 00 = -1, 01 = 0, 10 = +1, 11 = +2
        return mul_rn((float)(q - 1), __half2float(b->d));
    }
};

struct FmtIQ4_NL {
    static constexpr int qk = 32, qi = 4, vdr = 2, bs = sizeof(BlockIQ4_NL);

    __device__ static __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
        NT_QUANT_NO_CONTRACT
        const BlockIQ4_NL* b = static_cast<const BlockIQ4_NL*>(vbq) + kbx;
        const int* q8 = reinterpret_cast<const int*>(bq8_1->qs) + iqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int2 v = iq4nl_lookup(get_int_b2(b->qs, iqs + l));
            sumi = __dp4a(v.x, q8[l + 0], sumi);
            sumi = __dp4a(v.y, q8[l + 4], sumi);
        }
        return mul_rn(mul_rn(__half2float(b->d), __half2float(bq8_1->d)), (float)sumi);
    }

    __device__ static __forceinline__ float dequant(const void* blocks, int64_t i) {
        NT_QUANT_NO_CONTRACT
        const BlockIQ4_NL* b = static_cast<const BlockIQ4_NL*>(blocks) + i / qk;
        const int j = (int)(i % qk);
        const int v = j < 16 ? b->qs[j] & 0xf : b->qs[j - 16] >> 4;
        return mul_rn(__half2float(b->d), (float)iq4nl_value(v));
    }
};

struct FmtIQ4_XS {
    static constexpr int qk = kQK_K, qi = 32, vdr = 4, bs = sizeof(BlockIQ4_XS);

    __device__ static __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
        NT_QUANT_NO_CONTRACT
        const BlockIQ4_XS* b = static_cast<const BlockIQ4_XS*>(vbq) + kbx;
        const BlockQ8_1* y = bq8_1 + iqs / 4;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = iq4nl_lookup(get_int_b4(b->qs, iqs + j));
            sumi = __dp4a(v.x, get_int_b4(y->qs, j + 0), sumi);
            sumi = __dp4a(v.y, get_int_b4(y->qs, j + 4), sumi);
        }
        const int ls = ((b->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) | (((b->scales_h >> (iqs / 2)) & 0x03) << 4);
        sumi *= ls - 32;
        return mul_rn(mul_rn(__half2float(b->d), __half2float(y->d)), (float)sumi);
    }

    __device__ static __forceinline__ float dequant(const void* blocks, int64_t i) {
        NT_QUANT_NO_CONTRACT
        const BlockIQ4_XS* b = static_cast<const BlockIQ4_XS*>(blocks) + i / qk;
        const int j = (int)(i % qk), ib = j / 32, jj = j % 32;
        const int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((b->scales_h >> 2 * ib) & 3) << 4);
        const float dl = mul_rn(__half2float(b->d), (float)(ls - 32));
        const int v = jj < 16 ? b->qs[16 * ib + jj] & 0xf : b->qs[16 * ib + jj - 16] >> 4;
        return mul_rn(dl, (float)iq4nl_value(v));
    }
};

struct FmtQ6_K {
    static constexpr int qk = kQK_K, qi = 32, vdr = 2, bs = sizeof(BlockQ6_K);

    __device__ static __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
        NT_QUANT_NO_CONTRACT
        const BlockQ6_K* b = static_cast<const BlockQ6_K*>(vbq) + kbx;
        // QI6_K = 32, QR6_K = 2, QI8_1 = 8
        const int bq8_offset   = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift     = 2 * ((iqs % 16) / 8);
        int vl[2], vh[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            vl[j] = get_int_b2(b->ql, iqs + j);
            vh[j] = get_int_b2(b->qh, 8 * (iqs / 16) + iqs % 8 + j) >> vh_shift;
        }
        const int8_t* scales = b->scales + scale_offset;
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const BlockQ8_1* y = bq8_1 + bq8_offset + 2 * i;
            const int sc = scales[4 * i];
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int u   = get_int_b4(y->qs, iqs % 8 + j);
                const int vil = (vl[j] >> (4 * i)) & 0x0F0F0F0F;
                const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
                sumi = __dp4a(vil | vih, u, sumi);          // (vil | vih) - 32 per byte: the second dp4a
                sumi = __dp4a((int)0xE0E0E0E0u, u, sumi);
            }
            sumf = add_rn(sumf, mul_rn(__half2float(y->d), (float)(sumi * sc)));
        }
        return mul_rn(__half2float(b->d), sumf);
    }

    __device__ static __forceinline__ float dequant(const void* blocks, int64_t i) {
        NT_QUANT_NO_CONTRACT
        const BlockQ6_K* b = static_cast<const BlockQ6_K*>(blocks) + i / qk;
        const int j = (int)(i % qk), n = j / 128, r = j % 128, qd = r / 32, l = r % 32;
        const uint8_t ql = b->ql[64 * n + l + 32 * (qd & 1)];
        const int lo = qd >= 2 ? ql >> 4 : ql & 0xF;
        const int hi = (b->qh[32 * n + l] >> (2 * qd)) & 3;
        const int q = (int)(int8_t)(lo | (hi << 4)) - 32;
        const int sc = b->scales[8 * n + l / 16 + 2 * qd];
        return mul_rn(mul_rn(__half2float(b->d), (float)sc), (float)q);   // d * sc[is] * q
    }
};

} // namespace nt::quant

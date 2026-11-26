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

// Q4_K / Q5_1 / Q8_0 against q8_1 (srv: the Unsloth UD-Q4_K_XL file's experts), vec_dot_{q4_K,q5_1,q8_0}_q8_1
// at the oracle pin with the non-FAST_FP16 float path; dequant = dequantize_row_{q4_K,q5_1,q8_0}.
struct BlockQ4_K {          // QK_K = 256; d, dmin, 12 bytes of 6-bit scales and mins, 4-bit quants
    __half  d;
    __half  dmin;
    uint8_t scales[12];
    uint8_t qs[kQK_K / 2];
};
static_assert(sizeof(BlockQ4_K) == 144, "q4_K block");

struct BlockQ5_1 {          // QK5_1 = 32; value q * d + m
    __half  d;
    __half  m;
    uint8_t qh[4];
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ5_1) == 24, "q5_1 block");

struct BlockQ8_0 {          // QK8_0 = 32
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "q8_0 block");

struct FmtQ4_K {
    static constexpr int qk = kQK_K, qi = 32, vdr = 2, bs = sizeof(BlockQ4_K);

    __device__ static __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
        NT_QUANT_NO_CONTRACT
        const BlockQ4_K* b = static_cast<const BlockQ4_K*>(vbq) + kbx;
        const int bq8_offset = 2 * ((iqs / 2) / 4);   // QR4_K * ((iqs / 2) / (QI8_1 / 2))
        const int* q4 = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int v0 = q4[0], v1 = q4[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(b->scales);
        const int j = bq8_offset / 2, jm = j & 1;
        const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) - (int32_t)(j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {   // QR4_K
            const BlockQ8_1* y = bq8_1 + bq8_offset + i;
            const int* q8 = reinterpret_cast<const int*>(y->qs) + ((iqs / 2) % 4);
            const int v0i = (v0 >> (4 * i)) & 0x0F0F0F0F, v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
            const int dot1 = __dp4a(v1i, q8[4], __dp4a(v0i, q8[0], 0));
            const int dot2 = __dp4a(0x01010101, q8[4], __dp4a(0x01010101, q8[0], 0));
            const float d8 = __half2float(y->d);
            sumf_d = add_rn(sumf_d, mul_rn(d8, (float)(dot1 * sc[i])));
            sumf_m = add_rn(sumf_m, mul_rn(d8, (float)(dot2 * m[i])));
        }
        return add_rn(mul_rn(__half2float(b->d), sumf_d), -mul_rn(__half2float(b->dmin), sumf_m));
    }

    __device__ static __forceinline__ float dequant(const void* blocks, int64_t i) {
        NT_QUANT_NO_CONTRACT
        const BlockQ4_K* b = static_cast<const BlockQ4_K*>(blocks) + i / qk;
        const int e = (int)(i % qk), g = e / 64, r = e % 64, l = r % 32, is = 2 * g + r / 32;
        const uint8_t* q = b->scales;
        int sc, mn;   // get_scale_min_k4
        if (is < 4) {
            sc = q[is] & 63;
            mn = q[is + 4] & 63;
        } else {
            sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4);
            mn = (q[is + 4] >> 4) | ((q[is] >> 6) << 4);
        }
        const float d1 = mul_rn(__half2float(b->d), (float)sc), m1 = mul_rn(__half2float(b->dmin), (float)mn);
        const uint8_t qb = b->qs[32 * g + l];
        const int v = r < 32 ? qb & 0xF : qb >> 4;
        return add_rn(mul_rn(d1, (float)v), -m1);   // d1 * (q & 0xF) - m1
    }
};

struct BlockQ5_K {          // QK_K = 256; Q4_K plus one high bit per weight
    __half  d;
    __half  dmin;
    uint8_t scales[12];
    uint8_t qh[kQK_K / 8];
    uint8_t qs[kQK_K / 2];
};
static_assert(sizeof(BlockQ5_K) == 176, "q5_K block");

// get_scale_min_k4 of the shared Q4_K / Q5_K scale packing.
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int* sc, int* mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

struct FmtQ5_K {
    static constexpr int qk = kQK_K, qi = 32, vdr = 2, bs = sizeof(BlockQ5_K);

    __device__ static __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
        NT_QUANT_NO_CONTRACT
        const BlockQ5_K* b = static_cast<const BlockQ5_K*>(vbq) + kbx;
        const int bq8_offset = 2 * ((iqs / 2) / 4);   // QR5_K * ((iqs / 2) / (QI8_1 / 2))
        const int* ql = reinterpret_cast<const int*>(b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(b->qh + 4 * ((iqs / 2) % 4));
        const int vl0 = ql[0], vl1 = ql[4], vh0 = qh[0] >> bq8_offset, vh1 = qh[4] >> bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(b->scales);
        const int j = bq8_offset / 2, jm = j & 1;
        const uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t) - (int32_t)(j >= 2);
        uint16_t aux[2];
        aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {   // QR5_K
            const BlockQ8_1* y = bq8_1 + bq8_offset + i;
            const int* q8 = reinterpret_cast<const int*>(y->qs) + ((iqs / 2) % 4);
            const int v0i = ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
            const int v1i = ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
            const int dot1 = __dp4a(v0i, q8[0], __dp4a(v1i, q8[4], 0));
            const int dot2 = __dp4a(0x01010101, q8[0], __dp4a(0x01010101, q8[4], 0));
            const float d8 = __half2float(y->d);
            sumf_d = add_rn(sumf_d, mul_rn(d8, (float)(dot1 * sc[i])));
            sumf_m = add_rn(sumf_m, mul_rn(d8, (float)(dot2 * m[i])));
        }
        return add_rn(mul_rn(__half2float(b->d), sumf_d), -mul_rn(__half2float(b->dmin), sumf_m));
    }

    __device__ static __forceinline__ float dequant(const void* blocks, int64_t i) {
        NT_QUANT_NO_CONTRACT
        const BlockQ5_K* b = static_cast<const BlockQ5_K*>(blocks) + i / qk;
        const int e = (int)(i % qk), g = e / 64, r = e % 64, l = r % 32, is = 2 * g + r / 32;
        int sc, mn;
        scale_min_k4(is, b->scales, &sc, &mn);
        const float d1 = mul_rn(__half2float(b->d), (float)sc), m1 = mul_rn(__half2float(b->dmin), (float)mn);
        const uint8_t qb = b->qs[32 * g + l];
        const int u = (r < 32 ? 1 : 2) << (2 * g);
        const int v = (r < 32 ? qb & 0xF : qb >> 4) + ((b->qh[l] & u) ? 16 : 0);
        return add_rn(mul_rn(d1, (float)v), -m1);   // d1 * ((ql & 0xF) + (qh & u1 ? 16 : 0)) - m1
    }
};

struct FmtQ5_1 {
    static constexpr int qk = 32, qi = 4, vdr = 2, bs = sizeof(BlockQ5_1);

    __device__ static __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
        NT_QUANT_NO_CONTRACT
        const BlockQ5_1* b = static_cast<const BlockQ5_1*>(vbq) + kbx;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < vdr; ++i) {
            const int vl = get_int_b4(b->qs, iqs + i);
            const int vh = get_int_b4(b->qh, 0) >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            sumi = __dp4a(vi0, get_int_b4(bq8_1->qs, iqs + i), sumi);
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            sumi = __dp4a(vi1, get_int_b4(bq8_1->qs, iqs + i + qi), sumi);
        }
        const float d5d8 = mul_rn(__half2float(b->d), __half2float(bq8_1->d));
        const float m5s8 = mul_rn(__half2float(b->m), __half2float(bq8_1->s));
        return add_rn(mul_rn((float)sumi, d5d8), mul_rn(m5s8, 0.5f));   // m5s8 / (QI5_1 / vdr), exact
    }

    __device__ static __forceinline__ float dequant(const void* blocks, int64_t i) {
        NT_QUANT_NO_CONTRACT
        const BlockQ5_1* b = static_cast<const BlockQ5_1*>(blocks) + i / qk;
        const int e = (int)(i % qk), j = e % 16;
        const uint32_t qh = (uint32_t)b->qh[0] | ((uint32_t)b->qh[1] << 8) | ((uint32_t)b->qh[2] << 16) |
                            ((uint32_t)b->qh[3] << 24);
        const int x = e < 16 ? (b->qs[j] & 0x0F) | (int)(((qh >> (j + 0)) << 4) & 0x10)
                             : (b->qs[j] >> 4) | (int)((qh >> (j + 12)) & 0x10);
        return add_rn(mul_rn((float)x, __half2float(b->d)), __half2float(b->m));   // x * d + m
    }
};

struct FmtQ8_0 {
    static constexpr int qk = 32, qi = 8, vdr = 2, bs = sizeof(BlockQ8_0);

    __device__ static __forceinline__ float vec_dot(const void* __restrict__ vbq, const BlockQ8_1* __restrict__ bq8_1,
                                                    int kbx, int iqs) {
        NT_QUANT_NO_CONTRACT
        const BlockQ8_0* b = static_cast<const BlockQ8_0*>(vbq) + kbx;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < vdr; ++i) sumi = __dp4a(get_int_b2(b->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
        return mul_rn(mul_rn(__half2float(b->d), __half2float(bq8_1->d)), (float)sumi);
    }

    __device__ static __forceinline__ float dequant(const void* blocks, int64_t i) {
        NT_QUANT_NO_CONTRACT
        const BlockQ8_0* b = static_cast<const BlockQ8_0*>(blocks) + i / qk;
        return mul_rn((float)b->qs[i % qk], __half2float(b->d));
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

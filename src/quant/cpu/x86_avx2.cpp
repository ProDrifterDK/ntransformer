// CPU quant kernels, AVX2 exact tier (DESIGN-v2b 2.4). Owner: S2.
// Built with -mavx2 -mfma -mf16c (CMakeLists.txt); called only when the CPU reports AVX2.
//
// Engine-native port of ggml/src/ggml-cpu/arch/x86/quants.c at llama.cpp e6d624b9a: the __AVX2__ branches
// of ggml_vec_dot_{q8_0_q8_0, q2_0_q8_0, iq2_xxs_q8_K, iq2_s_q8_K, iq1_m_q8_K} and quantize_row_q8_0.
// The AVX-512 VNNI / AVX-VNNI / BMI2 variants ggml picks on Zen 4 compute the same integers as the plain AVX2
// form for int8 values in [-127, 127], so this file always uses the AVX2 form. quantize_row_q8_K follows
// Strata's q8k_avx2.inc (engine/src/quant/x86, v0.2.19), a vector form of quantize_row_q8_K_ref.
//
// ggml: MIT License, Copyright (c) 2023-2026 The ggml authors.
// Strata: MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.
// (third_party/NOTICE-ggml-strata.md)

#include "quant_cpu.h"

#include <immintrin.h>

#include <cstring>

namespace nt::quant {

namespace {

// fp16 -> fp32 by F16C. The empty asm makes the whole vector live, so it is built by a zeroing vmovd: clang
// otherwise builds it with a vpinsrw that merges into whatever register it picks (often a live FMA accumulator),
// a false dependency that serialized the dot loops (Q8_0 2.2x slower under clang).
inline float h2f(uint16_t h) {
    __m128i x = _mm_cvtsi32_si128((int)h);
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+x"(x));
#endif
    return _mm_cvtss_f32(_mm_cvtph_ps(x));
}

inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline __m256 sum_i16_pairs_float(const __m256i x) {
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_set1_epi16(1), x));
}

inline __m256 mul_sum_i8_pairs_float(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return sum_i16_pairs_float(_mm256_maddubs_epi16(ax, sy));
}

inline __m256i mul_add_epi8(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

// Four Q2_0 weights per byte: byte b becomes b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3.
inline __m256i q2_0_unpack_32(const uint8_t* qs) {
    __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)qs));
    v = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
    v = _mm256_or_si256(v, _mm256_slli_epi32(v, 6));
    return _mm256_and_si256(v, _mm256_set1_epi32(0x03030303));
}

// 32 weights against one Q8_0 block: sum((v - 1) * y) = sum(v * y) - sum(y).
inline __m256 q2_0_dot_32(const uint8_t* qs, const int8_t* qy) {
    const __m256i v = q2_0_unpack_32(qs);
    const __m256i y = _mm256_loadu_si256((const __m256i*)qy);
    const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(v, y), _mm256_maddubs_epi16(_mm256_set1_epi8(1), y));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(p, _mm256_set1_epi16(1)));
}

inline __m256 q2_0_acc_block(const block_q2_0* x, const block_q8_0* y, __m256 acc) {
    const float dx = h2f(x->d);
    const __m256 d0 = _mm256_set1_ps(dx * h2f(y[0].d));
    const __m256 d1 = _mm256_set1_ps(dx * h2f(y[1].d));
    const __m256 p0 = q2_0_dot_32(x->qs + 0, y[0].qs);
    const __m256 p1 = q2_0_dot_32(x->qs + 8, y[1].qs);
    acc = _mm256_fmadd_ps(d0, p0, acc);
    return _mm256_fmadd_ps(d1, p1, acc);
}

// get_scale_shuffle_k4 of ggml: row i repeats 16-bit lane i.
inline __m256i get_scale_shuffle_k4(int i) {
    alignas(32) static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };
    return _mm256_load_si256((const __m256i*)k_shuffle + i);
}

// One table entry as a scalar load. The empty asm stops clang from fusing the lookups of a vector into a
// vpgatherqq / vpgatherdq, microcoded on Zen 4 (the i-quant dots ran 1.5-1.8x slower under clang); g++ keeps the
// scalar loads either way.
inline long long g64(const uint64_t* table, uint32_t i) {
    uint64_t v = table[i];
#if defined(__GNUC__) || defined(__clang__)
    __asm__("" : "+r"(v));
#endif
    return (long long)v;
}

} // namespace

void vec_dot_q8_0_q8_0_avx2(int n, float* s, const void* vx, const void* vy) {
    const block_q8_0* x = (const block_q8_0*)vx;
    const block_q8_0* y = (const block_q8_0*)vy;
    __m256 acc = _mm256_setzero_ps();
    for (int ib = 0; ib < n / QK8_0; ++ib) {
        const __m256 d = _mm256_set1_ps(h2f(x[ib].d) * h2f(y[ib].d));
        const __m256i qx = _mm256_loadu_si256((const __m256i*)x[ib].qs);
        const __m256i qy = _mm256_loadu_si256((const __m256i*)y[ib].qs);
        acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc);
    }
    *s = hsum_float_8(acc);
}

void vec_dot_q2_0_q8_0_avx2(int n, float* s, const void* vx, const void* vy) {
    const block_q2_0* x = (const block_q2_0*)vx;
    const block_q8_0* y = (const block_q8_0*)vy;
    const int nb = n / QK2_0;
    // two Q2_0 blocks per step, each into its own accumulator (two FMA chains)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 1 < nb; i += 2) {
        acc0 = q2_0_acc_block(x + i + 0, y + 2 * i + 0, acc0);
        acc1 = q2_0_acc_block(x + i + 1, y + 2 * i + 2, acc1);
    }
    if (i < nb) acc0 = q2_0_acc_block(x + i, y + 2 * i, acc0);
    *s = hsum_float_8(_mm256_add_ps(acc0, acc1));
}

void vec_dot_iq2_xxs_q8_K_avx2(int n, float* s, const void* vx, const void* vy) {
    const block_iq2_xxs* x = (const block_iq2_xxs*)vx;
    const block_q8_K* y = (const block_q8_K*)vy;
    uint32_t aux32[4];
    const uint8_t* aux8 = (const uint8_t*)aux32;
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; ++i) {
        const float d = h2f(x[i].d) * y[i].d;
        const uint16_t* q2 = x[i].qs;
        const int8_t* q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            std::memcpy(aux32, q2, 4 * sizeof(uint32_t)); q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(g64(iq2xxs_grid, aux8[3]), g64(iq2xxs_grid, aux8[2]),
                                                   g64(iq2xxs_grid, aux8[1]), g64(iq2xxs_grid, aux8[0]));
            const __m256i q2_2 = _mm256_set_epi64x(g64(iq2xxs_grid, aux8[11]), g64(iq2xxs_grid, aux8[10]),
                                                   g64(iq2xxs_grid, aux8[9]), g64(iq2xxs_grid, aux8[8]));
            // ggml applies keven_signs_q2xs (+-1 bytes) with _mm256_sign_epi8; ksigns64 (0x00 / 0xff bytes)
            // with xor-then-subtract negates the same bytes
            const __m256i s2_1 = _mm256_set_epi64x(g64(ksigns64, (aux32[1] >> 21) & 127), g64(ksigns64, (aux32[1] >> 14) & 127),
                                                   g64(ksigns64, (aux32[1] >> 7) & 127), g64(ksigns64, (aux32[1] >> 0) & 127));
            const __m256i s2_2 = _mm256_set_epi64x(g64(ksigns64, (aux32[3] >> 21) & 127), g64(ksigns64, (aux32[3] >> 14) & 127),
                                                   g64(ksigns64, (aux32[3] >> 7) & 127), g64(ksigns64, (aux32[3] >> 0) & 127));
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = (uint16_t)(aux32[1] >> 28);
            const uint16_t ls2 = (uint16_t)(aux32[3] >> 28);
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16((short)(2 * ls1 + 1)));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16((short)(2 * ls2 + 1)));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    *s = 0.125f * hsum_float_8(accumf);
}

void vec_dot_iq2_s_q8_K_avx2(int n, float* s, const void* vx, const void* vy) {
    const block_iq2_s* x = (const block_iq2_s*)vx;
    const block_q8_K* y = (const block_q8_K*)vy;
    alignas(32) static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03};
    alignas(32) static const uint8_t k_mask2[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80};
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);
    const __m256i mask1 = _mm256_load_si256((const __m256i*)k_mask1);
    const __m256i mask2 = _mm256_load_si256((const __m256i*)k_mask2);
    uint64_t aux64;
    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; ++i) {
        const float d = h2f(x[i].d) * y[i].d;
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const uint8_t* signs = x[i].qs + QK_K / 8;
        const int8_t* q8 = y[i].qs;
        std::memcpy(&aux64, x[i].scales, 8);
        const __m128i scales8 = _mm_add_epi8(_mm_slli_epi16(_mm_and_si128(_mm_set_epi64x((long long)(aux64 >> 4), (long long)aux64), m4), 1), m1);
        const __m256i scales16 = _mm256_cvtepi8_epi16(scales8);   // 0 2 4 6 8 10 12 14 1 3 5 7 9 11 13 15
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q2_1 = _mm256_set_epi64x(g64(iq2s_grid, qs[3] | ((qh[ib32 + 0] << 2) & 0x300)),
                                                   g64(iq2s_grid, qs[2] | ((qh[ib32 + 0] << 4) & 0x300)),
                                                   g64(iq2s_grid, qs[1] | ((qh[ib32 + 0] << 6) & 0x300)),
                                                   g64(iq2s_grid, qs[0] | ((qh[ib32 + 0] << 8) & 0x300)));
            const __m256i q2_2 = _mm256_set_epi64x(g64(iq2s_grid, qs[7] | ((qh[ib32 + 1] << 2) & 0x300)),
                                                   g64(iq2s_grid, qs[6] | ((qh[ib32 + 1] << 4) & 0x300)),
                                                   g64(iq2s_grid, qs[5] | ((qh[ib32 + 1] << 6) & 0x300)),
                                                   g64(iq2s_grid, qs[4] | ((qh[ib32 + 1] << 8) & 0x300)));
            qs += 8;
            uint32_t sg[2];
            std::memcpy(sg, signs, 8);
            signs += 8;
            __m256i aux256 = _mm256_set1_epi32((int)sg[0]);
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);
            aux256 = _mm256_set1_epi32((int)sg[1]);
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32 + 0)));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_shuffle_epi8(scales16, get_scale_shuffle_k4(ib32 + 1)));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    *s = 0.125f * hsum_float_8(accumf);
}

void vec_dot_iq1_m_q8_K_avx2(int n, float* s, const void* vx, const void* vy) {
    const block_iq1_m* x = (const block_iq1_m*)vx;
    const block_q8_K* y = (const block_q8_K*)vy;
    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    // VPSHUFB cannot cross 128-bit lanes so odd shifts go to upper half.
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const long long kneg = -1, kpos = 0x0101010101010101LL;
    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; ++i) {
        const int8_t* q8 = y[i].qs;
        const uint8_t* qs = x[i].qs;
        const uint8_t* qh = x[i].qh;
        uint16_t sc[4];
        std::memcpy(sc, x[i].scales, 8);
        const uint16_t scale = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        long long sc64;
        std::memcpy(&sc64, x[i].scales, 8);
        __m256i scales = _mm256_set1_epi64x(sc64);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
        // Indices to repeat each scale 8 times.
        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m256i q1b_1 = _mm256_set_epi64x(
                g64(iq1s_grid, qs[3] | (((uint16_t)qh[1] << 4) & 0x700)), g64(iq1s_grid, qs[2] | (((uint16_t)qh[1] << 8) & 0x700)),
                g64(iq1s_grid, qs[1] | (((uint16_t)qh[0] << 4) & 0x700)), g64(iq1s_grid, qs[0] | (((uint16_t)qh[0] << 8) & 0x700)));
            const __m256i q1b_2 = _mm256_set_epi64x(
                g64(iq1s_grid, qs[7] | (((uint16_t)qh[3] << 4) & 0x700)), g64(iq1s_grid, qs[6] | (((uint16_t)qh[3] << 8) & 0x700)),
                g64(iq1s_grid, qs[5] | (((uint16_t)qh[2] << 4) & 0x700)), g64(iq1s_grid, qs[4] | (((uint16_t)qh[2] << 8) & 0x700)));
            const __m256i delta1 = _mm256_set_epi64x(qh[1] & 0x80 ? kneg : kpos, qh[1] & 0x08 ? kneg : kpos,
                                                     qh[0] & 0x80 ? kneg : kpos, qh[0] & 0x08 ? kneg : kpos);
            const __m256i delta2 = _mm256_set_epi64x(qh[3] & 0x80 ? kneg : kpos, qh[3] & 0x08 ? kneg : kpos,
                                                     qh[2] & 0x80 ? kneg : kpos, qh[2] & 0x08 ? kneg : kpos);
            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i dot1 = mul_add_epi8(q1b_1, q8b_1);
            const __m256i dot2 = mul_add_epi8(q1b_2, q8b_2);
            const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_1, delta1));
            const __m256i dot4 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_2, delta2));
            const __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
            const __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);
            scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
            scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);
            const __m256i p1 = _mm256_madd_epi16(dot1, scale1);
            const __m256i p2 = _mm256_madd_epi16(dot2, scale2);
            const __m256i p3 = _mm256_madd_epi16(dot3, scale1);
            const __m256i p4 = _mm256_madd_epi16(dot4, scale2);
            sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p2));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p3, p4));
            qs += 8; qh += 4;
        }
        const __m256 d = _mm256_set1_ps(y[i].d * h2f(scale));
        accum1 = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi1), accum1);
        accum2 = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(sumi2), accum2);
    }
    // ggml writes hsum(accum1) + IQ1M_DELTA * hsum(accum2); its FMA build contracts that into one FMA.
    *s = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(hsum_float_8(accum2)), _mm_set_ss(IQ1M_DELTA), _mm_set_ss(hsum_float_8(accum1))));
}

void quantize_row_q8_0_avx2(const float* x, void* vy, int64_t k) {
    block_q8_0* y = (block_q8_0*)vy;
    const __m256 signBit = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int64_t i = 0; i < k / QK8_0; i++) {
        __m256 v0 = _mm256_loadu_ps(x);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += 32;
        __m256 maxAbs = _mm256_andnot_ps(signBit, v0);
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v1));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v2));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v3));
        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float maxScalar = _mm_cvtss_f32(max4);
        const float d = maxScalar / 127.f;
        y[i].d = _cvtss_sh(d, 0);
        const float id = (maxScalar != 0.0f) ? 127.f / maxScalar : 0.0f;
        const __m256 mul = _mm256_set1_ps(id);
        v0 = _mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);
        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        i0 = _mm256_permutevar8x32_epi32(i0, perm);
        _mm256_storeu_si256((__m256i*)y[i].qs, i0);
    }
}

void quantize_row_q8_K_avx2(const float* x, void* vy, int64_t k) {
    block_q8_K* y = (block_q8_K*)vy;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int64_t i = 0; i < k / QK_K; ++i, x += QK_K) {
        __m256 m = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) m = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!amax) {
            std::memset(&y[i], 0, sizeof(block_q8_K));
            continue;
        }
        // the reference keeps the first value whose magnitude is the block maximum
        float mx = 0.f;
        const __m256 va = _mm256_set1_ps(amax);
        for (int j = 0; j < QK_K; j += 8) {
            const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
            if (msk) {
                int b = 0;
                while (!((msk >> b) & 1)) ++b;
                mx = x[j + b];
                break;
            }
        }
        const float iscale = -127.f / mx;
        const __m256 vis = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 32) {
            __m256i v[4];
            for (int q = 0; q < 4; ++q) {
                __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q));
#if defined(__GNUC__)
                // the reference rounds the product before the magic add: keep a contracting compiler from fusing them
                __asm__("" : "+x"(p));
#endif
                const __m256 t = _mm256_add_ps(p, magic);
                v[q] = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), mant), off), c127);
                // the reference stores MIN(127, v) into an int8 (keeps the low byte) and sums those bytes
                v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);
            }
            for (int q = 0; q < 2; ++q) {   // two 16-value sums
                const __m256i sum = _mm256_add_epi32(v[2 * q], v[2 * q + 1]);
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
                s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
                y[i].bsums[j / 16 + q] = (int16_t)_mm_cvtsi128_si32(s4);
            }
            const __m256i p16a = _mm256_packs_epi32(v[0], v[1]), p16b = _mm256_packs_epi32(v[2], v[3]);
            _mm256_storeu_si256((__m256i*)(y[i].qs + j), _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm));
        }
        y[i].d = 1 / iscale;
    }
}

} // namespace nt::quant

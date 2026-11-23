// CPU quant kernels, AVX-512 fast tier, opt-in with Q4X_CPU_ISA=avx512 (DESIGN-v2b 2.4). Owner: S2c.
// Built with the AVX-512 F/BW/VL/DQ/VNNI/VBMI/VPOPCNTDQ + BMI2 flags (CMakeLists.txt) on every x86 host; any code
// in this file may use them, so call into it only after cpu_supports(CpuIsa::avx512).
//
// Multi-token rows: the weights of a 64-value step are decoded once and applied to every token of the group
// (1..4 tokens a pass, longer windows in passes of 4). Each token's dot sees the same operations in the same order
// whatever the group size, and that order is ggml-cpu's AVX2 one: the integer lanes of a step fold to ggml's eight
// 32-bit lanes (exact integer sums), the block scale is f16(d_w) * d_y, eight float lanes accumulate across blocks
// by FMA, ggml's hsum_float_8 and the format constant come last. So every output has the bits of the AVX2 exact
// tier (and of the oracle) at any window size, not only the same bits across window sizes.
//
// Ported from Strata v0.2.19 engine/src/kernels/cpu/iq_avx512.cpp (FmtX<16> IQ2_XXS and Fmt<22> IQ2_S decode,
// VPOPCNTDQ sign parity, row_dot_x, rows_m IQ1_M with pdep/pext) and the Q2_0 VPMULTISHIFTQB unpack and
// VNNI dot of engine/src/kernels/cpu/expert.cpp, re-targeted to the GGUF block layouts and Q8_0 activations the
// oracle uses (the Strata Q2_0 row uses its own activation format and float order). Left out: grid gathers
// (microcoded on Zen 4, measured slower there by Strata) and software prefetch (no gain measured on Box A).
//
// ggml: MIT License, Copyright (c) 2023-2026 The ggml authors.
// Strata: MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors.
// (third_party/NOTICE-ggml-strata.md)

#include "quant_cpu.h"

#include <immintrin.h>

#include <cstring>
#include <type_traits>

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
inline uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t u32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint64_t u64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// ggml's hsum_float_8: ((a0+a4)+(a2+a6)) + ((a1+a5)+(a3+a7)).
inline float hsum8(const __m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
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

// 16 integer lanes of a 64-value step (low half = the even 32-value chunk) -> ggml's 8 lanes.
inline __m256i fold(const __m512i a) {
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}

// Calls fn(integral_constant<int, K>, t0) for token groups [t0, t0 + K) covering [0, nt), K <= 4.
template <typename Fn>
inline void for_token_groups(int nt, Fn&& fn) {
    int t0 = 0;
    for (; t0 + 4 <= nt; t0 += 4) fn(std::integral_constant<int, 4>{}, t0);
    switch (nt - t0) {
        case 3: fn(std::integral_constant<int, 3>{}, t0); break;
        case 2: fn(std::integral_constant<int, 2>{}, t0); break;
        case 1: fn(std::integral_constant<int, 1>{}, t0); break;
        default: break;
    }
}

// The Q8_0 activation scales of a call as floats, converted once per token instead of once per row and block.
constexpr int kMaxN = 16384;   // longer rows take the AVX2 loop (same bits)
template <int NT>
inline void act_scales(const block_q8_0* const* y, int nblk, float (*dy)[kMaxN / QK8_0]) {
    for (int t = 0; t < NT; ++t)
        for (int b = 0; b < nblk; ++b) dy[t][b] = h2f(y[t][b].d);
}

// ---- Q8_0 x Q8_0: one FMA chain in block order (ggml AVX2: per block, lane l = values 4l..4l+3, |x| times
// sign(y, x), d_x * d_y). 256-bit VNNI: one vpdpbusd for ggml's maddubs + madd; |x| shared by the tokens.
// (Two blocks in a 512-bit register measured slower: the per-token insert and extract cost more than they save.)
template <int NT>
void rows_q8_0(int n, const uint8_t* w, size_t stride, int nrows, const void* const* act, float* const* out) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*)act[t];
    const int nb = n / QK8_0;
    float dy[NT][kMaxN / QK8_0];
    act_scales<NT>(y, nb, dy);
    const __m256i zero = _mm256_setzero_si256();
    for (int r = 0; r < nrows; ++r) {
        const block_q8_0* x = (const block_q8_0*)(w + (size_t)r * stride);
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int ib = 0; ib < nb; ++ib) {
            const __m256i wq = _mm256_loadu_si256((const __m256i*)x[ib].qs);
            const __m256i aw = _mm256_abs_epi8(wq);
            const float d0 = h2f(x[ib].d);
            for (int t = 0; t < NT; ++t) {
                const __m256i yv = _mm256_loadu_si256((const __m256i*)y[t][ib].qs);
                const __m256i p = _mm256_dpbusd_epi32(zero, aw, _mm256_sign_epi8(yv, wq));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * dy[t][ib]), _mm256_cvtepi32_ps(p), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(acc[t]);
    }
}

// ---- Q2_0 x Q8_0: 64 codes of a block by one VPMULTISHIFTQB (output byte 8q+i = (u16_q >> 2i) & 3, i.e. byte k
// of qs gives values 4k..4k+3), weights v - 1 in {-1, 0, 1, 2}. ggml's AVX2 dot keeps two FMA chains, even blocks
// in acc0 and odd blocks in acc1 (the single tail block is even), and sums them before the hsum. The unpack is
// shared by the tokens; per token the two 32-value halves go through 256-bit VNNI.
inline __m512i q2_0_unpack64(const uint8_t* qs) {
    const __m512i lanes = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i*)qs));   // 8 u16 -> 8 qwords
    const __m512i ctrl = _mm512_set1_epi64((long long)0x0E0C0A0806040200ULL);            // (control, data)
    return _mm512_and_si512(_mm512_multishift_epi64_epi8(ctrl, lanes), _mm512_set1_epi8(3));
}

template <int NT>
void rows_q2_0(int n, const uint8_t* w, size_t stride, int nrows, const void* const* act, float* const* out) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*)act[t];
    const int nb = n / QK2_0;
    float dy[NT][kMaxN / QK8_0];
    act_scales<NT>(y, 2 * nb, dy);
    const __m512i one = _mm512_set1_epi8(1);
    const __m256i zero = _mm256_setzero_si256();
    for (int r = 0; r < nrows; ++r) {
        const block_q2_0* x = (const block_q2_0*)(w + (size_t)r * stride);
        __m256 acc[2][NT];
        for (int t = 0; t < NT; ++t) acc[0][t] = acc[1][t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m512i wv = _mm512_sub_epi8(q2_0_unpack64(x[i].qs), one);
            const __m512i aw = _mm512_abs_epi8(wv);
            const __mmask64 neg = _mm512_movepi8_mask(wv);
            const __m256i aw0 = _mm512_castsi512_si256(aw), aw1 = _mm512_extracti64x4_epi64(aw, 1);
            const __mmask32 n0 = (__mmask32)neg, n1 = (__mmask32)(neg >> 32);
            const float dx = h2f(x[i].d);
            __m256* a = acc[i & 1];
            for (int t = 0; t < NT; ++t) {
                const block_q8_0* yb = y[t] + 2 * i;
                const __m256i y0 = _mm256_loadu_si256((const __m256i*)yb[0].qs);
                const __m256i y1 = _mm256_loadu_si256((const __m256i*)yb[1].qs);
                const __m256i p0 = _mm256_dpbusd_epi32(zero, aw0, _mm256_mask_sub_epi8(y0, n0, zero, y0));
                const __m256i p1 = _mm256_dpbusd_epi32(zero, aw1, _mm256_mask_sub_epi8(y1, n1, zero, y1));
                a[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * dy[t][2 * i]), _mm256_cvtepi32_ps(p0), a[t]);
                a[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * dy[t][2 * i + 1]), _mm256_cvtepi32_ps(p1), a[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(_mm256_add_ps(acc[0][t], acc[1][t]));
    }
}

// ---- IQ2_XXS / IQ2_S x Q8_K: once per 256-value block, a table of the 16 half-sub-block scales (2*ls+1, int16)
// and the four 64-bit negate masks; per 64-value step j, the grid magnitudes g (8 lookups) and the step's scale
// words by one vpermw. Per token: the signed activations times g by maddubs, times the scales and accumulated by
// vpdpwssd (madd + add). The per-block scale table and sign masks replace Strata's per-step scalar packing
// (IQ2_S 1.5x, IQ2_XXS 1.1x faster at one token on Box A).

struct FmtIq2xxs {   // d, qs[32] u16: per 32 values 4 grid bytes, then 4 x 7-bit sign index + 4-bit scale
    static constexpr int bytes = sizeof(block_iq2_xxs);
    // Per block: the 2*ls+1 table (int16 word 4*sb+2 = top nibble of qs dword 2*sb+1) and the 64-bit negate
    // masks of the four 64-value steps: sign byte 4*sb+l = the 7-bit field l of dword 2*sb+1 plus its parity.
    static inline void prep(const uint8_t* b, __m512i& stab, uint64_t sm[4]) {
        const __m512i q = _mm512_loadu_si512((const void*)(b + 2));
        stab = _mm512_add_epi32(_mm512_slli_epi32(_mm512_srli_epi32(q, 28), 1), _mm512_set1_epi32(1));
        const __m512i sh = _mm512_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21, 0, 7, 14, 21);
        const __m512i lo = _mm512_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7);
        const __m512i hi = _mm512_add_epi32(lo, _mm512_set1_epi32(8));
        for (int h = 0; h < 2; ++h) {
            const __m512i f = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(h ? hi : lo, q), sh),
                                               _mm512_set1_epi32(127));
            const __m512i par = _mm512_slli_epi32(_mm512_and_si512(_mm512_popcnt_epi32(f), _mm512_set1_epi32(1)), 7);
            const __m128i sb = _mm512_cvtepi32_epi8(_mm512_or_si512(f, par));
            sm[2 * h] = (uint64_t)_mm_cvtsi128_si64(sb);
            sm[2 * h + 1] = (uint64_t)_mm_extract_epi64(sb, 1);
        }
    }
    static inline __m512i scale_idx(int j) {   // words 0-15 -> sub-block 2j, 16-31 -> sub-block 2j+1
        const short a = (short)(8 * j + 2), c = (short)(8 * j + 6);
        return _mm512_set_epi16(c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, c, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a, a);
    }
    static inline __m512i grid(const uint8_t* b, int j) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), b0 = u32(q + 8);
        return _mm512_set_epi64(g64(iq2xxs_grid, b0 >> 24), g64(iq2xxs_grid, (b0 >> 16) & 255),
                                g64(iq2xxs_grid, (b0 >> 8) & 255), g64(iq2xxs_grid, b0 & 255),
                                g64(iq2xxs_grid, a0 >> 24), g64(iq2xxs_grid, (a0 >> 16) & 255),
                                g64(iq2xxs_grid, (a0 >> 8) & 255), g64(iq2xxs_grid, a0 & 255));
    }
};

struct FmtIq2s {   // d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int bytes = sizeof(block_iq2_s);
    // 2*ls+1 in int16 word 2*sb (low nibble: values 0-15 of sub-block sb) and 2*sb+1 (high nibble: 16-31)
    // Per block: the 2*ls+1 table (int16 word 2*sb = low nibble, values 0-15 of sub-block sb; 2*sb+1 = high
    // nibble, values 16-31) and the four steps' negate masks (the sign bytes as stored).
    static inline void prep(const uint8_t* b, __m512i& stab, uint64_t sm[4]) {
        const __m128i x = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(b + 74)));
        const __m128i lo = _mm_and_si128(x, _mm_set1_epi16(15)), hi = _mm_srli_epi16(x, 4);
        const __m256i t = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(lo, hi)), _mm_unpackhi_epi16(lo, hi), 1);
        stab = _mm512_castsi256_si512(_mm256_add_epi16(_mm256_slli_epi16(t, 1), _mm256_set1_epi16(1)));
        std::memcpy(sm, b + 34, 32);
    }
    static inline __m512i scale_idx(int j) {   // words 0-7, 8-15, 16-23, 24-31 -> table words 4j .. 4j+3
        const short a = (short)(4 * j), b = (short)(4 * j + 1), c = (short)(4 * j + 2), d = (short)(4 * j + 3);
        return _mm512_set_epi16(d, d, d, d, d, d, d, d, c, c, c, c, c, c, c, c, b, b, b, b, b, b, b, b, a, a, a, a, a, a, a, a);
    }
    static inline __m512i grid(const uint8_t* b, int j) {
        const uint8_t* qs = b + 2 + 8 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        return _mm512_set_epi64(g64(iq2s_grid, qs[7] | ((h1 << 2) & 0x300)), g64(iq2s_grid, qs[6] | ((h1 << 4) & 0x300)),
                                g64(iq2s_grid, qs[5] | ((h1 << 6) & 0x300)), g64(iq2s_grid, qs[4] | ((h1 << 8) & 0x300)),
                                g64(iq2s_grid, qs[3] | ((h0 << 2) & 0x300)), g64(iq2s_grid, qs[2] | ((h0 << 4) & 0x300)),
                                g64(iq2s_grid, qs[1] | ((h0 << 6) & 0x300)), g64(iq2s_grid, qs[0] | ((h0 << 8) & 0x300)));
    }
};

template <class F, int NT>
void rows_iq2(int n, const uint8_t* w, size_t stride, int nrows, const void* const* act, float* const* out) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*)act[t];
    const int nb = n / QK_K;
    const __m512i zero = _mm512_setzero_si512();
    const __m512i sidx[4] = {F::scale_idx(0), F::scale_idx(1), F::scale_idx(2), F::scale_idx(3)};
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = w + (size_t)r * stride;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t)i * F::bytes;
            __m512i acci[NT];
            for (int t = 0; t < NT; ++t) acci[t] = zero;
            __m512i stab;
            uint64_t sm[4];
            F::prep(blk, stab, sm);
            for (int j = 0; j < 4; ++j) {
                const __m512i g = F::grid(blk, j);
                const __mmask64 m = _cvtu64_mask64(sm[j]);
                const __m512i sc = _mm512_permutexvar_epi16(sidx[j], stab);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*)(y[t][i].qs + 64 * j));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                    acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
                }
            }
            const float dx = h2f(u16(blk));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold(acci[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = 0.125f * hsum8(accf[t]);
    }
}

// ---- IQ1_M x Q8_K: grid indices by two pdep (ggml's BMI2 form), the +-1 delta signs by one pext into a mask of
// the 8-value groups; the signed grid bytes split into |g| and a negate mask. The delta term is the activation's
// pair sums times +-scale (the same integers as ggml's maddubs(1, sign(q8, delta)) times scale). d is the f16 in
// the top nibbles of the four scale words. ggml's build fuses the final hsum1 + IQ1M_DELTA * hsum2 into one FMA.
template <int NT>
void rows_iq1_m(int n, const uint8_t* w, size_t stride, int nrows, const void* const* act, float* const* out) {
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*)act[t];
    const int nb = n / QK_K;
    const __m256i mask = _mm256_set1_epi16(0x7), mone = _mm256_set1_epi16(1);
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);
    const __m512i zero = _mm512_setzero_si512(), one8 = _mm512_set1_epi8(1);
    // The 32 scale words of 64-value step it out of the 16 decoded scales (order 4e + j for shift e, word j):
    // words 0-7 sub-block 2it low half, 8-15 its high half, 16-23 sub-block 2it+1 low, 24-31 its high half.
    __m512i sidx[4];
    for (int it = 0; it < 4; ++it)
        sidx[it] = _mm512_set_epi16(12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it, 12 + it,
                                    4 + it, 4 + it, 4 + it, 4 + it, 4 + it, 4 + it, 4 + it, 4 + it,
                                    8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it, 8 + it,
                                    it, it, it, it, it, it, it, it);
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = w + (size_t)r * stride;
        __m256 a1[NT], a2[NT];
        for (int t = 0; t < NT; ++t) a1[t] = a2[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t)i * sizeof(block_iq1_m);
            const uint8_t* qs = blk;
            const uint8_t* qh = blk + 32;
            const uint8_t* scb = blk + 48;
            const uint16_t sc0 = u16(scb), sc1 = u16(scb + 2), sc2 = u16(scb + 4), sc3 = u16(scb + 6);
            const uint16_t d16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000));
            __m256i scales = _mm256_set1_epi64x((long long)u64(scb));
            scales = _mm256_srlv_epi64(scales, scales_shift);
            scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
            const __m512i sctab = _mm512_castsi256_si512(scales);
            __m512i s1[NT], s2[NT];
            for (int t = 0; t < NT; ++t) s1[t] = s2[t] = zero;
            for (int it = 0; it < 4; ++it) {
                const uint32_t qh32 = u32(qh + 4 * it);
                const uint64_t p1 = _pdep_u64(u32(qs + 8 * it), 0x00ff00ff00ff00ffULL) |
                                    _pdep_u64(qh32 & 0x7777, 0x0f000f000f000f00ULL);
                const uint64_t p2 = _pdep_u64(u32(qs + 8 * it + 4), 0x00ff00ff00ff00ffULL) |
                                    _pdep_u64((qh32 >> 16) & 0x7777, 0x0f000f000f000f00ULL);
                uint16_t ix[8];
                std::memcpy(ix, &p1, 8);
                std::memcpy(ix + 4, &p2, 8);
                const __m512i g = _mm512_set_epi64(g64(iq1s_grid, ix[7]), g64(iq1s_grid, ix[6]),
                                                   g64(iq1s_grid, ix[5]), g64(iq1s_grid, ix[4]),
                                                   g64(iq1s_grid, ix[3]), g64(iq1s_grid, ix[2]),
                                                   g64(iq1s_grid, ix[1]), g64(iq1s_grid, ix[0]));
                const __m512i sc = _mm512_permutexvar_epi16(sidx[it], sctab);
                // bit 3 of the qh nibble of each 8-value group negates that group's 4 scale words
                const __mmask32 dneg = (__mmask32)(_pdep_u32(_pext_u32(qh32, 0x88888888u), 0x11111111u) * 15u);
                const __m512i ssc = _mm512_mask_sub_epi16(sc, dneg, zero, sc);
                const __m512i ag = _mm512_abs_epi8(g);
                const __mmask64 gneg = _mm512_movepi8_mask(g);
                for (int t = 0; t < NT; ++t) {
                    const __m512i q8 = _mm512_loadu_si512((const void*)(y[t][i].qs + 64 * it));
                    const __m512i ys = _mm512_mask_sub_epi8(q8, gneg, zero, q8);
                    s1[t] = _mm512_dpwssd_epi32(s1[t], _mm512_maddubs_epi16(ag, ys), sc);
                    s2[t] = _mm512_dpwssd_epi32(s2[t], _mm512_maddubs_epi16(one8, q8), ssc);
                }
            }
            const float dx = h2f(d16);
            for (int t = 0; t < NT; ++t) {
                const __m256 d = _mm256_set1_ps(y[t][i].d * dx);
                a1[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold(s1[t])), a1[t]);
                a2[t] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(fold(s2[t])), a2[t]);
            }
        }
        for (int t = 0; t < NT; ++t)
            out[t][r] = _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(hsum8(a2[t])), _mm_set_ss(IQ1M_DELTA), _mm_set_ss(hsum8(a1[t]))));
    }
}

template <VecDotFn F>
void rows_avx2(int n, const void* w, size_t stride, int nrows, const void* const* act, int nt, float* const* out) {
    for (int r = 0; r < nrows; ++r)
        for (int t = 0; t < nt; ++t) F(n, &out[t][r], (const uint8_t*)w + (size_t)r * stride, act[t]);
}

} // namespace

void vec_dot_rows_q8_0_q8_0_avx512(int n, const void* w, size_t stride, int nrows, const void* const* act, int nt,
                                   float* const* out) {
    if (n > kMaxN) { rows_avx2<vec_dot_q8_0_q8_0_avx2>(n, w, stride, nrows, act, nt, out); return; }
    for_token_groups(nt, [&](auto k, int t0) {
        rows_q8_0<decltype(k)::value>(n, (const uint8_t*)w, stride, nrows, act + t0, out + t0);
    });
}

void vec_dot_rows_q2_0_q8_0_avx512(int n, const void* w, size_t stride, int nrows, const void* const* act, int nt,
                                   float* const* out) {
    if (n > kMaxN) { rows_avx2<vec_dot_q2_0_q8_0_avx2>(n, w, stride, nrows, act, nt, out); return; }
    for_token_groups(nt, [&](auto k, int t0) {
        rows_q2_0<decltype(k)::value>(n, (const uint8_t*)w, stride, nrows, act + t0, out + t0);
    });
}

void vec_dot_rows_iq2_xxs_q8_K_avx512(int n, const void* w, size_t stride, int nrows, const void* const* act, int nt,
                                      float* const* out) {
    for_token_groups(nt, [&](auto k, int t0) {
        rows_iq2<FmtIq2xxs, decltype(k)::value>(n, (const uint8_t*)w, stride, nrows, act + t0, out + t0);
    });
}

void vec_dot_rows_iq2_s_q8_K_avx512(int n, const void* w, size_t stride, int nrows, const void* const* act, int nt,
                                    float* const* out) {
    for_token_groups(nt, [&](auto k, int t0) {
        rows_iq2<FmtIq2s, decltype(k)::value>(n, (const uint8_t*)w, stride, nrows, act + t0, out + t0);
    });
}

void vec_dot_rows_iq1_m_q8_K_avx512(int n, const void* w, size_t stride, int nrows, const void* const* act, int nt,
                                    float* const* out) {
    for_token_groups(nt, [&](auto k, int t0) {
        rows_iq1_m<decltype(k)::value>(n, (const uint8_t*)w, stride, nrows, act + t0, out + t0);
    });
}

void vec_dot_q8_0_q8_0_avx512(int n, float* s, const void* vx, const void* vy) {
    if (n > kMaxN) { vec_dot_q8_0_q8_0_avx2(n, s, vx, vy); return; }
    rows_q8_0<1>(n, (const uint8_t*)vx, 0, 1, &vy, &s);
}
void vec_dot_q2_0_q8_0_avx512(int n, float* s, const void* vx, const void* vy) {
    if (n > kMaxN) { vec_dot_q2_0_q8_0_avx2(n, s, vx, vy); return; }
    rows_q2_0<1>(n, (const uint8_t*)vx, 0, 1, &vy, &s);
}
void vec_dot_iq2_xxs_q8_K_avx512(int n, float* s, const void* vx, const void* vy) {
    rows_iq2<FmtIq2xxs, 1>(n, (const uint8_t*)vx, 0, 1, &vy, &s);
}
void vec_dot_iq2_s_q8_K_avx512(int n, float* s, const void* vx, const void* vy) {
    rows_iq2<FmtIq2s, 1>(n, (const uint8_t*)vx, 0, 1, &vy, &s);
}
void vec_dot_iq1_m_q8_K_avx512(int n, float* s, const void* vx, const void* vy) {
    rows_iq1_m<1>(n, (const uint8_t*)vx, 0, 1, &vy, &s);
}

} // namespace nt::quant

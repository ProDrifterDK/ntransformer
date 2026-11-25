// qwen4exp batched prefill GEMMs of Q4X_PREFILL_Q8: Q8_0 x q8_0 (launch_prefill_q8q8_gemm, KL8; AVX2
// order since z5) and F32 x f32 in the CPU oracle's order (launch_prefill_f32_gemm_ggml, z5).
//
// Failure modes this test must catch (written before the kernels):
//   M1 an output's arithmetic is not K2 Avx2's (the llama.cpp CPU oracle's Q8_0 order: eight lane
//      chains fma(d_w * d_a, float(lane sumi), acc) in block order, then hsum_float_8): every column
//      is compared bitwise with launch_q8q8_gemv(Avx2) run on that column alone
//   M2 tile edges: rows, columns or K blocks that are not whole tiles / K chunks drop or repeat work
//      (rows 1..300, T 1..70, nb 1..9 around the 4-block chunk, the four tile shapes)
//   M3 the column -> activation row map (tok) misread: permuted, repeated rows from a larger set
//   M4 a tok entry outside [0, n_act) reads memory or leaves stale data: its column must be NaN
//   M5 writes outside the output: rows >= rows inside the ldy stride and columns >= T keep canaries
//   M6 int8 extremes (-128 in weights and activations) overflow or sign errors in the int dot
//   M7 the bits depend on T or the tile: the same column at T = 1 and inside T = 70 must agree
//      (implied by M1, whose reference is one column at a time)
// The block scales span 2^-12..2^6 so that another float order or association changes the bits.
// F32 GEMM (reference: a host emulation written from ggml's source, std::fma, no contraction):
//   F1 the wrong lane-chain rule: 16 chains (tinyBLAS) need rows % 4 == 0 and n_rule >= 2, else 64
//      (ggml_vec_dot_f32); cases on both sides of each condition
//   F2 another reduce association (64-chain fold (s0 + s2) + (s1 + s3), _mm512_reduce_add_ps tree)
//   F3 mul + add instead of fma in a chain, or a chain over c in the wrong order
//   F4 tile edges: rows and T not multiples of 16, several K chunks of 64
//   F5 writes outside rows < rows inside the ldy stride or columns >= T (canaries)
// Values carry 24-bit mantissas with exponents over 2^-8..2^8, so the products and sums round.
// The oracle's scalar math (q4x_gemv.cuh, used by the Q4X_PREFILL_Q8 ggml forms), checked against the real
// functions on this host when it is the oracle's kind (glibc 2.39 with FMA, AVX-512F/DQ), else SKIP:
//   X1 expf_glibc differs from the host libm expf (random over [-110, 92] plus the slow-path edges)
//   X2 log1pf_glibc differs from the host libm log1pf (random over (-1, 2^40) plus each branch's edges)
//   X3 sigmoid_glibc differs from 1 / (1 + expf(-x)) with the host libm
//   X4 expf_ggml_avx512 differs from ggml_v_expf's __AVX512F__ code (vec.h, copied verbatim, MIT)
//   X5 the device sqrtf the ggml forms use is not correctly rounded (HIP's __fsqrt_rn is the native
//      approximation without OCML_BASIC_ROUNDED_OPERATIONS; the host sqrtf is IEEE)
//
// Exit 0 = pass, 1 = fail, 77 = skip (no GPU).

#include "model/qwen4exp/q4x_gemv.cuh"
#include "model/qwen4exp/q4x_moe.h"
#include "model/qwen4exp/q4x_prefill.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__x86_64__) && defined(__GLIBC__)
#include <gnu/libc-version.h>
#include <immintrin.h>
#define Q4X_TEST_HOST_MATH 1
#endif

using namespace nt::q4x;

namespace {

int g_fail = 0;
int g_checks = 0;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);   \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

uint64_t g_rng = 0x9e3779b97f4a7c15ull;
uint64_t next_u64() {   // splitmix64
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
int8_t rand_i8() {
    const int v = (int)(next_u64() % 256) - 128;
    return (int8_t)v;
}
// fp16-exact scale with a wide exponent spread (sign included)
float rand_scale() {
    const int e = (int)(next_u64() % 19) - 12;   // 2^-12 .. 2^6
    const float m = 1.0f + (float)(next_u64() % 1024) / 1024.0f;
    const float v = std::ldexp(m, e) * ((next_u64() & 1) ? -1.0f : 1.0f);
    return __half2float(__float2half_rn(v));
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
bool is_nan(float f) { return (bits(f) & 0x7f800000u) == 0x7f800000u && (bits(f) & 0x007fffffu) != 0; }

struct Case {
    int rows, nb, T, n_act;
    bool gather;
    int bad;   // number of bad tok entries (gather only)
    int pad;   // ldy - rows
};

void run_case(const Case& c) {
    const int cols = c.nb * 32, ldy = c.rows + c.pad;
    // weights: rows x nb blocks of 34 bytes
    std::vector<uint8_t> w((size_t)c.rows * c.nb * 34);
    for (int r = 0; r < c.rows; ++r)
        for (int b = 0; b < c.nb; ++b) {
            uint8_t* blk = &w[((size_t)r * c.nb + b) * 34];
            const __half h = __float2half_rn(rand_scale());
            std::memcpy(blk, &h, 2);
            for (int k = 0; k < 32; ++k) blk[2 + k] = (uint8_t)rand_i8();
            if (((r + b) & 7) == 0) blk[2 + (r % 32)] = (uint8_t)0x80;   // M6: -128
        }
    std::vector<int8_t> aq((size_t)c.n_act * cols);
    std::vector<float> ad((size_t)c.n_act * c.nb);
    for (auto& v : aq) v = rand_i8();
    for (size_t i = 0; i < aq.size(); i += 97) aq[i] = -128;   // M6
    for (auto& v : ad) v = rand_scale();
    std::vector<int32_t> tok(c.T);
    for (int j = 0; j < c.T; ++j) tok[j] = c.gather ? (int32_t)(next_u64() % c.n_act) : j;
    if (c.gather)   // M4: bad rows at deterministic places
        for (int k = 0; k < c.bad && k < c.T; ++k) tok[(k * 7 + 3) % c.T] = (k & 1) ? c.n_act : -1;
    if (c.gather && c.T > 2) tok[1] = tok[0];   // M3: a repeated row (unless overwritten as bad)

    uint8_t* dw = nullptr;
    int8_t* daq = nullptr;
    float *dad = nullptr, *dy = nullptr, *dref = nullptr;
    int32_t* dtok = nullptr;
    const int Tcap = c.T + 3;   // M5: canary columns past T
    CK(cudaMalloc(&dw, w.size()));
    CK(cudaMalloc(&daq, aq.size()));
    CK(cudaMalloc(&dad, ad.size() * 4));
    CK(cudaMalloc(&dtok, tok.size() * 4));
    CK(cudaMalloc(&dy, (size_t)Tcap * ldy * 4));
    CK(cudaMalloc(&dref, (size_t)c.rows * 4));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(daq, aq.data(), aq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dad, ad.data(), ad.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
    float canary;   // a NaN payload the kernel never writes
    {
        const uint32_t u = 0x7f8dead1u;
        std::memcpy(&canary, &u, 4);
    }
    std::vector<float> y((size_t)Tcap * ldy, canary);
    CK(cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
    launch_prefill_q8q8_gemm(dw, c.rows, cols, Q8Act{daq, dad}, c.gather ? dtok : nullptr, c.n_act, c.T, dy, ldy, 0);
    CK(cudaGetLastError());
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));

    int bad_cols = 0, mism = 0, canary_hits = 0, nonzero = 0;
    std::vector<float> ref(c.rows);
    for (int j = 0; j < c.T; ++j) {
        const int a = tok[j];
        const bool bad = a < 0 || a >= c.n_act;
        if (bad) {
            ++bad_cols;
            for (int r = 0; r < c.rows; ++r)
                if (!is_nan(y[(size_t)j * ldy + r]) || bits(y[(size_t)j * ldy + r]) == bits(canary)) ++mism;
        } else {
            launch_q8q8_gemv(dw, Q8Act{daq + (size_t)a * cols, dad + (size_t)a * c.nb}, dref, c.rows, cols,
                             Q8DotOrder::Avx2, 0);
            CK(cudaMemcpy(ref.data(), dref, (size_t)c.rows * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < c.rows; ++r) {
                if (bits(y[(size_t)j * ldy + r]) != bits(ref[r])) ++mism;
                if (ref[r] != 0.0f) ++nonzero;
            }
        }
        for (int r = c.rows; r < ldy; ++r)
            if (bits(y[(size_t)j * ldy + r]) != bits(canary)) ++canary_hits;
    }
    for (size_t i = (size_t)c.T * ldy; i < y.size(); ++i)
        if (bits(y[i]) != bits(canary)) ++canary_hits;
    const bool ok = mism == 0 && canary_hits == 0 && (bad_cols == c.T || nonzero > 0);
    ++g_checks;
    if (!ok) ++g_fail;
    printf("%s rows %d nb %d T %d n_act %d gather %d bad %d pad %d: mismatches %d canary hits %d nonzero %d\n",
           ok ? "PASS" : "FAIL", c.rows, c.nb, c.T, c.n_act, (int)c.gather, bad_cols, c.pad, mism, canary_hits,
           nonzero);
    CK(cudaFree(dw));
    CK(cudaFree(daq));
    CK(cudaFree(dad));
    CK(cudaFree(dtok));
    CK(cudaFree(dy));
    CK(cudaFree(dref));
}

// 24-bit mantissa, exponent 2^-8..2^8, random sign
float rand_f24() {
    const int e = (int)(next_u64() % 17) - 8;
    const float m = 1.0f + (float)(next_u64() & 0x7fffff) / 8388608.0f;
    return std::ldexp(m, e) * ((next_u64() & 1) ? -1.0f : 1.0f);
}

// ggml's order for an F32 weight (written from ggml-cpu/llamafile/sgemm.cpp tinyBLAS<16, __m512>::gemm_bloc
// + hsum(__m512) = gcc's _mm512_reduce_add_ps, and ggml-cpu/vec.cpp ggml_vec_dot_f32 with
// GGML_F32_STEP 64 / GGML_F32_EPR 16 + GGML_F32x16_REDUCE); volatile stores keep each sum rounded.
float ref_f32_dot(const float* w, const float* x, int cols, bool tinyblas) {
    const int nacc = tinyblas ? 16 : 64;
    float acc[64] = {};
    for (int c = 0; c < cols; ++c) acc[c % nacc] = std::fma(w[c], x[c], acc[c % nacc]);
    volatile float v[16];
    for (int p = 0; p < 16; ++p) {
        if (tinyblas) {
            v[p] = acc[p];
        } else {
            volatile float a = acc[p] + acc[32 + p], b = acc[16 + p] + acc[48 + p];
            v[p] = a + b;
        }
    }
    volatile float t3[8], t6[4];
    for (int p = 0; p < 8; ++p) t3[p] = v[p + 8] + v[p];
    for (int p = 0; p < 4; ++p) t6[p] = t3[p + 4] + t3[p];
    volatile float t80 = t6[0] + t6[2], t81 = t6[1] + t6[3];
    return t80 + t81;
}

void run_f32_case(int rows, int cols, int T, int n_rule, int pad) {
    const int ldy = rows + pad;
    std::vector<float> w((size_t)rows * cols), x((size_t)T * cols);
    for (auto& v : w) v = rand_f24();
    for (auto& v : x) v = rand_f24();
    float *dw = nullptr, *dx = nullptr, *dy = nullptr;
    const int Tcap = T + 2;
    CK(cudaMalloc(&dw, w.size() * 4));
    CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&dy, (size_t)Tcap * ldy * 4));
    CK(cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    float canary;
    {
        const uint32_t u = 0x7f8dead1u;
        std::memcpy(&canary, &u, 4);
    }
    std::vector<float> y((size_t)Tcap * ldy, canary);
    CK(cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
    launch_prefill_f32_gemm_ggml(dw, rows, cols, dx, T, n_rule, dy, ldy, 0);
    CK(cudaGetLastError());
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
    const bool tb = rows % 4 == 0 && n_rule >= 2;
    int mism = 0, canary_hits = 0, other_rule = 0;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < rows; ++r) {
            const float got = y[(size_t)t * ldy + r];
            const float* wr = &w[(size_t)r * cols];
            const float* xt = &x[(size_t)t * cols];
            if (bits(got) != bits(ref_f32_dot(wr, xt, cols, tb))) ++mism;
            if (bits(ref_f32_dot(wr, xt, cols, !tb)) != bits(ref_f32_dot(wr, xt, cols, tb))) ++other_rule;
        }
        for (int r = rows; r < ldy; ++r)
            if (bits(y[(size_t)t * ldy + r]) != bits(canary)) ++canary_hits;
    }
    for (size_t i = (size_t)T * ldy; i < y.size(); ++i)
        if (bits(y[i]) != bits(canary)) ++canary_hits;
    // the data must tell the two rules apart, or F1/F2 would pass vacuously
    const bool ok = mism == 0 && canary_hits == 0 && other_rule > 0;
    ++g_checks;
    if (!ok) ++g_fail;
    printf("%s f32 rows %d cols %d T %d n_rule %d pad %d (%s): mismatches %d canary hits %d other-rule differs %d\n",
           ok ? "PASS" : "FAIL", rows, cols, T, n_rule, pad, tb ? "tinyBLAS" : "vec_dot_f32", mism, canary_hits,
           other_rule);
    CK(cudaFree(dw));
    CK(cudaFree(dx));
    CK(cudaFree(dy));
}

__global__ void k_math(const float* __restrict__ x, int n, float* __restrict__ e, float* __restrict__ l,
                       float* __restrict__ sg, float* __restrict__ v, float* __restrict__ sq) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    e[i] = nt::q4x::gemv::expf_glibc(x[i]);
    l[i] = nt::q4x::gemv::log1pf_glibc(x[i]);
    sg[i] = nt::q4x::gemv::sigmoid_glibc(x[i]);
    v[i] = nt::q4x::gemv::expf_ggml_avx512(x[i]);
    sq[i] = sqrtf(fabsf(x[i]));
}

#if defined(Q4X_TEST_HOST_MATH)
// ggml-cpu/vec.h ggml_v_expf, __AVX512F__ branch (llama.cpp e6d624b9a, MIT, The ggml authors).
__attribute__((target("avx512f,avx512dq"))) __m512 ggml_v_expf_ref(__m512 x) {
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b =
        _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f), _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __mmask16 d = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
    const __m512 u = _mm512_mul_ps(b, b);
    const __m512 j = _mm512_fmadd_ps(
        _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                        _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
        u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0F)));
    const __m512 res = _mm512_scalef_ps(j, n);
    if (_mm512_kortestz(d, d)) return res;
    const __m512 zero = _mm512_setzero_ps();
    const __m512 alt = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ), _mm512_set1_ps(INFINITY), zero);
    return _mm512_mask_blend_ps(d, res, alt);
}

__attribute__((target("avx512f,avx512dq"))) void ggml_v_expf_rows(const float* x, float* y, int n) {
    for (int i = 0; i + 16 <= n; i += 16) _mm512_storeu_ps(y + i, ggml_v_expf_ref(_mm512_loadu_ps(x + i)));
}
#endif

void run_math() {
#if !defined(Q4X_TEST_HOST_MATH)
    printf("SKIP math: not an x86-64 glibc host\n");
#else
    const bool glibc_ok = std::strcmp(gnu_get_libc_version(), "2.39") == 0 && __builtin_cpu_supports("fma") &&
                          __builtin_cpu_supports("avx2");
    const bool avx512_ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq");
    std::vector<float> x;
    auto from_bits = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
    for (int i = 0; i < (1 << 21); ++i) {   // X1 / X3 / X4 domain
        const double r = (double)(next_u64() >> 11) / 9007199254740992.0;
        x.push_back((float)(-110.0 + 202.0 * r));
    }
    for (int i = 0; i < (1 << 20); ++i) {   // X2 domain: (-1, 2^40) with a log-uniform positive part
        const double r = (double)(next_u64() >> 11) / 9007199254740992.0;
        x.push_back(i & 1 ? (float)(-1.0 + r) : (float)std::ldexp(1.0, (int)(next_u64() % 70) - 29) * (float)(1.0 + r));
    }
    const uint32_t edges[] = {0x3ed413d7u, 0x3ed413d6u, 0xbe95f61fu, 0xbe95f620u, 0x31000000u, 0x30ffffffu,
                              0x24800000u, 0x247fffffu, 0x5a000000u, 0x59ffffffu, 0x3f800000u, 0xbf7fffffu,
                              0x42b17218u, 0x42b17217u, 0xc2cff1b5u, 0xc2cff1b4u, 0xc2ce8ed0u, 0xc2ce8ecfu,
                              0x42b00000u, 0x42afffffu, 0xc2b00000u, 0x00000000u, 0x80000000u, 0x7f800000u,
                              0xff800000u, 0x7fc00000u, 0x3f3504f3u, 0x3504f7u};
    for (uint32_t u : edges) x.push_back(from_bits(u));
    while (x.size() % 16) x.push_back(0.5f);
    const int n = (int)x.size();
    float *dx = nullptr, *de = nullptr, *dl = nullptr, *ds = nullptr, *dv = nullptr, *dq = nullptr;
    CK(cudaMalloc(&dx, n * 4));
    CK(cudaMalloc(&de, n * 4));
    CK(cudaMalloc(&dl, n * 4));
    CK(cudaMalloc(&ds, n * 4));
    CK(cudaMalloc(&dv, n * 4));
    CK(cudaMalloc(&dq, n * 4));
    CK(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
    k_math<<<(n + 255) / 256, 256>>>(dx, n, de, dl, ds, dv, dq);
    CK(cudaGetLastError());
    std::vector<float> e(n), l(n), sg(n), v(n), vr(n), sq(n);
    CK(cudaMemcpy(e.data(), de, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(l.data(), dl, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sg.data(), ds, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(v.data(), dv, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(sq.data(), dq, n * 4, cudaMemcpyDeviceToHost));
    {
        int mq = 0;
        for (int i = 0; i < n; ++i) {
            volatile float a = std::fabs(x[i]);
            const float h = std::sqrt(a);
            if (bits(sq[i]) != bits(h) && !(is_nan(sq[i]) && is_nan(h)) && mq++ < 3)
                printf("  sqrtf(%a): gpu %a host %a\n", (double)a, (double)sq[i], (double)h);
        }
        ++g_checks;
        if (mq) ++g_fail;
        printf("%s math X5 device sqrtf: %d mismatches over %d inputs\n", mq ? "FAIL" : "PASS", mq, n);
    }
    auto same = [](float a, float b) { return bits(a) == bits(b) || (is_nan(a) && is_nan(b)); };
    if (glibc_ok) {
        int me = 0, ml = 0, ms = 0;
        for (int i = 0; i < n; ++i) {
            volatile float xi = x[i];
            const float he = expf(xi);
            if (!same(e[i], he) && me++ < 3) printf("  expf(%a): gpu %a host %a\n", (double)x[i], (double)e[i], (double)he);
            if (xi > -1.0f || is_nan(xi)) {
                const float hl = log1pf(xi);
                if (!same(l[i], hl) && ml++ < 3) printf("  log1pf(%a): gpu %a host %a\n", (double)x[i], (double)l[i], (double)hl);
            }
            volatile float en = expf(-xi);
            volatile float den = 1.0f + en;
            const float hs = 1.0f / den;
            if (!same(sg[i], hs) && ms++ < 3) printf("  sigmoid(%a): gpu %a host %a\n", (double)x[i], (double)sg[i], (double)hs);
        }
        for (int k = 0; k < 3; ++k) {
            const int m = k == 0 ? me : k == 1 ? ml : ms;
            ++g_checks;
            if (m) ++g_fail;
            printf("%s math %s: %d mismatches over %d inputs (host glibc %s)\n", m ? "FAIL" : "PASS",
                   k == 0 ? "X1 expf_glibc" : k == 1 ? "X2 log1pf_glibc" : "X3 sigmoid_glibc", m, n,
                   gnu_get_libc_version());
        }
    } else {
        printf("SKIP math X1-X3: host libm is not glibc 2.39 with FMA (%s)\n", gnu_get_libc_version());
    }
    if (avx512_ok) {
        ggml_v_expf_rows(x.data(), vr.data(), n);
        int mv = 0;
        for (int i = 0; i < n; ++i)
            if (!same(v[i], vr[i]) && mv++ < 3) printf("  v_expf(%a): gpu %a host %a\n", (double)x[i], (double)v[i], (double)vr[i]);
        ++g_checks;
        if (mv) ++g_fail;
        printf("%s math X4 expf_ggml_avx512: %d mismatches over %d inputs\n", mv ? "FAIL" : "PASS", mv, n);
    } else {
        printf("SKIP math X4: no AVX-512F/DQ on this host\n");
    }
    CK(cudaFree(dx));
    CK(cudaFree(de));
    CK(cudaFree(dl));
    CK(cudaFree(ds));
    CK(cudaFree(dv));
    CK(cudaFree(dq));
#endif
}

} // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        printf("SKIP: no GPU\n");
        return 77;
    }
    // M2: tile edges across the four tile shapes (T <= 4, <= 8, <= 16, > 16) and K chunk remainders
    const int rows_set[] = {1, 31, 33, 129, 300};
    const int T_set[] = {1, 3, 4, 5, 8, 9, 16, 17, 31, 32, 33, 70};
    const int nb_set[] = {1, 3, 4, 5, 9};
    int k = 0;
    for (int r : rows_set)
        for (int T : T_set) {
            const int nb = nb_set[k++ % 5];
            run_case(Case{r, nb, T, T, false, 0, (k % 3) * 5});
        }
    // M3/M4: gathered columns from a larger activation set, with bad entries
    run_case(Case{65, 5, 37, 50, true, 0, 3});
    run_case(Case{65, 5, 37, 50, true, 4, 0});
    run_case(Case{7, 2, 3, 9, true, 1, 1});
    run_case(Case{200, 3, 12, 20, true, 2, 0});
    // real expert and dense shapes: gate/up (640 x 2560), down (2560 x 640), hc down (324 x 10240)
    run_case(Case{640, 80, 37, 60, true, 0, 0});
    run_case(Case{2560, 20, 11, 11, false, 0, 0});
    run_case(Case{324, 320, 70, 70, false, 0, 0});
    // F32 GEMM: F1 both rules and each condition's edge, F4 tile and K-chunk edges, F5 canaries; the
    // router (256 x 2560) and the shared-expert gate (1 x 2560) shapes
    run_f32_case(256, 2560, 37, 37, 0);
    run_f32_case(1, 2560, 21, 21, 1);
    run_f32_case(20, 128, 17, 1, 3);    // rows % 4 == 0 but n_rule 1: vec_dot_f32
    run_f32_case(18, 192, 33, 33, 2);   // rows % 4 != 0: vec_dot_f32
    run_f32_case(36, 64, 1, 2, 0);      // T 1 inside a ubatch of 2: tinyBLAS
    run_f32_case(52, 320, 16, 16, 5);
    run_math();
    printf("RESULT {\"checks\": %d, \"failed\": %d}\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

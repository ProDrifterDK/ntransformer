#pragma once

// qwen4exp GEMV device helpers K2 (Q8_0 x Q8_0 parity mode) and K3 (F32/F16).
// Owner: T1.4.
//
// Row helpers only; the kernels live in q4x_moe.cu (precise math), which is
// the only translation unit that may run the K2 parity arithmetic: under
// fast math (q4x_head.cu) the compilers may contract or reassociate it.
//
// Exactness contract of the K2 helpers. The per-block int dot is exact. The
// block term float(sumi) * (d_w * d_a) is exact up to its final rounding,
// because d_w * d_a is a product of two fp16 values (22 significant bits) and
// |sumi| <= 32 * 128 * 127 < 2^24. Only the float reduction order is a
// choice, and each helper implements one llama.cpp order exactly. Products
// and sums are written with the round-to-nearest intrinsics and, on clang
// (HIP), with contraction off, so no FMA is introduced where ggml has none.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstring>

#if defined(__clang__)
#define Q4X_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define Q4X_NO_CONTRACT
#endif

namespace nt::q4x::gemv {

// Round-to-nearest product and sum that never fuse into an FMA. On nvcc the
// __f*_rn intrinsics guarantee it. On HIP those intrinsics are plain `*` and
// `+` defined outside any pragma, so their instructions carry the contract
// flag and fuse after inlining; the pragma inside these helpers clears it.
#if defined(__clang__)
__device__ __forceinline__ float mul_rn(float a, float b) { Q4X_NO_CONTRACT return a * b; }
__device__ __forceinline__ float add_rn(float a, float b) { Q4X_NO_CONTRACT return a + b; }
#else
__device__ __forceinline__ float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a, b); }
#endif

// ggml_v_expf, the __AVX512F__ form (ggml-cpu/vec.h at e6d624b9a; one lane of moe/cpu_experts.cpp's
// expf_avx512): the polynomial ends in + 1 and _mm512_scalef_ps applies 2^n (n integral, |n| <= 192).
// The llama.cpp CPU oracle's softmax rows and SwiGLU use it on AVX-512 hosts.
__device__ __forceinline__ float expf_ggml_avx512(float x) {
    Q4X_NO_CONTRACT
    const float r = 0x1.8p23f;
    const float z = __fmaf_rn(x, 0x1.715476p+0f, r);
    const float n = add_rn(z, -r);
    const float b = __fmaf_rn(-n, 0x1.7f7d1cp-20f, __fmaf_rn(-n, 0x1.62e4p-1f, x));
    const float u = mul_rn(b, b);
    const float j = __fmaf_rn(__fmaf_rn(__fmaf_rn(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                        __fmaf_rn(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                              u, __fmaf_rn(0x1.ffffecp-1f, b, 1.0f));
    if (fabsf(n) > 192.0f) return n <= 0.0f ? 0.0f : INFINITY;
    if (n != n) return add_rn(n, j);
    return ldexpf(j, (int)n);
}

// expf of the llama.cpp CPU oracle's libm: glibc 2.39's __expf FMA variant (sysdeps/ieee754/flt-32/e_expf.c
// built with -mfma, the IFUNC choice on Zen 4/5), mirrored from the instructions of Ubuntu's libm.so.6
// (2.39-0ubuntu8.9): kd = fma(N/ln2, x, shift), r = fma(N/ln2, x, -(kd - shift)), s = 2^(k/N) from the
// 32-entry table, y = fma(fma(r, C0, C1), r * r, fma(r, C2, 1)) * s, rounded to float. The constants are
// the library's bytes. ggml's sigmoid (1 / (1 + expf(-x))), softplus and the FA rescale call it.
__device__ __forceinline__ float expf_glibc(float x) {
    Q4X_NO_CONTRACT
    constexpr uint64_t T[32] = {
        0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull,
        0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull,
        0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
        0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull,
        0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull,
        0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
        0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull,
        0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull};
    const uint32_t ux = __float_as_uint(x);
    if (((ux >> 20) & 0x7ffu) > 0x42au) {   // |x| >= 88.0 (top12), the library's slow path
        if (ux == 0xff800000u) return 0.0f;
        if (((ux >> 20) & 0x7ffu) > 0x7f7u) return x + x;
        if (x > 0x1.62e42ep6f) return INFINITY;
        if (x < -0x1.9fe368p6f) return 0.0f;                                // __math_uflowf: 2^-95 * 2^-95
        if (x < -0x1.9d1d9ep6f) return mul_rn(0x1.4p-75f, 0x1.4p-75f);      // __math_may_uflowf
    }
    const double inv_ln2n = __longlong_as_double(0x40471547652b82fell);
    const double shift = __longlong_as_double(0x4338000000000000ll);
    const double xd = (double)x;
    const double kds = __fma_rn(inv_ln2n, xd, shift);
    const uint64_t ki = (uint64_t)__double_as_longlong(kds);
    const double kd = __dsub_rn(kds, shift);
    const double r = __fma_rn(inv_ln2n, xd, -kd);
    const double s = __longlong_as_double((long long)(T[ki & 31u] + (ki << 47)));
    const double z = __fma_rn(r, __longlong_as_double(0x3ebc6af84b912394ll), __longlong_as_double(0x3f2ebfce50fac4f3ll));
    const double r2 = __dmul_rn(r, r);
    double y = __fma_rn(r, __longlong_as_double(0x3f962e42ff0c52d6ll), 1.0);
    y = __fma_rn(z, r2, y);
    return (float)__dmul_rn(y, s);
}

// log1pf of the oracle's libm: glibc 2.39's sysdeps/ieee754/flt-32/s_log1pf.c (the fdlibm float code, built
// without FMA: its instructions are mulss / addss / divss), every float step rounded on its own.
__device__ __forceinline__ float log1pf_glibc(float x) {
    Q4X_NO_CONTRACT
    const float ln2_hi = __uint_as_float(0x3f317180u), ln2_lo = __uint_as_float(0x3717f7d1u);
    const float Lp1 = __uint_as_float(0x3f2aaaabu), Lp2 = __uint_as_float(0x3ecccccdu),
                Lp3 = __uint_as_float(0x3e924925u), Lp4 = __uint_as_float(0x3e638e29u),
                Lp5 = __uint_as_float(0x3e3a3325u), Lp6 = __uint_as_float(0x3e1cd04fu),
                Lp7 = __uint_as_float(0x3e178897u);
    const int32_t hx = (int32_t)__float_as_uint(x);
    const int32_t ax = hx & 0x7fffffff;
    float f = 0.0f, c = 0.0f, u;
    int32_t k = 1, hu = 0;
    if (hx < 0x3ed413d7) {                       // x < 0.41422
        if (ax >= 0x3f800000) {                  // x <= -1
            if (x == -1.0f) return -INFINITY;
            return __int_as_float(0x7fc00000);
        }
        if (ax < 0x31000000) {                   // |x| < 2^-29
            if (ax < 0x24800000) return x;
            return add_rn(x, -mul_rn(mul_rn(x, x), 0.5f));
        }
        if (hx > 0 || hx <= (int32_t)0xbe95f61f) { k = 0; f = x; hu = 1; }   // -0.2929 < x < 0.41422
    } else if (hx >= 0x7f800000) {
        return add_rn(x, x);
    }
    if (k != 0) {
        if (hx < 0x5a000000) {
            u = add_rn(1.0f, x);
            hu = (int32_t)__float_as_uint(u);
            k = (hu >> 23) - 127;
            c = (k > 0) ? add_rn(1.0f, -add_rn(u, -x)) : add_rn(x, -add_rn(u, -1.0f));
            c = __fdiv_rn(c, u);
        } else {
            u = x;
            hu = (int32_t)__float_as_uint(u);
            k = (hu >> 23) - 127;
            c = 0.0f;
        }
        hu &= 0x007fffff;
        if (hu < 0x3504f7) {
            u = __uint_as_float((uint32_t)(hu | 0x3f800000));
        } else {
            k += 1;
            u = __uint_as_float((uint32_t)(hu | 0x3f000000));
            hu = (0x00800000 - hu) >> 2;
        }
        f = add_rn(u, -1.0f);
    }
    const float hfsq = mul_rn(mul_rn(0.5f, f), f);
    const float kf = (float)k;
    if (hu == 0) {                               // |f| < 2^-20
        if (f == 0.0f) {
            if (k == 0) return 0.0f;
            c = add_rn(c, mul_rn(kf, ln2_lo));
            return add_rn(mul_rn(kf, ln2_hi), c);
        }
        const float R = mul_rn(hfsq, add_rn(1.0f, -mul_rn(0.66666666666666666f, f)));
        if (k == 0) return add_rn(f, -R);
        return add_rn(mul_rn(kf, ln2_hi), -add_rn(add_rn(R, -add_rn(mul_rn(kf, ln2_lo), c)), -f));
    }
    const float s = __fdiv_rn(f, add_rn(2.0f, f));
    const float z = mul_rn(s, s);
    float R = add_rn(Lp6, mul_rn(z, Lp7));
    R = add_rn(Lp5, mul_rn(z, R));
    R = add_rn(Lp4, mul_rn(z, R));
    R = add_rn(Lp3, mul_rn(z, R));
    R = add_rn(Lp2, mul_rn(z, R));
    R = add_rn(Lp1, mul_rn(z, R));
    R = mul_rn(z, R);
    if (k == 0) return add_rn(f, -add_rn(hfsq, -mul_rn(s, add_rn(hfsq, R))));
    return add_rn(mul_rn(kf, ln2_hi),
                  -add_rn(add_rn(hfsq, -add_rn(mul_rn(s, add_rn(hfsq, R)), add_rn(mul_rn(kf, ln2_lo), c))), -f));
}

// ggml_vec_sigmoid_f32 / op_sigmoid on the oracle: 1 / (1 + expf(-x)), every step rounded.
__device__ __forceinline__ float sigmoid_glibc(float x) {
    Q4X_NO_CONTRACT
    return __fdiv_rn(1.0f, add_rn(1.0f, expf_glibc(-x)));
}

// fp16 scale of a Q8_0 block (2-byte aligned at best: blocks are 34 bytes).
__device__ __forceinline__ float q8_scale(const uint8_t* blk) {
    uint16_t dh;
    memcpy(&dh, blk, 2);
    return __half2float(*reinterpret_cast<const __half*>(&dh));
}

// Q8_0 row . f32 x, warp per row; same block traversal and order as
// ds41 q8_legacy. Result valid in lane 0.
__device__ __forceinline__ float q8f32_row(const uint8_t* row, const float* x, int nb, int lane) {
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t* blk = row + (size_t)b * 34u;
        const float d = q8_scale(blk);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + (size_t)b * 32u;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; i++) s += (float)qs[i] * xb[i];
        acc += d * s;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    return acc;
}

// Exact int8 dot of n bytes (weights may be unaligned, activations too).
__device__ __forceinline__ int dot_i8(const int8_t* w, const int8_t* a, int n) {
    int s = 0;
    for (int i = 0; i < n; ++i) s += (int)w[i] * (int)a[i];
    return s;
}

// K2, Generic order: ggml_vec_dot_q8_0_q8_0_generic,
//   sumf = 0; for b: sumf += sumi_b * (d_w[b] * d_a[b]).
// Lane b % 32 computes block b's term; terms are added in block order by
// every lane (shuffle broadcast), so the result is valid in all lanes. All 32
// lanes of the warp must call it with the same nb.
__device__ __forceinline__ float q8q8_row_generic(const uint8_t* row, const int8_t* aq,
                                                  const float* ad, int nb, int lane) {
    Q4X_NO_CONTRACT
    float sumf = 0.0f;
    for (int base = 0; base < nb; base += 32) {
        const int b = base + lane;
        float term = 0.0f;
        if (b < nb) {
            const uint8_t* blk = row + (size_t)b * 34u;
            const int sumi = dot_i8(reinterpret_cast<const int8_t*>(blk + 2), aq + (size_t)b * 32u, 32);
            term = mul_rn((float)sumi, mul_rn(q8_scale(blk), ad[b]));
        }
        const int cnt = nb - base < 32 ? nb - base : 32;
        for (int s = 0; s < cnt; ++s) sumf = add_rn(sumf, __shfl_sync(0xffffffffu, term, s));
    }
    return sumf;
}

// K2, Avx2 order: x86 ggml_vec_dot_q8_0_q8_0 under __AVX2__. Eight lanes
// (j = lane & 7) of an aligned 8-lane group own one row: lane j holds
// q_bj = float(sum of products of elements 4j..4j+3 of block b) and
// acc_j = fma(d_w*d_a, q_bj, acc_j) over b in order; hsum_float_8 then adds
// (a_j + a_{j+4}) for j < 4, then (r0 + r2), (r1 + r3), then the two.
// Result valid in lane j == 0 of the group. All 32 lanes must call it.
__device__ __forceinline__ float q8q8_row_avx2(const uint8_t* row, const int8_t* aq,
                                               const float* ad, int nb, int j) {
    Q4X_NO_CONTRACT
    float acc = 0.0f;
    if (row) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row + (size_t)b * 34u;
            const float dd = mul_rn(q8_scale(blk), ad[b]);
            const int s = dot_i8(reinterpret_cast<const int8_t*>(blk + 2) + 4 * j,
                                 aq + (size_t)b * 32u + 4 * j, 4);
            acc = __fmaf_rn(dd, (float)s, acc);
        }
    }
    acc = add_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = add_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = add_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    return acc;
}

// K3: f32 or f16 weights row . f32 x, warp per row. Result valid in lane 0.
template<typename T>
__device__ __forceinline__ float to_f32(T v);
template<> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template<> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

template<typename T>
__device__ __forceinline__ float dense_row(const T* row, const float* x, int cols, int lane) {
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) acc += to_f32<T>(row[c]) * x[c];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    return acc;
}

} // namespace nt::q4x::gemv

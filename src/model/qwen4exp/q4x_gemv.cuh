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

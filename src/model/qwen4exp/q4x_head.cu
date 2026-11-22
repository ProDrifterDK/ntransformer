// qwen4exp LM head GEMV and device argmax K26. Owner: T1.4.
// Built in ntransformer_lib (fast math; -fno-finite-math-only on HIP).
//
// The f32-activation head reuses the ds41 Q8_0 projection (K1). The
// Q4X_ACT_Q8 head forwards to the K2 kernels of q4x_moe.cu, which is built
// without fast math. Argmax only compares, so fast math cannot change it as
// long as infinities stay defined (-fno-finite-math-only).

#include "q4x_moe.h"
#include "../ds41/ds41_q8.cuh"

#include <cmath>
#include <stdexcept>

namespace nt::q4x {
namespace {

constexpr int kArgThreads = 256;
constexpr int kArgPerThread = 4;
constexpr int kArgChunk = kArgThreads * kArgPerThread;
constexpr int kNone = 0x7fffffff;

// Larger value first; equal values: lower index. NaN never wins.
__device__ __forceinline__ bool arg_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ void block_best(float& bv, int& bi, float* s_v, int* s_i) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, bv, o);
        const int   i = __shfl_xor_sync(0xffffffffu, bi, o);
        if (arg_better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < kArgThreads / 32; ++w)
            if (arg_better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; }
    }
}

// Pass 1: one candidate per chunk of kArgChunk values -> scratch[2 * block].
__global__ void __launch_bounds__(kArgThreads)
k_argmax_partial(const float* __restrict__ v, int n, float* __restrict__ scratch) {
    __shared__ float s_v[kArgThreads / 32];
    __shared__ int   s_i[kArgThreads / 32];
    float bv = -INFINITY;
    int bi = kNone;
    const int base = blockIdx.x * kArgChunk;
    for (int j = threadIdx.x; j < kArgChunk; j += kArgThreads) {
        const int i = base + j;
        if (i < n && arg_better(v[i], i, bv, bi)) { bv = v[i]; bi = i; }
    }
    block_best(bv, bi, s_v, s_i);
    if (threadIdx.x == 0) {
        scratch[2 * blockIdx.x] = bv;
        scratch[2 * blockIdx.x + 1] = __int_as_float(bi);
    }
}

// Pass 2: one CTA over the partial candidates.
__global__ void __launch_bounds__(kArgThreads)
k_argmax_final(const float* __restrict__ scratch, int parts, int32_t* __restrict__ out) {
    __shared__ float s_v[kArgThreads / 32];
    __shared__ int   s_i[kArgThreads / 32];
    float bv = -INFINITY;
    int bi = kNone;
    for (int p = threadIdx.x; p < parts; p += kArgThreads) {
        const float v = scratch[2 * p];
        const int i = __float_as_int(scratch[2 * p + 1]);
        if (i != kNone && arg_better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    block_best(bv, bi, s_v, s_i);
    if (threadIdx.x == 0) *out = bi == kNone ? -1 : bi;
}

int argmax_parts(int n) { return (n + kArgChunk - 1) / kArgChunk; }

} // namespace

void launch_lm_head(const uint8_t* W, const float* x, const Q8Act* act, Q8DotOrder order,
                    float* logits, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0 || cols % 32 != 0)
        throw std::invalid_argument("q4x_head: rows > 0 and cols % 32 == 0 required");
    if (act) {
        launch_q8q8_gemv(W, *act, logits, rows, cols, order, stream);
        return;
    }
    // Cooperative when cols % 64 == 0 (2560 is), otherwise the legacy kernel.
    nt::ds41::detail::launch_q8_projection(W, x, logits, rows, cols, 1, true, stream);
}

size_t argmax_scratch_floats(int n) { return n > 0 ? 2u * (size_t)argmax_parts(n) : 0u; }

void launch_argmax(const float* v, int n, float* scratch, int32_t* out_index,
                   cudaStream_t stream) {
    if (n <= 0) throw std::invalid_argument("q4x_head: argmax over an empty vector");
    const int parts = argmax_parts(n);
    k_argmax_partial<<<parts, kArgThreads, 0, stream>>>(v, n, scratch);
    k_argmax_final<<<1, kArgThreads, 0, stream>>>(scratch, parts, out_index);
}

} // namespace nt::q4x

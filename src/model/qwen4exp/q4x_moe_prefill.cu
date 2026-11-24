// qwen4exp prefill kernels for the FP16 path (DESIGN-v2 6, DESIGN-v2b 6). Owner: Q8a.
// Built in ntransformer_q4x_precise (no fast math): the SwiGLU and the ordered reduce use the
// decode kernels' round-to-nearest arithmetic (q4x_moe.cu k_silu_glu, k_weighted_sum,
// k_shared_gate_add), so the only difference from decode is the FP16 GEMM itself.

#include "q4x_prefill.h"
#include "q4x_gemv.cuh"
#include "quant/gpu/gemv.h"

#include <stdexcept>
#include <string>

namespace nt::q4x {
namespace {

constexpr int kThreads = 256;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("q4x prefill: ") + what);
}

unsigned blocks_for(size_t n) { return (unsigned)((n + kThreads - 1) / kThreads); }

__global__ void k_to_f16(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = __float2half_rn(x[i]);
}

// ggml dequantize_row_q8_0: y = q * d in f32, then one round to f16.
__global__ void k_q8_0_to_f16(const uint8_t* __restrict__ src, int64_t n, __half* __restrict__ dst) {
    Q4X_NO_CONTRACT
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* blk = src + (i / 32) * 34;
    const float d = gemv::q8_scale(blk);
    const float q = (float)(int8_t)blk[2 + (i % 32)];
    dst[i] = __float2half_rn(gemv::mul_rn(q, d));
}

__global__ void k_bf16_to_f16(const uint16_t* __restrict__ src, int64_t n, __half* __restrict__ dst) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half_rn(__uint_as_float((uint32_t)src[i] << 16));
}

__global__ void k_gather_rows(const __half* __restrict__ src, const int32_t* __restrict__ rows, int n_rows,
                              int n, int src_rows, __half* __restrict__ dst) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n_rows * n) return;
    const int r = (int)(i / n), c = (int)(i % n);
    const int s = rows[r];
    if (s < 0 || s >= src_rows) {   // index assert: never read outside the activations; poison the row
        dst[i] = __float2half_rn(__int_as_float(0x7fc00000));
        return;
    }
    dst[i] = src[(size_t)s * n + c];
}

// h = swiglu(g, u) as k_silu_glu, g = gu[r][j], u = gu[r][ff + j]; then one round to f16.
__global__ void k_swiglu_f16(const float* __restrict__ gu, int n_rows, int ff, __half* __restrict__ h) {
    Q4X_NO_CONTRACT
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n_rows * ff) return;
    const size_t r = i / ff, j = i % ff;
    const float gv = gu[r * 2 * ff + j];
    const float uv = gu[r * 2 * ff + ff + j];
    h[i] = __float2half_rn(gemv::mul_rn(gv / (1.0f + expf(-gv)), uv));
}

// Per token t: moe = sum_k w[t][k] * Y[pos[t][k]] in k order (k_weighted_sum), then
// out = moe + sh * sigmoid(gl[t]) (k_shared_gate_add).
__global__ void k_moe_combine(const float* __restrict__ w, const float* __restrict__ Y,
                              const int32_t* __restrict__ pos, const float* __restrict__ sh,
                              const float* __restrict__ gl, int T, int n_used, int hidden, float* __restrict__ out) {
    Q4X_NO_CONTRACT
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)T * hidden) return;
    const size_t t = i / hidden, c = i % hidden;
    const float* wt = w + t * n_used;
    const int32_t* pt = pos + t * n_used;
    const int n_pairs = T * n_used;
    float acc = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        const int p = pt[k];
        if (p < 0 || p >= n_pairs) {   // index assert: never read outside Y
            out[i] = __int_as_float(0x7fc00000);
            return;
        }
        const float term = gemv::mul_rn(wt[k], Y[(size_t)p * hidden + c]);
        acc = k == 0 ? term : gemv::add_rn(acc, term);
    }
    const float sig = 1.0f / (1.0f + expf(-gl[t]));
    out[i] = gemv::add_rn(acc, gemv::mul_rn(sh[i], sig));
}

} // namespace

void launch_prefill_to_f16(const float* x, __half* y, size_t n, cudaStream_t s) {
    if (n == 0) return;
    k_to_f16<<<blocks_for(n), kThreads, 0, s>>>(x, y, n);
}

bool prefill_dequant_supported(GGMLType t) {
    return t == GGMLType::Q8_0 || t == GGMLType::BF16 || quant::dequant_f16_fn(t) != nullptr;
}

void launch_prefill_dequant_f16(GGMLType t, const void* src, int64_t n, __half* dst, cudaStream_t s) {
    require(src && dst && n > 0, "dequant: null pointer or empty");
    if (t == GGMLType::Q8_0) {
        require(n % 32 == 0, "dequant: Q8_0 needs whole blocks");
        k_q8_0_to_f16<<<blocks_for((size_t)n), kThreads, 0, s>>>(static_cast<const uint8_t*>(src), n, dst);
        return;
    }
    if (t == GGMLType::BF16) {
        k_bf16_to_f16<<<blocks_for((size_t)n), kThreads, 0, s>>>(static_cast<const uint16_t*>(src), n, dst);
        return;
    }
    const quant::DequantF16Fn fn = quant::dequant_f16_fn(t);
    require(fn != nullptr, "dequant: type has no FP16 dequant");
    fn(src, n, dst, s);
}

void launch_prefill_gather_rows(const __half* src, int src_rows, const int32_t* rows, int n_rows, int n, __half* dst,
                                cudaStream_t s) {
    require(src && rows && dst && n > 0 && src_rows > 0, "gather: arguments");
    if (n_rows <= 0) return;
    k_gather_rows<<<blocks_for((size_t)n_rows * n), kThreads, 0, s>>>(src, rows, n_rows, n, src_rows, dst);
}

void launch_prefill_swiglu_f16(const float* gu, int n_rows, int ff, __half* h, cudaStream_t s) {
    require(gu && h && ff > 0, "swiglu: arguments");
    if (n_rows <= 0) return;
    k_swiglu_f16<<<blocks_for((size_t)n_rows * ff), kThreads, 0, s>>>(gu, n_rows, ff, h);
}

void launch_prefill_moe_combine(const float* w, const float* Y, const int32_t* pos, const float* sh, const float* gl,
                                int T, int n_used, int hidden, float* out, cudaStream_t s) {
    require(w && Y && pos && sh && gl && out && n_used >= 1 && n_used <= kMaxExpertUsed && hidden > 0,
            "combine: arguments");
    if (T <= 0) return;
    k_moe_combine<<<blocks_for((size_t)T * hidden), kThreads, 0, s>>>(w, Y, pos, sh, gl, T, n_used, hidden, out);
}

} // namespace nt::q4x

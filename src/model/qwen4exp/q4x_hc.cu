// qwen4exp hyper-connection kernels K9-K11. Owner: T1.2.
// Built in ntransformer_q4x_precise (no fast math).
//
// Elementwise order follows ggml-cpu so the f32 results track llama.cpp closely:
// rms_norm y = x * (1/sqrtf(mean + eps)) * w; dsv4_hc_pre sums xv * sigmoid(g) over the
// streams in order and scales once; dsv4_hc_post computes b * w + residual.

#include "q4x_hc.h"
#include "q4x_dense.h"
#include "q4x_moe.h"

#include "model/ds41/ds41_q8.cuh"

namespace nt::q4x {
namespace {

constexpr int kThreads = 256;

// Sum over a 256-thread block of 32-lane warps; every thread gets the result.
__device__ float block_sum(float v, float* sh) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();  // sh may still be read by a previous call
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float r = 0.0f;
    for (int w = 0; w < kThreads / 32; ++w) r += sh[w];
    return r;
}

__device__ __forceinline__ float sigmoidf_ref(float x) { return 1.0f / (1.0f + expf(-x)); }

// K9: grid (hc, T). One block normalizes one stream of one token.
__global__ void k_hc_rmsnorm(const float* __restrict__ X, const float* __restrict__ norm,
                             float* __restrict__ xn, int n_embd, int hc, float eps) {
    __shared__ float sh[kThreads / 32];
    const int s = blockIdx.x, t = blockIdx.y;
    const size_t base = ((size_t)t * hc + s) * n_embd;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += kThreads) ss += X[base + i] * X[base + i];
    ss = block_sum(ss, sh);
    const float scale = 1.0f / sqrtf(ss / (float)n_embd + eps);
    const float* g = norm + (size_t)s * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += kThreads) xn[base + i] = X[base + i] * scale * g[i];
}

// K10 split: li [T][lr + hc] scaled in place by 1/hc; lo = silu(li[:lr]); inject = li[lr:].
__global__ void k_hc_split(float* __restrict__ li, float* __restrict__ lo,
                           float* __restrict__ inject, int lr, int hc, int n_tokens) {
    const int stride = lr + hc;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * stride) return;
    const int t = idx / stride, r = idx % stride;
    if (r >= lr && !inject) return;  // inject rows were not computed (head mixer)
    const float v = li[idx] * (1.0f / (float)hc);
    li[idx] = v;
    if (r < lr) lo[(size_t)t * lr + r] = v / (1.0f + expf(-v));
    else if (inject) inject[(size_t)t * hc + (r - lr)] = v;
}

// K10 gated mean (dsv4_hc_pre, gated).
__global__ void k_hc_gated_mean(const float* __restrict__ xn, const float* __restrict__ gate,
                                float* __restrict__ mixed, int n_embd, int hc, int n_tokens) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * n_embd) return;
    const int t = idx / n_embd, i = idx % n_embd;
    const size_t base = (size_t)t * hc * n_embd + i;
    float sum = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const size_t k = base + (size_t)s * n_embd;
        sum += xn[k] * sigmoidf_ref(gate[k]);
    }
    mixed[idx] = (1.0f / (float)hc) * sum;
}

// K11 combine (dsv4_hc_post with comb = NULL, post = 2 * sigmoid(inject)).
__global__ void k_hc_combine(float* __restrict__ X, const float* __restrict__ b,
                             const float* __restrict__ inject, int n_embd, int hc, int n_tokens) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * hc * n_embd) return;
    const int i = (int)(idx % n_embd);
    const int s = (int)((idx / n_embd) % hc);
    const int t = (int)(idx / ((size_t)n_embd * hc));
    const float pv = 2.0f * sigmoidf_ref(inject[(size_t)t * hc + s]);
    float sum = b[(size_t)t * n_embd + i] * pv;
    sum += X[idx];
    X[idx] = sum;
}

__global__ void k_hc_init(float* __restrict__ X, const float* __restrict__ emb, int n_embd, int hc,
                          int n_tokens) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * hc * n_embd) return;
    const int i = (int)(idx % n_embd);
    const int t = (int)(idx / ((size_t)n_embd * hc));
    X[idx] = emb[(size_t)t * n_embd + i];
}

unsigned blocks_for(size_t n) { return (unsigned)((n + kThreads - 1) / kThreads); }

void q8_gemv(const uint8_t* W, GGMLType type, const float* x, float* y, int rows, int cols,
             cudaStream_t stream, const ActQ8Ctx* act) {
    if (type != GGMLType::Q8_0) {
        launch_dense_gemv(DenseW{W, type}, x, y, rows, cols, act, stream);
        return;
    }
    if (act && act->mode.enabled) {
        launch_q8_gemv_act(W, x, y, rows, cols, *act, stream);
        return;
    }
    ds41::detail::launch_q8_projection(W, x, y, rows, cols, 1, true, stream);
}

} // namespace

size_t hc_mix_scratch_floats(const HcDims& d, int n_tokens) {
    const size_t hd = (size_t)d.hc * d.n_embd;
    return (size_t)n_tokens * (2 * hd + (size_t)(d.low_rank + d.hc) + d.low_rank);
}

HcMixScratch hc_mix_scratch_from(float* base, const HcDims& d, int n_tokens) {
    const size_t hd = (size_t)d.hc * d.n_embd;
    HcMixScratch s;
    s.xn = base;
    s.gate = s.xn + (size_t)n_tokens * hd;
    s.li = s.gate + (size_t)n_tokens * hd;
    s.lo = s.li + (size_t)n_tokens * (d.low_rank + d.hc);
    return s;
}

void launch_hc_rmsnorm(const float* X, const float* norm, float* xn, int n_embd, int hc,
                       int n_tokens, float eps, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    k_hc_rmsnorm<<<dim3(hc, n_tokens), kThreads, 0, stream>>>(X, norm, xn, n_embd, hc, eps);
}

void launch_hc_split(float* li, float* lo, float* inject, int low_rank, int hc, int n_tokens,
                     cudaStream_t stream) {
    if (n_tokens <= 0) return;
    k_hc_split<<<blocks_for((size_t)n_tokens * (low_rank + hc)), kThreads, 0, stream>>>(
        li, lo, inject, low_rank, hc, n_tokens);
}

void launch_hc_gated_mean(const float* xn, const float* gate, float* mixed, int n_embd, int hc,
                          int n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    k_hc_gated_mean<<<blocks_for((size_t)n_tokens * n_embd), kThreads, 0, stream>>>(
        xn, gate, mixed, n_embd, hc, n_tokens);
}

void launch_hc_combine(float* X, const float* block_out, const float* inject, int n_embd, int hc,
                       int n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    k_hc_combine<<<blocks_for((size_t)n_tokens * hc * n_embd), kThreads, 0, stream>>>(
        X, block_out, inject, n_embd, hc, n_tokens);
}

void launch_hc_init(float* X, const float* emb, int n_embd, int hc, int n_tokens,
                    cudaStream_t stream) {
    if (n_tokens <= 0) return;
    k_hc_init<<<blocks_for((size_t)n_tokens * hc * n_embd), kThreads, 0, stream>>>(
        X, emb, n_embd, hc, n_tokens);
}

bool launch_hc_mix(const float* X, const HcMixWeights& w, const HcDims& d, int n_tokens,
                   const HcMixScratch& scratch, float* mixed, float* inject_out,
                   cudaStream_t stream, const ActQ8Ctx* act) {
    const int hd = d.hc * d.n_embd, lr = d.low_rank, hc = d.hc;
    // Exactly one of the down layouts; an inject output needs inject rows.
    if (!w.norm || !w.up || (w.down == nullptr) == (w.down_inject == nullptr)) return false;
    if (inject_out && !w.down_inject && !w.inject) return false;
    if (w.type != GGMLType::Q8_0 && (!dense_gemv_supported(w.type) || (w.type != GGMLType::BF16 && !act)))
        return false;
    if (n_tokens <= 0 || hc <= 0 || hd % 32 != 0 || lr <= 0 || lr % 32 != 0) return false;
    if (!X || !mixed || !scratch.xn || !scratch.li || !scratch.lo || !scratch.gate) return false;

    launch_hc_rmsnorm(X, w.norm, scratch.xn, d.n_embd, hc, n_tokens, d.eps, stream);
    const int li_stride = lr + hc;
    for (int t = 0; t < n_tokens; ++t) {
        const float* xn = scratch.xn + (size_t)t * hd;
        float* li = scratch.li + (size_t)t * li_stride;
        if (w.down_inject) {
            q8_gemv(w.down_inject, w.type, xn, li, inject_out ? lr + hc : lr, hd, stream, act);
        } else {
            q8_gemv(w.down, w.type, xn, li, lr, hd, stream, act);
            if (inject_out) q8_gemv(w.inject, w.type, xn, li + lr, hc, hd, stream, act);
        }
    }
    launch_hc_split(scratch.li, scratch.lo, inject_out, lr, hc, n_tokens, stream);
    for (int t = 0; t < n_tokens; ++t)
        q8_gemv(w.up, w.type, scratch.lo + (size_t)t * lr, scratch.gate + (size_t)t * hd, hd, lr, stream, act);
    launch_hc_gated_mean(scratch.xn, scratch.gate, mixed, d.n_embd, hc, n_tokens, stream);
    return true;
}

} // namespace nt::q4x

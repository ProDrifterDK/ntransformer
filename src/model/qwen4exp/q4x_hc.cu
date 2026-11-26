// qwen4exp hyper-connection kernels K9-K11. Owner: T1.2.
// Built in ntransformer_q4x_precise (no fast math).
//
// Elementwise order follows ggml-cpu so the f32 results track llama.cpp closely:
// rms_norm y = x * (1/sqrtf(mean + eps)) * w; dsv4_hc_pre sums xv * sigmoid(g) over the
// streams in order and scales once; dsv4_hc_post computes b * w + residual.

#include "q4x_hc.h"
#include "q4x_dense.h"
#include "q4x_moe.h"

#include "q4x_gemv.cuh"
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

// k_shared_gate_add's gate (q4x_moe.cu), under the same contraction setting.
__device__ __forceinline__ float shared_gate_sigmoid(const float* gate_logit) {
    Q4X_NO_CONTRACT
    return 1.0f / (1.0f + expf(-gate_logit[0]));   // ggml_vec_sigmoid_f32
}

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

// The block output of HcCombineIn at i: b, plus k_shared_gate_add's term with its rounding helpers.
__device__ __forceinline__ float combine_block_out(const HcCombineIn& in, float sig, int i) {
    float v = in.b[i];
    if (in.sh) v = gemv::add_rn(v, gemv::mul_rn(in.sh[i], sig));
    return v;
}

// K11 then K9 for one token, grid (hc): block s first writes X[s][i] with k_hc_combine's expression
// on the block output, then normalizes its stream exactly as k_hc_rmsnorm: the same per-thread sums
// over i = tid + k * 256.
// Up to kRmsPer values per thread are held in registers: every load is issued before the first
// sum (the loop form waited on each load behind the previous store: 8.7 us on 4 CTAs). The same
// expressions in the same order as the loop form, which longer rows still take.
constexpr int kRmsPer = 16;

__global__ void k_hc_combine_rmsnorm(float* __restrict__ X, HcCombineIn in, const float* __restrict__ norm,
                                     float* __restrict__ xn, int n_embd, float eps) {
    __shared__ float shr[kThreads / 32];
    const int s = blockIdx.x;
    const size_t base = (size_t)s * n_embd;
    const float pv = 2.0f * sigmoidf_ref(in.inject[s]);
    float sig = 0.0f;
    if (in.sh) sig = shared_gate_sigmoid(in.sh_gate);
    const float* g = norm + base;
    float ss = 0.0f;
    if (n_embd <= kRmsPer * kThreads) {
        float xv[kRmsPer], bv[kRmsPer], hv[kRmsPer], gv[kRmsPer];
#pragma unroll
        for (int k = 0; k < kRmsPer; ++k) {
            const int i = threadIdx.x + k * kThreads;
            if (i < n_embd) {
                xv[k] = X[base + i];
                bv[k] = in.b[i];
                hv[k] = in.sh ? in.sh[i] : 0.0f;
                gv[k] = g[i];
            }
        }
#pragma unroll
        for (int k = 0; k < kRmsPer; ++k) {
            const int i = threadIdx.x + k * kThreads;
            if (i < n_embd) {
                float bi = bv[k];   // combine_block_out
                if (in.sh) bi = gemv::add_rn(bi, gemv::mul_rn(hv[k], sig));
                float sum = bi * pv;
                sum += xv[k];
                xv[k] = sum;
                X[base + i] = sum;
                ss += xv[k] * xv[k];
            }
        }
        ss = block_sum(ss, shr);
        const float scale = 1.0f / sqrtf(ss / (float)n_embd + eps);
#pragma unroll
        for (int k = 0; k < kRmsPer; ++k) {
            const int i = threadIdx.x + k * kThreads;
            if (i < n_embd) xn[base + i] = xv[k] * scale * gv[k];
        }
        return;
    }
    for (int i = threadIdx.x; i < n_embd; i += kThreads) {
        const float bi = combine_block_out(in, sig, i);
        float sum = bi * pv;
        sum += X[base + i];
        X[base + i] = sum;
        ss += X[base + i] * X[base + i];
    }
    ss = block_sum(ss, shr);
    const float scale = 1.0f / sqrtf(ss / (float)n_embd + eps);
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

// One token's BF16 up GEMV with K10's split before it and its gated mean after it, as one launch
// (two fewer per mixer: every launch boundary costs the decode step ~3-4 us). CTA i computes the hc
// rows s * n_embd + i (warp s), so it holds gate[s][i] for every stream. Each value keeps its
// separate kernel's expression and order:
//   lo[r] = k_hc_split's v / (1 + expf(-v)), v = li[r] * (1 / hc)   (each CTA, from li)
//   gate  = k_bf16_gemv_staged's row chain: lane l fmas c = l, l + 32, ... < lr, then the xor butterfly
//   mixed = k_hc_gated_mean's sum over s in order, times 1 / hc
// CTA 0 writes the inject outputs (k_hc_split's li[lr + s] * (1 / hc)); li itself stays unscaled
// (nothing reads it after the split). Needs hc <= 8 warps, lr <= kHcUpMaxLr, lr % 8 == 0, W 16-byte
// aligned (hc_up_fused_ok).
constexpr int kHcUpMaxLr = 512;

__global__ void __launch_bounds__(kThreads) k_hc_up_fused(const uint16_t* __restrict__ W, const float* __restrict__ li,
                                                          const float* __restrict__ xn, float* __restrict__ gate,
                                                          float* __restrict__ mixed, float* __restrict__ inject,
                                                          int n_embd, int hc, int lr) {
    __shared__ __align__(16) uint16_t sw[(kThreads / 32) * kHcUpMaxLr];
    __shared__ float sx[kHcUpMaxLr];
    __shared__ float sg[kThreads / 32];
    const int i = blockIdx.x, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    if (i >= n_embd || hc > kThreads / 32 || lr > kHcUpMaxLr) return;   // whole CTA; the launcher checks these
    const float inv = 1.0f / (float)hc;
    for (int r = t; r < lr; r += kThreads) {
        const float v = li[r] * inv;
        sx[r] = v / (1.0f + expf(-v));
    }
    const int pieces = lr / 8;   // 16-byte pieces per row
    for (int idx = t; idx < hc * pieces; idx += kThreads) {
        const int s = idx / pieces, j = idx % pieces;
        *reinterpret_cast<uint4*>(&sw[s * kHcUpMaxLr + j * 8]) =
            *reinterpret_cast<const uint4*>(W + ((size_t)s * n_embd + i) * lr + j * 8);
    }
    if (i == 0 && inject && t < hc) inject[t] = li[lr + t] * inv;
    __syncthreads();
    if (warp < hc) {
        const uint16_t* w = sw + warp * kHcUpMaxLr;
        float acc = 0.0f;
        for (int c = lane; c < lr; c += 32) acc = __fmaf_rn(__uint_as_float((uint32_t)w[c] << 16), sx[c], acc);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) {
            gate[(size_t)warp * n_embd + i] = acc;
            sg[warp] = acc;
        }
    }
    __syncthreads();
    if (t == 0) {
        float sum = 0.0f;
        for (int s = 0; s < hc; ++s) sum += xn[(size_t)s * n_embd + i] * sigmoidf_ref(sg[s]);
        mixed[i] = (1.0f / (float)hc) * sum;
    }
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

static bool hc_mix_ok(const float* X, const HcMixWeights& w, const HcDims& d, int n_tokens, const HcMixScratch& scratch,
               const float* mixed, const float* inject_out, const ActQ8Ctx* act) {
    const int hd = d.hc * d.n_embd, lr = d.low_rank, hc = d.hc;
    // Exactly one of the down layouts; an inject output needs inject rows.
    if (!w.norm || !w.up || (w.down == nullptr) == (w.down_inject == nullptr)) return false;
    if (inject_out && !w.down_inject && !w.inject) return false;
    if (w.type != GGMLType::Q8_0 && (!dense_gemv_supported(w.type) || (w.type != GGMLType::BF16 && !act)))
        return false;
    if (w.inject_bf16 && (w.type != GGMLType::Q8_0 || w.down_inject)) return false;
    if (n_tokens <= 0 || hc <= 0 || hd % 32 != 0 || lr <= 0 || lr % 32 != 0) return false;
    return X && mixed && scratch.xn && scratch.li && scratch.lo && scratch.gate;
}

// hc_mix after K9 (xn in scratch).
static void hc_mix_from_xn(const HcMixWeights& w, const HcDims& d, int n_tokens, const HcMixScratch& scratch, float* mixed,
                    float* inject_out, cudaStream_t stream, const ActQ8Ctx* act);

bool launch_hc_mix(const float* X, const HcMixWeights& w, const HcDims& d, int n_tokens,
                   const HcMixScratch& scratch, float* mixed, float* inject_out,
                   cudaStream_t stream, const ActQ8Ctx* act) {
    if (!hc_mix_ok(X, w, d, n_tokens, scratch, mixed, inject_out, act)) return false;
    launch_hc_rmsnorm(X, w.norm, scratch.xn, d.n_embd, d.hc, n_tokens, d.eps, stream);
    hc_mix_from_xn(w, d, n_tokens, scratch, mixed, inject_out, stream, act);
    return true;
}

bool launch_hc_combine_mix(float* X, const HcCombineIn& in, const HcMixWeights& w, const HcDims& d,
                           const HcMixScratch& scratch, float* mixed, float* inject_out, cudaStream_t stream,
                           const ActQ8Ctx* act) {
    if (!hc_mix_ok(X, w, d, 1, scratch, mixed, inject_out, act) || !in.b || !in.inject || (in.sh && !in.sh_gate))
        return false;
    k_hc_combine_rmsnorm<<<d.hc, kThreads, 0, stream>>>(X, in, w.norm, scratch.xn, d.n_embd, d.eps);
    hc_mix_from_xn(w, d, 1, scratch, mixed, inject_out, stream, act);
    return true;
}

static void hc_mix_from_xn(const HcMixWeights& w, const HcDims& d, int n_tokens, const HcMixScratch& scratch, float* mixed,
                    float* inject_out, cudaStream_t stream, const ActQ8Ctx* act) {
    const int hd = d.hc * d.n_embd, lr = d.low_rank, hc = d.hc;
    const int li_stride = lr + hc;
    for (int t = 0; t < n_tokens; ++t) {
        const float* xn = scratch.xn + (size_t)t * hd;
        float* li = scratch.li + (size_t)t * li_stride;
        if (w.down_inject) {
            q8_gemv(w.down_inject, w.type, xn, li, inject_out ? lr + hc : lr, hd, stream, act);
        } else if (inject_out && w.type != GGMLType::Q8_0) {
            // down and inject read the same xn: one prepare, and a BF16 pair as one launch
            launch_dense_gemv2(DenseW{w.down, w.type}, li, lr, DenseW{w.inject, w.type}, li + lr, hc, xn, hd, act,
                               stream);
        } else {
            q8_gemv(w.down, w.type, xn, li, lr, hd, stream, act);
            if (inject_out)
                q8_gemv(w.inject, w.inject_bf16 ? GGMLType::BF16 : w.type, xn, li + lr, hc, hd, stream, act);
        }
    }
    // One token, BF16 up in default arithmetic (parity mode rounds lo to BF16 first): k_hc_up_fused
    // for the split, the up GEMV and the gated mean.
    if (n_tokens == 1 && w.type == GGMLType::BF16 && !(act && act->mode.enabled) && hc <= kThreads / 32 &&
        lr <= kHcUpMaxLr && lr % 8 == 0 && (reinterpret_cast<uintptr_t>(w.up) & 15) == 0) {
        k_hc_up_fused<<<d.n_embd, kThreads, 0, stream>>>(reinterpret_cast<const uint16_t*>(w.up), scratch.li,
                                                          scratch.xn, scratch.gate, mixed, inject_out, d.n_embd, hc,
                                                          lr);
        return;
    }
    launch_hc_split(scratch.li, scratch.lo, inject_out, lr, hc, n_tokens, stream);
    for (int t = 0; t < n_tokens; ++t)
        q8_gemv(w.up, w.type, scratch.lo + (size_t)t * lr, scratch.gate + (size_t)t * hd, hd, lr, stream, act);
    launch_hc_gated_mean(scratch.xn, scratch.gate, mixed, d.n_embd, hc, n_tokens, stream);
}

} // namespace nt::q4x

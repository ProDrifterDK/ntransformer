// qwen4exp PLE block kernel K24. Owner: T1.2.
// Built in ntransformer_q4x_precise (no fast math).
//
// Mirrors llama.cpp build_inp_ple + build_ple (qwen4exp.cpp:1398-1509). Elementwise order
// follows ggml-cpu: rms_norm y = x * (1/sqrtf(mean + eps)) * w, the score is scaled by
// 1/sqrtf(n_embd) after the sum, the gate is sigmoid(sgn(s) * sqrtf(clamp(|s|, 1e-6, inf))),
// the conv sums the taps k = 0..K-1 in order, and the output is X + (G + silu(conv)).

#include "q4x_ple.h"
#include "q4x_dense.h"
#include "q4x_moe.h"

#include "model/ds41/ds41_q8.cuh"

#include <cuda_fp16.h>

namespace nt::q4x {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxHist = 32;   // (kernel - 1) * dilation; the file has 9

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

// emb[t][h*head_dim + j] = q * d * scale; rows_q8 is [T][n_heads][row_bytes].
__global__ void k_ple_dequant(const uint8_t* __restrict__ rows_q8, float* __restrict__ emb,
                              int n_heads, int head_dim, int row_bytes, int n_tokens, float scale) {
    const int ed = n_heads * head_dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * ed) return;
    const int t = (int)(idx / ed), e = (int)(idx % ed);
    const int h = e / head_dim, j = e % head_dim;
    const uint8_t* blk = rows_q8 + ((size_t)t * n_heads + h) * row_bytes + (size_t)(j / 32) * 34;
    const uint16_t dh = (uint16_t)(blk[0] | (blk[1] << 8));
    const float d = __half2float(*reinterpret_cast<const __half*>(&dh));
    const float q = (float)(int8_t)blk[2 + (j % 32)];
    emb[idx] = q * d * scale;
}

// grid (hc, T): score, gate, gated value and its conv norm for one stream of one token.
__global__ void k_ple_gate_norm(const float* __restrict__ X, const float* __restrict__ key,
                                const float* __restrict__ value, const float* __restrict__ nk,
                                const float* __restrict__ nq, const float* __restrict__ nc,
                                float* __restrict__ gate, float* __restrict__ gated,
                                float* __restrict__ normed, int n_embd, int hc, float eps) {
    __shared__ float sh[kThreads / 32];
    const int s = blockIdx.x, t = blockIdx.y;
    const size_t base = ((size_t)t * hc + s) * n_embd;
    const float* k = key + base;
    const float* x = X + base;
    const float* v = value + (size_t)t * n_embd;
    const size_t wo = (size_t)s * n_embd;

    float ssk = 0.0f, ssx = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += kThreads) {
        ssk += k[i] * k[i];
        ssx += x[i] * x[i];
    }
    ssk = block_sum(ssk, sh);
    ssx = block_sum(ssx, sh);
    const float sk = 1.0f / sqrtf(ssk / (float)n_embd + eps);
    const float sx = 1.0f / sqrtf(ssx / (float)n_embd + eps);

    float dot = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += kThreads)
        dot += (k[i] * sk * nk[wo + i]) * (x[i] * sx * nq[wo + i]);
    dot = block_sum(dot, sh);
    const float sc = dot * (1.0f / sqrtf((float)n_embd));
    const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
    const float g = 1.0f / (1.0f + expf(-(sgn * mag)));
    if (threadIdx.x == 0) gate[(size_t)t * hc + s] = g;

    float ssg = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += kThreads) {
        const float gv = v[i] * g;
        gated[base + i] = gv;
        ssg += gv * gv;
    }
    ssg = block_sum(ssg, sh);
    const float sg = 1.0f / sqrtf(ssg / (float)n_embd + eps);
    for (int i = threadIdx.x; i < n_embd; i += kThreads)
        normed[base + i] = v[i] * g * sg * nc[wo + i];
}

// One thread per (t, c): dilated causal depthwise conv over [state | normed], silu, residual add.
__global__ void k_ple_conv_add(float* __restrict__ X, const float* __restrict__ gated,
                               const float* __restrict__ normed, const float* __restrict__ w,
                               const float* __restrict__ state, float* __restrict__ conv_out,
                               int hc_dim, int kernel, int dilation, int n_tokens) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_tokens * hc_dim) return;
    const int t = (int)(idx / hc_dim), c = (int)(idx % hc_dim);
    const int hist = (kernel - 1) * dilation;
    float acc = 0.0f;
    for (int k = 0; k < kernel; ++k) {
        const int p = t - (kernel - 1 - k) * dilation;   // >= -hist
        const float xv = p >= 0 ? normed[(size_t)p * hc_dim + c] : state[(size_t)(hist + p) * hc_dim + c];
        acc += xv * w[(size_t)c * kernel + k];
    }
    const float y = acc / (1.0f + expf(-acc));
    if (conv_out) conv_out[idx] = y;
    X[idx] = X[idx] + (gated[idx] + y);
}

// One thread per channel: the new history is the last hist entries of [state | normed].
__global__ void k_ple_state_update(float* __restrict__ state, const float* __restrict__ normed,
                                   int hc_dim, int hist, int n_tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float v[kMaxHist];
    for (int j = 0; j < hist; ++j) {
        const int p = n_tokens + j;   // index into the padded sequence of hist + n_tokens
        v[j] = p < hist ? state[(size_t)p * hc_dim + c] : normed[(size_t)(p - hist) * hc_dim + c];
    }
    for (int j = 0; j < hist; ++j) state[(size_t)j * hc_dim + c] = v[j];
}

unsigned blocks_for(size_t n) { return (unsigned)((n + kThreads - 1) / kThreads); }

} // namespace

size_t ple_scratch_floats(const PleDims& d, int n_tokens) {
    const size_t T = (size_t)n_tokens, hd = (size_t)d.hc_dim();
    return T * ((size_t)d.emb_dim() + hd + (size_t)d.n_embd + (size_t)d.hc + 4 * hd);
}

PleScratch ple_scratch_from(float* base, const PleDims& d, int n_tokens) {
    const size_t T = (size_t)n_tokens, hd = (size_t)d.hc_dim();
    PleScratch s;
    s.emb = base;
    s.key = s.emb + T * d.emb_dim();
    s.value = s.key + T * hd;
    s.gate = s.value + T * d.n_embd;
    s.gated = s.gate + T * d.hc;
    s.normed = s.gated + T * hd;
    s.conv = s.normed + T * hd;
    return s;
}

size_t ple_conv_state_floats(const PleDims& d) { return (size_t)d.hist() * d.hc_dim(); }

void launch_ple_dequant_rows(const uint8_t* rows_q8, float* emb, const PleDims& d, int n_tokens,
                             float emb_scale, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    if (d.row_type != GGMLType::Q8_0) {
        // Rows are whole blocks, so the gathered rows are one contiguous run of blocks.
        launch_dequant_rows_f32(d.row_type, rows_q8, (int64_t)n_tokens * d.emb_dim(), emb_scale, emb, stream);
        return;
    }
    k_ple_dequant<<<blocks_for((size_t)n_tokens * d.emb_dim()), kThreads, 0, stream>>>(
        rows_q8, emb, d.n_heads, d.head_dim, (int)d.row_bytes(), n_tokens, emb_scale);
}

void launch_ple_gate_norm(const float* X, const float* key, const float* value,
                          const PleWeights& w, const PleDims& d, int n_tokens,
                          float* gate, float* gated, float* normed, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    k_ple_gate_norm<<<dim3(d.hc, n_tokens), kThreads, 0, stream>>>(
        X, key, value, w.norm_key, w.norm_query, w.norm_conv, gate, gated, normed, d.n_embd,
        d.hc, d.eps);
}

void launch_ple_conv_add(float* X, const float* gated, const float* normed, const float* conv1d,
                         float* conv_state, const PleDims& d, int n_tokens, float* conv_out,
                         cudaStream_t stream) {
    if (n_tokens <= 0) return;
    const int hd = d.hc_dim();
    k_ple_conv_add<<<blocks_for((size_t)n_tokens * hd), kThreads, 0, stream>>>(
        X, gated, normed, conv1d, conv_state, conv_out, hd, d.kernel, d.dilation, n_tokens);
    // Stream order puts the history update after every read of the old history.
    k_ple_state_update<<<blocks_for((size_t)hd), kThreads, 0, stream>>>(
        conv_state, normed, hd, d.hist(), n_tokens);
}

bool launch_ple_block(float* X, const uint8_t* rows_q8, const PleWeights& w, const PleDims& d,
                      int n_tokens, float* conv_state, const PleScratch& scratch,
                      cudaStream_t stream, const ActQ8Ctx* act) {
    if (n_tokens <= 0 || d.n_embd <= 0 || d.hc <= 0 || d.n_heads <= 0) return false;
    if (d.head_dim <= 0 || d.head_dim % 32 != 0 || d.kernel < 1 || d.dilation < 1) return false;
    if (d.hist() > kMaxHist) return false;
    if (d.row_type != GGMLType::Q8_0 && d.row_type != GGMLType::IQ4_NL) return false;
    if (w.type != GGMLType::Q8_0 && (!dense_gemv_supported(w.type) || (w.type != GGMLType::BF16 && !act)))
        return false;
    if (!X || !rows_q8 || !conv_state || !w.key || !w.value || !w.norm_key || !w.norm_query ||
        !w.norm_conv || !w.conv1d)
        return false;
    if (!scratch.emb || !scratch.key || !scratch.value || !scratch.gate || !scratch.gated ||
        !scratch.normed)
        return false;

    const int ed = d.emb_dim(), hd = d.hc_dim();
    launch_ple_dequant_rows(rows_q8, scratch.emb, d, n_tokens, w.emb_scale, stream);
    for (int t = 0; t < n_tokens; ++t) {
        const float* e = scratch.emb + (size_t)t * ed;
        if (w.type != GGMLType::Q8_0) {
            launch_dense_gemv(DenseW{w.key, w.type}, e, scratch.key + (size_t)t * hd, hd, ed, act, stream);
            launch_dense_gemv(DenseW{w.value, w.type}, e, scratch.value + (size_t)t * d.n_embd, d.n_embd, ed, act,
                              stream);
            continue;
        }
        if (act && act->mode.enabled) {
            // ggml quantizes the shared src1 once per matmul; both quantize the same row
            launch_q8_gemv_act(w.key, e, scratch.key + (size_t)t * hd, hd, ed, *act, stream);
            launch_q8_gemv_act(w.value, e, scratch.value + (size_t)t * d.n_embd, d.n_embd, ed, *act,
                               stream);
            continue;
        }
        ds41::detail::launch_q8_projection(w.key, e, scratch.key + (size_t)t * hd, hd, ed, 1, true,
                                           stream);
        ds41::detail::launch_q8_projection(w.value, e, scratch.value + (size_t)t * d.n_embd,
                                           d.n_embd, ed, 1, true, stream);
    }
    launch_ple_gate_norm(X, scratch.key, scratch.value, w, d, n_tokens, scratch.gate,
                         scratch.gated, scratch.normed, stream);
    launch_ple_conv_add(X, scratch.gated, scratch.normed, w.conv1d, conv_state, d, n_tokens,
                        scratch.conv, stream);
    return true;
}

} // namespace nt::q4x

#pragma once

// qwen4exp hyper-connection kernels K9-K11 (DESIGN section 4). Owner: T1.2.
// Reference: llama.cpp src/models/qwen4exp.cpp build_hc_mix / build_hc_combine and
// ggml-cpu ops.cpp dsv4_hc_pre (gated) / dsv4_hc_post (comb = NULL), pinned e6d624b9a.
//
// Layout: the residual X is [T][hc][n_embd] f32, stream-major per token (ggml [n_embd, hc, T]).
// Every Q8_0 matrix is in ggml layout: rows = ne[1], cols = ne[0], 34 B per 32 columns.

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "core/types.h"

namespace nt::q4x {

// Weights of one hyper-connection mixer (hc_attn_*, hc_ffn_* or the output head mixer).
// The file stores either a merged down|inject matrix or the two separately: set exactly one
// of down_inject or down. inject may be null only when no inject output is wanted (head).
// The matrices share one type: Q8_0 (the Unsloth file) or any type of q4x_dense.h (BF16 in
// the ISTA file).
struct HcMixWeights {
    const float*   norm        = nullptr;  // F32 [hc * n_embd], gamma already folded to (1 + w)
    const uint8_t* down        = nullptr;  // rows = low_rank, cols = hc * n_embd
    const uint8_t* inject      = nullptr;  // rows = hc,       cols = hc * n_embd
    const uint8_t* down_inject = nullptr;  // rows = low_rank + hc (down rows first)
    const uint8_t* up          = nullptr;  // rows = hc * n_embd, cols = low_rank
    GGMLType       type        = GGMLType::Q8_0;
    // Q4X_HC_Q8: down/up quantized to Q8_0 at load (type Q8_0), the separate inject rows kept BF16.
    bool           inject_bf16 = false;
    // The separate inject rows in a type of their own (srv: F32 in Unsloth's UD-Q4_K_XL; Q8_0 down/up).
    bool           inject_own  = false;
    GGMLType       inject_type = GGMLType::F32;
    GGMLType inj_type() const { return inject_bf16 ? GGMLType::BF16 : inject_own ? inject_type : type; }
};

struct HcDims {
    int n_embd   = 0;   // cfg.hidden
    int hc       = 0;   // cfg.hc_mult
    int low_rank = 0;   // cfg.hc_low_rank
    float eps    = 1e-6f;
};

// Device scratch of hc_mix for T tokens. All buffers are f32 device memory.
struct HcMixScratch {
    float* xn   = nullptr;  // [T][hc * n_embd]    (dump name hc_norm)
    float* li   = nullptr;  // [T][low_rank + hc]  down|inject projection, scaled by 1/hc
    float* lo   = nullptr;  // [T][low_rank]       silu(li[:low_rank])
    float* gate = nullptr;  // [T][hc * n_embd]    (dump name hc_gate)
};

size_t hc_mix_scratch_floats(const HcDims& d, int n_tokens);
// Carves an HcMixScratch out of one buffer of hc_mix_scratch_floats() floats.
HcMixScratch hc_mix_scratch_from(float* base, const HcDims& d, int n_tokens);

struct ActQ8Ctx;  // q4x_moe.h

// K9 + Q8_0 GEMVs + K10: mixed [T][n_embd] and, when inject_out is non-null, inject [T][hc].
//   xn = rms_s(X[s]) * norm[s];  li = (W_di . xn) / hc;  lo = silu(li[:lr]);  inj = li[lr:]
//   gate = W_up . lo;  mixed[i] = (1/hc) * sum_s xn[s][i] * sigmoid(gate[s][i])
// act (optional): Q4X_ACT_Q8 for the down/inject/up GEMVs; its scratch must hold hc * n_embd.
// Returns false and launches nothing when the weights or dims are inconsistent.
bool launch_hc_mix(const float* X, const HcMixWeights& w, const HcDims& d, int n_tokens,
                   const HcMixScratch& scratch, float* mixed, float* inject_out,
                   cudaStream_t stream, const ActQ8Ctx* act = nullptr);

// The block output a combine adds (one token), and the inject weights it uses:
//   out[i] = b[i], plus sh[i] * sigmoid(sh_gate[0]) when sh is set (launch_shared_gate_add's
//   expression: the MoE section's output from the ordered sum b and the shared expert sh).
// out[i] has the separate launches' bits and is not stored. (Folding the K6 sum in as well was
// slower: 4 CTAs re-read the 10 expert rows that K6 spreads over 10.)
struct HcCombineIn {
    const float* b = nullptr;
    const float* sh = nullptr;
    const float* sh_gate = nullptr;
    const float* inject = nullptr;   // [hc]
};

// One token: K11 combine of the block output into X, then launch_hc_mix on the new X, with the
// combine (and the block output's own small launches) folded into K9: the same bits as
// launch_hc_combine + launch_hc_mix, fewer launches.
bool launch_hc_combine_mix(float* X, const HcCombineIn& in, const HcMixWeights& w, const HcDims& d,
                           const HcMixScratch& scratch, float* mixed, float* inject_out, cudaStream_t stream,
                           const ActQ8Ctx* act = nullptr);

// K9: xn[t][s*n + i] = rms(X[t][s][:])[i] * norm[s*n + i].
void launch_hc_rmsnorm(const float* X, const float* norm, float* xn, int n_embd, int hc,
                       int n_tokens, float eps, cudaStream_t stream);

// K10 split (after the projections), li in place: li *= 1/hc; lo = silu(li[:lr]);
// inject[t][s] = li[t][lr + s] when inject is non-null.
void launch_hc_split(float* li, float* lo, float* inject, int low_rank, int hc, int n_tokens,
                     cudaStream_t stream);

// K10 gated mean: mixed[t][i] = (1/hc) * sum_s xn[t][s][i] * sigmoid(gate[t][s][i]).
void launch_hc_gated_mean(const float* xn, const float* gate, float* mixed, int n_embd, int hc,
                          int n_tokens, cudaStream_t stream);

// K11 combine, in place: X[t][s][i] = block_out[t][i] * 2*sigmoid(inject[t][s]) + X[t][s][i].
void launch_hc_combine(float* X, const float* block_out, const float* inject, int n_embd, int hc,
                       int n_tokens, cudaStream_t stream);

// HC init: X[t][s][:] = emb[t][:] for every stream s.
void launch_hc_init(float* X, const float* emb, int n_embd, int hc, int n_tokens,
                    cudaStream_t stream);

} // namespace nt::q4x

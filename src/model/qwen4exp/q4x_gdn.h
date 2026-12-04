#pragma once

// qwen4exp gated DeltaNet kernels K12-K17 (DESIGN section 4). Owner: T1.1.
//
// Two launches per linear-attention layer and ubatch of T tokens (decode is T = 1):
//   launch_gdn_conv   K12 + K14: causal conv (K = 4) + SiLU + conv-state shift, then the
//                     per-head L2 norm of q and k.
//   launch_gdn_delta  K13 + K15/K16 + K17: beta/g gates, the gated delta rule scanned over
//                     the T tokens with the 128 x 128 state held in registers (no LDS, R13),
//                     and the gated RMSNorm with the sigmoid output gate.
// Decode and prefill run the same code per token, so a T-token launch is bitwise equal to
// T one-token launches, and any split of a ubatch gives the same state (I4, I6).
//
// Geometry is per model (q4x_geom.h GdnDims, derived from ssm.* by gdn_dims_from): the
// channel counts, the q|k split and the v-head count are all runtime. Only the 128-wide head
// and the 4-tap conv are compile-time, and check_config_dims rejects any other Config.
//
// Math: DESIGN 1.3 (f), llama.cpp qwen4exp.cpp:1087-1217 and ops.cpp:9942-9993,
// 11134-11285. All tensors are f32 device pointers.

#include <cuda_runtime.h>
#include <cstddef>

#include "q4x_geom.h"

namespace nt::q4x {

struct GdnConvArgs {
    const float* qkv = nullptr;     // [T][qkv_stride], columns 0..conv_dim-1 = pre-conv q | k | v
    int qkv_stride = 0;             // >= dims.conv_dim (the forward may hand over a wider row)
    GdnDims dims{};                 // conv_dim, key_dim, k_heads: channel count and the q|k split
    const float* conv_w = nullptr;  // ssm_conv1d.weight, ggml {d_conv, conv_dim}: w[c * 4 + k], F32
    float* conv_state = nullptr;    // [3][conv_dim], slot 0 oldest; raw pre-conv inputs, updated in place
    float* out = nullptr;           // [T][conv_dim], 16-byte aligned: l2(q) | l2(k) | v, all after SiLU
    float* silu_out = nullptr;      // optional [T][conv_dim]: SiLU(conv) before the L2 norm (conv_output_silu)
    int T = 0;
    float eps = 1e-6f;              // f_norm_rms_eps; the L2 norm is x / sqrt(sum x^2 + eps)
    bool write_state = true;        // false (verify window): conv_state is read, never written
    bool ggml = false;              // the llama.cpp CPU oracle's arithmetic (Q4X_PREFILL_Q8 prefill)
};

struct GdnDeltaArgs {
    const float* qkv_conv = nullptr; // [T][conv_dim], GdnConvArgs::out
    const float* beta_raw = nullptr; // [T][ba_stride], head h at [h] (ssm_beta output)
    const float* alpha_raw = nullptr;// [T][ba_stride], head h at [h] (ssm_alpha output)
    int ba_stride = 0;               // >= dims.v_heads
    const float* dt_bias = nullptr;  // ssm_dt.bias [v_heads]
    const float* ssm_a = nullptr;    // ssm_a [v_heads] = -exp(A_log), as stored
    const float* z = nullptr;        // [T][z_stride], head h at [h * 128] (attn_gate output)
    int z_stride = 0;                // >= dims.value_dim
    const float* norm_w = nullptr;   // ssm_norm.weight [128], shared by all heads
    float* state = nullptr;          // [v_heads][128][128], 16-byte aligned, s[h][j][i] = S[i][j]; in place
    float* out = nullptr;            // [T][value_dim]: rms(o_h) * norm_w * sigmoid(z_h) (final_output)
    float* o_raw = nullptr;          // optional [T][value_dim]: delta-rule output o (attn_output)
    float* beta_out = nullptr;       // optional [T][v_heads]: sigmoid(beta_raw) (beta_sigmoid)
    float* g_out = nullptr;          // optional [T][v_heads]: softplus(alpha + dt) * ssm_a (gate)
    GdnDims dims{};                  // conv_dim / key_dim / value_dim / k_heads / v_heads
    int T = 0;
    float eps = 1e-6f;               // f_norm_rms_eps for the gated RMSNorm
    bool write_state = true;         // false (verify window): state is read, never written
    bool ggml = false;               // the CPU oracle's arithmetic (Q4X_PREFILL_Q8 prefill)
};

// Verify windows (DESIGN-v2 5): with write_state = false both kernels run the T tokens of the
// window from the persistent conv_state / state with the same per-token instructions, so token t's
// outputs are bitwise those of t + 1 single steps, and the persistent state stays untouched.
// commit(n_keep) is the same two launches with write_state = true over the window's first n_keep
// rows (raw qkv for the conv; conv output, beta_raw, alpha_raw for the delta): any T gives the
// state of n_keep single steps (I4).
//
// Both return cudaSuccess or the launch error. Neither synchronizes.
cudaError_t launch_gdn_conv(const GdnConvArgs& args, cudaStream_t stream);
cudaError_t launch_gdn_delta(const GdnDeltaArgs& args, cudaStream_t stream);

} // namespace nt::q4x

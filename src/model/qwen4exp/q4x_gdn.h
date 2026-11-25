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
// Math: DESIGN 1.3 (f), llama.cpp qwen4exp.cpp:1087-1217 and ops.cpp:9942-9993,
// 11134-11285. All tensors are f32 device pointers.

#include <cuda_runtime.h>
#include <cstddef>

namespace nt::q4x {

constexpr int kGdnHeadDim  = 128;                               // head_k_dim = head_v_dim
constexpr int kGdnKHeads   = 16;                                // ssm.group_count
constexpr int kGdnVHeads   = 48;                                // ssm.time_step_rank
constexpr int kGdnKeyDim   = kGdnKHeads * kGdnHeadDim;          // 2048
constexpr int kGdnValueDim = kGdnVHeads * kGdnHeadDim;          // 6144
constexpr int kGdnConvDim  = 2 * kGdnKeyDim + kGdnValueDim;     // 10240: q | k | v
constexpr int kGdnConvK    = 4;                                 // ssm.conv_kernel

// Per-layer, per-sequence recurrent state sizes in floats. Both start at zero.
constexpr size_t kGdnConvStateFloats = size_t(kGdnConvK - 1) * kGdnConvDim;
constexpr size_t kGdnStateFloats     = size_t(kGdnVHeads) * kGdnHeadDim * kGdnHeadDim;

struct GdnConvArgs {
    const float* qkv = nullptr;     // [T][qkv_stride], columns 0..10239 = pre-conv q | k | v
    int qkv_stride = kGdnConvDim;
    const float* conv_w = nullptr;  // ssm_conv1d.weight, ggml {4, 10240}: w[c * 4 + k], F32
    float* conv_state = nullptr;    // [3][10240], slot 0 oldest; raw pre-conv inputs, updated in place
    float* out = nullptr;           // [T][10240], 16-byte aligned: l2(q) | l2(k) | v, all after SiLU
    float* silu_out = nullptr;      // optional [T][10240]: SiLU(conv) before the L2 norm (conv_output_silu)
    int T = 0;
    float eps = 1e-6f;              // f_norm_rms_eps; the L2 norm is x / sqrt(sum x^2 + eps)
    bool write_state = true;        // false (verify window): conv_state is read, never written
    bool ggml = false;              // the llama.cpp CPU oracle's arithmetic (Q4X_PREFILL_Q8 prefill)
};

struct GdnDeltaArgs {
    const float* qkv_conv = nullptr; // [T][10240], GdnConvArgs::out
    const float* beta_raw = nullptr; // [T][ba_stride], head h at [h] (ssm_beta output)
    const float* alpha_raw = nullptr;// [T][ba_stride], head h at [h] (ssm_alpha output)
    int ba_stride = kGdnVHeads;
    const float* dt_bias = nullptr;  // ssm_dt.bias [48]
    const float* ssm_a = nullptr;    // ssm_a [48] = -exp(A_log), as stored
    const float* z = nullptr;        // [T][z_stride], head h at [h * 128] (attn_gate output)
    int z_stride = kGdnValueDim;
    const float* norm_w = nullptr;   // ssm_norm.weight [128], shared by all heads
    float* state = nullptr;          // [48][128][128], 16-byte aligned, s[h][j][i] = S[i][j]; in place
    float* out = nullptr;            // [T][6144]: rms(o_h) * norm_w * sigmoid(z_h) (final_output)
    float* o_raw = nullptr;          // optional [T][6144]: delta-rule output o (attn_output)
    float* beta_out = nullptr;       // optional [T][48]: sigmoid(beta_raw) (beta_sigmoid)
    float* g_out = nullptr;          // optional [T][48]: softplus(alpha + dt) * ssm_a (gate)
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

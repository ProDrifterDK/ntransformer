#pragma once

// qwen4exp full-attention kernels K18-K21, dense path (DESIGN section 4). Owner: T1.3a.
//
// Math (DESIGN 1.3 g; llama.cpp src/models/qwen4exp.cpp:1010-1085):
//   Qf = Wq . x, per head h interleaved: q_h = Qf[h][0:D], gate_h = Qf[h][D:2D]
//   q_h = rms(q_h) * q_norm, k_g = rms(k_g) * k_norm, v_g as projected
//   IMRoPE on dims [0, n_rot): ggml_mrope_cache_init (is_imrope) picks the t/h/w/e
//   position of each pair from rope_sections, theta advances by
//   theta_scale = powf(theta_base, -2/n_rot) with one float multiply per pair,
//   and rotate_pairs pairs (i, i + n_rot/2) (NEOX). Dims >= n_rot pass through.
//   o_h = sum_j softmax_j(q_h . k_{h/group}(j) * kq_scale) v_{h/group}(j)   (GQA, grouped map)
//   out_h = o_h * sigmoid(gate_h)       (ggml_sigmoid then ggml_mul, :1075-1078)
// The Wq/Wk/Wv/Wo GEMVs are the caller's. f32 activations, f16 KV cache,
// f32 accumulation.
//
// Determinism: decode and prefill run one kernel body, and a query's result
// does not depend on which other queries share its tile. Decode of the token
// at cell t, dense prefill row t and any prefill chunking are bitwise equal
// (DESIGN I4/I6, set C), and so is a cell list 0..n-1 against the dense range.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "q4x_geom.h"   // kAttnHeadDim (256): the kernels are specialised for this head size

namespace nt::q4x {

struct AttnShape {
    int n_head = 24;
    int n_head_kv = 2;
    int head_dim = kAttnHeadDim;            // must equal kAttnHeadDim
    int n_rot = 64;                         // rope.dimension_count
    int rope_sections[4] = {11, 11, 10, 0}; // rope.dimension_sections (t, h, w, e)
    float rope_theta = 1e7f;                // rope.freq_base
    float rope_freq_scale = 1.0f;           // llama.cpp cparams.rope_freq_scale; no YaRN ramp
    float rope_attn_factor = 1.0f;          // llama.cpp yarn_attn_factor (mscale on cos/sin)
    float rms_eps = 1e-6f;                  // attention.layer_norm_rms_epsilon
    float kq_scale = 0.0625f;               // 1/sqrt(head_dim) (f_attention_scale == 0)
};

// KV cache of one full-attention layer. Layout [n_head_kv][capacity][head_dim].
struct AttnKvCache {
    __half* k = nullptr;
    __half* v = nullptr;
    int capacity = 0;
};

// Q4X_PREFILL_Q8: K18 with cos / sin from a host table, cs[(t * n_rot / 2 + d) * 2 + {0, 1}] = the host
// libm's cosf / sinf (the CPU oracle's) of the kernel's theta (attn_rope_theta_table); the rest as K18.
void attn_rope_theta_table(const AttnShape& shape, const int32_t* pos4, int T, float* cs);
cudaError_t launch_attn_qk_norm_rope_tab(const AttnShape& shape, const float* q_full, const float* k_raw,
                                         const float* q_norm, const float* k_norm, const int32_t* pos4, const float* cs,
                                         int T, float* q_out, float* gate_out, float* k_out, cudaStream_t stream);

// Host helper: llama.cpp's M-RoPE positions for text tokens, [p, p, p, 0]
// stream-major (llama-batch.cpp:180-193): pos4[s * T + t].
void attn_text_positions(const int32_t* pos, int T, int32_t* pos4);

// K18. For T tokens:
//   q_full  [T][n_head][2][D]   Wq output, query and gate interleaved per head
//   k_raw   [T][n_head_kv][D]   Wk output
//   pos4    [4][T] (device)     t, h, w, e positions; see attn_text_positions
//   q_out   [T][n_head][D]      normed + roped query
//   gate_out[T][n_head][D]      raw gate (the sigmoid is fused into K20/K21)
//   k_out   [T][n_head_kv][D]   normed + roped key
cudaError_t launch_attn_qk_norm_rope(const AttnShape& shape, const float* q_full, const float* k_raw,
                                     const float* q_norm, const float* k_norm, const int32_t* pos4,
                                     int T, float* q_out, float* gate_out, float* k_out,
                                     cudaStream_t stream);

// K19. Writes k and v [T][n_head_kv][D] (f32) as f16 (round to nearest even,
// like ggml's f32 -> f16 copy) into cells [cell0, cell0 + T) of the cache.
cudaError_t launch_attn_kv_append(const AttnShape& shape, const float* k, const float* v,
                                  int cell0, int T, AttnKvCache cache, cudaStream_t stream);

// K20. One query q [n_head][D] over n_cells cells: the device list
// cells[0..n_cells) (QSA selection, accumulated in list order) or, when cells
// is nullptr, cells 0..n_cells-1. gate [n_head][D] or nullptr (no gate, i.e.
// attn_pregate). out [n_head * D].
cudaError_t launch_attn_decode(const AttnShape& shape, const float* q, const float* gate,
                               AttnKvCache cache, const int32_t* cells, int n_cells, float* out,
                               cudaStream_t stream);

// K20 over a verify window (DESIGN-v2 5): T queries q [T][n_head][D] at cells
// n_past .. n_past + T - 1, all appended. Query t is bitwise the decode of its
// cell: with cells == nullptr it attends cells 0..n_past + t; otherwise it
// attends the device list cells + t * cell_stride of n_cells[t] entries
// (device; K23's cells / n_sel, so no host sync). gate [T][n_head][D] or
// nullptr. out [T][n_head * D].
cudaError_t launch_attn_window(const AttnShape& shape, const float* q, const float* gate,
                               AttnKvCache cache, const int32_t* cells, int cell_stride,
                               const int32_t* n_cells, int n_past, int T, float* out,
                               cudaStream_t stream);

// K21. Dense causal prefill of T queries q [T][n_head][D]. Query t sits at
// cell n_past + t and attends cells 0..n_past + t, which must already be
// appended. gate [T][n_head][D] or nullptr. out [T][n_head * D].
cudaError_t launch_attn_prefill(const AttnShape& shape, const float* q, const float* gate,
                                AttnKvCache cache, int n_past, int T, float* out,
                                cudaStream_t stream);

} // namespace nt::q4x

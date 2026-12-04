#pragma once

// qwen4exp per-layer embedding (PLE): host n-gram hash and kernel K24
// (DESIGN section 4). Owner: T1.2.
// Reference: llama.cpp src/models/qwen4exp.cpp llm_graph_input_qwen4exp_ple::set_input,
// build_inp_ple and build_ple (pinned e6d624b9a).

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/types.h"

namespace nt::q4x {

struct Config;

// ---------------------------------------------------------------------------------------------
// Host n-gram hash (DESIGN 1.3 (d)). Exact u64 wrapping arithmetic.
// ---------------------------------------------------------------------------------------------

constexpr int kPleMaxNgram = 8;   // LLAMA_MAX_PLE_NGRAM
constexpr int kPleMaxHeads = 64;  // LLAMA_MAX_PLE_HEADS

struct PleHashParams {
    int ngram           = 0;      // n-gram size n (>= 2)
    int heads_per_ngram = 0;      // heads per n-gram order
    int64_t eos         = -1;     // ple.eos_token_id
    uint64_t multipliers[kPleMaxNgram] = {};   // [ngram]
    uint64_t vocab[kPleMaxHeads]       = {};   // [n_heads]
    uint64_t offset[kPleMaxHeads]      = {};   // [n_heads]

    int n_heads() const { return (ngram - 1) * heads_per_ngram; }
    int n_prev()  const { return ngram - 1; }
};

// Checks the invariants llama.cpp's loader enforces (ngram range, head count, vocab > 0, every
// row index fits int32). Returns false with err set when one fails.
bool ple_hash_params_valid(const PleHashParams& p, std::string& err);
bool ple_hash_params_from_config(const Config& cfg, PleHashParams& p, std::string& err);

// Rows of one token. prev[0..n_prev) are its predecessors oldest first (prev[n_prev-1] is
// t-1); a negative entry means missing (before the sequence start) and reads as EOS.
// An EOS or missing predecessor cuts everything older; the token's own EOS cuts nothing.
// rows[h] for h < n_heads, head order (n-2)*heads_per_ngram + g.
void ple_hash_token(const PleHashParams& p, int32_t tok, const int32_t* prev, int32_t* rows);

// Rows for a run of tokens of one sequence. prev[0..n_prev) are the predecessors of tokens[0]
// (oldest first, negative = missing); rows is [n_tokens][n_heads].
void ple_hash_rows(const PleHashParams& p, const int32_t* prev, const int32_t* tokens,
                   int n_tokens, int32_t* rows);

// Per-sequence hash state: keeps the last n_prev tokens, so ubatch boundaries do not matter.
class PleHasher {
public:
    explicit PleHasher(const PleHashParams& p);
    void reset();   // sequence start: every predecessor is missing
    // rows must hold n_tokens * n_heads entries.
    void hash(const int32_t* tokens, int n_tokens, int32_t* rows);
    const PleHashParams& params() const { return p_; }

private:
    PleHashParams p_;
    std::vector<int32_t> tail_;   // [n_prev], oldest first
};

// ---------------------------------------------------------------------------------------------
// Device PLE block, K24 (DESIGN 1.3 (e)).
// ---------------------------------------------------------------------------------------------

struct PleDims {
    // Defaults are the Qwen3.8-Flash-Next shape, for the kernel tests; the engine fills every
    // field from Config (hidden, hc_mult, ple_*).
    int n_embd   = 2560;
    int hc       = 4;
    int n_heads  = 16;     // (ngram - 1) * heads_per_ngram
    int head_dim = 160;    // a multiple of 32 (whole Q8_0 / IQ4_NL blocks per row)
    int kernel   = 4;      // ple.conv_kernel
    int dilation = 3;      // = ngram size
    float eps    = 1e-6f;
    GGMLType row_type = GGMLType::Q8_0;   // per_layer_token_embd: Q8_0 or IQ4_NL (ISTA file)
    int hist() const { return (kernel - 1) * dilation; }
    int hc_dim() const { return hc * n_embd; }
    int emb_dim() const { return n_heads * head_dim; }
    size_t row_bytes() const { return (size_t)head_dim / 32 * (row_type == GGMLType::IQ4_NL ? 18 : 34); }
};

struct PleWeights {
    const uint8_t* key        = nullptr;  // rows = hc * n_embd, cols = n_heads * head_dim
    const uint8_t* value      = nullptr;  // rows = n_embd,      cols = n_heads * head_dim
    GGMLType       type       = GGMLType::Q8_0;   // of key and value (BF16 in the ISTA file)
    const float*   norm_key   = nullptr;  // F32 [hc * n_embd]
    const float*   norm_query = nullptr;  // F32 [hc * n_embd]
    const float*   norm_conv  = nullptr;  // F32 [hc * n_embd]
    const float*   conv1d     = nullptr;  // F32 ggml [kernel, hc*n_embd]: w[k + kernel*c]
    float emb_scale           = 1.0f;     // per_layer_token_embd scale (absent in the Q8_0 file)
};

// Device scratch of one PLE block call for T tokens (f32).
struct PleScratch {
    float* emb    = nullptr;  // [T][n_heads * head_dim]  (dump ple_embd)
    float* key    = nullptr;  // [T][hc * n_embd]
    float* value  = nullptr;  // [T][n_embd]
    float* gate   = nullptr;  // [T][hc]                  (dump ple_gate)
    float* gated  = nullptr;  // [T][hc * n_embd]         (dump ple_gated_value)
    float* normed = nullptr;  // [T][hc * n_embd]         conv input
    float* conv   = nullptr;  // [T][hc * n_embd]         silu(conv)  (dump ple_conv_out)
};

size_t ple_scratch_floats(const PleDims& d, int n_tokens);
PleScratch ple_scratch_from(float* base, const PleDims& d, int n_tokens);
// Conv history: [hist][hc * n_embd] f32, oldest first. Zero it at sequence start.
size_t ple_conv_state_floats(const PleDims& d);

// Dequantizes the gathered rows (d.row_type): rows_q8 is [T][n_heads][row_bytes] (the table row
// each head selected); emb[t][h*head_dim + j] = dequant * emb_scale.
void launch_ple_dequant_rows(const uint8_t* rows_q8, float* emb, const PleDims& d, int n_tokens,
                             float emb_scale, cudaStream_t stream);

// The whole PLE block for T consecutive tokens of one sequence, in place on X [T][hc][n_embd]:
//   key = W_key . emb,  value = W_value . emb
//   sc[s] = sum_i (rms(key[s])*nk[s])[i] * (rms(X[s])*nq[s])[i] / sqrt(n_embd)
//   gate[s] = sigmoid(sgn(sc) * sqrt(max(|sc|, 1e-6)));  G[s] = value * gate[s]
//   N[s] = rms(G[s]) * nc[s];  conv[t][c] = sum_k w[k + K*c] * N[t - (K-1-k)*dil][c]
//   X += G + silu(conv)
// conv_state carries the last hist() N vectors across calls and is updated.
// act (optional, q4x_moe.h): Q4X_ACT_Q8 for the key/value GEMVs; scratch >= emb_dim().
// Returns false and launches nothing when the dims are unsupported.
struct ActQ8Ctx;
bool launch_ple_block(float* X, const uint8_t* rows_q8, const PleWeights& w, const PleDims& d,
                      int n_tokens, float* conv_state, const PleScratch& scratch,
                      cudaStream_t stream, const ActQ8Ctx* act = nullptr);

// Pieces of launch_ple_block, exposed for tests and dumps.
void launch_ple_gate_norm(const float* X, const float* key, const float* value,
                          const PleWeights& w, const PleDims& d, int n_tokens,
                          float* gate, float* gated, float* normed, cudaStream_t stream);
void launch_ple_conv_add(float* X, const float* gated, const float* normed, const float* conv1d,
                         float* conv_state, const PleDims& d, int n_tokens, float* conv_out,
                         cudaStream_t stream);

} // namespace nt::q4x

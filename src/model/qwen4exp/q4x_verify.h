#pragma once

// qwen4exp verify window (DESIGN-v2 5, task Q7a). T tokens at positions p0 .. p0 + T - 1 (the
// last accepted token and T - 1 drafts) go through a layer at once; token t's outputs are bitwise
// those of plain decode after token t, because every kernel below runs each token with the
// single-token instructions:
//   GDN layers   launch_gdn_conv / launch_gdn_delta with write_state = false (q4x_gdn.h): the
//                persistent conv history and recurrent state are read, never written.
//   full layers  launch_verify_attn (here): K18 and K19 for the T tokens, the QSA indexer appends
//                T keys, then K23 selects one cell list per token on the device and
//                launch_attn_window (K20) reads each token's list there, with no host sync.
// What a window leaves behind for commit(n_keep) (task Q7b):
//   - K/V cells p0 .. p0 + T - 1 are written; cells past the accepted prefix are overwritten when
//     those positions run again, before any query reads them.
//   - The QSA ring and every pool completed in the window are written and the host mirror
//     st.n_tokens advances by T: commit restores the ring (and n_tokens) from a snapshot taken
//     before the window and re-appends the accepted keys, which also re-pools any pool a
//     rejected key completed.
//   - GDN state: replay the first n_keep rows (see q4x_gdn.h).

#include "q4x_attn.h"
#include "q4x_gdn.h"
#include "q4x_ple.h"
#include "q4x_qsa.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace nt::q4x {

struct VerifyAttnArgs {
    // Attention (K18-K20); shapes as in q4x_attn.h, T rows each.
    AttnShape shape;
    const float* q_full = nullptr;     // [T][n_head][2][D]  Wq output
    const float* k_raw = nullptr;      // [T][n_head_kv][D]  Wk output
    const float* v_raw = nullptr;      // [T][n_head_kv][D]  Wv output
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const int32_t* pos4 = nullptr;     // device [4][T], attn_text_positions of p0 .. p0 + T - 1
    AttnKvCache cache;
    float* q_out = nullptr;            // [T][n_head][D]
    float* gate_out = nullptr;         // [T][n_head][D]
    float* k_out = nullptr;            // [T][n_head_kv][D]
    float* out = nullptr;              // [T][n_head * D]: gated attention output
    // QSA indexer (K22-K23); its state must hold exactly positions 0 .. p0 - 1.
    QsaShape qshape;
    QsaLayerState* qsa = nullptr;
    const float* idx_k_raw = nullptr;  // [T][head_dim]  W_ik output
    float* idx_q = nullptr;            // [T][n_head][head_dim]  W_iq output, normed + roped in place
    const float* idx_k_norm = nullptr;
    const float* idx_q_norm = nullptr;
    float* scores = nullptr;           // >= T * qsa_visible_pools(p0 + T - 1) floats
    int64_t score_cap = 0;             // floats in scores
    int32_t* cells = nullptr;          // [T][qsa_max_sel(qshape)]
    int32_t* n_sel = nullptr;          // [T]
    int p0 = 0;
    int T = 0;
};

// Throws std::invalid_argument on a contract violation (before any launch) and
// std::runtime_error on a launch error. Does not synchronize.
void launch_verify_attn(const VerifyAttnArgs& args, cudaStream_t stream);

// ---- commit(n_keep) (task Q7b) -------------------------------------------------------------
// After a window of T rows at p0 .. p0 + T - 1, commit keeps rows 0 .. n_keep - 1 (0 <= n_keep <= T)
// and leaves every state bitwise as if only those n_keep tokens had run as single steps; the
// rejected rows leave nothing behind. All functions below are stream-ordered and do not
// synchronize; they throw std::invalid_argument on a contract violation before any copy or
// launch, std::runtime_error on a CUDA error.

// Full-attention layer: what the window overwrites and the accepted keys cannot rebuild. Saved
// before launch_verify_attn: the K/V cells p0 .. p0 + T - 1, the indexer ring, the pooled rows of
// the pools the window completes, and the host mirror n_tokens. Commit restores them all, except
// the accepted cells, then re-appends the accepted indexer keys (which re-pools any pool they
// complete). KV cells of rejected rows are restored too, so the whole cache is bitwise the
// never-seen one (decode would only overwrite them before reading them).
struct VerifyAttnSave {
    void* base = nullptr;   // device, verify_attn_save_bytes(...) bytes, owned by the caller
    int T_max = 0;          // the largest window base was sized for
    int p0 = -1, T = 0;     // the saved window (p0 < 0: nothing saved)
    int64_t n_tokens = 0;
};
size_t verify_attn_save_bytes(const AttnShape& shape, const QsaShape& qshape, int T_max);
void verify_attn_save(const AttnShape& shape, const QsaShape& qshape, const AttnKvCache& cache,
                      const QsaLayerState& qsa, int p0, int T, VerifyAttnSave& save, cudaStream_t stream);
// idx_k_raw: the window's raw indexer keys [T][head_dim] (VerifyAttnArgs::idx_k_raw); the first
// n_keep rows are re-appended. Clears save (p0 = -1).
void verify_attn_commit(const AttnShape& shape, const QsaShape& qshape, const AttnKvCache& cache,
                        QsaLayerState& qsa, VerifyAttnSave& save, const float* idx_k_raw,
                        const float* idx_k_norm, int n_keep, cudaStream_t stream);

// GDN layer: replay, no snapshot. conv / delta are the arguments the window ran with
// (write_state = false, T rows); the same two launches run with write_state = true over the first
// n_keep rows. The delta reads the replay's own conv output (conv_scratch [n_keep][10240], bitwise
// the window's rows), so the window's conv output need not be kept; out_scratch [n_keep][6144]
// gets the replayed outputs. The window's qkv, beta_raw, alpha_raw and z rows must still hold
// the window's values. n_keep = 0 launches nothing.
void verify_gdn_commit(const GdnConvArgs& conv, const GdnDeltaArgs& delta, int n_keep, float* conv_scratch,
                       float* out_scratch, cudaStream_t stream);

// PLE conv history: launch_ple_block over the window's T rows left the history after all T
// tokens in conv_state. saved is its copy from before the window (ple_conv_state_floats(d)) and
// normed the window's PleScratch::normed [T][hc_dim]. Sets conv_state to the last hist() rows of
// [saved | normed[0, n_keep)], which is what n_keep single calls leave (k_ple_state_update): device
// copies only, no arithmetic. The host n-gram hasher is the caller's (PleHasher is a value).
void verify_ple_commit(const PleDims& d, float* conv_state, const float* saved, const float* normed, int n_keep,
                       cudaStream_t stream);

} // namespace nt::q4x

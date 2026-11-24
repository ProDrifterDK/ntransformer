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

} // namespace nt::q4x

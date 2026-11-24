// qwen4exp verify window, full-attention layer (task Q7a). Built in ntransformer_q4x_precise.
// The GDN half of the window is the write_state = false launch in q4x_gdn.cu.

#include "q4x_verify.h"

#include <stdexcept>
#include <string>

namespace nt::q4x {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("q4x verify: ") + what + ": " + cudaGetErrorString(e));
}

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("q4x verify: ") + what);
}

} // namespace

void launch_verify_attn(const VerifyAttnArgs& a, cudaStream_t s) {
    require(a.T >= 1 && a.p0 >= 0 && a.qsa, "T, p0 or qsa state");
    require(a.qsa->n_tokens == a.p0, "the indexer state must end at p0");
    require(a.q_full && a.k_raw && a.v_raw && a.q_norm && a.k_norm && a.pos4 && a.q_out && a.gate_out &&
                a.k_out && a.out && a.idx_k_raw && a.idx_q && a.idx_k_norm && a.idx_q_norm && a.cells && a.n_sel,
            "null pointer");
    const int64_t last = (int64_t)a.p0 + a.T - 1;
    const bool sparse = !qsa_is_dense(last, a.qshape);
    const int64_t stride = qsa_visible_pools(last, a.qshape.kpool);
    if (sparse) require(a.scores && stride * a.T <= a.score_cap, "score buffer below T * visible pools");
    require(last < a.cache.capacity, "KV cache capacity");
    const QsaPoolRange pools = qsa_new_pools(a.p0, a.T, a.qshape.kpool);
    require(pools.first + pools.count <= a.qsa->max_pools, "indexer capacity");

    ck(launch_attn_qk_norm_rope(a.shape, a.q_full, a.k_raw, a.q_norm, a.k_norm, a.pos4, a.T, a.q_out,
                                a.gate_out, a.k_out, s),
       "launch_attn_qk_norm_rope");
    ck(launch_attn_kv_append(a.shape, a.k_out, a.v_raw, a.p0, a.T, a.cache, s), "launch_attn_kv_append");

    // Keys are appended for every token. Row t's scores cover only the pools visible at rank
    // p0 + t, so pools that later window tokens complete stay out of its selection.
    launch_qsa_append_keys(a.qshape, *a.qsa, a.idx_k_raw, a.T, a.idx_k_norm, s);
    const int32_t* cell_list = nullptr;
    if (sparse) {
        // Dense rows of a mixed window get the list 0..r, which K20 reads bitwise like the range.
        launch_qsa_query(a.qshape, a.idx_q, a.p0, a.T, a.idx_q_norm, s);
        launch_qsa_scores(a.qshape, a.idx_q, a.qsa->pooled, a.p0, a.T, stride, a.scores, s);
        launch_qsa_select(a.qshape, a.scores, stride, a.p0, a.T, a.cells, qsa_max_sel(a.qshape), a.n_sel, s);
        cell_list = a.cells;
    }
    ck(launch_attn_window(a.shape, a.q_out, a.gate_out, a.cache, cell_list, qsa_max_sel(a.qshape), a.n_sel, a.p0,
                          a.T, a.out, s),
       "launch_attn_window");
}

} // namespace nt::q4x

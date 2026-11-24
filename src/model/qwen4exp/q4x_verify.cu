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

// ---- commit (Q7b) ---------------------------------------------------------------------------

namespace {

// VerifyAttnSave::base layout: K cells [n_head_kv][T_max][D] f16 | V cells (same) | ring
// [kpool][head_dim] f32 | pooled rows [save_pools(T_max)][head_dim] f32, each part 256-byte aligned.
size_t align256(size_t b) { return (b + 255) & ~size_t(255); }
int64_t save_pools(int T_max, int kpool) { return T_max / kpool + 1; }   // >= pools any T_max tokens complete

struct SaveParts {
    __half *k, *v;
    float *ring, *pooled;
};
SaveParts save_parts(const AttnShape& as, const QsaShape& qs, void* base, int T_max) {
    const size_t kv = align256((size_t)as.n_head_kv * T_max * as.head_dim * sizeof(__half));
    const size_t ring = align256((size_t)qs.kpool * qs.head_dim * sizeof(float));
    char* b = static_cast<char*>(base);
    return SaveParts{reinterpret_cast<__half*>(b), reinterpret_cast<__half*>(b + kv), reinterpret_cast<float*>(b + 2 * kv),
                     reinterpret_cast<float*>(b + 2 * kv + ring)};
}

// Cells [c0, c0 + n) of every kv head between the cache (capacity cap) and a [n_head_kv][T_max][D] copy.
void copy_cells(const AttnShape& as, __half* cache, int cap, __half* save, int T_max, int c0, int n, bool to_save,
                cudaStream_t s) {
    if (n <= 0) return;
    const size_t D = (size_t)as.head_dim;
    for (int h = 0; h < as.n_head_kv; ++h) {
        __half* c = cache + ((size_t)h * cap + c0) * D;
        __half* v = save + (size_t)h * T_max * D;
        ck(cudaMemcpyAsync(to_save ? v : c, to_save ? c : v, (size_t)n * D * sizeof(__half), cudaMemcpyDeviceToDevice,
                           s),
           "KV cells copy");
    }
}

} // namespace

size_t verify_attn_save_bytes(const AttnShape& as, const QsaShape& qs, int T_max) {
    require(T_max >= 1 && qs.kpool >= 1, "T_max or kpool");
    return 2 * align256((size_t)as.n_head_kv * T_max * as.head_dim * sizeof(__half)) +
           align256((size_t)qs.kpool * qs.head_dim * sizeof(float)) +
           (size_t)save_pools(T_max, qs.kpool) * qs.head_dim * sizeof(float);
}

void verify_attn_save(const AttnShape& as, const QsaShape& qs, const AttnKvCache& cache, const QsaLayerState& qsa,
                      int p0, int T, VerifyAttnSave& sv, cudaStream_t s) {
    require(sv.base && T >= 1 && T <= sv.T_max && p0 >= 0, "save buffer, T or p0");
    require(qsa.n_tokens == p0, "the indexer state must end at p0");
    require((int64_t)p0 + T <= cache.capacity, "KV cache capacity");
    const QsaPoolRange pools = qsa_new_pools(p0, T, qs.kpool);
    require(pools.count <= save_pools(sv.T_max, qs.kpool) && pools.first + pools.count <= qsa.max_pools,
            "pool range");
    const SaveParts sp = save_parts(as, qs, sv.base, sv.T_max);
    copy_cells(as, cache.k, cache.capacity, sp.k, sv.T_max, p0, T, true, s);
    copy_cells(as, cache.v, cache.capacity, sp.v, sv.T_max, p0, T, true, s);
    const size_t hd = (size_t)qs.head_dim;
    ck(cudaMemcpyAsync(sp.ring, qsa.k_ring, (size_t)qs.kpool * hd * sizeof(float), cudaMemcpyDeviceToDevice, s),
       "ring save");
    if (pools.count > 0)
        ck(cudaMemcpyAsync(sp.pooled, qsa.pooled + (size_t)pools.first * hd, (size_t)pools.count * hd * sizeof(float),
                           cudaMemcpyDeviceToDevice, s),
           "pooled save");
    sv.p0 = p0;
    sv.T = T;
    sv.n_tokens = qsa.n_tokens;
}

void verify_attn_commit(const AttnShape& as, const QsaShape& qs, const AttnKvCache& cache, QsaLayerState& qsa,
                        VerifyAttnSave& sv, const float* idx_k_raw, const float* idx_k_norm, int n_keep,
                        cudaStream_t s) {
    require(sv.base && sv.p0 >= 0, "nothing saved");
    require(n_keep >= 0 && n_keep <= sv.T, "n_keep outside 0..T");
    require(qsa.n_tokens == sv.n_tokens + sv.T, "the indexer state is not the saved window's");
    require(n_keep == 0 || (idx_k_raw && idx_k_norm), "null indexer keys");
    const SaveParts sp = save_parts(as, qs, sv.base, sv.T_max);
    // Rejected cells back to their saved bytes; accepted cells keep the window's (= single steps).
    copy_cells(as, cache.k, cache.capacity, sp.k + (size_t)n_keep * as.head_dim, sv.T_max, sv.p0 + n_keep,
               sv.T - n_keep, false, s);
    copy_cells(as, cache.v, cache.capacity, sp.v + (size_t)n_keep * as.head_dim, sv.T_max, sv.p0 + n_keep,
               sv.T - n_keep, false, s);
    const size_t hd = (size_t)qs.head_dim;
    const QsaPoolRange pools = qsa_new_pools(sv.p0, sv.T, qs.kpool);
    ck(cudaMemcpyAsync(qsa.k_ring, sp.ring, (size_t)qs.kpool * hd * sizeof(float), cudaMemcpyDeviceToDevice, s),
       "ring restore");
    if (pools.count > 0)
        ck(cudaMemcpyAsync(qsa.pooled + (size_t)pools.first * hd, sp.pooled, (size_t)pools.count * hd * sizeof(float),
                           cudaMemcpyDeviceToDevice, s),
           "pooled restore");
    qsa.n_tokens = sv.n_tokens;
    // The accepted keys again, from the saved ring: the same appends as n_keep single steps.
    if (n_keep > 0) launch_qsa_append_keys(qs, qsa, idx_k_raw, n_keep, idx_k_norm, s);
    sv.p0 = -1;
    sv.T = 0;
}

void verify_gdn_commit(const GdnConvArgs& conv, const GdnDeltaArgs& delta, int n_keep, float* conv_scratch,
                       float* out_scratch, cudaStream_t s) {
    require(n_keep >= 0 && n_keep <= conv.T && conv.T == delta.T, "n_keep outside 0..T");
    if (n_keep == 0) return;
    require(conv_scratch && out_scratch, "null scratch");
    GdnConvArgs c = conv;
    c.out = conv_scratch;
    c.silu_out = nullptr;
    c.T = n_keep;
    c.write_state = true;
    ck(launch_gdn_conv(c, s), "launch_gdn_conv (commit)");
    GdnDeltaArgs d = delta;
    d.qkv_conv = conv_scratch;
    d.out = out_scratch;
    d.o_raw = nullptr;
    d.beta_out = nullptr;
    d.g_out = nullptr;
    d.T = n_keep;
    d.write_state = true;
    ck(launch_gdn_delta(d, s), "launch_gdn_delta (commit)");
}

void verify_ple_commit(const PleDims& d, float* conv_state, const float* saved, const float* normed, int n_keep,
                       cudaStream_t s) {
    const int hist = d.hist();
    require(conv_state && saved && n_keep >= 0 && (n_keep == 0 || normed) && hist >= 0, "PLE commit arguments");
    const size_t row = (size_t)d.hc_dim() * sizeof(float);
    // history = last hist rows of [saved (hist rows) | normed[0, n_keep)]
    const int from_saved = n_keep >= hist ? 0 : hist - n_keep;
    if (from_saved > 0)
        ck(cudaMemcpyAsync(conv_state, saved + (size_t)(hist - from_saved) * d.hc_dim(), (size_t)from_saved * row,
                           cudaMemcpyDeviceToDevice, s),
           "PLE history (saved)");
    const int from_win = hist - from_saved;
    if (from_win > 0)
        ck(cudaMemcpyAsync(conv_state + (size_t)from_saved * d.hc_dim(), normed + (size_t)(n_keep - from_win) * d.hc_dim(),
                           (size_t)from_win * row, cudaMemcpyDeviceToDevice, s),
           "PLE history (window)");
}

} // namespace nt::q4x

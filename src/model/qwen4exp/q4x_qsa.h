#pragma once

// qwen4exp QSA indexer kernels K22-K23 and pool bookkeeping (DESIGN section 4,
// math in section 1.3 (h)). Owner: T1.3b.
//
// Single sequence; a KV cell is its token position, so a token's rank r is its
// position. Pool j holds tokens kpool*j .. kpool*j + kpool-1 and completes when
// its last member is appended. For the token at rank r:
//   visible pools  nv  = (r + 1) / kpool                 (llama-memory-hybrid-idx.cpp:951)
//   tail           nt  = (r + 1) % kpool latest tokens   (llama-memory-hybrid-idx.cpp:976-995)
//   selection      Sel = members of the top min(nv, top_pools) pools  UNION  tail
// While nv <= top_pools (r + 1 <= 2051 for the model) Sel is every cell 0..r.
//
// Ranking and ties. Pools rank by score descending; equal scores rank the lower
// pool index (the older pool) first, so the top set equals the first top_pools
// entries of a CPU std::stable_sort by descending score. NaN ranks below every
// number and -0 equals +0. The emitted cell list is strictly ascending.
// llama.cpp's CPU ggml_top_k is a std::partial_sort, whose order among equal
// scores is unspecified (risk R5).

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

namespace nt::q4x {

// Indexer geometry. Defaults are the model's (docs/benchmarks/qwen4exp-q8_0-inventory.txt).
struct QsaShape {
    int n_head = 4;            // attention.indexer.head_count
    int head_dim = 128;        // attention.indexer.key_length
    int kpool = 4;             // compress ratio of the full-attention layers
    int top_pools = 512;       // attention.indexer.top_k (2048) / kpool
    int n_rot = 64;            // rope.dimension_count, NEOX pairs (i, i + n_rot/2)
    float rope_theta = 1e7f;   // rope.freq_base
    float eps = 1e-6f;         // attention.layer_norm_rms_epsilon
};

// ---- Host bookkeeping (q4x_qsa.cpp) -------------------------------------------------

int64_t qsa_visible_pools(int64_t r, int kpool);
int qsa_tail_len(int64_t r, int kpool);
bool qsa_is_dense(int64_t r, const QsaShape& s);     // Sel == {0..r}
int64_t qsa_sel_count(int64_t r, const QsaShape& s);
int qsa_max_sel(const QsaShape& s);                   // kpool*top_pools + kpool-1 (2051)

// Pools completed by appending tokens p0 .. p0+n_tokens-1: [first, first+count).
struct QsaPoolRange {
    int64_t first = 0;
    int64_t count = 0;
};
QsaPoolRange qsa_new_pools(int64_t p0, int64_t n_tokens, int kpool);

// CPU reference of K23 for one row: the ascending cell list for rank r given the
// scores of its visible pools (scores[j], j < qsa_visible_pools(r)).
void qsa_select_reference(const float* scores, int64_t r, const QsaShape& s,
                          std::vector<int32_t>& cells);

// ---- Device state (one per full-attention layer) ------------------------------------

struct QsaLayerState {
    float* k_ring = nullptr;   // [kpool][head_dim]: raw key of position p at slot p % kpool
    float* pooled = nullptr;   // [max_pools][head_dim]: pooled, normed, rotated keys
    int64_t max_pools = 0;
    int64_t n_tokens = 0;      // positions appended so far (host mirror)
};

// Allocates for max_ctx positions and zeroes the buffers. Throws on CUDA errors.
void qsa_state_alloc(QsaLayerState& st, const QsaShape& s, int64_t max_ctx);
void qsa_state_free(QsaLayerState& st);

// ---- Kernels (q4x_qsa.cu). All pointers are device pointers. ------------------------
// Contract violations (overflow, bad strides or shapes) throw std::invalid_argument
// before any launch.

// K22a. Appends raw indexer keys k_raw[t][head_dim] (W_ik . x: no norm, no rope) at
// positions st.n_tokens .. +n_tokens-1. Every pool this completes is pooled:
//   pk_j = rope_{kpool*j}( rms((((k0 + k1) + k2) + k3) * (1/kpool)) * k_norm )
// with members read from the ring (earlier calls) or from k_raw. Advances st.n_tokens.
// Any split of a sequence into calls gives bitwise identical pooled keys.
void launch_qsa_append_keys(const QsaShape& s, QsaLayerState& st, const float* k_raw,
                            int64_t n_tokens, const float* k_norm, cudaStream_t stream);

// K22b. In place on q[t][n_head][head_dim] (W_iq . x): per head rms * q_norm, then
// rope at position p0 + t.
void launch_qsa_query(const QsaShape& s, float* q, int64_t p0, int64_t n_tokens,
                      const float* q_norm, cudaStream_t stream);

// K22c. scores[t*score_stride + j] = sum_h max(q[t][h] . pooled[j], 0) * (1/sqrt(head_dim)),
// accumulated in head order, for j < nv(p0 + t); -INFINITY for nv <= j < score_stride
// (llama.cpp's indexer_score with its pool mask). score_stride >= nv(p0 + n_tokens - 1).
void launch_qsa_scores(const QsaShape& s, const float* q, const float* pooled, int64_t p0,
                       int64_t n_tokens, int64_t score_stride, float* scores,
                       cudaStream_t stream);

// K23. Per row t (rank r = p0 + t): radix top-top_pools over scores[t*score_stride + j],
// j < nv(r), ranked as stated above; writes the strictly ascending cell list to
// cells[t*sel_stride ..] and its length to n_sel[t]. sel_stride >= qsa_max_sel(s).
void launch_qsa_select(const QsaShape& s, const float* scores, int64_t score_stride,
                       int64_t p0, int64_t n_tokens, int32_t* cells, int64_t sel_stride,
                       int32_t* n_sel, cudaStream_t stream);

// Attention of one decode token over a cell list: the consumer of K23, here to test
// the selection end to end (K20 in q4x_attn.cu is the production kernel).
// q[h][head_dim] f32; k_cache/v_cache hold f16 bits laid out
// [position][n_kv_heads][head_dim]; q head h reads kv head h / (n_q_heads / n_kv_heads).
// Ordered FP32 softmax; *n_sel <= max_sel.
void launch_qsa_attention_decode(const float* q, const uint16_t* k_cache,
                                 const uint16_t* v_cache, int n_q_heads, int n_kv_heads,
                                 int head_dim, const int32_t* cells, const int32_t* n_sel,
                                 int max_sel, float scale, float* out, cudaStream_t stream);

} // namespace nt::q4x

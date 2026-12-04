#pragma once

// qwen4exp layer-major ubatch prefill (DESIGN 2.6, DESIGN-v2 6, DESIGN-v2b 6). Owner: Q8a.
//
// A prompt runs in chunks of up to Q4X_PREFILL_CHUNK tokens. Each chunk goes through the model one
// layer at a time for all its tokens:
//   embeddings + PLE rows of the T tokens (host), hc_init
//   per layer: PLE block, hc_mix, GDN (conv + delta scanned over T) or attention (K18/K19, QSA keys,
//              K21 dense causal or K23 selection + K20 per row past 2051), hc_combine, hc_mix, router
//              for T rows, one router readback, then the MoE section over the union of the routed
//              experts: the (token, rank) pairs are sorted by expert (CSR, tokens ascending) and their
//              input rows gathered once; per expert e (union order: VRAM-resident first, then
//              ascending id) its pairs' output rows Y[off[e] ..) are computed by the grouped expert
//              kernels (Q4X_PREFILL_MOE=gemv, the default where the layer's pair has them: the
//              i-quant / Q2_0 pairs of moe/expert_kernels.h), by the q8_0 GEMMs (a Q8_0 pair under
//              Q4X_PREFILL_Q8, below) or by the FP16 path (dequantize gate|up and down into FP16, two
//              GEMMs with the SwiGLU in between: any other pair, Q4X_PREFILL_MOE=f16 on an i-quant
//              layer, or Q4X_PREFILL_Q8=0 on a Q8_0 layer); after the last expert the ordered reduce
//              sums each token's Y rows in rank order k with the router weights (I4) and adds the
//              gated shared expert, then hc_combine.
// Grouped experts: the m2 rows are quantized to q8_1 once per layer; an expert with n tokens is
// ceil(n / 8) groups of <= 8 (token, slot) columns. A launch per column bucket (1 / 2 / 4 / 8) of
// gate_up then down takes many experts at once: the resident ones, then the queued RAM uploads in waves
// of kPrefillUploadWave, then whatever landed from the SSD since the last launch (the store is polled
// without blocking while a wave is held), so later reads keep landing while the GPU computes. Each
// output value is the single-token arithmetic of the decode path's kernels (expert_kernels.h
// exactness), whatever the grouping, the launch or the arrival order: the routed experts' rows are
// bitwise the default decode step's rows on the same m2 row, and independent of residency, chunk and
// timing. No FP16 copy of an expert is made.
//   head: hc_mix and the LM head for the last row (every row when the caller wants every logit).
// Q8_0 weights (Q4X_PREFILL_Q8=1, the default): the activations of every Q8_0 GEMM (projections, hc_mix,
// PLE, shared and routed experts, the LM head) are quantized to q8_0 blocks as llama.cpp's CPU backend
// does (vec_dot_type Q8_0; its Vulkan backend quantizes them to q8_1 the same way at ubatch 512), and
// launch_prefill_q8q8_gemm multiplies them with the weights in place (exact int8 dots, the oracle's AVX2
// / tinyBLAS float order); the routed experts' SwiGLU stays f32. Under Q4X_PREFILL_Q8 (z5) every other op
// of the batched path also takes the CPU oracle's arithmetic (llama.cpp e6d624b9a on an AVX-512 glibc 2.39
// host, checked against its instructions): the F32 router and shared-expert gate in tinyBLAS /
// ggml_vec_dot_f32 order, the router softmax and every SiLU / SwiGLU in ggml_v_expf's AVX-512 form, every
// sigmoid / softplus / FA rescale with the libm expf / log1pf (gemv::expf_glibc, log1pf_glibc), the norms
// with ggml's double sums in order, the hyper-connection, PLE and GDN ops as their ggml graph (no FMA where
// ggml has none), and dense causal attention as the tiled flash attention (T >= 64, its ubatch rule).
// Other dense weights (and Q4X_PREFILL_Q8=0) are dequantized into FP16 for hipBLAS/cuBLAS GemmEx (FP16 x
// FP16, FP32 accumulate and output); the F32-widened matrices use SGEMM, and the elementwise ops, norms,
// the GDN scan, attention and the reduce are the decode kernels on T rows. Not mirrored: RoPE's cosf /
// sinf, the sparse (QSA) attention past 2051 cells, the BF16-weight GEMMs (indexer).
//
// Expert loads go through the expert store (moe/expert_store.h) in demand batches of the union, so
// I1-I3/I5 and the exclusive tiers hold unchanged. The batches are stream batches (Q4X_PREFILL_ADMIT=0,
// the default): a 512-token chunk routes ~260 of a layer's 512 experts, ~12.5k over the model, about what
// VRAM and RAM hold together, so admitting them evicted the experts the later layers would hit (an LRU scan:
// IQ2_XS P512 read 15 GB, Box A2 Q12). A stream batch computes the resident experts in place and stages the
// rest without changing either tier (moe/expert_store.h), and its prefetches are transient. With
// Q4X_PREFILL_CPU_SHARE > 0 (Q8b) the CPU pool computes a fixed share of the non-VRAM experts few tokens
// route to, from their host bytes (CPU lane of the store: no VRAM slot, no dequant), while the GPU runs the
// rest; their rows are uploaded into Y.
// Next-layer streaming (Q4X_PREFILL_PREDICT=1, the default): right after layer l's router, layer
// l + 1's router runs on layer l's m2 rows (one SGEMM + top-k, read back with l's ids). Once layer l's
// demand reads are queued, the store prefetches the predicted experts of layer l + 1 that are in
// neither tier (most predicted tokens first, ties to the lower id, at most Q4X_PREFILL_RING_MB bytes)
// into the RAM admission part at PREFETCH priority, so the SSD reads layer l + 1 while layer l reads
// its tail and computes, and layer l + 1's dense part runs. A layer split into several demand batches
// also prefetches its later batches' misses when its first batch is issued. Prefetches only move
// experts between the SSD and the RAM admission part (I7: never VRAM membership) and every expert runs
// on the GPU, so the bits do not depend on them. Q4X_PREFILL_PREDICT=0 restores the earlier rule: when
// layer l's union covered >= 90 % of the experts, layer l + 1's experts in neither tier, ascending id
// (measured +5.4 % on a 2,333-token IQ2_XS chunk, docs/benchmarks/parity/2026-11-24-fxw2; chunks of 512
// never reach that gate: they route ~51 % of the experts per layer).
//
// Exactness. Q8_0 weights: per output the bits of K2 Avx2 on that row (the oracle's order), independent
// of the chunk; measured against the oracle per op and in KL on the KL set (z5 report). The FP16 GEMM rounds activations and weights to FP16. Either
// way prefill logits differ from the token-by-token path (measured against the llama.cpp oracle in
// docs/benchmarks/9070xt-2026-11-24-q8a: within the free-running logits rule of the parity table) and
// the batched path is used only in the default
// arithmetic. Q4X_ACT_Q8=1 (the llama.cpp parity mode), Q4X_DUMP, Q4X_TRACE and Q4X_PREFILL=0 keep the
// token-by-token prompt, so the parity gates see the decode arithmetic. With the grouped experts the
// routed rows are the decode step's (q8_1 rows, the S3/S4 kernels) and only the dense GEMMs round
// (FP16, or q8_0 activations for Q8_0 weights under Q4X_PREFILL_Q8). Repeatable run to run: every
// output row is written by one expert once, the reduce is in k order, and the union order depends
// only on the routing and the VRAM residency at the start of the layer; with the CPU share 0 no row's
// arithmetic depends on that order or on residency.
//
// Environment:
//   Q4X_PREFILL          1 (default): batched prefill in the default arithmetic; 0: token by token
//   Q4X_PREFILL_CHUNK    the largest chunk in tokens (default 512). The chunk is the longest prompt the
//                        caller announces (EngineOptions::prefill_tokens; the CLI and --bench do), at
//                        most this and the context (moe::prefill_chunk_for). It sizes the scratch the
//                        engine allocates at load, before the expert tier (0.37 GB at 512 tokens), so a
//                        short prompt leaves that VRAM to the tier. Longer prompts run in several chunks.
//   Q4X_PREFILL_RING_MB  next-layer stream budget in MB (default 1024; 0: no next-layer prefetch)
//   Q4X_PREFILL_PREDICT_MIN  the predicted stream reads only experts that many of the chunk's rows predict
//                        (default 2; a mispredicted read costs drive time the routed ones need). Timing only.
//   Q4X_PREFILL_KEEP_TOKENS  stream batches admit the experts of the chunk's last N rows like a decode step
//                        (default 2; 0 = stage every miss): decode goes on from there. Timing only.
//   Q4X_PREFILL_CANCEL   1 (default): once a layer's router ids are read, its predicted-stream reads it does not
//                        route are dropped (ExpertStore::cancel_prefetch): queued requests that fill only such
//                        experts are never read, landed ones leave the arena. 0: they are read and kept as
//                        admission entries (the rule before). Timing only, never bits.
//   Q4X_PREFILL_PREDICT  1 (default): the next-layer stream reads the experts layer l + 1's router predicts
//                        on layer l's rows; 0: the >= 90 % union rule. Timing only, never bits.
//   Q4X_PREFILL_MOE      gemv (default): grouped expert kernels on q8_1 rows where the layer's pair has them
//                        (bits of the default decode step per routed expert row); f16: the FP16
//                        dequant + GEMM path on those layers (the bits before this option; Q8_0 layers
//                        follow Q4X_PREFILL_Q8)
//   Q4X_PREFILL_CPU_SHARE  0..1 (default 0, main's ruling R1 in docs/QWEN4EXP.md): the fixed share of the
//                        non-VRAM experts routed by at most kPrefillCpuMaxTokens of a chunk's tokens that
//                        the CPU pool computes. Opt-in and approximate in the sense of the default's
//                        contract: the CPU rows use the CPU lane's arithmetic (Q8_K / Q8_0 activations), so
//                        the bits follow the VRAM residency at the layer's start (I7: repeatable only at the
//                        same residency, which the tier size and the swaps change), and on Box A2 its max KL
//                        to the CPU oracle was worse than share 0 (fxw2). Measured faster (Box A, Q8b): IQ2_XS
//                        P512 1.5x, Q8_0 P76 ~5 %. 0 = every expert on the GPU, bits independent of residency.
//   Q4X_PREFILL_Q8       1 (default): Q8_0 weights on q8_0 activations and the oracle's arithmetic for the
//                        other ops (above); 0: the FP16 GEMM for them too and the decode kernels for the
//                        rest (Q8a's arithmetic, the bits before KL8). Exact and repeatable either way.
//   Q4X_PREFILL_ADMIT    0 (default): stream batches (above); 1: the prompt's misses are admitted to the
//                        tiers like a decode step's (the rule before this option). Timing only at CPU share 0
//                        (a share's lanes follow the VRAM residency, which admission changes).
//   Q4X_PREFILL_EXACT    0 (default) / 1: chunk-invariant bits (C-set, DESIGN-v2 I6): every GEMM runs in
//                        column tiles of kPrefillExactTile tokens (a partial last tile through padded
//                        scratch), so the BLAS library sees one shape per call site whatever the chunk
//                        (it picks its kernel by shape), and the CPU share is 0 (its lanes follow the
//                        chunk's routing counts). Q4X_PREFILL_CHUNK 1 / 3 / 64 / 2048 / 8192 then give
//                        bitwise-equal logits (docs/benchmarks/parity/).
//   Q4X_PREFILL_SCORES   diagnostic (Q8c L-set): a file path; every sparse QSA layer of every chunk
//                        appends int32 {layer, p0, T, stride} then the T x stride f32 indexer scores
//                        (rows past a row's visible pools are -inf). Synchronizes; unset by default.
//   Q4X_PREFILL_DUMP     diagnostic (z5 per-op attribution): an empty directory; every chunk appends its T
//                        rows of the batched path's op outputs as f32 files named like the llama.cpp oracle
//                        dump's (tools/qwen4exp_oracle: hc_mixed-<l>[.dup1], linear_attn_qkv_mixed, z,
//                        final_output, linear_attn_out, Qcur_full, attn_gated, attn_output, ffn_moe_topk,
//                        ffn_moe_weights_norm, ffn_out, result_output), so a prompt of one chunk compares
//                        file for file. Synchronizes after each op; unset by default.

#include "q4x_attn.h"
#include "q4x_dense.h"
#include "q4x_gdn.h"
#include "q4x_hc.h"
#include "q4x_moe.h"
#include "q4x_ple.h"
#include "q4x_ple_store.h"
#include "q4x_qsa.h"
#include "q4x_verify.h"
#include "core/cpu_pool.h"
#include "core/types.h"
#include "moe/cpu_experts.h"
#include "moe/expert_kernels.h"
#include "moe/expert_store.h"
#include "moe/miss_split.h"
#include "moe/planner.h"
#include "quant/gpu/gemv.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nt::q4x {

struct PrefillOptions {
    bool   on = true;          // Q4X_PREFILL
    int    chunk = 512;        // moe::prefill_chunk_for: the prompt, at most Q4X_PREFILL_CHUNK
    size_t ring_bytes = size_t(1024) << 20;   // Q4X_PREFILL_RING_MB
    double cpu_share = 0.0;    // Q4X_PREFILL_CPU_SHARE (opt-in: its bits follow VRAM residency; R1)
    bool   exact = false;      // Q4X_PREFILL_EXACT (forces cpu_share 0)
    bool   moe_gemv = true;    // Q4X_PREFILL_MOE=gemv (grouped expert kernels where the pair has them)
    bool   predict = true;     // Q4X_PREFILL_PREDICT (router-predicted next-layer stream)
    int    predict_min = 2;    // Q4X_PREFILL_PREDICT_MIN (predicted tokens an expert needs to be prefetched)
    int    keep_tokens = 2;    // Q4X_PREFILL_KEEP_TOKENS (stream batches admit the last rows' experts)
    bool   q8 = true;          // Q4X_PREFILL_Q8
    bool   admit = false;      // Q4X_PREFILL_ADMIT (0: stream batches, the tiers keep their experts)
    bool   cancel = true;      // Q4X_PREFILL_CANCEL (drop a layer's unrouted predicted reads once it is routed)
    std::string scores_path;   // Q4X_PREFILL_SCORES (diagnostic)
    std::string dump_dir;      // Q4X_PREFILL_DUMP (diagnostic)
    static PrefillOptions from_env();
};

// Q4X_PREFILL_SCORES: appends one record (header + T x stride device scores) to path.
void prefill_dump_scores(const std::string& path, int layer, int p0, int T, int64_t stride, const float* scores,
                         cudaStream_t s);
// Q4X_PREFILL_DUMP: appends n device floats to dir/<name>[-layer][.dupocc].bin (synchronizes).
void prefill_dump_rows(const std::string& dir, const char* name, int layer, int occ, const float* dev, size_t n,
                       cudaStream_t s);
void prefill_dump_host(const std::string& dir, const char* name, int layer, int occ, const float* host, size_t n);

// Grouped experts: RAM uploads queued at a batch's start go to launches of this many experts, so the first
// launch waits for its own copies only (32 IQ2_XS experts: ~45 MB, ~1.6 ms of H2D at 28 GB/s).
constexpr size_t kPrefillUploadWave = 32;

// Q4X_PREFILL_EXACT: tokens per GEMM call (the BLAS N), whatever the chunk.
constexpr int kPrefillExactTile = 32;

// The CPU share takes only experts that at most this many of a chunk's tokens route to (Strata's
// MAXT): wider experts cost more host work and row uploads than their dequant saves the GPU.
constexpr int kPrefillCpuMaxTokens = 8;
// Expert (gate/up, down) type pairs with CPU kernels: the set of q4x_forward.cpp's cpu_expert_pair.
inline bool prefill_cpu_types(GGMLType gu, GGMLType down) {
    if (gu == GGMLType::Q8_0) return down == GGMLType::Q8_0;
    return down == GGMLType::Q2_0 && (gu == GGMLType::IQ2_S || gu == GGMLType::IQ2_XXS || gu == GGMLType::IQ1_M);
}

// ---- kernels (q4x_moe_prefill.cu); asynchronous, std::invalid_argument on bad arguments ----
// y[i] = fp16(x[i]) (round to nearest even).
void launch_prefill_to_f16(const float* x, __half* y, size_t n, cudaStream_t s);
// Weight types with an FP16 dequant: Q8_0, BF16 and quant::dequant_f16_fn's formats.
bool prefill_dequant_supported(GGMLType t);
// dst[i] = fp16(dequant(src)[i]) for i < n (whole blocks), ggml's dequantize_row arithmetic.
void launch_prefill_dequant_f16(GGMLType t, const void* src, int64_t n, __half* dst, cudaStream_t s);
// dst[r][:] = src[rows[r]][:] for r < n_rows, rows of n halves; a row index outside [0, src_rows)
// writes NaN (index assert).
void launch_prefill_gather_rows(const __half* src, int src_rows, const int32_t* rows, int n_rows, int n,
                                __half* dst, cudaStream_t s);
// h[r][j] = fp16(silu(gu[r][j]) * gu[r][ff + j]) with k_silu_glu's arithmetic.
void launch_prefill_swiglu_f16(const float* gu, int n_rows, int ff, __half* h, cudaStream_t s);
// The ordered reduce: out[t] = sum_k w[t][k] * Y[pos[t * n_used + k]] in k order (k_weighted_sum's
// arithmetic) + sh[t] * sigmoid(gl[t]) (k_shared_gate_add's). Y holds one row of `hidden` floats per
// (token, rank) pair in expert order; a pos outside [0, T * n_used) gives NaN (index assert).
// ggml (Q4X_PREFILL_Q8): the shared gate's sigmoid with the CPU oracle's libm expf (gemv::sigmoid_glibc).
void launch_prefill_moe_combine(const float* w, const float* Y, const int32_t* pos, const float* sh,
                                const float* gl, int T, int n_used, int hidden, float* out, cudaStream_t s,
                                bool ggml = false);
// Q4X_PREFILL_Q8: the hyper-connection ops in the CPU oracle's arithmetic (q4x_hc.h launch_hc_rmsnorm,
// launch_hc_split, launch_hc_gated_mean, launch_hc_combine on T rows; q4x_moe_prefill.cu documents each).
void launch_prefill_hc_rmsnorm_ggml(const float* X, const float* norm, float* xn, int n_embd, int hc, int n_tokens,
                                    float eps, cudaStream_t s);
void launch_prefill_hc_split_ggml(float* li, float* lo, float* inject, int lr, int hc, int n_tokens, cudaStream_t s);
void launch_prefill_hc_gated_mean_ggml(const float* xn, const float* gate, float* mixed, int n_embd, int hc,
                                       int n_tokens, cudaStream_t s);
void launch_prefill_hc_combine_ggml(float* X, const float* b, const float* inject, int n_embd, int hc, int n_tokens,
                                    cudaStream_t s);
// Q4X_PREFILL_Q8 and T >= 64: launch_attn_prefill (dense causal, gated) as the CPU oracle's tiled flash
// attention (q4x_moe_prefill.cu k_attn_prefill_ggml).
void launch_prefill_attn_ggml(const AttnShape& shape, const float* q, const float* gate, AttnKvCache cache, int n_past,
                              int T, float* out, cudaStream_t s);
// Q4X_PREFILL_Q8: launch_ple_gate_norm + launch_ple_conv_add (no conv_out) in the CPU oracle's arithmetic.
void launch_prefill_ple_ggml(float* X, const float* key, const float* value, const PleWeights& w, const PleDims& d,
                             int n_tokens, float* gate, float* gated, float* normed, float* conv_state,
                             cudaStream_t s, float* conv_out = nullptr);

// Q4X_PREFILL_Q8: y[j * ldy + r] = W[r] . q8 row tok[j] (tok null: row j) for j < T, r < rows, with
// K2's Avx2 order per output (launch_q8q8_gemv(Avx2)'s bits on that column, whatever T). W: rows x cols
// Q8_0 (2-byte aligned), a: n_act quantized rows of cols (launch_q8_act_quantize over n_act * cols);
// a tok entry outside [0, n_act) writes a NaN column (index assert). ldy 0 = rows.
void launch_prefill_q8q8_gemm(const uint8_t* W, int rows, int cols, Q8Act a, const int32_t* tok, int n_act, int T,
                              float* y, int ldy, cudaStream_t s);
// Q4X_PREFILL_Q8: y[t * ldy + r] = W[r] . x[t] for t < T, r < rows (F32 W rows of cols, cols % 64 == 0) in
// the float order the llama.cpp CPU oracle's mul_mat gives an F32 weight at a ubatch of n_rule tokens:
// llamafile's AVX-512 tinyBLAS (16 fma chains, _mm512_reduce_add_ps) when rows % 4 == 0 and n_rule >= 2,
// else ggml_vec_dot_f32 (64 chains, GGML_F32x16_REDUCE). Bits independent of T and of the tile.
void launch_prefill_f32_gemm_ggml(const float* W, int rows, int cols, const float* x, int T, int n_rule, float* y,
                                  int ldy, cudaStream_t s);
// Q4X_PREFILL_Q8: h[i] = silu(g[i]) * u[i] over rows of `row` entries (n % row == 0) as the CPU oracle's
// ggml_vec_swiglu_f32 on an AVX-512 host (ggml_v_expf on each row's 16-wide runs, expf on its tail).
void launch_prefill_swiglu_ggml(const float* g, const float* u, float* h, size_t n, int row, cudaStream_t s);

// ---- FP16 / F32 GEMM over token rows (q4x_prefill.cpp, hipBLAS / cuBLAS called directly) ----
// All matrices in ggml layout (rows of `cols` weights); activations and outputs token-major:
// y[t * ldy + r] = sum_c W[r][c] * x[t][c] for t < T, r < rows.
class PrefillGemm {
public:
    // wh: FP16 weight scratch of wh_n halves; xh: FP16 activation scratch of xh_n halves.
    // tile > 0 (Q4X_PREFILL_EXACT): calls of exactly `tile` tokens; a partial last tile copies its
    // input rows into xpad (xpad_bytes) and its output through ypad (ypad_n floats, tile x ldy).
    PrefillGemm(cudaStream_t s, __half* wh, size_t wh_n, __half* xh, size_t xh_n, int tile = 0,
                void* xpad = nullptr, size_t xpad_bytes = 0, float* ypad = nullptr, size_t ypad_n = 0);
    ~PrefillGemm();
    PrefillGemm(const PrefillGemm&) = delete;
    PrefillGemm& operator=(const PrefillGemm&) = delete;
    // Dense weight of any prefill_dequant_supported type: dequantized into wh, x converted into xh.
    void dense(const DenseW& W, const float* x, float* y, int rows, int cols, int T, int ldy = 0);
    // FP16 weight and FP16 activations already in place.
    void f16(const __half* W, const __half* x, float* y, int rows, int cols, int T, int ldy = 0);
    // F32 weight and activations (SGEMM).
    void f32(const float* W, const float* x, float* y, int rows, int cols, int T, int ldy = 0);

private:
    void f16_call(const __half* W, const __half* x, float* y, int rows, int cols, int T, int ldy);
    void f32_call(const float* W, const float* x, float* y, int rows, int cols, int T, int ldy);
    template <class X, class Call>
    void tiled(const X* x, float* y, int rows, int cols, int T, int ldy, Call call);
    cudaStream_t s_;
    void* h_ = nullptr;
    __half *wh_, *xh_;
    size_t wh_n_, xh_n_;
    int tile_ = 0;
    void* xpad_ = nullptr;
    size_t xpad_bytes_ = 0;
    float* ypad_ = nullptr;
    size_t ypad_n_ = 0;
};

// Device and pinned buffers of one chunk of C tokens (prefill_alloc).
struct PrefillState {
    PrefillOptions opt;
    int C = 0;
    float *X = nullptr, *emb = nullptr, *m = nullptr, *m2 = nullptr, *y = nullptr, *ffn = nullptr, *sh = nullptr;
    float *inj = nullptr, *inj2 = nullptr, *hcs_base = nullptr, *mix = nullptr;
    HcMixScratch hcs;
    PleScratch ples;
    // mixer views into mix (a layer is GDN or attention; PLE runs before either)
    float *qkv = nullptr, *z = nullptr, *beta = nullptr, *alpha = nullptr, *conv_out = nullptr, *gdn_out = nullptr;
    float *qf = nullptr, *kr = nullptr, *vr = nullptr, *q_out = nullptr, *gate_out = nullptr, *k_out = nullptr,
          *attn_o = nullptr, *kidx = nullptr, *qidx = nullptr;
    float *rlog = nullptr, *ew = nullptr, *sg = nullptr, *su = nullptr, *shh = nullptr, *gl = nullptr;
    float *scores = nullptr, *gu = nullptr, *ye = nullptr;
    int64_t score_cap = 0;
    int32_t *eids = nullptr, *cells = nullptr, *n_sel = nullptr, *pos4 = nullptr, *rows_d = nullptr,
            *pos_d = nullptr;
    uint8_t *ple_rows_d = nullptr, *tok_d = nullptr;
    __half *m2h = nullptr, *xe = nullptr, *hh = nullptr;
    // Expert weight ring: kRing FP16 slots of gate|up|down. Expert i is dequantized on dq (the copy of
    // its VRAM slot is waited for there) into slot i % kRing while the GEMMs of expert i - 1 run on the
    // compute stream; deq[j] orders slot j's GEMMs after its dequant, freed[j] the next dequant after them.
    static constexpr int kRing = 3;
    __half* ewr[kRing] = {};
    cudaStream_t dq = nullptr;
    cudaEvent_t deq[kRing] = {}, freed[kRing] = {};
    unsigned ring_i = 0;
    // pinned
    int32_t *h_eids = nullptr, *h_pos4 = nullptr, *h_rows = nullptr, *h_pos = nullptr;
    float* h_emb = nullptr;
    uint8_t *h_ple_rows = nullptr, *h_tok = nullptr;
    std::unique_ptr<PrefillGemm> gemm;
    cudaEvent_t ids_ready = nullptr;   // the router ids' D2H landed (the host waits on it, not the stream)
    // Grouped experts (Q4X_PREFILL_MOE=gemv): per layer its kernels (!ok(): the FP16 path), the m2 rows in
    // q8_1 (xq), h of every (token, rank) pair at its Y position (hx, C * n_used x ff), the groups of the
    // layer's launches (pinned grp_h, device grp_d, C * n_used each: an expert of n tokens takes
    // ceil(n / 8) <= n of them).
    std::vector<moe::ExpertKernels> xk;
    void* xq = nullptr;
    float* hx = nullptr;
    moe::ExpertGroup *grp_h = nullptr, *grp_d = nullptr;
    // Next-layer prediction (Q4X_PREFILL_PREDICT): layer l + 1's ids on layer l's rows (eids2 / ew2 device,
    // h_eids2 pinned), read back behind l's ids (pred_ready).
    int32_t *eids2 = nullptr, *h_eids2 = nullptr;
    float* ew2 = nullptr;
    cudaEvent_t pred_ready = nullptr;
    size_t dev_bytes = 0;
    // CPU share (Q4X_PREFILL_CPU_SHARE > 0): the layer's MoE input rows (h_x, C x hidden) and the CPU
    // experts' output rows at their Y positions (h_y, C * n_used x hidden), pinned; the pool and the
    // lane are made at the first chunk (the engine's own pool when its decode lane has one).
    float *h_x = nullptr, *h_y = nullptr;
    // Q4X_PREFILL_Q8: q8_0 activation rows (q8s / q8d: a GEMM's input, up to C rows of the widest; q8m /
    // q8md: the layer's MoE input m2, read by every routed expert) and the experts' f32 SwiGLU rows (hf)
    int8_t *q8s = nullptr, *q8m = nullptr;
    float *q8d = nullptr, *q8md = nullptr, *hf = nullptr;
    float *rope_cs = nullptr, *h_rope_cs = nullptr;   // Q4X_PREFILL_Q8: the chunk's RoPE cos / sin (host libm)
    size_t q8_cols = 0;   // q8s holds C rows of this many columns
    std::unique_ptr<CpuPool> own_pool;
    std::unique_ptr<moe::CpuExperts> cpux;
    PrefillState() = default;
    PrefillState(const PrefillState&) = delete;
    PrefillState& operator=(const PrefillState&) = delete;
    ~PrefillState() {
        if (ids_ready) (void)cudaEventDestroy(ids_ready);
        if (pred_ready) (void)cudaEventDestroy(pred_ready);
        for (int j = 0; j < kRing; ++j) {
            if (deq[j]) (void)cudaEventDestroy(deq[j]);
            if (freed[j]) (void)cudaEventDestroy(freed[j]);
        }
        if (dq) (void)cudaStreamDestroy(dq);
    }
};

namespace prefill_detail {

using PClock = std::chrono::steady_clock;
inline double secs(PClock::time_point t0) { return std::chrono::duration<double>(PClock::now() - t0).count(); }

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen4exp prefill: ") + what + ": " + cudaGetErrorString(e));
}

// A dense GEMM over T rows: a Q8_0 weight under Q4X_PREFILL_Q8 takes x quantized to q8_0 blocks (the
// llama.cpp CPU oracle's activations, K2's X86 rounding) and launch_prefill_q8q8_gemm; any other weight
// (or Q4X_PREFILL_Q8=0) the FP16 GEMM.
inline void dense(PrefillState& P, cudaStream_t s, const DenseW& W, const float* x, float* y, int rows, int cols,
                  int T, int ldy = 0) {
    if (W.type == GGMLType::F32) {   // srv: small F32 matrices (hc inject, ssm_alpha/beta) as K3 columns
        for (int t = 0; t < T; t += 8)   // K3 takes 1..8 columns
            launch_f32_gemv_cols(static_cast<const float*>(W.w), x + (size_t)t * cols, y + (size_t)t * (ldy ? ldy : rows),
                                 rows, cols, std::min(8, T - t), ldy, s);
        return;
    }
    if (!P.opt.q8 || W.type != GGMLType::Q8_0) return P.gemm->dense(W, x, y, rows, cols, T, ldy);
    if (T <= 0) return;
    if ((size_t)T * cols > (size_t)P.C * P.q8_cols) throw std::logic_error("qwen4exp: prefill q8 scratch");
    launch_q8_act_quantize(x, T * cols, P.q8s, P.q8d, ActQ8Round::X86, s);
    launch_prefill_q8q8_gemm(static_cast<const uint8_t*>(W.w), rows, cols, Q8Act{P.q8s, P.q8d}, nullptr, T, T, y, ldy, s);
}

// hc_mix (q4x_hc.h launch_hc_mix) for T rows with the projections as GEMMs.
template <class E>
void hc_mix(E& I, PrefillState& P, const float* X, const HcMixWeights& w, int T, float* mixed, float* inj) {
    const HcDims& d = I.hd;
    const int hd = d.hc * d.n_embd, lr = d.low_rank, hc = d.hc, li = lr + hc;
    if (P.opt.q8)
        launch_prefill_hc_rmsnorm_ggml(X, w.norm, P.hcs.xn, d.n_embd, hc, T, d.eps, I.s);
    else
        launch_hc_rmsnorm(X, w.norm, P.hcs.xn, d.n_embd, hc, T, d.eps, I.s);
    // Q4X_HC_Q8 (inject_bf16 marks its mixers): down/up are Q8_0 copies of BF16 weights with f32 activations in
    // decode, so they take the FP16 GEMM as the BF16 mixer they replace; the q8_0-activation GEMM is the oracle's
    // arithmetic for a Q8_0 file and would round the activations as well (KL set vs the CPU oracle: 0.0147 through
    // it, 0.0086 through the FP16 GEMM; Vulkan 0.0095).
    auto mix_dense = [&](const DenseW& W, const float* x, float* y, int rows, int cols, int ldy) {
        if (w.inject_bf16) P.gemm->dense(W, x, y, rows, cols, T, ldy);
        else dense(P, I.s, W, x, y, rows, cols, T, ldy);
    };
    if (w.down_inject) {
        mix_dense(DenseW{w.down_inject, w.type}, P.hcs.xn, P.hcs.li, li, hd, li);
    } else {
        mix_dense(DenseW{w.down, w.type}, P.hcs.xn, P.hcs.li, lr, hd, li);
        // Q4X_HC_Q8 keeps the separate inject rows BF16 (HcMixWeights::inject_bf16), as hc_mix_from_xn; a file with
        // its own inject type (UD-Q4_K_XL) reads them in that type (inj_type())
        if (inj) mix_dense(DenseW{w.inject, w.inj_type()}, P.hcs.xn, P.hcs.li + lr, hc, hd, li);
    }
    if (P.opt.q8)
        launch_prefill_hc_split_ggml(P.hcs.li, P.hcs.lo, inj, lr, hc, T, I.s);
    else
        launch_hc_split(P.hcs.li, P.hcs.lo, inj, lr, hc, T, I.s);
    mix_dense(DenseW{w.up, w.type}, P.hcs.lo, P.hcs.gate, hd, lr, 0);
    if (P.opt.q8)
        launch_prefill_hc_gated_mean_ggml(P.hcs.xn, P.hcs.gate, mixed, d.n_embd, hc, T, I.s);
    else
        launch_hc_gated_mean(P.hcs.xn, P.hcs.gate, mixed, d.n_embd, hc, T, I.s);
}

} // namespace prefill_detail

// Allocates the chunk buffers with the engine's allocators (counted in its VRAM / pinned totals).
// Called at load before the expert tier, so the tier is sized with them in place. Returns null when
// Q4X_PREFILL=0.
template <class E>
std::unique_ptr<PrefillState> prefill_alloc(E& I) {
    auto P = std::make_unique<PrefillState>();
    P->opt = PrefillOptions::from_env();
    if (!P->opt.on) return nullptr;
    P->opt.chunk = moe::prefill_chunk_for(I.opt.plan, I.opt.prefill_tokens, I.opt.ctx);
    const auto& cfg = I.cfg;
    const size_t before = I.dev_bytes;
    const size_t C = (size_t)P->opt.chunk;
    P->C = P->opt.chunk;
    const int H = cfg.hidden, HD = cfg.hc_mult * cfg.hidden, lr = cfg.hc_low_rank, hc = cfg.hc_mult;
    const int nq = cfg.n_head * cfg.head_dim_k, nkv = cfg.n_head_kv * cfg.head_dim_k;
    const int idh = cfg.indexer_head_dim, idn = cfg.indexer_n_head * cfg.indexer_head_dim;
    const int ff = cfg.n_ff_exp, ffs = cfg.n_ff_shexp, nu = cfg.n_expert_used, ed = I.pd.emb_dim();
    for (int l = 0; l < cfg.n_layers; ++l) {
        const auto& w = I.L[l];
        if (!prefill_dequant_supported(w.gu_type) || !prefill_dequant_supported(w.down_type) ||
            !prefill_dequant_supported(w.hc_attn.type) || !prefill_dequant_supported(w.hc_ffn.type) ||
            !prefill_dequant_supported(w.sh_gate.type) || (w.ple && !prefill_dequant_supported(w.plew.type)) ||
            (w.recr ? !prefill_dequant_supported(w.qkv.type) || !prefill_dequant_supported(w.ssm_out.type)
                    : !prefill_dequant_supported(w.wq.type) || !prefill_dequant_supported(w.wo.type)))
            throw std::runtime_error("qwen4exp: blk." + std::to_string(l) +
                                     " has a weight type without an FP16 dequant; set Q4X_PREFILL=0");
    }
    // Routed experts per layer: grouped kernels where the layer's pair has them (the decode path's choice,
    // init_lanes), else the q8_0 path for a Q8_0 pair under Q4X_PREFILL_Q8, else the FP16 path.
    // Q4X_PREFILL_Q8: Q8_0 weights skip the FP16 GEMM, so its scratch is allocated only when another
    // dense weight type (f16_dense) or another layer's experts (any_f16) need it.
    const bool q8 = P->opt.q8;
    P->xk.assign(cfg.n_layers, moe::ExpertKernels{});
    bool any_f16 = false, any_gemv = false, any_q8x = false, f16_dense = !q8;
    for (int l = 0; l < cfg.n_layers; ++l) {
        const auto& w = I.L[l];
        if (P->opt.moe_gemv && w.gu_type != GGMLType::Q8_0)
            P->xk[l] = moe::expert_kernels(w.gu_type, w.down_type, false, moe::ExpertAct::Q8_1);
        if (!moe::expert_down_f32h_supported(P->xk[l], moe::ExpertDims{cfg.hidden, cfg.n_ff_exp}))
            P->xk[l] = moe::ExpertKernels{};   // the down stage quantizes h in LDS (ff <= 1024)
        const bool q8x = q8 && w.gu_type == GGMLType::Q8_0 && w.down_type == GGMLType::Q8_0;
        (P->xk[l].ok() ? any_gemv : q8x ? any_q8x : any_f16) = true;
        if (!q8) continue;
        const GGMLType dt[] = {w.hc_attn.type, w.hc_ffn.type, w.sh_gate.type, w.sh_up.type, w.sh_down.type,
                               w.ple ? w.plew.type : GGMLType::Q8_0, w.recr ? w.qkv.type : w.wq.type,
                               w.recr ? w.zgate.type : w.wk.type, w.recr ? w.beta.type : w.wv.type,
                               w.recr ? w.alpha.type : w.wo.type, w.recr ? w.ssm_out.type : GGMLType::Q8_0};
        for (GGMLType t : dt) f16_dense = f16_dense || t != GGMLType::Q8_0;
        f16_dense = f16_dense || w.hc_attn.inject_bf16 || w.hc_ffn.inject_bf16;   // Q4X_HC_Q8's BF16 inject rows
    }
    P->X = I.template dalloc<float>(C * HD);
    P->emb = I.template dalloc<float>(C * H);
    P->m = I.template dalloc<float>(C * H);
    P->m2 = I.template dalloc<float>(C * H);
    P->y = I.template dalloc<float>(C * H);
    P->ffn = I.template dalloc<float>(C * H);
    P->sh = I.template dalloc<float>(C * H);
    P->inj = I.template dalloc<float>(C * hc);
    P->inj2 = I.template dalloc<float>(C * hc);
    P->hcs_base = I.template dalloc<float>(hc_mix_scratch_floats(I.hd, (int)C));
    P->hcs = hc_mix_scratch_from(P->hcs_base, I.hd, (int)C);
    const size_t gdn_n = C * (2 * (size_t)cfg.gdn_conv_dim + 2 * (size_t)cfg.gdn_value_dim + 2 * (size_t)cfg.ssm_dt_rank);
    const size_t att_n = C * (2 * (size_t)nq + 3 * (size_t)nkv + 3 * (size_t)nq + idh + idn);
    const size_t ple_n = ple_scratch_floats(I.pd, (int)C);
    P->mix = I.template dalloc<float>(std::max({gdn_n, att_n, ple_n}));
    P->ples = ple_scratch_from(P->mix, I.pd, (int)C);
    float* q = P->mix;
    auto take = [&](size_t n) { float* r = q; q += n; return r; };
    P->qkv = take(C * cfg.gdn_conv_dim);
    P->z = take(C * cfg.gdn_value_dim);
    P->beta = take(C * cfg.ssm_dt_rank);
    P->alpha = take(C * cfg.ssm_dt_rank);
    P->conv_out = take(C * cfg.gdn_conv_dim);
    P->gdn_out = take(C * cfg.gdn_value_dim);
    q = P->mix;
    P->qf = take(C * 2 * nq);
    P->kr = take(C * nkv);
    P->vr = take(C * nkv);
    P->q_out = take(C * nq);
    P->gate_out = take(C * nq);
    P->k_out = take(C * nkv);
    P->attn_o = take(C * nq);
    P->kidx = take(C * idh);
    P->qidx = take(C * idn);
    P->rlog = I.template dalloc<float>(C * cfg.n_expert);
    P->ew = I.template dalloc<float>(C * nu);
    P->eids = I.template dalloc<int32_t>(C * nu);
    P->sg = I.template dalloc<float>(C * ffs);
    P->su = I.template dalloc<float>(C * ffs);
    P->shh = I.template dalloc<float>(C * ffs);
    P->gl = I.template dalloc<float>(C);
    P->score_cap = (int64_t)C * (qsa_visible_pools((int64_t)I.opt.ctx - 1, I.qshape.kpool) + 1);
    P->scores = I.template dalloc<float>((size_t)P->score_cap, false);
    P->cells = I.template dalloc<int32_t>(C * qsa_max_sel(I.qshape), false);
    P->n_sel = I.template dalloc<int32_t>(C);
    P->pos4 = I.template dalloc<int32_t>(4 * C);
    P->rows_d = I.template dalloc<int32_t>(C * nu);
    P->pos_d = I.template dalloc<int32_t>(C * nu);
    P->ple_rows_d = I.template dalloc<uint8_t>(C * I.pd.n_heads * I.pd.row_bytes(), false);
    if (I.tok_type != GGMLType::Q8_0) P->tok_d = I.template dalloc<uint8_t>(C * I.tok_row_bytes, false);
    P->ye = I.template dalloc<float>(C * nu * H, false);
    if (any_f16 || any_q8x) P->gu = I.template dalloc<float>(C * 2 * ff, false);   // gate|up rows (both paths)
    if (any_f16) {   // the FP16 expert path: gathered FP16 rows, the dequant ring, its GEMM scratch
        P->m2h = I.template dalloc<__half>(C * H, false);
        P->xe = I.template dalloc<__half>(C * nu * H, false);
        P->hh = I.template dalloc<__half>(C * ff, false);
        for (int j = 0; j < PrefillState::kRing; ++j) {
            P->ewr[j] = I.template dalloc<__half>((size_t)3 * ff * H, false);
            prefill_detail::ck(cudaEventCreateWithFlags(&P->deq[j], cudaEventDisableTiming), "cudaEventCreate");
            prefill_detail::ck(cudaEventCreateWithFlags(&P->freed[j], cudaEventDisableTiming), "cudaEventCreate");
            prefill_detail::ck(cudaEventRecord(P->freed[j], I.s), "cudaEventRecord");
        }
        prefill_detail::ck(cudaStreamCreateWithFlags(&P->dq, cudaStreamNonBlocking), "cudaStreamCreate");
    }
    if (any_gemv) {
        P->xq = I.template dalloc<uint8_t>(C * (H / quant::kQ8_1BlockElems) * quant::kQ8_1BlockBytes, false);
        P->hx = I.template dalloc<float>(C * nu * ff, false);
        P->grp_h = I.template halloc<moe::ExpertGroup>(C * nu);
        P->grp_d = I.template dalloc<moe::ExpertGroup>(C * nu, false);
    }
    if (P->opt.predict) {
        P->eids2 = I.template dalloc<int32_t>(C * nu, false);
        P->ew2 = I.template dalloc<float>(C * nu, false);
        P->h_eids2 = I.template halloc<int32_t>(C * nu);
        prefill_detail::ck(cudaEventCreateWithFlags(&P->pred_ready, cudaEventDisableTiming), "cudaEventCreate");
    }
    // FP16 scratch for the largest dense weight and the widest activation rows.
    const size_t wmax = std::max({(size_t)(lr + hc) * HD, (size_t)HD * lr, (size_t)cfg.gdn_conv_dim * H,
                                  (size_t)cfg.gdn_value_dim * H, (size_t)2 * nq * H, (size_t)nq * H, (size_t)ffs * H,
                                  (size_t)HD * ed, (size_t)H * ed});
    const size_t xmax = C * std::max({(size_t)HD, (size_t)cfg.gdn_value_dim, (size_t)nq, (size_t)ffs, (size_t)ed, (size_t)H});
    __half* wh = f16_dense ? I.template dalloc<__half>(wmax, false) : nullptr;
    __half* xh = f16_dense ? I.template dalloc<__half>(xmax, false) : nullptr;
    if (q8) {   // q8s: the widest GEMM input (and the experts' SwiGLU rows, ff <= HD)
        P->q8_cols = std::max({(size_t)HD, (size_t)cfg.gdn_value_dim, (size_t)nq, (size_t)ffs, (size_t)ed, (size_t)H,
                               (size_t)ff, (size_t)lr});
        P->q8s = I.template dalloc<int8_t>(C * P->q8_cols, false);
        P->q8d = I.template dalloc<float>(C * P->q8_cols / 32, false);
        P->q8m = I.template dalloc<int8_t>(C * H, false);
        P->q8md = I.template dalloc<float>(C * H / 32, false);
        P->hf = I.template dalloc<float>(C * ff, false);
        P->rope_cs = I.template dalloc<float>(C * (size_t)I.ashape.n_rot, false);
        P->h_rope_cs = I.template halloc<float>(C * (size_t)I.ashape.n_rot);
    }
    const size_t wh_n = f16_dense ? wmax : 0, xh_n = f16_dense ? xmax : 0;
    if (P->opt.exact) {   // one partial tile: input rows of the widest GEMM, output tile x the widest ldy
        const int tile = kPrefillExactTile;
        const size_t cmax = std::max({(size_t)HD, (size_t)lr, (size_t)H, (size_t)cfg.gdn_value_dim, (size_t)nq, (size_t)ffs,
                                      (size_t)ff, (size_t)ed});
        const size_t rmax = std::max({(size_t)HD, (size_t)(lr + hc), (size_t)cfg.gdn_conv_dim, (size_t)cfg.gdn_value_dim,
                                      (size_t)2 * nq, (size_t)idn, (size_t)cfg.n_expert, (size_t)ffs, (size_t)2 * ff,
                                      (size_t)H, (size_t)I.pd.hc_dim()});
        float* xpad = I.template dalloc<float>(tile * cmax, false);
        float* ypad = I.template dalloc<float>(tile * rmax, false);
        P->gemm = std::make_unique<PrefillGemm>(I.s, wh, wh_n, xh, xh_n, tile, xpad, tile * cmax * sizeof(float), ypad,
                                                tile * rmax);
    } else {
        P->gemm = std::make_unique<PrefillGemm>(I.s, wh, wh_n, xh, xh_n);
    }
    P->h_eids = I.template halloc<int32_t>(C * nu);
    P->h_pos4 = I.template halloc<int32_t>(4 * C);
    P->h_rows = I.template halloc<int32_t>(C * nu);
    P->h_pos = I.template halloc<int32_t>(C * nu);
    prefill_detail::ck(cudaEventCreateWithFlags(&P->ids_ready, cudaEventDisableTiming), "cudaEventCreate");
    P->h_emb = I.template halloc<float>(C * H);
    P->h_ple_rows = I.template halloc<uint8_t>(C * I.pd.n_heads * I.pd.row_bytes() + 64);
    if (I.tok_type != GGMLType::Q8_0) P->h_tok = I.template halloc<uint8_t>(C * I.tok_row_bytes);
    if (P->opt.cpu_share > 0) {
        P->h_x = I.template halloc<float>(C * H);
        P->h_y = I.template halloc<float>(C * nu * H);
    }
    P->dev_bytes = I.dev_bytes - before;
    if (I.opt.verbose)
        fprintf(stderr, "qwen4exp: prefill: chunk %d tokens (prompt %d, at most %d), %.2f GB of device scratch, "
                        "next-layer stream %.0f MB (%s), CPU share %.2f of the non-VRAM experts of <= %d tokens, exact %d, "
                        "routed experts on%s%s%s, q8 %d (FP16 dense scratch %d), admit %d, keep %d, predict-min %d, "
                        "cancel %d (Q4X_PREFILL_CHUNK, Q4X_PREFILL_RING_MB, Q4X_PREFILL_PREDICT, Q4X_PREFILL_CPU_SHARE, "
                        "Q4X_PREFILL_EXACT, Q4X_PREFILL_MOE, Q4X_PREFILL_Q8, Q4X_PREFILL_ADMIT, Q4X_PREFILL_KEEP_TOKENS, "
                        "Q4X_PREFILL_PREDICT_MIN, Q4X_PREFILL_CANCEL)\n",
                P->C, I.opt.prefill_tokens,
                I.opt.plan.prefill_chunk > 0 ? I.opt.plan.prefill_chunk : moe::kPrefillChunkMax, P->dev_bytes / 1e9,
                P->opt.ring_bytes / 1048576.0, P->opt.predict ? "router-predicted" : ">= 90 % union rule",
                P->opt.cpu_share, kPrefillCpuMaxTokens, (int)P->opt.exact, any_gemv ? " grouped kernels" : "",
                any_q8x ? " q8_0 GEMMs" : "", any_f16 ? " FP16 GEMMs" : "", (int)q8, (int)f16_dense,
                (int)P->opt.admit, P->opt.keep_tokens, P->opt.predict_min, (int)P->opt.cancel);
    return P;
}

// Whether prefill_run takes the batched path (otherwise it feeds the tokens to step()).
template <class E>
bool prefill_batched(const E& I) {
    return I.pfill && !I.act.enabled && !I.dumper.on && !I.trace;
}

// One chunk of T <= C tokens at position I.n_past; advances n_past. When logits_all is non-null the
// LM head runs for every row and row t's logits go to logits_all + t * vocab (host).
template <class E>
void prefill_chunk(E& I, const int32_t* ids, int T, float* logits_all) {
    using namespace prefill_detail;
    PrefillState& P = *I.pfill;
    const auto t0 = PClock::now();
    const auto& cfg = I.cfg;
    const cudaStream_t s = I.s;
    const int H = cfg.hidden, HD = cfg.hc_mult * cfg.hidden, hc = cfg.hc_mult, NL = cfg.n_layers;
    const int nq = cfg.n_head * cfg.head_dim_k, nkv = cfg.n_head_kv * cfg.head_dim_k;
    const int ff = cfg.n_ff_exp, ffs = cfg.n_ff_shexp, nu = I.n_used, NE = cfg.n_expert;
    const int p0 = I.n_past;
    // the oracle ubatch the F32 GEMM order follows: the chunk, or the exact mode's fixed tile (chunk-invariant)
    const int n_rule = P.opt.exact ? kPrefillExactTile : T;
    const bool dumping = !P.opt.dump_dir.empty();
    auto D = [&](const char* name, int l, int occ, const float* dev, size_t per_row) {
        if (dumping) prefill_dump_rows(P.opt.dump_dir, name, l, occ, dev, (size_t)T * per_row, s);
    };
    // columns [c0, c0 + n) of T rows of `stride` floats (the oracle's views, e.g. q_conv_predelta)
    auto Dcols = [&](const char* name, int l, const float* dev, size_t stride, size_t c0, size_t n) {
        if (!dumping) return;
        std::vector<float> h((size_t)T * stride), o((size_t)T * n);
        ck(cudaMemcpyAsync(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "dump D2H");
        ck(cudaStreamSynchronize(s), "dump sync");
        for (int t = 0; t < T; ++t) std::memcpy(&o[(size_t)t * n], &h[(size_t)t * stride + c0], n * sizeof(float));
        prefill_dump_host(P.opt.dump_dir, name, l, 0, o.data(), o.size());
    };
    // Q4X_PREFILL_TRACE (diagnostic): per layer host marks (steady_clock) and GPU stream marks (events),
    // printed after the chunk. Synchronizes once at the chunk start; timing only.
    static const bool ptrace = [] {
        const char* v = std::getenv("Q4X_PREFILL_TRACE");
        return v && *v && *v != '0';
    }();
    struct TraceMarks { PClock::time_point l0, r, b, w, e; cudaEvent_t g0 = nullptr, gd = nullptr, ge = nullptr; };
    std::vector<TraceMarks> tm(ptrace ? (size_t)NL : 0);
    std::vector<int32_t> pf_next;   // the predicted stream's reads for the next layer
    std::vector<std::string> tunion(ptrace ? (size_t)NL : 0);   // per layer: <expert><V|P|R|N><tokens> ...
    size_t pf_used = 0, pf_total = 0;
    cudaEvent_t g_start = nullptr;
    auto ev = [&](cudaEvent_t& e) {
        ck(cudaEventCreate(&e), "cudaEventCreate (trace)");
        ck(cudaEventRecord(e, s), "cudaEventRecord (trace)");
    };
    PClock::time_point t_start = t0;
    if (ptrace) {
        ck(cudaStreamSynchronize(s), "trace sync");
        t_start = PClock::now();
        ev(g_start);
    }
    RouterParams rp = I.rp;   // Q4X_PREFILL_Q8: the softmax of ggml_vec_soft_max_f32's AVX-512 branch
    rp.ggml_avx512 = P.opt.q8;
    if (T < 1 || T > P.C) throw std::logic_error("qwen4exp: prefill chunk size");
    if (I.win.T > 0) throw std::logic_error("qwen4exp: prefill while a verify window is open");
    if (p0 + T > I.opt.ctx) throw std::runtime_error("qwen4exp: context full");
    for (int t = 0; t < T; ++t)
        if (ids[t] < 0 || ids[t] >= cfg.vocab_size) throw std::runtime_error("qwen4exp: token id out of range");

    // ---- host inputs: PLE rows, embeddings, positions ----
    {
        const auto tp = PClock::now();
        const int nh = I.pd.n_heads;
        std::vector<int32_t> rows32((size_t)T * nh);
        I.hasher->hash(ids, T, rows32.data());
        std::vector<uint64_t> rows64(rows32.size());
        for (size_t i = 0; i < rows32.size(); ++i) rows64[i] = (uint64_t)(uint32_t)rows32[i];
        const PleBatchStats bs = I.ple_store->fetch_rows(rows64.data(), rows64.size(), P.h_ple_rows);
        I.st.ple_rows += bs.rows;
        I.st.ple_lru_hits += bs.lru_hits;
        I.st.ple_seconds += secs(tp);
    }
    for (int t = 0; t < T; ++t) {
        const uint8_t* row = I.tok_embd_host + (size_t)ids[t] * I.tok_row_bytes;
        if (I.tok_type != GGMLType::Q8_0) {
            std::memcpy(P.h_tok + (size_t)t * I.tok_row_bytes, row, I.tok_row_bytes);
            continue;
        }
        float* e = P.h_emb + (size_t)t * H;
        for (int b = 0; b < H / 32; ++b) {   // ggml dequantize_row_q8_0, as step()
            const uint8_t* blk = row + (size_t)b * 34;
            uint16_t dbits;
            std::memcpy(&dbits, blk, 2);
            const float d = fp16_to_fp32_host(dbits);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) e[b * 32 + j] = (float)qs[j] * d;
        }
    }
    {
        std::vector<int32_t> pos(T);
        for (int t = 0; t < T; ++t) pos[t] = p0 + t;
        attn_text_positions(pos.data(), T, P.h_pos4);
    }
    ck(cudaMemcpyAsync(P.pos4, P.h_pos4, 4 * (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, s), "pos H2D");
    if (P.rope_cs) {   // the oracle's cosf / sinf come from the host libm: one table per chunk for every layer
        attn_rope_theta_table(I.ashape, P.h_pos4, T, P.h_rope_cs);
        ck(cudaMemcpyAsync(P.rope_cs, P.h_rope_cs, (size_t)T * I.ashape.n_rot * sizeof(float), cudaMemcpyHostToDevice,
                           s),
           "RoPE table H2D");
    }
    if (I.tok_type != GGMLType::Q8_0) {
        ck(cudaMemcpyAsync(P.tok_d, P.h_tok, (size_t)T * I.tok_row_bytes, cudaMemcpyHostToDevice, s), "embd rows H2D");
        launch_dequant_rows_f32(I.tok_type, P.tok_d, (int64_t)T * H, 1.0f, P.emb, s);
    } else {
        ck(cudaMemcpyAsync(P.emb, P.h_emb, (size_t)T * H * sizeof(float), cudaMemcpyHostToDevice, s), "embd H2D");
    }
    ck(cudaMemcpyAsync(P.ple_rows_d, P.h_ple_rows, (size_t)T * I.pd.n_heads * I.pd.row_bytes(), cudaMemcpyHostToDevice,
                       s),
       "PLE rows H2D");
    launch_hc_init(P.X, P.emb, H, hc, T, s);

    double router_sync = 0, ssd_wait = 0, cpu_s = 0;
    size_t union_sum = 0, batches = 0, prefetched = 0, cpu_n = 0;
    std::vector<int> cnt(NE), off(NE + 1), fill(NE), order, pend;
    std::vector<int32_t> batch_ids;
    std::vector<char> done;
    std::vector<uint8_t> on_cpu(NE), cpu_flags, keep_e(NE), keep_flags;
    std::vector<moe::MissExpert> miss;
    std::vector<moe::CpuExpertJob> jobs;
    moe::ExpertStore& st = *I.streamer;
    const moe::StoreStats st0 = st.stats();
    size_t launches = 0, pred_n = 0, pred_used = 0;
    std::vector<int> cnt2;
    std::vector<int32_t> pre, pred_prev;   // prefetch lists; the experts predicted for the current layer
    std::vector<int> wave, ups;            // usable experts (batch indices) for the next grouped launch; RAM uploads
    if (P.h_y && !P.cpux) {   // CPU share: the engine's pool when its decode lane made one, else our own
        CpuPool* pool = I.pool.get();
        if (!pool) {
            P.own_pool = std::make_unique<CpuPool>(moe::cpu_expert_pool_options(std::max(1, I.opt.hw.workers)));
            pool = P.own_pool.get();
        }
        P.cpux = std::make_unique<moe::CpuExperts>(*pool, H, ff);
    }

    for (int l = 0; l < NL; ++l) {
        const auto& w = I.L[l];
        if (ptrace) {
            tm[l].l0 = PClock::now();
            ev(tm[l].g0);
        }
        // ---- PLE ----
        if (w.ple) {
            const PleDims& pd = I.pd;
            launch_ple_dequant_rows(P.ple_rows_d, P.ples.emb, pd, T, w.plew.emb_scale, s);
            D("ple_embd", -1, 0, P.ples.emb, pd.emb_dim());
            dense(P, s, DenseW{w.plew.key, w.plew.type}, P.ples.emb, P.ples.key, pd.hc_dim(), pd.emb_dim(), T);
            dense(P, s, DenseW{w.plew.value, w.plew.type}, P.ples.emb, P.ples.value, pd.n_embd, pd.emb_dim(), T);
            if (P.opt.q8) {
                launch_prefill_ple_ggml(P.X, P.ples.key, P.ples.value, w.plew, pd, T, P.ples.gate, P.ples.gated,
                                        P.ples.normed, I.ple_conv, s, dumping ? P.ples.conv : nullptr);
                D("ple_gate", l, 0, P.ples.gate, pd.hc);
                D("ple_gated_value", l, 0, P.ples.gated, pd.hc_dim());
                D("ple_conv_out", l, 0, P.ples.conv, pd.hc_dim());
            } else {
                launch_ple_gate_norm(P.X, P.ples.key, P.ples.value, w.plew, pd, T, P.ples.gate, P.ples.gated,
                                     P.ples.normed, s);
                launch_ple_conv_add(P.X, P.ples.gated, P.ples.normed, w.plew.conv1d, I.ple_conv, pd, T, P.ples.conv, s);
            }
        }
        // ---- token mixer ----
        hc_mix(I, P, P.X, w.hc_attn, T, P.m, P.inj);
        D("hc_mixed", l, 0, P.m, H);
        if (w.recr) {
            dense(P, s, w.qkv, P.m, P.qkv, cfg.gdn_conv_dim, H, T);
            dense(P, s, w.zgate, P.m, P.z, cfg.gdn_value_dim, H, T);
            D("linear_attn_qkv_mixed", l, 0, P.qkv, cfg.gdn_conv_dim);
            D("z", l, 0, P.z, cfg.gdn_value_dim);
            dense(P, s, w.beta, P.m, P.beta, cfg.ssm_dt_rank, H, T);
            dense(P, s, w.alpha, P.m, P.alpha, cfg.ssm_dt_rank, H, T);
            GdnConvArgs ca;
            ca.dims = gdn_dims_from(cfg);
            ca.qkv = P.qkv;
            ca.qkv_stride = cfg.gdn_conv_dim;
            ca.conv_w = w.conv1d;
            ca.conv_state = I.gdn_conv[l];
            ca.out = P.conv_out;
            ca.T = T;
            ca.eps = cfg.norm_eps;
            ca.ggml = P.opt.q8;
            // dump scratch for the GDN stages: ye is free until the routed experts write it
            float* gd = P.ye;
            if (dumping && P.opt.q8) ca.silu_out = gd;
            ck(launch_gdn_conv(ca, s), "launch_gdn_conv");
            GdnDeltaArgs da;
            da.dims = ca.dims;
            da.ba_stride = cfg.ssm_dt_rank;
            da.z_stride = cfg.gdn_value_dim;
            da.qkv_conv = P.conv_out;
            da.beta_raw = P.beta;
            da.alpha_raw = P.alpha;
            da.dt_bias = w.dt_bias;
            da.ssm_a = w.ssm_a;
            da.z = P.z;
            da.norm_w = w.ssm_norm;
            da.state = I.gdn_state[l];
            da.out = P.gdn_out;
            da.T = T;
            da.eps = cfg.norm_eps;
            da.ggml = P.opt.q8;
            if (dumping && P.opt.q8) {
                da.o_raw = gd + (size_t)T * cfg.gdn_conv_dim;
                da.beta_out = da.o_raw + (size_t)T * cfg.gdn_value_dim;
                da.g_out = da.beta_out + (size_t)T * cfg.ssm_dt_rank;
            }
            ck(launch_gdn_delta(da, s), "launch_gdn_delta");
            if (dumping && P.opt.q8) {
                D("conv_output_silu", l, 0, gd, cfg.gdn_conv_dim);
                Dcols("q_conv_predelta", l, P.conv_out, cfg.gdn_conv_dim, 0, cfg.gdn_key_dim);
                Dcols("k_conv_predelta", l, P.conv_out, cfg.gdn_conv_dim, cfg.gdn_key_dim, cfg.gdn_key_dim);
                D("attn_output", l, 0, da.o_raw, cfg.gdn_value_dim);
                D("beta_sigmoid", l, 0, da.beta_out, cfg.ssm_dt_rank);
                D("gate", l, 0, da.g_out, cfg.ssm_dt_rank);
            }
            D("final_output", l, 0, P.gdn_out, cfg.gdn_value_dim);
            dense(P, s, w.ssm_out, P.gdn_out, P.y, H, cfg.gdn_value_dim, T);
            D("linear_attn_out", l, 0, P.y, H);
        } else {
            dense(P, s, w.wq, P.m, P.qf, 2 * nq, H, T);
            D("Qcur_full", l, 0, P.qf, 2 * nq);
            dense(P, s, w.wk, P.m, P.kr, nkv, H, T);
            dense(P, s, w.wv, P.m, P.vr, nkv, H, T);
            P.gemm->f32(w.idx_k, P.m, P.kidx, cfg.indexer_head_dim, H, T);
            const int64_t last = (int64_t)p0 + T - 1;
            if (qsa_is_dense(last, I.qshape)) {
                if (P.rope_cs)
                    ck(launch_attn_qk_norm_rope_tab(I.ashape, P.qf, P.kr, w.q_norm, w.k_norm, P.pos4, P.rope_cs, T,
                                                    P.q_out, P.gate_out, P.k_out, s),
                       "launch_attn_qk_norm_rope_tab");
                else
                    ck(launch_attn_qk_norm_rope(I.ashape, P.qf, P.kr, w.q_norm, w.k_norm, P.pos4, T, P.q_out,
                                                P.gate_out, P.k_out, s),
                       "launch_attn_qk_norm_rope");
                ck(launch_attn_kv_append(I.ashape, P.k_out, P.vr, p0, T, I.kv[l], s), "launch_attn_kv_append");
                launch_qsa_append_keys(I.qshape, I.qsa[l], P.kidx, T, w.idx_k_norm, s);
                // the oracle's tiled flash attention needs a ubatch of >= 64 queries; per row its bits do not
                // depend on the chunk, so the exact mode takes it for every chunk (chunk invariance)
                if (P.opt.q8 && (T >= 64 || P.opt.exact))
                    launch_prefill_attn_ggml(I.ashape, P.q_out, P.gate_out, I.kv[l], p0, T, P.attn_o, s);
                else
                    ck(launch_attn_prefill(I.ashape, P.q_out, P.gate_out, I.kv[l], p0, T, P.attn_o, s),
                       "launch_attn_prefill");
            } else {
                P.gemm->f32(w.idx_q, P.m, P.qidx, cfg.indexer_n_head * cfg.indexer_head_dim, H, T);
                VerifyAttnArgs va;
                va.shape = I.ashape;
                va.q_full = P.qf;
                va.k_raw = P.kr;
                va.v_raw = P.vr;
                va.q_norm = w.q_norm;
                va.k_norm = w.k_norm;
                va.pos4 = P.pos4;
                va.cache = I.kv[l];
                va.q_out = P.q_out;
                va.gate_out = P.gate_out;
                va.k_out = P.k_out;
                va.out = P.attn_o;
                va.qshape = I.qshape;
                va.qsa = &I.qsa[l];
                va.idx_k_raw = P.kidx;
                va.idx_q = P.qidx;
                va.idx_k_norm = w.idx_k_norm;
                va.idx_q_norm = w.idx_q_norm;
                va.scores = P.scores;
                va.score_cap = P.score_cap;
                va.cells = P.cells;
                va.n_sel = P.n_sel;
                va.p0 = p0;
                va.T = T;
                launch_verify_attn(va, s);
                if (!P.opt.scores_path.empty())
                    prefill_dump_scores(P.opt.scores_path, l, p0, T, qsa_visible_pools(last, I.qshape.kpool), P.scores,
                                        s);
            }
            D("attn_gated", l, 0, P.attn_o, nq);
            dense(P, s, w.wo, P.attn_o, P.y, H, nq, T);
            D("attn_output", l, 0, P.y, H);
        }
        if (P.opt.q8)
            launch_prefill_hc_combine_ggml(P.X, P.y, P.inj, H, hc, T, s);
        else
            launch_hc_combine(P.X, P.y, P.inj, H, hc, T, s);
        D("hc_combine", l, 0, P.X, HD);
        // ---- FFN head and router ----
        hc_mix(I, P, P.X, w.hc_ffn, T, P.m2, P.inj2);
        D("hc_mixed", l, 1, P.m2, H);
        // the CPU share's input rows; ids_ready (recorded after it) covers this copy too
        const bool share_l = P.cpux && prefill_cpu_types(w.gu_type, w.down_type);
        if (share_l)
            ck(cudaMemcpyAsync(P.h_x, P.m2, (size_t)T * H * sizeof(float), cudaMemcpyDeviceToHost, s), "m2 D2H");
        if (P.opt.q8)   // the oracle's F32 order (llamafile tinyBLAS at the chunk's ubatch)
            launch_prefill_f32_gemm_ggml(w.router, NE, H, P.m2, T, n_rule, P.rlog, 0, s);
        else
            P.gemm->f32(w.router, P.m2, P.rlog, NE, H, T);
        launch_router_topk_rows(P.rlog, rp, T, P.eids, P.ew, s);
        ck(cudaMemcpyAsync(P.h_eids, P.eids, (size_t)T * nu * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "ids D2H");
        ck(cudaEventRecord(P.ids_ready, s), "cudaEventRecord");
        // next-layer prediction: layer l + 1's router on these rows (rlog is free: the top-k above read it)
        const bool pred_l = P.opt.predict && P.opt.ring_bytes > 0 && l + 1 < NL;
        if (pred_l) {
            P.gemm->f32(I.L[l + 1].router, P.m2, P.rlog, NE, H, T);
            launch_router_topk_rows(P.rlog, I.rp, T, P.eids2, P.ew2, s);
            ck(cudaMemcpyAsync(P.h_eids2, P.eids2, (size_t)T * nu * sizeof(int32_t), cudaMemcpyDeviceToHost, s),
               "predicted ids D2H");
            ck(cudaEventRecord(P.pred_ready, s), "cudaEventRecord");
        }
        const bool gemv_l = P.xk[l].ok();
        if (gemv_l && st.parts(l) != 3)
            throw std::runtime_error("qwen4exp: blk." + std::to_string(l) +
                                     ": grouped prefill experts need separate gate, up and down; set Q4X_PREFILL_MOE=f16");
        // shared expert and its gate (they need only m2): queued behind the readback, they run while the
        // host builds the union
        dense(P, s, w.sh_gate, P.m2, P.sg, ffs, H, T);
        dense(P, s, w.sh_up, P.m2, P.su, ffs, H, T);
        if (P.opt.q8)
            launch_prefill_swiglu_ggml(P.sg, P.su, P.shh, (size_t)T * ffs, ffs, s);
        else
            launch_expert_silu_glu(P.sg, P.su, P.shh, T * ffs, s);
        dense(P, s, w.sh_down, P.shh, P.sh, H, ffs, T);
        if (P.opt.q8)   // one row: the oracle's mul_mat takes ggml_vec_dot_f32
            launch_prefill_f32_gemm_ggml(w.sh_gate_inp, 1, H, P.m2, T, n_rule, P.gl, 0, s);
        else
            P.gemm->f32(w.sh_gate_inp, P.m2, P.gl, 1, H, T);
        // the routed experts' input: q8_1 rows (grouped kernels), q8_0 rows (Q4X_PREFILL_Q8 and a Q8_0 pair)
        // or FP16 rows
        const bool q8x = !gemv_l && P.opt.q8 && w.gu_type == GGMLType::Q8_0 && w.down_type == GGMLType::Q8_0;
        if (gemv_l)
            quant::quantize_q8_1(P.m2, P.xq, H, T, s);
        else if (q8x)
            launch_q8_act_quantize(P.m2, T * H, P.q8m, P.q8md, ActQ8Round::X86, s);
        else
            launch_prefill_to_f16(P.m2, P.m2h, (size_t)T * H, s);
        if (ptrace) ev(tm[l].gd);
        {
            const auto tr = PClock::now();
            ck(cudaEventSynchronize(P.ids_ready), "router sync");
            router_sync += secs(tr);
        }
        if (ptrace) tm[l].r = PClock::now();
        if (dumping) {
            D("ffn_moe_weights_norm", l, 0, P.ew, nu);
            std::vector<float> idf((size_t)T * nu);
            for (size_t i = 0; i < idf.size(); ++i) idf[i] = (float)P.h_eids[i];
            prefill_dump_host(P.opt.dump_dir, "ffn_moe_topk", l, 0, idf.data(), idf.size());
        }
        // ---- union of the routed experts: per expert its (token, rank) pairs, token ascending ----
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = 0; i < T * nu; ++i) {
            const int e = P.h_eids[i];
            if (e < 0 || e >= NE)
                throw std::runtime_error("qwen4exp: router returned expert id " + std::to_string(e) + " at layer " +
                                         std::to_string(l) + " (non-finite router logits?)");
            cnt[e]++;
        }
        off[0] = 0;
        for (int e = 0; e < NE; ++e) off[e + 1] = off[e] + cnt[e];
        std::copy(off.begin(), off.end() - 1, fill.begin());
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < nu; ++k) {
                const int e = P.h_eids[t * nu + k];
                for (int j = 0; j < k; ++j)
                    if (P.h_eids[t * nu + j] == e)
                        throw std::runtime_error("qwen4exp: router repeated expert " + std::to_string(e));
                P.h_rows[fill[e]] = t;
                P.h_pos[t * nu + k] = fill[e];
                fill[e]++;
            }
        ck(cudaMemcpyAsync(P.pos_d, P.h_pos, (size_t)T * nu * sizeof(int32_t), cudaMemcpyHostToDevice, s),
           "pos H2D");
        if (!gemv_l) {   // the pairs' token rows (the q8_0 path reads them in place); for the FP16 path every
                         // (token, rank) pair's input row, in expert order: expert e's rows are xe[off[e] ..)
            ck(cudaMemcpyAsync(P.rows_d, P.h_rows, (size_t)T * nu * sizeof(int32_t), cudaMemcpyHostToDevice, s),
               "rows H2D");
            if (!q8x) launch_prefill_gather_rows(P.m2h, T, P.rows_d, T * nu, H, P.xe, s);
        }
        for (int e : pred_prev) pred_used += cnt[e] > 0;   // the prediction made at layer l - 1
        if (ptrace) {   // the predicted stream's reads for this layer that it routes to; the union by source
            for (int e : pf_next) pf_used += cnt[e] > 0;
            pf_total += pf_next.size();
            std::string& u = tunion[(size_t)l];
            for (int e = 0; e < NE; ++e) {
                if (!cnt[e]) continue;
                const char c = st.in_vram(l, e) ? 'V'
                               : std::find(pf_next.begin(), pf_next.end(), e) != pf_next.end() ? 'P'
                               : st.in_ram(l, e) ? 'R' : 'N';
                u += ' ' + std::to_string(e) + c + std::to_string(cnt[e]);
            }
            pf_next.clear();
        }
        pred_prev.clear();
        order.clear();
        for (int e = 0; e < NE; ++e)
            if (cnt[e] && st.in_vram(l, e)) order.push_back(e);
        for (int e = 0; e < NE; ++e)
            if (cnt[e] && !st.in_vram(l, e)) order.push_back(e);
        union_sum += order.size();
        if (P.opt.cancel && P.opt.predict && l > 0) st.cancel_prefetch(l, order.data(), (int)order.size());
        // Q4X_PREFILL_KEEP_TOKENS: the experts the chunk's last rows route to are admitted as a decode step's
        // (the next tokens route much like them); the rest of a stream batch is staged.
        std::fill(keep_e.begin(), keep_e.end(), 0);
        for (int t = std::max(0, T - P.opt.keep_tokens); t < T; ++t)
            for (int k = 0; k < nu; ++k) keep_e[P.h_eids[t * nu + k]] = 1;
        // CPU share (Q4X_PREFILL_CPU_SHARE, DESIGN-v2b 6): of the experts not in VRAM that at most
        // kPrefillCpuMaxTokens tokens route to, the stable split (count desc, id asc; miss_split.h)
        // leaves the trailing share to the CPU pool, wherever they are stored (RAM or SSD): the lane,
        // and so the bits, depend on the routing, the VRAM residency at the layer's start and the share
        // only (I7 rule 1). A CPU expert takes no VRAM slot and no dequant; its rows go up into Y.
        std::fill(on_cpu.begin(), on_cpu.end(), 0);
        if (share_l) {
            miss.clear();
            for (int e : order)
                if (cnt[e] <= kPrefillCpuMaxTokens && !st.in_vram(l, e)) miss.push_back(moe::MissExpert{e, cnt[e]});
            const int np = moe::split_misses(miss.data(), (int)miss.size(), 1.0 - P.opt.cpu_share);
            for (size_t i = (size_t)np; i < miss.size(); ++i) on_cpu[miss[i].id] = 1;
        }
        const moe::ExpertTypes ctypes{static_cast<quant::QType>((uint32_t)w.gu_type),
                                      static_cast<quant::QType>((uint32_t)w.down_type)};
        // Batch size: the whole union when a quarter of the class's VRAM slots and half of its admission
        // part hold it (one batch per layer: every read is issued at once), else those bounds.
        const size_t adm = I.streamer->ram_slots(l) * (size_t)(100 - I.opt.plan.ram_profile_pct) / 100;
        const int B = (int)std::max<size_t>(1, std::min<size_t>({(size_t)NE, std::max<size_t>(nu, st.vram_slots(l) / 4),
                                                                  std::max<size_t>(1, adm / 2)}));
        const size_t mat_n = (size_t)ff * H, gu_n = 2 * mat_n;
        // gate and up back to back in the slot (the usual layout): one dequant for both
        const bool gu_joint = st.part_offset(l, 1) == st.part_offset(l, 0) + st.part_len(l, 0);
        // The compute stream's end_layer fence covers the ring's reads of the VRAM slots: every GEMM on
        // it waited for its slot's dequant (deq[j]) first (I1).
        auto compute = [&](int e, const moe::ExpertRef& r) {
            if (q8x) {   // Q4X_PREFILL_Q8: gate and up on the quantized m2 rows of e's tokens, SwiGLU in
                         // f32 (k_silu_glu), its rows quantized, then down; the weights are read in their slot
                if (r.ready) ck(cudaStreamWaitEvent(s, r.ready, 0), "cudaStreamWaitEvent");
                const int n_e = cnt[e];
                float* g = P.gu;
                float* u = P.gu + (size_t)n_e * ff;
                const Q8Act a{P.q8m, P.q8md};
                launch_prefill_q8q8_gemm(r.dev + st.part_offset(l, 0), ff, H, a, P.rows_d + off[e], T, n_e, g, ff, s);
                launch_prefill_q8q8_gemm(r.dev + st.part_offset(l, 1), ff, H, a, P.rows_d + off[e], T, n_e, u, ff, s);
                launch_prefill_swiglu_ggml(g, u, P.hf, (size_t)n_e * ff, ff, s);
                launch_q8_act_quantize(P.hf, n_e * ff, P.q8s, P.q8d, ActQ8Round::X86, s);
                launch_prefill_q8q8_gemm(r.dev + st.part_offset(l, 2), H, ff, Q8Act{P.q8s, P.q8d}, nullptr, n_e, n_e,
                                         P.ye + (size_t)off[e] * H, H, s);
                return;
            }
            const int j = (int)(P.ring_i++ % PrefillState::kRing);
            __half* ew = P.ewr[j];
            ck(cudaStreamWaitEvent(P.dq, P.freed[j], 0), "cudaStreamWaitEvent");
            if (r.ready) ck(cudaStreamWaitEvent(P.dq, r.ready, 0), "cudaStreamWaitEvent");
            if (gu_joint) {
                launch_prefill_dequant_f16(w.gu_type, r.dev + st.part_offset(l, 0), (int64_t)gu_n, ew, P.dq);
            } else {
                launch_prefill_dequant_f16(w.gu_type, r.dev + st.part_offset(l, 0), (int64_t)mat_n, ew, P.dq);
                launch_prefill_dequant_f16(w.gu_type, r.dev + st.part_offset(l, 1), (int64_t)mat_n, ew + mat_n, P.dq);
            }
            launch_prefill_dequant_f16(w.down_type, r.dev + st.part_offset(l, 2), (int64_t)mat_n, ew + gu_n, P.dq);
            ck(cudaEventRecord(P.deq[j], P.dq), "cudaEventRecord");
            ck(cudaStreamWaitEvent(s, P.deq[j], 0), "cudaStreamWaitEvent");
            const int n_e = cnt[e];
            P.gemm->f16(ew, P.xe + (size_t)off[e] * H, P.gu, 2 * ff, H, n_e);
            launch_prefill_swiglu_f16(P.gu, n_e, ff, P.hh, s);
            P.gemm->f16(ew + gu_n, P.hh, P.ye + (size_t)off[e] * H, H, ff, n_e);
            ck(cudaEventRecord(P.freed[j], s), "cudaEventRecord");
        };
        // Grouped experts: every expert in `wave` (batch indices, usable now) as groups of <= 8 of its (token,
        // slot) columns, bucketed by column count so a launch computes only the columns its groups hold;
        // the layer's groups take grp_h / grp_d [0, gcur) in launch order (at most T * nu: one per pair).
        int gcur = 0;
        const moe::ExpertDims xdims{H, ff};
        const size_t po[3] = {st.part_offset(l, 0), st.part_offset(l, 1), gemv_l ? st.part_offset(l, 2) : 0};
        auto flush = [&]() {
            if (wave.empty()) return;
            constexpr int kNc[4] = {1, 2, 4, 8};
            auto bucket = [](int n) { return n <= 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : 3; };
            int ng[4] = {}, base[4], at[4];
            for (int k : wave)
                for (int i0 = 0; i0 < cnt[batch_ids[k]]; i0 += moe::kExpertMaxCols)
                    ++ng[bucket(std::min(moe::kExpertMaxCols, cnt[batch_ids[k]] - i0))];
            base[0] = gcur;
            for (int b = 1; b < 4; ++b) base[b] = base[b - 1] + ng[b - 1];
            const int gend = base[3] + ng[3];
            if (gend > T * nu) throw std::logic_error("qwen4exp: prefill expert groups exceed the pairs");
            std::copy(base, base + 4, at);
            for (int k : wave) {
                const moe::ExpertRef& r = st.ref(k);
                if (r.ready) ck(cudaStreamWaitEvent(s, r.ready, 0), "cudaStreamWaitEvent");
                const int e = batch_ids[k];
                for (int i0 = 0; i0 < cnt[e]; i0 += moe::kExpertMaxCols) {
                    const int nc = std::min(moe::kExpertMaxCols, cnt[e] - i0);
                    moe::ExpertGroup& g = P.grp_h[at[bucket(nc)]++];
                    g = moe::ExpertGroup{};
                    g.gate = r.dev + po[0];
                    g.up = r.dev + po[1];
                    g.down = r.dev + po[2];
                    g.nc = nc;
                    for (int j = 0; j < nc; ++j) {
                        g.slot[j] = off[e] + i0 + j;
                        g.tok[j] = P.h_rows[off[e] + i0 + j];
                    }
                }
            }
            ck(cudaMemcpyAsync(P.grp_d + gcur, P.grp_h + gcur, (size_t)(gend - gcur) * sizeof(moe::ExpertGroup),
                               cudaMemcpyHostToDevice, s),
               "groups H2D");
            moe::ExpertActs xa;
            xa.q8_1 = P.xq;
            for (int b = 0; b < 4; ++b)
                for (int g0 = 0; g0 < ng[b]; g0 += 65535) {   // the launchers' grid.y bound
                    const int n = std::min(65535, ng[b] - g0);
                    moe::expert_gate_up(P.xk[l], P.grp_d + base[b] + g0, n, kNc[b], xa, T, P.hx, T * nu, xdims, s);
                    moe::expert_down_f32h(P.xk[l], P.grp_d + base[b] + g0, n, kNc[b], P.hx, T * nu, P.ye, xdims, s);
                    ++launches;
                }
            gcur = gend;
            wave.clear();
        };
        // CPU lane: batch experts ks[0, n) on the pool from their host bytes, rows to h_y at their Y
        // positions (tokens ascending, as the GPU's), then one H2D per expert into Y on the stream.
        auto run_cpu = [&](const int* ks, int n) {
            const auto tc = PClock::now();
            jobs.resize((size_t)n);
            for (int i = 0; i < n; ++i) {
                const int e = batch_ids[ks[i]];
                const moe::ExpertRef& r = st.ref(ks[i]);
                jobs[i] = moe::CpuExpertJob{r.host[0], r.host[1], r.host[2], cnt[e], P.h_rows + off[e],
                                            P.h_y + (size_t)off[e] * H};
            }
            P.cpux->run(ctypes, P.h_x, T, jobs.data(), n);
            for (int i = 0; i < n; ++i) {
                const int e = batch_ids[ks[i]];
                ck(cudaMemcpyAsync(P.ye + (size_t)off[e] * H, P.h_y + (size_t)off[e] * H, (size_t)cnt[e] * H * sizeof(float),
                                   cudaMemcpyHostToDevice, s),
                   "CPU rows H2D");
                done[ks[i]] = 1;
            }
            cpu_s += secs(tc);
            cpu_n += (size_t)n;
        };
        for (size_t b0 = 0; b0 < order.size(); b0 += (size_t)B) {
            const int nb = (int)std::min<size_t>((size_t)B, order.size() - b0);
            batch_ids.assign(order.begin() + (long)b0, order.begin() + (long)b0 + nb);
            cpu_flags.resize((size_t)nb);
            for (int k = 0; k < nb; ++k) cpu_flags[k] = on_cpu[batch_ids[k]];
            keep_flags.resize((size_t)nb);
            for (int k = 0; k < nb; ++k) keep_flags[k] = keep_e[batch_ids[k]];
            st.begin_layer(l, batch_ids.data(), nb, share_l ? cpu_flags.data() : nullptr, !P.opt.admit, keep_flags.data());
            I.fault_point("prefill");
            ++batches;
            if (b0 == 0 && P.opt.predict && P.opt.ring_bytes > 0) {
                // behind this batch's demand reads: the later batches' misses of a layer split by the slot
                // bounds, then layer l + 1's predicted experts (most predicted tokens first), within the budget
                const size_t eb = I.streamer->ram_slot_bytes(l);
                pre.clear();
                for (size_t i = (size_t)nb; i < order.size() && (pre.size() + 1) * eb <= P.opt.ring_bytes; ++i)
                    if (!st.in_vram(l, order[i]) && !st.in_ram(l, order[i])) pre.push_back(order[i]);
                if (!pre.empty()) st.prefetch(l, pre.data(), (int)pre.size(), !P.opt.admit);
                prefetched += pre.size();
                if (pred_l) {
                    const auto tr = PClock::now();
                    ck(cudaEventSynchronize(P.pred_ready), "predicted ids sync");
                    router_sync += secs(tr);
                    cnt2.assign(NE, 0);
                    for (int i = 0; i < T * nu; ++i)
                        if (P.h_eids2[i] >= 0 && P.h_eids2[i] < NE) cnt2[P.h_eids2[i]]++;
                    pre.clear();
                    for (int e = 0; e < NE; ++e)
                        if (cnt2[e]) {
                            pred_prev.push_back(e);
                            if (cnt2[e] >= P.opt.predict_min && !st.in_vram(l + 1, e) && !st.in_ram(l + 1, e))
                                pre.push_back(e);
                        }
                    pred_n += pred_prev.size();
                    std::stable_sort(pre.begin(), pre.end(), [&](int a, int b) { return cnt2[a] > cnt2[b]; });
                    const size_t eb1 = I.streamer->ram_slot_bytes(l + 1);
                    pre.resize(std::min(pre.size(), P.opt.ring_bytes / eb1));
                    if (!pre.empty()) st.prefetch(l + 1, pre.data(), (int)pre.size(), !P.opt.admit);
                    prefetched += pre.size();
                    if (ptrace) pf_next = pre;
                }
            }
            if (!P.opt.predict && b0 + (size_t)nb >= order.size() && l + 1 < NL && P.opt.ring_bytes > 0 &&
                10 * order.size() >= 9 * (size_t)NE) {
                // next-layer stream: layer l + 1's experts in neither tier, ascending id, within the budget;
                // only when this layer's union covered >= 90 % of the experts (then layer l + 1's will
                // too, and a guessed read is almost never wasted; small chunks would only clog the SSD)
                const size_t eb = I.streamer->ram_slot_bytes(l + 1);
                pre.clear();
                for (int e = 0; e < NE && (pre.size() + 1) * eb <= P.opt.ring_bytes; ++e)
                    if (!st.in_vram(l + 1, e) && !st.in_ram(l + 1, e)) pre.push_back(e);
                if (!pre.empty()) st.prefetch(l + 1, pre.data(), (int)pre.size(), !P.opt.admit);
                prefetched += pre.size();
            }
            if (ptrace && b0 == 0) tm[l].b = PClock::now();
            done.assign(nb, 0);
            pend.clear();
            wave.clear();
            ups.clear();
            for (int k = 0; k < nb; ++k) {
                const moe::ExpertRef& r = st.ref(k);
                if (r.cpu) {
                    if (r.host_ready) pend.push_back(k);
                    continue;
                }
                if (!r.uploaded) continue;
                if (!gemv_l)
                    compute(batch_ids[k], r);
                else
                    (r.ready ? ups : wave).push_back(k);
                done[k] = 1;
            }
            // the resident experts at once, then the queued RAM uploads in waves, each waiting only for its
            // own copies, so compute starts while later uploads are still on the link
            flush();
            for (size_t i = 0; i < ups.size(); i += kPrefillUploadWave) {
                wave.assign(ups.begin() + (long)i, ups.begin() + (long)std::min(ups.size(), i + kPrefillUploadWave));
                flush();
            }
            // the GPU has the uploaded experts queued; the pool takes the CPU experts already in RAM
            if (!pend.empty()) run_cpu(pend.data(), (int)pend.size());
            for (;;) {
                // block only with nothing to launch; otherwise launch what landed and come back
                const bool block = wave.empty();
                const auto tw = PClock::now();
                const int k = st.next_ready(block);
                if (block) ssd_wait += secs(tw);
                if (k == -2) {
                    flush();
                    continue;
                }
                if (k < 0) break;
                if (done[k]) continue;
                const moe::ExpertRef& r = st.ref(k);
                if (r.cpu) {
                    flush();
                    run_cpu(&k, 1);
                    continue;
                }
                if (gemv_l)
                    wave.push_back(k);
                else
                    compute(batch_ids[k], r);
                done[k] = 1;
            }
            flush();
            for (int k = 0; k < nb; ++k)
                if (!done[k]) throw std::logic_error("qwen4exp: prefill expert never became usable");
            if (ptrace) tm[l].w = PClock::now();
            st.end_layer(s);
        }
        if (ptrace) tm[l].e = PClock::now();
        // ---- ordered reduce + gated shared expert, residual ----
        launch_prefill_moe_combine(P.ew, P.ye, P.pos_d, P.sh, P.gl, T, nu, H, P.ffn, s, P.opt.q8);
        D("ffn_out", l, 0, P.ffn, H);
        if (P.opt.q8)
            launch_prefill_hc_combine_ggml(P.X, P.ffn, P.inj2, H, hc, T, s);
        else
            launch_hc_combine(P.X, P.ffn, P.inj2, H, hc, T, s);
        D("hc_combine", l, 1, P.X, HD);
        if (ptrace) ev(tm[l].ge);
    }
    // ---- head: the last row (every row for logits_all), with the decode kernels ----
    const int V = cfg.vocab_size;
    // Q4X_PREFILL_Q8 with a Q8_0 head: the head's hc_mix and LM head GEMVs on q8_0 activations (K2, the
    // parity mode's arithmetic); else the decode default.
    ActQ8Ctx hx = I.actx;
    if (P.opt.q8 && I.w_out.type == GGMLType::Q8_0) hx.mode = ActQ8Mode{true, ActQ8Round::X86, Q8DotOrder::Avx2};
    const int th = logits_all ? 0 : T - 1;
    // Q4X_PREFILL_Q8: the head mixer of rows [th, T) batched like the layers' (the oracle's ggml ops and its
    // Q8_0 GEMM order) into m, then the LM head per row
    const bool head_rows = P.opt.q8 && !I.head_mix.down_inject;
    if (head_rows) hc_mix(I, P, P.X + (size_t)th * HD, I.head_mix, T - th, P.m, nullptr);
    for (int t = th; t < T; ++t) {
        const float* hn = P.m + (size_t)(t - th) * H;
        if (!head_rows) {
            if (!launch_hc_mix(P.X + (size_t)t * HD, I.head_mix, I.hd, 1, I.hcs, I.result_norm, nullptr, s, &hx))
                throw std::runtime_error("qwen4exp: launch_hc_mix (head) rejected its arguments");
            hn = I.result_norm;
        }
        launch_dense_gemv(I.w_out, hn, I.logits_d, V, H, &hx, s);
        if (logits_all)
            ck(cudaMemcpyAsync(logits_all + (size_t)t * V, I.logits_d, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost,
                               s),
               "logits D2H");
    }
    // ---- MTP block catch-up (Q7c, as step() does per token): cell c pairs position c's final
    // residual with the token at c + 1, so this chunk catches up cells p0 - 1 .. p0 + T - 2 and its
    // last row is the residual the next step() or mtp_draft() starts from ----
    if (I.mtp) {
        if (p0 == 0 || (I.mtp_last_row == 0 && I.mtp_cells == p0 - 1)) {
            for (int t = p0 == 0 ? 1 : 0; t < T; ++t) {
                const float* R = t == 0 ? I.mtp_rows : P.X + (size_t)(t - 1) * HD;
                I.mtp->front(p0 + t - 1, R, I.mtp_embed(ids[t]), I.menv);
                if (I.mtp_slot == 0) ck(cudaStreamSynchronize(s), "MTP catch-up sync");   // embedding slots wrap
            }
            I.mtp_cells = p0 + T - 1;
        }
        ck(cudaMemcpyAsync(I.mtp_rows, P.X + (size_t)(T - 1) * HD, (size_t)HD * sizeof(float),
                           cudaMemcpyDeviceToDevice, s),
           "MTP residual row");
        I.mtp_last_row = 0;
    }
    ck(cudaGetLastError(), "prefill launch");
    ck(cudaStreamSynchronize(s), "prefill sync");
    const double dt = secs(t0);
    if (ptrace) {
        // host ms since the chunk start: layer start, router ids read, reads issued, last expert launched, layer end;
        // GPU ms (stream marks): layer start, dense + shared expert done, layer done
        auto hm = [&](PClock::time_point t) { return std::chrono::duration<double, std::milli>(t - t_start).count(); };
        auto gm = [&](cudaEvent_t e) {
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, g_start, e), "cudaEventElapsedTime (trace)");
            return (double)ms;
        };
        fprintf(stderr, "qwen4exp: prefill trace start %lld ns (steady), predicted stream reads routed %zu of %zu\n",
                (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t_start.time_since_epoch()).count(),
                pf_used, pf_total);
        for (int l = 0; l < NL; ++l) {
            const TraceMarks& m = tm[(size_t)l];
            fprintf(stderr,
                    "qwen4exp: prefill trace l %d host %.2f %.2f %.2f %.2f %.2f gpu %.2f %.2f %.2f\n", l, hm(m.l0),
                    hm(m.r), hm(m.b), hm(m.w), hm(m.e), gm(m.g0), gm(m.gd), gm(m.ge));
            for (cudaEvent_t e : {m.g0, m.gd, m.ge}) (void)cudaEventDestroy(e);
            fprintf(stderr, "qwen4exp: prefill trace union %d%s\n", l, tunion[(size_t)l].c_str());
        }
        (void)cudaEventDestroy(g_start);
    }
    I.n_past += T;
    I.st.tokens += (uint64_t)T;
    I.st.step_seconds += dt;
    I.st.ssd_wait_seconds += ssd_wait;
    I.poll_device();
    if (I.opt.verbose) {
        const moe::StoreStats st1 = st.stats();
        fprintf(stderr,
                "qwen4exp: prefill chunk %d tokens at %d: %.3f s (%.1f tok/s), union %.1f experts/layer in %zu batches, "
                "router sync %.3f s, SSD wait %.3f s, next-layer prefetch %zu experts, CPU share %zu experts %.3f s | "
                "experts VRAM %llu RAM %llu SSD %llu, read %.2f GB, prefetch issued %llu dropped %llu, demand waits on "
                "prefetch %llu, predicted %zu (%zu routed), grouped launches %zu, unrouted stream dropped %llu (%.2f GB never "
                "read)\n",
                T, p0, dt, T / dt, (double)union_sum / NL, batches, router_sync, ssd_wait, prefetched, cpu_n, cpu_s,
                (unsigned long long)(st1.vram_hits - st0.vram_hits), (unsigned long long)(st1.ram_hits - st0.ram_hits),
                (unsigned long long)(st1.nvme_misses - st0.nvme_misses), (st1.read_bytes - st0.read_bytes) / 1e9,
                (unsigned long long)(st1.prefetch_issued - st0.prefetch_issued),
                (unsigned long long)(st1.prefetch_dropped - st0.prefetch_dropped),
                (unsigned long long)(st1.demand_waits_on_prefetch - st0.demand_waits_on_prefetch), pred_n, pred_used,
                launches, (unsigned long long)(st1.prefetch_cancelled - st0.prefetch_cancelled),
                (st1.cancelled_bytes - st0.cancelled_bytes) / 1e9);
    }
}

// The prompt ids[0..n): batched chunks when prefill_batched(I), else step(id, dump) per token. With
// logits_all (host, n * vocab floats) every position's logits are returned.
template <class E>
void prefill_run(E& I, const int32_t* ids, int n, float* logits_all, bool dump) {
    if (!prefill_batched(I)) {
        for (int i = 0; i < n; ++i) {
            I.step(ids[i], dump);
            if (logits_all)
                prefill_detail::ck(cudaMemcpy(logits_all + (size_t)i * I.cfg.vocab_size, I.logits_d,
                                              (size_t)I.cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost),
                                   "logits D2H");
        }
        return;
    }
    for (int i = 0; i < n; i += I.pfill->C) {
        const int T = std::min(I.pfill->C, n - i);
        prefill_chunk(I, ids + i, T, logits_all ? logits_all + (size_t)i * I.cfg.vocab_size : nullptr);
    }
}

} // namespace nt::q4x

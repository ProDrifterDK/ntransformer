#pragma once

// qwen4exp router, routed and shared experts, LM head: kernels K3-K8 and K26
// (DESIGN section 4). Owner: T1.4.
//
// Tensor layouts (docs/benchmarks/qwen4exp-q8_0-inventory.txt):
//   blk.N.ffn_gate_inp.weight        F32  [2560, 512]       512 rows of 2560 floats
//   blk.N.ffn_gate_inp_shexp.weight  F32  [2560]            1 row
//   blk.N.ffn_{gate,up}_exps.weight  Q8_0 [2560, 640, 512]  per expert 640 rows x 2560 cols
//   blk.N.ffn_down_exps.weight       Q8_0 [640, 2560, 512]  per expert 2560 rows x 640 cols
//   output.weight                    Q8_0 [2560, 248320]    248320 rows x 2560 cols
// One expert matrix is 1,740,800 B. Q8_0 rows are 34-byte blocks (fp16 d, 32 x int8).
//
// Every launcher is asynchronous on `stream` and never synchronizes.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

#include "q4x_geom.h"   // kMaxExpertUsed (16), kRouterMaxExperts (1024): kernel bounds, not model facts

namespace nt::q4x {

constexpr int kQ8Block          = 32;
constexpr int kQ8BlockBytes     = 34;
constexpr float kRouterSumClamp = 6.103515625e-5f;   // llama-graph.cpp: smallest normal F16

// ---------------------------------------------------------------------------
// Q4X_ACT_Q8 parity mode (K2): activations are quantized to Q8_0 blocks and
// every Q8_0 product becomes an int8 dot scaled by d_w * d_x, as llama.cpp's
// CPU backend computes it (vec_dot_type = Q8_0).
// ---------------------------------------------------------------------------

// Activation quantizer semantics.
//   X86: ggml-cpu/arch/x86/quants.c quantize_row_q8_0 (AVX path, the oracle's):
//        d = amax / 127, id = 127 / amax, q = round-half-even(x * id).
//   Ref: ggml-quants.c quantize_row_q8_0_ref: id = 1 / d, q = roundf(x * id).
enum class ActQ8Round : int { X86 = 0, Ref = 1 };

// Float reduction order of the per-block terms float(sumi) * (d_w * d_x).
//   Generic: ggml_vec_dot_q8_0_q8_0_generic, sequential sumf += term over blocks.
//   Avx2:    the AVX2 ggml_vec_dot_q8_0_q8_0: eight lanes, lane j holds the
//            int sum of elements 4j..4j+3 of each block, acc_j = fma(dd, q_j, acc_j),
//            then hsum_float_8.
enum class Q8DotOrder : int { Generic = 0, Avx2 = 1 };

struct ActQ8Mode {
    bool       enabled = false;
    ActQ8Round round   = ActQ8Round::X86;
    Q8DotOrder order   = Q8DotOrder::Avx2;
};

// Parses a Q4X_ACT_Q8 value: null, "" or "0" -> disabled; "1" or "avx2" ->
// X86 rounding + Avx2 order; "generic" -> X86 rounding + Generic order;
// "ref" -> Ref rounding + Generic order. Unknown values return disabled and
// set *ok = false when ok is given.
ActQ8Mode parse_act_q8_mode(const char* value, bool* ok = nullptr);
// parse_act_q8_mode(getenv("Q4X_ACT_Q8")).
ActQ8Mode act_q8_mode_from_env();

// Device view of quantized activations: qs[n] int8 and d[n / 32] floats that
// hold the fp16-rounded block scale. n must be a multiple of 32, so blocks
// never straddle rows whose length is a multiple of 32.
struct Q8Act {
    const int8_t* qs = nullptr;
    const float*  d  = nullptr;
};

// x[n] -> qs[n], d[n/32]. n % 32 == 0.
void launch_q8_act_quantize(const float* x, int n, int8_t* qs, float* d,
                            ActQ8Round round, cudaStream_t stream);

// y[r] = sum over blocks of float(sum_i W_q[r][i] * a_q[i]) * (d_w * d_a), in
// the given order. W is rows x cols Q8_0 (row stride cols / 32 * 34 bytes).
void launch_q8q8_gemv(const uint8_t* W, Q8Act act, float* y, int rows, int cols,
                      Q8DotOrder order, cudaStream_t stream);

// Q4X_ACT_Q8 context for launchers that issue their Q8_0 GEMVs internally
// (hc_mix, the PLE block). qs / d are device scratch for the longest activation
// row such a launcher quantizes (qs[n], d[n / 32]).
struct ActQ8Ctx {
    ActQ8Mode mode;
    int8_t*   qs = nullptr;
    float*    d  = nullptr;
    // Non-Q8_0 weights (q4x_dense.h): q8_1 blocks (n / 32 * 36 bytes) and n floats.
    void*     xq = nullptr;
    float*    xf = nullptr;
};

// y = W . x for a Q8_0 W (rows x cols) in Q4X_ACT_Q8 mode: x is quantized into
// act's scratch, then K2 runs in act's order. act.mode.enabled must be true (the
// f32-activation path stays with each caller's ds41 projection).
void launch_q8_gemv_act(const uint8_t* W, const float* x, float* y, int rows, int cols,
                        const ActQ8Ctx& act, cudaStream_t stream);

// y[i] = float(bf16_rne(x[i])). ggml-cpu converts the activations of a BF16-weight
// matmul to BF16 (vec_dot_type BF16, round to nearest even) before the dot.
void launch_round_bf16(const float* x, float* y, int n, cudaStream_t stream);

// ---------------------------------------------------------------------------
// K3: F32 / F16 GEMV, warp per row, y[r] = sum_c W[r][c] * x[c].
// ---------------------------------------------------------------------------
void launch_f32_gemv(const float* W, const float* x, float* y, int rows, int cols,
                     cudaStream_t stream);
void launch_f16_gemv(const __half* W, const float* x, float* y, int rows, int cols,
                     cudaStream_t stream);
// launch_f32_gemv for ncols (1..8) columns of x (column j at x + j * cols), output column j at
// y + j * ldy (ldy 0 = rows); column j has launch_f32_gemv's bits on that column (verify windows).
void launch_f32_gemv_cols(const float* W, const float* x, float* y, int rows, int cols, int ncols, int ldy,
                          cudaStream_t stream);

// ---------------------------------------------------------------------------
// K7: router. One CTA.
//   p = softmax(logits) (max-subtracted expf, sum in double, scale by
//   float(1/sum), as ggml_compute_forward_soft_max_f32), top-n_used by p
//   (descending, ties to the lower expert index), w_k = p_k / max(sum_k p_k,
//   6.103515625e-5) with the sum in double rounded to float (ggml_vec_sum_f32),
//   then w_k *= w_scale when w_scale is neither 0 nor 1.
// With input_is_probs the softmax is skipped and `logits` are taken as p: the
// clamp can only bite there, because the top-10 of a 512-way softmax sums to
// at least 10/512.
// Outputs: ids[n_used] (int32), weights[n_used], probs[n_expert] (optional).
// ---------------------------------------------------------------------------
// Q4X_ROUTE_PRIOR (approximate, task A1; Strata's route_prior.cu): with prior_res set and
// prior > 0 the top-n_used is picked on logit + prior for the experts with prior_res[e] != 0
// (ties to the lower index); the weights are the picked experts' unbiased p, normalised as above.
// Logits input only (ignored with input_is_probs).
struct RouterParams {
    int   n_expert       = 512;
    int   n_used         = 10;
    float w_scale        = 0.0f;
    bool  input_is_probs = false;
    const uint8_t* prior_res = nullptr;   // device [n_expert]
    float prior          = 0.0f;
    // the softmax as ggml_vec_soft_max_f32's __AVX512F__ branch (Q4X_PREFILL_Q8 prefill): ggml_v_expf,
    // each 16-entry run summed by _mm512_reduce_add_ps in float, the runs added in double (n % 16 == 0);
    // false: expf and a double sum per entry (the decode default and the parity mode)
    bool  ggml_avx512    = false;
};
// Optional host mailbox (the decode step's readback without a stream sync): after the outputs,
// the kernel writes host[k] = tag << kRouterMailIdBits | (ids[k] + 1) for k < n_used, with
// tag = (++(*counter)) & kRouterMailTagMask, the launch's sequence number. host is host-mapped
// (device-accessible, coherent) memory; counter is a device int only this kernel advances, so the
// host knows the n-th launch's tag and takes a word only once it carries it (router_mail_id).
constexpr int kRouterMailIdBits = 11;   // id + 1 in [0, 1024]: -1 (only NaN left) is 0
constexpr uint32_t kRouterMailTagMask = (1u << (32 - kRouterMailIdBits)) - 1u;
struct RouterMailbox {
    int32_t* counter = nullptr;
    int32_t* host = nullptr;   // [n_used]
};
// The id of mailbox word w if it carries launch seq's tag, else -2.
inline int router_mail_id(int32_t w, uint64_t seq) {
    const uint32_t u = (uint32_t)w;
    if ((u >> kRouterMailIdBits) != ((uint32_t)seq & kRouterMailTagMask)) return -2;
    return (int)(u & ((1u << kRouterMailIdBits) - 1u)) - 1;
}
void launch_router_topk(const float* logits, const RouterParams& p, int32_t* ids,
                        float* weights, float* probs, cudaStream_t stream,
                        const RouterMailbox* mail = nullptr);
// The same for `rows` rows: logits[r][n_expert] -> ids[r][n_used], weights[r][n_used], one CTA per
// row, each row's bits those of launch_router_topk on it (batched prefill, q4x_prefill.h).
void launch_router_topk_rows(const float* logits, const RouterParams& p, int rows, int32_t* ids,
                             float* weights, cudaStream_t stream);

// ---------------------------------------------------------------------------
// K4-K6: routed experts. `tab` is a device array of 3 * n_used pointers,
// [gate 0..n) [up 0..n) [down 0..n), each at the first byte of the expert's
// Q8_0 slice (the caller applies in_off). Gate/up are ff x hidden, down is
// hidden x ff. Slot k = first + blockIdx.y, so slots can be computed in any
// order or subset as they arrive; results land at slot k regardless.
// act == nullptr: f32 activations (Q8_0 x f32, the ds41 q8_legacy order).
// act != nullptr: Q4X_ACT_Q8 mode; for gate/up act points to the quantized x
// (hidden), for down to the quantized h laid out [n_used][ff].
// ---------------------------------------------------------------------------
struct ExpertShape {
    // Defaults are the Qwen3.8-Flash-Next shape, for the kernel tests; the engine always passes
    // ExpertDims/ExpertShape built from Config (hidden, n_ff_exp).
    int hidden = 2560;
    int ff     = 640;
};
// g[k][ff], u[k][ff] for k in [first, first + count).
void launch_expert_gate_up(const uint8_t* const* tab, int n_used, int first, int count,
                           const float* x, const Q8Act* act, Q8DotOrder order,
                           float* g, float* u, ExpertShape shape, cudaStream_t stream);
// h[i] = silu(g[i]) * u[i] = (g / (1 + expf(-g))) * u over n elements, no clamp.
void launch_expert_silu_glu(const float* g, const float* u, float* h, int n,
                            cudaStream_t stream);
// yd[k][hidden] for k in [first, first + count).
void launch_expert_down(const uint8_t* const* tab, int n_used, int first, int count,
                        const float* h, const Q8Act* act, Q8DotOrder order,
                        float* yd, ExpertShape shape, cudaStream_t stream);
// out[i] = (((w0*yd0[i] + w1*yd1[i]) + w2*yd2[i]) + ...) over slots 0..n_used-1,
// each product rounded before its add (ggml_mul, then the sequential ggml_add
// chain of build_moe_ffn). The order depends only on the slot index.
void launch_expert_weighted_sum(const float* weights, const float* yd, int n_used,
                                int hidden, float* out, cudaStream_t stream);
// Q4X_ROUTE_TAIL_SKIP (approximate, task A1): the router's weights[keep.idx[i]] move to slot i
// for i < keep.n (idx strictly increasing), weights and yd rows [keep.n, n_used) become 0, so
// the weighted sum above adds exactly the kept experts in their router order (a skipped
// expert's weight is dropped, not renormalised). Checks the indices on the host.
struct RouteKeep {
    int n = 0;
    int8_t idx[kMaxExpertUsed] = {};
};
void launch_route_tail_compact(float* weights, float* yd, const RouteKeep& keep, int n_used, int hidden,
                               cudaStream_t stream);

// ---------------------------------------------------------------------------
// K8: shared expert gate. out[i] = moe[i] + sh[i] * sigmoid(*gate_logit),
// sigmoid = 1 / (1 + expf(-x)). gate_logit is a device scalar (K3, rows = 1).
// out may alias moe.
// ---------------------------------------------------------------------------
void launch_shared_gate_add(const float* moe, const float* sh, const float* gate_logit,
                            float* out, int n, cudaStream_t stream);

// ---------------------------------------------------------------------------
// K26: LM head (q4x_head.cu). logits[rows] = W . x, W Q8_0 rows x cols.
// act == nullptr: f32 activations through the ds41 Q8_0 projection kernel.
// act != nullptr: Q4X_ACT_Q8 (K2) with the given order; x is unused.
// Argmax: largest value, ties to the lower index, NaN never wins; writes -1
// when nothing compares (all NaN). `scratch` holds argmax_scratch_floats(n)
// floats on the device.
// ---------------------------------------------------------------------------
void launch_lm_head(const uint8_t* W, const float* x, const Q8Act* act, Q8DotOrder order,
                    float* logits, int rows, int cols, cudaStream_t stream);
size_t argmax_scratch_floats(int n);
void launch_argmax(const float* v, int n, float* scratch, int32_t* out_index,
                   cudaStream_t stream);

} // namespace nt::q4x

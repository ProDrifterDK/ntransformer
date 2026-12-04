#pragma once

// GPU expert kernels per present (gate/up, down) type pair, chosen by a switch at load: (IQ2_S, IQ2_XXS,
// IQ1_M) x Q2_0, MTP fused Q2_0, Q8_0 (DESIGN-v2b 2.2, 2.3). Owner: S4.
//
// Two stages per window, as K4/K5 (q4x_moe.h): gate_up computes h = silu(gate . x) * (up . x) for every
// (token, expert) pair of the window, down computes yd = down . h. The caller quantizes the activations
// before each stage in the form the pair takes (ExpertAct), and applies the router weights and the sum
// over k in k order (K6, launch_expert_weighted_sum), so these kernels never add across experts.
//
// Work unit: one ExpertGroup = one distinct expert of the window and the 1..kExpertMaxCols tokens routed
// to it. Each (token, expert) pair has an output row `slot` (for example token * n_used + k): h is
// [n_slots][ff] and yd [n_slots][hidden], indexed by slot. A window of T tokens reads each distinct
// expert once; a decode step is a window of one token with n_used groups of one token each.
//
// Exactness. Each output value is computed by one warp with the single-token arithmetic of its type,
// whatever the group's token count, the launch's max_nc, the group order or the slots, so a window gives
// the bits of its tokens computed one at a time (I7 rule 3), and runs are repeatable.
//   q8_1 pairs: every gate, up and down row is bitwise the S3a/S3b GEMV (quant::gemv_fn) of that row on
//     the same q8_1 activations, and silu is K5's expression, so a group equals gemv + K5 bitwise.
//   Q8_0 pair: K4/K5's arithmetic (q4x_gemv.cuh row helpers on f32 or Q4X_ACT_Q8 activations), so a
//     decode step equals launch_expert_gate_up + launch_expert_silu_glu + launch_expert_down bitwise.
// The q8_1 pairs differ from the CPU lane (S2's Q8_K / Q8_0 activations, ggml's swiglu) by GEMV-level
// noise; the CPU lane is the parity reference (DESIGN-v2 2.3).
//
// Every launcher is asynchronous on `stream`, never synchronizes, and throws std::invalid_argument on a
// shape or count it cannot handle. A token or slot outside [0, n_tok) / [0, n_slots) is skipped (nothing
// read for it, nothing written); host builders refuse such groups first.

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#include "core/types.h"

namespace nt::moe {

constexpr int kExpertMaxCols = 8;   // tokens of one window routed to one expert (verify windows <= 8)

// One distinct expert of a window. Device memory, an array of n_groups.
struct ExpertGroup {
    const uint8_t* gate = nullptr;   // ff rows x hidden; for a fused pair the gate_up matrix (gate rows, then up rows)
    const uint8_t* up = nullptr;     // ff rows x hidden; unused for a fused pair
    const uint8_t* down = nullptr;   // hidden rows x ff
    int32_t nc = 0;                  // tokens routed to it, 1..kExpertMaxCols
    int32_t tok[kExpertMaxCols] = {};   // activation column of each token
    int32_t slot[kExpertMaxCols] = {};  // output row of each (token, expert) pair
};

// Activation form of a pair's kernels.
//   Q8_1:      llama.cpp's q8_1 blocks (quant::quantize_q8_1): the i-quant and Q2_0 pairs.
//   F32:       f32 activations: the Q8_0 default (K4/K5 q8f32_row, the ds41 q8_legacy order).
//   Q8Avx2:    Q4X_ACT_Q8 Q8_0 activations (K2 quantizer), x86 AVX2 float order.
//   Q8Generic: Q4X_ACT_Q8 Q8_0 activations, ggml generic order.
enum class ExpertAct : int { Q8_1 = 0, F32 = 1, Q8Avx2 = 2, Q8Generic = 3 };

// Activations of one stage, `cols` values per column (hidden for gate_up, ff for down); gate_up reads
// column tok, down reads column slot. Only the pair's form is read: q8_1 = cols / 32 BlockQ8_1 per column;
// f32 = cols floats per column; qs / d = the K2 layout (cols int8 and cols / 32 scales per column).
struct ExpertActs {
    const void*   q8_1 = nullptr;
    const float*  f32  = nullptr;
    const int8_t* qs   = nullptr;
    const float*  d    = nullptr;
};

struct ExpertDims {
    int hidden = 2560;
    int ff     = 640;
};

// The kernels of one (gate/up type, down type) pair, resolved once per expert layer at load.
struct ExpertKernels {
    GGMLType  gate_up = GGMLType::F32;
    GGMLType  down    = GGMLType::F32;
    bool      fused   = false;          // gate and up in one matrix (the MTP pack's gate_up_proj)
    ExpertAct act     = ExpertAct::Q8_1;
    int       id      = -1;             // instance; -1 = unsupported pair
    bool ok() const { return id >= 0; }
};

// Supported: (IQ2_S | IQ2_XXS | IQ1_M, Q2_0, not fused), (Q4_K, Q5_1 | Q8_0 | Q5_K, not fused),
// (IQ4_XS, Q5_K, not fused), (Q5_K, Q8_0, not fused) and (Q2_0, Q2_0, fused) with act Q8_1;
// (Q8_0, Q8_0, not fused) with act F32, Q8Avx2 or Q8Generic. Anything else returns !ok(), and the caller
// refuses the layer naming its tensors.
ExpertKernels expert_kernels(GGMLType gate_up, GGMLType down, bool fused, ExpertAct act);

// Bytes of one gate (or up) row of `hidden` values and of one down row of `ff` values; 0 if !k.ok().
size_t expert_gate_up_row_bytes(const ExpertKernels& k, ExpertDims dims);
size_t expert_down_row_bytes(const ExpertKernels& k, ExpertDims dims);

// h[slot][ff] = (g / (1 + expf(-g))) * u, g = gate . x[tok], u = up . x[tok], for every (tok, slot) of
// groups[0, n_groups). max_nc in 1..kExpertMaxCols, >= every group's nc (it picks the instance; the bits
// do not depend on it). x has n_tok columns of dims.hidden values.
void expert_gate_up(const ExpertKernels& k, const ExpertGroup* groups, int n_groups, int max_nc,
                    const ExpertActs& x, int n_tok, float* h, int n_slots, ExpertDims dims, cudaStream_t stream);

// yd[slot][hidden] = down . h[slot] for every slot of groups[0, n_groups). h has n_slots columns of dims.ff
// values, quantized from gate_up's output in the pair's form.
void expert_down(const ExpertKernels& k, const ExpertGroup* groups, int n_groups, int max_nc,
                 const ExpertActs& h, int n_slots, float* yd, ExpertDims dims, cudaStream_t stream);

// The same down stage of a q8_1 pair on gate_up's f32 output h ([n_slots][ff]): each CTA quantizes its
// groups' columns with quant::quantize_q8_1's arithmetic into LDS, so the result equals
// quant::quantize_q8_1 + expert_down bitwise without the separate quantize launch. Supported for q8_1
// pairs with ff / 32 <= 32 (expert_down_f32h_supported); the caller keeps the two-launch path otherwise.
bool expert_down_f32h_supported(const ExpertKernels& k, ExpertDims dims);
void expert_down_f32h(const ExpertKernels& k, const ExpertGroup* groups, int n_groups, int max_nc, const float* h,
                      int n_slots, float* yd, ExpertDims dims, cudaStream_t stream);

} // namespace nt::moe

#pragma once

// qwen4exp MTP draft block (DESIGN-v2b 5, task Q7c). Owner: Q7c.
//
// The head is Strata's `qwen4exp-mtp` GGUF (docs/QWEN4EXP_MTP.md section 4): one decoder layer of the
// model's own shape (full attention, hyper-connections, n_expert routed experts in the fused
// gate_up layout, a shared expert) plus the fc/norm input branches. It has no embedding and no LM
// head: drafts use the model's. Cell i pairs the model's final multi-stream residual R_i with the
// token at position i + 1 at rope position i (vLLM's convention, Strata's mtp.hpp); its output
// predicts the token at i + 2, and its own residual feeds the next draft step:
//
//   e = fc_embedding(rms(embed(tok)) * w_e)      h_s = fc_hidden(rms_HD(R)[s] * w_h)   (per stream s)
//   R = h + e  ->  attention mixer  ->  attention over its own K/V (dense, cells 0..i)  ->  FFN mixer
//   ->  MoE (router top-k, the routed experts, the gated shared expert)  ->  R += ...  ->  final
//   mixer  ->  the model's LM head
//
// Two files ship the same 31-tensor layout: the Flash-Next pack (BF16 dense, Q2_0 fused experts,
// BF16 routers, norms stored as the raw Gemma w the runtime folds to 1 + w) and the Qwen4-35B-A3B
// release (Q8_0 dense, Q8_0 experts, F32 routers, norms already folded). mtp_contract lists the
// accepted types per tensor; the block uploads each one as its kernel needs it and never
// requantises. The attention is dense over every cell (Strata's choice): identical to the model's
// sparse selection below the QSA threshold, a draft-quality difference above it. Every kernel is
// an existing engine kernel (HC K9-K11, K18-K20, the router, S4's expert instances, the dense
// GEMVs) except two small ones in q4x_mtp.cu. A wrong block can only lower acceptance: the verify
// window decides every emitted token.

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "q4x_attn.h"
#include "q4x_dense.h"
#include "q4x_hc.h"
#include "q4x_moe.h"

namespace nt {
class GGUFLoader;
}

namespace nt::q4x {

struct Config;

// What the block does with a contract tensor. Only the three indexer tensors are checked and not
// uploaded; the rest is uploaded verbatim, widened or split (see mtp_contract).
enum class MtpKind {
    Dense,        // a GEMV matrix, uploaded with the file's type
    Norm,         // F32 gamma (the 1 + w fold of a raw checkpoint pack is decided at load)
    Router,       // F32 [H, 1] / [H, E] gate, F32 on the device (BF16 widened, F32 verbatim)
    ExpertGateUp, // routed experts, fused gate_up rows [H, 2 * ff, E]
    ExpertDown,   // routed experts, down rows [ff, H, E]
    Indexer,      // checked, never uploaded
};

// One tensor of the head's contract. `types` are the accepted file types in preference order
// (the routers take F32 or BF16, the routed experts the pairs moe::expert_kernels wires, the
// dense matrices Q8_0 or BF16); `ne` is the shape mx::Config-derived geometry requires.
struct MtpWant {
    std::string name;
    std::vector<GGMLType> types;
    std::vector<int64_t> ne;
    MtpKind kind = MtpKind::Dense;
};

// The head's contract for cfg: names, accepted types and shapes, every shape derived from the
// model's hparams (never from a shipped model's numbers). Exposed for
// tests/test_q4x_mtp_contract.cpp, which builds it for both shipped geometries with no GPU.
std::vector<MtpWant> mtp_contract(const Config& cfg);

// Checks a head against the contract (architecture, the 31 names, types and shapes derived from
// the model's hparams, i.e. n_embd, hc, low rank, heads, n_expert and the expert widths; the head
// has no vocabulary tensor, so the vocabulary is the model's by construction). Returns the device
// bytes the block allocates at context ctx; 0 with *err naming the first mismatch.
uint64_t mtp_head_check(const GGUFLoader& head, const Config& cfg, int ctx, std::string* err);
// --inspect --mtp-head: the head's tensors (name, type, ne, bytes) and the check's verdict.
void mtp_head_print(const GGUFLoader& head, const Config& cfg, FILE* out);

// Engine resources the block uses, all on the engine's stream.
struct MtpEnv {
    cudaStream_t s = nullptr;
    const ActQ8Ctx* act = nullptr;   // the engine's GEMV activation context (scratch reused in order)
    HcDims hd;
    HcMixScratch hcs;
    AttnShape ashape;
    RouterParams rp;
    DenseW w_out;                    // the model's LM head
    int vocab = 0;
};

class MtpBlock {
public:
    // Uploads the head (checked first; throws std::runtime_error naming the mismatch).
    MtpBlock(const GGUFLoader& head, const Config& cfg, int ctx);
    ~MtpBlock();
    MtpBlock(const MtpBlock&) = delete;
    MtpBlock& operator=(const MtpBlock&) = delete;

    size_t device_bytes() const { return dev_bytes_; }
    int ctx() const { return ctx_; }

    // Cell `cell` (< ctx): its input residual R from Rin ([hc * n_embd], may be R()) and the
    // token's embedding emb ([n_embd]); the attention mixer's output; K/V appended at the cell.
    void front(int cell, const float* Rin, const float* emb, const MtpEnv& e);
    // After front(cell) for the same cell: attention over cells 0..cell, the FFN mixer, the MoE
    // block, the final mixer and the LM head. R() becomes the layer's output residual (the next
    // draft step's Rin), logits() the draft's logits, and the device words out_id / out_prob the
    // argmax (ties to the lower id) and its softmax probability.
    void rest(int cell, const MtpEnv& e);

    const float* R() const { return R_; }
    const float* logits() const { return logits_; }
    const int32_t* out_id() const { return out_id_; }
    const float* out_prob() const { return out_prob_; }

    // The block's own attention cache, [n_head_kv][ctx][head_dim] fp16 per K and V (front() appends
    // cell `cell`; rest() reads cells 0..cell). The prefix snapshot (q4x_forward.cpp) copies cells
    // [0, cells) to the host and back; nothing else writes this cache.
    AttnKvCache& kv() { return kv_; }
    const AttnKvCache& kv() const { return kv_; }

    struct Impl;

private:
    Impl* w_ = nullptr;   // weights
    int ctx_ = 0;
    size_t dev_bytes_ = 0;
    // device state and scratch
    AttnKvCache kv_;
    float *R_ = nullptr, *hn_ = nullptr, *en_ = nullptr, *e2_ = nullptr, *m_ = nullptr, *inj_ = nullptr;
    float *m2_ = nullptr, *inj2_ = nullptr, *qf_ = nullptr, *kr_ = nullptr, *vr_ = nullptr, *q_out_ = nullptr;
    float *gate_out_ = nullptr, *k_out_ = nullptr, *attn_o_ = nullptr, *y_ = nullptr, *rlog_ = nullptr;
    float *ew_ = nullptr, *eh_ = nullptr, *yd_ = nullptr, *moe_ = nullptr, *sg_ = nullptr, *su_ = nullptr;
    float *sh_h_ = nullptr, *sh_ = nullptr, *gl_ = nullptr, *sample_ = nullptr, *logits_ = nullptr;
    float *amax_scratch_ = nullptr, *out_prob_ = nullptr;
    int32_t *eids_ = nullptr, *out_id_ = nullptr, *pos4_ = nullptr;
    uint8_t* xq_ = nullptr;   // q8_1 activations of the routed experts
    void* groups_ = nullptr;  // device moe::ExpertGroup[n_used]
    int32_t* h_pos4_ = nullptr;   // pinned ring of staged positions
    int pos_slot_ = 0;
    std::vector<void*> owned_;
    void* dalloc(size_t bytes);
};

} // namespace nt::q4x

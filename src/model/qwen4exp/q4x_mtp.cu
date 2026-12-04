// qwen4exp MTP draft block (task Q7c), see q4x_mtp.h. Built in ntransformer_q4x_precise.

#include "q4x_mtp.h"
#include "q4x_config.h"

#include "model/loader.h"
#include "moe/expert_kernels.h"
#include "quant/gpu/gemv.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace nt::q4x {

struct MtpBlock::Impl {
    DenseW fc_e, fc_h, wq, wk, wv, wo, sh_gate, sh_up, sh_down;
    const float *norm_e = nullptr, *norm_h = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    const float *router = nullptr, *sh_gate_inp = nullptr;
    HcMixWeights hc_attn, hc_ffn, hc_head;
    const uint8_t *gu = nullptr, *dn = nullptr;
    size_t gu_bytes = 0, dn_bytes = 0;   // one expert's fused gate_up / down
    size_t gu_up_off = 0;                // 0: fused; else bytes from an expert's gate rows to its up rows
    moe::ExpertKernels xk;
    int H = 0, HD = 0, hc = 0, E = 0, n_used = 0, ff = 0, ffs = 0, nq = 0, nkv = 0;
    float eps = 1e-6f;
};

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("qwen4exp mtp: ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kThreads = 256;
constexpr int kPosSlots = 16;   // staged positions in flight between two syncs (<= 2 windows of fronts)

const char* kArch = "qwen4exp-mtp";

// Accepted file types per role, each limited to what the kernel that runs the tensor is wired for.
// Dense: Q8_0 (the release) and BF16 (the Flash-Next pack), the two types the dense GEMVs run.
// Norms: F32 (a 1-D float tensor is F32 in every GGUF). Routers: F32 (the release) or BF16 (the
// Flash-Next pack), both uploaded as F32. Routed experts: the individual halves of the pairs
// moe::expert_kernels wires -- fused Q2_0/Q2_0, Q8_0/Q8_0, (Q4_K, Q8_0 | Q5_1), (Q5_K, Q8_0) and
// (IQ2_S | IQ2_XXS | IQ1_M, Q2_0). Q4_0, Q6_K and the rest are not wired: such a head is refused
// by name rather than requantised at load.
const std::vector<GGMLType> kDense = {GGMLType::Q8_0, GGMLType::BF16};
const std::vector<GGMLType> kNorm  = {GGMLType::F32};
const std::vector<GGMLType> kGate  = {GGMLType::F32, GGMLType::BF16};
const std::vector<GGMLType> kGu    = {GGMLType::Q2_0, GGMLType::Q8_0, GGMLType::Q4_K, GGMLType::Q5_K,
                                      GGMLType::IQ2_S, GGMLType::IQ2_XXS, GGMLType::IQ1_M};
const std::vector<GGMLType> kDn    = {GGMLType::Q2_0, GGMLType::Q8_0, GGMLType::Q5_1};

std::string type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32: return "F32";
        case GGMLType::F16: return "F16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q4_1: return "Q4_1";
        case GGMLType::Q5_0: return "Q5_0";
        case GGMLType::Q5_1: return "Q5_1";
        case GGMLType::Q8_0: return "Q8_0";
        case GGMLType::Q4_K: return "Q4_K";
        case GGMLType::Q5_K: return "Q5_K";
        case GGMLType::Q6_K: return "Q6_K";
        case GGMLType::Q2_0: return "Q2_0";
        case GGMLType::IQ2_S: return "IQ2_S";
        case GGMLType::IQ2_XXS: return "IQ2_XXS";
        case GGMLType::IQ1_M: return "IQ1_M";
        case GGMLType::BF16: return "BF16";
        default: return "type " + std::to_string((int)t);
    }
}

std::string type_list(const std::vector<GGMLType>& ts) {
    std::string s;
    for (size_t i = 0; i < ts.size(); ++i) s += (i ? ", " : "") + type_name(ts[i]);
    return s;
}

// Why a tensor accepts the types it does; appended to the refusal so the file's producer knows
// what to emit (this loader never requantises a type it does not take).
const char* type_hint(MtpKind k) {
    switch (k) {
        case MtpKind::Dense: return "the dense GEMVs run Q8_0 and BF16";
        case MtpKind::Norm: return "a 1-D gamma is F32 in GGUF";
        case MtpKind::Router: return "the router and the shared gate are F32 or BF16 on the device";
        case MtpKind::ExpertGateUp: return "the gate/up half of a pair moe::expert_kernels wires";
        case MtpKind::ExpertDown: return "the down half of a pair moe::expert_kernels wires";
        default: return "an indexer tensor of the release";
    }
}

// The kernels of the head's routed experts for the file's (gate_up, down) types. The head stores
// the fused gate_up layout; S4 takes it fused only for Q2_0 (act q8_1) and otherwise splits it
// into gate rows then up rows, which is the same file bytes. Q8_0 runs on f32 activations (the
// type's default arithmetic); the K-quant pairs run on q8_1.
moe::ExpertKernels expert_pair(GGMLType gu, GGMLType dn) {
    if (gu == GGMLType::Q2_0 && dn == GGMLType::Q2_0)
        return moe::expert_kernels(gu, dn, true, moe::ExpertAct::Q8_1);
    if (gu == GGMLType::Q8_0 && dn == GGMLType::Q8_0)
        return moe::expert_kernels(gu, dn, false, moe::ExpertAct::F32);
    return moe::expert_kernels(gu, dn, false, moe::ExpertAct::Q8_1);
}

int64_t elems(const std::vector<int64_t>& ne) {
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    return n;
}
size_t rows_of(const std::vector<int64_t>& ne) {
    return ne.size() < 2 ? 1 : (size_t)elems(std::vector<int64_t>(ne.begin() + 1, ne.end()));
}

// Bytes of the tensor in the file: one row of the type's block geometry, then the rows.
size_t expected_bytes(const MtpWant& w, GGMLType t, const moe::ExpertKernels& xk, moe::ExpertDims dims) {
    switch (w.kind) {
        case MtpKind::Norm: return (size_t)elems(w.ne) * 4;
        case MtpKind::Router: return (size_t)elems(w.ne) * (t == GGMLType::F32 ? 4 : 2);
        case MtpKind::ExpertGateUp: return moe::expert_gate_up_row_bytes(xk, dims) * rows_of(w.ne);
        case MtpKind::ExpertDown: return moe::expert_down_row_bytes(xk, dims) * rows_of(w.ne);
        default: return dense_row_bytes(t, w.ne[0]) * rows_of(w.ne);
    }
}

// The contract of docs/QWEN4EXP_MTP.md section 4, every shape derived from the model's hparams
// (n_embd, hc count and low rank, the head counts, n_expert and the expert widths) and every type
// list limited to what the kernels that run the tensor are wired for. The routers take F32 (the
// release) or BF16 (the Flash-Next pack); the dense matrices Q8_0 (the release) or BF16; the
// norms F32 only; the routed experts a (gate_up, down) pair moe::expert_kernels wires.
std::vector<MtpWant> contract_impl(const Config& c) {
    const int64_t H = c.hidden, HD = (int64_t)c.hc_mult * c.hidden, LR = c.hc_low_rank, hc = c.hc_mult;
    const int64_t D = c.head_dim_k, NQ = (int64_t)c.n_head * D, NKV = (int64_t)c.n_head_kv * D;
    const int64_t FF = c.n_ff_exp, FS = c.n_ff_shexp, E = c.n_expert, IHD = c.indexer_head_dim;
    const int64_t IDX = (int64_t)c.indexer_n_head * IHD + IHD;
    std::vector<MtpWant> w = {
        {"mtp.fc_embedding.weight", kDense, {H, H}, MtpKind::Dense},
        {"mtp.fc_hidden.weight", kDense, {H, H}, MtpKind::Dense},
        {"mtp.hyper_connection_mixer.hc_norm.weight", kNorm, {HD}, MtpKind::Norm},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", kDense, {HD, LR}, MtpKind::Dense},
        {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", kDense, {LR, HD}, MtpKind::Dense},
        {"mtp.layers.0.mlp.experts.down_proj", kDn, {FF, H, E}, MtpKind::ExpertDown},
        {"mtp.layers.0.mlp.experts.gate_up_proj", kGu, {H, 2 * FF, E}, MtpKind::ExpertGateUp},
        {"mtp.layers.0.mlp.gate.weight", kGate, {H, E}, MtpKind::Router},
        {"mtp.layers.0.mlp.shared_expert.down_proj.weight", kDense, {FS, H}, MtpKind::Dense},
        {"mtp.layers.0.mlp.shared_expert.gate_proj.weight", kDense, {H, FS}, MtpKind::Dense},
        {"mtp.layers.0.mlp.shared_expert.up_proj.weight", kDense, {H, FS}, MtpKind::Dense},
        {"mtp.layers.0.mlp.shared_expert_gate.weight", kGate, {H, 1}, MtpKind::Router},
        {"mtp.layers.0.self_attn.indexer.index_qk_proj.weight", kDense, {H, IDX}, MtpKind::Indexer},
        {"mtp.layers.0.self_attn.indexer.k_layernorm.weight", kNorm, {IHD}, MtpKind::Indexer},
        {"mtp.layers.0.self_attn.indexer.q_layernorm.weight", kNorm, {IHD}, MtpKind::Indexer},
        {"mtp.layers.0.self_attn.k_norm.weight", kNorm, {D}, MtpKind::Norm},
        {"mtp.layers.0.self_attn.k_proj.weight", kDense, {H, NKV}, MtpKind::Dense},
        {"mtp.layers.0.self_attn.o_proj.weight", kDense, {NQ, H}, MtpKind::Dense},
        {"mtp.layers.0.self_attn.q_norm.weight", kNorm, {D}, MtpKind::Norm},
        {"mtp.layers.0.self_attn.q_proj.weight", kDense, {H, 2 * NQ}, MtpKind::Dense},
        {"mtp.layers.0.self_attn.v_proj.weight", kDense, {H, NKV}, MtpKind::Dense},
        {"mtp.pre_fc_norm_embedding.weight", kNorm, {H}, MtpKind::Norm},
        {"mtp.pre_fc_norm_hidden.weight", kNorm, {HD}, MtpKind::Norm},
    };
    for (const char* side : {"attn", "mlp"}) {
        const std::string p = std::string("mtp.layers.0.") + side + "_hyper_connection.";
        w.push_back({p + "block_inject_weight.weight", kDense, {HD, hc}, MtpKind::Dense});
        w.push_back({p + "hc_norm.weight", kNorm, {HD}, MtpKind::Norm});
        w.push_back({p + "input_mix_weight_down.weight", kDense, {HD, LR}, MtpKind::Dense});
        w.push_back({p + "input_mix_weight_up.weight", kDense, {LR, HD}, MtpKind::Dense});
    }
    return w;
}

} // namespace

std::vector<MtpWant> mtp_contract(const Config& cfg) { return contract_impl(cfg); }

namespace {

std::string ne_str(const std::vector<int64_t>& ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); ++i) s += (i ? ", " : "") + std::to_string(ne[i]);
    return s + "]";
}

// Device bytes of the block's own scratch and K/V at ctx (MtpBlock's allocations besides the weights).
uint64_t state_bytes(const Config& c, int ctx) {
    const uint64_t H = c.hidden, HD = (uint64_t)c.hc_mult * c.hidden, D = c.head_dim_k;
    const uint64_t NQ = (uint64_t)c.n_head * D, NKV = (uint64_t)c.n_head_kv * D, nu = c.n_expert_used;
    uint64_t f = 2 * HD + 8 * H + 2 * (uint64_t)c.hc_mult + 2 * NQ + 3 * NKV + 3 * NQ + c.n_expert + 2 * nu +
                 nu * c.n_ff_exp + nu * H + 3 * (uint64_t)c.n_ff_shexp + 1 + (uint64_t)c.vocab_size +
                 argmax_scratch_floats(c.vocab_size) + 1;
    return f * 4 + 2 * NKV * (uint64_t)ctx * 2 + dense_xq_bytes(H) + nu * sizeof(moe::ExpertGroup) + (16u << 10);
}

// R[s][i] += e[i] for every stream s.
__global__ void k_mtp_add_streams(float* __restrict__ R, const float* __restrict__ e, int n, int hc) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * hc) return;
    R[idx] = R[idx] + e[idx % n];
}

// One ExpertGroup per routed slot k (one token, column 0, output row k), from the router's device
// ids: no host readback. An id outside [0, n_expert) gets token -1, which the S4 kernels skip.
// up_off 0 is a fused gate_up (up unused); else `up` is the expert's gate rows plus up_off.
__global__ void k_mtp_groups(const int32_t* __restrict__ ids, int n_used, int n_expert, const uint8_t* gu,
                             size_t gu_bytes, size_t up_off, const uint8_t* dn, size_t dn_bytes,
                             moe::ExpertGroup* __restrict__ g) {
    const int k = threadIdx.x;
    if (k >= n_used) return;
    const int id = ids[k];
    const bool ok = id >= 0 && id < n_expert;
    moe::ExpertGroup x;
    x.gate = gu + (ok ? (size_t)id * gu_bytes : 0);
    x.up = ok && up_off ? x.gate + up_off : nullptr;
    x.down = dn + (ok ? (size_t)id * dn_bytes : 0);
    x.nc = 1;
    x.tok[0] = ok ? 0 : -1;
    x.slot[0] = k;
    g[k] = x;
}

// p = softmax(v)[*id] = 1 / sum_i exp(v[i] - v[*id]) (v[*id] is the maximum); NaN entries are skipped.
// 0 when id is outside [0, n).
__global__ void k_mtp_top_prob(const float* __restrict__ v, int n, const int32_t* __restrict__ id,
                               float* __restrict__ prob) {
    __shared__ float sh[kThreads];
    const int i0 = *id;
    if (i0 < 0 || i0 >= n) {
        if (threadIdx.x == 0) *prob = 0.0f;
        return;
    }
    const float m = v[i0];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n; i += kThreads) {
        const float x = v[i];
        if (x == x) acc += expf(x - m);
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int o = kThreads / 2; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) *prob = sh[0] > 0.0f ? 1.0f / sh[0] : 0.0f;
}

} // namespace

uint64_t mtp_head_check(const GGUFLoader& head, const Config& cfg, int ctx, std::string* err) {
    const std::string arch = head.kv_string("general.architecture", "");
    if (arch != kArch) {
        *err = "general.architecture is '" + arch + "', not '" + kArch + "'";
        return 0;
    }
    const std::vector<MtpWant> want = mtp_contract(cfg);
    const std::vector<std::string> names = head.tensor_names();
    if (names.size() != want.size()) {
        *err = "the head has " + std::to_string(names.size()) + " tensors, the contract " + std::to_string(want.size());
        return 0;
    }
    // Types and shapes first: the routed experts' kernels are resolved from the file's two types.
    for (const MtpWant& w : want) {
        const GGUFTensorInfo* ti = head.tensor_info(w.name);
        if (!ti) {
            *err = "missing tensor " + w.name;
            return 0;
        }
        if (std::find(w.types.begin(), w.types.end(), ti->ggml_type) == w.types.end()) {
            *err = w.name + " has type " + type_name(ti->ggml_type) + " (" + std::to_string((int)ti->ggml_type) +
                   "), the contract takes " + type_list(w.types) + ": " + type_hint(w.kind) +
                   " (the loader never requantises; " + std::to_string((int)ti->ggml_type) + " is not wired)";
            return 0;
        }
        if (ti->shape != w.ne) {
            *err = w.name + " has ne " + ne_str(ti->shape) + ", the model needs " + ne_str(w.ne) +
                   " (n_embd/n_expert/hc/low_rank of the model: " + std::to_string(cfg.hidden) + "/" +
                   std::to_string(cfg.n_expert) + "/" + std::to_string(cfg.hc_mult) + "/" +
                   std::to_string(cfg.hc_low_rank) + ")";
            return 0;
        }
    }
    const GGUFTensorInfo* gu = head.tensor_info("mtp.layers.0.mlp.experts.gate_up_proj");
    const GGUFTensorInfo* dn = head.tensor_info("mtp.layers.0.mlp.experts.down_proj");
    const moe::ExpertDims dims{cfg.hidden, cfg.n_ff_exp};
    const moe::ExpertKernels xk = expert_pair(gu->ggml_type, dn->ggml_type);
    if (!xk.ok()) {
        *err = "the routed experts' types " + type_name(gu->ggml_type) + "/" + type_name(dn->ggml_type) +
               " have no S4 kernel; the wired pairs are Q2_0/Q2_0 (fused), Q8_0/Q8_0, Q4_K/Q8_0, Q4_K/Q5_1, "
               "Q5_K/Q8_0 and IQ2_S|IQ2_XXS|IQ1_M/Q2_0";
        return 0;
    }
    // The decode path's down stage reads gate_up's f32 h in place (expert_down_f32h) on the q8_1
    // pairs; a wider expert width would need the two-launch path, which nothing ships.
    if (xk.act == moe::ExpertAct::Q8_1 && !moe::expert_down_f32h_supported(xk, dims)) {
        *err = "the routed experts' f32-h down kernel needs ff / 32 <= 32 (ff is " + std::to_string(dims.ff) + ")";
        return 0;
    }
    // HcMixWeights uploads one type for a mixer's down / up / inject matrices.
    for (const char* p : {"mtp.hyper_connection_mixer.", "mtp.layers.0.attn_hyper_connection.",
                          "mtp.layers.0.mlp_hyper_connection."}) {
        const std::string down = std::string(p) + "input_mix_weight_down.weight";
        const GGMLType t = head.tensor_info(down)->ggml_type;
        for (const char* s : {"input_mix_weight_up.weight", "block_inject_weight.weight"}) {
            const GGUFTensorInfo* o = head.tensor_info(std::string(p) + s);
            if (o && o->ggml_type != t) {
                *err = std::string(p) + s + " has type " + type_name(o->ggml_type) + ", " + down + " has " +
                       type_name(t) + " (a mixer's down/up/inject matrices share one type)";
                return 0;
            }
        }
    }
    uint64_t bytes = 0;
    for (const MtpWant& w : want) {
        const GGUFTensorInfo* ti = head.tensor_info(w.name);
        const size_t nb = expected_bytes(w, ti->ggml_type, xk, dims);
        if (nb == 0 || ti->nbytes != nb || !head.tensor_data(w.name)) {
            *err = w.name + " has " + std::to_string(ti->nbytes) + " bytes, its type and ne give " + std::to_string(nb);
            return 0;
        }
        // Uploaded: everything but the unused indexer; the routers always as F32 on the device.
        if (w.kind == MtpKind::Indexer) continue;
        bytes += (w.kind == MtpKind::Router) ? (size_t)elems(w.ne) * 4 : nb;
    }
    if (cfg.head_dim_k != kAttnHeadDim) {
        *err = "the attention kernels need head_dim " + std::to_string(kAttnHeadDim);
        return 0;
    }
    return bytes + state_bytes(cfg, ctx);
}

void mtp_head_print(const GGUFLoader& head, const Config& cfg, FILE* out) {
    fprintf(out, "\n== MTP head (%s) ==\n", head.kv_string("general.architecture", "?").c_str());
    for (const char* k : {"strata.mtp.source", "strata.mtp.source_sha256", "strata.mtp.expert_format",
                          "strata.mtp.expert_quantizer"})
        fprintf(out, "  %s = %s\n", k, head.kv_string(k, "(absent)").c_str());
    std::vector<std::string> names = head.tensor_names();
    std::sort(names.begin(), names.end());
    for (const std::string& n : names) {
        const GGUFTensorInfo* ti = head.tensor_info(n);
        fprintf(out, "  %-64s type %2d ne %-20s %12zu B\n", n.c_str(), (int)ti->ggml_type, ne_str(ti->shape).c_str(),
                ti->nbytes);
    }
    std::string err;
    const uint64_t b = mtp_head_check(head, cfg, 4096, &err);
    if (b) fprintf(out, "  contract: OK (%zu tensors; device bytes at ctx 4096: %.3f GB)\n", names.size(), b / 1e9);
    else fprintf(out, "  contract: REFUSED: %s\n", err.c_str());
}

void* MtpBlock::dalloc(size_t bytes) {
    void* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(bytes, 16)), "cudaMalloc");
    dev_bytes_ += std::max<size_t>(bytes, 16);
    owned_.push_back(p);
    return p;
}

MtpBlock::MtpBlock(const GGUFLoader& head, const Config& cfg, int ctx) : w_(new Impl), ctx_(ctx) {
    std::string err;
    if (!mtp_head_check(head, cfg, ctx, &err)) {
        delete w_;
        w_ = nullptr;
        throw std::runtime_error("qwen4exp mtp: head refused: " + err);
    }
    try {
        Impl& w = *w_;
        w.H = cfg.hidden;
        w.hc = cfg.hc_mult;
        w.HD = w.hc * w.H;
        w.E = cfg.n_expert;
        w.n_used = cfg.n_expert_used;
        w.ff = cfg.n_ff_exp;
        w.ffs = cfg.n_ff_shexp;
        w.nq = cfg.n_head * cfg.head_dim_k;
        w.nkv = cfg.n_head_kv * cfg.head_dim_k;
        w.eps = cfg.norm_eps;
        auto ti = [&](const std::string& n) { return head.tensor_info(n); };
        auto raw = [&](const std::string& n) -> const uint8_t* {
            const GGUFTensorInfo* t = ti(n);
            void* d = dalloc(t->nbytes);
            ck(cudaMemcpy(d, head.tensor_data(n), t->nbytes, cudaMemcpyHostToDevice), "upload");
            return static_cast<const uint8_t*>(d);
        };
        // A dense matrix, uploaded as the file stores it: the GEMV reads the type from DenseW.
        auto dense_w = [&](const std::string& n) { return DenseW{raw(n), ti(n)->ggml_type}; };
        // F32 gamma. The Flash-Next pack was cut from the raw HF tensors, whose norms are the
        // Gemma-style w the runtime adds 1 to (Strata's mtp_rt.py); the release is an already
        // converted GGUF, whose converter folded each gamma to 1 + w (llama.cpp qwen4exp.cpp
        // build_hc_mix), so its values are used verbatim. The strata.mtp.* keys mark the raw pack
        // (docs/QWEN4EXP_MTP.md section 4).
        const bool fold_norm = !head.kv_string("strata.mtp.source", "").empty();
        auto norm = [&](const std::string& n) -> const float* {
            const GGUFTensorInfo* t = ti(n);
            std::vector<float> h(t->nbytes / 4);
            std::memcpy(h.data(), head.tensor_data(n), t->nbytes);
            if (fold_norm) for (float& x : h) x += 1.0f;
            void* d = dalloc(t->nbytes);
            ck(cudaMemcpy(d, h.data(), t->nbytes, cudaMemcpyHostToDevice), "upload");
            return static_cast<const float*>(d);
        };
        // The router / shared gate on the device as F32: F32 verbatim, BF16 widened exactly.
        auto gate_f32 = [&](const std::string& n) -> const float* {
            const GGUFTensorInfo* t = ti(n);
            if (t->ggml_type == GGMLType::F32) return reinterpret_cast<const float*>(raw(n));
            const uint16_t* s = static_cast<const uint16_t*>(head.tensor_data(n));
            std::vector<float> h(t->nbytes / 2);
            for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_fp32_host(s[i]);
            void* d = dalloc(h.size() * 4);
            ck(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "upload");
            return static_cast<const float*>(d);
        };
        const std::string L0 = "mtp.layers.0.";
        w.fc_e = dense_w("mtp.fc_embedding.weight");
        w.fc_h = dense_w("mtp.fc_hidden.weight");
        w.norm_e = norm("mtp.pre_fc_norm_embedding.weight");
        w.norm_h = norm("mtp.pre_fc_norm_hidden.weight");
        auto mix = [&](const std::string& p, bool inject, HcMixWeights& m) {
            m.norm = norm(p + "hc_norm.weight");
            m.down = raw(p + "input_mix_weight_down.weight");
            m.up = raw(p + "input_mix_weight_up.weight");
            m.inject = inject ? raw(p + "block_inject_weight.weight") : nullptr;
            m.type = ti(p + "input_mix_weight_down.weight")->ggml_type;
        };
        mix(L0 + "attn_hyper_connection.", true, w.hc_attn);
        mix(L0 + "mlp_hyper_connection.", true, w.hc_ffn);
        mix("mtp.hyper_connection_mixer.", false, w.hc_head);
        w.wq = dense_w(L0 + "self_attn.q_proj.weight");
        w.wk = dense_w(L0 + "self_attn.k_proj.weight");
        w.wv = dense_w(L0 + "self_attn.v_proj.weight");
        w.wo = dense_w(L0 + "self_attn.o_proj.weight");
        w.q_norm = norm(L0 + "self_attn.q_norm.weight");
        w.k_norm = norm(L0 + "self_attn.k_norm.weight");
        w.router = gate_f32(L0 + "mlp.gate.weight");
        w.sh_gate_inp = gate_f32(L0 + "mlp.shared_expert_gate.weight");
        w.sh_gate = dense_w(L0 + "mlp.shared_expert.gate_proj.weight");
        w.sh_up = dense_w(L0 + "mlp.shared_expert.up_proj.weight");
        w.sh_down = dense_w(L0 + "mlp.shared_expert.down_proj.weight");
        w.gu = raw(L0 + "mlp.experts.gate_up_proj");
        w.dn = raw(L0 + "mlp.experts.down_proj");
        w.gu_bytes = ti(L0 + "mlp.experts.gate_up_proj")->nbytes / (size_t)w.E;
        w.dn_bytes = ti(L0 + "mlp.experts.down_proj")->nbytes / (size_t)w.E;
        const moe::ExpertDims xd{w.H, w.ff};
        w.xk = expert_pair(ti(L0 + "mlp.experts.gate_up_proj")->ggml_type, ti(L0 + "mlp.experts.down_proj")->ggml_type);
        if (!w.xk.ok())
            throw std::runtime_error("qwen4exp mtp: no S4 kernel for the routed experts (mtp_head_check took the types)");
        // The fused gate_up rows are the gate's ff rows then the up's: the split pairs point `up`
        // at the row after the gate. The fused Q2_0 instance reads both halves itself.
        w.gu_up_off = w.xk.fused ? 0 : (size_t)w.ff * moe::expert_gate_up_row_bytes(w.xk, xd);

        const int H = w.H, nu = w.n_used;
        auto f = [&](size_t n) { return static_cast<float*>(dalloc(n * sizeof(float))); };
        const size_t kvn = (size_t)cfg.n_head_kv * ctx * cfg.head_dim_k;
        kv_.k = static_cast<__half*>(dalloc(kvn * sizeof(__half)));
        kv_.v = static_cast<__half*>(dalloc(kvn * sizeof(__half)));
        kv_.capacity = ctx;
        R_ = f(w.HD);
        hn_ = f(w.HD);
        en_ = f(H);
        e2_ = f(H);
        m_ = f(H);
        inj_ = f(w.hc);
        m2_ = f(H);
        inj2_ = f(w.hc);
        qf_ = f(2 * (size_t)w.nq);
        kr_ = f(w.nkv);
        vr_ = f(w.nkv);
        q_out_ = f(w.nq);
        gate_out_ = f(w.nq);
        k_out_ = f(w.nkv);
        attn_o_ = f(w.nq);
        y_ = f(H);
        rlog_ = f(w.E);
        ew_ = f(nu);
        eids_ = static_cast<int32_t*>(dalloc(nu * sizeof(int32_t)));
        eh_ = f((size_t)nu * w.ff);
        yd_ = f((size_t)nu * H);
        moe_ = f(H);
        sg_ = f(w.ffs);
        su_ = f(w.ffs);
        sh_h_ = f(w.ffs);
        sh_ = f(H);
        gl_ = f(1);
        sample_ = f(H);
        logits_ = f(cfg.vocab_size);
        amax_scratch_ = f(argmax_scratch_floats(cfg.vocab_size));
        out_prob_ = f(1);
        out_id_ = static_cast<int32_t*>(dalloc(sizeof(int32_t)));
        pos4_ = static_cast<int32_t*>(dalloc(4 * sizeof(int32_t)));
        xq_ = static_cast<uint8_t*>(dalloc(dense_xq_bytes(H)));
        groups_ = dalloc((size_t)nu * sizeof(moe::ExpertGroup));
        // qf_ is read (not used) by the K front's norm/rope launch before the first q projection.
        ck(cudaMemset(qf_, 0, 2 * (size_t)w.nq * sizeof(float)), "cudaMemset");
        ck(cudaHostAlloc(reinterpret_cast<void**>(&h_pos4_), kPosSlots * 4 * sizeof(int32_t), cudaHostAllocDefault),
           "cudaHostAlloc");
        ck(cudaDeviceSynchronize(), "mtp upload sync");   // the memset (legacy stream) before any use on s
    } catch (...) {
        for (void* p : owned_) (void)cudaFree(p);
        owned_.clear();
        if (h_pos4_) (void)cudaFreeHost(h_pos4_);
        delete w_;
        w_ = nullptr;
        throw;
    }
}

MtpBlock::~MtpBlock() {
    (void)cudaDeviceSynchronize();
    for (void* p : owned_) (void)cudaFree(p);
    if (h_pos4_) (void)cudaFreeHost(h_pos4_);
    delete w_;
}

void MtpBlock::front(int cell, const float* Rin, const float* emb, const MtpEnv& e) {
    const Impl& w = *w_;
    if (cell < 0 || cell >= ctx_) throw std::out_of_range("qwen4exp mtp: cell outside the context");
    const int H = w.H;
    cudaStream_t s = e.s;
    // the two input branches: e = fc_e(rms(emb) w_e); R_s = fc_h(rms_HD(Rin) w_h)_s + e
    launch_hc_rmsnorm(emb, w.norm_e, en_, H, 1, 1, w.eps, s);
    launch_dense_gemv(w.fc_e, en_, e2_, H, H, e.act, s);
    launch_hc_rmsnorm(Rin, w.norm_h, hn_, w.HD, 1, 1, w.eps, s);   // Rin read before R_ is written
    for (int st = 0; st < w.hc; ++st)
        launch_dense_gemv(w.fc_h, hn_ + (size_t)st * H, R_ + (size_t)st * H, H, H, e.act, s);
    k_mtp_add_streams<<<(w.HD + kThreads - 1) / kThreads, kThreads, 0, s>>>(R_, e2_, H, w.hc);
    ck(cudaGetLastError(), "k_mtp_add_streams");
    // the attention mixer, then K/V at the cell (the q projection waits for rest())
    if (!launch_hc_mix(R_, w.hc_attn, e.hd, 1, e.hcs, m_, inj_, s, e.act))
        throw std::runtime_error("qwen4exp mtp: launch_hc_mix (attn) refused");
    launch_dense_gemv(w.wk, m_, kr_, w.nkv, H, e.act, s);
    launch_dense_gemv(w.wv, m_, vr_, w.nkv, H, e.act, s);
    int32_t* hp = h_pos4_ + 4 * pos_slot_;
    pos_slot_ = (pos_slot_ + 1) % kPosSlots;
    attn_text_positions(&cell, 1, hp);
    ck(cudaMemcpyAsync(pos4_, hp, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, s), "pos H2D");
    ck(launch_attn_qk_norm_rope(e.ashape, qf_, kr_, w.q_norm, w.k_norm, pos4_, 1, q_out_, gate_out_, k_out_, s),
       "launch_attn_qk_norm_rope (k)");
    ck(launch_attn_kv_append(e.ashape, k_out_, vr_, cell, 1, kv_, s), "launch_attn_kv_append");
}

void MtpBlock::rest(int cell, const MtpEnv& e) {
    const Impl& w = *w_;
    if (cell < 0 || cell >= ctx_) throw std::out_of_range("qwen4exp mtp: cell outside the context");
    const int H = w.H, nu = w.n_used;
    cudaStream_t s = e.s;
    // dense attention over cells 0..cell (pos4_ still holds the cell's positions from front())
    launch_dense_gemv(w.wq, m_, qf_, 2 * w.nq, H, e.act, s);
    ck(launch_attn_qk_norm_rope(e.ashape, qf_, kr_, w.q_norm, w.k_norm, pos4_, 1, q_out_, gate_out_, k_out_, s),
       "launch_attn_qk_norm_rope (q)");
    ck(launch_attn_decode(e.ashape, q_out_, gate_out_, kv_, nullptr, cell + 1, attn_o_, s), "launch_attn_decode");
    launch_dense_gemv(w.wo, attn_o_, y_, H, w.nq, e.act, s);
    // the attention write and the FFN mixer
    HcCombineIn ia;
    ia.b = y_;
    ia.inject = inj_;
    if (!launch_hc_combine_mix(R_, ia, w.hc_ffn, e.hd, e.hcs, m2_, inj2_, s, e.act))
        throw std::runtime_error("qwen4exp mtp: launch_hc_combine_mix (ffn) refused");
    // MoE: router, the routed experts (S4's fused Q2_0 instance), the gated shared expert
    launch_f32_gemv(w.router, m2_, rlog_, w.E, H, s);
    launch_router_topk(rlog_, e.rp, eids_, ew_, nullptr, s, nullptr);
    k_mtp_groups<<<1, 32, 0, s>>>(eids_, nu, w.E, w.gu, w.gu_bytes, w.gu_up_off, w.dn, w.dn_bytes,
                                  static_cast<moe::ExpertGroup*>(groups_));
    ck(cudaGetLastError(), "k_mtp_groups");
    const moe::ExpertDims dims{H, w.ff};
    const moe::ExpertGroup* g = static_cast<const moe::ExpertGroup*>(groups_);
    // The q8_1 pairs (fused Q2_0, the K-quant pairs) read q8_1 activations and quantize gate_up's
    // f32 h inside the down launch; the Q8_0 pair reads f32 activations in both stages.
    if (w.xk.act == moe::ExpertAct::Q8_1) {
        quant::quantize_q8_1(m2_, xq_, H, 1, s);
        moe::ExpertActs xa;
        xa.q8_1 = xq_;
        moe::expert_gate_up(w.xk, g, nu, 1, xa, 1, eh_, nu, dims, s);
        moe::expert_down_f32h(w.xk, g, nu, 1, eh_, nu, yd_, dims, s);
    } else {
        moe::ExpertActs xa;
        xa.f32 = m2_;
        moe::expert_gate_up(w.xk, g, nu, 1, xa, 1, eh_, nu, dims, s);
        moe::ExpertActs ha;
        ha.f32 = eh_;
        moe::expert_down(w.xk, g, nu, 1, ha, nu, yd_, dims, s);
    }
    launch_dense_gemv(w.sh_gate, m2_, sg_, w.ffs, H, e.act, s);
    launch_dense_gemv(w.sh_up, m2_, su_, w.ffs, H, e.act, s);
    launch_expert_silu_glu(sg_, su_, sh_h_, w.ffs, s);
    launch_dense_gemv(w.sh_down, sh_h_, sh_, H, w.ffs, e.act, s);
    launch_f32_gemv(w.sh_gate_inp, m2_, gl_, 1, H, s);
    launch_expert_weighted_sum(ew_, yd_, nu, H, moe_, s);
    // the FFN write, the final mixer, the model's head, the draft and its probability
    HcCombineIn im;
    im.b = moe_;
    im.sh = sh_;
    im.sh_gate = gl_;
    im.inject = inj2_;
    if (!launch_hc_combine_mix(R_, im, w.hc_head, e.hd, e.hcs, sample_, nullptr, s, e.act))
        throw std::runtime_error("qwen4exp mtp: launch_hc_combine_mix (head) refused");
    launch_dense_gemv(e.w_out, sample_, logits_, e.vocab, H, e.act, s);
    launch_argmax(logits_, e.vocab, amax_scratch_, out_id_, s);
    k_mtp_top_prob<<<1, kThreads, 0, s>>>(logits_, e.vocab, out_id_, out_prob_);
    ck(cudaGetLastError(), "k_mtp_top_prob");
}

} // namespace nt::q4x

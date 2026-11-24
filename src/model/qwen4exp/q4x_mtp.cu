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

struct Want {
    std::string name;
    GGMLType type;
    std::vector<int64_t> ne;
};

// The contract of docs/QWEN4EXP_MTP.md section 4, from the model's hparams.
std::vector<Want> contract(const Config& c) {
    const int64_t H = c.hidden, HD = (int64_t)c.hc_mult * c.hidden, LR = c.hc_low_rank, hc = c.hc_mult;
    const int64_t D = c.head_dim_k, NQ = (int64_t)c.n_head * D, NKV = (int64_t)c.n_head_kv * D;
    const int64_t FF = c.n_ff_exp, FS = c.n_ff_shexp, E = c.n_expert, IHD = c.indexer_head_dim;
    const int64_t IDX = (int64_t)c.indexer_n_head * IHD + IHD;
    const GGMLType B = GGMLType::BF16, F = GGMLType::F32, Q = GGMLType::Q2_0;
    std::vector<Want> w = {
        {"mtp.fc_embedding.weight", B, {H, H}},
        {"mtp.fc_hidden.weight", B, {H, H}},
        {"mtp.hyper_connection_mixer.hc_norm.weight", F, {HD}},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", B, {HD, LR}},
        {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", B, {LR, HD}},
        {"mtp.layers.0.mlp.experts.down_proj", Q, {FF, H, E}},
        {"mtp.layers.0.mlp.experts.gate_up_proj", Q, {H, 2 * FF, E}},
        {"mtp.layers.0.mlp.gate.weight", B, {H, E}},
        {"mtp.layers.0.mlp.shared_expert.down_proj.weight", B, {FS, H}},
        {"mtp.layers.0.mlp.shared_expert.gate_proj.weight", B, {H, FS}},
        {"mtp.layers.0.mlp.shared_expert.up_proj.weight", B, {H, FS}},
        {"mtp.layers.0.mlp.shared_expert_gate.weight", B, {H, 1}},
        {"mtp.layers.0.self_attn.indexer.index_qk_proj.weight", B, {H, IDX}},
        {"mtp.layers.0.self_attn.indexer.k_layernorm.weight", F, {IHD}},
        {"mtp.layers.0.self_attn.indexer.q_layernorm.weight", F, {IHD}},
        {"mtp.layers.0.self_attn.k_norm.weight", F, {D}},
        {"mtp.layers.0.self_attn.k_proj.weight", B, {H, NKV}},
        {"mtp.layers.0.self_attn.o_proj.weight", B, {NQ, H}},
        {"mtp.layers.0.self_attn.q_norm.weight", F, {D}},
        {"mtp.layers.0.self_attn.q_proj.weight", B, {H, 2 * NQ}},
        {"mtp.layers.0.self_attn.v_proj.weight", B, {H, NKV}},
        {"mtp.pre_fc_norm_embedding.weight", F, {H}},
        {"mtp.pre_fc_norm_hidden.weight", F, {HD}},
    };
    for (const char* side : {"attn", "mlp"}) {
        const std::string p = std::string("mtp.layers.0.") + side + "_hyper_connection.";
        w.push_back({p + "block_inject_weight.weight", B, {HD, hc}});
        w.push_back({p + "hc_norm.weight", F, {HD}});
        w.push_back({p + "input_mix_weight_down.weight", B, {HD, LR}});
        w.push_back({p + "input_mix_weight_up.weight", B, {LR, HD}});
    }
    return w;
}

size_t want_bytes(const Want& w) {
    int64_t n = 1;
    for (int64_t d : w.ne) n *= d;
    switch (w.type) {
        case GGMLType::F32: return (size_t)n * 4;
        case GGMLType::BF16: return (size_t)n * 2;
        case GGMLType::Q2_0: return (size_t)(n / 64) * 18;
        default: return 0;
    }
}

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
__global__ void k_mtp_groups(const int32_t* __restrict__ ids, int n_used, int n_expert, const uint8_t* gu,
                             size_t gu_bytes, const uint8_t* dn, size_t dn_bytes, moe::ExpertGroup* __restrict__ g) {
    const int k = threadIdx.x;
    if (k >= n_used) return;
    const int id = ids[k];
    const bool ok = id >= 0 && id < n_expert;
    moe::ExpertGroup x;
    x.gate = gu + (ok ? (size_t)id * gu_bytes : 0);
    x.up = nullptr;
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
    const std::vector<Want> want = contract(cfg);
    const std::vector<std::string> names = head.tensor_names();
    if (names.size() != want.size()) {
        *err = "the head has " + std::to_string(names.size()) + " tensors, the contract " + std::to_string(want.size());
        return 0;
    }
    uint64_t bytes = 0;
    for (const Want& w : want) {
        const GGUFTensorInfo* ti = head.tensor_info(w.name);
        if (!ti) {
            *err = "missing tensor " + w.name;
            return 0;
        }
        if (ti->ggml_type != w.type) {
            *err = w.name + " has type " + std::to_string((int)ti->ggml_type) + ", the contract " +
                   std::to_string((int)w.type) + " (n_embd/n_expert/hc of the model: " + std::to_string(cfg.hidden) + "/" +
                   std::to_string(cfg.n_expert) + "/" + std::to_string(cfg.hc_mult) + ")";
            return 0;
        }
        if (ti->shape != w.ne) {
            *err = w.name + " has ne " + ne_str(ti->shape) + ", the model needs " + ne_str(w.ne);
            return 0;
        }
        const size_t nb = want_bytes(w);
        if (nb == 0 || ti->nbytes != nb || !head.tensor_data(w.name)) {
            *err = w.name + " has " + std::to_string(ti->nbytes) + " bytes, its type and ne give " + std::to_string(nb);
            return 0;
        }
        // Uploaded: everything but the unused indexer; the router and the shared gate widened to F32.
        if (w.name.find(".indexer.") != std::string::npos) continue;
        const bool widen = w.name == "mtp.layers.0.mlp.gate.weight" || w.name == "mtp.layers.0.mlp.shared_expert_gate.weight";
        bytes += widen ? nb * 2 : nb;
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
        auto bf16w = [&](const std::string& n) { return DenseW{raw(n), GGMLType::BF16}; };
        // F32 norm: the checkpoint's raw Gemma weight w, used as 1 + w (Strata's mtp_rt.py).
        auto norm = [&](const std::string& n) -> const float* {
            const GGUFTensorInfo* t = ti(n);
            std::vector<float> h(t->nbytes / 4);
            std::memcpy(h.data(), head.tensor_data(n), t->nbytes);
            for (float& x : h) x += 1.0f;
            void* d = dalloc(t->nbytes);
            ck(cudaMemcpy(d, h.data(), t->nbytes, cudaMemcpyHostToDevice), "upload");
            return static_cast<const float*>(d);
        };
        // BF16 widened exactly to F32 (the engine's router / shared-gate convention).
        auto widen = [&](const std::string& n) -> const float* {
            const GGUFTensorInfo* t = ti(n);
            const uint16_t* s = static_cast<const uint16_t*>(head.tensor_data(n));
            std::vector<float> h(t->nbytes / 2);
            for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_to_fp32_host(s[i]);
            void* d = dalloc(h.size() * 4);
            ck(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "upload");
            return static_cast<const float*>(d);
        };
        const std::string L0 = "mtp.layers.0.";
        w.fc_e = bf16w("mtp.fc_embedding.weight");
        w.fc_h = bf16w("mtp.fc_hidden.weight");
        w.norm_e = norm("mtp.pre_fc_norm_embedding.weight");
        w.norm_h = norm("mtp.pre_fc_norm_hidden.weight");
        auto mix = [&](const std::string& p, bool inject, HcMixWeights& m) {
            m.norm = norm(p + "hc_norm.weight");
            m.down = raw(p + "input_mix_weight_down.weight");
            m.up = raw(p + "input_mix_weight_up.weight");
            m.inject = inject ? raw(p + "block_inject_weight.weight") : nullptr;
            m.type = GGMLType::BF16;
        };
        mix(L0 + "attn_hyper_connection.", true, w.hc_attn);
        mix(L0 + "mlp_hyper_connection.", true, w.hc_ffn);
        mix("mtp.hyper_connection_mixer.", false, w.hc_head);
        w.wq = bf16w(L0 + "self_attn.q_proj.weight");
        w.wk = bf16w(L0 + "self_attn.k_proj.weight");
        w.wv = bf16w(L0 + "self_attn.v_proj.weight");
        w.wo = bf16w(L0 + "self_attn.o_proj.weight");
        w.q_norm = norm(L0 + "self_attn.q_norm.weight");
        w.k_norm = norm(L0 + "self_attn.k_norm.weight");
        w.router = widen(L0 + "mlp.gate.weight");
        w.sh_gate_inp = widen(L0 + "mlp.shared_expert_gate.weight");
        w.sh_gate = bf16w(L0 + "mlp.shared_expert.gate_proj.weight");
        w.sh_up = bf16w(L0 + "mlp.shared_expert.up_proj.weight");
        w.sh_down = bf16w(L0 + "mlp.shared_expert.down_proj.weight");
        w.gu = raw(L0 + "mlp.experts.gate_up_proj");
        w.dn = raw(L0 + "mlp.experts.down_proj");
        w.gu_bytes = ti(L0 + "mlp.experts.gate_up_proj")->nbytes / (size_t)w.E;
        w.dn_bytes = ti(L0 + "mlp.experts.down_proj")->nbytes / (size_t)w.E;
        w.xk = moe::expert_kernels(GGMLType::Q2_0, GGMLType::Q2_0, true, moe::ExpertAct::Q8_1);
        if (!w.xk.ok() || !moe::expert_down_f32h_supported(w.xk, moe::ExpertDims{w.H, w.ff}))
            throw std::runtime_error("qwen4exp mtp: no S4 kernel for the fused Q2_0 experts");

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
    k_mtp_groups<<<1, 32, 0, s>>>(eids_, nu, w.E, w.gu, w.gu_bytes, w.dn, w.dn_bytes,
                                  static_cast<moe::ExpertGroup*>(groups_));
    ck(cudaGetLastError(), "k_mtp_groups");
    quant::quantize_q8_1(m2_, xq_, H, 1, s);
    const moe::ExpertDims dims{H, w.ff};
    moe::ExpertActs xa;
    xa.q8_1 = xq_;
    const moe::ExpertGroup* g = static_cast<const moe::ExpertGroup*>(groups_);
    moe::expert_gate_up(w.xk, g, nu, 1, xa, 1, eh_, nu, dims, s);
    moe::expert_down_f32h(w.xk, g, nu, 1, eh_, nu, yd_, dims, s);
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

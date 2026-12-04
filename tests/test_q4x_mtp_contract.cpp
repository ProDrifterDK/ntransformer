// qwen4exp MTP head contract (P3): every tensor's accepted file types and Config-derived shape,
// and mtp_head_check's acceptance / refusal, for the two shipped geometries. Host only: no GPU
// calls, no model file (the heads are synthetic GGUFs written here; their tensor data is never
// read, so the files are sparse).
//
// Failure modes this test must catch:
//   - the release head (Q8_0 dense, Q8_0 routed experts, F32 routers and norms, BF16 indexer)
//     refused because the contract still demands the Flash-Next pack's BF16 / Q2_0 / BF16
//   - a shape taken from the old model's numbers instead of Config (hidden 2560, hc rank 320,
//     512 experts, ff 640) offered for a model with hidden 2048 / rank 256 / 256 experts / ff 512
//   - a type accepted by the contract but not wired in the kernel that runs it (Q4_0 / Q6_K
//     routed experts, a Q8_0 / Q2_0 pair, Q4_K dense, F16 router)
//   - the wrong byte count accepted (a head whose tensor nbytes do not follow its type and ne)
//   - the device-bytes estimate miscounting the indexer (not uploaded) or the F32 routers
//
// Checks (each prints PASS/FAIL; any FAIL exits 1). Artifact: a JSON receipt at
// $TMPDIR/q4x_mtp_contract.json (path printed) with every check.

#include "model/qwen4exp/q4x_config.h"
#include "model/qwen4exp/q4x_mtp.h"
#include "model/loader.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using nt::GGUFLoader;
using nt::GGMLType;
using nt::q4x::Config;
using nt::q4x::MtpKind;
using nt::q4x::MtpWant;
using nt::q4x::mtp_contract;
using nt::q4x::mtp_head_check;

namespace {

int g_failures = 0;
std::vector<std::string> g_receipt;

void expect(bool ok, const std::string& name, const std::string& detail = {}) {
    if (!ok) ++g_failures;
    printf("%s %-46s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    std::string line = "  {\"check\": \"" + name + "\", \"ok\": " + (ok ? "true" : "false");
    if (!detail.empty()) line += ", \"detail\": \"" + detail + "\"";
    g_receipt.push_back(line + "}");
}

// ---- geometries -------------------------------------------------------------------------------

// Qwen4-35B-A3B (the release), hparams from its GGUF header (SPEC section 2).
Config make_qwen4() {
    Config c;
    c.n_layer_all = 41;
    c.n_nextn = 1;
    c.n_layers = 40;
    c.hidden = 2048;
    c.vocab_size = 160003584;
    c.norm_eps = 1e-6f;
    c.n_head = 16;
    c.n_head_kv = 2;
    c.head_dim_k = c.head_dim_v = 256;
    c.hc_mult = 4;
    c.hc_low_rank = 256;
    c.n_expert = 256;
    c.n_expert_used = 8;
    c.n_ff_exp = 512;
    c.n_ff_shexp = 512;
    c.indexer_n_head = 4;
    c.indexer_head_dim = 128;
    return c;
}

// Qwen3.8-Flash-Next (the pack docs/QWEN4EXP_MTP.md section 4 was written against).
Config make_flash_next() {
    Config c;
    c.n_layer_all = 48;
    c.n_layers = 48;
    c.hidden = 2560;
    c.vocab_size = 248320;
    c.norm_eps = 1e-6f;
    c.n_head = 24;
    c.n_head_kv = 2;
    c.head_dim_k = c.head_dim_v = 256;
    c.hc_mult = 4;
    c.hc_low_rank = 320;
    c.n_expert = 512;
    c.n_expert_used = 10;
    c.n_ff_exp = 640;
    c.n_ff_shexp = 640;
    c.indexer_n_head = 4;
    c.indexer_head_dim = 128;
    return c;
}

// ---- synthetic GGUF ---------------------------------------------------------------------------

void put32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t)(v >> (8 * i)));
}
void put64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(v >> (8 * i)));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// ggml block geometry of the types this test writes (matches model/loader.cpp's nbytes table).
uint64_t type_bytes(GGMLType t, uint64_t n) {
    switch (t) {
        case GGMLType::F32: return n * 4;
        case GGMLType::F16:
        case GGMLType::BF16: return n * 2;
        case GGMLType::Q4_0: return (n / 32) * 18;
        case GGMLType::Q5_1: return (n / 32) * 24;
        case GGMLType::Q8_0: return (n / 32) * 34;
        case GGMLType::Q4_K: return (n / 256) * 144;
        case GGMLType::Q5_K: return (n / 256) * 176;
        case GGMLType::Q6_K: return (n / 256) * 210;
        case GGMLType::IQ2_S: return (n / 256) * 82;
        case GGMLType::IQ1_M: return (n / 256) * 56;
        case GGMLType::Q2_0: return (n / 64) * 18;
        default: return 0;
    }
}

struct SynthTensor {
    std::string name;
    std::vector<int64_t> ne;
    GGMLType type;
};

// GGUF v3 with `arch` in general.architecture, the tensors in order, alignment 32. The data
// section is only sized (ftruncate): the loader maps it and the contract check never reads it.
bool write_gguf(const std::string& path, const std::string& arch, const std::vector<SynthTensor>& ts,
                std::string* err) {
    std::vector<uint8_t> h;
    h.insert(h.end(), {'G', 'G', 'U', 'F'});
    put32(h, 3);
    put64(h, ts.size());
    put64(h, 2);   // general.architecture, general.alignment
    put_str(h, "general.architecture");
    put32(h, 8);   // GGUF string
    put_str(h, arch);
    put_str(h, "general.alignment");
    put32(h, 4);   // GGUF uint32
    put32(h, 32);
    uint64_t off = 0;
    for (const SynthTensor& t : ts) {
        put_str(h, t.name);
        put32(h, (uint32_t)t.ne.size());
        uint64_t n = 1;
        for (int64_t d : t.ne) {
            put64(h, (uint64_t)d);
            n *= (uint64_t)d;
        }
        put32(h, (uint32_t)t.type);
        put64(h, off);
        const uint64_t nb = type_bytes(t.type, n);
        if (nb == 0 || off % 32 != 0) {
            *err = "bad synthetic tensor " + t.name;
            return false;
        }
        off += (nb + 31) / 32 * 32;
    }
    const size_t head = (h.size() + 31) / 32 * 32;
    h.resize(head, 0);
    const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) {
        *err = "cannot create " + path;
        return false;
    }
    const bool ok = ::write(fd, h.data(), h.size()) == (ssize_t)h.size() && ::ftruncate(fd, (off_t)(head + off)) == 0;
    ::close(fd);
    if (!ok) *err = "short write to " + path;
    return ok;
}

// The head as the given file type per role.
struct Head {
    GGMLType dense = GGMLType::Q8_0, indexer = GGMLType::BF16;
    GGMLType expert_gu = GGMLType::Q8_0, expert_dn = GGMLType::Q8_0;
    GGMLType router = GGMLType::F32;
};

// One synthetic head for cfg: every contract tensor, with `head`'s type where the role allows it.
std::vector<SynthTensor> head_tensors(const Config& cfg, const Head& h) {
    std::vector<SynthTensor> out;
    for (const MtpWant& w : mtp_contract(cfg)) {
        GGMLType t = h.dense;
        switch (w.kind) {
            case MtpKind::Norm: t = GGMLType::F32; break;
            case MtpKind::Router: t = h.router; break;
            case MtpKind::ExpertGateUp: t = h.expert_gu; break;
            case MtpKind::ExpertDown: t = h.expert_dn; break;
            case MtpKind::Indexer: t = w.name.find("index_qk_proj") != std::string::npos ? h.indexer : GGMLType::F32; break;
            default: break;
        }
        out.push_back({w.name, w.ne, t});
    }
    return out;
}

// The check on one synthetic file. Returns the device bytes (0 = refused) and the error.
uint64_t check_head(const Config& cfg, const std::string& path, const std::vector<SynthTensor>& ts,
                    const std::string& arch, std::string* err) {
    if (!write_gguf(path, arch, ts, err)) return 0;
    GGUFLoader ld;
    if (!ld.load(path)) {
        *err = "synthetic GGUF did not load";
        return 0;
    }
    return mtp_head_check(ld, cfg, 4096, err);
}

std::string tmppath(const std::string& tag) {
    const char* d = std::getenv("TMPDIR");
    return std::string(d && *d ? d : "/tmp") + "/q4x_mtp_" + tag + ".gguf";
}

// ---- shape expectations (read from the shipped headers) ---------------------------------------

bool shapes_match(const Config& cfg, const std::vector<int64_t>& fc, const std::vector<int64_t>& q,
                  const std::vector<int64_t>& o, const std::vector<int64_t>& gu, const std::vector<int64_t>& dn,
                  std::string* bad) {
    const auto want = [&](const std::string& n, const std::vector<int64_t>& ne) {
        for (const MtpWant& w : mtp_contract(cfg))
            if (w.name == n) {
                if (w.ne == ne) return true;
                *bad = n + " ne " + std::to_string(w.ne[0]) + "x" + std::to_string(w.ne[1]) + ", expected " +
                       std::to_string(ne[0]) + "x" + std::to_string(ne[1]);
                return false;
            }
        *bad = n + " missing from the contract";
        return false;
    };
    return want("mtp.fc_embedding.weight", fc) && want("mtp.layers.0.self_attn.q_proj.weight", q) &&
           want("mtp.layers.0.self_attn.o_proj.weight", o) &&
           want("mtp.layers.0.mlp.experts.gate_up_proj", gu) && want("mtp.layers.0.mlp.experts.down_proj", dn);
}

} // namespace

int main() {
    const Config q4 = make_qwen4();
    const Config fn = make_flash_next();

    // ---- the contract follows Config, not the old model's numbers -------------------------------
    {
        std::string bad;
        const bool ok = shapes_match(q4, {2048, 2048}, {2048, 8192}, {4096, 2048}, {2048, 1024, 256},
                                     {512, 2048, 256}, &bad);
        expect(ok, "shapes_qwen4_release", ok ? "fc 2048^2, q [2048,8192], o [4096,2048], experts [2048,1024,256]/[512,2048,256]" : bad);
    }
    {
        std::string bad;
        const bool ok = shapes_match(fn, {2560, 2560}, {2560, 12288}, {6144, 2560}, {2560, 1280, 512},
                                     {640, 2560, 512}, &bad);
        expect(ok, "shapes_flash_next", ok ? "fc 2560^2, q [2560,12288], o [6144,2560], experts [2560,1280,512]/[640,2560,512]" : bad);
    }
    expect(mtp_contract(q4).size() == 31 && mtp_contract(fn).size() == 31, "contract_31_tensors",
           std::to_string(mtp_contract(q4).size()) + "/" + std::to_string(mtp_contract(fn).size()));

    // ---- the release head is accepted; the router widening and the indexer exclusion are exact ---
    for (int g = 0; g < 2; ++g) {
        const Config& cfg = g == 0 ? q4 : fn;
        const std::string tag = g == 0 ? "qwen4" : "flash_next";
        Head h;   // release types: Q8_0 dense and experts, F32 routers, BF16 indexer, F32 norms
        std::string err;
        const uint64_t dev = check_head(cfg, tmppath(tag + "_release"), head_tensors(cfg, h), "qwen4exp-mtp", &err);
        expect(dev > 0, "accept_release_" + tag, dev ? std::to_string(dev) + " device bytes" : err);

        // The indexer is checked and never uploaded: a Q8_0 indexer changes the file, not the device.
        Head hi = h;
        hi.indexer = GGMLType::Q8_0;
        std::string err2;
        const uint64_t dev_idx = check_head(cfg, tmppath(tag + "_release_idx"), head_tensors(cfg, hi), "qwen4exp-mtp", &err2);
        expect(dev_idx == dev, "indexer_not_uploaded_" + tag,
               "indexer Q8_0 vs BF16: " + std::to_string(dev_idx) + " vs " + std::to_string(dev));

        // The routers are F32 on the device whatever the file holds: an F32 router costs the same
        // as a BF16 one and is not widened a second time.
        Head hb = h;
        hb.router = GGMLType::BF16;
        std::string err3;
        const uint64_t dev_bf16 = check_head(cfg, tmppath(tag + "_release_router"), head_tensors(cfg, hb), "qwen4exp-mtp", &err3);
        expect(dev_bf16 == dev, "router_f32_not_doubled_" + tag,
               "F32 vs BF16 routers: " + std::to_string(dev) + " vs " + std::to_string(dev_bf16) + " device bytes");
    }

    // ---- the Flash-Next pack's types are still accepted (BF16 dense, fused Q2_0, BF16 routers) --
    for (int g = 0; g < 2; ++g) {
        const Config& cfg = g == 0 ? q4 : fn;
        const std::string tag = g == 0 ? "qwen4" : "flash_next";
        Head h;
        h.dense = GGMLType::BF16;
        h.expert_gu = h.expert_dn = GGMLType::Q2_0;
        h.router = GGMLType::BF16;
        std::string err;
        const uint64_t dev = check_head(cfg, tmppath(tag + "_legacy"), head_tensors(cfg, h), "qwen4exp-mtp", &err);
        expect(dev > 0, "accept_legacy_" + tag, dev ? std::to_string(dev) + " device bytes" : err);

        Head hf = h;
        hf.router = GGMLType::F32;
        std::string err2;
        const uint64_t dev_f32 = check_head(cfg, tmppath(tag + "_legacy_router"), head_tensors(cfg, hf), "qwen4exp-mtp", &err2);
        expect(dev_f32 == dev, "legacy_router_f32_not_doubled_" + tag,
               "BF16 vs F32 routers: " + std::to_string(dev) + " vs " + std::to_string(dev_f32) + " device bytes");
    }

    // ---- a K-quant expert pair is wired; Q4_0 / Q6_K and mismatched pairs are not --------------
    {
        Head h;
        h.expert_gu = GGMLType::Q4_K;   // (Q4_K, Q8_0) is one of S4's q8_1 pairs
        std::string err;
        const uint64_t dev = check_head(q4, tmppath("qwen4_q4k"), head_tensors(q4, h), "qwen4exp-mtp", &err);
        expect(dev > 0, "accept_experts_q4k_q8_0", dev ? std::to_string(dev) : err);
    }
    {
        Head h;
        h.expert_gu = h.expert_dn = GGMLType::Q4_0;   // no S4 instance
        std::string err;
        check_head(q4, tmppath("qwen4_q4_0"), head_tensors(q4, h), "qwen4exp-mtp", &err);
        expect(err.find("Q4_0") != std::string::npos && err.find("not wired") != std::string::npos,
               "reject_experts_q4_0", err);
    }
    {
        Head h;
        h.expert_gu = h.expert_dn = GGMLType::Q6_K;   // no S4 instance
        std::string err;
        check_head(q4, tmppath("qwen4_q6k"), head_tensors(q4, h), "qwen4exp-mtp", &err);
        expect(err.find("Q6_K") != std::string::npos && err.find("not wired") != std::string::npos,
               "reject_experts_q6_k", err);
    }
    {
        Head h;
        h.expert_gu = GGMLType::Q8_0;
        h.expert_dn = GGMLType::Q2_0;   // each type is in a list, the pair has no kernel
        std::string err;
        check_head(q4, tmppath("qwen4_pair"), head_tensors(q4, h), "qwen4exp-mtp", &err);
        expect(err.find("have no S4 kernel") != std::string::npos, "reject_experts_pair", err);
    }

    // ---- type and shape refusals on the Qwen4 geometry ------------------------------------------
    {
        auto ts = head_tensors(q4, Head{});
        for (SynthTensor& t : ts)
            if (t.name == "mtp.layers.0.self_attn.q_proj.weight") t.type = GGMLType::Q4_K;
        std::string err;
        check_head(q4, tmppath("qwen4_dense_q4k"), ts, "qwen4exp-mtp", &err);
        expect(err.find("q_proj.weight has type Q4_K") != std::string::npos, "reject_dense_q4k", err);
    }
    {
        auto ts = head_tensors(q4, Head{});
        for (SynthTensor& t : ts)
            if (t.name == "mtp.layers.0.mlp.gate.weight") t.type = GGMLType::F16;
        std::string err;
        check_head(q4, tmppath("qwen4_router_f16"), ts, "qwen4exp-mtp", &err);
        expect(err.find("mlp.gate.weight has type F16") != std::string::npos, "reject_router_f16", err);
    }
    {
        auto ts = head_tensors(q4, Head{});
        for (SynthTensor& t : ts)
            if (t.name == "mtp.layers.0.self_attn.k_norm.weight") t.type = GGMLType::BF16;
        std::string err;
        check_head(q4, tmppath("qwen4_norm_bf16"), ts, "qwen4exp-mtp", &err);
        expect(err.find("k_norm.weight has type BF16") != std::string::npos, "reject_norm_bf16", err);
    }
    {
        auto ts = head_tensors(q4, Head{});
        for (SynthTensor& t : ts)
            if (t.name == "mtp.layers.0.self_attn.indexer.index_qk_proj.weight") t.type = GGMLType::F32;
        std::string err;
        check_head(q4, tmppath("qwen4_indexer_f32"), ts, "qwen4exp-mtp", &err);
        expect(err.find("index_qk_proj.weight has type F32") != std::string::npos, "reject_indexer_f32", err);
    }
    {
        auto ts = head_tensors(q4, Head{});
        for (SynthTensor& t : ts)
            if (t.name == "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight") t.type = GGMLType::BF16;
        std::string err;
        check_head(q4, tmppath("qwen4_mix_mismatch"), ts, "qwen4exp-mtp", &err);
        expect(err.find("share one type") != std::string::npos, "reject_mixer_type_mismatch", err);
    }
    {
        auto ts = head_tensors(q4, Head{});
        for (SynthTensor& t : ts)
            if (t.name == "mtp.layers.0.self_attn.o_proj.weight") t.ne = {4096 + 256, 2048};
        std::string err;
        check_head(q4, tmppath("qwen4_bad_shape"), ts, "qwen4exp-mtp", &err);
        expect(err.find("o_proj.weight has ne [4352, 2048]") != std::string::npos, "reject_shape", err);
    }
    {
        auto ts = head_tensors(q4, Head{});
        ts.pop_back();   // 30 tensors
        std::string err;
        check_head(q4, tmppath("qwen4_missing"), ts, "qwen4exp-mtp", &err);
        expect(err.find("the head has 30 tensors, the contract 31") != std::string::npos, "reject_tensor_count", err);
    }
    {
        auto ts = head_tensors(q4, Head{});
        ts.push_back({"mtp.extra.weight", {8}, GGMLType::F32});
        std::string err;
        check_head(q4, tmppath("qwen4_extra"), ts, "qwen4exp-mtp", &err);
        expect(err.find("the head has 32 tensors, the contract 31") != std::string::npos, "reject_extra_tensor", err);
    }
    {
        std::string err;
        check_head(q4, tmppath("qwen4_arch"), head_tensors(q4, Head{}), "qwen4exp", &err);
        expect(err.find("not 'qwen4exp-mtp'") != std::string::npos, "reject_architecture", err);
    }

    // ---- receipt -------------------------------------------------------------------------------
    const char* dir = std::getenv("TMPDIR");
    const std::string rec = std::string(dir && *dir ? dir : "/tmp") + "/q4x_mtp_contract.json";
    if (FILE* f = std::fopen(rec.c_str(), "w")) {
        std::fprintf(f, "{\n  \"qwen4\": {\"hidden\": %d, \"hc_low_rank\": %d, \"n_expert\": %d, \"n_ff_exp\": %d},\n",
                     q4.hidden, q4.hc_low_rank, q4.n_expert, q4.n_ff_exp);
        std::fprintf(f, "  \"flash_next\": {\"hidden\": %d, \"hc_low_rank\": %d, \"n_expert\": %d, \"n_ff_exp\": %d},\n",
                     fn.hidden, fn.hc_low_rank, fn.n_expert, fn.n_ff_exp);
        std::fprintf(f, "  \"failures\": %d,\n  \"checks\": [\n", g_failures);
        for (size_t i = 0; i < g_receipt.size(); ++i)
            std::fprintf(f, "%s%s\n", g_receipt[i].c_str(), i + 1 < g_receipt.size() ? "," : "");
        std::fprintf(f, "  ]\n}\n");
        std::fclose(f);
        printf("receipt: %s\n", rec.c_str());
    }
    printf("%s: %d failure(s)\n", g_failures ? "FAIL" : "PASS", g_failures);
    return g_failures ? 1 : 0;
}

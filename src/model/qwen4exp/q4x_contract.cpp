// qwen4exp tensor contract. Pure header arithmetic shared by Engine::Impl (the real load path)
// and `ntransformer --validate-gguf`; see q4x_contract.h.

#include "q4x_contract.h"

#include "q4x_dense.h"   // dense_gemv_supported / dense_dequant_supported / dense_row_bytes

#include <algorithm>
#include <cstdio>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace nt::q4x {

namespace {

constexpr GGMLType kAllTypes[] = {
    GGMLType::F32,   GGMLType::F16,   GGMLType::Q4_0,  GGMLType::Q4_1,  GGMLType::Q5_0,
    GGMLType::Q5_1,  GGMLType::Q8_0,  GGMLType::Q8_1,  GGMLType::Q2_K,  GGMLType::Q3_K,
    GGMLType::Q4_K,  GGMLType::Q5_K,  GGMLType::Q6_K,  GGMLType::Q8_K,  GGMLType::IQ2_XXS,
    GGMLType::IQ2_XS, GGMLType::IQ3_XXS, GGMLType::IQ1_S, GGMLType::IQ4_NL, GGMLType::IQ3_S,
    GGMLType::IQ2_S, GGMLType::IQ4_XS, GGMLType::I8,   GGMLType::I16,  GGMLType::I32,
    GGMLType::I64,   GGMLType::F64,   GGMLType::IQ1_M, GGMLType::BF16, GGMLType::MXFP4,
    GGMLType::Q2_0,
};

std::vector<GGMLType> select(bool (*pred)(GGMLType)) {
    std::vector<GGMLType> out;
    for (GGMLType t : kAllTypes)
        if (pred(t)) out.push_back(t);
    return out;
}

bool is_norm_type(GGMLType t) {
    return t == GGMLType::F32 || t == GGMLType::F16 || t == GGMLType::BF16;
}

bool is_expert_type(GGMLType t) {
    return dense_gemv_supported(t) && t != GGMLType::BF16;
}

bool is_ple_row_type(GGMLType t) {
    return t == GGMLType::Q8_0 || t == GGMLType::IQ4_NL;
}

int64_t elems(const std::vector<int64_t>& ne) {
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    return n;
}

int64_t rows_of(const std::vector<int64_t>& ne) {
    return ne.size() < 2 ? 1 : elems(std::vector<int64_t>(ne.begin() + 1, ne.end()));
}

size_t elem_size(GGMLType t) {
    return t == GGMLType::F32 ? 4 : 2;   // norm types only (F32 / F16 / BF16)
}

bool accepts(const TensorWant& w, GGMLType t) {
    return std::find(w.types.begin(), w.types.end(), t) != w.types.end();
}

// "blk.<il>.<suffix>" -> il and suffix; -1 for globals (mirrors q4x_model.cpp).
int parse_block(const std::string& name, std::string* suffix) {
    if (name.compare(0, 4, "blk.") != 0) {
        if (suffix) *suffix = name;
        return -1;
    }
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) {
        if (suffix) *suffix = name;
        return -1;
    }
    int il = 0;
    for (size_t i = 4; i < dot; i++) {
        if (name[i] < '0' || name[i] > '9') {
            if (suffix) *suffix = name;
            return -1;
        }
        il = il * 10 + (name[i] - '0');
    }
    if (suffix) *suffix = name.substr(dot + 1);
    return il;
}

std::string suffix_of(const std::string& name) {
    std::string s;
    parse_block(name, &s);
    return name.compare(0, 4, "blk.") == 0 ? s : name;
}

// True when a tensor is present (header only).
bool has(const GGUFLoader& ld, const std::string& name) { return ld.tensor_info(name) != nullptr; }

void add(std::vector<TensorWant>* out, std::string name, std::vector<int64_t> ne, WantShape shape,
         std::vector<GGMLType> types, const char* role) {
    out->push_back(TensorWant{std::move(name), std::move(ne), shape, std::move(types), role});
}

// The merged forms the trunk forward is not wired for, per layer kind. `name` is the separate
// tensor a missing report should point at.
std::string merged_note(const std::string& name, int il) {
    const std::string suf = suffix_of(name);
    if (suf == "attn_qkv.weight") return "blk." + std::to_string(il) + ".attn_qkv_gate.weight is present: "
                                          "the fused GDN projection layout is not wired (repack it Separate)";
    if (suf == "ssm_beta.weight") return "blk." + std::to_string(il) + ".ssm_beta_alpha.weight is present: "
                                          "the fused alpha/beta layout is not wired (repack it Separate)";
    if (suf == "ffn_gate_exps.weight") return "blk." + std::to_string(il) + ".ffn_gate_up_exps.weight is present: "
                                               "the fused expert layout is not wired (repack it Separate)";
    if (suf == "attn_q.weight") return "blk." + std::to_string(il) + ".attn_qkv.weight is present: "
                                      "the fused attention projection layout is not wired (repack it Separate)";
    return {};
}

} // namespace

const char* issue_kind_name(IssueKind k) {
    switch (k) {
        case IssueKind::Missing:    return "missing";
        case IssueKind::Unexpected: return "unexpected";
        case IssueKind::Shape:      return "shape_mismatch";
        case IssueKind::Type:       return "type_mismatch";
        case IssueKind::Layout:     return "layout";
        case IssueKind::Other:      return "other";
    }
    return "?";
}

std::vector<GGMLType> gemv_types() { return select(dense_gemv_supported); }
std::vector<GGMLType> dequant_types() { return select(dense_dequant_supported); }
std::vector<GGMLType> norm_types() { return select(is_norm_type); }
std::vector<GGMLType> expert_types() { return select(is_expert_type); }
std::vector<GGMLType> ple_row_types() { return select(is_ple_row_type); }

std::string ne_text(const std::vector<int64_t>& ne) {
    std::string s = "[";
    for (size_t i = 0; i < ne.size(); i++) s += (i ? ", " : "") + std::to_string(ne[i]);
    return s + "]";
}

std::string type_text(const std::vector<GGMLType>& ts) {
    std::string s;
    for (size_t i = 0; i < ts.size(); i++) s += (i ? ", " : "") + std::string(ggml_type_name(ts[i]));
    return s;
}

std::string issue_text(const Issue& is) {
    switch (is.kind) {
        case IssueKind::Missing:
            return "missing tensor " + is.name + (is.expected.empty() ? "" : " (expected ne " + is.expected + ")") +
                   (is.detail.empty() ? "" : ": " + is.detail);
        case IssueKind::Unexpected:
            return "tensor " + is.name + " is not read by the qwen4exp trunk forward" +
                   (is.detail.empty() ? "" : ": " + is.detail);
        case IssueKind::Shape:
            return is.name + " has ne " + is.got + ", expected " + is.expected +
                   (is.detail.empty() ? "" : " (" + is.detail + ")");
        case IssueKind::Type:
            return is.name + " has type " + is.got + ", expected one of " + is.expected +
                   (is.detail.empty() ? "" : ": " + is.detail);
        case IssueKind::Layout:
        case IssueKind::Other:
            return (is.name.empty() ? std::string() : is.name + ": ") + is.detail;
    }
    return is.detail;
}

const GGUFTensorInfo* find_tensor(const Inventory& inv, const std::string& name) {
    std::string suffix;
    const int il = parse_block(name, &suffix);
    if (il >= 0) {
        if (il >= (int)inv.layers.size()) return nullptr;
        return inv.layers[il].get(suffix);
    }
    if (name == "token_embd.weight") return inv.token_embd;
    if (name == "output.weight") return inv.output;
    if (name == "per_layer_token_embd.weight") return inv.ple_table;
    if (name == "per_layer_token_embd.scale") return inv.ple_table_scale;
    if (name == "output_hc_norm.weight") return inv.hc_head_norm;
    if (name == "output_hc_down.weight") return inv.hc_head_down;
    if (name == "output_hc_up.weight") return inv.hc_head_up;
    return nullptr;
}

std::vector<TensorWant> model_contract(const Config& c, const GGUFLoader& ld) {
    const int64_t H = c.hidden;
    const int64_t HD = (int64_t)c.hc_mult * H;
    const int64_t LR = c.hc_low_rank;
    const int64_t HC = c.hc_mult;
    const int64_t V = c.vocab_size;
    const int64_t E = c.n_expert;
    const int64_t FF = c.n_ff_exp;
    const int64_t FS = c.n_ff_shexp;
    const int64_t D = c.head_dim_k;
    const int64_t NQ = (int64_t)c.n_head * D;
    const int64_t NKV = (int64_t)c.n_head_kv * D;
    const int64_t IHD = c.indexer_head_dim;
    const int64_t IDN = (int64_t)c.indexer_n_head * IHD;
    const int64_t ED = (int64_t)c.ple_n_heads * c.ple_head_dim;

    const std::vector<GGMLType> gemv = gemv_types();
    const std::vector<GGMLType> norm = norm_types();
    const std::vector<GGMLType> expert = expert_types();

    std::vector<TensorWant> w;
    w.reserve(64 + (size_t)c.n_layers * 32);

    // globals
    add(&w, "token_embd.weight", {H, V}, WantShape::Exact2, dequant_types(), "embedding");
    add(&w, "output.weight", {H, V}, WantShape::Exact2, gemv, "head");
    add(&w, "output_hc_norm.weight", {HD}, WantShape::Elems, norm, "head");
    add(&w, "output_hc_down.weight", {HD, LR}, WantShape::Exact2, gemv, "head");
    add(&w, "output_hc_up.weight", {LR, HD}, WantShape::Exact2, gemv, "head");

    for (int il = 0; il < c.n_layers; il++) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool recr = c.is_recr[il] != 0;

        // hyper-connections: the merged down_inject, or the separate down + inject pair, exactly
        // as Engine::Impl::hc resolves it from the file.
        for (const char* side : {"attn", "ffn"}) {
            const std::string s = p + "hc_" + side + "_";
            if (has(ld, s + "down_inject.weight")) {
                add(&w, s + "down_inject.weight", {HD, LR + HC}, WantShape::Exact2, gemv,
                    recr ? "trunk.gdn" : "trunk.attn");
            } else {
                add(&w, s + "down.weight", {HD, LR}, WantShape::Exact2, gemv, recr ? "trunk.gdn" : "trunk.attn");
                add(&w, s + "inject.weight", {HD, HC}, WantShape::Exact2, gemv, recr ? "trunk.gdn" : "trunk.attn");
            }
            add(&w, s + "norm.weight", {HD}, WantShape::Elems, norm, recr ? "trunk.gdn" : "trunk.attn");
            add(&w, s + "up.weight", {LR, HD}, WantShape::Exact2, gemv, recr ? "trunk.gdn" : "trunk.attn");
        }

        // router + shared expert (every layer)
        add(&w, p + "ffn_gate_inp.weight", {H, E}, WantShape::Elems, norm, "trunk.moe");
        add(&w, p + "ffn_gate_inp_shexp.weight", {H}, WantShape::Elems, norm, "trunk.moe");
        add(&w, p + "ffn_gate_shexp.weight", {H, FS}, WantShape::Exact2, gemv, "trunk.moe");
        add(&w, p + "ffn_up_shexp.weight", {H, FS}, WantShape::Exact2, gemv, "trunk.moe");
        add(&w, p + "ffn_down_shexp.weight", {FS, H}, WantShape::Exact2, gemv, "trunk.moe");

        // routed experts
        add(&w, p + "ffn_gate_exps.weight", {H, FF, E}, WantShape::Exact3, expert, "experts");
        add(&w, p + "ffn_up_exps.weight", {H, FF, E}, WantShape::Exact3, expert, "experts");
        add(&w, p + "ffn_down_exps.weight", {FF, H, E}, WantShape::Exact3, expert, "experts");

        if (recr) {
            add(&w, p + "attn_qkv.weight", {H, c.gdn_conv_dim}, WantShape::Exact2, gemv, "trunk.gdn");
            add(&w, p + "attn_gate.weight", {H, c.gdn_value_dim}, WantShape::Exact2, gemv, "trunk.gdn");
            add(&w, p + "ssm_beta.weight", {H, c.ssm_dt_rank}, WantShape::Exact2, gemv, "trunk.gdn");
            add(&w, p + "ssm_alpha.weight", {H, c.ssm_dt_rank}, WantShape::Exact2, gemv, "trunk.gdn");
            add(&w, p + "ssm_out.weight", {c.gdn_value_dim, H}, WantShape::Exact2, gemv, "trunk.gdn");
            add(&w, p + "ssm_conv1d.weight", {c.ssm_d_conv, c.gdn_conv_dim}, WantShape::Elems, norm, "trunk.gdn");
            add(&w, p + "ssm_dt.bias", {c.ssm_dt_rank}, WantShape::Elems, norm, "trunk.gdn");
            add(&w, p + "ssm_a", {c.ssm_dt_rank}, WantShape::Elems, norm, "trunk.gdn");
            add(&w, p + "ssm_norm.weight", {c.ssm_d_state}, WantShape::Elems, norm, "trunk.gdn");
        } else {
            add(&w, p + "attn_q.weight", {H, 2 * NQ}, WantShape::Exact2, gemv, "trunk.attn");
            add(&w, p + "attn_k.weight", {H, NKV}, WantShape::Exact2, gemv, "trunk.attn");
            add(&w, p + "attn_v.weight", {H, NKV}, WantShape::Exact2, gemv, "trunk.attn");
            add(&w, p + "attn_output.weight", {NQ, H}, WantShape::Exact2, gemv, "trunk.attn");
            add(&w, p + "attn_q_norm.weight", {D}, WantShape::Elems, norm, "trunk.attn");
            add(&w, p + "attn_k_norm.weight", {D}, WantShape::Elems, norm, "trunk.attn");
            add(&w, p + "indexer.k_proj.weight", {H, IHD}, WantShape::Elems, norm, "trunk.attn");
            add(&w, p + "indexer.q_proj.weight", {H, IDN}, WantShape::Elems, norm, "trunk.attn");
            add(&w, p + "indexer.k_norm.weight", {IHD}, WantShape::Elems, norm, "trunk.attn");
            add(&w, p + "indexer.q_norm.weight", {IHD}, WantShape::Elems, norm, "trunk.attn");
        }

        if (c.is_ple(il)) {
            add(&w, p + "ple_key.weight", {ED, HD}, WantShape::Exact2, gemv, "trunk.ple");
            add(&w, p + "ple_value.weight", {ED, H}, WantShape::Exact2, gemv, "trunk.ple");
            add(&w, p + "ple_norm_key.weight", {HD}, WantShape::Elems, norm, "trunk.ple");
            add(&w, p + "ple_norm_query.weight", {HD}, WantShape::Elems, norm, "trunk.ple");
            add(&w, p + "ple_norm_conv.weight", {HD}, WantShape::Elems, norm, "trunk.ple");
            add(&w, p + "ple_conv1d.weight", {c.ple_conv_kernel, HD}, WantShape::Elems, norm, "trunk.ple");
        }
    }
    return w;
}

std::vector<Issue> check_model(const Config& c, const GGUFLoader& ld, bool hc_q8) {
    std::vector<Issue> issues;

    const std::string bad = check_config_dims(c);
    if (!bad.empty()) {
        issues.push_back(Issue{IssueKind::Other, "(config)", "", "", "unsupported hparam: " + bad});
        return issues;   // the derived table would be meaningless
    }

    const std::vector<TensorWant> want = model_contract(c, ld);
    std::unordered_map<std::string, const TensorWant*> by_name;
    by_name.reserve(want.size() * 2);
    for (const TensorWant& t : want) by_name[t.name] = &t;

    // presence, ne, nbytes, type
    for (const TensorWant& t : want) {
        const GGUFTensorInfo* ti = ld.tensor_info(t.name);
        if (!ti) {
            std::string detail;
            const int il = parse_block(t.name, nullptr);
            if (il >= 0) detail = merged_note(t.name, il);
            issues.push_back(Issue{IssueKind::Missing, t.name, ne_text(t.ne), "", detail});
            continue;
        }
        const bool type_ok = accepts(t, ti->ggml_type);
        if (!type_ok) {
            issues.push_back(Issue{IssueKind::Type, t.name, type_text(t.types),
                                   std::string(ggml_type_name(ti->ggml_type)) + " (" +
                                       std::to_string((int)ti->ggml_type) + ")",
                                   std::string(t.role)});
        }
        // shape: dense matrices are checked on ne[0]/ne[1] (dense() tolerates further dims), expert
        // tensors on all three dims (exactly three, as the old inline check did), norms on elements.
        size_t need_dims = t.shape == WantShape::Elems ? 0 : (size_t)t.shape;
        const bool dims_ok =
            t.shape == WantShape::Elems
                ? elems(ti->shape) == elems(t.ne)
                : (t.shape == WantShape::Exact3 ? ti->shape.size() == need_dims
                                                : ti->shape.size() >= need_dims) &&
                      std::equal(t.ne.begin(), t.ne.begin() + (int)need_dims, ti->shape.begin());
        if (!dims_ok) {
            issues.push_back(Issue{IssueKind::Shape, t.name, ne_text(t.ne), ne_text(ti->shape), std::string(t.role)});
            continue;
        }
        // bytes: the type's block geometry must reproduce nbytes for the declared ne
        if (!type_ok) continue;
        size_t want_bytes = 0;
        if (t.shape == WantShape::Elems) {
            want_bytes = (size_t)elems(t.ne) * elem_size(ti->ggml_type);
        } else {
            want_bytes = dense_row_bytes(ti->ggml_type, t.ne[0]) * (size_t)rows_of(t.ne);
        }
        if (want_bytes == 0 || want_bytes != ti->nbytes) {
            issues.push_back(Issue{IssueKind::Shape, t.name, ne_text(t.ne),
                                   ne_text(ti->shape) + " = " + std::to_string(ti->nbytes) + " bytes",
                                   std::string(t.role) + ": its type and ne give " + std::to_string(want_bytes) +
                                       " bytes"});
        }
    }

    // ---- cross-tensor rules the forward's load enforces --------------------------------
    auto type_of = [&](const std::string& n, GGMLType* out) {
        const GGUFTensorInfo* ti = ld.tensor_info(n);
        if (!ti) return false;
        *out = ti->ggml_type;
        return true;
    };

    bool any_merged_hc = false, any_separate_hc = false;
    for (int il = 0; il < c.n_layers; il++) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char* side : {"attn", "ffn"}) {
            const std::string s = p + "hc_" + side + "_";
            GGMLType down = GGMLType::F32, up = GGMLType::F32, inject = GGMLType::F32;
            if (ld.tensor_info(s + "down_inject.weight")) {
                any_merged_hc = true;
                continue;
            }
            if (!type_of(s + "down.weight", &down) || !type_of(s + "up.weight", &up)) continue;
            any_separate_hc = true;
            if (down != up)
                issues.push_back(Issue{IssueKind::Type, s + "up.weight", ggml_type_name(down),
                                       ggml_type_name(up),
                                       "a hyper-connection mixer's down/up matrices share one type"});
            if (hc_q8 && down == GGMLType::BF16 && up == GGMLType::BF16 &&
                type_of(s + "inject.weight", &inject) && inject != GGMLType::BF16)
                issues.push_back(Issue{IssueKind::Type, s + "inject.weight", "BF16", ggml_type_name(inject),
                                       "Q4X_HC_Q8 narrows a BF16 down/up mixer to Q8_0 blocks, so the inject "
                                       "rows must be BF16"});
        }

        GGMLType gu = GGMLType::F32, up = GGMLType::F32, dn = GGMLType::F32;
        if (type_of(p + "ffn_gate_exps.weight", &gu) && type_of(p + "ffn_up_exps.weight", &up) &&
            type_of(p + "ffn_down_exps.weight", &dn)) {
            if (gu != up)
                issues.push_back(Issue{IssueKind::Type, p + "ffn_up_exps.weight", ggml_type_name(gu),
                                       ggml_type_name(up),
                                       "ffn_gate_exps / ffn_up_exps share one type"});
            if (gu == GGMLType::Q8_0 && dn != GGMLType::Q8_0)
                issues.push_back(Issue{IssueKind::Type, p + "ffn_down_exps.weight", "Q8_0", ggml_type_name(dn),
                                       "a Q8_0 gate/up runs the all-Q8_0 expert path; another down type has no "
                                       "kernel for that pair"});
        }
        if (c.is_ple(il)) {
            GGMLType k = GGMLType::F32, v = GGMLType::F32;
            if (type_of(p + "ple_key.weight", &k) && type_of(p + "ple_value.weight", &v) && k != v)
                issues.push_back(Issue{IssueKind::Type, p + "ple_value.weight", ggml_type_name(k),
                                       ggml_type_name(v), "ple_key / ple_value share one type"});
        }
    }
    if (any_merged_hc && any_separate_hc)
        issues.push_back(Issue{IssueKind::Layout, "(hc layout)", "one form for every layer", "mixed",
                               "some layers store hc_*_down_inject and others hc_*_down + hc_*_inject; the "
                               "forward refuses a mixed hyper-connection layout"});

    // PLE table: rows come from the file, so it is checked here rather than in the table.
    if (!c.ple_layers.empty()) {
        const GGUFTensorInfo* pt = ld.tensor_info("per_layer_token_embd.weight");
        if (!pt) {
            issues.push_back(Issue{IssueKind::Missing, "per_layer_token_embd.weight",
                                   ne_text({(int64_t)c.ple_head_dim, (int64_t)c.ple_rows_needed}), "", "ple_table"});
        } else if (pt->shape.size() != 2 || pt->shape[0] != c.ple_head_dim) {
            issues.push_back(Issue{IssueKind::Shape, "per_layer_token_embd.weight",
                                   "[" + std::to_string(c.ple_head_dim) + ", rows >= " +
                                       std::to_string(c.ple_rows_needed) + "]",
                                   ne_text(pt->shape), "ple_table"});
        } else if (!is_ple_row_type(pt->ggml_type)) {
            issues.push_back(Issue{IssueKind::Type, "per_layer_token_embd.weight", type_text(ple_row_types()),
                                   ggml_type_name(pt->ggml_type), "ple_table: the PLE row dequant runs Q8_0 or "
                                                                   "IQ4_NL rows"});
        } else if ((int64_t)pt->shape[1] < (int64_t)c.ple_rows_needed) {
            issues.push_back(Issue{IssueKind::Shape, "per_layer_token_embd.weight",
                                   ne_text({(int64_t)c.ple_head_dim}), ne_text(pt->shape),
                                   "ple_table: " + std::to_string(pt->shape[1]) + " rows, the PLE head ranges need " +
                                       std::to_string(c.ple_rows_needed)});
        } else if (dense_row_bytes(pt->ggml_type, pt->shape[0]) * (size_t)pt->shape[1] != pt->nbytes) {
            issues.push_back(Issue{IssueKind::Shape, "per_layer_token_embd.weight",
                                   ne_text({(int64_t)c.ple_head_dim}), ne_text(pt->shape),
                                   "ple_table: " + std::to_string(pt->nbytes) + " bytes do not match its row type"});
        }
        if (ld.tensor_info("per_layer_token_embd.scale"))
            issues.push_back(Issue{IssueKind::Layout, "per_layer_token_embd.scale", "absent", "present",
                                   "the PLE table scale is not wired in this cut (check_dims refuses it)"});
    }

    // ---- tensors no part of the trunk forward reads --------------------------------
    const std::unordered_set<std::string> special = {"per_layer_token_embd.weight",
                                                     "per_layer_token_embd.scale"};
    std::vector<std::string> names = ld.tensor_names();
    std::sort(names.begin(), names.end());
    for (const std::string& n : names) {
        if (by_name.count(n) || special.count(n)) continue;
        std::string detail;
        const int il = parse_block(n, nullptr);
        if (il >= c.n_layers && il < c.n_layer_all)
            detail = "block " + std::to_string(il) + " is an MTP block: the trunk forward stops at n_layers=" +
                     std::to_string(c.n_layers) + " and the MTP head is a separate GGUF (--mtp-head)";
        else if (il >= c.n_layer_all)
            detail = "block index >= block_count (" + std::to_string(c.n_layer_all) + ")";
        else if (suffix_of(n).find("nextn.") != std::string::npos)
            detail = "a nextn.* tensor outside the MTP block range";
        issues.push_back(Issue{IssueKind::Unexpected, n, "", "", detail});
    }
    return issues;
}

} // namespace nt::q4x

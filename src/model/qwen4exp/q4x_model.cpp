// qwen4exp tensor inventory and model handle. Owner: T0.2.

#include "q4x_model.h"
#include "q4x_config.h"
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#ifndef _WIN32
#include <sys/resource.h>
#endif

namespace nt::q4x {

namespace {

constexpr uint64_t kPage = 4096;
constexpr uint64_t kSector = 512;

// Splits "blk.<il>.<suffix>" into (il, suffix). Returns -1 for global tensors.
int split_block_name(const std::string& name, std::string& suffix) {
    if (name.compare(0, 4, "blk.") != 0) {
        suffix = name;
        return -1;
    }
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) {
        suffix = name;
        return -1;
    }
    int il = 0;
    for (size_t i = 4; i < dot; i++) {
        if (name[i] < '0' || name[i] > '9') {
            suffix = name;
            return -1;
        }
        il = il * 10 + (name[i] - '0');
    }
    suffix = name.substr(dot + 1);
    return il;
}

bool ends_with(const std::string& s, const char* tail) {
    const size_t n = strlen(tail);
    return s.size() >= n && s.compare(s.size() - n, n, tail) == 0;
}

bool starts_with(const std::string& s, const char* head) {
    return s.compare(0, strlen(head), head) == 0;
}

// "x.weight" / "x.scale" / "x.bias" -> "x"
std::string base_of(const std::string& suffix) {
    size_t dot = suffix.rfind('.');
    return dot == std::string::npos ? suffix : suffix.substr(0, dot);
}

TensorClass classify(const std::string& name, int il, const std::string& suffix, const Config& c) {
    if (name.find("nextn.") != std::string::npos) return TensorClass::Mtp;
    if (il >= c.n_layers) return TensorClass::Mtp;
    if (il < 0) {
        if (starts_with(name, "per_layer_token_embd.")) return TensorClass::PleTable;
        if (starts_with(name, "token_embd.")) return TensorClass::TokenEmbd;
        if (starts_with(name, "output.")) return TensorClass::Output;
        return TensorClass::DenseOther;
    }
    const std::string b = base_of(suffix);
    if (b == "ffn_gate_exps" || b == "ffn_up_exps" || b == "ffn_down_exps" || b == "ffn_gate_up_exps") {
        return TensorClass::RoutedExpert;
    }
    if (b == "ffn_gate_shexp" || b == "ffn_up_shexp" || b == "ffn_down_shexp" || b == "ffn_gate_inp_shexp") {
        return TensorClass::SharedExpert;
    }
    return TensorClass::DenseOther;
}

const std::set<std::string>& known_layer_bases() {
    static const std::set<std::string> k = {
        "hc_attn_norm", "hc_attn_up", "hc_attn_down", "hc_attn_inject", "hc_attn_down_inject",
        "hc_ffn_norm", "hc_ffn_up", "hc_ffn_down", "hc_ffn_inject", "hc_ffn_down_inject",
        "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_output", "attn_q_norm", "attn_k_norm",
        "indexer.q_proj", "indexer.k_proj", "indexer.q_norm", "indexer.k_norm",
        "attn_qkv_gate", "attn_gate", "ssm_conv1d", "ssm_dt", "ssm_a", "ssm_beta_alpha",
        "ssm_beta", "ssm_alpha", "ssm_norm", "ssm_out",
        "ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d",
        "ffn_gate_inp", "ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps", "ffn_down_exps",
        "ffn_gate_inp_shexp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
        "nextn.eh_proj", "nextn.enorm", "nextn.hnorm", "nextn.hc_head_norm", "nextn.hc_head_down",
        "nextn.hc_head_up",
    };
    return k;
}

const std::set<std::string>& known_global_bases() {
    static const std::set<std::string> k = {
        "token_embd", "output", "per_layer_token_embd", "output_hc_norm", "output_hc_down", "output_hc_up",
    };
    return k;
}

void fold(Variant& agg, Variant v) {
    if (v == Variant::Absent) return;
    if (agg == Variant::Absent) agg = v;
    else if (agg != v) agg = Variant::Mixed;
}

std::string shape_str(const GGUFTensorInfo* t) {
    std::string s = "[";
    for (size_t i = 0; i < t->shape.size(); i++) {
        s += (i ? ", " : "") + std::to_string(t->shape[i]);
    }
    return s + "]";
}

bool shape_is(const GGUFTensorInfo* t, std::initializer_list<int64_t> want) {
    if (!t || t->shape.size() != want.size()) return false;
    size_t i = 0;
    for (int64_t w : want) {
        if (t->shape[i++] != w) return false;
    }
    return true;
}

// One "merged | a + b" pair of a layer. Returns the variant, or sets err when neither form is complete.
bool pair_variant(const LayerTensors& L, int il, const char* merged, std::initializer_list<const char*> parts,
                  Variant& out, std::string& err) {
    if (L.get(std::string(merged) + ".weight")) {
        out = Variant::Merged;
        return true;
    }
    for (const char* p : parts) {
        if (!L.get(std::string(p) + ".weight")) {
            err = "blk." + std::to_string(il) + ": neither " + merged + " nor " + p + " is present";
            return false;
        }
    }
    out = Variant::Separate;
    return true;
}

bool require(const LayerTensors& L, int il, const char* suffix, std::string& err) {
    if (!L.get(suffix)) {
        err = "missing tensor blk." + std::to_string(il) + "." + suffix;
        return false;
    }
    return true;
}

bool require_shape(const GGUFTensorInfo* t, const std::string& name, std::initializer_list<int64_t> want,
                   std::string& err) {
    if (!t) {
        err = "missing tensor " + name;
        return false;
    }
    if (!shape_is(t, want)) {
        std::string w = "[";
        size_t i = 0;
        for (int64_t x : want) w += (i++ ? ", " : "") + std::to_string(x);
        err = name + " has shape " + shape_str(t) + ", expected " + w + "]";
        return false;
    }
    return true;
}

std::string human(uint64_t b) {
    char buf[64];
    if (b >= 1000000000ull) snprintf(buf, sizeof(buf), "%.3f GB", b / 1e9);
    else if (b >= 1000000ull) snprintf(buf, sizeof(buf), "%.3f MB", b / 1e6);
    else snprintf(buf, sizeof(buf), "%.3f KB", b / 1e3);
    return buf;
}

} // namespace

const char* tensor_class_name(TensorClass c) {
    switch (c) {
        case TensorClass::RoutedExpert: return "routed_experts";
        case TensorClass::SharedExpert: return "shared_expert";
        case TensorClass::PleTable:     return "ple_table";
        case TensorClass::TokenEmbd:    return "token_embd";
        case TensorClass::Output:       return "output_head";
        case TensorClass::DenseOther:   return "dense_other";
        case TensorClass::Mtp:          return "mtp";
        case TensorClass::Count:        break;
    }
    return "?";
}

const char* ggml_type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32: return "F32";
        case GGMLType::F16: return "F16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q4_1: return "Q4_1";
        case GGMLType::Q5_0: return "Q5_0";
        case GGMLType::Q5_1: return "Q5_1";
        case GGMLType::Q8_0: return "Q8_0";
        case GGMLType::Q8_1: return "Q8_1";
        case GGMLType::Q2_K: return "Q2_K";
        case GGMLType::Q3_K: return "Q3_K";
        case GGMLType::Q4_K: return "Q4_K";
        case GGMLType::Q5_K: return "Q5_K";
        case GGMLType::Q6_K: return "Q6_K";
        case GGMLType::Q8_K: return "Q8_K";
        case GGMLType::IQ2_XXS: return "IQ2_XXS";
        case GGMLType::IQ2_XS: return "IQ2_XS";
        case GGMLType::IQ3_XXS: return "IQ3_XXS";
        case GGMLType::IQ1_S: return "IQ1_S";
        case GGMLType::IQ4_NL: return "IQ4_NL";
        case GGMLType::IQ3_S: return "IQ3_S";
        case GGMLType::IQ2_S: return "IQ2_S";
        case GGMLType::IQ4_XS: return "IQ4_XS";
        case GGMLType::I8: return "I8";
        case GGMLType::I16: return "I16";
        case GGMLType::I32: return "I32";
        case GGMLType::I64: return "I64";
        case GGMLType::F64: return "F64";
        case GGMLType::IQ1_M: return "IQ1_M";
        case GGMLType::BF16: return "BF16";
        case GGMLType::MXFP4: return "MXFP4";
    }
    return "?";
}

const char* variant_name(Variant v) {
    switch (v) {
        case Variant::Absent:   return "absent";
        case Variant::Separate: return "separate";
        case Variant::Merged:   return "merged";
        case Variant::Mixed:    return "mixed";
    }
    return "?";
}

const GGUFTensorInfo* LayerTensors::get(const std::string& suffix) const {
    auto it = by_suffix.find(suffix);
    return it == by_suffix.end() ? nullptr : it->second;
}

bool build_inventory(const GGUFLoader& ld, const Config& c, Inventory& inv, std::string& err) {
    inv = Inventory{};
    inv.layers.resize(c.n_layer_all);
    for (int il = 0; il < c.n_layer_all; il++) inv.layers[il].recr = c.is_recr[il] != 0;

    for (const std::string& name : ld.tensor_names()) {
        const GGUFTensorInfo* ti = ld.tensor_info(name);
        if (!ti) continue;
        std::string suffix;
        const int il = split_block_name(name, suffix);

        TensorRef r;
        r.info = ti;
        r.layer = il;
        r.file_offset = ld.shard_data_offset(ti->shard) + ti->offset;
        r.cls = classify(name, il, suffix, c);
        inv.tensors.push_back(r);
        inv.class_bytes[(int)r.cls] += ti->nbytes;
        inv.total_bytes += ti->nbytes;

        if (ends_with(name, ".scale")) inv.scale_tensors.push_back(ti);
        if (r.cls == TensorClass::Mtp) {
            inv.has_mtp = true;
            inv.mtp_tensor_count++;
        }

        const std::string b = base_of(suffix);
        if (il >= 0) {
            if (il >= c.n_layer_all) {
                inv.unexpected.push_back(name + " (block index beyond block_count)");
                continue;
            }
            inv.layers[il].by_suffix[suffix] = ti;
            if (!known_layer_bases().count(b)) inv.unexpected.push_back(name);
        } else {
            if (!known_global_bases().count(b)) inv.unexpected.push_back(name);
            if (name == "token_embd.weight") inv.token_embd = ti;
            else if (name == "output.weight") inv.output = ti;
            else if (name == "per_layer_token_embd.weight") inv.ple_table = ti;
            else if (name == "per_layer_token_embd.scale") inv.ple_table_scale = ti;
            else if (name == "output_hc_norm.weight") inv.hc_head_norm = ti;
            else if (name == "output_hc_down.weight") inv.hc_head_down = ti;
            else if (name == "output_hc_up.weight") inv.hc_head_up = ti;
        }
    }

    const int64_t H = c.hidden;
    const int64_t hc_dim = (int64_t)c.hc_mult * H;

    // globals
    if (!require_shape(inv.token_embd, "token_embd.weight", {H, c.vocab_size}, err)) return false;
    if (inv.output && !require_shape(inv.output, "output.weight", {H, c.vocab_size}, err)) return false;
    if (!require_shape(inv.hc_head_norm, "output_hc_norm.weight", {hc_dim}, err)) return false;
    if (!require_shape(inv.hc_head_down, "output_hc_down.weight", {hc_dim, c.hc_low_rank}, err)) return false;
    if (!require_shape(inv.hc_head_up, "output_hc_up.weight", {c.hc_low_rank, hc_dim}, err)) return false;
    if (!c.ple_layers.empty()) {
        if (!inv.ple_table || inv.ple_table->shape.size() != 2 || inv.ple_table->shape[0] != c.ple_head_dim) {
            err = "per_layer_token_embd.weight missing or not [ple_head_dim, rows]";
            return false;
        }
        inv.ple_rows = inv.ple_table->shape[1];
        if ((uint64_t)inv.ple_rows < c.ple_rows_needed) {
            err = "per_layer_token_embd.weight has too few rows for the PLE head ranges";
            return false;
        }
        inv.ple_row_bytes = inv.ple_table->nbytes / (uint64_t)inv.ple_rows;
    }

    // trunk layers: every tensor the qwen4exp forward reads, merged or separate
    for (int il = 0; il < c.n_layers; il++) {
        const LayerTensors& L = inv.layers[il];
        for (const char* s : {"hc_attn_norm.weight", "hc_attn_up.weight", "hc_ffn_norm.weight", "hc_ffn_up.weight",
                              "ffn_gate_inp.weight", "ffn_down_exps.weight", "ffn_gate_inp_shexp.weight",
                              "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
            if (!require(L, il, s, err)) return false;
        }
        Variant v;
        if (!pair_variant(L, il, "hc_attn_down_inject", {"hc_attn_down", "hc_attn_inject"}, v, err)) return false;
        fold(inv.hc_down_inject, v);
        if (!pair_variant(L, il, "hc_ffn_down_inject", {"hc_ffn_down", "hc_ffn_inject"}, v, err)) return false;
        fold(inv.hc_down_inject, v);
        if (!pair_variant(L, il, "ffn_gate_up_exps", {"ffn_gate_exps", "ffn_up_exps"}, v, err)) return false;
        fold(inv.experts_gate_up, v);

        if (L.recr) {
            for (const char* s : {"ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ssm_out.weight"}) {
                if (!require(L, il, s, err)) return false;
            }
            if (!pair_variant(L, il, "attn_qkv_gate", {"attn_qkv", "attn_gate"}, v, err)) return false;
            fold(inv.gdn_qkv_gate, v);
            if (!pair_variant(L, il, "ssm_beta_alpha", {"ssm_beta", "ssm_alpha"}, v, err)) return false;
            fold(inv.gdn_beta_alpha, v);
            if (!require_shape(L.get("ssm_conv1d.weight"), "blk." + std::to_string(il) + ".ssm_conv1d.weight",
                               {c.ssm_d_conv, c.gdn_conv_dim}, err)) return false;
        } else {
            for (const char* s : {"attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                  "indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight",
                                  "indexer.k_norm.weight"}) {
                if (!require(L, il, s, err)) return false;
            }
            if (!pair_variant(L, il, "attn_qkv", {"attn_q", "attn_k", "attn_v"}, v, err)) return false;
            fold(inv.attn_qkv, v);
        }
        if (c.is_ple(il)) {
            for (const char* s : {"ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight",
                                  "ple_norm_conv.weight", "ple_conv1d.weight"}) {
                if (!require(L, il, s, err)) return false;
            }
        }

        // routed expert shapes and per-expert strides
        const std::string p = "blk." + std::to_string(il) + ".";
        if (!require_shape(L.get("ffn_gate_inp.weight"), p + "ffn_gate_inp.weight", {H, c.n_expert}, err)) return false;
        if (!require_shape(L.get("ffn_down_exps.weight"), p + "ffn_down_exps.weight",
                           {c.n_ff_exp, H, c.n_expert}, err)) return false;
        uint64_t part[3] = {0, 0, 0};
        if (const GGUFTensorInfo* gu = L.get("ffn_gate_up_exps.weight")) {
            if (!require_shape(gu, p + "ffn_gate_up_exps.weight", {H, 2 * (int64_t)c.n_ff_exp, c.n_expert}, err)) return false;
            part[0] = gu->nbytes / c.n_expert / 2;
            part[1] = part[0];
        } else {
            const GGUFTensorInfo* g = L.get("ffn_gate_exps.weight");
            const GGUFTensorInfo* u = L.get("ffn_up_exps.weight");
            if (!require_shape(g, p + "ffn_gate_exps.weight", {H, c.n_ff_exp, c.n_expert}, err)) return false;
            if (!require_shape(u, p + "ffn_up_exps.weight", {H, c.n_ff_exp, c.n_expert}, err)) return false;
            if (g->nbytes % c.n_expert || u->nbytes % c.n_expert) {
                err = p + "gate/up expert tensor bytes are not a multiple of expert_count";
                return false;
            }
            part[0] = g->nbytes / c.n_expert;
            part[1] = u->nbytes / c.n_expert;
        }
        const GGUFTensorInfo* d = L.get("ffn_down_exps.weight");
        if (d->nbytes % c.n_expert) {
            err = p + "ffn_down_exps bytes are not a multiple of expert_count";
            return false;
        }
        part[2] = d->nbytes / c.n_expert;
        if (il == 0) {
            for (int k = 0; k < 3; k++) inv.expert_part_bytes[k] = part[k];
            inv.expert_bytes = part[0] + part[1] + part[2];
        }
    }
    return true;
}

void print_inventory(const GGUFLoader& ld, const Config& c, const Inventory& inv, bool per_tensor, FILE* out) {
    const int NC = (int)TensorClass::Count;

    // ---- splits
    fprintf(out, "\n== splits (header only: tensor data is never read) ==\n");
    fprintf(out, "  %-5s %-14s %-12s %-9s %-18s %-18s %s\n", "split", "file_bytes", "header_bytes", "tensors",
            "tensor_bytes", "data_section", "pad_bytes");
    std::vector<uint64_t> shard_tensor_bytes(ld.split_count(), 0);
    std::vector<int> shard_tensors(ld.split_count(), 0);
    for (const TensorRef& r : inv.tensors) {
        shard_tensor_bytes[r.info->shard] += r.info->nbytes;
        shard_tensors[r.info->shard]++;
    }
    uint64_t sum_files = 0, sum_data = 0;
    for (int s = 0; s < ld.split_count(); s++) {
        const uint64_t hdr = ld.shard_data_offset(s);
        const uint64_t data = ld.shard_data_length(s);
        sum_files += hdr + data;
        sum_data += data;
        fprintf(out, "  %-5d %-14" PRIu64 " %-12" PRIu64 " %-9d %-18" PRIu64 " %-18" PRIu64 " %" PRIu64 "\n",
                s + 1, hdr + data, hdr, shard_tensors[s], shard_tensor_bytes[s], data, data - shard_tensor_bytes[s]);
    }
    fprintf(out, "  total files %" PRIu64 " B (%s), tensors %zu, tensor bytes %" PRIu64 " B (%s)\n",
            sum_files, human(sum_files).c_str(), inv.tensors.size(), inv.total_bytes, human(inv.total_bytes).c_str());
    fprintf(out, "  split.tensors.count = %lld\n", (long long)ld.kv_int("split.tensors.count", -1));

    // ---- class x type table
    fprintf(out, "\n== bytes by class and type ==\n");
    fprintf(out, "  %-15s %-6s %8s %18s %20s %10s\n", "class", "type", "tensors", "bytes", "elements", "share");
    for (int k = 0; k < NC; k++) {
        std::map<std::string, std::pair<int, std::pair<uint64_t, uint64_t>>> by_type;  // type -> (n, (bytes, elems))
        for (const TensorRef& r : inv.tensors) {
            if ((int)r.cls != k) continue;
            uint64_t n = 1;
            for (int64_t x : r.info->shape) n *= (uint64_t)x;
            auto& e = by_type[ggml_type_name(r.info->ggml_type)];
            e.first++;
            e.second.first += r.info->nbytes;
            e.second.second += n;
        }
        for (const auto& [ty, e] : by_type) {
            fprintf(out, "  %-15s %-6s %8d %18" PRIu64 " %20" PRIu64 " %9.4f%%\n", tensor_class_name((TensorClass)k),
                    ty.c_str(), e.first, e.second.first, e.second.second,
                    100.0 * e.second.first / (double)inv.total_bytes);
        }
    }
    fprintf(out, "  ---- class totals\n");
    for (int k = 0; k < NC; k++) {
        fprintf(out, "  %-15s %18" PRIu64 " B  %s\n", tensor_class_name((TensorClass)k), inv.class_bytes[k],
                human(inv.class_bytes[k]).c_str());
    }
    fprintf(out, "  %-15s %18" PRIu64 " B  %s\n", "TOTAL", inv.total_bytes, human(inv.total_bytes).c_str());

    // ---- roles (one row per tensor name pattern)
    fprintf(out, "\n== tensor roles (blk.N = any block) ==\n");
    {
        struct Role { int n = 0; uint64_t bytes = 0; std::string type, shape, cls; };
        std::map<std::string, Role> roles;
        for (const TensorRef& r : inv.tensors) {
            std::string suffix;
            const int il = split_block_name(r.info->name, suffix);
            const std::string key = (il >= 0 ? "blk.N." + suffix : r.info->name) + " " +
                                    ggml_type_name(r.info->ggml_type) + " " + shape_str(r.info);
            Role& ro = roles[key];
            ro.n++;
            ro.bytes += r.info->nbytes;
            ro.cls = tensor_class_name(r.cls);
        }
        fprintf(out, "  %4s %-16s %16s  %s\n", "n", "class", "bytes", "name type shape");
        for (const auto& [k, ro] : roles) {
            fprintf(out, "  %4d %-16s %16" PRIu64 "  %s\n", ro.n, ro.cls.c_str(), ro.bytes, k.c_str());
        }
    }

    // ---- alignment
    fprintf(out, "\n== file offset alignment (absolute offset in the split file) ==\n");
    fprintf(out, "  %-15s %8s %12s %11s %9s  %s\n", "class", "tensors", "off%4096==0", "off%512==0", "residues",
            "offset % 4096 values (value x count)");
    for (int k = 0; k < NC; k++) {
        int n = 0, a4k = 0, a512 = 0;
        std::map<uint64_t, int> res;
        for (const TensorRef& r : inv.tensors) {
            if ((int)r.cls != k) continue;
            n++;
            a4k += (r.file_offset % kPage) == 0;
            a512 += (r.file_offset % kSector) == 0;
            res[r.file_offset % kPage]++;
        }
        if (n == 0) {
            fprintf(out, "  %-15s %8d\n", tensor_class_name((TensorClass)k), 0);
            continue;
        }
        std::string vals;
        int shown = 0;
        for (const auto& [v, cnt] : res) {
            if (shown++ == 12) {
                vals += " ...";
                break;
            }
            vals += (vals.empty() ? "" : " ") + std::to_string(v) + "x" + std::to_string(cnt);
        }
        fprintf(out, "  %-15s %8d %12d %11d %9zu  %s\n", tensor_class_name((TensorClass)k), n, a4k, a512,
                res.size(), vals.c_str());
    }
    {
        // every per-expert slice inherits its tensor's residue when the stride is a multiple of 4096
        int n_exp_t = 0, a4k = 0;
        for (const TensorRef& r : inv.tensors) {
            if (r.cls != TensorClass::RoutedExpert) continue;
            n_exp_t++;
            a4k += (r.file_offset % kPage) == 0;
        }
        const bool strides_page = inv.expert_part_bytes[0] % kPage == 0 && inv.expert_part_bytes[1] % kPage == 0 &&
                                  inv.expert_part_bytes[2] % kPage == 0;
        fprintf(out, "  routed expert per-expert strides (gate, up, down): %" PRIu64 ", %" PRIu64 ", %" PRIu64
                " B; %% 4096 = %" PRIu64 ", %" PRIu64 ", %" PRIu64 "\n",
                inv.expert_part_bytes[0], inv.expert_part_bytes[1], inv.expert_part_bytes[2],
                inv.expert_part_bytes[0] % kPage, inv.expert_part_bytes[1] % kPage, inv.expert_part_bytes[2] % kPage);
        if (strides_page) {
            fprintf(out, "  per-expert slices 4096-aligned: %lld of %lld (stride is a page multiple, so each slice "
                    "has its tensor's residue)\n",
                    (long long)a4k * c.n_expert, (long long)n_exp_t * c.n_expert);
        }
        fprintf(out, "  one expert (gate + up + down): %" PRIu64 " B; routed bytes per token: %d layers x %d x %"
                PRIu64 " = %" PRIu64 " B\n", inv.expert_bytes, c.n_layers, c.n_expert_used, inv.expert_bytes,
                (uint64_t)c.n_layers * c.n_expert_used * inv.expert_bytes);
    }

    // ---- structural facts
    fprintf(out, "\n== storage variants ==\n");
    fprintf(out, "  %-44s %s\n", "routed experts gate/up (ffn_gate_up_exps)", variant_name(inv.experts_gate_up));
    fprintf(out, "  %-44s %s\n", "HC down/inject (hc_*_down_inject)", variant_name(inv.hc_down_inject));
    fprintf(out, "  %-44s %s\n", "GDN qkv/gate (attn_qkv_gate)", variant_name(inv.gdn_qkv_gate));
    fprintf(out, "  %-44s %s\n", "GDN beta/alpha (ssm_beta_alpha)", variant_name(inv.gdn_beta_alpha));
    fprintf(out, "  %-44s %s\n", "full-attention q/k/v (attn_qkv)", variant_name(inv.attn_qkv));
    fprintf(out, "  %-44s %s\n", "output head", inv.output ? "output.weight present" : "absent (tied to token_embd)");

    fprintf(out, "\n== MTP ==\n");
    fprintf(out, "  nextn_predict_layers key: %s; MTP tensors: %d (%" PRIu64 " B); MTP present: %s\n",
            ld.kv_has("qwen4exp.nextn_predict_layers") ? "present" : "absent", inv.mtp_tensor_count,
            inv.class_bytes[(int)TensorClass::Mtp], inv.has_mtp ? "yes" : "no");

    fprintf(out, "\n== .scale tensors ==\n");
    fprintf(out, "  count: %zu\n", inv.scale_tensors.size());
    for (const GGUFTensorInfo* t : inv.scale_tensors) {
        fprintf(out, "  %s %s %s\n", t->name.c_str(), ggml_type_name(t->ggml_type), shape_str(t).c_str());
    }

    fprintf(out, "\n== PLE table ==\n");
    if (inv.ple_table) {
        fprintf(out, "  per_layer_token_embd.weight %s %s, %" PRIu64 " B, split %d, file offset %" PRIu64
                " (%% 4096 = %" PRIu64 ", %% 512 = %" PRIu64 ")\n",
                ggml_type_name(inv.ple_table->ggml_type), shape_str(inv.ple_table).c_str(), inv.ple_table->nbytes,
                inv.ple_table->shard + 1, ld.shard_data_offset(inv.ple_table->shard) + inv.ple_table->offset,
                (ld.shard_data_offset(inv.ple_table->shard) + inv.ple_table->offset) % kPage,
                (ld.shard_data_offset(inv.ple_table->shard) + inv.ple_table->offset) % kSector);
        fprintf(out, "  rows %" PRId64 " (needed by head ranges %" PRIu64 ", padding %" PRId64 "), row bytes %" PRIu64
                ", scale tensor: %s\n", inv.ple_rows, c.ple_rows_needed, inv.ple_rows - (int64_t)c.ple_rows_needed,
                inv.ple_row_bytes, inv.ple_table_scale ? "present" : "absent");
    } else {
        fprintf(out, "  absent\n");
    }

    fprintf(out, "\n== unexpected tensors (not read by the qwen4exp loader) ==\n");
    fprintf(out, "  count: %zu\n", inv.unexpected.size());
    for (const std::string& n : inv.unexpected) fprintf(out, "  %s\n", n.c_str());

    if (per_tensor) {
        fprintf(out, "\n== tensors (file order) ==\n");
        fprintf(out, "  %-5s %-5s %14s %6s %-6s %-22s %14s %-15s %s\n", "idx", "split", "file_offset", "%4096",
                "type", "shape", "bytes", "class", "name");
        int i = 0;
        for (const TensorRef& r : inv.tensors) {
            fprintf(out, "  %-5d %-5d %14" PRIu64 " %6" PRIu64 " %-6s %-22s %14zu %-15s %s\n", i++, r.info->shard + 1,
                    r.file_offset, r.file_offset % kPage, ggml_type_name(r.info->ggml_type), shape_str(r.info).c_str(),
                    r.info->nbytes, tensor_class_name(r.cls), r.info->name.c_str());
        }
    }
}

int inspect(const std::string& model_path) {
#ifndef _WIN32
    struct rusage ru0 {};
    getrusage(RUSAGE_SELF, &ru0);
#endif
    const auto t0 = std::chrono::steady_clock::now();

    GGUFLoader ld;
    if (!ld.load(model_path)) {
        fprintf(stderr, "qwen4exp: cannot load %s\n", model_path.c_str());
        return 1;
    }
    Config cfg;
    std::string err;
    if (!load_config(ld, cfg, err)) {
        fprintf(stderr, "qwen4exp: config error: %s\n", err.c_str());
        return 1;
    }
    Inventory inv;
    const bool inv_ok = build_inventory(ld, cfg, inv, err);

    FILE* out = stdout;
    fprintf(out, "qwen4exp --inspect\n");
    for (int s = 0; s < ld.split_count(); s++) {
        const std::string& p = ld.shard_path(s);
        const size_t slash = p.find_last_of('/');
        fprintf(out, "  split %d: %s\n", s + 1, slash == std::string::npos ? p.c_str() : p.c_str() + slash + 1);
    }
    fprintf(out, "  general.name: %s; general.file_type: %lld; quantized_by: %s\n",
            ld.kv_string("general.name", "?").c_str(), (long long)ld.kv_int("general.file_type", -1),
            ld.kv_string("general.quantized_by", "?").c_str());
    fprintf(out, "\n");
    print_config(ld, cfg, out);
    print_inventory(ld, cfg, inv, true, out);
    fflush(out);

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
#ifndef _WIN32
    struct rusage ru1 {};
    getrusage(RUSAGE_SELF, &ru1);
    long long read_bytes = -1;
    if (FILE* io = fopen("/proc/self/io", "r")) {
        char line[128];
        while (fgets(line, sizeof(line), io)) {
            if (sscanf(line, "read_bytes: %lld", &read_bytes) == 1) break;
        }
        fclose(io);
    }
    // the loader maps each split and parses only [0, data_offset); no tensor data pointer is dereferenced here
    fprintf(stderr, "qwen4exp inspect: %.3f s, major page faults during inspect %ld, "
            "process read_bytes %lld (whole process, includes shared libraries)\n",
            secs, ru1.ru_majflt - ru0.ru_majflt, read_bytes);
#else
    fprintf(stderr, "qwen4exp inspect: %.3f s\n", secs);
#endif
    if (!inv_ok) {
        fprintf(stderr, "qwen4exp: inventory error: %s\n", err.c_str());
        return 1;
    }
    return 0;
}

} // namespace nt::q4x

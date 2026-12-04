// qwen4exp hyperparameters read from the GGUF metadata. Owner: T0.2.

#include "q4x_config.h"
#include <algorithm>
#include <cinttypes>
#include <cstdint>

namespace nt::q4x {

namespace {

const char* kArch = "qwen4exp";

std::string akey(const char* suffix) {
    return std::string(kArch) + "." + suffix;
}

// Required scalar integer. Sets err and returns false when absent or not numeric.
bool req_int(const GGUFLoader& ld, const std::string& key, int& out, std::string& err) {
    const GGUFValue* v = ld.kv(key);
    if (!v || !v->is_numeric()) {
        err = "missing required key " + key;
        return false;
    }
    out = (int)ld.kv_int(key, 0);
    return true;
}

bool req_float(const GGUFLoader& ld, const std::string& key, float& out, std::string& err) {
    const GGUFValue* v = ld.kv(key);
    if (!v || !v->is_numeric()) {
        err = "missing required key " + key;
        return false;
    }
    out = ld.kv_float(key, 0.0f);
    return true;
}

bool require_positive(const std::string& key, int v, std::string& err) {
    if (v <= 0) {
        err = key + " must be greater than zero, got " + std::to_string(v);
        return false;
    }
    return true;
}

// Integer key that may be a scalar or a per-layer array (llama.cpp get_key_or_arr).
bool key_or_arr(const GGUFLoader& ld, const std::string& key, int n, std::vector<int>& out,
                bool required, std::string& err) {
    const GGUFValue* v = ld.kv(key);
    if (!v) {
        if (required) {
            err = "missing required key " + key;
            return false;
        }
        return true;
    }
    if (v->is_array()) {
        if ((int)v->array.ints.size() != n) {
            err = key + " has " + std::to_string(v->array.ints.size()) + " entries, expected " + std::to_string(n);
            return false;
        }
        out.assign(v->array.ints.begin(), v->array.ints.end());
        return true;
    }
    if (!v->is_numeric()) {
        err = key + " is not an integer";
        return false;
    }
    out.assign(n, (int)v->i);
    return true;
}

bool u64_array(const GGUFLoader& ld, const std::string& key, size_t n_min, std::vector<uint64_t>& out,
               std::string& err) {
    const std::vector<int64_t>* a = ld.kv_int_array(key);
    if (!a) {
        err = "missing required key " + key;
        return false;
    }
    if (a->size() < n_min) {
        err = key + " has " + std::to_string(a->size()) + " entries, but at least " +
              std::to_string(n_min) + " are required";
        return false;
    }
    out.clear();
    for (int64_t x : *a) out.push_back((uint64_t)x);   // the loader keeps u64 bit exact
    return true;
}

const char* gguf_type_name(GGUFType t) {
    switch (t) {
        case GGUFType::UINT8:   return "u8";
        case GGUFType::INT8:    return "i8";
        case GGUFType::UINT16:  return "u16";
        case GGUFType::INT16:   return "i16";
        case GGUFType::UINT32:  return "u32";
        case GGUFType::INT32:   return "i32";
        case GGUFType::FLOAT32: return "f32";
        case GGUFType::BOOL:    return "bool";
        case GGUFType::STRING:  return "str";
        case GGUFType::ARRAY:   return "arr";
        case GGUFType::UINT64:  return "u64";
        case GGUFType::INT64:   return "i64";
        case GGUFType::FLOAT64: return "f64";
    }
    return "?";
}

} // namespace

bool Config::is_ple(int il) const {
    return std::find(ple_layers.begin(), ple_layers.end(), il) != ple_layers.end();
}

bool load_config(const GGUFLoader& ld, Config& c, std::string& err) {
    c = Config{};
    const std::string arch = ld.kv_string("general.architecture", "");
    if (arch != kArch) {
        err = "not a qwen4exp model (general.architecture = '" + arch + "')";
        return false;
    }

    // trunk
    if (!req_int(ld, akey("block_count"), c.n_layer_all, err)) return false;
    if (!require_positive(akey("block_count"), c.n_layer_all, err)) return false;
    c.n_nextn = (int)ld.kv_int(akey("nextn_predict_layers"), 0);
    if (c.n_nextn < 0 || c.n_nextn > c.n_layer_all) {
        err = "nextn_predict_layers out of range";
        return false;
    }
    c.n_layers = c.n_layer_all - c.n_nextn;
    if (!req_int(ld, akey("embedding_length"), c.hidden, err)) return false;
    c.n_ctx_train = (int)ld.kv_int(akey("context_length"), 0);
    if (!req_float(ld, akey("attention.layer_norm_rms_epsilon"), c.norm_eps, err)) return false;
    c.vocab_size = (int)ld.vocab().tokens.size();

    // full attention
    if (!req_int(ld, akey("attention.head_count"), c.n_head, err)) return false;
    if (!req_int(ld, akey("attention.head_count_kv"), c.n_head_kv, err)) return false;
    if (!req_int(ld, akey("attention.key_length"), c.head_dim_k, err)) return false;
    if (!req_int(ld, akey("attention.value_length"), c.head_dim_v, err)) return false;
    if (!require_positive(akey("attention.head_count_kv"), c.n_head_kv, err)) return false;
    if (c.n_head % c.n_head_kv != 0) {
        err = "attention.head_count is not a multiple of head_count_kv";
        return false;
    }

    // layer roles: attention.recurrent_layers if present, else every interval-th layer is full attention
    c.is_recr.assign(c.n_layer_all, 0);
    if (const GGUFValue* rl = ld.kv(akey("attention.recurrent_layers"))) {
        if (!rl->is_array() || (int)rl->array.ints.size() != c.n_layer_all) {
            err = "attention.recurrent_layers must be an array of block_count entries";
            return false;
        }
        for (int i = 0; i < c.n_layer_all; i++) c.is_recr[i] = rl->array.ints[i] ? 1 : 0;
        c.full_attn_interval = (int)ld.kv_int(akey("full_attention_interval"), 0);
    } else {
        c.full_attn_interval = (int)ld.kv_int(akey("full_attention_interval"), 4);
        if (!require_positive(akey("full_attention_interval"), c.full_attn_interval, err)) return false;
        for (int i = 0; i < c.n_layer_all; i++) {
            c.is_recr[i] = (i < c.n_layers && (i + 1) % c.full_attn_interval != 0) ? 1 : 0;
        }
    }

    // rope
    if (!req_int(ld, akey("rope.dimension_count"), c.rope_dim, err)) return false;
    if (!req_float(ld, akey("rope.freq_base"), c.rope_theta, err)) return false;
    {
        const std::vector<int64_t>* s = ld.kv_int_array(akey("rope.dimension_sections"));
        if (!s || s->size() < 4) {
            err = "missing required key " + akey("rope.dimension_sections") + " (4 entries)";
            return false;
        }
        for (int i = 0; i < 4; i++) c.rope_sections[i] = (int)(*s)[i];
    }

    // gated DeltaNet
    if (!req_int(ld, akey("ssm.conv_kernel"), c.ssm_d_conv, err)) return false;
    if (!req_int(ld, akey("ssm.inner_size"), c.ssm_d_inner, err)) return false;
    if (!req_int(ld, akey("ssm.state_size"), c.ssm_d_state, err)) return false;
    if (!req_int(ld, akey("ssm.time_step_rank"), c.ssm_dt_rank, err)) return false;
    if (!req_int(ld, akey("ssm.group_count"), c.ssm_n_group, err)) return false;
    if (!require_positive(akey("ssm.conv_kernel"), c.ssm_d_conv, err)) return false;
    if (!require_positive(akey("ssm.inner_size"), c.ssm_d_inner, err)) return false;
    if (!require_positive(akey("ssm.state_size"), c.ssm_d_state, err)) return false;
    if (!require_positive(akey("ssm.time_step_rank"), c.ssm_dt_rank, err)) return false;
    if (!require_positive(akey("ssm.group_count"), c.ssm_n_group, err)) return false;
    c.gdn_key_dim   = c.ssm_d_state * c.ssm_n_group;
    c.gdn_value_dim = c.ssm_d_state * c.ssm_dt_rank;
    c.gdn_conv_dim  = 2 * c.gdn_key_dim + c.gdn_value_dim;
    if (c.gdn_value_dim != c.ssm_d_inner) {
        err = "ssm.inner_size != ssm.state_size * ssm.time_step_rank";
        return false;
    }
    if (c.ssm_dt_rank % c.ssm_n_group != 0) {
        err = "ssm.time_step_rank is not a multiple of ssm.group_count";
        return false;
    }

    // hyper-connections
    if (!req_int(ld, akey("hyper_connection.count"), c.hc_mult, err)) return false;
    if (!req_int(ld, akey("hyper_connection.low_rank"), c.hc_low_rank, err)) return false;
    if (c.hc_mult <= 1) {
        err = "hyper_connection.count must be greater than one";
        return false;
    }
    if (!require_positive(akey("hyper_connection.low_rank"), c.hc_low_rank, err)) return false;

    // QSA indexer
    if (!req_int(ld, akey("attention.indexer.head_count"), c.indexer_n_head, err)) return false;
    if (!req_int(ld, akey("attention.indexer.key_length"), c.indexer_head_dim, err)) return false;
    if (!req_int(ld, akey("attention.indexer.top_k"), c.indexer_top_k, err)) return false;
    if (!require_positive(akey("attention.indexer.head_count"), c.indexer_n_head, err)) return false;
    if (!require_positive(akey("attention.indexer.key_length"), c.indexer_head_dim, err)) return false;
    if (!require_positive(akey("attention.indexer.top_k"), c.indexer_top_k, err)) return false;
    if (!key_or_arr(ld, akey("attention.compress_ratios"), c.n_layer_all, c.compress_ratios, true, err)) return false;
    c.indexer_kpool = 0;
    for (int il = 0; il < c.n_layer_all; il++) {
        const int r = c.compress_ratios[il];
        if (r == 0) continue;
        if (c.indexer_kpool != 0 && r != c.indexer_kpool) {
            err = "QSA layers must share one compress ratio";
            return false;
        }
        c.indexer_kpool = r;
    }
    if (c.indexer_kpool == 1 || (c.indexer_kpool > 0 && c.indexer_top_k % c.indexer_kpool != 0)) {
        err = "QSA needs a compress ratio above 1 that divides the indexer top_k";
        return false;
    }

    // PLE
    if (const std::vector<int64_t>* pl = ld.kv_int_array(akey("ple.layers")); pl && !pl->empty()) {
        if (pl->size() != 1) {
            err = "ple.layers lists " + std::to_string(pl->size()) + " layers, only one is supported";
            return false;
        }
        for (int64_t il : *pl) {
            if (il < 0 || il >= c.n_layer_all) {
                err = "PLE layer out of range";
                return false;
            }
            c.ple_layers.push_back((int)il);
        }
        if (!req_int(ld, akey("ple.ngram_size"), c.ple_ngram_size, err)) return false;
        if (!req_int(ld, akey("ple.heads_per_ngram"), c.ple_heads_per_ngram, err)) return false;
        if (!req_int(ld, akey("ple.conv_kernel"), c.ple_conv_kernel, err)) return false;
        if (!req_int(ld, akey("ple.eos_token_id"), c.ple_eos_token_id, err)) return false;
        c.ple_image_token_id = (int)ld.kv_int(akey("ple.image_token_id"), 0);   // llama-hparams.h default
        if (!req_int(ld, akey("embedding_length_per_layer_input"), c.ple_head_dim, err)) return false;
        if (!require_positive(akey("ple.conv_kernel"), c.ple_conv_kernel, err)) return false;
        if (!require_positive(akey("embedding_length_per_layer_input"), c.ple_head_dim, err)) return false;
        if (c.ple_ngram_size < 2) {
            err = "ple.ngram_size out of range";
            return false;
        }
        c.ple_n_heads = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;
        if (c.ple_n_heads <= 0) {
            err = "PLE head count out of range";
            return false;
        }
        if (!u64_array(ld, akey("ple.layer_multipliers"), (size_t)c.ple_ngram_size, c.ple_layer_multipliers, err)) return false;
        if (!u64_array(ld, akey("ple.head_offsets"), (size_t)c.ple_n_heads, c.ple_head_offsets, err)) return false;
        if (!u64_array(ld, akey("ple.head_vocab_sizes"), (size_t)c.ple_n_heads, c.ple_head_vocab_sizes, err)) return false;
        for (int h = 0; h < c.ple_n_heads; h++) {
            const uint64_t off = c.ple_head_offsets[h];
            const uint64_t voc = c.ple_head_vocab_sizes[h];
            if (voc == 0 || off > INT32_MAX || voc > INT32_MAX || off + voc > INT32_MAX) {
                err = "PLE head " + std::to_string(h) + " range does not fit the int32 row index";
                return false;
            }
            c.ple_rows_needed = std::max<uint64_t>(c.ple_rows_needed, off + voc);
        }
        for (int il : c.ple_layers) {
            if (!c.is_recr[il]) {
                err = "PLE layer " + std::to_string(il) + " is not a linear attention layer";
                return false;
            }
        }
    }

    // MoE
    if (!req_int(ld, akey("expert_count"), c.n_expert, err)) return false;
    {
        std::vector<int> used;
        if (!key_or_arr(ld, akey("expert_used_count"), c.n_layer_all, used, true, err)) return false;
        c.n_expert_used = used.empty() ? 0 : used[0];
        for (int u : used) {
            if (u != c.n_expert_used) {
                err = "per-layer expert_used_count is not supported";
                return false;
            }
        }
    }
    if (!req_int(ld, akey("expert_feed_forward_length"), c.n_ff_exp, err)) return false;
    if (!req_int(ld, akey("expert_shared_feed_forward_length"), c.n_ff_shexp, err)) return false;
    if (!require_positive(akey("expert_count"), c.n_expert, err)) return false;
    if (c.n_expert_used <= 0 || c.n_expert_used > c.n_expert) {
        err = "expert_used_count out of range";
        return false;
    }
    c.has_expert_weights_scale = ld.kv_has(akey("expert_weights_scale"));
    c.expert_weights_scale = ld.kv_float(akey("expert_weights_scale"), 0.0f);

    // tokenizer
    c.bos_id = (int)ld.kv_int("tokenizer.ggml.bos_token_id", -1);
    c.eos_id = (int)ld.kv_int("tokenizer.ggml.eos_token_id", -1);
    c.pad_id = (int)ld.kv_int("tokenizer.ggml.padding_token_id", -1);
    c.tokenizer_pre = ld.vocab().pre;
    return true;
}

void print_config(const GGUFLoader& ld, const Config& c, FILE* out) {
    auto src = [&](const std::string& key) -> std::string {
        const GGUFValue* v = ld.kv(key);
        if (!v) return "[" + key + ": absent]";
        std::string t = gguf_type_name(v->type);
        if (v->is_array()) t += std::string("<") + gguf_type_name(v->array.elem_type) + ">";
        return "[" + key + " " + t + "]";
    };
    auto line_i = [&](const char* name, long long v, const std::string& key) {
        fprintf(out, "  %-28s %-14lld %s\n", name, v, src(key).c_str());
    };
    auto line_f = [&](const char* name, double v, const std::string& key) {
        fprintf(out, "  %-28s %-14.9g %s\n", name, v, src(key).c_str());
    };
    auto line_d = [&](const char* name, long long v, const char* how) {
        fprintf(out, "  %-28s %-14lld (derived: %s)\n", name, v, how);
    };
    auto list_i = [&](const std::vector<int>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + std::to_string(v[i]);
        return s + "]";
    };
    auto list_u = [&](const std::vector<uint64_t>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + std::to_string(v[i]);
        return s + "]";
    };

    fprintf(out, "== hyperparameters (DESIGN 1.1) ==\n");
    fprintf(out, "trunk\n");
    line_i("n_layer_all", c.n_layer_all, akey("block_count"));
    line_i("n_nextn (MTP blocks)", c.n_nextn, akey("nextn_predict_layers"));
    line_d("n_layers (trunk)", c.n_layers, "block_count - nextn_predict_layers");
    line_i("hidden", c.hidden, akey("embedding_length"));
    line_i("n_ctx_train", c.n_ctx_train, akey("context_length"));
    // the loader moves tokenizer.ggml.tokens into vocab(), so it is not in the KV map
    fprintf(out, "  %-28s %-14d [tokenizer.ggml.tokens length]\n", "vocab_size", c.vocab_size);
    line_f("rms_eps", c.norm_eps, akey("attention.layer_norm_rms_epsilon"));

    fprintf(out, "full attention\n");
    line_i("n_head", c.n_head, akey("attention.head_count"));
    line_i("n_head_kv", c.n_head_kv, akey("attention.head_count_kv"));
    line_i("head_dim_k", c.head_dim_k, akey("attention.key_length"));
    line_i("head_dim_v", c.head_dim_v, akey("attention.value_length"));
    line_i("full_attention_interval", c.full_attn_interval, akey("full_attention_interval"));
    fprintf(out, "  %-28s %s\n", "recurrent_layers key", src(akey("attention.recurrent_layers")).c_str());
    {
        std::vector<int> full, lin;
        for (int i = 0; i < c.n_layer_all; i++) (c.is_recr[i] ? lin : full).push_back(i);
        fprintf(out, "  %-28s %zu %s\n", "full-attention layers", full.size(), list_i(full).c_str());
        fprintf(out, "  %-28s %zu (all other layers)\n", "linear (GDN) layers", lin.size());
    }

    fprintf(out, "rope\n");
    line_i("rope_dim", c.rope_dim, akey("rope.dimension_count"));
    fprintf(out, "  %-28s [%d, %d, %d, %d] %s\n", "rope_sections", c.rope_sections[0], c.rope_sections[1],
            c.rope_sections[2], c.rope_sections[3], src(akey("rope.dimension_sections")).c_str());
    line_f("rope_theta", c.rope_theta, akey("rope.freq_base"));

    fprintf(out, "gated DeltaNet\n");
    line_i("conv_kernel", c.ssm_d_conv, akey("ssm.conv_kernel"));
    line_i("head_dim (state_size)", c.ssm_d_state, akey("ssm.state_size"));
    line_i("k heads (group_count)", c.ssm_n_group, akey("ssm.group_count"));
    line_i("v heads (time_step_rank)", c.ssm_dt_rank, akey("ssm.time_step_rank"));
    line_i("inner_size", c.ssm_d_inner, akey("ssm.inner_size"));
    line_d("key_dim", c.gdn_key_dim, "state_size * group_count");
    line_d("value_dim", c.gdn_value_dim, "state_size * time_step_rank");
    line_d("conv_dim", c.gdn_conv_dim, "2 * key_dim + value_dim");

    fprintf(out, "hyper-connections\n");
    line_i("hc_mult", c.hc_mult, akey("hyper_connection.count"));
    line_i("hc_low_rank", c.hc_low_rank, akey("hyper_connection.low_rank"));

    fprintf(out, "QSA indexer\n");
    line_i("indexer_n_head", c.indexer_n_head, akey("attention.indexer.head_count"));
    line_i("indexer_head_dim", c.indexer_head_dim, akey("attention.indexer.key_length"));
    line_i("indexer_top_k", c.indexer_top_k, akey("attention.indexer.top_k"));
    fprintf(out, "  %-28s %s %s\n", "compress_ratios", list_i(c.compress_ratios).c_str(),
            src(akey("attention.compress_ratios")).c_str());
    line_d("indexer_kpool", c.indexer_kpool, "the single non-zero compress ratio");

    fprintf(out, "PLE\n");
    fprintf(out, "  %-28s %s %s\n", "ple_layers", list_i(c.ple_layers).c_str(), src(akey("ple.layers")).c_str());
    line_i("ngram_size", c.ple_ngram_size, akey("ple.ngram_size"));
    line_i("heads_per_ngram", c.ple_heads_per_ngram, akey("ple.heads_per_ngram"));
    line_i("ple_conv_kernel", c.ple_conv_kernel, akey("ple.conv_kernel"));
    line_i("ple_eos_token_id", c.ple_eos_token_id, akey("ple.eos_token_id"));
    line_i("ple_image_token_id", c.ple_image_token_id, akey("ple.image_token_id"));
    line_i("ple_head_dim", c.ple_head_dim, akey("embedding_length_per_layer_input"));
    line_d("ple_n_heads", c.ple_n_heads, "(ngram_size - 1) * heads_per_ngram");
    line_d("ple floats per token", (long long)c.ple_n_heads * c.ple_head_dim, "ple_n_heads * ple_head_dim");
    fprintf(out, "  %-28s %s %s\n", "layer_multipliers", list_u(c.ple_layer_multipliers).c_str(),
            src(akey("ple.layer_multipliers")).c_str());
    fprintf(out, "  %-28s %s %s\n", "head_offsets", list_u(c.ple_head_offsets).c_str(),
            src(akey("ple.head_offsets")).c_str());
    fprintf(out, "  %-28s %s %s\n", "head_vocab_sizes", list_u(c.ple_head_vocab_sizes).c_str(),
            src(akey("ple.head_vocab_sizes")).c_str());
    line_d("ple rows needed", (long long)c.ple_rows_needed, "max(head_offset + head_vocab_size)");
    fprintf(out, "  %-28s %s\n", "ngram_vocab_size_base key", src(akey("ple.ngram_vocab_size_base")).c_str());

    fprintf(out, "MoE\n");
    line_i("n_expert", c.n_expert, akey("expert_count"));
    line_i("n_expert_used", c.n_expert_used, akey("expert_used_count"));
    line_i("n_ff_exp", c.n_ff_exp, akey("expert_feed_forward_length"));
    line_i("n_ff_shexp", c.n_ff_shexp, akey("expert_shared_feed_forward_length"));
    line_f("expert_weights_scale", c.expert_weights_scale, akey("expert_weights_scale"));
    fprintf(out, "  %-28s %s\n", "expert_weights_norm key", src(akey("expert_weights_norm")).c_str());
    fprintf(out, "  %-28s %s\n", "expert_gating_func key", src(akey("expert_gating_func")).c_str());
    fprintf(out, "  %-28s %s\n", "expert_shared_count key", src(akey("expert_shared_count")).c_str());
    fprintf(out, "  %-28s %s\n", "gating used by llama.cpp", "softmax, renormalized top-k (qwen4exp.cpp build_moe_ffn call)");

    fprintf(out, "tokenizer\n");
    line_i("bos_id", c.bos_id, "tokenizer.ggml.bos_token_id");
    line_i("eos_id", c.eos_id, "tokenizer.ggml.eos_token_id");
    line_i("pad_id", c.pad_id, "tokenizer.ggml.padding_token_id");
    fprintf(out, "  %-28s %-14s %s\n", "pre", c.tokenizer_pre.c_str(), src("tokenizer.ggml.pre").c_str());

    fprintf(out, "hadamard folding\n");
    fprintf(out, "  %-28s %s\n", "prism.hadamard.version", src("prism.hadamard.version").c_str());
    fprintf(out, "  %-28s %s\n", "prism.hadamard.weight_names", src("prism.hadamard.weight_names").c_str());
}

// Relations, not values: the engine is the qwen4exp family (Qwen3.8-Flash-Next and Qwen4-35B-A3B
// ship different bodies), so what a Config has to satisfy is what the kernels assume.
std::string check_config_dims(const Config& c) {
    if (c.n_layers <= 0) return "n_layers";
    if (c.hidden <= 0 || c.hidden % 64 != 0) return "hidden is not a positive multiple of 64";
    if (c.hc_mult <= 1) return "hyper-connection count must be greater than one";
    if (c.hc_low_rank <= 0) return "hyper-connection low_rank";

    if (c.ssm_d_conv != kGdnConvK) return "ssm.conv_kernel != 4 (the conv kernel is unrolled for K = 4)";
    if (c.ssm_d_state != kGdnHeadDim) return "ssm.state_size != 128 (the GDN kernels tile a 128-wide head)";
    if (c.ssm_n_group <= 0 || c.ssm_dt_rank <= 0) return "ssm.group_count / ssm.time_step_rank";
    if (c.ssm_dt_rank % c.ssm_n_group != 0) return "ssm.time_step_rank is not a multiple of ssm.group_count";
    if (c.gdn_key_dim != c.ssm_d_state * c.ssm_n_group) return "gdn key_dim != state_size * group_count";
    if (c.gdn_value_dim != c.ssm_d_state * c.ssm_dt_rank) return "gdn value_dim != state_size * time_step_rank";
    if (c.gdn_conv_dim != 2 * c.gdn_key_dim + c.gdn_value_dim) return "gdn conv_dim != 2 * key_dim + value_dim";
    if (c.ssm_d_inner != c.gdn_value_dim) return "ssm.inner_size != gdn value_dim";
    if (!gdn_dims_from(c).valid()) return "gdn geometry (head counts and dims disagree)";

    if (c.head_dim_k != kAttnHeadDim || c.head_dim_v != kAttnHeadDim) return "attention head dim != 256";
    if (c.n_head <= 0 || c.n_head_kv <= 0) return "attention head_count / head_count_kv";
    if (c.n_head % c.n_head_kv != 0) return "attention.head_count is not a multiple of head_count_kv";

    if (c.n_expert_used <= 0 || c.n_expert_used > kMaxExpertUsed) return "n_expert_used > 16";
    if (c.n_expert <= 0 || c.n_expert > kRouterMaxExperts) return "n_expert > 1024";
    if (c.n_expert_used > c.n_expert) return "n_expert_used > n_expert";
    if (c.n_ff_exp <= 0 || c.n_ff_exp % 64 != 0) return "expert ff not a positive multiple of 64";
    if (c.n_ff_shexp <= 0 || c.n_ff_shexp % 64 != 0) return "shared expert ff not a positive multiple of 64";

    if (c.vocab_size <= 0) return "vocab";
    if (!c.ple_layers.empty() && (c.ple_head_dim <= 0 || c.ple_head_dim % 32 != 0)) return "PLE head dim";
    return {};
}

} // namespace nt::q4x

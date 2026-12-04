// `ntransformer --validate-gguf`: the forward's tensor contract run on the CPU (q4x_validate.h).
//
// The checks themselves live in q4x_contract.cpp (trunk) and q4x_mtp.cu's mtp_contract /
// mtp_head_check (MTP head). This file only loads the headers, prints the summary and writes the
// JSON; it never creates a stream, never calls cudaMalloc and never reads tensor bytes.

#include "q4x_validate.h"

#include "q4x_config.h"
#include "q4x_contract.h"
#include "q4x_model.h"
#include "q4x_mtp.h"
#include "model/loader.h"

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace nt::q4x {

namespace {

std::string human_bytes(uint64_t b) {
    char buf[64];
    if (b >= 1000000000ull) snprintf(buf, sizeof(buf), "%.3f GB", b / 1e9);
    else if (b >= 1000000ull) snprintf(buf, sizeof(buf), "%.3f MB", b / 1e6);
    else snprintf(buf, sizeof(buf), "%.3f KB", b / 1e3);
    return buf;
}

std::string int_list(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) s += (i ? ", " : "") + std::to_string(v[i]);
    return s + "]";
}

const char* kind_json(IssueKind k) { return issue_kind_name(k); }

// ------------------------------------------------------------------ JSON helpers

void jesc(std::string& o, const std::string& s) {
    o += '"';
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if ((unsigned char)c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)(unsigned char)c);
                    o += buf;
                } else {
                    o += c;
                }
        }
    }
    o += '"';
}

void jkey(std::string& o, const char* k) {
    if (!o.empty() && o.back() != '{' && o.back() != '[') o += ", ";
    jesc(o, k);
    o += ": ";
}

void jnum(std::string& o, int64_t v) { o += std::to_string(v); }
void jbool(std::string& o, bool v) { o += v ? "true" : "false"; }

void jint_array(std::string& o, const std::vector<int>& v) {
    o += "[";
    for (size_t i = 0; i < v.size(); i++) {
        if (i) o += ", ";
        o += std::to_string(v[i]);
    }
    o += "]";
}

// One JSON array for one or more issue kinds (layout and other share the "other" array).
void json_issues(std::string& o, const std::vector<Issue>& issues, std::initializer_list<IssueKind> kinds,
                 const char* key) {
    jkey(o, key);
    o += "[";
    bool first = true;
    for (const Issue& is : issues) {
        if (std::find(kinds.begin(), kinds.end(), is.kind) == kinds.end()) continue;
        if (!first) o += ", ";
        first = false;
        o += "{";
        jkey(o, "name");
        jesc(o, is.name);
        if (is.kind == IssueKind::Missing) {
            jkey(o, "expected_ne");
            jesc(o, is.expected);
        } else if (is.kind == IssueKind::Shape) {
            jkey(o, "expected_ne");
            jesc(o, is.expected);
            jkey(o, "got_ne");
            jesc(o, is.got);
        } else if (is.kind == IssueKind::Type) {
            jkey(o, "expected_types");
            jesc(o, is.expected);
            jkey(o, "got_type");
            jesc(o, is.got);
        } else {
            jkey(o, "kind");
            jesc(o, kind_json(is.kind));
        }
        if (!is.detail.empty()) {
            jkey(o, "detail");
            jesc(o, is.detail);
        }
        o += "}";
    }
    o += "]";
}

// ------------------------------------------------------------------ MTP head

struct MtpReport {
    bool given = false;
    std::string path, arch, error;
    int file_tensors = 0, contract_tensors = 0;
    bool checked = false;   // mtp_head_check ran (the head loaded and the model config is valid)
    bool ok = false;
    std::vector<Issue> issues;
};

MtpReport check_mtp(const GGUFLoader& head, const Config& cfg, const std::string& path) {
    MtpReport r;
    r.given = true;
    r.path = path;
    r.arch = head.kv_string("general.architecture", "");
    if (r.arch != "qwen4exp-mtp") {
        r.issues.push_back(Issue{IssueKind::Other, "(mtp architecture)", "qwen4exp-mtp", r.arch,
                                 "the MTP head is a qwen4exp-mtp GGUF"});
        return r;
    }
    const std::vector<MtpWant> want = mtp_contract(cfg);
    r.contract_tensors = (int)want.size();
    std::set<std::string> known;
    for (const MtpWant& w : want) known.insert(w.name);
    for (const MtpWant& w : want) {
        const GGUFTensorInfo* ti = head.tensor_info(w.name);
        if (!ti) {
            r.issues.push_back(Issue{IssueKind::Missing, w.name, ne_text(w.ne), "", "mtp"});
            continue;
        }
        if (std::find(w.types.begin(), w.types.end(), ti->ggml_type) == w.types.end())
            r.issues.push_back(Issue{IssueKind::Type, w.name, type_text(w.types), ggml_type_name(ti->ggml_type),
                                     "mtp"});
        if (ti->shape != w.ne)
            r.issues.push_back(Issue{IssueKind::Shape, w.name, ne_text(w.ne), ne_text(ti->shape), "mtp"});
    }
    const std::vector<std::string> names = head.tensor_names();
    r.file_tensors = (int)names.size();
    for (const std::string& n : names)
        if (!known.count(n)) r.issues.push_back(Issue{IssueKind::Unexpected, n, "", "", "mtp"});

    r.checked = true;
    std::string err;
    r.ok = mtp_head_check(head, cfg, 4096, &err) != 0;
    if (!r.ok) {
        r.error = err;
        bool already = false;
        for (const Issue& is : r.issues)
            if (is.detail.find(err) != std::string::npos || err.find(is.name) != std::string::npos) already = true;
        if (!already) r.issues.push_back(Issue{IssueKind::Other, "(mtp check)", "the head's contract", "", err});
    }
    return r;
}

} // namespace

int validate_gguf(const std::string& model, const std::string& mtp_head, const std::string& json_out, FILE* out) {
    GGUFLoader ld;
    if (!ld.load(model)) {
        fprintf(out, "qwen4exp: cannot read %s\n", model.c_str());
        return 2;
    }

    Config cfg;
    std::string err;
    const bool cfg_ok = load_config(ld, cfg, err);

    std::vector<Issue> issues;
    if (!cfg_ok) {
        issues.push_back(Issue{IssueKind::Other, "(config)", "", "", err});
    } else {
        // Q4X_HC_Q8 narrows a BF16 hyper-connection mixer to Q8_0 at load; mirror it so the
        // preflight matches the load this process would do (EngineOptions::from_env reads it the
        // same way: 0 off, anything else on).
        const char* hcq = std::getenv("Q4X_HC_Q8");
        const bool hc_q8 = hcq && *hcq && std::string(hcq) != "0";
        issues = check_model(cfg, ld, hc_q8);
    }

    MtpReport mtp;
    if (!mtp_head.empty()) {
        GGUFLoader hl;
        if (!hl.load(mtp_head)) {
            mtp.given = true;
            mtp.path = mtp_head;
            mtp.issues.push_back(Issue{IssueKind::Other, "(mtp file)", "", "", "cannot read " + mtp_head});
        } else if (!cfg_ok) {
            mtp.given = true;
            mtp.path = mtp_head;
            mtp.issues.push_back(Issue{IssueKind::Other, "(mtp check)", "", "",
                                       "skipped: the model's Config did not load"});
        } else {
            mtp = check_mtp(hl, cfg, mtp_head);
        }
    }

    std::vector<Issue> all = issues;
    all.insert(all.end(), mtp.issues.begin(), mtp.issues.end());

    std::map<IssueKind, int> counts;
    for (const Issue& is : all) counts[is.kind]++;
    const bool clean = all.empty();
    bool load_ok = true;
    for (const Issue& is : all)
        if (is.kind != IssueKind::Unexpected) load_ok = false;
    const char* verdict = clean ? "clean" : (load_ok ? "tolerated_extra" : "refused");
    const std::vector<std::string> file_tensors = ld.tensor_names();

    // ---- human summary ----
    fprintf(out, "== qwen4exp offline validation (CPU only: no device, no allocation) ==\n");
    fprintf(out, "model:        %s\n", model.c_str());
    fprintf(out, "architecture: %s\n", ld.kv_string("general.architecture", "(absent)").c_str());
    fprintf(out, "shards:       %d, tensors %zu, file bytes %" PRIu64 " (%s)\n", ld.split_count(),
            file_tensors.size(), (uint64_t)ld.total_size(), human_bytes(ld.total_size()).c_str());
    if (!cfg_ok) {
        fprintf(out, "\nconfig: REFUSED: %s\n", err.c_str());
    } else {
        const std::vector<TensorWant> want = model_contract(cfg, ld);
        std::vector<int> recr, full;
        for (int i = 0; i < cfg.n_layers; i++) (cfg.is_recr[i] ? recr : full).push_back(i);
        fprintf(out, "\nhparams (derived):\n");
        fprintf(out, "  hidden %d, vocab %d, ctx_train %d, rms_eps %.9g\n", cfg.hidden, cfg.vocab_size,
                cfg.n_ctx_train, cfg.norm_eps);
        fprintf(out, "  layers: block_count %d = trunk %d + nextn %d (gdn %zu, full %zu)\n", cfg.n_layer_all,
                cfg.n_layers, cfg.n_nextn, recr.size(), full.size());
        fprintf(out, "  gdn: conv_dim %d = 2*%d + %d, k_heads %d, v_heads %d, state %d, conv_kernel %d\n",
                cfg.gdn_conv_dim, cfg.gdn_key_dim, cfg.gdn_value_dim, cfg.ssm_n_group, cfg.ssm_dt_rank,
                cfg.ssm_d_state, cfg.ssm_d_conv);
        fprintf(out, "  hyper-connections: mult %d, low_rank %d, dim %lld\n", cfg.hc_mult, cfg.hc_low_rank,
                (long long)cfg.hc_mult * cfg.hidden);
        fprintf(out, "  attention: heads %d / kv %d, head_dim %d/%d, rope_dim %d, theta %.6g\n", cfg.n_head,
                cfg.n_head_kv, cfg.head_dim_k, cfg.head_dim_v, cfg.rope_dim, cfg.rope_theta);
        fprintf(out, "  indexer: heads %d, head_dim %d, top_k %d, kpool %d\n", cfg.indexer_n_head,
                cfg.indexer_head_dim, cfg.indexer_top_k, cfg.indexer_kpool);
        fprintf(out, "  moe: experts %d, used %d, ff %d, ff_shared %d, w_scale %s\n", cfg.n_expert,
                cfg.n_expert_used, cfg.n_ff_exp, cfg.n_ff_shexp,
                cfg.has_expert_weights_scale ? std::to_string(cfg.expert_weights_scale).c_str() : "(absent)");
        if (!cfg.ple_layers.empty())
            fprintf(out, "  ple: layers %s, n_heads %d, head_dim %d, conv_kernel %d, rows_needed %" PRIu64 "\n",
                    int_list(cfg.ple_layers).c_str(), cfg.ple_n_heads, cfg.ple_head_dim, cfg.ple_conv_kernel,
                    cfg.ple_rows_needed);
        fprintf(out, "\ngeometry plan: %zu contract tensors, %zu in the file (the PLE table is checked by row "
                     "range, outside the table), parser inventory:\n", want.size(), file_tensors.size());
        {
            // build_inventory is header-only as well; run it to report the layout variants and the
            // planner-facing byte classes, but never trust a partial inventory for the checks.
            Inventory inv;
            std::string ierr;
            if (build_inventory(ld, cfg, inv, ierr)) {
                fprintf(out, "  variants: experts_gate_up %s, hc_down_inject %s, gdn_qkv_gate %s, "
                             "gdn_beta_alpha %s, attn_qkv %s\n",
                        variant_name(inv.experts_gate_up), variant_name(inv.hc_down_inject),
                        variant_name(inv.gdn_qkv_gate), variant_name(inv.gdn_beta_alpha), variant_name(inv.attn_qkv));
                fprintf(out, "  bytes: total %s, dense GPU %s, routed %s (%.3f MB/expert/token)\n",
                        human_bytes(inv.total_bytes).c_str(), human_bytes(inv.dense_gpu_bytes).c_str(),
                        human_bytes(inv.routed_bytes).c_str(), inv.routed_bytes_per_token / 1e6);
            } else {
                fprintf(out, "  inventory: INCOMPLETE: %s\n", ierr.c_str());
            }
        }
    }

    if (mtp.given) {
        fprintf(out, "\nmtp head:     %s\n", mtp.path.c_str());
        fprintf(out, "  architecture: %s, tensors %d, contract %d\n", mtp.arch.c_str(), mtp.file_tensors,
                mtp.contract_tensors);
        if (!mtp.checked)
            fprintf(out, "  contract: NOT CHECKED\n");
        else
            fprintf(out, "  contract: %s%s\n", mtp.ok ? "OK" : "REFUSED",
                    mtp.ok ? "" : (": " + mtp.error).c_str());
    }

    fprintf(out, "\nresult: %s (missing %d, unexpected %d, shape_mismatch %d, type_mismatch %d, other %d)\n",
            clean ? "CLEAN: the forward's load accepts these headers"
                  : (load_ok ? "DISCREPANCIES: only tensors the forward does not read; its load still "
                               "accepts the file"
                             : "REFUSED: the forward's load would fail on the first problem above"),
            counts[IssueKind::Missing], counts[IssueKind::Unexpected], counts[IssueKind::Shape],
            counts[IssueKind::Type], counts[IssueKind::Layout] + counts[IssueKind::Other]);
    for (const Issue& is : all) fprintf(out, "  %-15s %s\n", kind_json(is.kind), issue_text(is).c_str());

    // ---- JSON ----
    if (json_out.empty()) return clean ? 0 : 1;

    std::string o = "{";
    jkey(o, "tool");
    jesc(o, "ntransformer --validate-gguf");
    jkey(o, "model");
    jesc(o, model);
    jkey(o, "architecture");
    jesc(o, ld.kv_string("general.architecture", ""));
    jkey(o, "status");
    jesc(o, clean ? "ok" : "failed");
    jkey(o, "verdict");
    jesc(o, verdict);
    jkey(o, "load_accepts_headers");
    jbool(o, load_ok);
    jkey(o, "exit_code");
    jnum(o, clean ? 0 : 1);
    jkey(o, "shards");
    jnum(o, ld.split_count());
    jkey(o, "file_bytes");
    jnum(o, (int64_t)ld.total_size());
    jkey(o, "tensors");
    o += "{";
    jkey(o, "in_file");
    jnum(o, (int64_t)file_tensors.size());
    jkey(o, "in_contract");
    jnum(o, cfg_ok ? (int64_t)model_contract(cfg, ld).size() : 0);
    o += "}";

    if (!cfg_ok) {
        jkey(o, "config_error");
        jesc(o, err);
    } else {
        jkey(o, "hparams");
        o += "{";
        jkey(o, "hidden");           jnum(o, cfg.hidden);
        jkey(o, "vocab_size");       jnum(o, cfg.vocab_size);
        jkey(o, "context_length");   jnum(o, cfg.n_ctx_train);
        jkey(o, "norm_eps");         o += std::to_string(cfg.norm_eps);
        jkey(o, "block_count");      jnum(o, cfg.n_layer_all);
        jkey(o, "n_layers");         jnum(o, cfg.n_layers);
        jkey(o, "nextn_layers");     jnum(o, cfg.n_nextn);
        jkey(o, "n_head");           jnum(o, cfg.n_head);
        jkey(o, "n_head_kv");        jnum(o, cfg.n_head_kv);
        jkey(o, "head_dim_k");       jnum(o, cfg.head_dim_k);
        jkey(o, "head_dim_v");       jnum(o, cfg.head_dim_v);
        jkey(o, "rope_dim");         jnum(o, cfg.rope_dim);
        jkey(o, "rope_theta");       o += std::to_string(cfg.rope_theta);
        jkey(o, "hc_mult");          jnum(o, cfg.hc_mult);
        jkey(o, "hc_low_rank");      jnum(o, cfg.hc_low_rank);
        jkey(o, "n_expert");         jnum(o, cfg.n_expert);
        jkey(o, "n_expert_used");    jnum(o, cfg.n_expert_used);
        jkey(o, "n_ff_exp");         jnum(o, cfg.n_ff_exp);
        jkey(o, "n_ff_shexp");       jnum(o, cfg.n_ff_shexp);
        jkey(o, "ssm_d_conv");       jnum(o, cfg.ssm_d_conv);
        jkey(o, "ssm_d_state");      jnum(o, cfg.ssm_d_state);
        jkey(o, "ssm_n_group");      jnum(o, cfg.ssm_n_group);
        jkey(o, "ssm_dt_rank");      jnum(o, cfg.ssm_dt_rank);
        jkey(o, "ssm_d_inner");      jnum(o, cfg.ssm_d_inner);
        jkey(o, "ple_layers");       jint_array(o, cfg.ple_layers);
        jkey(o, "ple_n_heads");      jnum(o, cfg.ple_n_heads);
        jkey(o, "ple_head_dim");     jnum(o, cfg.ple_head_dim);
        jkey(o, "ple_conv_kernel");  jnum(o, cfg.ple_conv_kernel);
        jkey(o, "ple_rows_needed");  jnum(o, (int64_t)cfg.ple_rows_needed);
        o += "}";

        std::vector<int> recr, full;
        for (int i = 0; i < cfg.n_layers; i++) (cfg.is_recr[i] ? recr : full).push_back(i);
        jkey(o, "geometry");
        o += "{";
        jkey(o, "gdn");
        o += "{";
        jkey(o, "conv_dim");  jnum(o, cfg.gdn_conv_dim);
        jkey(o, "key_dim");   jnum(o, cfg.gdn_key_dim);
        jkey(o, "value_dim"); jnum(o, cfg.gdn_value_dim);
        jkey(o, "k_heads");   jnum(o, cfg.ssm_n_group);
        jkey(o, "v_heads");   jnum(o, cfg.ssm_dt_rank);
        jkey(o, "head_dim");  jnum(o, cfg.ssm_d_state);
        jkey(o, "conv_kernel"); jnum(o, cfg.ssm_d_conv);
        o += "}";
        jkey(o, "hyper_connection");
        o += "{";
        jkey(o, "mult");     jnum(o, cfg.hc_mult);
        jkey(o, "low_rank"); jnum(o, cfg.hc_low_rank);
        jkey(o, "dim");      jnum(o, (int64_t)cfg.hc_mult * cfg.hidden);
        o += "}";
        jkey(o, "attention");
        o += "{";
        jkey(o, "q_width");  jnum(o, (int64_t)cfg.n_head * cfg.head_dim_k);
        jkey(o, "kv_width"); jnum(o, (int64_t)cfg.n_head_kv * cfg.head_dim_v);
        jkey(o, "nq_out");   jnum(o, 2 * (int64_t)cfg.n_head * cfg.head_dim_k);
        jkey(o, "indexer_width"); jnum(o, (int64_t)cfg.indexer_n_head * cfg.indexer_head_dim);
        jkey(o, "indexer_top_k"); jnum(o, cfg.indexer_top_k);
        jkey(o, "indexer_kpool"); jnum(o, cfg.indexer_kpool);
        o += "}";
        jkey(o, "ple");
        o += "{";
        jkey(o, "emb_dim"); jnum(o, (int64_t)cfg.ple_n_heads * cfg.ple_head_dim);
        jkey(o, "layers");  jint_array(o, cfg.ple_layers);
        o += "}";
        jkey(o, "layers");
        o += "{";
        jkey(o, "trunk");     jnum(o, cfg.n_layers);
        jkey(o, "nextn");     jnum(o, cfg.n_nextn);
        jkey(o, "recurrent"); jint_array(o, recr);
        jkey(o, "full");      jint_array(o, full);
        o += "}";
        o += "}";   // geometry
    }

    json_issues(o, all, {IssueKind::Missing}, "missing");
    json_issues(o, all, {IssueKind::Unexpected}, "unexpected");
    json_issues(o, all, {IssueKind::Shape}, "shape_mismatch");
    json_issues(o, all, {IssueKind::Type}, "type_mismatch");
    json_issues(o, all, {IssueKind::Layout, IssueKind::Other}, "other");

    jkey(o, "counts");
    o += "{";
    jkey(o, "missing");         jnum(o, counts[IssueKind::Missing]);
    jkey(o, "unexpected");      jnum(o, counts[IssueKind::Unexpected]);
    jkey(o, "shape_mismatch");  jnum(o, counts[IssueKind::Shape]);
    jkey(o, "type_mismatch");   jnum(o, counts[IssueKind::Type]);
    jkey(o, "other");           jnum(o, counts[IssueKind::Layout] + counts[IssueKind::Other]);
    o += "}";

    if (mtp.given) {
        jkey(o, "mtp");
        o += "{";
        jkey(o, "path");            jesc(o, mtp.path);
        jkey(o, "architecture");    jesc(o, mtp.arch);
        jkey(o, "tensors");         jnum(o, mtp.file_tensors);
        jkey(o, "contract_tensors"); jnum(o, mtp.contract_tensors);
        jkey(o, "checked");         jbool(o, mtp.checked);
        jkey(o, "ok");              jbool(o, mtp.ok);
        if (!mtp.error.empty()) {
            jkey(o, "error");
            jesc(o, mtp.error);
        }
        json_issues(o, mtp.issues, {IssueKind::Missing}, "missing");
        json_issues(o, mtp.issues, {IssueKind::Unexpected}, "unexpected");
        json_issues(o, mtp.issues, {IssueKind::Shape}, "shape_mismatch");
        json_issues(o, mtp.issues, {IssueKind::Type}, "type_mismatch");
        json_issues(o, mtp.issues, {IssueKind::Layout, IssueKind::Other}, "other");
        o += "}";
    } else {
        jkey(o, "mtp");
        o += "null";
    }
    o += "}";

    FILE* f = fopen(json_out.c_str(), "wb");
    if (!f) {
        fprintf(out, "qwen4exp: cannot write %s\n", json_out.c_str());
        return 2;
    }
    const bool wrote = fwrite(o.data(), 1, o.size(), f) == o.size();
    fputc('\n', f);
    fclose(f);
    if (!wrote) {
        fprintf(out, "qwen4exp: short write to %s\n", json_out.c_str());
        return 2;
    }
    fprintf(out, "\njson: %s\n", json_out.c_str());
    return clean ? 0 : 1;
}

} // namespace nt::q4x

// qwen4exp geometry: Config -> derived gated-DeltaNet dims and the relational checks (P1).
// Host only: no GPU calls, no model file.
//
// Failure modes this test must catch:
//   - the new body (Qwen4-35B-A3B: hidden 2048, 256 experts, 32 value heads) rejected because a
//     check still compares against the Qwen3.8-Flash-Next values
//   - a derivation that silently keeps the Flash-Next numbers (conv_dim 10240 instead of 8192,
//     value_dim 6144 instead of 4096, 48 value heads instead of 32)
//   - a broken relation accepted: hidden % 64 != 0, conv_dim != 2 * key_dim + value_dim,
//     ssm.state_size != 128, head_dim != 256, n_expert_used > 16, n_expert > 1024,
//     n_ff_exp % 64 != 0, ple_head_dim % 32 != 0, key/value dims inconsistent with the head counts
//   - per-layer state sizes that do not follow the value-head count
//   - GdnDims::valid() accepting geometry whose dims and head counts disagree
//
// Checks (each prints PASS/FAIL; any FAIL exits 1):
//   derive_*  : gdn_dims_from() and the state sizes for both shipped models
//   accept_*  : check_config_dims() empty for both shipped models and for a third body that
//               matches neither (hidden 4096, 64 value heads), i.e. the checks are relational
//   reject_*  : one mutated field per row, each must be refused with the expected reason
//   valid_*   : GdnDims::valid() on consistent and inconsistent dims
//
// Artifact: a JSON receipt at $TMPDIR/q4x_geom.json (path printed) with every check and the
// derived numbers, so a rerun can be diffed.

#include "model/qwen4exp/q4x_config.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using nt::q4x::check_config_dims;
using nt::q4x::Config;
using nt::q4x::GdnDims;
using nt::q4x::gdn_conv_state_floats;
using nt::q4x::gdn_dims_from;
using nt::q4x::gdn_state_floats;

namespace {

int g_failures = 0;
std::vector<std::string> g_receipt;

void expect(bool ok, const std::string& name, const std::string& detail = {}) {
    if (!ok) ++g_failures;
    printf("%s %-44s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    std::string line = "  {\"check\": \"" + name + "\", \"ok\": " + (ok ? "true" : "false");
    if (!detail.empty()) line += ", \"detail\": \"" + detail + "\"";
    g_receipt.push_back(line + "}");
}

// Qwen3.8-Flash-Next, the regression baseline (docs/QWEN4EXP_MTP.md: hparams read from the GGUF
// headers; ssm.* and hc.* as the engine carried them before P1).
Config make_flash_next() {
    Config c;
    c.n_layer_all = 48;
    c.n_nextn = 0;
    c.n_layers = 48;
    c.hidden = 2560;
    c.vocab_size = 248320;
    c.norm_eps = 1e-6f;
    c.n_head = 24;
    c.n_head_kv = 2;
    c.head_dim_k = 256;
    c.head_dim_v = 256;
    c.rope_dim = 64;
    c.ssm_d_conv = 4;
    c.ssm_d_state = 128;
    c.ssm_n_group = 16;
    c.ssm_dt_rank = 48;
    c.ssm_d_inner = 6144;
    c.gdn_key_dim = 2048;
    c.gdn_value_dim = 6144;
    c.gdn_conv_dim = 10240;
    c.hc_mult = 4;
    c.hc_low_rank = 320;
    c.n_expert = 512;
    c.n_expert_used = 10;
    c.n_ff_exp = 640;
    c.n_ff_shexp = 640;
    c.ple_layers = {0};
    c.ple_head_dim = 128;
    return c;
}

// Qwen4-35B-A3B, every geometry number from SPEC section 2. vocab_size and n_ff_shexp are not
// geometry inputs of this check (the table gives neither): the vocabulary only has to be > 0
// here and comes from the tokenizer at load; the shared expert width only has to be a multiple
// of 64 and is taken as the routed width.
Config make_qwen4() {
    Config c;
    c.n_layer_all = 41;
    c.n_nextn = 1;
    c.n_layers = 40;
    c.hidden = 2048;
    c.vocab_size = 1;
    c.norm_eps = 1e-6f;
    c.n_head = 16;
    c.n_head_kv = 2;
    c.head_dim_k = 256;
    c.head_dim_v = 256;
    c.rope_dim = 64;
    c.ssm_d_conv = 4;
    c.ssm_d_state = 128;
    c.ssm_n_group = 16;
    c.ssm_dt_rank = 32;
    c.ssm_d_inner = 4096;
    c.gdn_key_dim = 2048;
    c.gdn_value_dim = 4096;
    c.gdn_conv_dim = 8192;
    c.hc_mult = 4;
    c.hc_low_rank = 256;
    c.n_expert = 256;
    c.n_expert_used = 8;
    c.n_ff_exp = 512;
    c.n_ff_shexp = 512;
    c.ple_layers = {0};
    c.ple_head_dim = 128;
    return c;
}

void derive_one(const char* name, const Config& c, const GdnDims& want) {
    const GdnDims d = gdn_dims_from(c);
    const std::string tag = std::string("derive_") + name;
    char buf[256];
    snprintf(buf, sizeof buf, "conv %d key %d value %d k %d v %d", d.conv_dim, d.key_dim, d.value_dim,
             d.k_heads, d.v_heads);
    expect(d.conv_dim == want.conv_dim && d.key_dim == want.key_dim && d.value_dim == want.value_dim &&
               d.k_heads == want.k_heads && d.v_heads == want.v_heads,
           tag, buf);
    expect(d.valid(), tag + "_valid");
    snprintf(buf, sizeof buf, "conv_state %zu, state %zu", gdn_conv_state_floats(d), gdn_state_floats(d));
    expect(gdn_conv_state_floats(d) == (size_t)(c.ssm_d_conv - 1) * (size_t)c.gdn_conv_dim &&
               gdn_state_floats(d) == (size_t)c.ssm_dt_rank * 128 * 128,
           tag + "_state_sizes", buf);
}

// One mutation, one expected refusal reason (a substring of check_config_dims' text).
void reject_one(const char* name, Config c, const char* want) {
    const std::string bad = check_config_dims(c);
    const std::string tag = std::string("reject_") + name;
    expect(!bad.empty() && bad.find(want) != std::string::npos, tag, bad.empty() ? "accepted" : bad);
}

} // namespace

int main() {
    const Config flash = make_flash_next();
    const Config qwen4 = make_qwen4();

    // ---- derivation: both bodies, exact numbers
    GdnDims want_flash;
    want_flash.conv_dim = 10240;
    want_flash.key_dim = 2048;
    want_flash.value_dim = 6144;
    want_flash.k_heads = 16;
    want_flash.v_heads = 48;
    derive_one("flash_next", flash, want_flash);

    GdnDims want_qwen4;
    want_qwen4.conv_dim = 8192;
    want_qwen4.key_dim = 2048;
    want_qwen4.value_dim = 4096;
    want_qwen4.k_heads = 16;
    want_qwen4.v_heads = 32;
    derive_one("qwen4", qwen4, want_qwen4);

    // ---- acceptance: relations, not the previous model's values
    expect(check_config_dims(flash).empty(), "accept_flash_next", check_config_dims(flash));
    expect(check_config_dims(qwen4).empty(), "accept_qwen4", check_config_dims(qwen4));

    {   // a third body that matches neither shipped model
        Config c = qwen4;
        c.hidden = 4096;
        c.n_head = 32;
        c.n_head_kv = 8;
        c.ssm_dt_rank = 64;
        c.ssm_d_inner = 128 * 64;
        c.gdn_value_dim = 128 * 64;
        c.gdn_conv_dim = 2 * c.gdn_key_dim + c.gdn_value_dim;
        c.n_expert = 128;
        c.n_expert_used = 16;
        c.n_ff_exp = 1024;
        c.n_ff_shexp = 1024;
        expect(check_config_dims(c).empty(), "accept_third_body", check_config_dims(c));
    }

    // ---- GdnDims::valid(): dims and head counts must agree
    expect(want_qwen4.valid(), "valid_qwen4_dims");
    {
        GdnDims d = want_qwen4;
        d.conv_dim += 128;   // conv_dim no longer 2 * key + value
        expect(!d.valid(), "valid_rejects_conv_sum");
        d = want_qwen4;
        d.k_heads += 1;      // key_dim no longer k_heads * 128
        expect(!d.valid(), "valid_rejects_k_heads");
        d = want_qwen4;
        d.v_heads = 0;
        expect(!d.valid(), "valid_rejects_zero_heads");
    }

    // ---- refusals: one broken relation at a time
    reject_one("hidden_not_64", [] { Config c = make_qwen4(); c.hidden = 2048 + 32; return c; }(),
               "multiple of 64");
    reject_one("conv_dim_sum", [] { Config c = make_qwen4(); c.gdn_conv_dim += 128; return c; }(),
               "2 * key_dim + value_dim");
    reject_one("key_dim_product", [] { Config c = make_qwen4(); c.gdn_key_dim = 1920; return c; }(),
               "key_dim");
    reject_one("state_size", [] { Config c = make_qwen4(); c.ssm_d_state = 96; return c; }(),
               "ssm.state_size");
    reject_one("conv_kernel", [] { Config c = make_qwen4(); c.ssm_d_conv = 3; return c; }(),
               "ssm.conv_kernel");
    reject_one("inner_size", [] { Config c = make_qwen4(); c.ssm_d_inner = 8192; return c; }(),
               "inner_size");
    reject_one("dt_rank_not_multiple", [] { Config c = make_qwen4(); c.ssm_dt_rank = 33; return c; }(),
               "multiple of ssm.group_count");
    reject_one("head_dim", [] { Config c = make_qwen4(); c.head_dim_k = 128; return c; }(), "head dim");
    reject_one("head_count_kv", [] { Config c = make_qwen4(); c.n_head = 15; return c; }(),
               "head_count_kv");
    reject_one("expert_used_17", [] { Config c = make_qwen4(); c.n_expert_used = 17; return c; }(),
               "n_expert_used");
    reject_one("expert_2048", [] { Config c = make_qwen4(); c.n_expert = 2048; return c; }(), "n_expert");
    reject_one("expert_used_gt_expert", [] {
        Config c = make_qwen4();
        c.n_expert_used = 8;
        c.n_expert = 4;
        return c;
    }(), "n_expert_used > n_expert");
    reject_one("ff_exp_100", [] { Config c = make_qwen4(); c.n_ff_exp = 100; return c; }(),
               "multiple of 64");
    reject_one("ff_shexp_100", [] { Config c = make_qwen4(); c.n_ff_shexp = 100; return c; }(),
               "multiple of 64");
    reject_one("ple_head_dim", [] { Config c = make_qwen4(); c.ple_head_dim = 40; return c; }(),
               "PLE head dim");
    reject_one("hc_mult_one", [] { Config c = make_qwen4(); c.hc_mult = 1; return c; }(),
               "hyper-connection count");
    reject_one("hc_low_rank_zero", [] { Config c = make_qwen4(); c.hc_low_rank = 0; return c; }(),
               "low_rank");
    reject_one("no_layers", [] { Config c = make_qwen4(); c.n_layers = 0; return c; }(), "n_layers");

    // ---- artifact
    const char* tmp = std::getenv("TMPDIR");
    const std::string dir = tmp && *tmp ? tmp : "/tmp";
    const std::string path = dir + "/q4x_geom.json";
    if (FILE* f = fopen(path.c_str(), "w")) {
        fprintf(f, "{\n \"format\": \"q4x-geom-v1\",\n \"checks\": [\n");
        for (size_t i = 0; i < g_receipt.size(); ++i)
            fprintf(f, "%s%s\n", g_receipt[i].c_str(), i + 1 < g_receipt.size() ? "," : "");
        fprintf(f, " ],\n \"failures\": %d\n}\n", g_failures);
        fclose(f);
        printf("receipt: %s\n", path.c_str());
    } else {
        printf("FAIL receipt %s: cannot write\n", path.c_str());
        ++g_failures;
    }

    if (g_failures) {
        printf("FAIL q4x_geom: %d check(s) failed of %zu\n", g_failures, g_receipt.size());
        return 1;
    }
    printf("PASS q4x_geom: %zu checks\n", g_receipt.size());
    return 0;
}

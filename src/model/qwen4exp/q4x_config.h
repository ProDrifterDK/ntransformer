#pragma once

// qwen4exp hyperparameters read from the GGUF metadata (DESIGN 1.1). Owner: T0.2.
// Reference: llama.cpp src/models/qwen4exp.cpp load_arch_hparams (pinned e6d624b9a).
// Required keys are not defaulted: a missing or inconsistent key fails load_config.

#include "../loader.h"
#include "q4x_geom.h"
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace nt::q4x {

struct Config {
    // trunk
    int n_layer_all = 0;        // block_count (includes MTP blocks, if any)
    int n_nextn     = 0;        // nextn_predict_layers (absent -> 0)
    int n_layers    = 0;        // n_layer_all - n_nextn
    int hidden      = 0;        // embedding_length
    int n_ctx_train = 0;        // context_length
    int vocab_size  = 0;        // tokenizer.ggml.tokens length
    float norm_eps  = 0.0f;     // attention.layer_norm_rms_epsilon

    // full attention
    int n_head      = 0;        // attention.head_count
    int n_head_kv   = 0;        // attention.head_count_kv
    int head_dim_k  = 0;        // attention.key_length
    int head_dim_v  = 0;        // attention.value_length
    int full_attn_interval = 0; // full_attention_interval
    std::vector<uint8_t> is_recr;   // per layer (n_layer_all): 1 = gated DeltaNet, 0 = full attention (QSA)

    // rope
    int rope_dim = 0;               // rope.dimension_count
    int rope_sections[4] = {0, 0, 0, 0};
    float rope_theta = 0.0f;        // rope.freq_base

    // gated DeltaNet (ssm.*)
    int ssm_d_conv  = 0;        // ssm.conv_kernel
    int ssm_d_state = 0;        // ssm.state_size (head dim of k and v)
    int ssm_n_group = 0;        // ssm.group_count (k heads)
    int ssm_dt_rank = 0;        // ssm.time_step_rank (v heads)
    int ssm_d_inner = 0;        // ssm.inner_size
    int gdn_key_dim   = 0;      // d_state * n_group
    int gdn_value_dim = 0;      // d_state * dt_rank
    int gdn_conv_dim  = 0;      // 2 * key_dim + value_dim

    // hyper-connections
    int hc_mult     = 0;        // hyper_connection.count
    int hc_low_rank = 0;        // hyper_connection.low_rank

    // QSA indexer
    int indexer_n_head   = 0;   // attention.indexer.head_count
    int indexer_head_dim = 0;   // attention.indexer.key_length
    int indexer_top_k    = 0;   // attention.indexer.top_k
    std::vector<int> compress_ratios;   // attention.compress_ratios, per layer (n_layer_all)
    int indexer_kpool    = 0;   // the single non-zero compress ratio

    // PLE (n-gram hash embeddings)
    std::vector<int> ple_layers;            // ple.layers
    int ple_ngram_size      = 0;            // ple.ngram_size
    int ple_heads_per_ngram = 0;            // ple.heads_per_ngram
    int ple_conv_kernel     = 0;            // ple.conv_kernel
    int ple_eos_token_id    = -1;           // ple.eos_token_id
    int ple_image_token_id  = 0;            // ple.image_token_id (optional; 0 when absent, then
                                            // llama.cpp embeds image batches with ple_eos_token_id)
    int ple_head_dim        = 0;            // embedding_length_per_layer_input
    int ple_n_heads         = 0;            // (ngram_size - 1) * heads_per_ngram
    std::vector<uint64_t> ple_layer_multipliers;  // ple.layer_multipliers (u64, bit exact)
    std::vector<uint64_t> ple_head_offsets;       // ple.head_offsets
    std::vector<uint64_t> ple_head_vocab_sizes;   // ple.head_vocab_sizes
    uint64_t ple_rows_needed = 0;           // max(offset + vocab) over heads

    // MoE
    int n_expert      = 0;      // expert_count
    int n_expert_used = 0;      // expert_used_count
    int n_ff_exp      = 0;      // expert_feed_forward_length
    int n_ff_shexp    = 0;      // expert_shared_feed_forward_length
    bool  has_expert_weights_scale = false;   // expert_weights_scale present
    float expert_weights_scale     = 0.0f;    // applied only when present and not 0 or 1

    // tokenizer
    int bos_id = -1;
    int eos_id = -1;
    int pad_id = -1;
    std::string tokenizer_pre;

    bool is_ple(int il) const;
};

// Gated-DeltaNet geometry of this Config (the ssm.* keys, already cross-checked by
// load_config). Every kernel launch and every GDN buffer takes its sizes from here.
inline GdnDims gdn_dims_from(const Config& c) {
    return GdnDims{c.gdn_conv_dim, c.gdn_key_dim, c.gdn_value_dim, c.ssm_n_group, c.ssm_dt_rank};
}

// Relational invariants the kernels rely on: hidden % 64, gdn_conv_dim == 2 * key_dim +
// value_dim, head_dim == 256, n_expert_used <= 16, n_expert <= 1024, n_ff_exp % 64,
// ple_head_dim % 32. Returns an empty string when the geometry is usable, otherwise the
// first violated relation as human text (no "qwen4exp" prefix). Called by the forward's
// check_dims before any allocation and exercised by tests/test_q4x_geom.cpp.
std::string check_config_dims(const Config& cfg);

// Fills cfg from the GGUF metadata. Returns false with err set when a required key is
// missing or the values break an invariant that llama.cpp's loader also enforces.
bool load_config(const GGUFLoader& loader, Config& cfg, std::string& err);

// Prints every hyperparameter with the GGUF key it came from (or "absent").
void print_config(const GGUFLoader& loader, const Config& cfg, FILE* out);

} // namespace nt::q4x

// qwen4exp PLE n-gram hash (host, exact u64 arithmetic). Owner: T1.2.
// Mirrors llama.cpp llm_graph_input_qwen4exp_ple::set_input (qwen4exp.cpp:1327-1352).

#include "q4x_ple.h"

#include "q4x_config.h"

#include <algorithm>
#include <cstdint>
#include <string>

namespace nt::q4x {

bool ple_hash_params_valid(const PleHashParams& p, std::string& err) {
    if (p.ngram < 2 || p.ngram > kPleMaxNgram) {
        err = "PLE n-gram size " + std::to_string(p.ngram) + " is out of range";
        return false;
    }
    if (p.heads_per_ngram <= 0 || p.n_heads() > kPleMaxHeads) {
        err = "PLE head count " + std::to_string(p.n_heads()) + " is out of range";
        return false;
    }
    for (int h = 0; h < p.n_heads(); ++h) {
        const uint64_t v = p.vocab[h], o = p.offset[h];
        if (v == 0 || v > INT32_MAX || o > INT32_MAX || o + v > INT32_MAX) {
            err = "PLE head " + std::to_string(h) + " range does not fit the int32 row index";
            return false;
        }
    }
    return true;
}

bool ple_hash_params_from_config(const Config& cfg, PleHashParams& p, std::string& err) {
    p = PleHashParams{};
    p.ngram = cfg.ple_ngram_size;
    p.heads_per_ngram = cfg.ple_heads_per_ngram;
    p.eos = cfg.ple_eos_token_id;
    if (p.ngram < 2 || p.ngram > kPleMaxNgram || (int)cfg.ple_layer_multipliers.size() != p.ngram) {
        err = "PLE layer_multipliers do not match the n-gram size";
        return false;
    }
    const int nh = p.n_heads();
    if (nh <= 0 || nh > kPleMaxHeads || (int)cfg.ple_head_vocab_sizes.size() != nh ||
        (int)cfg.ple_head_offsets.size() != nh) {
        err = "PLE head arrays do not match (ngram_size - 1) * heads_per_ngram";
        return false;
    }
    std::copy(cfg.ple_layer_multipliers.begin(), cfg.ple_layer_multipliers.end(), p.multipliers);
    std::copy(cfg.ple_head_vocab_sizes.begin(), cfg.ple_head_vocab_sizes.end(), p.vocab);
    std::copy(cfg.ple_head_offsets.begin(), cfg.ple_head_offsets.end(), p.offset);
    return ple_hash_params_valid(p, err);
}

void ple_hash_token(const PleHashParams& p, int32_t tok, const int32_t* prev, int32_t* rows) {
    const int n_gram = p.ngram, n_prev = p.n_prev(), per_gram = p.heads_per_ngram;
    // ctx[0] is the token; ctx[s] is s positions back, EOS once the window is cut.
    int64_t ctx[kPleMaxNgram];
    ctx[0] = tok;
    bool cut = false;
    for (int s = 1; s < n_gram; ++s) {
        const int64_t t = cut ? -1 : (int64_t)prev[n_prev - s];
        cut = cut || t < 0 || t == p.eos;
        ctx[s] = cut ? p.eos : t;
    }
    for (int n = 2; n <= n_gram; ++n) {
        // u64 wrapping multiply and xor, exactly as the reference
        uint64_t mixed = (uint64_t)ctx[0] * p.multipliers[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * p.multipliers[j];
        const int base = (n - 2) * per_gram;
        for (int g = 0; g < per_gram; ++g) {
            const int h = base + g;
            rows[h] = (int32_t)(mixed % p.vocab[h] + p.offset[h]);
        }
    }
}

void ple_hash_rows(const PleHashParams& p, const int32_t* prev, const int32_t* tokens,
                   int n_tokens, int32_t* rows) {
    const int n_prev = p.n_prev(), nh = p.n_heads();
    // window[0..n_prev) = predecessors oldest first, then the tokens
    int32_t window[kPleMaxNgram];
    for (int i = 0; i < n_prev; ++i) window[i] = prev[i];
    for (int t = 0; t < n_tokens; ++t) {
        ple_hash_token(p, tokens[t], window, rows + (size_t)t * nh);
        for (int i = 0; i + 1 < n_prev; ++i) window[i] = window[i + 1];
        if (n_prev > 0) window[n_prev - 1] = tokens[t];
    }
}

PleHasher::PleHasher(const PleHashParams& p) : p_(p) { reset(); }

void PleHasher::reset() { tail_.assign((size_t)std::max(p_.n_prev(), 0), -1); }

void PleHasher::hash(const int32_t* tokens, int n_tokens, int32_t* rows) {
    if (n_tokens <= 0) return;
    ple_hash_rows(p_, tail_.data(), tokens, n_tokens, rows);
    const int n_prev = p_.n_prev();
    // new tail = last n_prev of (tail ++ tokens)
    std::vector<int32_t> all(tail_);
    all.insert(all.end(), tokens, tokens + n_tokens);
    std::copy(all.end() - n_prev, all.end(), tail_.begin());
}

} // namespace nt::q4x

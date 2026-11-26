#pragma once

#include "../model/loader.h"
#include <string>
#include <vector>
#include <unordered_map>

namespace nt {

// ============================================================
// BPE Tokenizer (loaded from GGUF vocabulary)
// Implements SentencePiece-style BPE as used by Llama models
// ============================================================

class Tokenizer {
public:
    Tokenizer() = default;

    // Initialize from GGUF vocab
    void init(const GGUFVocab& vocab, int bos_id, int eos_id);

    // Encode text to token IDs
    std::vector<int> encode(const std::string& text, bool add_bos = true) const;

    // Encode with special-token parsing (llama.cpp parse_special): control and user-defined token
    // strings in the text become their ids, the text between them is BPE-encoded. No BOS.
    std::vector<int> encode_special(const std::string& text) const;

    // Decode token IDs to text
    std::string decode(const std::vector<int>& tokens) const;
    std::string decode_token(int token_id) const;
    // llama.cpp token_to_piece(special = false): like decode_token, but user-defined tokens (type 4,
    // e.g. Qwen's <think> and <tool_call>) give their text; control tokens give "".
    std::string decode_piece(int token_id) const;

    int bos_id() const { return bos_id_; }
    int eos_id() const { return eos_id_; }
    int vocab_size() const { return (int)tokens_.size(); }
    bool has_merges() const { return !merge_rank_.empty(); }

private:
    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::vector<int> token_types_;

    // Token to ID lookup
    std::unordered_map<std::string, int> token_to_id_;

    int bos_id_ = 1;
    int eos_id_ = 2;
    bool use_gpt2_encoding_ = false;  // true for Llama 3 (GPT-2 BPE), false for Llama 1/2 (SentencePiece)

    // GPT-2 style merges (DeepSeek and friends): "left right" -> rank
    std::unordered_map<std::string, int> merge_rank_;
    std::string pre_;
    mutable std::vector<int> specials_;   // control / user-defined ids, longest string first (encode_special)

    // BPE merge step
    struct BPEMerge {
        int left;
        int right;
        float score;
        int result;
    };

    // Internal BPE encode
    void bpe_encode(const std::string& text, std::vector<int>& output) const;
    // GPT-2 BPE with an explicit merges list and pre-tokenization
    void gpt2_merges_encode(const std::string& text, std::vector<int>& output) const;

    // Byte-level fallback
    int byte_token(uint8_t byte) const;
};

} // namespace nt

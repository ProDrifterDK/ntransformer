#include "tokenizer.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <sstream>
#include <limits>

namespace nt {

// ============================================================
// GPT-2 byte encoder: maps raw bytes to Unicode characters
// used by Llama 3's tiktoken-based BPE tokenizer
// ============================================================

static void build_byte_tables(
    std::string byte_to_unicode[256],
    std::unordered_map<std::string, uint8_t>& unicode_to_byte
) {
    // The GPT-2 bytes_to_unicode mapping:
    // Printable ASCII (33-126), Latin-1 Supplement (161-172, 174-255) -> identity
    // Everything else (0-32, 127-160, 173) -> 256+n
    int n = 0;
    for (int b = 0; b < 256; b++) {
        bool identity = (b >= 33 && b <= 126) ||
                        (b >= 161 && b <= 172) ||
                        (b >= 174 && b <= 255);
        uint32_t cp;
        if (identity) {
            cp = (uint32_t)b;
        } else {
            cp = 256 + n;
            n++;
        }

        // Encode code point to UTF-8
        char utf8[5] = {};
        if (cp < 0x80) {
            utf8[0] = (char)cp;
        } else if (cp < 0x800) {
            utf8[0] = (char)(0xC0 | (cp >> 6));
            utf8[1] = (char)(0x80 | (cp & 0x3F));
        } else {
            utf8[0] = (char)(0xE0 | (cp >> 12));
            utf8[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
            utf8[2] = (char)(0x80 | (cp & 0x3F));
        }

        byte_to_unicode[b] = std::string(utf8);
        unicode_to_byte[byte_to_unicode[b]] = (uint8_t)b;
    }
}

// Global tables (initialized once)
static std::string g_byte_to_unicode[256];
static std::unordered_map<std::string, uint8_t> g_unicode_to_byte;
static bool g_tables_initialized = false;

static void ensure_tables() {
    if (!g_tables_initialized) {
        build_byte_tables(g_byte_to_unicode, g_unicode_to_byte);
        g_tables_initialized = true;
    }
}

void Tokenizer::init(const GGUFVocab& vocab, int bos_id, int eos_id) {
    tokens_ = vocab.tokens;
    scores_ = vocab.scores;
    token_types_ = vocab.token_types;
    bos_id_ = bos_id;
    eos_id_ = eos_id;
    pre_ = vocab.pre;

    // Build token -> ID map
    for (int i = 0; i < (int)tokens_.size(); i++) {
        token_to_id_[tokens_[i]] = i;
    }

    // Parse merges ("left right" -> rank)
    merge_rank_.clear();
    for (int i = 0; i < (int)vocab.merges.size(); i++) {
        merge_rank_[vocab.merges[i]] = i;
    }

    // Detect tokenizer type: Llama 3 uses GPT-2 byte encoding (has Ġ for space)
    // Llama 1/2 uses SentencePiece (has ▁ for space)
    ensure_tables();
    // Check if vocab contains the GPT-2 encoding of space (Ġ = U+0120)
    std::string space_encoded = g_byte_to_unicode[0x20]; // Should be Ġ
    use_gpt2_encoding_ = (token_to_id_.find(space_encoded) != token_to_id_.end());

    fprintf(stderr, "Tokenizer: %d tokens, %zu merges, BOS=%d, EOS=%d, pre=%s, encoding=%s\n",
        (int)tokens_.size(), vocab.merges.size(), bos_id_, eos_id_,
        pre_.empty() ? "(none)" : pre_.c_str(),
        merge_rank_.empty() ? (use_gpt2_encoding_ ? "GPT2-BPE(no merges)" : "SentencePiece") : "GPT2-BPE(merges)");
}

std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<int> tokens;

    if (add_bos) {
        tokens.push_back(bos_id_);
    }

    if (text.empty()) return tokens;

    if (has_merges()) {
        gpt2_merges_encode(text, tokens);
    } else {
        bpe_encode(text, tokens);
    }
    return tokens;
}

void Tokenizer::bpe_encode(const std::string& text, std::vector<int>& output) const {
    // Convert input text to tokenizer's encoding
    std::string encoded;
    if (use_gpt2_encoding_) {
        // GPT-2 byte encoding: each raw byte maps to a Unicode character
        encoded.reserve(text.size() * 2);
        for (size_t i = 0; i < text.size(); i++) {
            encoded += g_byte_to_unicode[(uint8_t)text[i]];
        }
    } else {
        // SentencePiece: replace spaces with ▁
        encoded.reserve(text.size() + 16);
        for (size_t i = 0; i < text.size(); i++) {
            if (text[i] == ' ') {
                encoded += "\xe2\x96\x81";  // ▁ in UTF-8
            } else {
                encoded += text[i];
            }
        }
    }

    // Initialize symbols from individual characters/bytes
    struct Symbol {
        int token_id;
        std::string text;
        int prev;
        int next;
    };

    std::vector<Symbol> symbols;

    size_t pos = 0;
    while (pos < encoded.size()) {
        // Try to find the longest matching token starting at pos
        bool found = false;
        size_t max_len = std::min(encoded.size() - pos, (size_t)64);
        for (size_t len = max_len; len >= 1; len--) {
            std::string sub = encoded.substr(pos, len);
            auto it = token_to_id_.find(sub);
            if (it != token_to_id_.end()) {
                Symbol sym;
                sym.token_id = it->second;
                sym.text = sub;
                sym.prev = symbols.empty() ? -1 : (int)symbols.size() - 1;
                sym.next = -1;
                if (!symbols.empty()) {
                    symbols.back().next = symbols.size();
                }
                symbols.push_back(sym);
                pos += len;
                found = true;
                break;
            }
        }

        if (!found) {
            // Byte-level fallback
            int bt = byte_token((uint8_t)encoded[pos]);
            Symbol sym;
            sym.token_id = bt;
            sym.text = encoded.substr(pos, 1);
            sym.prev = symbols.empty() ? -1 : (int)symbols.size() - 1;
            sym.next = -1;
            if (!symbols.empty()) {
                symbols.back().next = symbols.size();
            }
            symbols.push_back(sym);
            pos++;
        }
    }

    // BPE merge loop
    while (true) {
        float best_score = -std::numeric_limits<float>::infinity();
        int best_idx = -1;

        for (int i = 0; i < (int)symbols.size(); i++) {
            if (symbols[i].next < 0) continue;
            if (symbols[i].token_id < 0) continue;

            int j = symbols[i].next;
            std::string merged = symbols[i].text + symbols[j].text;
            auto it = token_to_id_.find(merged);
            if (it != token_to_id_.end()) {
                int merged_id = it->second;
                float score = (merged_id < (int)scores_.size()) ? scores_[merged_id] : 0.0f;
                if (score > best_score) {
                    best_score = score;
                    best_idx = i;
                }
            }
        }

        if (best_idx < 0) break;

        int i = best_idx;
        int j = symbols[i].next;
        std::string merged = symbols[i].text + symbols[j].text;
        auto it = token_to_id_.find(merged);

        symbols[i].token_id = it->second;
        symbols[i].text = merged;
        symbols[i].next = symbols[j].next;
        if (symbols[j].next >= 0) {
            symbols[symbols[j].next].prev = i;
        }

        symbols[j].token_id = -1;
    }

    // Collect remaining tokens
    for (const auto& sym : symbols) {
        if (sym.token_id >= 0) {
            output.push_back(sym.token_id);
        }
    }
}

std::string Tokenizer::decode(const std::vector<int>& tokens) const {
    std::string result;
    for (int id : tokens) {
        result += decode_token(id);
    }
    return result;
}

std::string Tokenizer::decode_piece(int token_id) const {
    if (token_id >= 0 && token_id < (int)token_types_.size() && token_types_[token_id] == 4) return tokens_[token_id];
    return decode_token(token_id);
}

std::string Tokenizer::decode_token(int token_id) const {
    if (token_id < 0 || token_id >= (int)tokens_.size()) {
        return "";
    }

    // Check if it's a special/control token
    if (!token_types_.empty() && token_id < (int)token_types_.size()) {
        int type = token_types_[token_id];
        if (type == 3 || type == 4) {  // control or unused
            return "";
        }
    }

    std::string token = tokens_[token_id];

    if (use_gpt2_encoding_) {
        // GPT-2 byte decoding: convert each Unicode character back to a raw byte
        std::string result;
        size_t pos = 0;
        while (pos < token.size()) {
            // Determine the length of the current UTF-8 character
            uint8_t c = (uint8_t)token[pos];
            int char_len;
            if (c < 0x80) char_len = 1;
            else if ((c & 0xE0) == 0xC0) char_len = 2;
            else if ((c & 0xF0) == 0xE0) char_len = 3;
            else if ((c & 0xF8) == 0xF0) char_len = 4;
            else { pos++; continue; }  // invalid UTF-8

            if (pos + char_len > token.size()) break;

            std::string ch = token.substr(pos, char_len);
            auto it = g_unicode_to_byte.find(ch);
            if (it != g_unicode_to_byte.end()) {
                result += (char)it->second;
            } else {
                // Pass through unchanged
                result += ch;
            }
            pos += char_len;
        }
        return result;
    } else {
        // SentencePiece: check for byte tokens and replace ▁ with space
        if (token.size() == 6 && token[0] == '<' && token[1] == '0' && token[2] == 'x' && token[5] == '>') {
            char hex[3] = {token[3], token[4], 0};
            char byte = (char)strtol(hex, nullptr, 16);
            return std::string(1, byte);
        }

        std::string result;
        size_t pos = 0;
        while (pos < token.size()) {
            if (pos + 2 < token.size() &&
                (uint8_t)token[pos] == 0xE2 &&
                (uint8_t)token[pos+1] == 0x96 &&
                (uint8_t)token[pos+2] == 0x81) {
                result += ' ';
                pos += 3;
            } else {
                result += token[pos];
                pos++;
            }
        }
        return result;
    }
}

int Tokenizer::byte_token(uint8_t byte) const {
    if (use_gpt2_encoding_) {
        // In GPT-2 encoding, individual bytes map to their Unicode chars
        auto it = token_to_id_.find(g_byte_to_unicode[byte]);
        if (it != token_to_id_.end()) {
            return it->second;
        }
    }

    // SentencePiece byte fallback: <0xXX> format
    char name[8];
    snprintf(name, sizeof(name), "<0x%02X>", byte);
    auto it = token_to_id_.find(name);
    if (it != token_to_id_.end()) {
        return it->second;
    }
    return 0;
}

// ============================================================
// GPT-2 BPE with explicit merges (DeepSeek V4.1 "joyai-llm" pre)
// ============================================================

namespace {

struct CpInfo {
    uint32_t cp;
    int len;  // bytes
};

static CpInfo decode_cp(const std::string& s, size_t pos) {
    CpInfo r{0, 1};
    uint8_t c = (uint8_t)s[pos];
    if (c < 0x80) { r.cp = c; r.len = 1; return r; }
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        r.cp = ((c & 0x1F) << 6) | ((uint8_t)s[pos + 1] & 0x3F); r.len = 2; return r;
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        r.cp = ((c & 0x0F) << 12) | (((uint8_t)s[pos + 1] & 0x3F) << 6) | ((uint8_t)s[pos + 2] & 0x3F);
        r.len = 3; return r;
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        r.cp = ((c & 0x07) << 18) | (((uint8_t)s[pos + 1] & 0x3F) << 12) |
               (((uint8_t)s[pos + 2] & 0x3F) << 6) | ((uint8_t)s[pos + 3] & 0x3F);
        r.len = 4; return r;
    }
    r.cp = c; r.len = 1;
    return r;
}

enum : int { C_LETTER = 0, C_MARK, C_NUMBER, C_PUNCT, C_SYMBOL, C_NL, C_SPACE, C_OTHER };

static int classify_cp(uint32_t cp) {
    if (cp < 0x80) {
        if (cp == '\n' || cp == '\r') return C_NL;
        if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') return C_SPACE;
        if (cp >= '0' && cp <= '9') return C_NUMBER;
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return C_LETTER;
        if (cp >= '!' && cp <= '~') return C_PUNCT;  // ascii punct+symbols (close enough)
        return C_OTHER;
    }
    // CJK ideographs and kana
    if ((cp >= 0x4E00 && cp <= 0x9FA5) || (cp >= 0x3040 && cp <= 0x30FF)) return C_LETTER;
    if (cp >= 0x0300 && cp <= 0x036F) return C_MARK;
    if ((cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x00A1 && cp <= 0x00BF) ||
        (cp >= 0x3000 && cp <= 0x303F) || cp == 0x2018 || cp == 0x2019 || cp == 0x201C || cp == 0x201D) return C_PUNCT;
    if (cp >= 0x20A0 && cp <= 0x27BF) return C_SYMBOL;
    return C_LETTER;
}

// Pre-tokenizer matching llama.cpp's joyai-llm / deepseek3-llm expression list
static std::vector<std::string> pre_tokenize(const std::string& text) {
    std::vector<std::string> pieces;
    const size_t n = text.size();
    size_t pos = 0;

    auto cp_at = [&](size_t p, int* len) -> uint32_t {
        CpInfo c = decode_cp(text, p);
        *len = c.len;
        return c.cp;
    };

    while (pos < n) {
        int len = 1;
        uint32_t cp = cp_at(pos, &len);
        int cls = classify_cp(cp);

        // rule 1: numbers, up to 3 per token
        if (cls == C_NUMBER) {
            size_t end = pos;
            int count = 0;
            while (end < n && count < 3) {
                int l2;
                uint32_t c2 = cp_at(end, &l2);
                if (classify_cp(c2) != C_NUMBER) break;
                end += l2;
                count++;
            }
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        // rule 2: CJK/kana runs
        if (cp >= 0x4E00 && cp <= 0x9FA5) {
            size_t end = pos;
            while (end < n) {
                int l2;
                uint32_t c2 = cp_at(end, &l2);
                if (!(c2 >= 0x4E00 && c2 <= 0x9FA5)) break;
                end += l2;
            }
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }
        if (cp >= 0x3040 && cp <= 0x30FF) {
            size_t end = pos;
            while (end < n) {
                int l2;
                uint32_t c2 = cp_at(end, &l2);
                if (!((c2 >= 0x3040 && c2 <= 0x30FF) || (c2 >= 0x4E00 && c2 <= 0x9FA5) ||
                      (c2 >= 0x3000 && c2 <= 0x303F))) break;
                end += l2;
            }
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        // rule 3a: ascii punct + letters
        if (cls == C_PUNCT && cp < 0x80) {
            size_t end = pos + len;
            size_t letters = end;
            while (letters < n) {
                int l2;
                uint32_t c2 = cp_at(letters, &l2);
                if (!((c2 >= 'a' && c2 <= 'z') || (c2 >= 'A' && c2 <= 'Z'))) break;
                letters += l2;
            }
            if (letters > end) {
                pieces.push_back(text.substr(pos, letters - pos));
                pos = letters;
                continue;
            }
        }

        // rule 3b: optional non-[NL,L,P,S] prefix + letter run (prefix: space, tab, other)
        {
            size_t start = pos;
            if ((cls == C_SPACE || cls == C_OTHER || cls == C_MARK) && pos + len < n) {
                int l2;
                uint32_t c2 = cp_at(pos + len, &l2);
                if (classify_cp(c2) == C_LETTER) {
                    start = pos + len;
                }
            }
            if (start < n) {
                int l2;
                uint32_t c0 = cp_at(start, &l2);
                if (classify_cp(c0) == C_LETTER) {
                    size_t letters = start;
                    while (letters < n) {
                        int l3;
                        uint32_t c2 = cp_at(letters, &l3);
                        int cc = classify_cp(c2);
                        if (cc != C_LETTER && cc != C_MARK) break;
                        letters += l3;
                    }
                    pieces.push_back(text.substr(pos, letters - pos));
                    pos = letters;
                    continue;
                }
            }
        }

        // rule 3c: optional space + punct/symbol run + optional newline run
        if (cls == C_PUNCT || cls == C_SYMBOL) {
            size_t end = pos;
            while (end < n) {
                int l2;
                uint32_t c2 = cp_at(end, &l2);
                int cc = classify_cp(c2);
                if (cc != C_PUNCT && cc != C_SYMBOL) break;
                end += l2;
            }
            size_t nl = end;
            while (nl < n) {
                int l2;
                uint32_t c2 = cp_at(nl, &l2);
                if (classify_cp(c2) != C_NL) break;
                nl += l2;
            }
            end = nl;
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }
        if (cls == C_SPACE) {
            // space followed by punct/symbol run
            int l2;
            size_t nextp = pos + len;
            if (nextp < n) {
                uint32_t c2 = cp_at(nextp, &l2);
                int cc = classify_cp(c2);
                if (cc == C_PUNCT || cc == C_SYMBOL) {
                    size_t end = nextp;
                    while (end < n) {
                        int l3;
                        uint32_t c3 = cp_at(end, &l3);
                        int c4 = classify_cp(c3);
                        if (c4 != C_PUNCT && c4 != C_SYMBOL) break;
                        end += l3;
                    }
                    size_t nl = end;
                    while (nl < n) {
                        int l3;
                        uint32_t c3 = cp_at(nl, &l3);
                        if (classify_cp(c3) != C_NL) break;
                        nl += l3;
                    }
                    pieces.push_back(text.substr(pos, nl - pos));
                    pos = nl;
                    continue;
                }
            }
            // plain whitespace run (with the newline-run rule)
            size_t m = pos;
            size_t first_nl_end = std::string::npos;
            while (m < n) {
                int l3;
                uint32_t c3 = cp_at(m, &l3);
                int cc = classify_cp(c3);
                if (cc != C_NL && cc != C_SPACE) break;
                m += l3;
                if (cc == C_NL) {
                    size_t e = m;
                    while (e < n) {
                        int l4;
                        uint32_t c4 = cp_at(e, &l4);
                        if (classify_cp(c4) != C_NL) break;
                        e += l4;
                    }
                    first_nl_end = e;
                    break;
                }
            }
            size_t end = (first_nl_end != std::string::npos && first_nl_end < n) ? first_nl_end : m;
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }
        if (cls == C_NL) {
            size_t end = pos;
            while (end < n) {
                int l3;
                uint32_t c3 = cp_at(end, &l3);
                if (classify_cp(c3) != C_NL) break;
                end += l3;
            }
            pieces.push_back(text.substr(pos, end - pos));
            pos = end;
            continue;
        }

        // fallback: single codepoint
        pieces.push_back(text.substr(pos, len));
        pos += len;
    }
    return pieces;
}

// ---- qwen35 (Qwen3.5 / Qwen3.8) pre-tokenizer (srv) ----
// llama.cpp e6d624b9a LLAMA_VOCAB_PRE_TYPE_QWEN35, one expression:
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// run as the alternation it is (first alternative that matches at a position, each greedy). The
// Unicode classes are range tables covering Latin, Greek, Cyrillic, Armenian, Hebrew, Arabic, Indic,
// Thai, Georgian, Hangul, kana, CJK and the common digit and mark blocks; code points outside them
// count as neither letter, mark nor digit (punctuation / symbol), which is right for emoji and symbols.
enum : int { Q_L = 1, Q_M = 2, Q_N = 4, Q_WS = 8 };

static int qwen35_class(uint32_t c) {
    if (c < 0x80) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return Q_L;
        if (c >= '0' && c <= '9') return Q_N;
        if (c == ' ' || (c >= 0x09 && c <= 0x0D)) return Q_WS;
        return 0;
    }
    if (c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
        c == 0x202F || c == 0x205F || c == 0x3000)
        return Q_WS;
    struct R { uint32_t lo, hi; int cls; };
    static const R tab[] = {
        {0x00AA, 0x00AA, Q_L}, {0x00B2, 0x00B3, Q_N}, {0x00B5, 0x00B5, Q_L}, {0x00B9, 0x00B9, Q_N},
        {0x00BA, 0x00BA, Q_L}, {0x00BC, 0x00BE, Q_N}, {0x00C0, 0x00D6, Q_L}, {0x00D8, 0x00F6, Q_L},
        {0x00F8, 0x02C1, Q_L}, {0x02C6, 0x02D1, Q_L}, {0x02E0, 0x02E4, Q_L}, {0x02EC, 0x02EC, Q_L},
        {0x02EE, 0x02EE, Q_L}, {0x0300, 0x036F, Q_M}, {0x0370, 0x0374, Q_L}, {0x0376, 0x037D, Q_L},
        {0x037F, 0x037F, Q_L}, {0x0386, 0x0386, Q_L}, {0x0388, 0x03F5, Q_L}, {0x03F7, 0x0481, Q_L},
        {0x0483, 0x0489, Q_M}, {0x048A, 0x052F, Q_L}, {0x0531, 0x0556, Q_L}, {0x0559, 0x0559, Q_L},
        {0x0560, 0x0588, Q_L}, {0x0591, 0x05BD, Q_M}, {0x05BF, 0x05C7, Q_M}, {0x05D0, 0x05F2, Q_L},
        {0x0610, 0x061A, Q_M}, {0x0620, 0x064A, Q_L}, {0x064B, 0x065F, Q_M}, {0x0660, 0x0669, Q_N},
        {0x066E, 0x066F, Q_L}, {0x0670, 0x0670, Q_M}, {0x0671, 0x06D3, Q_L}, {0x06D5, 0x06D5, Q_L},
        {0x06D6, 0x06DC, Q_M}, {0x06DF, 0x06E4, Q_M}, {0x06E5, 0x06E6, Q_L}, {0x06E7, 0x06E8, Q_M},
        {0x06EA, 0x06ED, Q_M}, {0x06EE, 0x06EF, Q_L}, {0x06F0, 0x06F9, Q_N}, {0x06FA, 0x06FC, Q_L},
        {0x0900, 0x0903, Q_M}, {0x0904, 0x0939, Q_L}, {0x093A, 0x093C, Q_M}, {0x093D, 0x093D, Q_L},
        {0x093E, 0x094F, Q_M}, {0x0950, 0x0950, Q_L}, {0x0951, 0x0957, Q_M}, {0x0958, 0x0961, Q_L},
        {0x0962, 0x0963, Q_M}, {0x0966, 0x096F, Q_N}, {0x0971, 0x0980, Q_L}, {0x0981, 0x0983, Q_M},
        {0x0985, 0x09B9, Q_L}, {0x09BC, 0x09D7, Q_M}, {0x09E6, 0x09EF, Q_N}, {0x0A05, 0x0A39, Q_L},
        {0x0A3C, 0x0A51, Q_M}, {0x0A66, 0x0A6F, Q_N}, {0x0B05, 0x0B39, Q_L}, {0x0B3C, 0x0B57, Q_M},
        {0x0B66, 0x0B6F, Q_N}, {0x0B85, 0x0BB9, Q_L}, {0x0BBE, 0x0BD7, Q_M}, {0x0BE6, 0x0BF2, Q_N},
        {0x0C05, 0x0C39, Q_L}, {0x0C3E, 0x0C56, Q_M}, {0x0C66, 0x0C6F, Q_N}, {0x0C85, 0x0CB9, Q_L},
        {0x0CBC, 0x0CD6, Q_M}, {0x0CE6, 0x0CEF, Q_N}, {0x0D05, 0x0D3A, Q_L}, {0x0D3E, 0x0D57, Q_M},
        {0x0D66, 0x0D78, Q_N}, {0x0E01, 0x0E30, Q_L}, {0x0E31, 0x0E31, Q_M}, {0x0E32, 0x0E33, Q_L},
        {0x0E34, 0x0E3A, Q_M}, {0x0E40, 0x0E46, Q_L}, {0x0E47, 0x0E4E, Q_M}, {0x0E50, 0x0E59, Q_N},
        {0x0E81, 0x0EB0, Q_L}, {0x0EB1, 0x0EBC, Q_M}, {0x0EC0, 0x0EC6, Q_L}, {0x0EC8, 0x0ECE, Q_M},
        {0x0ED0, 0x0ED9, Q_N}, {0x0F00, 0x0F00, Q_L}, {0x0F20, 0x0F33, Q_N}, {0x0F40, 0x0F6C, Q_L},
        {0x0F71, 0x0F84, Q_M}, {0x1000, 0x102A, Q_L}, {0x102B, 0x103E, Q_M}, {0x1040, 0x1049, Q_N},
        {0x10A0, 0x10FF, Q_L}, {0x1100, 0x1248, Q_L}, {0x1250, 0x135A, Q_L}, {0x13A0, 0x13FD, Q_L},
        {0x1401, 0x166C, Q_L}, {0x1780, 0x17B3, Q_L}, {0x17B4, 0x17D3, Q_M}, {0x17E0, 0x17E9, Q_N},
        {0x1820, 0x1878, Q_L}, {0x1AB0, 0x1AFF, Q_M}, {0x1D00, 0x1DBF, Q_L}, {0x1DC0, 0x1DFF, Q_M},
        {0x1E00, 0x1FBC, Q_L}, {0x1FBE, 0x1FBE, Q_L}, {0x1FC2, 0x1FCC, Q_L}, {0x1FD0, 0x1FDB, Q_L},
        {0x1FE0, 0x1FEC, Q_L}, {0x1FF2, 0x1FFC, Q_L}, {0x2070, 0x2070, Q_N}, {0x2071, 0x2071, Q_L},
        {0x2074, 0x2079, Q_N}, {0x207F, 0x207F, Q_L}, {0x2080, 0x2089, Q_N}, {0x2090, 0x209C, Q_L},
        {0x20D0, 0x20F0, Q_M}, {0x2102, 0x2102, Q_L}, {0x2107, 0x2107, Q_L}, {0x210A, 0x2113, Q_L},
        {0x2115, 0x2115, Q_L}, {0x2119, 0x211D, Q_L}, {0x2124, 0x2124, Q_L}, {0x2126, 0x2126, Q_L},
        {0x2128, 0x2128, Q_L}, {0x212A, 0x212D, Q_L}, {0x212F, 0x2139, Q_L}, {0x213C, 0x213F, Q_L},
        {0x2145, 0x2149, Q_L}, {0x214E, 0x214E, Q_L}, {0x2150, 0x2182, Q_N}, {0x2183, 0x2184, Q_L},
        {0x2185, 0x2189, Q_N}, {0x2460, 0x249B, Q_N}, {0x24EA, 0x24FF, Q_N}, {0x2776, 0x2793, Q_N},
        {0x2C00, 0x2CE4, Q_L}, {0x2CEB, 0x2CEE, Q_L}, {0x2CEF, 0x2CF1, Q_M}, {0x2D00, 0x2D2D, Q_L},
        {0x2D30, 0x2D6F, Q_L}, {0x2D80, 0x2DDE, Q_L}, {0x2DE0, 0x2DFF, Q_M}, {0x3005, 0x3006, Q_L},
        {0x3007, 0x3007, Q_N}, {0x3021, 0x3029, Q_N}, {0x302A, 0x302F, Q_M}, {0x3031, 0x3035, Q_L},
        {0x3038, 0x303A, Q_N}, {0x303B, 0x303C, Q_L}, {0x3041, 0x3096, Q_L}, {0x3099, 0x309A, Q_M},
        {0x309D, 0x309F, Q_L}, {0x30A1, 0x30FA, Q_L}, {0x30FC, 0x30FF, Q_L}, {0x3105, 0x312F, Q_L},
        {0x3131, 0x318E, Q_L}, {0x31A0, 0x31BF, Q_L}, {0x31F0, 0x31FF, Q_L}, {0x3220, 0x3229, Q_N},
        {0x3248, 0x324F, Q_N}, {0x3251, 0x325F, Q_N}, {0x3280, 0x3289, Q_N}, {0x32B1, 0x32BF, Q_N},
        {0x3400, 0x4DBF, Q_L}, {0x4E00, 0xA48C, Q_L}, {0xA4D0, 0xA4FD, Q_L}, {0xA500, 0xA60C, Q_L},
        {0xA640, 0xA66E, Q_L}, {0xA66F, 0xA672, Q_M}, {0xA674, 0xA67D, Q_M}, {0xA67F, 0xA69D, Q_L},
        {0xA69E, 0xA69F, Q_M}, {0xA6A0, 0xA6E5, Q_L}, {0xA6E6, 0xA6EF, Q_N}, {0xA717, 0xA71F, Q_L},
        {0xA722, 0xA788, Q_L}, {0xA78B, 0xA7FF, Q_L}, {0xAC00, 0xD7A3, Q_L}, {0xD7B0, 0xD7FB, Q_L},
        {0xF900, 0xFAFF, Q_L}, {0xFB00, 0xFB06, Q_L}, {0xFB13, 0xFB17, Q_L}, {0xFB1D, 0xFB1D, Q_L},
        {0xFB1E, 0xFB1E, Q_M}, {0xFB1F, 0xFB28, Q_L}, {0xFB2A, 0xFBB1, Q_L}, {0xFBD3, 0xFD3D, Q_L},
        {0xFD50, 0xFDC7, Q_L}, {0xFDF0, 0xFDFB, Q_L}, {0xFE00, 0xFE0F, Q_M}, {0xFE20, 0xFE2F, Q_M},
        {0xFE70, 0xFEFC, Q_L}, {0xFF10, 0xFF19, Q_N}, {0xFF21, 0xFF3A, Q_L}, {0xFF41, 0xFF5A, Q_L},
        {0xFF66, 0xFFDC, Q_L}, {0x10000, 0x100FA, Q_L}, {0x10400, 0x1049D, Q_L}, {0x104A0, 0x104A9, Q_N},
        {0x1D400, 0x1D6C0, Q_L}, {0x1D7CE, 0x1D7FF, Q_N}, {0x20000, 0x323AF, Q_L}, {0xE0100, 0xE01EF, Q_M},
    };
    int lo = 0, hi = (int)(sizeof(tab) / sizeof(tab[0])) - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        if (c < tab[mid].lo) hi = mid - 1;
        else if (c > tab[mid].hi) lo = mid + 1;
        else return tab[mid].cls;
    }
    return 0;
}

static std::vector<std::string> pre_tokenize_qwen35(const std::string& text) {
    // decode once: code points, their byte offsets and classes
    std::vector<uint32_t> cp;
    std::vector<size_t> off;
    std::vector<int> cl;
    for (size_t p = 0; p < text.size();) {
        const CpInfo c = decode_cp(text, p);
        cp.push_back(c.cp);
        off.push_back(p);
        cl.push_back(qwen35_class(c.cp));
        p += (size_t)c.len;
    }
    const size_t n = cp.size();
    off.push_back(text.size());
    auto is_nl = [&](size_t i) { return cp[i] == '\r' || cp[i] == '\n'; };
    auto is_lm = [&](size_t i) { return (cl[i] & (Q_L | Q_M)) != 0; };
    auto lower = [&](size_t i) { return cp[i] < 0x80 ? (uint32_t)std::tolower((int)cp[i]) : cp[i]; };
    std::vector<std::string> pieces;
    size_t i = 0;
    while (i < n) {
        size_t e = i;
        // 1: contractions
        if (cp[i] == '\'' && i + 1 < n) {
            const uint32_t a = lower(i + 1), b = i + 2 < n ? lower(i + 2) : 0;
            if (a == 's' || a == 't' || a == 'm' || a == 'd') e = i + 2;
            else if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) e = i + 3;
        }
        // 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (e == i) {
            size_t s = i;
            if (!is_lm(i) && !is_nl(i) && !(cl[i] & Q_N) && i + 1 < n && is_lm(i + 1)) s = i + 1;
            if (is_lm(s)) {
                e = s;
                while (e < n && is_lm(e)) ++e;
            }
        }
        // 3: \p{N}
        if (e == i && (cl[i] & Q_N)) e = i + 1;
        // 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        if (e == i) {
            size_t s = cp[i] == ' ' ? i + 1 : i;
            size_t k = s;
            while (k < n && cl[k] == 0) ++k;
            if (k > s) {
                while (k < n && is_nl(k)) ++k;
                e = k;
            }
        }
        if (e == i && (cl[i] & Q_WS)) {
            size_t w = i;
            while (w < n && (cl[w] & Q_WS)) ++w;
            // 5: \s*[\r\n]+ : up to the last CR/LF of the run
            size_t last_nl = n;
            for (size_t k = i; k < w; ++k)
                if (is_nl(k)) last_nl = k;
            if (last_nl < n) e = last_nl + 1;
            // 6: \s+(?!\S) ; 7: \s+
            else if (w == n || w - i == 1) e = w;
            else e = w - 1;
        }
        if (e == i) e = i + 1;   // unreachable: every code point is \s, L, M, N or other
        pieces.push_back(text.substr(off[i], off[e] - off[i]));
        i = e;
    }
    return pieces;
}

} // namespace

std::vector<int> Tokenizer::encode_special(const std::string& text) const {
    if (specials_.empty()) {
        for (int i = 0; i < (int)tokens_.size(); ++i) {
            const int t = i < (int)token_types_.size() ? token_types_[i] : 1;
            if ((t == 3 || t == 4) && !tokens_[i].empty()) specials_.push_back(i);
        }
        std::sort(specials_.begin(), specials_.end(),
                  [&](int a, int b) { return tokens_[a].size() > tokens_[b].size(); });
    }
    std::vector<int> out;
    size_t start = 0, p = 0;
    while (p < text.size()) {
        int hit = -1;
        for (int id : specials_) {
            const std::string& s = tokens_[id];
            if (s[0] == text[p] && text.compare(p, s.size(), s) == 0) {
                hit = id;
                break;
            }
        }
        if (hit < 0) {
            ++p;
            continue;
        }
        if (p > start) gpt2_merges_encode(text.substr(start, p - start), out);
        out.push_back(hit);
        p += tokens_[hit].size();
        start = p;
    }
    if (start < text.size()) gpt2_merges_encode(text.substr(start), out);
    return out;
}

void Tokenizer::gpt2_merges_encode(const std::string& text, std::vector<int>& output) const {
    ensure_tables();

    std::vector<std::string> pieces;
    if (pre_ == "joyai-llm" || pre_ == "deepseek-llm" || pre_ == "deepseek3-llm" ||
        pre_ == "hunyuan-dense" || pre_ == "hy_v4") {
        pieces = pre_tokenize(text);
    } else if (pre_ == "qwen35") {
        pieces = pre_tokenize_qwen35(text);
    } else {
        // unknown pre: feed the whole text as one piece
        pieces.push_back(text);
    }

    for (const std::string& piece : pieces) {
        // byte-encode into GPT-2 unicode string
        std::string enc;
        enc.reserve(piece.size() * 2);
        for (unsigned char ch : piece) {
            enc += g_byte_to_unicode[ch];
        }

        // split into codepoint symbols
        std::vector<std::string> syms;
        {
            size_t p = 0;
            while (p < enc.size()) {
                CpInfo c = decode_cp(enc, p);
                syms.push_back(enc.substr(p, c.len));
                p += c.len;
            }
        }
        if (syms.empty()) continue;

        // BPE merges by rank
        for (;;) {
            int best_rank = std::numeric_limits<int>::max();
            int best_i = -1;
            std::string best_merged;
            for (int i = 0; i + 1 < (int)syms.size(); i++) {
                std::string key = syms[i] + " " + syms[i + 1];
                auto it = merge_rank_.find(key);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_i = i;
                    best_merged = syms[i] + syms[i + 1];
                }
            }
            if (best_i < 0) break;
            syms[best_i] = best_merged;
            syms.erase(syms.begin() + best_i + 1);
        }

        // map symbols to ids (with byte fallback)
        for (const std::string& s : syms) {
            auto it = token_to_id_.find(s);
            if (it != token_to_id_.end()) {
                output.push_back(it->second);
            } else {
                size_t p = 0;
                while (p < s.size()) {
                    CpInfo c = decode_cp(s, p);
                    std::string ch = s.substr(p, c.len);
                    auto ub = g_unicode_to_byte.find(ch);
                    if (ub != g_unicode_to_byte.end()) {
                        output.push_back(byte_token(ub->second));
                    }
                    p += c.len;
                }
            }
        }
    }
}

} // namespace nt

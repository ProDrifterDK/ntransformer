// Golden-hash fixture tool for the CPU quant kernels (DESIGN-v2b 9, task S2). Owner: S2.
//
// Runs the oracle's own ggml-cpu functions (ggml_get_type_traits_cpu: from_float = quantize_row_q8_0 /
// quantize_row_q8_K, vec_dot = ggml_vec_dot_*) on the inputs of tests/test_quant_cpu.cpp and prints one
// fixture line per case: sha256 of the inputs and sha256 of the outputs, ready to paste into the test.
// Inputs: seeded random activation rows, seeded random weight rows, and real expert rows read from the two
// GGUF files (located with the oracle's gguf reader). Output buffers start zeroed (quantize_row_q8_K_ref
// leaves bsums untouched for an all-zero block; the engine's quantizer writes zeros there).
//
//   qwen4exp_quant_golden --q8 <Q8_0 shard 1 .gguf> --iq <IQ2_XS shard 1 .gguf>
//
// Build: tools/qwen4exp_oracle/CMakeLists.txt (out of tree, against the oracle's build tree).

#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef ORACLE_SHA
#define ORACLE_SHA "unknown"
#endif

// ---- Begin block shared with tools/qwen4exp_oracle/quant_golden.cpp and tests/test_quant_cpu.cpp ----
// Keep the two copies identical: the golden hashes are only valid for these exact inputs. Inputs are built
// with exact float operations only (integers scaled by powers of two), so every compiler makes the same bits.
namespace golden {

struct Sha256 {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf[64];
    uint64_t len = 0;
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* p) {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const void* data, size_t n) {
        const uint8_t* p = (const uint8_t*)data;
        size_t fill = len % 64;
        len += n;
        if (fill) {
            const size_t take = n < 64 - fill ? n : 64 - fill;
            std::memcpy(buf + fill, p, take);
            p += take; n -= take;
            if (fill + take < 64) return;
            block(buf);
        }
        for (; n >= 64; p += 64, n -= 64) block(p);
        std::memcpy(buf, p, n);
    }
    std::string hex() {
        const uint64_t bits = len * 8;
        const uint8_t pad = 0x80, zero = 0;
        update(&pad, 1);
        while (len % 64 != 56) update(&zero, 1);
        uint8_t be[8];
        for (int i = 0; i < 8; ++i) be[i] = (uint8_t)(bits >> (56 - 8 * i));
        update(be, 8);
        char out[65];
        for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h[i]);
        return std::string(out, 64);
    }
};

struct Rng {   // splitmix64
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

constexpr int kRows = 10240;

enum TypeId : uint32_t { T_Q8_0 = 8, T_Q8_K = 15, T_IQ2_XXS = 16, T_IQ2_S = 22, T_IQ1_M = 29, T_Q2_0 = 42 };

inline int block_values(uint32_t t) { return t == T_Q8_0 ? 32 : t == T_Q2_0 ? 64 : 256; }
inline int block_bytes(uint32_t t) {
    switch (t) {
        case T_Q8_0: return 34; case T_Q2_0: return 18; case T_Q8_K: return 292;
        case T_IQ2_XXS: return 66; case T_IQ2_S: return 82; case T_IQ1_M: return 56;
    }
    return 0;
}
inline size_t row_size(uint32_t t, int n) { return (size_t)(n / block_values(t)) * block_bytes(t); }
inline uint32_t act_type(uint32_t w) { return (w == T_Q8_0 || w == T_Q2_0) ? T_Q8_0 : T_Q8_K; }

struct Case {
    const char* name;
    int kind;            // 0 quantizer (type = activation type), 1 synthetic dot, 2 dot on real GGUF rows
    uint32_t type;
    int n;               // row length in values
    const char* file;    // kind 2: "q8" (Unsloth Q8_0) or "iq" (ISTA IQ2_XS)
    const char* tensor;  // kind 2
    int stride;          // kind 2: row r of the case is tensor row r * stride
};

// Real rows: expert tensors of the two files, rows spread over all 512 experts.
static const Case kCases[] = {
    {"act_q8_0",     0, T_Q8_0,    2560, nullptr, nullptr, 0},
    {"act_q8_K",     0, T_Q8_K,    2560, nullptr, nullptr, 0},
    {"syn_q8_0",     1, T_Q8_0,    2560, nullptr, nullptr, 0},
    {"syn_q2_0",     1, T_Q2_0,    2624, nullptr, nullptr, 0},   // 41 blocks: odd tail
    {"syn_iq2_xxs",  1, T_IQ2_XXS, 2560, nullptr, nullptr, 0},
    {"syn_iq2_s",    1, T_IQ2_S,   2560, nullptr, nullptr, 0},
    {"syn_iq1_m",    1, T_IQ1_M,   2560, nullptr, nullptr, 0},
    {"real_q8_0",    2, T_Q8_0,    2560, "q8", "blk.0.ffn_gate_exps.weight", 32},
    {"real_q2_0",    2, T_Q2_0,    640,  "iq", "blk.0.ffn_down_exps.weight", 128},
    {"real_iq2_xxs", 2, T_IQ2_XXS, 2560, "iq", "blk.1.ffn_gate_exps.weight", 32},
    {"real_iq2_s",   2, T_IQ2_S,   2560, "iq", "blk.0.ffn_gate_exps.weight", 32},
    {"real_iq1_m",   2, T_IQ1_M,   2560, "iq", "blk.8.ffn_gate_exps.weight", 32},
};

inline float pow2f(int e) {
    const uint32_t b = (uint32_t)(127 + e) << 23;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

inline uint16_t rand_half(Rng& g) {   // finite fp16 in about [2^-10, 2^6), random sign
    const uint64_t u = g.next();
    return (uint16_t)((((u >> 8) & 1) << 15) | ((5 + u % 16) << 10) | ((u >> 16) & 0x3ff));
}

// Activation row r of case c (n floats). Kinds by r % 16: zeros; half-integer ties with a +-127 in every
// 32 values (q8_0 id = 1, q8_K iscale = +-1); two opposite-signed maxima per 32 values; scaled uniform.
inline void act_row(int c, int r, int n, float* x) {
    Rng g{0xA5A5000000000000ull ^ ((uint64_t)c << 32) ^ (uint64_t)r};
    const int kind = r % 16;
    if (kind == 0) {
        for (int j = 0; j < n; ++j) x[j] = 0.0f;
        return;
    }
    if (kind == 1) {
        const int pos = (r / 16) % 32;
        for (int j = 0; j < n; ++j) x[j] = (float)((int)(g.next() % 254) - 127) + 0.5f;
        for (int j = pos; j < n; j += 32) x[j] = (g.next() & 1) ? 127.0f : -127.0f;
        return;
    }
    const int e = kind == 2 ? 0 : (int)(g.next() % 17) - 8;
    const float sc = pow2f(e);
    for (int j = 0; j < n; ++j) {
        const uint64_t u = g.next();
        float f = (float)((int32_t)(u >> 40) - (1 << 23)) * pow2f(-23);
        if (u % 97 == 0) f *= 16.0f;
        x[j] = f * sc;
    }
    if (kind == 2) {
        for (int b = 0; b + 32 <= n; b += 32) {
            const uint64_t u = g.next();
            const int p1 = (int)(u % 16), p2 = 16 + (int)((u >> 8) % 16);
            const float v = (u >> 16) & 1 ? 24.0f : -24.0f;
            x[b + p1] = v;
            x[b + p2] = -v;
        }
    }
}

// Synthetic weight row r of case c: random bytes, then finite fp16 scales and int8 values in [-127, 127].
inline void weight_row(int c, int r, uint32_t t, int n, uint8_t* out) {
    Rng g{0x5A5A000000000000ull ^ ((uint64_t)c << 32) ^ (uint64_t)r};
    const size_t bytes = row_size(t, n);
    for (size_t i = 0; i < bytes; i += 8) {
        const uint64_t u = g.next();
        for (size_t j = 0; j < 8 && i + j < bytes; ++j) out[i + j] = (uint8_t)(u >> (8 * j));
    }
    const int bb = block_bytes(t);
    for (size_t off = 0; off < bytes; off += bb) {
        uint8_t* b = out + off;
        if (t == T_IQ1_M) {   // the fp16 scale is the top nibble of the four 16-bit scale words
            const uint16_t h = rand_half(g);
            for (int k = 0; k < 4; ++k) b[48 + 2 * k + 1] = (uint8_t)((b[48 + 2 * k + 1] & 0x0f) | (((h >> (4 * k)) & 0xf) << 4));
            continue;
        }
        const uint16_t h = rand_half(g);
        std::memcpy(b, &h, 2);
        if (t == T_Q8_0)
            for (int j = 2; j < 34; ++j) if (b[j] == 0x80) b[j] = 0x81;
    }
}

} // namespace golden
// ---- End shared block ----

namespace {

// "...-00001-of-0000N.gguf" lists every shard; any other path is a single file.
std::vector<std::string> shard_paths(const std::string& first) {
    const size_t p = first.rfind("-00001-of-");
    if (p == std::string::npos || first.size() < p + 15) return {first};
    const int count = std::atoi(first.substr(p + 10, 5).c_str());
    std::vector<std::string> out;
    for (int i = 1; i <= count; ++i) {
        char num[12];
        std::snprintf(num, sizeof(num), "%05d", i);
        out.push_back(first.substr(0, p + 1) + num + first.substr(p + 6));
    }
    return out;
}

struct TensorLoc {
    std::string path;
    uint64_t offset = 0;
    uint32_t type = 0;
    int64_t ne0 = 0, rows = 0;
};

bool find_tensor(const std::string& first, const char* name, TensorLoc& loc) {
    for (const std::string& path : shard_paths(first)) {
        ggml_context* meta = nullptr;
        gguf_init_params ip{true, &meta};
        gguf_context* g = gguf_init_from_file(path.c_str(), ip);
        if (!g) continue;
        const int64_t id = gguf_find_tensor(g, name);
        if (id >= 0) {
            const ggml_tensor* t = ggml_get_tensor(meta, name);
            loc.path = path;
            loc.offset = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
            loc.type = (uint32_t)gguf_get_tensor_type(g, id);
            loc.ne0 = t->ne[0];
            loc.rows = t->ne[1] * t->ne[2] * t->ne[3];
        }
        ggml_free(meta);
        gguf_free(g);
        if (id >= 0) return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    std::string q8_path, iq_path;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--q8")) q8_path = argv[i + 1];
        else if (!std::strcmp(argv[i], "--iq")) iq_path = argv[i + 1];
    }
    if (q8_path.empty() || iq_path.empty()) {
        std::fprintf(stderr, "usage: %s --q8 <Q8_0 shard 1 .gguf> --iq <IQ2_XS shard 1 .gguf>\n", argv[0]);
        return 2;
    }
    ggml_cpu_init();
    std::printf("// qwen4exp_quant_golden: oracle llama.cpp %s, %d rows per case\n", ORACLE_SHA, golden::kRows);
    int ci = 0;
    for (const golden::Case& c : golden::kCases) {
        const int idx = ci++;
        const int n = c.n;
        const uint32_t at = c.kind == 0 ? c.type : golden::act_type(c.type);
        const ggml_type_traits_cpu* act = ggml_get_type_traits_cpu((ggml_type)at);
        const ggml_type_traits_cpu* wt = c.kind == 0 ? nullptr : ggml_get_type_traits_cpu((ggml_type)c.type);
        if (wt && wt->vec_dot_type != (ggml_type)at) {
            std::fprintf(stderr, "%s: oracle vec_dot_type %d != %u\n", c.name, (int)wt->vec_dot_type, at);
            return 1;
        }
        TensorLoc loc;
        FILE* f = nullptr;
        if (c.kind == 2) {
            if (!find_tensor(c.file[0] == 'q' ? q8_path : iq_path, c.tensor, loc) || loc.type != c.type || loc.ne0 != n ||
                loc.rows < (int64_t)(golden::kRows - 1) * c.stride + 1) {
                std::fprintf(stderr, "%s: tensor %s missing or not type %u x %d\n", c.name, c.tensor, c.type, n);
                return 1;
            }
            f = std::fopen(loc.path.c_str(), "rb");
            if (!f) { std::perror(loc.path.c_str()); return 1; }
        }
        std::vector<float> x(n), res(golden::kRows);
        std::vector<uint8_t> w(c.kind == 0 ? 0 : golden::row_size(c.type, n)), q(golden::row_size(at, n));
        golden::Sha256 in, out;
        for (int r = 0; r < golden::kRows; ++r) {
            if (c.kind == 1) golden::weight_row(idx, r, c.type, n, w.data());
            if (c.kind == 2) {
                const uint64_t off = loc.offset + (uint64_t)r * c.stride * w.size();
                if (fseeko(f, (off_t)off, SEEK_SET) != 0 || std::fread(w.data(), 1, w.size(), f) != w.size()) {
                    std::fprintf(stderr, "%s: short read at row %d\n", c.name, r);
                    return 1;
                }
            }
            golden::act_row(idx, r, n, x.data());
            in.update(w.data(), w.size());
            in.update(x.data(), x.size() * sizeof(float));
            std::memset(q.data(), 0, q.size());
            act->from_float(x.data(), q.data(), n);
            if (c.kind == 0) {
                out.update(q.data(), q.size());
            } else {
                wt->vec_dot(n, &res[r], 0, w.data(), 0, q.data(), 0, 1);
            }
        }
        if (c.kind != 0) out.update(res.data(), res.size() * sizeof(float));
        if (f) std::fclose(f);
        std::printf("    {\"%s\", \"%s\", \"%s\"},\n", c.name, in.hex().c_str(), out.hex().c_str());
        std::fflush(stdout);
    }
    return 0;
}

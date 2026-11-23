// CPU quant exact tier test (DESIGN-v2b 9, task S2). Owner: S2.
//
// The five expert dots and the two activation quantizers must give the oracle's bits: sha256 of their outputs
// over 10,240 rows per case equals the fixture printed by tools/qwen4exp_oracle/quant_golden.cpp, which runs
// llama.cpp e6d624b9a's own ggml-cpu functions (native Zen 4 build) on the same inputs. Both tiers (scalar,
// AVX2) are checked against the same hashes and against each other row by row.
//
// Failure modes, each caught by a check below:
//  F1 float order differs from ggml AVX2 (lane grouping, FMA vs mul+add, hsum order, 0.125f / IQ1M_DELTA
//     placement, the FMA ggml's build contracts at the end of the IQ1_M dot) -> dot hashes (syn_*, real_*).
//  F2 quantizer rounding: roundf (half away) instead of half-to-even, 1/d instead of 127/amax, scale fp16
//     rounding -> act_q8_0 (rows with exact .5 ties, every block's amax 127).
//  F3 q8_K keeps the wrong maximum (last instead of first, |max| instead of signed) -> act_q8_K (rows with
//     opposite-signed maxima of equal magnitude).
//  F4 grid index / sign / 3- and 4-bit scale extraction wrong -> syn_* (random bits cover every pattern)
//     and real_* (the file's distribution).
//  F5 Q2_0 odd block count (single-block tail into acc0) -> syn_q2_0 (41 blocks), real_q2_0 (10 blocks).
//  F6 scalar and AVX2 differ, so the bits would depend on the CPU (I7) -> per-row bitwise scalar == AVX2,
//     and both hashes against the fixture.
//  F7 GGUF row offsets wrong (test reader vs oracle's gguf) -> input hash of real_* (reported separately
//     from the output hash, so a reader bug is not reported as a kernel bug).
//  F8 dispatch: wrong kernel, wrong activation type or row size for a type -> dispatch checks.
//  F9 test inputs drifted from the golden tool's copy -> input hashes of every case.
//  F10 (S2c) the AVX-512 tier or any tier's multi-token rows (vec_dot_rows_fn, 8 rows x 8 activations a call,
//     diagonal kept) give other bits than the oracle -> the same hashes and per-row compares on avx2x8,
//     avx512 and avx512x8 (SKIP on a CPU without the AVX-512 set).
//
// Real rows come from the two GGUF files (env Q4X_QUANT_GGUF_Q8 / Q4X_QUANT_GGUF_IQ, defaulting to Box A's
// paths); when a file is absent those cases print SKIP and the rest still decides the exit code. The AVX2
// tier prints SKIP on a CPU without AVX2+FMA+F16C. Exit 0 = pass, 1 = fail.
//
// Throughput (not part of CTest): test_quant_cpu --bench [--threads 1,6] [--mib 256] prints JSON lines with
// weight GB/s per type and tier, one dot per weight row against one activation row.

#include "quant/cpu/quant_cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define fseeko _fseeki64
#define ftello _ftelli64
#endif

using namespace nt::quant;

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

struct Golden { const char* name; const char* in; const char* out; };

// qwen4exp_quant_golden: oracle llama.cpp e6d624b9a (Release, GGML_NATIVE, Ryzen 5 8600G), 10240 rows per case
const Golden kGolden[] = {
    {"act_q8_0", "3bb816c28205898ed7149ef5d2b1ef201350e7c238ed0a28344894550d5cb31e", "829f3e5791d292c1bddbc6cc651ae8cfbc22856cfbd71fdca065b2185bb7fc3b"},
    {"act_q8_K", "4400045d559e67ae3524c0eb399fc9abf61df059ca408acb6c3a20578fe23fdf", "522dc8dc59be96bbb3d803af90089914662cf5196832b56308ea6a866b229595"},
    {"syn_q8_0", "c7a7916a3620348c19e4328b821d316b3235f0c96d2082d15e6d19f7cd12c1b5", "8de3544df2c4747734df8daade16b9f1edcec3121bd619835eb99270c7f0eaff"},
    {"syn_q2_0", "a6c5f7d8556196b3e20c9a8580a11e9f2f4122ab8c6b7a0916a65899bf6457c6", "724f772b94daaa36a68c7b531853afa06b610cd0d89d0bab83c0789d8a05d6c8"},
    {"syn_iq2_xxs", "9fc1add6b229a634f4788ea65b48f0c62b7952df8291b7dd126b022bc3abe1bf", "62ad3a66322d3521f15c3c65fb2e90e6aa1da7e3e1a2078f595599c9ae8797e4"},
    {"syn_iq2_s", "d7bb774b28b632c4323ed572b0a3a693dbc72c82797a9d6b5b7fd228feeef3cf", "37c7f285b26dc30d86e9aaf7dbb31a60813b856bcabe0022f92f4e802370b926"},
    {"syn_iq1_m", "4ebe2aa06bd41970df4239e58fe6a23b5fd3fe6e20fa2a915dc46058cb59e355", "63af753b4b869e4cb04f17ae282814ce034dfa0b95255342595a3ce90598046e"},
    {"real_q8_0", "0cf8c07af39579f89439ee9f29e922c9bd954bde03bd9aef587622c5efe70991", "52ea1577f3b2e2dca0703458288f07a03d71aaf255dba23a20da6450efacc746"},
    {"real_q2_0", "43390a24636c5e22ffc20500e086b1c087e337608b76b9bd8447db3cf37bd1bd", "58798ee067a01d4c436a36d32d4d1c10558746e390aabd92bfb63bff45d9fafa"},
    {"real_iq2_xxs", "373112e69bfd8f07fd9c3259ba5be8e2d7d760c02e4a17e26cedc02bc95a6e40", "b7ba9ca5035fc416f68b9cab5b2eb04021870d25f7ffe4f2d7d5a68274e7e74b"},
    {"real_iq2_s", "208ae2425a7be285e9d6be2bb34044506d1c1a99c0069dc5394cf4b9e7712f03", "ec7a801881bf1fb6c48e456bf39934a2b9f938b93eeffb6957407d93c486de9d"},
    {"real_iq1_m", "12b7a619346d08d0f944d16323b2b3223cc2583a14e433bf60508699f2b5ec34", "417dc634f5daeb4ec2a10b75df94c87a12b01c2c5c41d42bbeb054aa6701d396"},
};

const Golden* golden_for(const char* name) {
    for (const Golden& g : kGolden) if (!std::strcmp(g.name, name)) return &g;
    return nullptr;
}

// ---- Minimal GGUF tensor index (any version-3 file, split files by "-00001-of-0000N" name) ----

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

struct GgufIn {
    FILE* f;
    bool ok = true;
    template <class T> T rd() {
        T v{};
        if (std::fread(&v, sizeof v, 1, f) != 1) ok = false;
        return v;
    }
    std::string str() {
        const uint64_t n = rd<uint64_t>();
        if (!ok || n > (1u << 24)) { ok = false; return {}; }
        std::string s(n, '\0');
        if (n && std::fread(&s[0], 1, n, f) != n) ok = false;
        return s;
    }
    void skip(uint64_t n) { if (fseeko(f, (int64_t)n, SEEK_CUR) != 0) ok = false; }
    static int fixed_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
        }
        return 0;
    }
    void skip_value(uint32_t t) {
        if (const int sz = fixed_size(t)) { skip(sz); return; }
        if (t == 8) { str(); return; }
        if (t != 9) { ok = false; return; }
        const uint32_t et = rd<uint32_t>();
        const uint64_t n = rd<uint64_t>();
        if (const int sz = fixed_size(et)) { skip(n * sz); return; }
        for (uint64_t i = 0; i < n && ok; ++i) skip_value(et);
    }
};

struct TensorLoc {
    std::string path;
    uint64_t offset = 0;
    uint32_t type = 0;
    int64_t ne0 = 0, rows = 0;
};

bool find_tensor_in(const std::string& path, const char* name, TensorLoc& loc) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    GgufIn in{f};
    bool found = false;
    if (in.rd<uint32_t>() == 0x46554747u && in.rd<uint32_t>() == 3) {   // "GGUF", version 3
        const uint64_t n_tensors = in.rd<uint64_t>(), n_kv = in.rd<uint64_t>();
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv && in.ok; ++i) {
            const std::string key = in.str();
            const uint32_t t = in.rd<uint32_t>();
            if (key == "general.alignment" && t == 4) alignment = in.rd<uint32_t>();
            else in.skip_value(t);
        }
        TensorLoc cand;
        for (uint64_t i = 0; i < n_tensors && in.ok; ++i) {
            const std::string tname = in.str();
            const uint32_t nd = in.rd<uint32_t>();
            int64_t ne[4] = {1, 1, 1, 1};
            for (uint32_t d = 0; d < nd; ++d) {
                const int64_t v = (int64_t)in.rd<uint64_t>();
                if (d < 4) ne[d] = v;
            }
            const uint32_t type = in.rd<uint32_t>();
            const uint64_t off = in.rd<uint64_t>();
            if (tname == name) {
                found = true;
                cand.type = type;
                cand.offset = off;
                cand.ne0 = ne[0];
                cand.rows = ne[1] * ne[2] * ne[3];
            }
        }
        const int64_t pos = ftello(f);
        if (found && in.ok && pos > 0) {
            loc = cand;
            loc.path = path;
            loc.offset += ((uint64_t)pos + alignment - 1) / alignment * alignment;
        } else {
            found = false;
        }
    }
    std::fclose(f);
    return found;
}

bool find_tensor(const std::string& first, const char* name, TensorLoc& loc) {
    for (const std::string& p : shard_paths(first))
        if (find_tensor_in(p, name, loc)) return true;
    return false;
}

std::string model_path(const char* key) {
    const bool q8 = key[0] == 'q';
    const char* env = std::getenv(q8 ? "Q4X_QUANT_GGUF_Q8" : "Q4X_QUANT_GGUF_IQ");
    if (env && *env) return env;
    const char* home = std::getenv("HOME");
    const std::string h = home ? home : "";
    return q8 ? h + "/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf"
              : h + "/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf";
}

bool cpu_has_avx2() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return cpu_isa() == CpuIsa::avx2;
#endif
}

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

// A tier as the test runs it: group 0 = one vec_dot_fn call per row; group G = vec_dot_rows_fn on G consecutive
// rows and their G activations at once (G x G dots), keeping the diagonal (row r with activation r).
struct Tier { CpuIsa isa; int group; };

std::string tier_name(const Tier& t) {
    std::string s = cpu_isa_name(t.isa);
    if (t.group) s += "x" + std::to_string(t.group);
    return s;
}

// Runs one case on every tier in `tiers`; failures increment g_fail.
void run_case(int idx, const golden::Case& c, const std::vector<Tier>& tiers) {
    const Golden* gold = golden_for(c.name);
    if (!gold) { std::printf("FAIL: %s has no fixture line\n", c.name); ++g_fail; return; }
    const int n = c.n;
    const QType wt = (QType)c.type;
    const QType at = c.kind == 0 ? wt : vec_dot_type(wt);
    TensorLoc loc;
    FILE* f = nullptr;
    if (c.kind == 2) {
        const std::string path = model_path(c.file);
        if (!find_tensor(path, c.tensor, loc)) {
            std::printf("SKIP: %s (no tensor %s in %s)\n", c.name, c.tensor, path.c_str());
            return;
        }
        if (loc.type != c.type || loc.ne0 != n || loc.rows < (int64_t)(golden::kRows - 1) * c.stride + 1) {
            std::printf("FAIL: %s tensor %s is type %u x %lld, expected %u x %d\n", c.name, c.tensor, loc.type,
                        (long long)loc.ne0, c.type, n);
            ++g_fail;
            return;
        }
        f = std::fopen(loc.path.c_str(), "rb");
        if (!f) { std::printf("FAIL: %s cannot open %s\n", c.name, loc.path.c_str()); ++g_fail; return; }
    }
    const size_t nt = tiers.size();
    constexpr int kChunk = 8;   // rows handled together (the largest tier group); kRows is a multiple
    const size_t wb = c.kind == 0 ? 0 : row_bytes(wt, n), qb = row_bytes(at, n);
    std::vector<float> x(n);
    std::vector<uint8_t> w(kChunk * wb);
    std::vector<std::vector<uint8_t>> q(nt, std::vector<uint8_t>(kChunk * qb));
    std::vector<std::vector<float>> res(nt, std::vector<float>(golden::kRows));
    std::vector<golden::Sha256> out(nt);
    std::vector<float> grid(kChunk * kChunk);
    golden::Sha256 in;
    std::vector<int> first_diff(nt, -1);
    for (int r0 = 0; r0 < golden::kRows; r0 += kChunk) {
        for (int k = 0; k < kChunk; ++k) {
            const int r = r0 + k;
            uint8_t* wr = w.data() + k * wb;
            if (c.kind == 1) golden::weight_row(idx, r, c.type, n, wr);
            if (c.kind == 2) {
                const uint64_t off = loc.offset + (uint64_t)r * c.stride * wb;
                if (fseeko(f, (int64_t)off, SEEK_SET) != 0 || std::fread(wr, 1, wb, f) != wb) {
                    std::printf("FAIL: %s short read at row %d\n", c.name, r);
                    ++g_fail;
                    std::fclose(f);
                    return;
                }
            }
            golden::act_row(idx, r, n, x.data());
            in.update(wr, wb);
            in.update(x.data(), x.size() * sizeof(float));
            for (size_t t = 0; t < nt; ++t) {
                uint8_t* qr = q[t].data() + k * qb;
                std::memset(qr, 0x5a, qb);   // every byte must be written
                quantize_row_fn(at, tiers[t].isa)(x.data(), qr, n);
                if (c.kind == 0) out[t].update(qr, qb);
                else if (tiers[t].group == 0) vec_dot_fn(wt, tiers[t].isa)(n, &res[t][r], wr, qr);
            }
        }
        for (size_t t = 0; t < nt; ++t) {
            const int G = tiers[t].group;
            if (c.kind == 0 || G == 0) continue;
            for (int g0 = 0; g0 < kChunk; g0 += G) {
                const void* act[kChunk];
                float* o[kChunk];
                for (int k = 0; k < G; ++k) {
                    act[k] = q[t].data() + (g0 + k) * qb;
                    o[k] = grid.data() + k * G;
                }
                vec_dot_rows_fn(wt, tiers[t].isa)(n, w.data() + g0 * wb, wb, G, act, G, o);
                for (int k = 0; k < G; ++k) res[t][r0 + g0 + k] = grid[k * G + k];
            }
        }
        for (size_t t = 1; t < nt; ++t)
            for (int k = 0; k < kChunk && first_diff[t] < 0; ++k) {
                const int r = r0 + k;
                const bool same = c.kind == 0 ? std::memcmp(q[0].data() + k * qb, q[t].data() + k * qb, qb) == 0
                                              : std::memcmp(&res[0][r], &res[t][r], 4) == 0;
                if (!same) first_diff[t] = r;
            }
    }
    if (f) std::fclose(f);
    const std::string in_hex = in.hex();
    if (in_hex != gold->in) {
        std::printf("FAIL: %s input differs from the golden tool's (%s vs %s): fix the inputs, not the kernel\n",
                    c.name, in_hex.c_str(), gold->in);
        ++g_fail;
        return;
    }
    for (size_t t = 0; t < nt; ++t) {
        if (c.kind != 0) out[t].update(res[t].data(), res[t].size() * sizeof(float));
        const std::string hex = out[t].hex();
        const bool ok = hex == gold->out;
        std::printf("%s: %-13s %-9s %s\n", ok ? "ok  " : "FAIL", c.name, tier_name(tiers[t]).c_str(), hex.c_str());
        if (!ok) ++g_fail;
    }
    for (size_t t = 1; t < nt; ++t) {
        const int r = first_diff[t];
        if (r < 0) continue;
        std::printf("FAIL: %s %s != %s from row %d", c.name, tier_name(tiers[0]).c_str(), tier_name(tiers[t]).c_str(), r);
        if (c.kind != 0) std::printf(" (%.9g vs %.9g)", res[0][r], res[t][r]);
        std::printf("\n");
        ++g_fail;
    }
}

// ---- Throughput ----

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void bench(const std::vector<int>& threads, size_t mib) {
    struct B { const char* name; QType t; int n; };
    const B types[] = {{"Q8_0", QType::Q8_0, 2560}, {"Q2_0", QType::Q2_0, 640}, {"IQ2_XXS", QType::IQ2_XXS, 2560},
                       {"IQ2_S", QType::IQ2_S, 2560}, {"IQ1_M", QType::IQ1_M, 2560}};
    std::vector<CpuIsa> tiers = {CpuIsa::generic};
    if (cpu_has_avx2()) tiers.push_back(CpuIsa::avx2);
    if (cpu_supports(CpuIsa::avx512)) tiers.push_back(CpuIsa::avx512);
    for (const B& b : types) {
        const size_t rb = row_bytes(b.t, b.n);
        const size_t rows = mib * 1024 * 1024 / rb;
        std::vector<uint8_t> w(rows * rb);
        for (size_t r = 0; r < rows; ++r) golden::weight_row(99, (int)(r % 4096), (uint32_t)b.t, b.n, w.data() + r * rb);
        std::vector<float> x(b.n), out(rows);
        golden::act_row(99, 5, b.n, x.data());
        const QType at = vec_dot_type(b.t);
        std::vector<uint8_t> q(row_bytes(at, b.n));
        for (CpuIsa isa : tiers) {
            quantize_row_fn(at, isa)(x.data(), q.data(), b.n);
            const VecDotFn dot = vec_dot_fn(b.t, isa);
            for (int nth : threads) {
                std::vector<double> times;
                for (int pass = 0; pass < 6; ++pass) {
                    const double t0 = now_s();
                    std::vector<std::thread> pool;
                    for (int k = 0; k < nth; ++k) {
                        pool.emplace_back([&, k] {
                            const size_t r0 = rows * k / nth, r1 = rows * (k + 1) / nth;
                            for (size_t r = r0; r < r1; ++r) dot(b.n, &out[r], w.data() + r * rb, q.data());
                        });
                    }
                    for (auto& th : pool) th.join();
                    if (pass > 0) times.push_back(now_s() - t0);   // pass 0 warms up
                }
                std::sort(times.begin(), times.end());
                const double gb = (double)w.size() / 1e9;
                std::printf("{\"type\": \"%s\", \"tier\": \"%s\", \"threads\": %d, \"row\": %d, \"weight_mib\": %zu, "
                            "\"gbps_best\": %.2f, \"gbps_median\": %.2f}\n",
                            b.name, cpu_isa_name(isa), nth, b.n, mib, gb / times.front(), gb / times[times.size() / 2]);
                std::fflush(stdout);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::vector<int> threads = {1, 6};
    size_t mib = 256;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) do_bench = true;
        else if (!std::strcmp(argv[i], "--mib") && i + 1 < argc) mib = (size_t)std::atol(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) {
            threads.clear();
            for (const char* p = argv[++i]; *p;) {
                threads.push_back(std::atoi(p));
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
    }
    if (do_bench) {
        bench(threads, mib);
        return 0;
    }

    // F8: dispatch and sizes.
    const QType weights[] = {QType::Q8_0, QType::Q2_0, QType::IQ2_XXS, QType::IQ2_S, QType::IQ1_M};
    for (QType t : weights) {
        check(vec_dot_fn(t, CpuIsa::generic) != nullptr && vec_dot_fn(t, cpu_isa()) != nullptr, "vec_dot_fn for every expert type");
        check(quantize_row_fn(vec_dot_type(t), cpu_isa()) != nullptr, "quantizer for every activation type");
        check(row_bytes(t, 2560) == golden::row_size((uint32_t)t, 2560), "row_bytes");
    }
    check(vec_dot_type(QType::Q2_0) == QType::Q8_0 && vec_dot_type(QType::IQ1_M) == QType::Q8_K, "vec_dot_type");
    check(vec_dot_fn(QType::Q8_K, CpuIsa::generic) == nullptr, "no kernel for an activation-only type");
    check(vec_dot_fn(QType::IQ2_S, CpuIsa::generic) == vec_dot_iq2_s_q8_K_scalar, "generic tier is the scalar kernel");

    std::vector<Tier> tiers = {{CpuIsa::generic, 0}};
    if (cpu_has_avx2()) tiers.insert(tiers.end(), {{CpuIsa::avx2, 0}, {CpuIsa::avx2, 8}});
    else std::printf("SKIP: avx2 tier (CPU lacks AVX2+FMA+F16C)\n");
    // S2c: the AVX-512 tier must give the same bits, one token at a time and as 8 x 8 multi-token rows
    if (cpu_supports(CpuIsa::avx512)) tiers.insert(tiers.end(), {{CpuIsa::avx512, 0}, {CpuIsa::avx512, 8}});
    else std::printf("SKIP: avx512 tier (CPU lacks AVX-512 F/BW/VL/DQ/VNNI/VBMI/VPOPCNTDQ+BMI2)\n");
    std::printf("process ISA: %s\n", cpu_isa_name(cpu_isa()));

    int idx = 0;
    for (const golden::Case& c : golden::kCases) run_case(idx++, c, tiers);

    if (g_fail) {
        std::printf("test_quant_cpu: %d FAIL\n", g_fail);
        return 1;
    }
    std::printf("test_quant_cpu: PASS\n");
    return 0;
}

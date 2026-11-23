// CPU quant AVX-512 fast tier test (DESIGN-v2b 2.4, 4.1, 9; task S2c). Owner: S2c.
//
// The AVX-512 tier's multi-token rows must be window-invariant: a token's output bits may not depend on how many
// tokens or rows share the call, nor on where the call boundaries fall. Reference: the AVX2 exact tier's
// single-token vec_dot (bit-equal to the oracle, test_quant_cpu), so the tier also keeps the oracle's bits.
// test_quant_cpu checks the same tier against the oracle's golden hashes on its 12 cases.
//
// Failure modes, each caught by a check below:
//  W1 a token's bits depend on the group size (state carried across tokens of a group, the wrong token's
//     scale or activation pointer, an accumulator shared between tokens) -> windows of 1..8 tokens, every
//     (row, token) output bitwise against AVX2 single-token vec_dot.
//  W2 token-group remainders (groups of 4, then 3/2/1) drop, repeat or shift a token -> every nt in 1..8 and a
//     window split into uneven calls (3 + 5, 1 + 7, 5 + 2 + 1).
//  W3 rows: nrows / row-range splits or a row stride larger than the row size read the wrong row -> a padded
//     stride and the rows split over several calls (1 + 6 + 9 rows).
//  W4 writes outside out[t][0, nrows) or to tokens >= nt -> canaries around every output row stay intact.
//  W5 odd block counts: Q8_0 tail block (256-bit path), Q2_0 parity chains with an odd last block -> n of 81
//     Q8_0 blocks and 41 Q2_0 blocks (also 40 / 40 even counts).
//  W6 selection: Q4X_CPU_ISA must stay opt-in (unset -> avx2 even on an AVX-512 CPU), "avx512" without the
//     ISA must fall back, unknown values give the default, the avx512 tier's quantizers are the avx2 ones, and
//     the single-token avx512 vec_dot must match its rows (nt = 1) -> cpu_isa_from table and dispatch checks.
//  W8 rows longer than the per-call activation-scale table (16384 values) overflow it or skip the fallback ->
//     Q8_0 / Q2_0 rows of 16416 / 16448 values.
//  W7 the CPU lacks the ISA -> the kernel checks print SKIP and the exit code is 77 (selection checks still run).
//
// Exit 0 = pass, 1 = fail, 77 = skip (no AVX-512 set).
// Throughput (not part of CTest): test_quant_cpu_avx512 --bench [--threads 1,6] [--mib 256] [--tokens 1,2,4,8]
// prints JSON lines with weight GB/s per type, tier, thread count and window (weight bytes / time of one window).

#include "quant/cpu/quant_cpu.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace nt::quant;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

struct Rng {   // splitmix64
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return (float)((int32_t)(next() >> 40) - (1 << 23)) * (1.0f / (1 << 23)); }
};

uint16_t rand_half(Rng& g) {   // finite fp16 in about [2^-10, 2^6), random sign
    const uint64_t u = g.next();
    return (uint16_t)((((u >> 8) & 1) << 15) | ((5 + u % 16) << 10) | ((u >> 16) & 0x3ff));
}

int block_values(QType t) { return t == QType::Q8_0 ? QK8_0 : t == QType::Q2_0 ? QK2_0 : QK_K; }

// Random weight row: every bit pattern, then finite fp16 scales and Q8_0 bytes in [-127, 127].
void weight_row(Rng& g, QType t, int n, uint8_t* out) {
    const size_t bytes = row_bytes(t, n), bb = bytes / (size_t)(n / block_values(t));
    for (size_t i = 0; i < bytes; ++i) out[i] = (uint8_t)g.next();
    for (size_t off = 0; off < bytes; off += bb) {
        uint8_t* b = out + off;
        const uint16_t h = rand_half(g);
        if (t == QType::IQ1_M) {   // the fp16 scale is the top nibble of the four 16-bit scale words
            for (int k = 0; k < 4; ++k) b[48 + 2 * k + 1] = (uint8_t)((b[48 + 2 * k + 1] & 0x0f) | (((h >> (4 * k)) & 0xf) << 4));
            continue;
        }
        std::memcpy(b, &h, 2);
        if (t == QType::Q8_0)
            for (int j = 2; j < 34; ++j) if (b[j] == 0x80) b[j] = 0x81;
    }
}

// A quantized activation row from random floats (some rows all zero, some with large outliers).
void act_row(Rng& g, QType wt, int n, int kind, uint8_t* out) {
    std::vector<float> x(n);
    const float sc = kind == 1 ? 0.0f : (float)(1 << (g.next() % 8)) / 16.0f;
    for (int j = 0; j < n; ++j) x[j] = g.uniform() * sc * ((g.next() % 61) == 0 ? 24.0f : 1.0f);
    quantize_row_fn(vec_dot_type(wt), CpuIsa::avx2)(x.data(), out, n);
}

struct TypeCase { const char* name; QType t; int n; };
const TypeCase kTypes[] = {
    {"Q8_0 even", QType::Q8_0, 2560},     {"Q8_0 odd", QType::Q8_0, 2592},      // 80 / 81 blocks
    {"Q2_0 even", QType::Q2_0, 2560},     {"Q2_0 odd", QType::Q2_0, 2624},      // 40 / 41 blocks
    {"Q2_0 down", QType::Q2_0, 640},
    {"Q8_0 long", QType::Q8_0, 16416},    {"Q2_0 long", QType::Q2_0, 16448},    // past the scale table: AVX2 loop
    {"IQ2_XXS", QType::IQ2_XXS, 2560},    {"IQ2_S", QType::IQ2_S, 2560},        {"IQ1_M", QType::IQ1_M, 2560},
};

constexpr int kRowsT = 16, kTokens = 8, kCanary = 4;
constexpr uint32_t kCanaryBits = 0x7fc5a5a5u;   // a NaN payload no kernel writes

// Calls rows on [r0, r0 + nr) x [t0, t0 + k) for each (row split, token split) piece; out rows are padded with
// canaries on both sides.
struct Window {
    int n;
    size_t stride;
    const std::vector<uint8_t>& w;
    const std::vector<std::vector<uint8_t>>& act;
    std::vector<std::vector<float>> out;   // [token][kCanary + kRowsT + kCanary]
    Window(int n_, size_t stride_, const std::vector<uint8_t>& w_, const std::vector<std::vector<uint8_t>>& a)
        : n(n_), stride(stride_), w(w_), act(a), out(kTokens, std::vector<float>(kRowsT + 2 * kCanary)) {
        for (auto& o : out)
            for (float& f : o) std::memcpy(&f, &kCanaryBits, 4);
    }
    void run(VecDotRowsFn fn, int r0, int nr, int t0, int k) {
        const void* a[kTokens];
        float* o[kTokens];
        for (int t = 0; t < k; ++t) {
            a[t] = act[t0 + t].data();
            o[t] = out[t0 + t].data() + kCanary + r0;
        }
        fn(n, w.data() + (size_t)r0 * stride, stride, nr, a, k, o);
    }
};

bool canary_ok(const Window& win, int nt) {
    for (int t = 0; t < kTokens; ++t)
        for (int i = 0; i < kRowsT + 2 * kCanary; ++i) {
            const bool inside = t < nt && i >= kCanary && i < kCanary + kRowsT;
            uint32_t b;
            std::memcpy(&b, &win.out[t][i], 4);
            if (!inside && b != kCanaryBits) return false;
        }
    return true;
}

void run_window_checks(const TypeCase& tc, int idx) {
    const size_t rb = row_bytes(tc.t, tc.n), stride = rb + 64;   // W3: padded stride
    Rng g{0xC0FFEE00ull + (uint64_t)idx};
    std::vector<uint8_t> w(stride * kRowsT, 0xee);
    for (int r = 0; r < kRowsT; ++r) weight_row(g, tc.t, tc.n, w.data() + (size_t)r * stride);
    std::vector<std::vector<uint8_t>> act(kTokens, std::vector<uint8_t>(row_bytes(vec_dot_type(tc.t), tc.n)));
    for (int t = 0; t < kTokens; ++t) act_row(g, tc.t, tc.n, t == 5 ? 1 : 0, act[t].data());

    // Reference: AVX2 single-token vec_dot (the oracle's bits).
    float ref[kTokens][kRowsT];
    const VecDotFn ref_dot = vec_dot_fn(tc.t, CpuIsa::avx2);
    for (int t = 0; t < kTokens; ++t)
        for (int r = 0; r < kRowsT; ++r) ref_dot(tc.n, &ref[t][r], w.data() + (size_t)r * stride, act[t].data());

    const VecDotRowsFn rows = vec_dot_rows_fn(tc.t, CpuIsa::avx512);
    const VecDotFn one = vec_dot_fn(tc.t, CpuIsa::avx512);
    int bad = 0;
    auto compare = [&](const Window& win, int nt, const char* what) {
        int diffs = 0;
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < kRowsT; ++r)
                if (std::memcmp(&win.out[t][kCanary + r], &ref[t][r], 4) != 0) {
                    if (diffs++ == 0)
                        std::printf("FAIL: %s %s: token %d row %d %.9g vs avx2 %.9g\n", tc.name, what, t, r,
                                    win.out[t][kCanary + r], ref[t][r]);
                }
        if (!canary_ok(win, nt)) { std::printf("FAIL: %s %s wrote outside its outputs\n", tc.name, what); ++diffs; }
        bad += diffs != 0;
    };
    // W1, W2, W4: one call per window size 1..8 over all rows.
    for (int nt = 1; nt <= kTokens; ++nt) {
        Window win(tc.n, stride, w, act);
        win.run(rows, 0, kRowsT, 0, nt);
        char what[32];
        std::snprintf(what, sizeof what, "window %d", nt);
        compare(win, nt, what);
    }
    // W2, W3: uneven token splits and row splits of the 8-token window.
    const int tsplits[][4] = {{3, 5, 0, 0}, {1, 7, 0, 0}, {5, 2, 1, 0}, {4, 4, 0, 0}};
    for (const auto& ts : tsplits) {
        Window win(tc.n, stride, w, act);
        for (int t0 = 0, i = 0; i < 4 && ts[i]; t0 += ts[i], ++i) {
            const int rsplit[] = {1, 6, 9};
            for (int r0 = 0, j = 0; j < 3; r0 += rsplit[j], ++j) win.run(rows, r0, rsplit[j], t0, ts[i]);
        }
        char what[48];
        std::snprintf(what, sizeof what, "split %d+%d+%d rows 1+6+9", ts[0], ts[1], ts[2]);
        compare(win, kTokens, what);
    }
    // W6: the single-token entry is the nt = 1 row.
    for (int t = 0; t < kTokens; ++t)
        for (int r = 0; r < kRowsT; ++r) {
            float s;
            one(tc.n, &s, w.data() + (size_t)r * stride, act[t].data());
            if (std::memcmp(&s, &ref[t][r], 4) != 0) {
                std::printf("FAIL: %s vec_dot avx512 token %d row %d\n", tc.name, t, r);
                ++bad;
                t = kTokens;
                break;
            }
        }
    std::printf("%s: %-10s windows 1..%d, 4 token splits x 3 row splits, %d rows\n", bad ? "FAIL" : "ok  ", tc.name,
                kTokens, kRowsT);
    g_fail += bad;
}

// ---- Throughput ----

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::vector<int> parse_list(const char* p) {
    std::vector<int> v;
    while (*p) {
        v.push_back(std::atoi(p));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
    }
    return v;
}

void bench(const std::vector<int>& threads, const std::vector<int>& tokens, size_t mib) {
    struct B { const char* name; QType t; int n; };
    const B types[] = {{"Q8_0", QType::Q8_0, 2560}, {"Q2_0", QType::Q2_0, 640}, {"IQ2_XXS", QType::IQ2_XXS, 2560},
                       {"IQ2_S", QType::IQ2_S, 2560}, {"IQ1_M", QType::IQ1_M, 2560}};
    std::vector<CpuIsa> tiers = {CpuIsa::avx2};
    if (cpu_supports(CpuIsa::avx512)) tiers.push_back(CpuIsa::avx512);
    const int max_t = *std::max_element(tokens.begin(), tokens.end());
    for (const B& b : types) {
        const size_t rb = row_bytes(b.t, b.n);
        const size_t rows = mib * 1024 * 1024 / rb;
        std::vector<uint8_t> w(rows * rb);
        Rng g{0xBE7C4ull};
        for (size_t r = 0; r < 4096 && r < rows; ++r) weight_row(g, b.t, b.n, w.data() + r * rb);
        for (size_t r = 4096; r < rows; ++r) std::memcpy(w.data() + r * rb, w.data() + (r % 4096) * rb, rb);
        std::vector<std::vector<uint8_t>> act(max_t, std::vector<uint8_t>(row_bytes(vec_dot_type(b.t), b.n)));
        for (auto& a : act) act_row(g, b.t, b.n, 0, a.data());
        std::vector<std::vector<float>> out(max_t, std::vector<float>(rows));
        for (CpuIsa isa : tiers) {
            const VecDotRowsFn fn = vec_dot_rows_fn(b.t, isa);
            for (int nt : tokens) {
                const void* a[64];
                float* o[64];
                for (int t = 0; t < nt; ++t) { a[t] = act[t].data(); o[t] = out[t].data(); }
                for (int nth : threads) {
                    std::vector<double> times;
                    for (int pass = 0; pass < 6; ++pass) {
                        const double t0 = now_s();
                        std::vector<std::thread> pool;
                        for (int k = 0; k < nth; ++k) {
                            pool.emplace_back([&, k] {
                                const size_t r0 = rows * k / nth, r1 = rows * (k + 1) / nth;
                                float* ok[64];
                                for (int t = 0; t < nt; ++t) ok[t] = o[t] + r0;
                                fn(b.n, w.data() + r0 * rb, rb, (int)(r1 - r0), a, nt, ok);
                            });
                        }
                        for (auto& th : pool) th.join();
                        if (pass > 0) times.push_back(now_s() - t0);   // pass 0 warms up
                    }
                    std::sort(times.begin(), times.end());
                    const double gb = (double)w.size() / 1e9;
                    std::printf("{\"type\": \"%s\", \"tier\": \"%s\", \"threads\": %d, \"tokens\": %d, \"row\": %d, "
                                "\"weight_mib\": %zu, \"gbps_best\": %.2f, \"gbps_median\": %.2f}\n",
                                b.name, cpu_isa_name(isa), nth, nt, b.n, mib, gb / times.front(),
                                gb / times[times.size() / 2]);
                    std::fflush(stdout);
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::vector<int> threads = {1, 6}, tokens = {1, 2, 4, 8};
    size_t mib = 256;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) do_bench = true;
        else if (!std::strcmp(argv[i], "--mib") && i + 1 < argc) mib = (size_t)std::atol(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = parse_list(argv[++i]);
        else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) {
            tokens = parse_list(argv[++i]);
            for (int& t : tokens) t = std::clamp(t, 1, 64);
        }
    }
    const bool avx512 = cpu_supports(CpuIsa::avx512);
    if (do_bench) {
        if (!cpu_supports(CpuIsa::avx2)) { std::printf("SKIP: bench needs AVX2\n"); return 77; }
        bench(threads, tokens, mib);
        return 0;
    }

    // W6: selection stays opt-in and falls back safely.
    check(cpu_isa_from(nullptr, true, true) == CpuIsa::avx2, "unset Q4X_CPU_ISA is avx2 on an AVX-512 CPU");
    check(cpu_isa_from("", true, true) == CpuIsa::avx2, "empty Q4X_CPU_ISA is avx2");
    check(cpu_isa_from("avx512", true, true) == CpuIsa::avx512, "avx512 when asked and supported");
    check(cpu_isa_from("avx512", true, false) == CpuIsa::avx2, "avx512 without the ISA falls back to avx2");
    check(cpu_isa_from("avx512", false, false) == CpuIsa::generic, "avx512 without AVX2 falls back to generic");
    check(cpu_isa_from("avx2", true, true) == CpuIsa::avx2, "avx2 when asked");
    check(cpu_isa_from("avx2", false, false) == CpuIsa::generic, "avx2 without the ISA falls back to generic");
    check(cpu_isa_from("generic", true, true) == CpuIsa::generic, "generic when asked");
    check(cpu_isa_from("AVX512", true, true) == CpuIsa::avx2, "unknown value gives the default");
    const char* env = std::getenv("Q4X_CPU_ISA");
    check(cpu_isa() == cpu_isa_from(env, cpu_supports(CpuIsa::avx2), avx512), "cpu_isa() follows Q4X_CPU_ISA");
    check(!avx512 || cpu_supports(CpuIsa::avx2), "avx512 tier implies the avx2 tier");
    check(std::strcmp(cpu_isa_name(CpuIsa::avx512), "avx512") == 0, "cpu_isa_name(avx512)");
    for (const TypeCase& tc : kTypes) {
        check(vec_dot_rows_fn(tc.t, CpuIsa::avx512) != nullptr && vec_dot_fn(tc.t, CpuIsa::avx512) != nullptr,
              "avx512 kernels for every expert type");
        check(vec_dot_rows_fn(tc.t, CpuIsa::generic) != nullptr, "generic rows for every expert type");
        const QType at = vec_dot_type(tc.t);
        check(quantize_row_fn(at, CpuIsa::avx512) == quantize_row_fn(at, CpuIsa::avx2), "avx512 uses the avx2 quantizers");
    }
    check(vec_dot_rows_fn(QType::Q8_K, CpuIsa::avx512) == nullptr, "no rows for an activation-only type");
    std::printf("process ISA: %s (Q4X_CPU_ISA=%s), AVX-512 tier %s\n", cpu_isa_name(cpu_isa()), env ? env : "",
                avx512 ? "supported" : "not supported");

    if (!avx512 || !cpu_supports(CpuIsa::avx2)) {
        if (g_fail) { std::printf("test_quant_cpu_avx512: %d FAIL\n", g_fail); return 1; }
        std::printf("SKIP: AVX-512 kernels (CPU lacks AVX-512 F/BW/VL/DQ/VNNI/VBMI/VPOPCNTDQ+BMI2)\n");
        return 77;
    }
    int idx = 0;
    for (const TypeCase& tc : kTypes) run_window_checks(tc, idx++);

    if (g_fail) {
        std::printf("test_quant_cpu_avx512: %d FAIL\n", g_fail);
        return 1;
    }
    std::printf("test_quant_cpu_avx512: PASS\n");
    return 0;
}

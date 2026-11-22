// qwen4exp QSA indexer K22-K23 and pool bookkeeping (DESIGN 5.4). Owner: T1.3b.
//
// Failure modes this test must catch:
//   F1  selection not equal to all cells 0..r while r + 1 <= 2051 (nv <= 512), or still
//       dense at r + 1 = 2052 (off-by-one in the visible-pool count)
//   F2  wrong tail: size not (r + 1) % 4, wrong cells, or tail missing past the dense range
//   F3  pooled key rotated at the wrong position (4j + 3, the token's own position, or 0)
//   F4  pooled key mean/norm wrong: members from the wrong positions, ring not carried
//       across appends, result depending on how the sequence is split into ubatches
//   F5  query norm or rope wrong (per-head norm, position p0 + t)
//   F6  scores wrong: no ReLU, ReLU after the head sum, wrong scale, visible-pool mask
//       off by one, invisible pools not -inf
//   F7  radix top-512 differing from a CPU stable sort (descending score, lower pool
//       index first on ties) on 10K pools: tie groups at the cutoff, all-equal rows,
//       adjacent floats, -0 vs +0, high indices winning
//   F8  cell list not strictly ascending, duplicated cells, wrong n_sel
//   F9  attention over the selected cells differing from a CPU softmax over those cells
//   F10 host bookkeeping (visible pools, tail, new-pool ranges, dense bound) off by one
//   F11 pooled keys not stored the way llama.cpp's F16 indexer cache holds them: raw member
//       keys rounded to F16 before the mean, the pooled key rounded to F16 (T2.2)
//
// Exit 0 pass, 1 fail, 77 skip (no GPU).

#include "model/qwen4exp/q4x_qsa.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

// The HIP Release build compiles this TU's host code with -ffast-math: keep the CPU
// references and signed zeros exact (no reassociation of the rope angle product).
#if defined(__clang__) && !defined(__HIP_DEVICE_COMPILE__)
#pragma float_control(precise, on, push)
#define Q4X_TEST_PRECISE_POP
#endif

using namespace nt::q4x;

namespace {

int g_failures = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

void check(cudaError_t code, const char* where) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(code));
}

template <typename T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { check(cudaMalloc(&p, count * sizeof(T)), "cudaMalloc"); }
    ~Dev() { if (p) (void)cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const std::vector<T>& v) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        check(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return v;
    }
};

template <typename T>
std::vector<T> copy_back(const T* p, size_t count) {
    std::vector<T> v(count);
    check(cudaMemcpy(v.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return v;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return uint32_t(s >> 11);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * float(next() % 1000001) / 1e6f; }
};

// ---------------- CPU references (independent of the library) ----------------

// ggml rms_norm: double sum of squares, float scale (ops.cpp ggml_compute_forward_rms_norm_f32).
void ref_rms(const float* x, int n, float eps, const float* w, float* y) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += double(x[i] * x[i]);
    const float scale = 1.0f / std::sqrt(float(sum / n) + eps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] * scale) * w[i];
}

// ggml NEOX/IMROPE on n_rot dims with all sections at the same position: theta advanced
// by repeated float multiplication (ggml_mrope_cache_init), pairs (k, k + n_rot/2).
void ref_rope(float* x, int64_t pos, int n_rot, float base) {
    const float theta_scale = std::pow(base, -2.0f / float(n_rot));
    const int half = n_rot / 2;
    float theta = float(pos);
    for (int k = 0; k < half; ++k) {
        const float c = std::cos(theta), s = std::sin(theta);
        const float x0 = x[k], x1 = x[k + half];
        x[k] = x0 * c - x1 * s;
        x[k + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

float h16(float x) { return __half2float(__float2half_rn(x)); }

// llama.cpp's indexer cache is F16 (the K cache type): members are read back rounded to F16
// and the pooled key is stored (and read for scoring) as F16. f16_members = false gives the
// F11 mutant (members pooled in f32).
void ref_pool(const QsaShape& s, const std::vector<float>& k_raw, int64_t j, int64_t rope_pos,
              const std::vector<float>& k_norm, float* out, bool f16_members = true) {
    const int d = s.head_dim;
    auto member = [&](int64_t pos, int i) {
        const float v = k_raw[(size_t)pos * d + i];
        return f16_members ? h16(v) : v;
    };
    std::vector<float> mean(d);
    for (int i = 0; i < d; ++i) {
        float acc = member(s.kpool * j, i);
        for (int m = 1; m < s.kpool; ++m) acc += member(s.kpool * j + m, i);
        mean[i] = acc * (1.0f / float(s.kpool));
    }
    ref_rms(mean.data(), d, s.eps, k_norm.data(), out);
    ref_rope(out, rope_pos, s.n_rot, s.rope_theta);
    for (int i = 0; i < d; ++i) out[i] = h16(out[i]);
}

// Stable sort by descending score; the first top_pools entries, ascending, then the tail.
std::vector<int32_t> ref_select(const float* scores, int64_t r, const QsaShape& s) {
    const int64_t nv = (r + 1) / s.kpool;
    const int64_t nt = (r + 1) % s.kpool;
    std::vector<int32_t> pools(nv);
    std::iota(pools.begin(), pools.end(), 0);
    std::stable_sort(pools.begin(), pools.end(),
                     [&](int32_t a, int32_t b) { return scores[a] > scores[b]; });
    pools.resize(std::min<int64_t>(nv, s.top_pools));
    std::sort(pools.begin(), pools.end());
    std::vector<int32_t> cells;
    for (int32_t j : pools)
        for (int m = 0; m < s.kpool; ++m) cells.push_back(j * s.kpool + m);
    for (int64_t p = r - nt + 1; p <= r; ++p) cells.push_back(int32_t(p));
    return cells;
}

// llama.cpp CPU ggml_top_k (ops.cpp ggml_compute_forward_top_k_f32): std::partial_sort of
// indices by data[a] > data[b] over the padded pool row (kpool_pad, -inf padding).
std::vector<int32_t> llama_top_k_set(const float* scores, int64_t nv, int k) {
    const int64_t padded = std::max<int64_t>(64, ((nv + 1 + 63) / 64) * 64);
    std::vector<float> row(padded, -INFINITY);
    std::copy(scores, scores + nv, row.begin());
    std::vector<int32_t> idx(padded);
    std::iota(idx.begin(), idx.end(), 0);
    const int64_t kk = std::min<int64_t>(k, padded);
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                      [&](int32_t a, int32_t b) { return row[a] > row[b]; });
    idx.resize(kk);
    std::sort(idx.begin(), idx.end());
    return idx;
}

uint16_t f16_bits(float f) {
    // Only for values exactly representable as normal f16 or zero (the test's data).
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    if ((u & 0x7fffffffu) == 0) return uint16_t(sign);
    const int exp = int((u >> 23) & 0xff) - 127 + 15;
    if (exp <= 0 || exp >= 31 || (u & 0x1fffu)) throw std::logic_error("value not exact in f16");
    return uint16_t(sign | (uint32_t(exp) << 10) | ((u >> 13) & 0x3ffu));
}

float f16_value(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ffu;
    uint32_t u = sign;
    if (exp != 0) u |= ((exp - 15 + 127) << 23) | (man << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float negative_zero() {
    const uint32_t bits = 0x80000000u;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// ---------------- checks ----------------

void check_bookkeeping(const QsaShape& s) {
    expect(qsa_max_sel(s) == 2051, "max_sel != 2051");
    expect(qsa_is_dense(2050, s) && !qsa_is_dense(2051, s), "dense bound not at r + 1 = 2051");
    expect(qsa_sel_count(2050, s) == 2051 && qsa_sel_count(2051, s) == 2048,
           "sel_count around the dense bound");
    for (int64_t r = 0; r < 5000; ++r) {
        const int64_t nv = qsa_visible_pools(r, 4);
        const int nt = qsa_tail_len(r, 4);
        if (nv != (r + 1) / 4 || nt != (r + 1) % 4 || 4 * nv + nt != r + 1 ||
            qsa_sel_count(r, s) != 4 * std::min<int64_t>(nv, 512) + nt ||
            qsa_is_dense(r, s) != (nv <= 512)) {
            expect(false, "visible/tail/sel_count at r = " + std::to_string(r));
            break;
        }
    }
    // A pool completes when its last member is appended.
    const struct { int64_t p0, n, first, count; } cases[] = {
        {0, 1, 0, 0}, {0, 3, 0, 0}, {0, 4, 0, 1}, {3, 1, 0, 1}, {4, 3, 1, 0}, {5, 7, 1, 2},
        {0, 2051, 0, 512}, {2051, 1, 512, 1}, {6, 64, 1, 16}, {7, 1, 1, 1}, {8, 0, 2, 0}};
    for (const auto& c : cases) {
        const QsaPoolRange got = qsa_new_pools(c.p0, c.n, 4);
        expect(got.first == c.first && got.count == c.count,
               "new_pools(" + std::to_string(c.p0) + ", " + std::to_string(c.n) + ") = [" +
                   std::to_string(got.first) + ", +" + std::to_string(got.count) + ")");
    }
}

// F3, F4: pooled keys against the CPU, rotated at 4j, invariant under ubatch splits.
// Returns the pooled keys (for the score check) through `pooled_out`.
void check_pooled_keys(const QsaShape& s, int64_t n_pos, std::vector<float>& k_raw,
                       std::vector<float>& k_norm, std::vector<float>& pooled_out) {
    const int d = s.head_dim;
    Rng rng(0x5eed0001);
    k_raw.resize((size_t)n_pos * d);
    for (float& v : k_raw) v = rng.uniform(-3.0f, 3.0f);
    k_norm.resize(d);
    for (float& v : k_norm) v = rng.uniform(0.5f, 1.5f);
    Dev<float> raw_d(k_raw.size()), norm_d(d);
    raw_d.put(k_raw);
    norm_d.put(k_norm);

    const int64_t n_pools = n_pos / s.kpool;
    QsaLayerState one;
    qsa_state_alloc(one, s, n_pos + 16);
    launch_qsa_append_keys(s, one, raw_d.p, n_pos, norm_d.p, nullptr);
    check(cudaDeviceSynchronize(), "append single");
    expect(one.n_tokens == n_pos, "append did not advance n_tokens");
    pooled_out = copy_back(one.pooled, (size_t)n_pools * d);

    std::vector<float> ref(d), wrong(d), f32_members(d);
    double worst_ulps = 0, scale = 0, min_gap_wrong = INFINITY;
    int64_t exact = 0, exact_f32_members = 0, not_f16 = 0;
    for (int64_t j = 0; j < n_pools; ++j) {
        ref_pool(s, k_raw, j, s.kpool * j, k_norm, ref.data());
        ref_pool(s, k_raw, j, s.kpool * j, k_norm, f32_members.data(), false);
        double gap_wrong = 0;
        ref_pool(s, k_raw, j, s.kpool * j + s.kpool - 1, k_norm, wrong.data());
        for (int i = 0; i < d; ++i) {
            const float g = pooled_out[(size_t)j * d + i];
            // both sides end in an F16 rounding: a ~1e-7 difference before it may move one ulp
            const double ulp = std::ldexp(1.0, std::ilogb(std::max(std::fabs(ref[i]), 6.1e-5f)) - 10);
            worst_ulps = std::max(worst_ulps, double(std::fabs(g - ref[i])) / ulp);
            scale = std::max(scale, double(std::fabs(ref[i])));
            gap_wrong = std::max(gap_wrong, double(std::fabs(g - wrong[i])));
            exact += g == ref[i];
            exact_f32_members += g == f32_members[i];
            not_f16 += g != h16(g);
        }
        if (j > 0) min_gap_wrong = std::min(min_gap_wrong, gap_wrong);
    }
    const int64_t total = n_pools * d;
    std::printf("pooled keys: %lld pools, max|gpu-cpu| = %.3g f16 ulps (scale %.3g); exact %lld/%lld "
                "(f32-member mutant %lld); non-F16 values %lld; min distance to the rope-at-4j+3 "
                "variant = %.3g\n",
                (long long)n_pools, worst_ulps, scale, (long long)exact, (long long)total,
                (long long)exact_f32_members, (long long)not_f16, min_gap_wrong);
    expect(worst_ulps <= 1.0, "pooled keys differ from CPU (mean, norm, rope at 4j) by > 1 f16 ulp");
    expect(not_f16 == 0, "pooled keys not rounded to F16 (F11)");
    expect(exact >= total * 99 / 100 && exact > exact_f32_members + total / 20,
           "pooled keys do not round their members to F16 (F11)");
    expect(min_gap_wrong > 1e-3 * scale, "pooled keys indistinguishable from rope at 4j+3");

    // Same sequence split into uneven appends, crossing pool boundaries in every phase.
    const int64_t splits[] = {1, 1, 1, 2, 3, 5, 64, 7, 1, 4, 129, 2, 6};
    QsaLayerState parts;
    qsa_state_alloc(parts, s, n_pos + 16);
    int64_t done = 0;
    for (size_t i = 0; done < n_pos; ++i) {
        const int64_t n = std::min<int64_t>(splits[i % (sizeof(splits) / sizeof(splits[0]))],
                                            n_pos - done);
        launch_qsa_append_keys(s, parts, raw_d.p + done * d, n, norm_d.p, nullptr);
        done += n;
    }
    check(cudaDeviceSynchronize(), "append split");
    const std::vector<float> split_pooled = copy_back(parts.pooled, (size_t)n_pools * d);
    expect(parts.n_tokens == n_pos, "split append n_tokens");
    expect(std::memcmp(split_pooled.data(), pooled_out.data(), split_pooled.size() * 4) == 0,
           "pooled keys depend on the ubatch split (ring carry)");
    qsa_state_free(parts);
    qsa_state_free(one);
}

// F5, F6: query norm + rope, then scores against the CPU (double) on the GPU's own inputs.
void check_query_and_scores(const QsaShape& s, const std::vector<float>& pooled, int64_t n_pools) {
    const int d = s.head_dim, h = s.n_head;
    const int64_t p0 = s.kpool * n_pools - 7, T = 7;   // ranks with nv = n_pools-2 .. n_pools-1
    Rng rng(0x5eed0002);
    std::vector<float> q_raw((size_t)T * h * d), q_norm(d);
    for (float& v : q_raw) v = rng.uniform(-2.0f, 2.0f);
    for (float& v : q_norm) v = rng.uniform(0.5f, 1.5f);
    Dev<float> q_d(q_raw.size()), qn_d(d), pooled_d(pooled.size());
    q_d.put(q_raw);
    qn_d.put(q_norm);
    pooled_d.put(pooled);
    launch_qsa_query(s, q_d.p, p0, T, qn_d.p, nullptr);
    check(cudaDeviceSynchronize(), "query");
    const std::vector<float> q = q_d.get(q_raw.size());

    double worst = 0, scale = 0;
    std::vector<float> ref(d);
    for (int64_t t = 0; t < T; ++t)
        for (int hh = 0; hh < h; ++hh) {
            const float* x = &q_raw[((size_t)t * h + hh) * d];
            ref_rms(x, d, s.eps, q_norm.data(), ref.data());
            ref_rope(ref.data(), p0 + t, s.n_rot, s.rope_theta);
            for (int i = 0; i < d; ++i) {
                worst = std::max(worst, double(std::fabs(q[((size_t)t * h + hh) * d + i] - ref[i])));
                scale = std::max(scale, double(std::fabs(ref[i])));
            }
        }
    std::printf("indexer q: max|gpu-cpu| = %.3g (scale %.3g)\n", worst, scale);
    expect(worst <= 1e-5 * scale, "indexer q norm/rope differs from CPU");

    const int64_t stride = n_pools + 3;
    Dev<float> sc_d((size_t)T * stride);
    launch_qsa_scores(s, q_d.p, pooled_d.p, p0, T, stride, sc_d.p, nullptr);
    check(cudaDeviceSynchronize(), "scores");
    const std::vector<float> sc = sc_d.get((size_t)T * stride);
    const double w = 1.0 / std::sqrt(double(d));
    double worst_rel = 0;
    int bad_mask = 0, zero_scores = 0;
    for (int64_t t = 0; t < T; ++t) {
        const int64_t nv = (p0 + t + 1) / s.kpool;
        for (int64_t j = 0; j < stride; ++j) {
            const float g = sc[(size_t)t * stride + j];
            if (j >= nv) {
                if (!(std::isinf(g) && g < 0)) ++bad_mask;
                continue;
            }
            double ref_s = 0, mag = 0;
            for (int hh = 0; hh < h; ++hh) {
                double dot = 0, m = 0;
                for (int i = 0; i < d; ++i) {
                    const double a = q[((size_t)t * h + hh) * d + i], b = pooled[(size_t)j * d + i];
                    dot += a * b;
                    m += std::fabs(a * b);
                }
                ref_s += std::max(dot, 0.0) * w;
                mag += m * w;
            }
            if (ref_s == 0) ++zero_scores;
            worst_rel = std::max(worst_rel, std::fabs(g - ref_s) / (mag + 1e-30));
        }
    }
    std::printf("scores: max |gpu-cpu| / sum|q*k| = %.3g, %d zero (all-ReLU) scores, "
                "%d masked cells not -inf\n", worst_rel, zero_scores, bad_mask);
    expect(worst_rel <= 1e-6, "scores differ from CPU relu-sum");
    expect(bad_mask == 0, "invisible pools not -inf");
}

bool same_list(const int32_t* got, int32_t n, const std::vector<int32_t>& want) {
    return size_t(n) == want.size() && std::equal(want.begin(), want.end(), got);
}

bool strictly_ascending(const int32_t* c, int32_t n) {
    for (int32_t i = 1; i < n; ++i)
        if (c[i] <= c[i - 1]) return false;
    return true;
}

// F1, F8: every rank below the bound selects all cells; the first ranks past it do not.
void check_dense_equivalence(const QsaShape& s) {
    const int64_t T = 2055;   // ranks 0 .. 2054: dense up to 2050, then top-512 + tail
    const int64_t stride = (T + 1) / s.kpool;
    const int sel_stride = qsa_max_sel(s);
    Rng rng(0x5eed0003);
    std::vector<float> sc((size_t)T * stride);
    for (float& v : sc) v = rng.uniform(0.0f, 10.0f);
    Dev<float> sc_d(sc.size());
    sc_d.put(sc);
    Dev<int32_t> cells_d((size_t)T * sel_stride), n_d(T);
    launch_qsa_select(s, sc_d.p, stride, 0, T, cells_d.p, sel_stride, n_d.p, nullptr);
    check(cudaDeviceSynchronize(), "select dense");
    const std::vector<int32_t> cells = cells_d.get((size_t)T * sel_stride), n = n_d.get(T);
    int dense_bad = 0;
    for (int64_t r = 0; r <= 2050; ++r) {
        const int32_t* c = &cells[(size_t)r * sel_stride];
        bool ok = n[r] == r + 1;
        for (int64_t i = 0; ok && i <= r; ++i) ok = c[i] == i;
        if (!ok && dense_bad++ < 3) std::printf("  rank %lld: n_sel %d\n", (long long)r, n[r]);
    }
    expect(dense_bad == 0, "selection != all cells for r + 1 <= 2051 (" +
                               std::to_string(dense_bad) + " ranks)");
    for (int64_t r = 2051; r < T; ++r) {
        const std::vector<int32_t> want = ref_select(&sc[(size_t)r * stride], r, s);
        const int32_t* c = &cells[(size_t)r * sel_stride];
        expect(int64_t(want.size()) == 2048 + (r + 1) % 4, "ref size past the bound");
        expect(same_list(c, n[r], want), "rank " + std::to_string(r) + " past the bound");
    }
}

// F2, F7, F8: 10K-pool rows with tie patterns; tails 1, 2, 3, 0, ... ; R5 overlap.
void check_radix_ties(const QsaShape& s, std::vector<int32_t>& row_cells, int64_t& row_r,
                      double& select_us) {
    const int64_t p0 = 40000, T = 9;   // nv = 10000 .. 10002, tails 1, 2, 3, 0, 1, ...
    const int64_t stride = (p0 + T) / s.kpool + 1;
    const int sel_stride = qsa_max_sel(s);
    Rng rng(0x5eed0004);
    std::vector<float> sc((size_t)T * stride, -INFINITY);
    const char* names[T] = {"all zero",          "300 positive + zeros",  "17 levels",
                            "distinct",          "+0/-0 mixed + 200 pos", "adjacent floats",
                            "all 3.5",           "rising with index",     "rising + tie block"};
    for (int64_t t = 0; t < T; ++t) {
        const int64_t nv = (p0 + t + 1) / s.kpool;
        float* row = &sc[(size_t)t * stride];
        for (int64_t j = 0; j < nv; ++j) {
            float v = 0;
            switch (t) {
            case 0: v = 0.0f; break;
            case 1: v = (rng.next() % 33 == 0) ? rng.uniform(0.1f, 5.0f) : 0.0f; break;
            case 2: v = 0.25f * float(rng.next() % 17); break;
            case 3: v = rng.uniform(0.0f, 100.0f) + float(j) * 1e-7f; break;
            case 4: v = (rng.next() % 50 == 0) ? rng.uniform(0.1f, 5.0f)
                                              : ((rng.next() & 1) ? negative_zero() : 0.0f); break;
            case 5: {
                const uint32_t k = rng.next() % 3;
                v = k == 1 ? 1.0f : std::nextafter(1.0f, k == 0 ? 0.0f : 2.0f);
            } break;
            case 6: v = 3.5f; break;
            case 7: v = float(j) * 1e-3f; break;
            case 8: v = j >= nv - 300 ? 9.0f : (j % 7 == 0 ? 9.0f : float(j % 5)); break;
            }
            row[j] = v;
        }
    }
    Dev<float> sc_d(sc.size());
    sc_d.put(sc);
    Dev<int32_t> cells_d((size_t)T * sel_stride), n_d(T);
    launch_qsa_select(s, sc_d.p, stride, p0, T, cells_d.p, sel_stride, n_d.p, nullptr);
    check(cudaDeviceSynchronize(), "select ties");
    const std::vector<int32_t> cells = cells_d.get((size_t)T * sel_stride), n = n_d.get(T);

    std::vector<int32_t> lib;
    for (int64_t t = 0; t < T; ++t) {
        const int64_t r = p0 + t;
        const int nt = int((r + 1) % s.kpool);
        const float* row = &sc[(size_t)t * stride];
        const int32_t* c = &cells[(size_t)t * sel_stride];
        const std::vector<int32_t> want = ref_select(row, r, s);
        expect(same_list(c, n[t], want), std::string("radix top-512 vs stable sort: ") + names[t]);
        expect(strictly_ascending(c, n[t]), std::string("cells not ascending: ") + names[t]);
        expect(n[t] == 2048 + nt, "n_sel != 2048 + tail at r = " + std::to_string(r));
        bool tail_ok = n[t] >= nt;
        for (int k = 0; tail_ok && k < nt; ++k) tail_ok = c[n[t] - nt + k] == r - nt + 1 + k;
        expect(tail_ok, "tail cells at r = " + std::to_string(r) + " (size " + std::to_string(nt) + ")");
        qsa_select_reference(row, r, s, lib);
        expect(lib == want, std::string("qsa_select_reference vs test reference: ") + names[t]);

        // R5: which pools llama.cpp's CPU top_k (std::partial_sort) keeps on the same row.
        const int64_t nv = (r + 1) / s.kpool;
        const std::vector<int32_t> llama = llama_top_k_set(row, nv, s.top_pools);
        std::vector<int32_t> ours;
        for (size_t i = 0; i + nt < want.size(); i += s.kpool) ours.push_back(want[i] / s.kpool);
        std::vector<int32_t> common;
        std::set_intersection(ours.begin(), ours.end(), llama.begin(), llama.end(),
                              std::back_inserter(common));
        std::printf("R5 %-22s tail %d: llama.cpp CPU partial_sort keeps %zu/%zu of our pools\n",
                    names[t], nt, common.size(), ours.size());
    }
    row_cells.assign(&cells[2 * sel_stride], &cells[2 * sel_stride] + n[2]);
    row_r = p0 + 2;

    // Decode cost of one 10K-pool row (best of 20).
    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "event");
    check(cudaEventCreate(&b), "event");
    float best = INFINITY;
    for (int i = 0; i < 20; ++i) {
        check(cudaEventRecord(a), "record");
        launch_qsa_select(s, sc_d.p + 3 * stride, stride, p0 + 3, 1, cells_d.p, sel_stride, n_d.p,
                          nullptr);
        check(cudaEventRecord(b), "record");
        check(cudaEventSynchronize(b), "sync");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, a, b), "elapsed");
        best = std::min(best, ms);
    }
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
    select_us = best * 1000.0;
    std::printf("select one row, 10002 pools: %.1f us\n", select_us);
}

// F7 beyond the kernel's 10240-pool shared-memory key cache (keys read from global),
// plus the decode cost of K22c and K23 at 16K pools (a 64K-token context).
void check_long_rows(const QsaShape& s, double& scores_us, double& select_us) {
    const int64_t p0 = 4 * 16000 - 1, T = 3;   // nv = 16000, 16000, 16000; tails 0, 1, 2
    const int64_t stride = (p0 + T) / s.kpool;
    const int sel_stride = qsa_max_sel(s);
    Rng rng(0x5eed0006);
    std::vector<float> sc((size_t)T * stride);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t j = 0; j < stride; ++j) {
            float& v = sc[(size_t)t * stride + j];
            v = t == 0 ? ((rng.next() % 40 == 0) ? rng.uniform(0.1f, 5.0f) : 0.0f)
              : t == 1 ? 0.25f * float(rng.next() % 9) : 0.0f;
        }
    Dev<float> sc_d(sc.size());
    sc_d.put(sc);
    Dev<int32_t> cells_d((size_t)T * sel_stride), n_d(T);
    launch_qsa_select(s, sc_d.p, stride, p0, T, cells_d.p, sel_stride, n_d.p, nullptr);
    check(cudaDeviceSynchronize(), "select long");
    const std::vector<int32_t> cells = cells_d.get((size_t)T * sel_stride), n = n_d.get(T);
    const char* names[T] = {"16K: 400 positive + zeros", "16K: 9 levels", "16K: all zero"};
    for (int64_t t = 0; t < T; ++t) {
        const std::vector<int32_t> want = ref_select(&sc[(size_t)t * stride], p0 + t, s);
        expect(same_list(&cells[(size_t)t * sel_stride], n[t], want),
               std::string("radix top-512 vs stable sort: ") + names[t]);
    }

    // Decode timings, best of 20: scores of one token over 16000 pools, then its select.
    std::vector<float> pooled((size_t)stride * s.head_dim), q((size_t)s.n_head * s.head_dim);
    for (float& v : pooled) v = rng.uniform(-1.0f, 1.0f);
    for (float& v : q) v = rng.uniform(-1.0f, 1.0f);
    Dev<float> pooled_d(pooled.size()), q_d(q.size()), one_d(stride);
    pooled_d.put(pooled);
    q_d.put(q);
    cudaEvent_t a, b;
    check(cudaEventCreate(&a), "event");
    check(cudaEventCreate(&b), "event");
    auto best_of = [&](auto&& fn) {
        float best = INFINITY;
        for (int i = 0; i < 20; ++i) {
            check(cudaEventRecord(a), "record");
            fn();
            check(cudaEventRecord(b), "record");
            check(cudaEventSynchronize(b), "sync");
            float ms = 0;
            check(cudaEventElapsedTime(&ms, a, b), "elapsed");
            best = std::min(best, ms);
        }
        return double(best) * 1000.0;
    };
    scores_us = best_of([&] {
        launch_qsa_scores(s, q_d.p, pooled_d.p, p0, 1, stride, one_d.p, nullptr);
    });
    select_us = best_of([&] {
        launch_qsa_select(s, one_d.p, stride, p0, 1, cells_d.p, sel_stride, n_d.p, nullptr);
    });
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
    std::printf("decode at 16000 pools: scores %.1f us, select %.1f us\n", scores_us, select_us);
}

// F9: attention over the selected cells against a CPU softmax over the same cells.
void check_attention(const std::vector<int32_t>& sel, int64_t r, const QsaShape& s) {
    const int n_q = 24, n_kv = 2, d = 256;
    const int64_t n_pos = r + 1;
    Rng rng(0x5eed0005);
    std::vector<uint16_t> k((size_t)n_pos * n_kv * d), v(k.size());
    std::vector<float> kf(k.size()), vf(k.size());
    for (size_t i = 0; i < k.size(); ++i) {
        kf[i] = float(int(rng.next() % 513) - 256) / 256.0f;
        vf[i] = float(int(rng.next() % 513) - 256) / 256.0f;
        k[i] = f16_bits(kf[i]);
        v[i] = f16_bits(vf[i]);
        if (f16_value(k[i]) != kf[i]) throw std::logic_error("f16 round trip");
    }
    std::vector<float> q((size_t)n_q * d);
    for (float& x : q) x = rng.uniform(-3.0f, 3.0f);
    Dev<uint16_t> k_d(k.size()), v_d(v.size());
    Dev<float> q_d(q.size()), o_d(q.size());
    k_d.put(k);
    v_d.put(v);
    q_d.put(q);
    const float scale = 1.0f / 16.0f;

    auto cpu_attention = [&](const std::vector<int32_t>& cl) {
        std::vector<double> ref((size_t)n_q * d, 0.0);
        for (int h = 0; h < n_q; ++h) {
            const int g = h / (n_q / n_kv);
            std::vector<double> sc(cl.size());
            double mx = -INFINITY;
            for (size_t i = 0; i < cl.size(); ++i) {
                double dot = 0;
                for (int e = 0; e < d; ++e)
                    dot += double(q[(size_t)h * d + e]) * kf[((size_t)cl[i] * n_kv + g) * d + e];
                sc[i] = dot * scale;
                mx = std::max(mx, sc[i]);
            }
            double sum = 0;
            for (double& x : sc) sum += (x = std::exp(x - mx));
            for (int e = 0; e < d; ++e) {
                double acc = 0;
                for (size_t i = 0; i < cl.size(); ++i)
                    acc += sc[i] * vf[((size_t)cl[i] * n_kv + g) * d + e];
                ref[(size_t)h * d + e] = acc / sum;
            }
        }
        return ref;
    };

    // The K23 list of a 10K-pool row, and the dense list at the bound (r + 1 = 2051).
    std::vector<int32_t> dense(2051);
    std::iota(dense.begin(), dense.end(), 0);
    const std::vector<int32_t>* lists[2] = {&sel, &dense};
    const char* names[2] = {"QSA selection", "dense 0..2050"};
    std::vector<double> sel_ref;
    for (int li = 0; li < 2; ++li) {
        const std::vector<int32_t>& cl = *lists[li];
        Dev<int32_t> c_d(cl.size()), n_d(1);
        c_d.put(cl);
        n_d.put(std::vector<int32_t>{int32_t(cl.size())});
        launch_qsa_attention_decode(q_d.p, k_d.p, v_d.p, n_q, n_kv, d, c_d.p, n_d.p,
                                    qsa_max_sel(s), scale, o_d.p, nullptr);
        check(cudaDeviceSynchronize(), "attention");
        const std::vector<float> o = o_d.get(q.size());
        const std::vector<double> ref = cpu_attention(cl);
        double worst = 0, ref_scale = 0, err2 = 0, ref2 = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            worst = std::max(worst, std::fabs(o[i] - ref[i]));
            ref_scale = std::max(ref_scale, std::fabs(ref[i]));
            err2 += (o[i] - ref[i]) * (o[i] - ref[i]);
            ref2 += ref[i] * ref[i];
        }
        const double rel_l2 = std::sqrt(err2 / ref2);
        std::printf("attention over %s (%zu cells): rel-L2 %.3g, max-abs %.3g (scale %.3g)\n",
                    names[li], cl.size(), rel_l2, worst, ref_scale);
        expect(rel_l2 <= 1e-5 && worst <= 1e-5 * ref_scale,
               std::string("attention vs CPU softmax: ") + names[li]);
        if (li == 0) sel_ref = ref;
    }
    // The comparison can see one wrong pool: swap the first selected pool for an
    // unselected one and the CPU output must move by far more than the tolerance.
    std::vector<int32_t> wrong = sel;
    int32_t spare = 0;
    while (std::binary_search(sel.begin(), sel.end(), spare * s.kpool)) ++spare;
    for (int m = 0; m < s.kpool; ++m) wrong[m] = spare * s.kpool + m;
    const std::vector<double> wrong_ref = cpu_attention(wrong);
    double gap = 0, sel_scale = 0;
    for (size_t i = 0; i < sel_ref.size(); ++i) {
        gap = std::max(gap, std::fabs(sel_ref[i] - wrong_ref[i]));
        sel_scale = std::max(sel_scale, std::fabs(sel_ref[i]));
    }
    std::printf("attention: one wrong pool moves the output by max-abs %.3g (%.0fx the tolerance)\n",
                gap, gap / (1e-5 * sel_scale));
    expect(gap > 100 * 1e-5 * sel_scale, "attention check insensitive to one wrong pool");
    (void)n_pos;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    try {
        const QsaShape s;
        check_bookkeeping(s);

        std::vector<float> k_raw, k_norm, pooled;
        const int64_t n_pos = 4 * 300 + 3;
        check_pooled_keys(s, n_pos, k_raw, k_norm, pooled);
        check_query_and_scores(s, pooled, n_pos / 4);

        check_dense_equivalence(s);

        std::vector<int32_t> sel;
        int64_t r = 0;
        double select_us = 0;
        check_radix_ties(s, sel, r, select_us);
        double long_scores_us = 0, long_select_us = 0;
        check_long_rows(s, long_scores_us, long_select_us);
        check_attention(sel, r, s);
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    if (g_failures) {
        std::printf("test_q4x_qsa: %d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_q4x_qsa: PASS");
    return 0;
}

#ifdef Q4X_TEST_PRECISE_POP
#pragma float_control(pop)
#endif

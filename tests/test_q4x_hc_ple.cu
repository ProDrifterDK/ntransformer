// qwen4exp hyper-connection and PLE kernels K9-K11, K24, host n-gram hash
// (DESIGN 5.4). Owner: T1.2.
//
// Failure modes this test must catch:
//   Hash (host, vectors from the independent tests/data/q4x_ple_hash.py):
//   - u64 products computed in a narrower or signed type (the wrap is lost)
//   - EOS inside the window not cutting the older context, or cutting the token's own context
//   - a missing predecessor (sequence start) not reading as EOS
//   - heads of the n = 2 and n = 3 orders swapped, or offset added before the modulo
//   - ubatch boundaries changing the rows (PleHasher losing its tail)
//   - params that do not fit the int32 row index accepted
//   HC (K9-K11, against a double-precision CPU reference):
//   - RMS taken over the whole 10240 row instead of per stream, or gamma indexed per i only
//   - the 1/hc scale applied after silu, or not applied to inject
//   - merged down|inject and separate down + inject giving different results
//   - sigmoid gate replaced by silu, or the stream mean missing 1/hc
//   - combine weight sigmoid instead of 2*sigmoid, or inject indexed by i instead of s
//   PLE (K24):
//   - Q8_0 rows dequantized with the wrong block stride or head order
//   - key/query norms crossed, or the dot not scaled by 1/sqrt(n_embd)
//   - the signed square root gate wrong at s = 0 (must be exactly 0.5), missing the 1e-6
//     clamp, or losing the sign
//   - conv dilation 1 instead of ngram size, taps reversed, or kernel weights read [c][k]
//     with the wrong stride
//   - conv history lost or misaligned across ubatch boundaries (chunked != single shot)
//   - conv state storing post-conv or un-normalized values
//
// Exit 0 = all pass, 1 = a check failed, 77 = no GPU (the host hash checks still run).

#include "model/qwen4exp/q4x_hc.h"
#include "model/qwen4exp/q4x_moe.h"
#include "model/qwen4exp/q4x_ple.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct HashParamVec {
    int ngram;
    int hpn;
    int64_t eos;
    uint64_t mult[8];
    uint64_t vocab[64];
    uint64_t offset[64];
};
struct HashCaseVec {
    const char* name;
    int set;
    int32_t prev[8];
    int n_tokens;
    int tok_off;
    int row_off;
};
#include "data/q4x_ple_hash_vectors.inc"

int g_failures = 0;

#define EXPECT(cond, ...)                                       \
    do {                                                        \
        if (!(cond)) {                                          \
            ++g_failures;                                       \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);    \
            std::printf(__VA_ARGS__);                           \
            std::printf("\n");                                  \
        }                                                       \
    } while (0)

void check(cudaError_t code, const char* what) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(code));
}

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t bytes) { check(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~DevBuf() { if (p) (void)cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    float* f() const { return static_cast<float*>(p); }
    uint8_t* u8() const { return static_cast<uint8_t*>(p); }
};

template <class T>
void upload(const DevBuf& d, const std::vector<T>& h) {
    check(cudaMemcpy(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
}
template <class T>
std::vector<T> download(const void* d, size_t n) {
    std::vector<T> h(n);
    check(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

// ---------------------------------------------------------------------------------------------
// Deterministic random data and Q8_0 helpers
// ---------------------------------------------------------------------------------------------

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (uint32_t)(s >> 16);
    }
    float uniform() { return (next() & 0xFFFFFF) / float(0x1000000) * 2.0f - 1.0f; }  // [-1, 1)
};

// fp16 scale built from bits so host decode is exact without fp16 intrinsics.
float half_bits_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = std::ldexp(1.0f + m / 1024.0f, e - 15);
    return (h & 0x8000) ? -v : v;
}

// Q8_0 matrix rows x cols with per-element magnitude about target / sqrt(cols).
std::vector<uint8_t> make_q8(int rows, int cols, Rng& rng, float target) {
    const int nb = cols / 32;
    std::vector<uint8_t> w((size_t)rows * nb * 34);
    const float want = target / (64.0f * std::sqrt((float)cols));
    const int e = (int)std::floor(std::log2(want));
    for (size_t b = 0; b < (size_t)rows * nb; ++b) {
        const uint16_t m = rng.next() & 1023;
        const uint16_t h = (uint16_t)(((e + 15) << 10) | m);
        std::memcpy(&w[b * 34], &h, 2);
        for (int i = 0; i < 32; ++i) w[b * 34 + 2 + i] = (uint8_t)(int8_t)((int)(rng.next() % 255) - 127);
    }
    return w;
}

std::vector<float> dequant_q8(const std::vector<uint8_t>& w, int rows, int cols) {
    const int nb = cols / 32;
    std::vector<float> out((size_t)rows * cols);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = &w[((size_t)r * nb + b) * 34];
            uint16_t h; std::memcpy(&h, blk, 2);
            const float d = half_bits_to_float(h);
            for (int i = 0; i < 32; ++i)
                out[(size_t)r * cols + b * 32 + i] = (float)(int8_t)blk[2 + i] * d;
        }
    return out;
}

std::vector<double> gemv_ref(const std::vector<float>& W, int rows, int cols, const double* x) {
    std::vector<double> y(rows);
    for (int r = 0; r < rows; ++r) {
        double acc = 0;
        const float* wr = &W[(size_t)r * cols];
        for (int c = 0; c < cols; ++c) acc += (double)wr[c] * x[c];
        y[r] = acc;
    }
    return y;
}

double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x / (1.0 + std::exp(-x)); }

// rms-normalize x[n] in double, times gamma.
void rms_ref(const double* x, const float* g, double* y, int n, double eps) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    const double sc = 1.0 / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * sc * g[i];
}

struct Err {
    double max_abs = 0, max_ref = 0, rel_l2 = 0;
};
template <class A, class B>
Err compare(const A& got, const B& ref, size_t n) {
    Err e;
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double)got[i] - (double)ref[i];
        e.max_abs = std::max(e.max_abs, std::fabs(d));
        e.max_ref = std::max(e.max_ref, std::fabs((double)ref[i]));
        num += d * d;
        den += (double)ref[i] * ref[i];
        if (!std::isfinite((double)got[i])) e.max_abs = INFINITY;
    }
    e.rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return e;
}

void expect_close(const char* what, const Err& e, double rel_tol, double abs_frac) {
    std::printf("  %-28s rel_l2 %.3e  max_abs %.3e  (max|ref| %.3e)\n", what, e.rel_l2,
                e.max_abs, e.max_ref);
    EXPECT(e.rel_l2 <= rel_tol && e.max_abs <= abs_frac * std::max(e.max_ref, 1e-30),
           "%s: rel_l2 %.3e (tol %.1e) max_abs %.3e (tol %.3e)", what, e.rel_l2, rel_tol,
           e.max_abs, abs_frac * e.max_ref);
}

// ---------------------------------------------------------------------------------------------
// 1. PLE hash against the Python vectors
// ---------------------------------------------------------------------------------------------

nt::q4x::PleHashParams params_of(const HashParamVec& v) {
    nt::q4x::PleHashParams p;
    p.ngram = v.ngram;
    p.heads_per_ngram = v.hpn;
    p.eos = v.eos;
    for (int i = 0; i < v.ngram; ++i) p.multipliers[i] = v.mult[i];
    for (int h = 0; h < p.n_heads(); ++h) { p.vocab[h] = v.vocab[h]; p.offset[h] = v.offset[h]; }
    return p;
}

void test_hash() {
    std::printf("[hash] %zu cases from tests/data/q4x_ple_hash.py\n",
                sizeof(kHashCases) / sizeof(kHashCases[0]));
    size_t rows_checked = 0;
    for (const HashCaseVec& c : kHashCases) {
        const nt::q4x::PleHashParams p = params_of(kHashParamSets[c.set]);
        std::string err;
        EXPECT(nt::q4x::ple_hash_params_valid(p, err), "%s: params rejected: %s", c.name, err.c_str());
        const int nh = p.n_heads();
        const int32_t* toks = &kHashTokens[c.tok_off];
        const int32_t* want = &kHashRows[c.row_off];

        std::vector<int32_t> got((size_t)c.n_tokens * nh, -7);
        nt::q4x::ple_hash_rows(p, c.prev, toks, c.n_tokens, got.data());
        int bad = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != want[i]) {
                if (bad++ == 0)
                    std::printf("  %s: first mismatch token %zu head %zu: got %d want %d\n", c.name,
                                i / nh, i % nh, got[i], want[i]);
            }
        }
        EXPECT(bad == 0, "%s: %d of %zu rows differ from the Python vectors", c.name, bad, got.size());
        rows_checked += got.size();

        // Sequence-start cases also go through PleHasher in every chunking.
        bool starts_seq = true;
        for (int i = 0; i < p.n_prev(); ++i) starts_seq &= c.prev[i] < 0;
        if (!starts_seq) continue;
        for (int cs : {1, 2, 3, 5, c.n_tokens}) {
            nt::q4x::PleHasher hasher(p);
            hasher.reset();
            std::vector<int32_t> chunked((size_t)c.n_tokens * nh, -7);
            for (int t0 = 0; t0 < c.n_tokens; t0 += cs) {
                const int n = std::min(cs, c.n_tokens - t0);
                hasher.hash(toks + t0, n, &chunked[(size_t)t0 * nh]);
            }
            EXPECT(std::memcmp(chunked.data(), want, chunked.size() * 4) == 0,
                   "%s: PleHasher with chunk %d differs from the vectors", c.name, cs);
        }
        // reset() really forgets the previous sequence.
        nt::q4x::PleHasher hasher(p);
        std::vector<int32_t> junk((size_t)3 * nh), again((size_t)c.n_tokens * nh);
        const int32_t noise[3] = {11, 12, 13};
        hasher.hash(noise, 3, junk.data());
        hasher.reset();
        hasher.hash(toks, c.n_tokens, again.data());
        EXPECT(std::memcmp(again.data(), got.data(), again.size() * 4) == 0,
               "%s: PleHasher::reset kept the previous tail", c.name);
    }
    std::printf("  %zu hash rows compared\n", rows_checked);

    // Loader invariants.
    nt::q4x::PleHashParams p = params_of(kHashParamSets[0]);
    std::string err;
    nt::q4x::PleHashParams bad = p;
    bad.vocab[3] = 0;
    EXPECT(!nt::q4x::ple_hash_params_valid(bad, err), "vocab 0 accepted");
    bad = p;
    bad.offset[15] = 0x7FFFFFFFull - bad.vocab[15] + 1;
    EXPECT(!nt::q4x::ple_hash_params_valid(bad, err), "row range past INT32_MAX accepted");
    bad = p;
    bad.ngram = 1;
    EXPECT(!nt::q4x::ple_hash_params_valid(bad, err), "ngram 1 accepted");
    bad = p;
    bad.ngram = 9;
    EXPECT(!nt::q4x::ple_hash_params_valid(bad, err), "ngram 9 accepted");
}

// ---------------------------------------------------------------------------------------------
// 2. HC mix, combine, init
// ---------------------------------------------------------------------------------------------

struct HcRef {
    std::vector<double> xn, gate, mixed, inject;
};

HcRef hc_mix_ref(const std::vector<float>& X, const std::vector<float>& norm,
                 const std::vector<float>& Wdown, const std::vector<float>& Winj,
                 const std::vector<float>& Wup, const nt::q4x::HcDims& d, int T) {
    const int n = d.n_embd, hc = d.hc, lr = d.low_rank, hd = hc * n;
    HcRef r;
    r.xn.resize((size_t)T * hd);
    r.gate.resize((size_t)T * hd);
    r.mixed.resize((size_t)T * n);
    r.inject.resize((size_t)T * hc);
    std::vector<double> xs(n);
    for (int t = 0; t < T; ++t) {
        double* xn = &r.xn[(size_t)t * hd];
        for (int s = 0; s < hc; ++s) {
            for (int i = 0; i < n; ++i) xs[i] = X[((size_t)t * hc + s) * n + i];
            rms_ref(xs.data(), &norm[(size_t)s * n], xn + (size_t)s * n, n, d.eps);
        }
        std::vector<double> lo = gemv_ref(Wdown, lr, hd, xn);
        for (double& v : lo) v = silu(v / hc);
        if (!Winj.empty()) {
            std::vector<double> inj = gemv_ref(Winj, hc, hd, xn);
            for (int s = 0; s < hc; ++s) r.inject[(size_t)t * hc + s] = inj[s] / hc;
        }
        std::vector<double> g = gemv_ref(Wup, hd, lr, lo.data());
        std::copy(g.begin(), g.end(), r.gate.begin() + (size_t)t * hd);
        for (int i = 0; i < n; ++i) {
            double acc = 0;
            for (int s = 0; s < hc; ++s) acc += xn[(size_t)s * n + i] * sigm(g[(size_t)s * n + i]);
            r.mixed[(size_t)t * n + i] = acc / hc;
        }
    }
    return r;
}

void test_hc() {
    nt::q4x::HcDims d;  // 2560, 4, 320, 1e-6: the real shapes
    const int T = 3, n = d.n_embd, hc = d.hc, lr = d.low_rank, hd = hc * n;
    std::printf("[hc] n_embd %d hc %d low_rank %d T %d\n", n, hc, lr, T);
    Rng rng(0xC0FFEE);
    std::vector<float> X((size_t)T * hd), norm(hd);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < hc; ++s)
            for (int i = 0; i < n; ++i)  // distinct scale and offset per stream
                X[((size_t)t * hc + s) * n + i] = (0.5f + s) * rng.uniform() + 0.1f * (s - 1.5f);
    for (int i = 0; i < hd; ++i) norm[i] = 1.0f + 0.25f * rng.uniform();
    const auto qdown = make_q8(lr, hd, rng, 3.0f), qinj = make_q8(hc, hd, rng, 3.0f);
    const auto qup = make_q8(hd, lr, rng, 6.0f);
    std::vector<uint8_t> qdi(qdown);
    qdi.insert(qdi.end(), qinj.begin(), qinj.end());
    const auto Wdown = dequant_q8(qdown, lr, hd), Winj = dequant_q8(qinj, hc, hd);
    const auto Wup = dequant_q8(qup, hd, lr);

    DevBuf dX(X.size() * 4), dnorm(hd * 4), ddown(qdown.size()), dinj(qinj.size()),
        ddi(qdi.size()), dup(qup.size());
    upload(dX, X); upload(dnorm, norm); upload(ddown, qdown); upload(dinj, qinj);
    upload(ddi, qdi); upload(dup, qup);
    DevBuf dscr(nt::q4x::hc_mix_scratch_floats(d, T) * 4), dmixed((size_t)T * n * 4),
        dinject((size_t)T * hc * 4);
    const nt::q4x::HcMixScratch scr = nt::q4x::hc_mix_scratch_from(dscr.f(), d, T);

    const HcRef ref = hc_mix_ref(X, norm, Wdown, Winj, Wup, d, T);

    // separate down + inject
    nt::q4x::HcMixWeights w;
    w.norm = dnorm.f(); w.down = ddown.u8(); w.inject = dinj.u8(); w.up = dup.u8();
    EXPECT(nt::q4x::launch_hc_mix(dX.f(), w, d, T, scr, dmixed.f(), dinject.f(), nullptr),
           "launch_hc_mix (separate) refused");
    check(cudaDeviceSynchronize(), "hc_mix separate");
    const auto xn = download<float>(scr.xn, (size_t)T * hd);
    const auto gate = download<float>(scr.gate, (size_t)T * hd);
    const auto mixed = download<float>(dmixed.p, (size_t)T * n);
    const auto inject = download<float>(dinject.p, (size_t)T * hc);
    expect_close("hc_norm (K9)", compare(xn, ref.xn, xn.size()), 1e-6, 1e-5);
    expect_close("hc_gate (up GEMV)", compare(gate, ref.gate, gate.size()), 1e-5, 1e-4);
    expect_close("hc_mixed (K10)", compare(mixed, ref.mixed, mixed.size()), 1e-5, 1e-4);
    expect_close("hc_inject (K10 split)", compare(inject, ref.inject, inject.size()), 1e-5, 1e-4);

    // merged down|inject must be bitwise identical to the separate pair
    nt::q4x::HcMixWeights wm;
    wm.norm = dnorm.f(); wm.down_inject = ddi.u8(); wm.up = dup.u8();
    EXPECT(nt::q4x::launch_hc_mix(dX.f(), wm, d, T, scr, dmixed.f(), dinject.f(), nullptr),
           "launch_hc_mix (merged) refused");
    check(cudaDeviceSynchronize(), "hc_mix merged");
    const auto mixed_m = download<float>(dmixed.p, (size_t)T * n);
    const auto inject_m = download<float>(dinject.p, (size_t)T * hc);
    EXPECT(std::memcmp(mixed_m.data(), mixed.data(), mixed.size() * 4) == 0 &&
           std::memcmp(inject_m.data(), inject.data(), inject.size() * 4) == 0,
           "merged down_inject differs from separate down + inject");

    // head mixer: no inject
    nt::q4x::HcMixWeights wh;
    wh.norm = dnorm.f(); wh.down = ddown.u8(); wh.up = dup.u8();
    EXPECT(nt::q4x::launch_hc_mix(dX.f(), wh, d, T, scr, dmixed.f(), nullptr, nullptr),
           "launch_hc_mix (head) refused");
    check(cudaDeviceSynchronize(), "hc_mix head");
    const auto mixed_h = download<float>(dmixed.p, (size_t)T * n);
    EXPECT(std::memcmp(mixed_h.data(), mixed.data(), mixed.size() * 4) == 0,
           "head mixer (no inject) differs from the layer mixer's mixed output");

    // inconsistent weights are refused
    nt::q4x::HcMixWeights wbad = w;
    wbad.down_inject = ddi.u8();
    EXPECT(!nt::q4x::launch_hc_mix(dX.f(), wbad, d, T, scr, dmixed.f(), dinject.f(), nullptr),
           "both down and down_inject accepted");
    wbad = wh;
    EXPECT(!nt::q4x::launch_hc_mix(dX.f(), wbad, d, T, scr, dmixed.f(), dinject.f(), nullptr),
           "inject output requested without inject weights accepted");

    // K11 combine, with inject 0 in one slot (weight exactly 1)
    std::vector<float> bout((size_t)T * n), inj((size_t)T * hc);
    for (float& v : bout) v = 2.0f * rng.uniform();
    for (float& v : inj) v = 3.0f * rng.uniform();
    inj[1] = 0.0f;
    DevBuf dbout(bout.size() * 4), dinj2(inj.size() * 4);
    upload(dbout, bout); upload(dinj2, inj); upload(dX, X);
    nt::q4x::launch_hc_combine(dX.f(), dbout.f(), dinj2.f(), n, hc, T, nullptr);
    check(cudaDeviceSynchronize(), "hc_combine");
    const auto Xc = download<float>(dX.p, X.size());
    std::vector<double> Xref(X.size());
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < hc; ++s)
            for (int i = 0; i < n; ++i) {
                const size_t k = ((size_t)t * hc + s) * n + i;
                Xref[k] = X[k] + (double)bout[(size_t)t * n + i] * 2.0 * sigm(inj[(size_t)t * hc + s]);
            }
    expect_close("hc_combine (K11)", compare(Xc, Xref, X.size()), 1e-6, 1e-6);
    bool exact_one = true;
    for (int i = 0; i < n; ++i) exact_one &= Xc[(size_t)1 * n + i] == X[(size_t)1 * n + i] + bout[i];
    EXPECT(exact_one, "combine with inject 0 is not exactly X + b");

    // launch_hc_combine_mix (one token): the combine folded into K9, optionally with the shared
    // expert's gated add, must give the separate launches' bits in X, xn, mixed and inject.
    // Failure modes: K9 summing the pre-combine X, the combine written with another rounding
    // (fma vs mul + add), the stream's inject read at i, the gated add missing or its sigmoid
    // different, X not written back, the merged-weights and head forms differing.
    {
        constexpr int kUsed = 10;
        std::vector<float> sh(n), gl(1, 0.37f), yd((size_t)kUsed * n), ew(kUsed);
        for (float& v : sh) v = rng.uniform();
        for (float& v : yd) v = 4.0f * rng.uniform() - 2.0f;
        for (float& v : ew) v = 0.2f * rng.uniform();
        DevBuf dsh(sh.size() * 4), dgl(4), dffn((size_t)n * 4), dyd(yd.size() * 4), dew(ew.size() * 4),
            dmoe((size_t)n * 4);
        upload(dsh, sh); upload(dgl, gl); upload(dyd, yd); upload(dew, ew);
        struct Case { const char* name; const nt::q4x::HcMixWeights* w; bool inj_out; bool moe; };
        const Case cases[] = {{"mixer output, separate weights", &w, true, false},
                              {"MoE sum + gated add, merged", &wm, true, true},
                              {"MoE sum + gated add, head", &wh, false, true}};
        for (const Case& c : cases) {
            upload(dX, X);
            const float* b = dbout.f();
            if (c.moe) {   // the reference chain: K6, the gated add, then the combine
                nt::q4x::launch_expert_weighted_sum(dew.f(), dyd.f(), kUsed, n, dmoe.f(), nullptr);
                nt::q4x::launch_shared_gate_add(dmoe.f(), dsh.f(), dgl.f(), dffn.f(), n, nullptr);
                b = dffn.f();
            }
            nt::q4x::launch_hc_combine(dX.f(), b, dinj2.f(), n, hc, 1, nullptr);
            EXPECT(nt::q4x::launch_hc_mix(dX.f(), *c.w, d, 1, scr, dmixed.f(), c.inj_out ? dinject.f() : nullptr, nullptr),
                   "launch_hc_mix (combine reference) refused");
            check(cudaDeviceSynchronize(), "combine + mix");
            const auto X1 = download<float>(dX.p, (size_t)hd);
            const auto xn1 = download<float>(scr.xn, (size_t)hd);
            const auto m1 = download<float>(dmixed.p, (size_t)n);
            const auto i1 = download<float>(dinject.p, (size_t)hc);
            upload(dX, X);
            check(cudaMemset(dmixed.p, 0xFF, (size_t)n * 4), "memset mixed");
            check(cudaMemset(dinject.p, 0xFF, (size_t)hc * 4), "memset inject");
            nt::q4x::HcCombineIn in;
            in.inject = dinj2.f();
            in.b = dbout.f();
            if (c.moe) {   // the engine's MoE tail: K6 alone, then the gated add folded in
                nt::q4x::launch_expert_weighted_sum(dew.f(), dyd.f(), kUsed, n, dmoe.f(), nullptr);
                in.b = dmoe.f();
                in.sh = dsh.f();
                in.sh_gate = dgl.f();
            }
            EXPECT(nt::q4x::launch_hc_combine_mix(dX.f(), in, *c.w, d, scr, dmixed.f(), c.inj_out ? dinject.f() : nullptr,
                                                  nullptr),
                   "launch_hc_combine_mix refused");
            check(cudaDeviceSynchronize(), "combine_mix");
            const auto X2 = download<float>(dX.p, (size_t)hd);
            const auto xn2 = download<float>(scr.xn, (size_t)hd);
            const auto m2 = download<float>(dmixed.p, (size_t)n);
            const auto i2 = download<float>(dinject.p, (size_t)hc);
            const bool same = std::memcmp(X1.data(), X2.data(), X1.size() * 4) == 0 &&
                              std::memcmp(xn1.data(), xn2.data(), xn1.size() * 4) == 0 &&
                              std::memcmp(m1.data(), m2.data(), m1.size() * 4) == 0 &&
                              (!c.inj_out || std::memcmp(i1.data(), i2.data(), i1.size() * 4) == 0);
            std::printf("  hc_combine_mix %-28s bitwise equal to combine + hc_mix: %s\n", c.name, same ? "yes" : "NO");
            EXPECT(same, "launch_hc_combine_mix differs from launch_hc_combine + launch_hc_mix");
        }
        nt::q4x::HcCombineIn bad;
        bad.b = dbout.f();
        bad.inject = dinj2.f();
        bad.sh = dsh.f();   // no gate
        EXPECT(!nt::q4x::launch_hc_combine_mix(dX.f(), bad, w, d, scr, dmixed.f(), dinject.f(), nullptr),
               "combine_mix with sh but no gate accepted");
        bad.sh = nullptr;
        bad.b = nullptr;   // no block output
        EXPECT(!nt::q4x::launch_hc_combine_mix(dX.f(), bad, w, d, scr, dmixed.f(), dinject.f(), nullptr),
               "combine_mix without a block output accepted");
    }

    // HC init
    nt::q4x::launch_hc_init(dX.f(), dbout.f(), n, hc, T, nullptr);
    check(cudaDeviceSynchronize(), "hc_init");
    const auto Xi = download<float>(dX.p, X.size());
    bool init_ok = true;
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < hc; ++s)
            init_ok &= std::memcmp(&Xi[((size_t)t * hc + s) * n], &bout[(size_t)t * n], n * 4) == 0;
    EXPECT(init_ok, "hc_init is not hc exact copies of the embedding");
}

// BF16 mixer weights (the ISTA file): one token takes k_hc_up_fused (split + up GEMV + gated mean in
// one launch), several tokens the separate launches. Each token's fused outputs must equal its row
// of the separate path bit for bit. Failure modes: the fused rows mapped as i * hc + s instead of
// s * n_embd + i, the stream sum in another order, lo without the 1/hc scale or with another silu
// form, inject not written (or written from unscaled li), the head form (no inject) touching inject.
void test_hc_bf16() {
    nt::q4x::HcDims d;
    const int T = 3, n = d.n_embd, hc = d.hc, lr = d.low_rank, hd = hc * n;
    std::printf("[hc bf16] fused one-token path vs the separate launches, T %d\n", T);
    Rng rng(0xBF16);
    auto bf16_mat = [&](size_t count, float scale) {
        std::vector<uint16_t> m(count);
        for (uint16_t& v : m) {
            const float f = scale * (2.0f * rng.uniform() - 1.0f);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            v = (uint16_t)(u >> 16);
        }
        return m;
    };
    std::vector<float> X((size_t)T * hd), norm(hd);
    for (size_t k = 0; k < X.size(); ++k) X[k] = 2.0f * rng.uniform() - 0.7f;
    for (int i = 0; i < hd; ++i) norm[i] = 1.0f + 0.25f * rng.uniform();
    const auto Wd = bf16_mat((size_t)lr * hd, 0.05f), Wi = bf16_mat((size_t)hc * hd, 0.05f);
    const auto Wu = bf16_mat((size_t)hd * lr, 0.2f);
    const size_t sf = nt::q4x::hc_mix_scratch_floats(d, T), sf1 = nt::q4x::hc_mix_scratch_floats(d, 1);
    DevBuf dX(X.size() * 4), dX1((size_t)hd * 4), dnorm(hd * 4), ddown(Wd.size() * 2), dinj(Wi.size() * 2),
        dup(Wu.size() * 2), dscr(sf * 4), dscr1(sf1 * 4), dmixed((size_t)T * n * 4), dinject((size_t)T * hc * 4),
        dmixed1((size_t)n * 4), dinject1((size_t)hc * 4);
    upload(dX, X); upload(dnorm, norm); upload(ddown, Wd); upload(dinj, Wi); upload(dup, Wu);
    const nt::q4x::HcMixScratch scr = nt::q4x::hc_mix_scratch_from(dscr.f(), d, T);
    const nt::q4x::HcMixScratch scr1 = nt::q4x::hc_mix_scratch_from(dscr1.f(), d, 1);
    nt::q4x::HcMixWeights w;
    w.norm = dnorm.f(); w.down = ddown.u8(); w.inject = dinj.u8(); w.up = dup.u8(); w.type = nt::GGMLType::BF16;
    for (int head = 0; head < 2; ++head) {
        float* inj_out = head ? nullptr : dinject.f();
        EXPECT(nt::q4x::launch_hc_mix(dX.f(), w, d, T, scr, dmixed.f(), inj_out, nullptr), "launch_hc_mix (BF16, T) refused");
        check(cudaDeviceSynchronize(), "hc_mix bf16 T");
        const auto gate = download<float>(scr.gate, (size_t)T * hd), xn = download<float>(scr.xn, (size_t)T * hd);
        const auto mixed = download<float>(dmixed.p, (size_t)T * n), inject = download<float>(dinject.p, (size_t)T * hc);
        bool same = true;
        for (int t = 0; t < T; ++t) {
            check(cudaMemcpy(dX1.p, X.data() + (size_t)t * hd, (size_t)hd * 4, cudaMemcpyHostToDevice), "X row");
            check(cudaMemset(dscr1.p, 0xFF, sf1 * 4), "memset scratch");
            check(cudaMemset(dmixed1.p, 0xFF, (size_t)n * 4), "memset mixed");
            check(cudaMemset(dinject1.p, 0xFF, (size_t)hc * 4), "memset inject");
            EXPECT(nt::q4x::launch_hc_mix(dX1.f(), w, d, 1, scr1, dmixed1.f(), head ? nullptr : dinject1.f(), nullptr),
                   "launch_hc_mix (BF16, one token) refused");
            check(cudaDeviceSynchronize(), "hc_mix bf16 one token");
            const auto g1 = download<float>(scr1.gate, (size_t)hd), x1 = download<float>(scr1.xn, (size_t)hd);
            const auto m1 = download<float>(dmixed1.p, (size_t)n), i1 = download<float>(dinject1.p, (size_t)hc);
            same = same && std::memcmp(g1.data(), &gate[(size_t)t * hd], (size_t)hd * 4) == 0 &&
                   std::memcmp(x1.data(), &xn[(size_t)t * hd], (size_t)hd * 4) == 0 &&
                   std::memcmp(m1.data(), &mixed[(size_t)t * n], (size_t)n * 4) == 0;
            if (head) {   // untouched: still the 0xFF fill
                uint32_t u;
                std::memcpy(&u, &i1[0], 4);
                same = same && u == 0xFFFFFFFFu;
            } else {
                same = same && std::memcmp(i1.data(), &inject[(size_t)t * hc], (size_t)hc * 4) == 0;
            }
        }
        std::printf("  BF16 %s: one-token (fused) rows bitwise equal to the separate launches: %s\n",
                    head ? "head (no inject)" : "layer mixer", same ? "yes" : "NO");
        EXPECT(same, "fused BF16 one-token hc_mix differs from the separate launches");
    }
}

// ---------------------------------------------------------------------------------------------
// 3. PLE block
// ---------------------------------------------------------------------------------------------

struct PleRef {
    std::vector<double> X, gate, gated, conv, emb;
};

// Whole sequence in one pass with zero history, written from DESIGN 1.3 (e).
PleRef ple_ref(const std::vector<float>& X, const std::vector<uint8_t>& rows,
               const std::vector<float>& Wk, const std::vector<float>& Wv,
               const std::vector<float>& nk, const std::vector<float>& nq,
               const std::vector<float>& nc, const std::vector<float>& cw,
               const nt::q4x::PleDims& d, int T) {
    const int n = d.n_embd, hc = d.hc, hd = d.hc_dim(), ed = d.emb_dim();
    PleRef r;
    r.X.assign(X.begin(), X.end());
    r.gate.resize((size_t)T * hc);
    r.gated.resize((size_t)T * hd);
    r.conv.resize((size_t)T * hd);
    r.emb.resize((size_t)T * ed);
    const std::vector<float> embf = dequant_q8(rows, T * d.n_heads, d.head_dim);
    std::vector<double> N((size_t)T * hd);
    for (int t = 0; t < T; ++t) {
        double* emb = &r.emb[(size_t)t * ed];
        for (int i = 0; i < ed; ++i) emb[i] = embf[(size_t)t * ed + i];
        const std::vector<double> key = gemv_ref(Wk, hd, ed, emb);
        const std::vector<double> val = gemv_ref(Wv, n, ed, emb);
        std::vector<double> kn(n), qn(n), xs(n), g(n), nn(n);
        for (int s = 0; s < hc; ++s) {
            rms_ref(&key[(size_t)s * n], &nk[(size_t)s * n], kn.data(), n, d.eps);
            for (int i = 0; i < n; ++i) xs[i] = X[((size_t)t * hc + s) * n + i];
            rms_ref(xs.data(), &nq[(size_t)s * n], qn.data(), n, d.eps);
            double sc = 0;
            for (int i = 0; i < n; ++i) sc += kn[i] * qn[i];
            sc /= std::sqrt((double)n);
            const double sg = sc > 0 ? 1.0 : (sc < 0 ? -1.0 : 0.0);
            const double gt = sigm(sg * std::sqrt(std::max(std::fabs(sc), 1e-6)));
            r.gate[(size_t)t * hc + s] = gt;
            for (int i = 0; i < n; ++i) g[i] = val[i] * gt;
            rms_ref(g.data(), &nc[(size_t)s * n], nn.data(), n, d.eps);
            for (int i = 0; i < n; ++i) {
                r.gated[(size_t)t * hd + (size_t)s * n + i] = g[i];
                N[(size_t)t * hd + (size_t)s * n + i] = nn[i];
            }
        }
    }
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < hd; ++c) {
            double acc = 0;
            for (int k = 0; k < d.kernel; ++k) {
                const int src = t - (d.kernel - 1 - k) * d.dilation;
                if (src >= 0) acc += (double)cw[(size_t)c * d.kernel + k] * N[(size_t)src * hd + c];
            }
            const double y = silu(acc);
            r.conv[(size_t)t * hd + c] = y;
            r.X[(size_t)t * hd + c] += r.gated[(size_t)t * hd + c] + y;
        }
    return r;
}

void test_ple() {
    nt::q4x::PleDims d;  // the real shapes: 2560, 4, 16 heads x 160, kernel 4, dilation 3
    const int T = 20, n = d.n_embd, hc = d.hc, hd = d.hc_dim(), ed = d.emb_dim();
    const size_t rb = d.row_bytes();
    std::printf("[ple] n_embd %d hc %d heads %d x %d kernel %d dilation %d hist %d T %d\n", n, hc,
                d.n_heads, d.head_dim, d.kernel, d.dilation, d.hist(), T);
    Rng rng(0x9E3779B9);
    std::vector<uint8_t> rows = make_q8(T * d.n_heads, d.head_dim, rng, 8.0f);
    std::vector<float> X((size_t)T * hd), nk(hd), nq(hd), nc(hd), cw((size_t)hd * d.kernel);
    for (int t = 0; t < T; ++t)
        for (int s = 0; s < hc; ++s)
            for (int i = 0; i < n; ++i) X[((size_t)t * hc + s) * n + i] = (1.0f + s) * rng.uniform();
    // token 5, stream 1 is all zero: rms(0) = 0, so s = 0 exactly and the gate must be 0.5
    for (int i = 0; i < n; ++i) X[((size_t)5 * hc + 1) * n + i] = 0.0f;
    for (int i = 0; i < hd; ++i) {
        nk[i] = 1.0f + 0.3f * rng.uniform();
        nq[i] = 1.0f + 0.3f * rng.uniform();
        nc[i] = 1.0f + 0.3f * rng.uniform();
    }
    // stream 2: tiny query gamma, so |s| < 1e-6 and the clamp decides the gate
    for (int i = 0; i < n; ++i) nq[(size_t)2 * n + i] *= 1e-9f;
    for (float& v : cw) v = 0.6f * rng.uniform();
    const auto qk = make_q8(hd, ed, rng, 4.0f), qv = make_q8(n, ed, rng, 4.0f);
    const auto Wk = dequant_q8(qk, hd, ed), Wv = dequant_q8(qv, n, ed);

    const PleRef ref = ple_ref(X, rows, Wk, Wv, nk, nq, nc, cw, d, T);

    DevBuf drows(rows.size()), dX(X.size() * 4), dnk(hd * 4), dnq(hd * 4), dnc(hd * 4),
        dcw(cw.size() * 4), dqk(qk.size()), dqv(qv.size()),
        dstate(nt::q4x::ple_conv_state_floats(d) * 4),
        dscr(nt::q4x::ple_scratch_floats(d, T) * 4);
    upload(drows, rows); upload(dnk, nk); upload(dnq, nq); upload(dnc, nc); upload(dcw, cw);
    upload(dqk, qk); upload(dqv, qv);
    nt::q4x::PleWeights w;
    w.key = dqk.u8(); w.value = dqv.u8(); w.norm_key = dnk.f(); w.norm_query = dnq.f();
    w.norm_conv = dnc.f(); w.conv1d = dcw.f();

    struct Run {
        std::vector<float> X, gate, gated, conv, emb;
    };
    auto run = [&](const std::vector<int>& chunks) {
        Run out;
        out.gate.resize((size_t)T * hc);
        out.gated.resize((size_t)T * hd);
        out.conv.resize((size_t)T * hd);
        out.emb.resize((size_t)T * ed);
        upload(dX, X);
        check(cudaMemset(dstate.p, 0, nt::q4x::ple_conv_state_floats(d) * 4), "memset state");
        int t0 = 0;
        for (int c : chunks) {
            const nt::q4x::PleScratch scr = nt::q4x::ple_scratch_from(dscr.f(), d, c);
            EXPECT(nt::q4x::launch_ple_block(dX.f() + (size_t)t0 * hd, drows.u8() + (size_t)t0 * d.n_heads * rb,
                                             w, d, c, dstate.f(), scr, nullptr),
                   "launch_ple_block refused");
            check(cudaDeviceSynchronize(), "ple_block");
            check(cudaMemcpy(&out.gate[(size_t)t0 * hc], scr.gate, (size_t)c * hc * 4, cudaMemcpyDeviceToHost), "gate");
            check(cudaMemcpy(&out.gated[(size_t)t0 * hd], scr.gated, (size_t)c * hd * 4, cudaMemcpyDeviceToHost), "gated");
            check(cudaMemcpy(&out.conv[(size_t)t0 * hd], scr.conv, (size_t)c * hd * 4, cudaMemcpyDeviceToHost), "conv");
            check(cudaMemcpy(&out.emb[(size_t)t0 * ed], scr.emb, (size_t)c * ed * 4, cudaMemcpyDeviceToHost), "emb");
            t0 += c;
        }
        out.X = download<float>(dX.p, X.size());
        return out;
    };

    const Run single = run({T});
    expect_close("ple_embd dequant", compare(single.emb, ref.emb, single.emb.size()), 0.0, 0.0);
    expect_close("ple_gate", compare(single.gate, ref.gate, single.gate.size()), 1e-6, 1e-6);
    expect_close("ple_gated_value", compare(single.gated, ref.gated, single.gated.size()), 1e-5, 1e-5);
    expect_close("ple_conv_out", compare(single.conv, ref.conv, single.conv.size()), 1e-5, 1e-4);
    expect_close("X after PLE", compare(single.X, ref.X, single.X.size()), 1e-5, 1e-4);

    // the signed square root gate
    const float g0 = single.gate[(size_t)5 * hc + 1];
    std::printf("  gate at s = 0: %.9g; clamped stream 2 gates:", g0);
    EXPECT(g0 == 0.5f, "gate at s = 0 is %.9g, not exactly 0.5", g0);
    int clamped = 0, negative = 0;
    for (int t = 0; t < T; ++t) {
        const double gt = single.gate[(size_t)t * hc + 2];
        if (t < 4) std::printf(" %.7f", gt);
        // |s| < 1e-6 -> sqrt clamps to 1e-3 -> |gate - 0.5| = 2.5e-4 (sigmoid'(0) = 1/4)
        clamped += std::fabs(std::fabs(gt - 0.5) - 2.5e-4) < 1e-6;
        for (int s = 0; s < hc; ++s) negative += single.gate[(size_t)t * hc + s] < 0.5f;
    }
    std::printf("\n");
    EXPECT(clamped == T, "only %d of %d tiny-score gates hit the 1e-6 clamp value", clamped, T);
    EXPECT(negative > 0, "no gate below 0.5: the negative branch of sgn(s) is untested");

    // chunked prefill / decode must reproduce single shot bitwise (history across ubatches)
    const std::vector<std::vector<int>> chunkings = {
        std::vector<int>(T, 1), {2, 1, 3, 6, 8}, {9, 11}, {10, 10}, {8, 1, 11}};
    for (const auto& ch : chunkings) {
        std::string name = "chunks";
        for (int c : ch) name += " " + std::to_string(c);
        if (name.size() > 40) name = "chunks 1 x 20";
        const Run r = run(ch);
        const bool same = std::memcmp(r.X.data(), single.X.data(), r.X.size() * 4) == 0 &&
                          std::memcmp(r.conv.data(), single.conv.data(), r.conv.size() * 4) == 0;
        std::printf("  %-28s bitwise equal to single shot: %s\n", name.c_str(), same ? "yes" : "NO");
        EXPECT(same, "%s: output differs from the single-shot run", name.c_str());
        if (!same) expect_close(name.c_str(), compare(r.X, ref.X, r.X.size()), 1e-5, 1e-4);
    }

    // the state after the sequence is the last hist() normalized inputs
    const auto st = download<float>(dstate.p, nt::q4x::ple_conv_state_floats(d));
    std::vector<double> state_ref((size_t)d.hist() * hd);
    {
        // N = rms(G[s]) * nc[s] for tokens T-hist..T-1
        for (int j = 0; j < d.hist(); ++j) {
            const int t = T - d.hist() + j;
            for (int s = 0; s < hc; ++s)
                rms_ref(&ref.gated[(size_t)t * hd + (size_t)s * n], &nc[(size_t)s * n],
                        &state_ref[(size_t)j * hd + (size_t)s * n], n, d.eps);
        }
    }
    expect_close("conv state (last 9 N)", compare(st, state_ref, st.size()), 1e-5, 1e-5);
}

bool have_gpu() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return false;
    return cudaSetDevice(0) == cudaSuccess;
}

} // namespace

int main() {
    try {
        test_hash();
        if (!have_gpu()) {
            std::printf("SKIP: no GPU; host hash checks %s\n", g_failures ? "FAILED" : "passed");
            return g_failures ? 1 : 77;
        }
        test_hc();
        test_hc_bf16();
        test_ple();
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    if (g_failures) {
        std::printf("FAIL: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_q4x_hc_ple\n");
    return 0;
}

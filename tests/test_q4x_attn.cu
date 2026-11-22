// qwen4exp full attention K18-K21, dense path (DESIGN 4, T1.3a). Owner: T1.3a.
//
// Failure modes this test must catch:
//   K18 (q/k norm + rope + de-interleave)
//   - RMSNorm over the wrong span, missing eps, or gamma not applied
//   - rope applied to the wrong dims, GPT-J pairing (2i, 2i+1) instead of NEOX
//     (i, i + n_rot/2), or dims >= n_rot touched
//   - theta computed differently from ggml (pow per pair, or double) instead of
//     the float running product: drifts by about 1e-4 rad at pos 2050
//   - IMRoPE sections [11, 11, 10, 0] mapped like contiguous M-RoPE, or the
//     t/h/w/e position streams mixed up
//   - query and gate halves of the interleaved Wq output swapped, or the head
//     stride taken as D instead of 2D
//   K19 (KV append)
//   - f16 rounding other than round to nearest even, wrong cell offset, or
//     writes outside [cell0, cell0 + T)
//   K20/K21 (attention)
//   - GQA map h % n_head_kv instead of h / (n_head / n_head_kv)
//   - kq scale missing or wrong, no max subtraction (overflow on peaked scores)
//   - causal mask off by one (query t must see cell t, never cell t + 1)
//   - decode or prefill differing from CPU softmax attention at ctx 1, 17 and
//     2051 by more than rel 1e-5
//   - a cell list ignored (dense range used instead) or read in the wrong order
//   - sigmoid output gate missing, silu used, or the gate taken from q
//   - decode, single-shot prefill and chunked prefill not bitwise equal
//     (breaks DESIGN I4/I6, ubatch invariance)
//
// Checks: CPU references are a port of ggml's rms_norm, ggml_mrope_cache_init
// and rotate_pairs (float, as llama.cpp computes them) and a double-precision
// softmax attention over the exact f16 cache contents. Each comparison reports
// rel-L2 and max-abs / max|ref|; both must be <= 1e-5.
//
// Optional: test_q4x_attn --oracle <dump dir> compares the attention core on
// the llama.cpp CPU oracle's Qcur / Kcur / Vcur against its attn_pregate for
// the 12 full-attention layers, same 1e-5 bound (not run by CTest: needs the dump).
//
// Exit 0 pass, 1 fail, 77 skip (no GPU).

#include "model/qwen4exp/q4x_attn.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using nt::q4x::AttnKvCache;
using nt::q4x::AttnShape;
using nt::q4x::kAttnHeadDim;

namespace {

constexpr int D = kAttnHeadDim;
constexpr double kTol = 1e-5;
int g_failures = 0;

void check_cuda(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: CUDA error at line %d (%s): %s\n", line, what, cudaGetErrorString(e));
        std::exit(1);
    }
}
#define CK(x) check_cuda((x), #x, __LINE__)

void expect(bool ok, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", buf);
    if (!ok) ++g_failures;
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) { CK(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T))); }
    ~DevBuf() { if (p) (void)cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void upload(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> download() const {
        std::vector<T> h(n);
        CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return uint32_t(s >> 32);
    }
    float uni() { return float(next() >> 8) * (1.0f / 16777216.0f); }    // [0, 1)
};

// IEEE f32 -> f16 round to nearest even, and back (independent of the device API).
uint16_t f32_to_f16(float ff) {
    uint32_t f;
    std::memcpy(&f, &ff, 4);
    const uint32_t sign = f & 0x80000000u;
    f ^= sign;
    uint16_t o;
    if (f >= 0x47800000u) {                         // >= 65536: inf (or nan)
        o = f > 0x7f800000u ? 0x7e00 : 0x7c00;
    } else if (f < 0x38800000u) {                   // < 2^-14: f16 subnormal or zero
        const uint32_t e = f >> 23;
        if (e < 102) {
            o = 0;
        } else {
            const uint32_t m = (f & 0x7fffffu) | 0x800000u;
            const uint32_t shift = 126 - e;         // m * 2^(e-150) in units of 2^-24
            uint32_t q = m >> shift;
            const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
            if (rem > half || (rem == half && (q & 1))) ++q;
            o = uint16_t(q);
        }
    } else {
        const uint32_t mant_odd = (f >> 13) & 1;
        f += 0xc8000fffu;                           // rebias exponent (-112 << 23) + round bias
        f += mant_odd;
        o = uint16_t(f >> 13);
    }
    return uint16_t(o | (sign >> 16));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16;
    const uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float out;
    if (e == 0) {
        out = std::ldexp(float(m), -24);
        if (sign) out = -out;
        return out;
    }
    uint32_t f = e == 31 ? (sign | 0x7f800000u | (m << 13)) : (sign | ((e + 112) << 23) | (m << 13));
    std::memcpy(&out, &f, 4);
    return out;
}

std::vector<float> halves_to_float(const std::vector<__half>& h) {
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) {
        uint16_t b;
        std::memcpy(&b, &h[i], 2);
        f[i] = f16_to_f32(b);
    }
    return f;
}

// ---------------------------------------------------------------- CPU references

// Test executables inherit the Release -ffast-math (HIP); the ggml ports below
// must keep IEEE float semantics or the rope theta running product drifts.
#if defined(__clang__) && !defined(__HIP_DEVICE_COMPILE__)
#pragma float_control(precise, on, push)
#endif

// ggml_compute_forward_rms_norm_f32 fused with the gamma mul (ops.cpp:4146-4177).
void ref_rms_mul(const float* x, const float* w, int n, float eps, float* y) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += double(x[i] * x[i]);
    const float mean = float(sum / n);
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * scale * w[i];
}

// ggml_mrope_cache_init (is_imrope, ops.cpp:6239-6307) with rope_yarn at
// ext_factor 0, then rotate_pairs(n_dims, n_dims/2) (ops.cpp:6311-6327).
// When imrope is false every pair uses p[0] (plain NEOX, ggml_rope_cache_init).
void ref_rope(float* x, int n_rot, const int sec[4], const int64_t p[4], float theta_scale,
              float freq_scale, float mscale, bool imrope) {
    float th[4] = {float(p[0]), float(p[1]), float(p[2]), float(p[3])};
    const int sect_dims = sec[0] + sec[1] + sec[2] + sec[3];
    std::vector<float> cache(n_rot);
    for (int i0 = 0; i0 < n_rot; i0 += 2) {
        float theta = th[0];
        if (imrope) {
            const int sector = (i0 / 2) % sect_dims;
            if (sector % 3 == 1 && sector < 3 * sec[1]) theta = th[1];
            else if (sector % 3 == 2 && sector < 3 * sec[2]) theta = th[2];
            else if (sector % 3 == 0 && sector < 3 * sec[0]) theta = th[0];
            else theta = th[3];
        }
        const float t = freq_scale * theta;
        cache[i0] = std::cos(t) * mscale;
        cache[i0 + 1] = std::sin(t) * mscale;
        for (float& v : th) v *= theta_scale;
    }
    const int half = n_rot / 2;
    for (int i0 = 0; i0 < n_rot; i0 += 2) {
        const int ic = i0 / 2;
        const float c = cache[i0], s = cache[i0 + 1];
        const float x0 = x[ic], x1 = x[ic + half];
        x[ic] = x0 * c - x1 * s;
        x[ic + half] = x0 * s + x1 * c;
    }
}

// Softmax attention in double for one query over a cell list.
//   q, gate: [H][D]; kc, vc: [G][cap][D] (exact f16 values as float).
void ref_attention(const float* q, const float* gate, const std::vector<float>& kc,
                   const std::vector<float>& vc, int cap, const std::vector<int>& cells,
                   const AttnShape& sh, double* out) {
    const int H = sh.n_head, group = sh.n_head / sh.n_head_kv;
    const size_t n = cells.size();
    std::vector<double> s(n);
    for (int h = 0; h < H; ++h) {
        const int g = h / group;
        const float* qh = q + size_t(h) * D;
        double m = -1e300;
        for (size_t j = 0; j < n; ++j) {
            const float* k = kc.data() + (size_t(g) * cap + cells[j]) * D;
            double dot = 0.0;
            for (int d = 0; d < D; ++d) dot += double(qh[d]) * double(k[d]);
            s[j] = dot * double(sh.kq_scale);
            m = std::max(m, s[j]);
        }
        double sum = 0.0;
        for (size_t j = 0; j < n; ++j) { s[j] = std::exp(s[j] - m); sum += s[j]; }
        double* o = out + size_t(h) * D;
        for (int d = 0; d < D; ++d) o[d] = 0.0;
        for (size_t j = 0; j < n; ++j) {
            const float* v = vc.data() + (size_t(g) * cap + cells[j]) * D;
            const double p = s[j] / sum;
            for (int d = 0; d < D; ++d) o[d] += p * double(v[d]);
        }
        if (gate) {
            const float* gh = gate + size_t(h) * D;
            for (int d = 0; d < D; ++d) o[d] *= 1.0 / (1.0 + std::exp(-double(gh[d])));
        }
    }
}

#if defined(__clang__) && !defined(__HIP_DEVICE_COMPILE__)
#pragma float_control(pop)
#endif

struct Err {
    double rel_l2 = 0.0, max_rel = 0.0;
    void add(const Err& o) { rel_l2 = std::max(rel_l2, o.rel_l2); max_rel = std::max(max_rel, o.max_rel); }
    bool ok() const { return rel_l2 <= kTol && max_rel <= kTol; }
};

template <typename R>
Err compare(const float* got, const R* ref, size_t n) {
    double num = 0, den = 0, max_abs = 0, max_ref = 0;
    bool finite = true;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &got[i], 4);
        if ((bits & 0x7f800000u) == 0x7f800000u) finite = false;   // fast-math safe isfinite
        const double e = double(got[i]) - double(ref[i]);
        num += e * e;
        den += double(ref[i]) * double(ref[i]);
        max_abs = std::max(max_abs, std::fabs(e));
        max_ref = std::max(max_ref, std::fabs(double(ref[i])));
    }
    Err r;
    r.rel_l2 = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    r.max_rel = max_ref > 0 ? max_abs / max_ref : max_abs;
    if (!finite) r.rel_l2 = r.max_rel = 1e30;
    return r;
}

bool bitwise_equal(const std::vector<float>& a, const std::vector<float>& b, size_t* first_diff) {
    for (size_t i = 0; i < a.size(); ++i)
        if (!(a[i] == b[i])) { *first_diff = i; return false; }
    return true;
}

std::vector<float> random_vec(Rng& r, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = lo + (hi - lo) * r.uni();
    return v;
}

float host_theta_scale(const AttnShape& sh) { return std::pow(sh.rope_theta, -2.0f / float(sh.n_rot)); }

// ---------------------------------------------------------------- K18

// Runs K18 for T tokens with the given [4][T] positions and checks it against
// the ggml port. imrope_ref selects the IMRoPE (true) or plain NEOX reference.
void check_qk_rope(const char* label, int T, const std::vector<int32_t>& pos4, bool imrope_ref, uint64_t seed) {
    const AttnShape sh;
    const int H = sh.n_head, G = sh.n_head_kv;
    Rng rng(seed);
    const auto q_full = random_vec(rng, size_t(T) * H * 2 * D, -3.0f, 3.0f);
    const auto k_raw = random_vec(rng, size_t(T) * G * D, -3.0f, 3.0f);
    const auto q_norm = random_vec(rng, D, 0.25f, 2.0f);
    const auto k_norm = random_vec(rng, D, 0.25f, 2.0f);

    DevBuf<float> dq(q_full.size()), dk(k_raw.size()), dqn(D), dkn(D);
    DevBuf<int32_t> dpos(pos4.size());
    DevBuf<float> qo(size_t(T) * H * D), go(size_t(T) * H * D), ko(size_t(T) * G * D);
    dq.upload(q_full); dk.upload(k_raw); dqn.upload(q_norm); dkn.upload(k_norm); dpos.upload(pos4);
    CK(nt::q4x::launch_attn_qk_norm_rope(sh, dq.p, dk.p, dqn.p, dkn.p, dpos.p, T, qo.p, go.p, ko.p, nullptr));
    CK(cudaDeviceSynchronize());
    const auto q_gpu = qo.download(), g_gpu = go.download(), k_gpu = ko.download();

    const float ts = host_theta_scale(sh);
    std::vector<float> q_ref(q_gpu.size()), k_ref(k_gpu.size());
    bool gate_ok = true;
    for (int t = 0; t < T; ++t) {
        const int64_t p[4] = {pos4[t], pos4[T + t], pos4[2 * T + t], pos4[3 * T + t]};
        for (int h = 0; h < H; ++h) {
            const float* src = q_full.data() + (size_t(t) * H + h) * 2 * D;
            float* dst = q_ref.data() + (size_t(t) * H + h) * D;
            ref_rms_mul(src, q_norm.data(), D, sh.rms_eps, dst);
            ref_rope(dst, sh.n_rot, sh.rope_sections, p, ts, sh.rope_freq_scale, sh.rope_attn_factor, imrope_ref);
            if (std::memcmp(src + D, g_gpu.data() + (size_t(t) * H + h) * D, D * sizeof(float)) != 0) gate_ok = false;
        }
        for (int g = 0; g < G; ++g) {
            const float* src = k_raw.data() + (size_t(t) * G + g) * D;
            float* dst = k_ref.data() + (size_t(t) * G + g) * D;
            ref_rms_mul(src, k_norm.data(), D, sh.rms_eps, dst);
            ref_rope(dst, sh.n_rot, sh.rope_sections, p, ts, sh.rope_freq_scale, sh.rope_attn_factor, imrope_ref);
        }
    }
    const Err eq = compare(q_gpu.data(), q_ref.data(), q_ref.size());
    const Err ek = compare(k_gpu.data(), k_ref.data(), k_ref.size());
    expect(eq.ok(), "K18 %s q norm+rope vs ggml port: rel_l2 %.3e max_rel %.3e", label, eq.rel_l2, eq.max_rel);
    expect(ek.ok(), "K18 %s k norm+rope vs ggml port: rel_l2 %.3e max_rel %.3e", label, ek.rel_l2, ek.max_rel);
    expect(gate_ok, "K18 %s gate half de-interleaved bit for bit", label);
}

void test_k18() {
    // Distinct t/h/w/e streams pin the [11, 11, 10, 0] interleaved section map.
    const int T = 24;
    std::vector<int32_t> pos4(4 * T);
    const int32_t base[T] = {0, 1, 2, 3, 16, 17, 255, 1000, 2049, 2050, 2051, 4095,
                             8191, 32767, 65535, 131071, 262143, 524287, 999983, 4194303,
                             7, 11, 100, 3000};
    for (int t = 0; t < T; ++t) {
        pos4[t] = base[t];
        pos4[T + t] = base[t] * 3 + 5;
        pos4[2 * T + t] = base[t] / 2 + 777;
        pos4[3 * T + t] = 12345 + t;
    }
    check_qk_rope("imrope t/h/w/e streams", T, pos4, true, 11);

    // Text: [p, p, p, 0] must reduce to plain NEOX rope on 64 dims (DESIGN 1.3 g).
    std::vector<int32_t> pos(T), text4(4 * T);
    for (int t = 0; t < T; ++t) pos[t] = base[t];
    nt::q4x::attn_text_positions(pos.data(), T, text4.data());
    bool layout_ok = true;
    for (int t = 0; t < T; ++t)
        layout_ok &= text4[t] == pos[t] && text4[T + t] == pos[t] && text4[2 * T + t] == pos[t] && text4[3 * T + t] == 0;
    expect(layout_ok, "attn_text_positions gives [p, p, p, 0] stream-major");
    check_qk_rope("text positions vs plain NEOX", T, text4, false, 12);
}

// ---------------------------------------------------------------- K19

void test_k19() {
    const AttnShape sh;
    const int G = sh.n_head_kv, cap = 64;
    Rng rng(21);
    const uint16_t sentinel = 0x7e01;   // a NaN pattern no conversion produces
    std::vector<__half> init(size_t(G) * cap * D);
    for (auto& h : init) std::memcpy(&h, &sentinel, 2);
    DevBuf<__half> kc(init.size()), vc(init.size());
    kc.upload(init); vc.upload(init);
    const AttnKvCache cache{kc.p, vc.p, cap};

    struct Chunk { int cell0, T; };
    const Chunk chunks[] = {{3, 5}, {40, 7}, {63, 1}};
    std::vector<uint16_t> want_k(init.size(), sentinel), want_v(init.size(), sentinel);
    for (const Chunk& c : chunks) {
        // Mix of normal values, ties at half precision and subnormal-range values.
        auto k = random_vec(rng, size_t(c.T) * G * D, -70000.0f, 70000.0f);
        auto v = random_vec(rng, size_t(c.T) * G * D, -2.0f, 2.0f);
        for (size_t i = 0; i < k.size(); i += 7) k[i] = std::ldexp(1.0f + float(i % 3) / 2048.0f + 1.0f / 4096.0f, -int(i % 30));
        for (size_t i = 3; i < v.size(); i += 11) v[i] = std::ldexp(v[i], -20);
        DevBuf<float> dk(k.size()), dv(v.size());
        dk.upload(k); dv.upload(v);
        CK(nt::q4x::launch_attn_kv_append(sh, dk.p, dv.p, c.cell0, c.T, cache, nullptr));
        for (int t = 0; t < c.T; ++t)
            for (int g = 0; g < G; ++g)
                for (int d = 0; d < D; ++d) {
                    const size_t src = (size_t(t) * G + g) * D + d, dst = (size_t(g) * cap + c.cell0 + t) * D + d;
                    want_k[dst] = f32_to_f16(k[src]);
                    want_v[dst] = f32_to_f16(v[src]);
                }
    }
    CK(cudaDeviceSynchronize());
    const auto got_k = kc.download(), got_v = vc.download();
    size_t bad = 0;
    for (size_t i = 0; i < init.size(); ++i) {
        uint16_t a, b;
        std::memcpy(&a, &got_k[i], 2);
        std::memcpy(&b, &got_v[i], 2);
        bad += (a != want_k[i]) + (b != want_v[i]);
    }
    expect(bad == 0, "K19 f16 RNE append at cells 3+5, 40+7, 63+1; untouched cells keep the sentinel (%zu mismatches)", bad);
}

// ---------------------------------------------------------------- K20 / K21

struct Layer {
    int N = 0, cap = 0;
    DevBuf<float>* q = nullptr;      // [N][H][D]
    DevBuf<float>* gate = nullptr;   // [N][H][D]
    DevBuf<__half>* kc = nullptr;
    DevBuf<__half>* vc = nullptr;
    std::vector<float> q_h, gate_h, kc_h, vc_h;
    AttnKvCache cache() const { return {kc->p, vc->p, cap}; }
    ~Layer() { delete q; delete gate; delete kc; delete vc; }
};

// Builds a layer's q/gate/K/V for N tokens through K18 + K19 (text positions 0..N-1).
void build_layer(Layer& L, int N, float gamma_hi, uint64_t seed) {
    const AttnShape sh;
    const int H = sh.n_head, G = sh.n_head_kv;
    Rng rng(seed);
    L.N = N;
    L.cap = N + 5;
    const auto q_full = random_vec(rng, size_t(N) * H * 2 * D, -2.0f, 2.0f);
    const auto k_raw = random_vec(rng, size_t(N) * G * D, -2.0f, 2.0f);
    const auto v = random_vec(rng, size_t(N) * G * D, -2.0f, 2.0f);
    const auto q_norm = random_vec(rng, D, 0.5f, gamma_hi);
    const auto k_norm = random_vec(rng, D, 0.5f, gamma_hi);
    std::vector<int32_t> pos(N), pos4(4 * size_t(N));
    for (int t = 0; t < N; ++t) pos[t] = t;
    nt::q4x::attn_text_positions(pos.data(), N, pos4.data());

    DevBuf<float> dqf(q_full.size()), dkr(k_raw.size()), dv(v.size()), dqn(D), dkn(D), dk(k_raw.size());
    DevBuf<int32_t> dpos(pos4.size());
    dqf.upload(q_full); dkr.upload(k_raw); dv.upload(v); dqn.upload(q_norm); dkn.upload(k_norm); dpos.upload(pos4);
    L.q = new DevBuf<float>(size_t(N) * H * D);
    L.gate = new DevBuf<float>(size_t(N) * H * D);
    L.kc = new DevBuf<__half>(size_t(G) * L.cap * D);
    L.vc = new DevBuf<__half>(size_t(G) * L.cap * D);
    CK(cudaMemset(L.kc->p, 0, L.kc->n * sizeof(__half)));
    CK(cudaMemset(L.vc->p, 0, L.vc->n * sizeof(__half)));
    CK(nt::q4x::launch_attn_qk_norm_rope(sh, dqf.p, dkr.p, dqn.p, dkn.p, dpos.p, N, L.q->p, L.gate->p, dk.p, nullptr));
    CK(nt::q4x::launch_attn_kv_append(sh, dk.p, dv.p, 0, N, L.cache(), nullptr));
    CK(cudaDeviceSynchronize());
    L.q_h = L.q->download();
    L.gate_h = L.gate->download();
    L.kc_h = halves_to_float(L.kc->download());
    L.vc_h = halves_to_float(L.vc->download());
}

std::vector<int> range_cells(int n) {
    std::vector<int> c(n);
    for (int i = 0; i < n; ++i) c[i] = i;
    return c;
}

Err ref_row(const Layer& L, int t, const std::vector<int>& cells, bool gated, const float* got) {
    const AttnShape sh;
    const size_t row = size_t(sh.n_head) * D;
    std::vector<double> ref(row);
    ref_attention(L.q_h.data() + t * row, gated ? L.gate_h.data() + t * row : nullptr, L.kc_h, L.vc_h,
                  L.cap, cells, sh, ref.data());
    return compare(got, ref.data(), row);
}

void test_context(int N, float gamma_hi, uint64_t seed) {
    const AttnShape sh;
    const size_t row = size_t(sh.n_head) * D;
    Layer L;
    build_layer(L, N, gamma_hi, seed);

    // Decode of the last token (K20, dense range).
    DevBuf<float> dec(row);
    CK(nt::q4x::launch_attn_decode(sh, L.q->p + (N - 1) * row, L.gate->p + (N - 1) * row, L.cache(), nullptr, N,
                                   dec.p, nullptr));
    CK(cudaDeviceSynchronize());
    const auto dec_h = dec.download();
    const Err ed = ref_row(L, N - 1, range_cells(N), true, dec_h.data());
    expect(ed.ok(), "K20 decode ctx %d (gamma <= %.1f) vs CPU softmax: rel_l2 %.3e max_rel %.3e", N, gamma_hi,
           ed.rel_l2, ed.max_rel);

    // Dense causal prefill of all N tokens (K21).
    DevBuf<float> pf(size_t(N) * row);
    CK(nt::q4x::launch_attn_prefill(sh, L.q->p, L.gate->p, L.cache(), 0, N, pf.p, nullptr));
    CK(cudaDeviceSynchronize());
    const auto pf_h = pf.download();
    std::vector<int> rows;
    for (int t = 0; t < N; ++t)
        if (N <= 64 || t < 8 || t >= N - 8 || t % 97 == 0 || t == 31 || t == 32 || t == 33) rows.push_back(t);
    Err ep;
    for (int t : rows) ep.add(ref_row(L, t, range_cells(t + 1), true, pf_h.data() + t * row));
    expect(ep.ok(), "K21 prefill ctx %d, %zu rows vs CPU softmax: rel_l2 %.3e max_rel %.3e", N, rows.size(),
           ep.rel_l2, ep.max_rel);

    // Without the gate (attn_pregate): proves the gate is applied, and only once.
    DevBuf<float> pg(size_t(N) * row);
    CK(nt::q4x::launch_attn_prefill(sh, L.q->p, nullptr, L.cache(), 0, N, pg.p, nullptr));
    CK(cudaDeviceSynchronize());
    const auto pg_h = pg.download();
    Err eg;
    for (int t : {0, N / 2, N - 1}) eg.add(ref_row(L, t, range_cells(t + 1), false, pg_h.data() + t * row));
    expect(eg.ok(), "K21 prefill ctx %d without gate vs CPU softmax: rel_l2 %.3e max_rel %.3e", N, eg.rel_l2, eg.max_rel);

    // Every decode row equals the prefill row bit for bit.
    DevBuf<float> decs(size_t(N) * row);
    for (int t = 0; t < N; ++t)
        CK(nt::q4x::launch_attn_decode(sh, L.q->p + t * row, L.gate->p + t * row, L.cache(), nullptr, t + 1,
                                       decs.p + t * row, nullptr));
    CK(cudaDeviceSynchronize());
    size_t diff = 0;
    const bool dec_eq = bitwise_equal(decs.download(), pf_h, &diff);
    expect(dec_eq, "ctx %d: decode of every token == prefill row bit for bit%s", N,
           dec_eq ? "" : " (first diff reported below)");
    if (!dec_eq) std::printf("  first diff at row %zu col %zu\n", diff / row, diff % row);

    // Chunked prefill (three uneven ubatches) equals single-shot bit for bit.
    if (N >= 3) {
        const int a = N / 3 + 1, b = a + (N - a) / 2;
        const int cuts[4] = {0, a, b, N};
        DevBuf<float> ch(size_t(N) * row);
        for (int c = 0; c < 3; ++c)
            CK(nt::q4x::launch_attn_prefill(sh, L.q->p + cuts[c] * row, L.gate->p + cuts[c] * row, L.cache(), cuts[c],
                                            cuts[c + 1] - cuts[c], ch.p + cuts[c] * row, nullptr));
        CK(cudaDeviceSynchronize());
        const bool ch_eq = bitwise_equal(ch.download(), pf_h, &diff);
        expect(ch_eq, "ctx %d: prefill in ubatches %d+%d+%d == single shot bit for bit", N, a, b - a, N - b);
        if (!ch_eq) std::printf("  first diff at row %zu col %zu\n", diff / row, diff % row);
    }

    // Cell lists (QSA path): identity list == dense range bit for bit; a sparse
    // ascending list (t13b's K23 form) and a shuffled list against the CPU.
    if (N >= 64) {
        const int t = N - 1;
        auto run_cells = [&](const std::vector<int>& cells) {
            DevBuf<int32_t> dc(cells.size());
            dc.upload(std::vector<int32_t>(cells.begin(), cells.end()));
            DevBuf<float> o(row);
            CK(nt::q4x::launch_attn_decode(sh, L.q->p + t * row, L.gate->p + t * row, L.cache(), dc.p,
                                           int(cells.size()), o.p, nullptr));
            CK(cudaDeviceSynchronize());
            return o.download();
        };
        const auto id = run_cells(range_cells(N));
        expect(std::memcmp(id.data(), dec_h.data(), row * sizeof(float)) == 0,
               "ctx %d: cell list 0..N-1 == dense decode bit for bit", N);
        std::vector<int> asc;
        for (int c = 0; c < N; ++c)
            if (c % 5 == 0 || c % 7 == 3 || c >= N - 3) asc.push_back(c);
        const auto oa = run_cells(asc);
        const Err ea = ref_row(L, t, asc, true, oa.data());
        expect(ea.ok(), "ctx %d: ascending sparse cell list (%zu cells) vs CPU: rel_l2 %.3e max_rel %.3e", N,
               asc.size(), ea.rel_l2, ea.max_rel);
        std::vector<int> shuf = asc;
        Rng rng(seed + 99);
        for (size_t i = shuf.size() - 1; i > 0; --i) std::swap(shuf[i], shuf[rng.next() % (i + 1)]);
        const auto os = run_cells(shuf);
        const Err es = ref_row(L, t, shuf, true, os.data());
        expect(es.ok(), "ctx %d: shuffled cell list vs CPU: rel_l2 %.3e max_rel %.3e", N, es.rel_l2, es.max_rel);
    }
}

// ---------------------------------------------------------------- timing

void measure() {
    const AttnShape sh;
    const size_t row = size_t(sh.n_head) * D;
    const int N = 2051;
    Layer L;
    build_layer(L, N, 2.0f, 7);
    DevBuf<float> out(size_t(N) * row);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto time_ms = [&](int reps, auto&& fn) {
        fn();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0, nullptr));
        for (int i = 0; i < reps; ++i) fn();
        CK(cudaEventRecord(e1, nullptr));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / reps;
    };
    const float dec = time_ms(50, [&] {
        CK(nt::q4x::launch_attn_decode(sh, L.q->p + (N - 1) * row, L.gate->p + (N - 1) * row, L.cache(), nullptr,
                                       N, out.p, nullptr));
    });
    const float pre = time_ms(5, [&] {
        CK(nt::q4x::launch_attn_prefill(sh, L.q->p, L.gate->p, L.cache(), 0, N, out.p, nullptr));
    });
    std::printf("MEASURE: decode attention ctx 2051 (24 heads): %.1f us\n", dec * 1000.0f);
    std::printf("MEASURE: prefill attention T = 2051 (24 heads): %.2f ms\n", pre);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
}

// ---------------------------------------------------------------- oracle (optional)

bool read_f32(const std::string& path, size_t n, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.resize(n);
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(n * 4));
    return size_t(f.gcount()) == n * 4;
}

int run_oracle(const std::string& dir, int T) {
    const AttnShape sh;
    const int H = sh.n_head, G = sh.n_head_kv;
    const size_t row = size_t(H) * D;
    Err all;
    int layers = 0;
    for (int il = 3; il < 48; il += 4) {
        const std::string s = "-" + std::to_string(il);
        std::vector<float> q, k, v, pre;
        if (!read_f32(dir + "/Qcur" + s + ".bin", size_t(T) * row, q) ||
            !read_f32(dir + "/Kcur" + s + ".dup1.bin", size_t(T) * G * D, k) ||
            !read_f32(dir + "/Vcur" + s + ".dup1.bin", size_t(T) * G * D, v) ||
            !read_f32(dir + "/attn_pregate" + s + ".bin", size_t(T) * row, pre)) {
            std::printf("FAIL: oracle layer %d: missing or short dump files in %s\n", il, dir.c_str());
            return 1;
        }
        DevBuf<float> dq(q.size()), dk(k.size()), dv(v.size()), out(size_t(T) * row);
        DevBuf<__half> kc(size_t(G) * T * D), vc(size_t(G) * T * D);
        dq.upload(q); dk.upload(k); dv.upload(v);
        const AttnKvCache cache{kc.p, vc.p, T};
        CK(nt::q4x::launch_attn_kv_append(sh, dk.p, dv.p, 0, T, cache, nullptr));
        CK(nt::q4x::launch_attn_prefill(sh, dq.p, nullptr, cache, 0, T, out.p, nullptr));
        CK(cudaDeviceSynchronize());
        const auto got = out.download();
        const Err e = compare(got.data(), pre.data(), pre.size());
        std::printf("ORACLE: layer %2d attn_pregate vs llama.cpp CPU: rel_l2 %.3e max_rel %.3e\n", il, e.rel_l2, e.max_rel);
        all.add(e);
        ++layers;
    }
    const double bound = kTol;   // measured 2.2e-7 worst on the S1 dump
    expect(all.rel_l2 <= bound, "oracle attention core on %d layers: worst rel_l2 %.3e max_rel %.3e (bound %.0e)",
           layers, all.rel_l2, all.max_rel, bound);
    return g_failures ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::puts("SKIP: no GPU device");
        return 77;
    }
    if (argc >= 3 && std::string(argv[1]) == "--oracle") {
        const int T = argc >= 4 ? std::atoi(argv[3]) : 8;
        const int rc = run_oracle(argv[2], T);
        std::printf("%s\n", rc ? "test_q4x_attn oracle: FAILED" : "test_q4x_attn oracle: OK");
        return rc;
    }
    const auto t0 = std::chrono::steady_clock::now();
    test_k18();
    test_k19();
    test_context(1, 2.0f, 101);
    test_context(17, 8.0f, 102);      // peaked scores: needs the max subtraction
    test_context(2051, 2.0f, 103);
    measure();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("test_q4x_attn: %s (%d failures, %.1f s)\n", g_failures ? "FAILED" : "OK", g_failures, s);
    return g_failures ? 1 : 0;
}

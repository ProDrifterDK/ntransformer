// qwen4exp gated DeltaNet kernels K12-K17 (DESIGN 5.4). Owner: T1.1.
//
// Failure modes this test must catch:
//   - wrong q/k head map for the v-heads (h / 3 instead of tiled h % k_heads)
//   - a q|k|v split, stride or head range that only works for the Flash-Next numbers
//     (2 * 2048 + 6144 == 10240, 48 v-heads) and breaks for the Qwen4 split (8192, 32 v-heads);
//     every A/B/C check therefore runs for Flash-Next, Qwen4 and a synthetic contrast geometry
//   - decay applied after the delta update instead of before it
//   - conv state storing post-conv values instead of raw inputs
//   - sigmoid used where the conv needs silu, or silu where the output gate needs sigmoid
//   - missing dt bias in g = softplus(a + dt) * A
//   - prefill scan over T tokens differing from T decode steps
//   - state after a chunk split (16 + 48) differing from a single 64-token chunk
//   - row strides of qkv, beta/alpha and z ignored (the forward may pass merged buffers)
//
// The q|k|v offsets, head indices and row addresses live in tests/q4x_gdn_fixture.h and are
// checked without a GPU by test_q4x_gdn_geom.cpp, so a geometry bug does not depend on this file
// being run.
//
// Checks:
//   A. One decode step (T = 1) from a non-zero conv state and SSM state against a CPU port
//      of ops.cpp:9942-9993 (ssm_conv) and 11206-11284 (gated_delta_net), plus the l2 norm,
//      gates and gated norm of qwen4exp.cpp:1087-1217. Tolerances of DESIGN 5.3.
//   B. A 64-token prefill launch equals 64 one-token launches bitwise, and the CPU reference
//      run for 64 steps within an accumulated-error bound.
//   C. 16 + 48 tokens in two launches equal one 64-token launch bitwise (outputs and states).
//   D. Timing (informational): one decode step (both launches) per layer, timed with events,
//      hot (one layer's state reused) and cold (36 layer states rotated, beyond the 64 MB
//      last-level cache). Run once, for the Flash-Next geometry, to keep the cost flat.
//   E. Optional, `--oracle <dump_dir> <gguf> [layer]`: real activations of the llama.cpp CPU
//      oracle dump (T0.3) for one linear layer of the S1 prompt, from an empty state. The raw
//      beta/alpha projections are not dumped, so they are recovered from beta_sigmoid and gate
//      (logit, inverse softplus with dt = 0); everything else is the layer's real weights. The
//      dump is Flash-Next, so this path keeps that geometry.
//
// Exit 0 pass, 1 fail, 77 skip (no GPU, or E without its files). `--no-bench` skips D.

#include "model/qwen4exp/q4x_gdn.h"
#include "model/loader.h"
#include "q4x_gdn_fixture.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nt::q4x;
using namespace nt::q4x::fixture;

namespace {

constexpr int D = kGdnHeadDim;
constexpr float kEps = 1e-6f;

// Flash-Next regression, Qwen4's split, and a geometry on neither shipped alignment.
const GdnCase kGdnCases[] = {
    gdn_padded_case("flash-next", kFlashNextDims),
    gdn_padded_case("qwen4", kQwen4Dims),
    gdn_padded_case("synthetic", kSyntheticDims),
};

int g_failures = 0;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    float uni(float lo, float hi) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return lo + (hi - lo) * float(s >> 8) * (1.0f / 16777216.0f);
    }
    void fill(std::vector<float>& v, float lo, float hi) { for (float& x : v) x = uni(lo, hi); }
};

// ---------------------------------------------------------------- CPU reference

float silu_ref(float x) { return x / (1.0f + std::exp(-x)); }                     // vec.h:1090
float sigmoid_ref(float x) { return 1.0f / (1.0f + std::exp(-x)); }               // unary-ops.cpp:31
float softplus_ref(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); } // unary-ops.cpp:80

struct Weights {
    std::vector<float> conv_w, dt, a, norm_w;
    explicit Weights(const GdnLayout& L)
        : conv_w(size_t(L.dims.conv_dim) * kGdnConvK), dt(L.dims.v_heads), a(L.dims.v_heads),
          norm_w(D) {}
};

struct Inputs {   // T tokens, laid out with the test strides
    int T = 0;
    std::vector<float> qkv, ba, z;
};

struct Outputs {  // packed (stride-free) per-token outputs
    std::vector<float> silu, conv, beta, g, o, out;
    void resize(int T, const GdnLayout& L) {
        silu.assign(size_t(T) * L.dims.conv_dim, 0); conv.assign(size_t(T) * L.dims.conv_dim, 0);
        beta.assign(size_t(T) * L.dims.v_heads, 0); g.assign(size_t(T) * L.dims.v_heads, 0);
        o.assign(size_t(T) * L.dims.value_dim, 0); out.assign(size_t(T) * L.dims.value_dim, 0);
    }
};

struct State {
    std::vector<float> conv, ssm;
    explicit State(const GdnLayout& L)
        : conv(gdn_conv_state_floats(L.dims)), ssm(gdn_state_floats(L.dims)) {}   // [3][C]; [h][j][i]
};

// ggml rms_norm (ops.cpp) row kernel: double sum, float mean, scale = 1/sqrtf(mean + eps).
float rms_scale(const float* x, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += double(x[i] * x[i]);
    const float mean = float(sum / n);
    return 1.0f / std::sqrt(mean + eps);
}

// One token through the whole layer, exactly in the reference's op order.
void cpu_step(const GdnLayout& L, const Weights& w, State& st, const float* qkv,
              const float* beta_raw, const float* alpha_raw, const float* z, Outputs& o, int t) {
    const int C = L.dims.conv_dim, HV = L.dims.v_heads;
    float* silu = &o.silu[size_t(t) * C];
    float* conv = &o.conv[size_t(t) * C];
    // ssm_conv: window = [state slots 0..2 | x_t], sumf over k in order (ops.cpp:9981-9988).
    for (int c = 0; c < C; ++c) {
        const float win[4] = {st.conv[0 * C + c], st.conv[1 * C + c], st.conv[2 * C + c], qkv[c]};
        float sumf = 0.0f;
        for (int k = 0; k < kGdnConvK; ++k) sumf += win[k] * w.conv_w[size_t(c) * kGdnConvK + k];
        silu[c] = silu_ref(sumf);
        conv[c] = silu[c];
    }
    // The conv state keeps the last 3 raw inputs (build_conv_state_store of conv_input).
    for (int c = 0; c < C; ++c) {
        st.conv[0 * C + c] = st.conv[1 * C + c];
        st.conv[1 * C + c] = st.conv[2 * C + c];
        st.conv[2 * C + c] = qkv[c];
    }
    // build_gdn_l2_norm: ggml_scale(ggml_rms_norm(x, eps / n), 1 / sqrt(n)) on q and k heads.
    for (int hd = 0; hd < L.qk_heads(); ++hd) {
        float* x = conv + size_t(hd) * D;
        const float scale = rms_scale(x, D, kEps / float(D));
        for (int i = 0; i < D; ++i) x[i] = (x[i] * scale) * (1.0f / std::sqrt(float(D)));
    }
    // Gates.
    for (int h = 0; h < HV; ++h) {
        o.beta[size_t(t) * HV + h] = sigmoid_ref(beta_raw[h]);
        o.g[size_t(t) * HV + h] = softplus_ref(alpha_raw[h] + w.dt[h]) * w.a[h];
    }
    // gated_delta_net, scalar g, K = 1 (ops.cpp:11206-11271).
    const float scale = 1.0f / std::sqrt(float(D));
    const float* q_all = conv + L.q_off();
    const float* k_all = conv + L.k_off();
    const float* v_all = conv + L.v_off();
    std::vector<float> delta(D);
    for (int iv1 = 0; iv1 < HV; ++iv1) {
        const int iq1 = L.q_head_of(iv1);   // tiled broadcast (ops.cpp:11210-11211)
        const int ik1 = L.k_head_of(iv1);
        const float* q_d = q_all + size_t(iq1) * D;
        const float* k_d = k_all + size_t(ik1) * D;
        const float* v_d = v_all + size_t(iv1) * D;
        const float beta_val = o.beta[size_t(t) * HV + iv1];
        const float g_val = o.g[size_t(t) * HV + iv1];
        float* s_out = &st.ssm[size_t(iv1) * D * D];
        const float eg = std::exp(g_val);
        for (int e = 0; e < D * D; ++e) s_out[e] *= eg;
        for (int j = 0; j < D; ++j) {
            float sum = 0.0f;
            for (int i = 0; i < D; ++i) sum += s_out[j * D + i] * k_d[i];
            delta[j] = (v_d[j] - sum) * beta_val;
        }
        for (int j = 0; j < D; ++j)
            for (int i = 0; i < D; ++i) s_out[j * D + i] += k_d[i] * delta[j];
        float* attn = &o.o[L.out_at(t, iv1)];
        for (int j = 0; j < D; ++j) {
            float sum = 0.0f;
            for (int i = 0; i < D; ++i) sum += s_out[j * D + i] * q_d[i];
            attn[j] = sum * scale;
        }
        // build_norm_gated: rms_norm(o) * ssm_norm * sigmoid(z) (qwen4exp.cpp:706-716).
        const float rs = rms_scale(attn, D, kEps);
        float* y = &o.out[L.out_at(t, iv1)];
        for (int j = 0; j < D; ++j)
            y[j] = (attn[j] * rs * w.norm_w[j]) * sigmoid_ref(z[size_t(iv1) * D + j]);
    }
}

void cpu_run(const GdnLayout& L, const Weights& w, State& st, const Inputs& in, Outputs& o) {
    o.resize(in.T, L);
    for (int t = 0; t < in.T; ++t)
        cpu_step(L, w, st, &in.qkv[L.q_at(t)], &in.ba[L.beta_at(t, 0)], &in.ba[L.alpha_merged_at(t, 0)],
                 &in.z[L.z_at(t, 0)], o, t);
}

// ---------------------------------------------------------------- GPU harness

struct DevBuf {
    float* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) { check_cuda(cudaMalloc(&p, count * 4), "cudaMalloc"); }
    ~DevBuf() { if (p) (void)cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void up(const std::vector<float>& h) { check_cuda(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "H2D"); }
    void down(std::vector<float>& h) const { h.resize(n); check_cuda(cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost), "D2H"); }
};

struct Gpu {
    static constexpr int kMaxT = 64;
    const GdnLayout& L;
    DevBuf conv_w, dt, a, norm_w;
    DevBuf conv_state, ssm;
    DevBuf qkv, ba, z;
    DevBuf silu, conv;
    DevBuf beta, g;
    DevBuf o, out;

    explicit Gpu(const GdnLayout& layout)
        : L(layout),
          conv_w(size_t(L.dims.conv_dim) * kGdnConvK), dt(L.dims.v_heads), a(L.dims.v_heads), norm_w(D),
          conv_state(gdn_conv_state_floats(L.dims)), ssm(gdn_state_floats(L.dims)),
          qkv(size_t(kMaxT) * L.qkv_stride), ba(size_t(kMaxT) * L.ba_stride),
          z(size_t(kMaxT) * L.z_stride), silu(size_t(kMaxT) * L.dims.conv_dim),
          conv(size_t(kMaxT) * L.dims.conv_dim), beta(size_t(kMaxT) * L.dims.v_heads),
          g(size_t(kMaxT) * L.dims.v_heads), o(size_t(kMaxT) * L.dims.value_dim),
          out(size_t(kMaxT) * L.dims.value_dim) {}

    void load_weights(const Weights& w) { conv_w.up(w.conv_w); dt.up(w.dt); a.up(w.a); norm_w.up(w.norm_w); }
    void load_state(const State& s) { conv_state.up(s.conv); ssm.up(s.ssm); }
    void read_state(State& s) const { conv_state.down(s.conv); ssm.down(s.ssm); }

    // Tokens [t0, t0 + n) of `in` in one pair of launches; outputs land at rows t0.. of the
    // device output buffers, so several launches fill one Outputs.
    void run(const Inputs& in, int t0, int n) {
        check_cuda(cudaMemcpy(qkv.p, &in.qkv[L.q_at(t0)], size_t(n) * L.qkv_stride * 4,
                              cudaMemcpyHostToDevice), "H2D qkv");
        check_cuda(cudaMemcpy(ba.p, &in.ba[L.beta_at(t0, 0)], size_t(n) * L.ba_stride * 4,
                              cudaMemcpyHostToDevice), "H2D ba");
        check_cuda(cudaMemcpy(z.p, &in.z[L.z_at(t0, 0)], size_t(n) * L.z_stride * 4,
                              cudaMemcpyHostToDevice), "H2D z");
        GdnConvArgs ca;
        ca.dims = L.dims;
        ca.qkv = qkv.p; ca.qkv_stride = L.qkv_stride; ca.conv_w = conv_w.p; ca.conv_state = conv_state.p;
        ca.out = conv.p + size_t(t0) * L.dims.conv_dim;
        ca.silu_out = silu.p + size_t(t0) * L.dims.conv_dim; ca.T = n; ca.eps = kEps;
        check_cuda(launch_gdn_conv(ca, nullptr), "launch_gdn_conv");
        GdnDeltaArgs da;
        da.dims = L.dims;
        da.qkv_conv = conv.p + size_t(t0) * L.dims.conv_dim;
        da.beta_raw = ba.p; da.alpha_raw = ba.p + L.dims.v_heads; da.ba_stride = L.ba_stride;
        da.dt_bias = dt.p; da.ssm_a = a.p; da.z = z.p; da.z_stride = L.z_stride; da.norm_w = norm_w.p;
        da.state = ssm.p; da.out = out.p + size_t(t0) * L.dims.value_dim;
        da.o_raw = o.p + size_t(t0) * L.dims.value_dim;
        da.beta_out = beta.p + size_t(t0) * L.dims.v_heads; da.g_out = g.p + size_t(t0) * L.dims.v_heads;
        da.T = n; da.eps = kEps;
        check_cuda(launch_gdn_delta(da, nullptr), "launch_gdn_delta");
        check_cuda(cudaDeviceSynchronize(), "sync");
    }

    void read_outputs(Outputs& r, int T) const {
        auto rd = [](const DevBuf& b, std::vector<float>& h, size_t count) {
            h.resize(count);
            check_cuda(cudaMemcpy(h.data(), b.p, count * 4, cudaMemcpyDeviceToHost), "D2H out");
        };
        const int C = L.dims.conv_dim, HV = L.dims.v_heads, V = L.dims.value_dim;
        rd(silu, r.silu, size_t(T) * C); rd(conv, r.conv, size_t(T) * C);
        rd(beta, r.beta, size_t(T) * HV); rd(g, r.g, size_t(T) * HV);
        rd(o, r.o, size_t(T) * V); rd(out, r.out, size_t(T) * V);
    }
};

// ---------------------------------------------------------------- comparisons

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        num += d * d; den += double(ref[i]) * double(ref[i]);
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

double max_abs_ratio(const std::vector<float>& got, const std::vector<float>& ref) {
    double mx = 0, mref = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        mx = std::fmax(mx, std::fabs(double(got[i]) - double(ref[i])));
        mref = std::fmax(mref, std::fabs(double(ref[i])));
    }
    return mref > 0 ? mx / mref : mx;
}

void expect_close(const char* check, const char* name, const std::vector<float>& got,
                  const std::vector<float>& ref, double tol, bool elementwise) {
    bool finite = got.size() == ref.size();
    for (size_t i = 0; finite && i < got.size(); ++i) finite = std::isfinite(got[i]);
    const double err = finite ? (elementwise ? max_abs_ratio(got, ref) : rel_l2(got, ref)) : INFINITY;
    const bool ok = err <= tol;
    std::printf("%s %s %-10s %s = %.3e (tol %.1e)\n", ok ? "PASS" : "FAIL", check, name,
                elementwise ? "max_abs/max|ref|" : "rel_l2", err, tol);
    if (!ok) ++g_failures;
}

void expect_bitwise(const char* check, const char* name, const std::vector<float>& a,
                    const std::vector<float>& b) {
    const bool ok = a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    size_t diff = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
    std::printf("%s %s %-10s bitwise (%zu of %zu differ)\n", ok ? "PASS" : "FAIL", check, name, diff, a.size());
    if (!ok) ++g_failures;
}

void compare_outputs(const char* check, const Outputs& got, const Outputs& ref, double tol_vec) {
    expect_close(check, "silu", got.silu, ref.silu, 1e-5, true);
    expect_close(check, "conv_l2", got.conv, ref.conv, 1e-5, true);
    expect_close(check, "beta", got.beta, ref.beta, 1e-5, true);
    expect_close(check, "g", got.g, ref.g, 1e-5, true);
    expect_close(check, "o", got.o, ref.o, tol_vec, false);
    expect_close(check, "out", got.out, ref.out, tol_vec, false);
}

void compare_bitwise(const char* check, const Outputs& a, const Outputs& b) {
    expect_bitwise(check, "silu", a.silu, b.silu);
    expect_bitwise(check, "conv_l2", a.conv, b.conv);
    expect_bitwise(check, "beta", a.beta, b.beta);
    expect_bitwise(check, "g", a.g, b.g);
    expect_bitwise(check, "o", a.o, b.o);
    expect_bitwise(check, "out", a.out, b.out);
}

Inputs make_inputs(Rng& rng, const GdnLayout& L, int T) {
    Inputs in;
    in.T = T;
    in.qkv.resize(size_t(T) * L.qkv_stride);
    in.ba.resize(size_t(T) * L.ba_stride);
    in.z.resize(size_t(T) * L.z_stride);
    rng.fill(in.qkv, -2.0f, 2.0f);
    rng.fill(in.ba, -3.0f, 3.0f);
    rng.fill(in.z, -3.0f, 3.0f);
    return in;
}

// ---------------------------------------------------------------- timing

void bench(const GdnLayout& L) {
    constexpr int kLayers = 36, kIters = 2000;
    const int HV = L.dims.v_heads;
    Rng rng(0xbe9c4u);
    Weights w(L);
    rng.fill(w.conv_w, -0.5f, 0.5f); rng.fill(w.dt, -1.0f, 1.0f); rng.fill(w.norm_w, 0.8f, 1.2f);
    for (float& x : w.a) x = -std::exp(rng.uni(-2.0f, 0.5f));
    Gpu g(L);
    g.load_weights(w);
    g.load_state(State(L));
    const Inputs in = make_inputs(rng, L, 1);
    g.run(in, 0, 1);   // stage one token's inputs in the device buffers
    std::vector<DevBuf*> conv_states, states;
    for (int l = 0; l < kLayers; ++l) {
        conv_states.push_back(new DevBuf(gdn_conv_state_floats(L.dims)));
        states.push_back(new DevBuf(gdn_state_floats(L.dims)));
        check_cuda(cudaMemset(conv_states.back()->p, 0, gdn_conv_state_floats(L.dims) * 4), "memset");
        check_cuda(cudaMemset(states.back()->p, 0, gdn_state_floats(L.dims) * 4), "memset");
    }
    auto step = [&](int l, int which) {   // which: 0 both, 1 conv only, 2 delta only
        GdnConvArgs ca;
        ca.dims = L.dims;
        ca.qkv = g.qkv.p; ca.qkv_stride = L.qkv_stride; ca.conv_w = g.conv_w.p; ca.conv_state = conv_states[l]->p;
        ca.out = g.conv.p; ca.T = 1;
        GdnDeltaArgs da;
        da.dims = L.dims;
        da.qkv_conv = g.conv.p; da.beta_raw = g.ba.p; da.alpha_raw = g.ba.p + HV; da.ba_stride = L.ba_stride;
        da.dt_bias = g.dt.p; da.ssm_a = g.a.p; da.z = g.z.p; da.z_stride = L.z_stride; da.norm_w = g.norm_w.p;
        da.state = states[l]->p; da.out = g.out.p; da.T = 1;
        if (which != 2) check_cuda(launch_gdn_conv(ca, nullptr), "bench conv");
        if (which != 1) check_cuda(launch_gdn_delta(da, nullptr), "bench delta");
    };
    cudaEvent_t e0, e1;
    check_cuda(cudaEventCreate(&e0), "event"); check_cuda(cudaEventCreate(&e1), "event");
    // The desktop GPU idles at low clocks: ramp it with ~0.1 s of steps before any timing.
    for (int i = 0; i < 4000; ++i) step(i % kLayers, 0);
    check_cuda(cudaDeviceSynchronize(), "sync");
    const char* kind[3] = {"conv+delta", "conv", "delta"};
    for (int which = 0; which < 3; ++which) {
        for (int cold = 0; cold < 2; ++cold) {
            for (int i = 0; i < 100; ++i) step(cold ? i % kLayers : 0, which);   // warm-up
            check_cuda(cudaEventRecord(e0, nullptr), "record");
            for (int i = 0; i < kIters; ++i) step(cold ? i % kLayers : 0, which);
            check_cuda(cudaEventRecord(e1, nullptr), "record");
            check_cuda(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            check_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            std::printf("PERF decode %-10s %s: %.2f us/layer (%d back-to-back steps, events)\n",
                        kind[which], cold ? "cold (36 states rotated)" : "hot (1 state)           ",
                        ms * 1000.0f / kIters, kIters);
        }
    }
    // One isolated step per layer: nothing queued ahead of it, launch latency included.
    float total = 0;
    for (int i = 0; i < kLayers; ++i) {
        check_cuda(cudaDeviceSynchronize(), "sync");
        check_cuda(cudaEventRecord(e0, nullptr), "record");
        step(i, 0);
        check_cuda(cudaEventRecord(e1, nullptr), "record");
        check_cuda(cudaEventSynchronize(e1), "sync");
        float ms = 0;
        check_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        total += ms;
    }
    std::printf("PERF decode conv+delta isolated cold: %.2f us/layer (mean of %d single steps, events)\n",
                total * 1000.0f / kLayers, kLayers);
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
    for (DevBuf* b : conv_states) delete b;
    for (DevBuf* b : states) delete b;
}

// ---------------------------------------------------------------- oracle (E)

std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const std::streamsize n = f.tellg();
    std::vector<float> v(size_t(n) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * 4));
    return v;
}

bool gguf_f32(const nt::GGUFLoader& ld, const std::string& name, size_t count, std::vector<float>& out) {
    const nt::GGUFTensorInfo* ti = ld.tensor_info(name);
    if (!ti || ti->ggml_type != nt::GGMLType::F32 || ti->nbytes != count * 4) {
        std::printf("FAIL E tensor %s missing or not F32[%zu]\n", name.c_str(), count);
        return false;
    }
    out.resize(count);
    std::memcpy(out.data(), ld.tensor_data(name), count * 4);
    return true;
}

int run_oracle(const std::string& dir, const std::string& gguf, int layer) {
    // The llama.cpp oracle dump is the Flash-Next model; keep its geometry here.
    const GdnLayout L = gdn_layout(gdn_padded_case("flash-next", kFlashNextDims));
    const int C = L.dims.conv_dim, HV = L.dims.v_heads, V = L.dims.value_dim;
    const std::string sfx = "-" + std::to_string(layer) + ".bin";
    const std::vector<float> qkv = read_f32(dir + "/linear_attn_qkv_mixed" + sfx);
    const std::vector<float> z = read_f32(dir + "/z" + sfx);
    const std::vector<float> beta = read_f32(dir + "/beta_sigmoid" + sfx);
    const std::vector<float> gate = read_f32(dir + "/gate" + sfx);
    Outputs ref;
    ref.silu = read_f32(dir + "/conv_output_silu" + sfx);
    const std::vector<float> qn = read_f32(dir + "/q_conv_predelta" + sfx);
    const std::vector<float> kn = read_f32(dir + "/k_conv_predelta" + sfx);
    ref.o = read_f32(dir + "/attn_output" + sfx);
    ref.out = read_f32(dir + "/final_output" + sfx);
    if (qkv.empty() || z.empty() || beta.empty() || gate.empty() || ref.silu.empty() || qn.empty() ||
        kn.empty() || ref.o.empty() || ref.out.empty()) {
        std::printf("SKIP E: oracle dump for layer %d not found in %s\n", layer, dir.c_str());
        return 77;
    }
    const int T = int(qkv.size() / C);
    if (T < 1 || T > Gpu::kMaxT || z.size() != size_t(T) * V || beta.size() != size_t(T) * HV ||
        gate.size() != size_t(T) * HV || ref.silu.size() != size_t(T) * C ||
        qn.size() != size_t(T) * L.dims.key_dim || kn.size() != size_t(T) * L.dims.key_dim ||
        ref.o.size() != size_t(T) * V || ref.out.size() != size_t(T) * V) {
        std::printf("FAIL E: unexpected dump shapes (T = %d)\n", T);
        return 1;
    }

    nt::GGUFLoader ld;
    if (!ld.load(gguf)) {
        std::printf("SKIP E: cannot load %s\n", gguf.c_str());
        return 77;
    }
    const std::string blk = "blk." + std::to_string(layer) + ".";
    Weights w(L);
    if (!gguf_f32(ld, blk + "ssm_conv1d.weight", w.conv_w.size(), w.conv_w) ||
        !gguf_f32(ld, blk + "ssm_a", HV, w.a) || !gguf_f32(ld, blk + "ssm_norm.weight", D, w.norm_w))
        return 1;
    std::fill(w.dt.begin(), w.dt.end(), 0.0f);   // alpha is recovered with the bias folded in

    Inputs in;
    in.T = T;
    in.qkv.assign(size_t(T) * L.qkv_stride, 0.0f);
    in.ba.assign(size_t(T) * L.ba_stride, 0.0f);
    in.z.assign(size_t(T) * L.z_stride, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::memcpy(&in.qkv[L.q_at(t)], &qkv[size_t(t) * C], size_t(C) * 4);
        std::memcpy(&in.z[L.z_at(t, 0)], &z[size_t(t) * V], size_t(V) * 4);
        for (int h = 0; h < HV; ++h) {
            const double b = beta[size_t(t) * HV + h];
            const double sp = double(gate[size_t(t) * HV + h]) / double(w.a[h]);   // softplus(alpha + dt)
            in.ba[L.beta_at(t, h)] = float(std::log(b / (1.0 - b)));
            in.ba[L.alpha_merged_at(t, h)] = float(sp > 20.0 ? sp : std::log(std::expm1(sp)));
        }
    }
    ref.conv.assign(size_t(T) * C, 0.0f);   // only the q and k parts are dumped
    ref.beta = beta;
    ref.g = gate;

    Gpu g(L);
    g.load_weights(w);
    g.load_state(State(L));
    g.run(in, 0, T);
    Outputs got;
    g.read_outputs(got, T);
    std::vector<float> got_q, got_k;
    for (int t = 0; t < T; ++t) {
        got_q.insert(got_q.end(), &got.conv[size_t(t) * C + L.q_off()],
                     &got.conv[size_t(t) * C + L.k_off()]);
        got_k.insert(got_k.end(), &got.conv[size_t(t) * C + L.k_off()],
                     &got.conv[size_t(t) * C + L.v_off()]);
    }
    std::printf("E: layer %d, T = %d, real weights from %s\n", layer, T, gguf.c_str());
    expect_close("E", "silu", got.silu, ref.silu, 1e-5, true);
    expect_close("E", "q_l2", got_q, qn, 1e-5, true);
    expect_close("E", "k_l2", got_k, kn, 1e-5, true);
    expect_close("E", "beta", got.beta, ref.beta, 1e-5, true);
    expect_close("E", "g", got.g, ref.g, 1e-5, true);
    expect_close("E", "o", got.o, ref.o, 1e-5, false);
    expect_close("E", "out", got.out, ref.out, 1e-5, false);
    return g_failures ? 1 : 0;
}

// ---------------------------------------------------------------- one geometry

void run_case(const GdnCase& c, Rng& rng, bool run_bench) {
    const GdnLayout L = gdn_layout(c);
    if (!L.valid()) throw std::runtime_error(std::string("invalid fixture geometry: ") + c.name);
    const std::string tag = std::string("[") + c.name + "]";
    const auto label = [&](const char* check) { return std::string(check) + tag; };

    Weights w(L);
    rng.fill(w.conv_w, -0.5f, 0.5f);
    rng.fill(w.dt, -1.0f, 1.0f);                       // non-zero: a dropped dt bias shows in g
    rng.fill(w.norm_w, 0.8f, 1.2f);
    for (float& x : w.a) x = -std::exp(rng.uni(-2.0f, 0.5f));   // ssm_a = -exp(A_log)
    State s0(L);
    rng.fill(s0.conv, -2.0f, 2.0f);                    // as if a previous ubatch ran
    rng.fill(s0.ssm, -0.1f, 0.1f);                     // non-zero: decay order matters at step 1

    Gpu g(L);
    g.load_weights(w);

    // A. One decode step.
    {
        const Inputs in = make_inputs(rng, L, 1);
        State ref_st(L); ref_st = s0;
        Outputs ref; cpu_run(L, w, ref_st, in, ref);
        g.load_state(s0); g.run(in, 0, 1);
        Outputs got; g.read_outputs(got, 1);
        State got_st(L); g.read_state(got_st);
        compare_outputs(label("A").c_str(), got, ref, 1e-5);
        expect_close(label("A").c_str(), "conv_state", got_st.conv, ref_st.conv, 0.0, true);   // raw copies: exact
        expect_close(label("A").c_str(), "state", got_st.ssm, ref_st.ssm, 1e-5, false);
    }

    // B and C share one 64-token input.
    constexpr int T = 64;
    const Inputs in = make_inputs(rng, L, T);
    Outputs single; State single_st(L);
    g.load_state(s0); g.run(in, 0, T);
    g.read_outputs(single, T); g.read_state(single_st);

    // B. Prefill scan vs 64 decode steps (GPU, bitwise) and vs the CPU reference.
    {
        Outputs steps; State steps_st(L);
        g.load_state(s0);
        for (int t = 0; t < T; ++t) g.run(in, t, 1);
        g.read_outputs(steps, T); g.read_state(steps_st);
        compare_bitwise(label("B").c_str(), single, steps);
        expect_bitwise(label("B").c_str(), "conv_state", single_st.conv, steps_st.conv);
        expect_bitwise(label("B").c_str(), "state", single_st.ssm, steps_st.ssm);

        State ref_st(L); ref_st = s0;
        Outputs ref; cpu_run(L, w, ref_st, in, ref);
        // 64 recurrent steps compound per-step rounding; 1e-4 is 10x the one-step bar.
        compare_outputs(label("B-cpu").c_str(), single, ref, 1e-4);
        expect_close(label("B-cpu").c_str(), "conv_state", single_st.conv, ref_st.conv, 0.0, true);
        expect_close(label("B-cpu").c_str(), "state", single_st.ssm, ref_st.ssm, 1e-4, false);
    }

    // C. Chunk split 16 + 48 vs single shot.
    {
        Outputs split; State split_st(L);
        g.load_state(s0);
        g.run(in, 0, 16);
        g.run(in, 16, T - 16);
        g.read_outputs(split, T); g.read_state(split_st);
        compare_bitwise(label("C").c_str(), single, split);
        expect_bitwise(label("C").c_str(), "conv_state", single_st.conv, split_st.conv);
        expect_bitwise(label("C").c_str(), "state", single_st.ssm, split_st.ssm);
    }

    if (run_bench) bench(L);
}

} // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    if (argc >= 4 && std::strcmp(argv[1], "--oracle") == 0) {
        try {
            const int rc = run_oracle(argv[2], argv[3], argc >= 5 ? std::atoi(argv[4]) : 0);
            std::printf("test_q4x_gdn --oracle: %s\n", rc == 0 ? "all checks passed" : rc == 77 ? "SKIP" : "FAILED");
            return rc;
        } catch (const std::exception& e) {
            std::printf("FAIL exception: %s\n", e.what());
            return 1;
        }
    }
    const bool run_bench = !(argc > 1 && std::strcmp(argv[1], "--no-bench") == 0);
    try {
        Rng rng(0x9d3u);
        bool first = true;
        for (const GdnCase& c : kGdnCases) {
            run_case(c, rng, run_bench && first);
            first = false;
        }
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 1;
    }
    if (g_failures) {
        std::printf("test_q4x_gdn: %d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::puts("test_q4x_gdn: all checks passed");
    return 0;
}

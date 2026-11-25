// qwen4exp router, experts and LM head K2-K8, K26 (DESIGN 5.4). Owner: T1.4.
//
// Failure modes this test must catch (written before the kernels):
//   Router (K7)
//   R1 softmax not max-subtracted (overflow on large logits) or normalized wrong
//   R2 top-k by logits instead of by p, or the wrong k
//   R3 ties broken by higher index, by thread order, or a tied expert dropped
//      or duplicated
//   R4 renorm divides by the softmax sum instead of the top-k sum
//   R5 the 6.103515625e-5 clamp missing, applied as max(sum, 0) or as min
//   R6 expert_weights_scale applied when it is 0 or 1, or not applied otherwise
//   R7 n_expert not a multiple of the CTA size (partial last chunk)
//   Router host mailbox (decode readback, wp3: one wave-wide store instead of n_used serial ones)
//   M1 word k holds another pick's id, or a word is not written (lane/slot mapping)
//   M2 a word carries the wrong tag: the counter advanced twice or not at all per launch, so the host
//      takes a stale word or never takes the fresh one
//   M3 a lane >= n_used writes past host[n_used - 1]
//   M4 the mailbox path changes ids or weights (bitwise against the launch without a mailbox)
//   M5 the only-NaN pick (-1) is not encoded as id field 0
//   GEMV (K2, K3, K4, K5)
//   G1 F32 router GEMV row/column transposed (ffn_gate_inp is [2560, 512]:
//      512 rows of 2560 floats)
//   G2 expert slot k reads another slot's pointer (gate/up/down table offsets)
//   G3 gate and up swapped
//   G4 Q8_0 block stride or fp16 scale offset wrong (34-byte blocks)
//   G5 slices at a misaligned in_off (inventory residues 3584, 1536) misread
//   G6 n = 16 slots (the kernel bound) or a partial first/count range ignored
//   G7 SiLU-GLU clamped (glm5 k_silu_clamp2) or silu(u) * g
//   K2 (Q4X_ACT_Q8)
//   Q1 activation quantizer: wrong amax, id = 1/d where X86 uses 127/amax,
//      roundf where X86 rounds half to even, d not rounded through fp16
//   Q2 int dot overflow or sign error (int8 x int8, -128 present)
//   Q3 per-block term not float(sumi) * (d_w * d_a) (other association)
//   Q4 reduction order not the declared one (Generic sequential / Avx2 8-lane
//      fma + hsum): checked bitwise against the CPU ports
//   Q5 down activations quantized across slot boundaries
//   Weighted sum (K5)
//   S1 sum order depends on which slot completed first
//   S2 product fused into the add (fma) instead of rounded first
//   Shared gate (K8)
//   H1 sigmoid sign, silu instead of sigmoid, or gate applied to moe
//   LM head (K26)
//   A1 argmax tie to the higher index, NaN selected, partial last block skipped
//
// Exit 0 = pass, 1 = fail, 77 = skip (no GPU). Prints one JSON summary line
// (prefix "RESULT ") with the measured errors.

#include "model/qwen4exp/q4x_moe.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

using namespace nt::q4x;

namespace {

int g_fail = 0;
int g_checks = 0;

void check(bool ok, const char* what, const std::string& detail = "") {
    ++g_checks;
    if (!ok) ++g_fail;
    std::printf("%s %s%s%s\n", ok ? "PASS" : "FAIL", what, detail.empty() ? "" : ": ",
                detail.c_str());
}

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template<typename T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { cu(cudaMalloc(&p, count * sizeof(T) + 16), "malloc"); }
    ~Dev() { if (p) (void)cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const T* h, size_t count) { cu(cudaMemcpy(p, h, count * sizeof(T), cudaMemcpyHostToDevice), "h2d"); }
    void up(const std::vector<T>& h) { up(h.data(), h.size()); }
    std::vector<T> down(size_t count) const {
        std::vector<T> h(count);
        cu(cudaMemcpy(h.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
        return h;
    }
};

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
    float uni() { return (next() >> 8) * (1.0f / 16777216.0f); }           // [0, 1)
    float sym() { return 2.0f * uni() - 1.0f; }                              // [-1, 1)
    float gauss() { float a = 0; for (int i = 0; i < 4; ++i) a += sym(); return a * 0.866f; }
};

float h2f(uint16_t h) { __half v; std::memcpy(&v, &h, 2); return __half2float(v); }
uint16_t f2h(float f) { __half v = __float2half_rn(f); uint16_t h; std::memcpy(&h, &v, 2); return h; }

// Random Q8_0 matrix rows x cols (34-byte blocks), int8 in [-128, 127].
void fill_q8(uint8_t* dst, int rows, int cols, Rng& r) {
    const size_t nblk = (size_t)rows * (cols / 32);
    for (size_t b = 0; b < nblk; ++b) {
        const uint16_t d = f2h(std::ldexp(1.0f + r.uni(), -8 - (int)(r.next() % 3)));
        std::memcpy(dst + b * 34, &d, 2);
        for (int i = 0; i < 32; ++i) dst[b * 34 + 2 + i] = (uint8_t)(r.next() >> 24);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// CPU ports. HIP Release compiles this host code with -ffast-math, so keep
// these functions precise (no reassociation, no reciprocal division), and
// write every product and sum through volatile so no FMA is formed where
// ggml has none (gcc contracts by default on the CUDA host side too).
// ---------------------------------------------------------------------------
#if defined(__clang__) && !defined(__HIP_DEVICE_COMPILE__)
#pragma float_control(precise, on, push)
#endif
namespace ref {

float mul_rn(float a, float b) { volatile float r = a * b; return r; }
float add_rn(float a, float b) { volatile float r = a + b; return r; }
float div_rn(float a, float b) { volatile float r = a / b; return r; }

// Correctly rounded fmaf(a, b, c) without relying on the host libm/compiler
// (std::fma came out unfused in the HIP fast-math host build). a * b is exact
// in double (24 + 24 bits); TwoSum gives s + e == a*b + c exactly; the float
// rounding of s is wrong only when s is exactly a float midpoint and e != 0.
float fma_exact(float a, float b, float c) {
    volatile double p = (double)a * (double)b;
    volatile double cc = c;
    volatile double s = p + cc;
    volatile double bp = s - p;
    volatile double t1 = s - bp;
    volatile double e1 = p - t1;
    volatile double e2 = cc - bp;
    volatile double e = e1 + e2;
    float r = (float)s;
    volatile double diff = s - (double)r;
    if (e != 0.0 && diff != 0.0) {
        const float other = diff > 0 ? std::nextafter(r, INFINITY) : std::nextafter(r, -INFINITY);
        volatile double half = ((double)other - (double)r) * 0.5;
        if (diff == half && ((e > 0) == (diff > 0))) r = other;
    }
    return r;
}

// ggml-cpu/arch/x86/quants.c quantize_row_q8_0 (AVX) or ggml-quants.c
// quantize_row_q8_0_ref.
void quantize(const float* x, int n, int8_t* qs, float* d, ActQ8Round round) {
    for (int b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        const float dv = div_rn(amax, 127.0f);
        d[b] = h2f(f2h(dv));
        if (round == ActQ8Round::X86) {
            const float id = amax != 0.0f ? div_rn(127.0f, amax) : 0.0f;
            for (int j = 0; j < 32; ++j) {
                int q = (int)std::nearbyint(mul_rn(x[b * 32 + j], id));
                qs[b * 32 + j] = (int8_t)std::min(127, std::max(-128, q));
            }
        } else {
            const float id = dv != 0.0f ? div_rn(1.0f, dv) : 0.0f;
            for (int j = 0; j < 32; ++j) qs[b * 32 + j] = (int8_t)std::round(mul_rn(x[b * 32 + j], id));
        }
    }
}

int sumi(const uint8_t* blk, const int8_t* a, int lo, int hi) {
    int s = 0;
    for (int i = lo; i < hi; ++i) s += (int)(int8_t)blk[2 + i] * (int)a[i];
    return s;
}

// ggml_vec_dot_q8_0_q8_0_generic (x = weight row, y = activation).
float vec_dot_generic(const uint8_t* row, const int8_t* aq, const float* ad, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t dh; std::memcpy(&dh, blk, 2);
        sumf = add_rn(sumf, mul_rn((float)sumi(blk, aq + b * 32, 0, 32), mul_rn(h2f(dh), ad[b])));
    }
    return sumf;
}

// x86 ggml_vec_dot_q8_0_q8_0 under __AVX2__: mul_sum_i8_pairs_float gives 8
// int32 lanes (elements 4j..4j+3), acc = _mm256_fmadd_ps(d, q, acc), hsum_float_8.
float vec_dot_avx2(const uint8_t* row, const int8_t* aq, const float* ad, int nb) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t dh; std::memcpy(&dh, blk, 2);
        const float dd = mul_rn(h2f(dh), ad[b]);
        for (int j = 0; j < 8; ++j)
            acc[j] = fma_exact(dd, (float)sumi(blk, aq + b * 32, 4 * j, 4 * j + 4), acc[j]);
    }
    float r[4];
    for (int i = 0; i < 4; ++i) r[i] = add_rn(acc[4 + i], acc[i]);   // extractf128 + add_ps
    const float r0 = add_rn(r[0], r[2]), r1 = add_rn(r[1], r[3]);     // movehl + add_ps
    return add_rn(r0, r1);                                             // movehdup + add_ss
}

float vec_dot(const uint8_t* row, const int8_t* aq, const float* ad, int nb, Q8DotOrder o) {
    return o == Q8DotOrder::Generic ? vec_dot_generic(row, aq, ad, nb) : vec_dot_avx2(row, aq, ad, nb);
}

// Q8_0 row . f32 x in double, plus the magnitude sum for an error bound.
double dot_q8f32(const uint8_t* row, const float* x, int cols, double* mag) {
    double s = 0, m = 0;
    for (int b = 0; b < cols / 32; ++b) {
        const uint8_t* blk = row + (size_t)b * 34;
        uint16_t dh; std::memcpy(&dh, blk, 2);
        const double d = h2f(dh);
        for (int i = 0; i < 32; ++i) {
            const double t = d * (int8_t)blk[2 + i] * (double)x[b * 32 + i];
            s += t; m += std::fabs(t);
        }
    }
    if (mag) *mag = m;
    return s;
}

// ggml softmax + argsort_top_k + sum_rows + clamp + div + scale.
void router(const float* in, const RouterParams& p, std::vector<int>& ids,
            std::vector<float>& w, std::vector<float>& probs) {
    const int n = p.n_expert;
    probs.assign(in, in + n);
    if (!p.input_is_probs) {
        float m = -INFINITY;
        for (int e = 0; e < n; ++e) m = std::max(m, in[e]);
        double sum = 0.0;
        for (int e = 0; e < n; ++e) { probs[e] = std::exp(in[e] - m); sum += (double)probs[e]; }
        const float scale = (float)(1.0 / sum);
        for (int e = 0; e < n; ++e) probs[e] = mul_rn(probs[e], scale);
    }
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return probs[a] > probs[b]; });   // ties: lower index
    ids.assign(order.begin(), order.begin() + p.n_used);
    double acc = 0.0;
    for (int k = 0; k < p.n_used; ++k) acc += (double)probs[ids[k]];
    float wsum = std::max((float)acc, kRouterSumClamp);
    w.resize(p.n_used);
    for (int k = 0; k < p.n_used; ++k) {
        w[k] = div_rn(probs[ids[k]], wsum);
        if (p.w_scale != 0.0f && p.w_scale != 1.0f) w[k] = mul_rn(w[k], p.w_scale);
    }
}

float silu_glu(float g, float u) { return mul_rn(div_rn(g, add_rn(1.0f, std::exp(-g))), u); }

float sigmoid(float x) { return div_rn(1.0f, add_rn(1.0f, std::exp(-x))); }

} // namespace ref
#if defined(__clang__) && !defined(__HIP_DEVICE_COMPILE__)
#pragma float_control(pop)
#endif

namespace {

double rel_err(float a, float b) {
    const double den = std::max(std::fabs((double)b), 1e-30);
    return std::fabs((double)a - (double)b) / den;
}

// Mean device time per call in microseconds (informational, not a check).
template<class F>
double time_us(F f, int iters = 20) {
    cudaEvent_t a, b;
    cu(cudaEventCreate(&a), "event");
    cu(cudaEventCreate(&b), "event");
    f();
    cu(cudaDeviceSynchronize(), "warmup");
    cu(cudaEventRecord(a, nullptr), "record");
    for (int i = 0; i < iters; ++i) f();
    cu(cudaEventRecord(b, nullptr), "record");
    cu(cudaEventSynchronize(b), "sync");
    float ms = 0;
    cu(cudaEventElapsedTime(&ms, a, b), "elapsed");
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
    return 1000.0 * ms / iters;
}

struct Stats {
    double k3_router_rel = 0, router_w_rel = 0, router_p_rel = 0;
    double f32_gu_rel = 0, f32_down_rel = 0, silu_rel = 0, shared_rel = 0, head_f32_rel = 0;
    double k2_max_rel = 0;
    long   k2_bitwise_mismatch = 0, k2_values = 0;
    double quant_mode_diffs = 0;
    double us_router = 0, us_experts_f32 = 0, us_experts_q8_avx2 = 0, us_experts_q8_generic = 0;
    double us_head_f32 = 0, us_head_q8_avx2 = 0;
} st;

// ------------------------------------------------------------------ K2 ----

void test_quantizer() {
    // Crafted block: amax = 127 so id = 1 in both modes; halves split the modes.
    std::vector<float> x(64);
    const float halves[] = {2.5f, -2.5f, 3.5f, -0.5f, 0.5f, 126.5f, -126.5f, 127.0f};
    for (int i = 0; i < 32; ++i) x[i] = halves[i % 8];
    Rng r(7);
    for (int i = 32; i < 64; ++i) x[i] = r.gauss() * 3.0f;
    Dev<float> dx(64); dx.up(x);
    Dev<int8_t> dq(64); Dev<float> dd(2);
    for (ActQ8Round mode : {ActQ8Round::X86, ActQ8Round::Ref}) {
        launch_q8_act_quantize(dx.p, 64, dq.p, dd.p, mode, nullptr);
        cu(cudaDeviceSynchronize(), "quantize");
        auto q = dq.down(64); auto d = dd.down(2);
        std::vector<int8_t> rq(64); std::vector<float> rd(2);
        ref::quantize(x.data(), 64, rq.data(), rd.data(), mode);
        const bool same = !std::memcmp(q.data(), rq.data(), 64) && !std::memcmp(d.data(), rd.data(), 8);
        check(same, mode == ActQ8Round::X86 ? "Q1 quantize X86 crafted halves bitwise"
                                            : "Q1 quantize Ref crafted halves bitwise");
        if (mode == ActQ8Round::X86)
            check(q[0] == 2 && q[1] == -2 && q[2] == 4 && q[3] == 0 && q[5] == 126,
                  "Q1 X86 rounds half to even", "q[0..5]=" + std::to_string(q[0]) + "," +
                  std::to_string(q[1]) + "," + std::to_string(q[2]) + "," + std::to_string(q[3]));
        else
            check(q[0] == 3 && q[1] == -3 && q[2] == 4 && q[3] == -1 && q[5] == 127,
                  "Q1 Ref rounds half away from zero");
    }
    // Random activations, realistic size: both modes bitwise, and the modes
    // must actually differ somewhere (otherwise the mode check is vacuous).
    const int n = 2560 * 16;
    std::vector<float> xr(n);
    for (auto& v : xr) v = r.gauss() * std::ldexp(1.0f, (int)(r.next() % 8) - 4);
    Dev<float> dxr(n); dxr.up(xr);
    Dev<int8_t> dqr(n); Dev<float> ddr(n / 32);
    std::vector<int8_t> q_x86;
    for (ActQ8Round mode : {ActQ8Round::X86, ActQ8Round::Ref}) {
        launch_q8_act_quantize(dxr.p, n, dqr.p, ddr.p, mode, nullptr);
        cu(cudaDeviceSynchronize(), "quantize");
        auto q = dqr.down(n); auto d = ddr.down(n / 32);
        std::vector<int8_t> rq(n); std::vector<float> rd(n / 32);
        ref::quantize(xr.data(), n, rq.data(), rd.data(), mode);
        check(!std::memcmp(q.data(), rq.data(), n) && !std::memcmp(d.data(), rd.data(), rd.size() * 4),
              mode == ActQ8Round::X86 ? "Q1 quantize X86 random bitwise" : "Q1 quantize Ref random bitwise");
        if (mode == ActQ8Round::X86) q_x86 = q;
        else {
            long diff = 0;
            for (int i = 0; i < n; ++i) diff += q[i] != q_x86[i];
            st.quant_mode_diffs = (double)diff;   // measurement: 127/amax vs 1/d rarely differ
        }
    }
    // id = 127/amax (X86) vs id = 1/(amax/127): search a block where only
    // that choice changes a quantized value (round-half-even fixed), so a
    // quantizer using 1/d under X86 fails this check.
    std::vector<float> xs(32, 0.0f);
    bool found = false;
    int8_t want = 0;
    for (int t = 0; t < 2000000 && !found; ++t) {
        const float amax = 0.5f + 1.5f * r.uni();
        const float xv = ((float)(r.next() % 127) + 0.5f) * (amax / 127.0f) *
                         (1.0f + (float)((int)(r.next() % 9) - 4) * 1.2e-7f);
        if (!(std::fabs(xv) < amax)) continue;
        const float id_x86 = ref::div_rn(127.0f, amax);
        const float id_ref = ref::div_rn(1.0f, ref::div_rn(amax, 127.0f));
        const float q1 = std::nearbyint(ref::mul_rn(xv, id_x86));
        const float q2 = std::nearbyint(ref::mul_rn(xv, id_ref));
        if (q1 != q2) { xs[0] = amax; xs[1] = xv; want = (int8_t)q1; found = true; }
    }
    check(found, "Q1 found a block where 127/amax and 1/d disagree");
    if (found) {
        Dev<float> dxs(32); dxs.up(xs);
        Dev<int8_t> dqs(32); Dev<float> dds(1);
        launch_q8_act_quantize(dxs.p, 32, dqs.p, dds.p, ActQ8Round::X86, nullptr);
        cu(cudaDeviceSynchronize(), "quantize");
        const int8_t got = dqs.down(32)[1];
        check(got == want, "Q1 X86 quantizer uses id = 127/amax",
              std::to_string(got) + " vs " + std::to_string(want));
    }
}

// K2 GEMV against the CPU ports, bitwise and at rel 1e-6.
void k2_compare(const std::vector<float>& gpu, const std::vector<float>& cpu, const char* what) {
    long mism = 0; double mx = 0;
    for (size_t i = 0; i < gpu.size(); ++i) {
        if (std::memcmp(&gpu[i], &cpu[i], 4)) ++mism;
        mx = std::max(mx, rel_err(gpu[i], cpu[i]));
    }
    st.k2_bitwise_mismatch += mism; st.k2_values += (long)gpu.size();
    st.k2_max_rel = std::max(st.k2_max_rel, mx);
    char buf[160];
    std::snprintf(buf, sizeof buf, "rows=%zu bitwise_mismatch=%ld max_rel=%.3g", gpu.size(), mism, mx);
    check(mx <= 1e-6 && mism == 0, what, buf);
}

void test_k2_gemv() {
    struct Shape { int rows, cols; const char* name; };
    const Shape shapes[] = {{640, 2560, "gate/up 640x2560"}, {2560, 640, "down 2560x640"},
                            {1001, 2560, "1001x2560 (rows % 8 != 0)"}};
    Rng r(11);
    for (const Shape& s : shapes) {
        const size_t wbytes = (size_t)s.rows * (s.cols / 32) * 34;
        std::vector<uint8_t> W(wbytes); fill_q8(W.data(), s.rows, s.cols, r);
        std::vector<float> x(s.cols);
        for (auto& v : x) v = r.gauss();
        Dev<uint8_t> dW(wbytes); dW.up(W);
        Dev<float> dx(s.cols); dx.up(x);
        Dev<int8_t> dq(s.cols); Dev<float> dd(s.cols / 32); Dev<float> dy(s.rows);
        launch_q8_act_quantize(dx.p, s.cols, dq.p, dd.p, ActQ8Round::X86, nullptr);
        std::vector<int8_t> rq(s.cols); std::vector<float> rd(s.cols / 32);
        ref::quantize(x.data(), s.cols, rq.data(), rd.data(), ActQ8Round::X86);
        for (Q8DotOrder o : {Q8DotOrder::Generic, Q8DotOrder::Avx2}) {
            launch_q8q8_gemv(dW.p, Q8Act{dq.p, dd.p}, dy.p, s.rows, s.cols, o, nullptr);
            cu(cudaDeviceSynchronize(), "q8q8");
            auto y = dy.down(s.rows);
            std::vector<float> yr(s.rows);
            for (int i = 0; i < s.rows; ++i)
                yr[i] = ref::vec_dot(W.data() + (size_t)i * (s.cols / 32) * 34, rq.data(), rd.data(), s.cols / 32, o);
            std::string what = std::string("Q2-Q4 K2 ") + (o == Q8DotOrder::Generic ? "Generic " : "Avx2 ") + s.name +
                               " vs CPU vec_dot_q8_0_q8_0 port";
            k2_compare(y, yr, what.c_str());
            if (o == Q8DotOrder::Avx2) {
                // The two orders must be distinguishable, or Q4 cannot fail.
                long differ = 0;
                for (int i = 0; i < s.rows; ++i) {
                    const float g = ref::vec_dot_generic(W.data() + (size_t)i * (s.cols / 32) * 34,
                                                         rq.data(), rd.data(), s.cols / 32);
                    differ += std::memcmp(&g, &yr[i], 4) != 0;
                }
                check(differ > 0, "Q4 Generic and Avx2 orders differ on this data",
                      std::to_string(differ) + " of " + std::to_string(s.rows) + " rows");
            }
        }
    }
}

// ------------------------------------------------------------------ K7 ----

void router_case(const char* name, const std::vector<float>& in, RouterParams p,
                 const std::vector<int>* expect_ids = nullptr) {
    Dev<float> din(in.size()); din.up(in);
    Dev<int32_t> dids(p.n_used); Dev<float> dw(p.n_used); Dev<float> dp(p.n_expert);
    launch_router_topk(din.p, p, dids.p, dw.p, dp.p, nullptr);
    cu(cudaDeviceSynchronize(), "router");
    auto ids = dids.down(p.n_used); auto w = dw.down(p.n_used); auto pr = dp.down(p.n_expert);
    std::vector<int> rids; std::vector<float> rw, rp;
    ref::router(in.data(), p, rids, rw, rp);
    bool ids_ok = true;
    for (int k = 0; k < p.n_used; ++k) ids_ok &= ids[k] == rids[k];
    double wr = 0, prr = 0;
    for (int k = 0; k < p.n_used; ++k) wr = std::max(wr, rel_err(w[k], rw[k]));
    for (int e = 0; e < p.n_expert; ++e) prr = std::max(prr, rel_err(pr[e], rp[e]));
    st.router_w_rel = std::max(st.router_w_rel, wr);
    st.router_p_rel = std::max(st.router_p_rel, prr);
    std::string detail = "ids";
    for (int k = 0; k < p.n_used; ++k) detail += " " + std::to_string(ids[k]);
    char buf[96];
    std::snprintf(buf, sizeof buf, " | w_rel=%.3g p_rel=%.3g", wr, prr);
    detail += buf;
    bool exp_ok = true;
    if (expect_ids) for (int k = 0; k < p.n_used; ++k) exp_ok &= ids[k] == (*expect_ids)[k];
    // GPU and CPU expf may differ by an ulp or two.
    check(ids_ok && exp_ok && wr <= 2e-6 && prr <= 2e-6, name, detail);
}

void test_router() {
    Rng r(3);
    // G1 + random router: real F32 layout [2560, 512] = 512 rows of 2560.
    const int H = 2560, E = 512;
    std::vector<float> W((size_t)E * H), x(H);
    for (auto& v : W) v = r.gauss() * 0.02f;
    for (auto& v : x) v = r.gauss();
    Dev<float> dW(W.size()); dW.up(W);
    Dev<float> dx(H); dx.up(x);
    Dev<float> dl(E);
    launch_f32_gemv(dW.p, dx.p, dl.p, E, H, nullptr);
    cu(cudaDeviceSynchronize(), "router gemv");
    auto logits = dl.down(E);
    double worst = 0;
    for (int e = 0; e < E; ++e) {
        double s = 0, m = 0;
        for (int c = 0; c < H; ++c) { const double t = (double)W[(size_t)e * H + c] * x[c]; s += t; m += std::fabs(t); }
        worst = std::max(worst, std::fabs(logits[e] - s) / m);
    }
    st.k3_router_rel = worst;
    check(worst <= 4e-6, "G1 K3 F32 router GEMV [2560,512] vs CPU double (err / sum|terms|)",
          std::to_string(worst));
    RouterParams p;
    router_case("R2 router softmax top-10 renorm on GEMV logits", logits, p);
    {
        Dev<int32_t> di(10); Dev<float> dwt(10);
        st.us_router = time_us([&] {
            launch_f32_gemv(dW.p, dx.p, dl.p, E, H, nullptr);
            launch_router_topk(dl.p, p, di.p, dwt.p, nullptr, nullptr);
        });
    }

    // R3 ties: 4 experts at 3.0, 12 at 2.0 (order of indices scrambled).
    std::vector<float> t(E, 0.0f);
    for (int e : {500, 7, 300, 64}) t[e] = 3.0f;
    for (int e : {511, 9, 8, 256, 255, 100, 1, 499, 77, 78, 300 + 1, 2}) t[e] = 2.0f;
    std::vector<int> want = {7, 64, 300, 500, 1, 2, 8, 9, 77, 78};
    router_case("R3 ties broken by lower index", t, p, &want);
    std::vector<float> flat(E, 1.0f);
    std::vector<int> want_flat(10); std::iota(want_flat.begin(), want_flat.end(), 0);
    router_case("R3 all 512 tied -> ids 0..9, w = 0.1", flat, p, &want_flat);
    // R1 large logits (no max subtraction overflows expf).
    std::vector<float> big(E);
    for (auto& v : big) v = 1000.0f + r.gauss() * 4.0f;
    router_case("R1 large logits (1000 +- 4)", big, p);
    // R5 clamp through the probabilities entry point.
    RouterParams pp = p; pp.input_is_probs = true;
    std::vector<float> tiny(E, 1e-7f);
    for (int k = 0; k < 10; ++k) tiny[k * 37] = 1e-6f * (float)(k + 1);   // top-10 sum 5.5e-5 < 6.1e-5
    router_case("R5 clamp: top-10 sum 5.5e-5 is clamped to 6.103515625e-5", tiny, pp);
    {
        Dev<float> din(E); din.up(tiny);
        Dev<int32_t> di(10); Dev<float> dw(10);
        launch_router_topk(din.p, pp, di.p, dw.p, nullptr, nullptr);
        cu(cudaDeviceSynchronize(), "router clamp");
        auto w = dw.down(10);
        const float expect0 = 1e-5f / kRouterSumClamp;   // id 9*37 has p = 1e-5
        check(std::fabs(w[0] - expect0) <= 1e-6f * expect0, "R5 clamp value: w0 = p0 / 6.1e-5",
              std::to_string(w[0]) + " vs " + std::to_string(expect0));
    }
    std::vector<float> above(E, 1e-7f);
    for (int k = 0; k < 10; ++k) above[k * 41] = 2e-5f * (float)(k + 1);  // sum 1.1e-3, unclamped
    router_case("R4/R5 unclamped small sum renormalizes by the top-10 sum", above, pp);
    // R6 scale.
    for (float sc : {0.0f, 1.0f, 2.5f}) {
        RouterParams ps = p; ps.w_scale = sc;
        std::string name = "R6 expert_weights_scale = " + std::to_string(sc);
        router_case(name.c_str(), logits, ps);
    }
    // R7 n_expert 300, n_used 16.
    RouterParams p7; p7.n_expert = 300; p7.n_used = 16;
    std::vector<float> l7(logits.begin(), logits.begin() + 300);
    router_case("R7 n_expert 300, n_used 16", l7, p7);

    // R8/R9 (y5, the rank form of the top-k): NaN entries are never picked; with fewer than n_used
    // non-NaN entries, -inf entries are picked (lower index first) and the rounds left over give id -1
    // and weight 0; +0 and -0 tie and go by index. Expected ids from the rule itself, on the host.
    auto nan_case = [&](const char* name, const std::vector<float>& v, const std::vector<int>& want) {
        RouterParams q; q.input_is_probs = true; q.n_expert = (int)v.size();
        Dev<float> din(v.size()); din.up(v);
        Dev<int32_t> di(q.n_used); Dev<float> dw(q.n_used);
        launch_router_topk(din.p, q, di.p, dw.p, nullptr, nullptr);
        cu(cudaDeviceSynchronize(), "router NaN");
        const auto ids = di.down(q.n_used);
        const auto w = dw.down(q.n_used);
        bool ok = ids == want;
        std::string d = "ids";
        for (int k = 0; k < q.n_used; ++k) {
            d += " " + std::to_string(ids[k]);
            if (want[k] < 0) ok &= w[k] == 0.0f;
        }
        check(ok, name, d);
    };
    {
        std::vector<float> v(E, 1e-4f);
        for (int e : {0, 3, 5, 100, 200, 511}) v[e] = NAN;
        for (int k = 0; k < 10; ++k) v[k * 50 + 1] = 0.05f * (float)(10 - k);   // 1, 51, ..., 451 descending
        nan_case("R8 NaN entries never picked", v, {1, 51, 101, 151, 201, 251, 301, 351, 401, 451});
        std::vector<float> u(E, NAN);
        u[40] = 0.5f; u[7] = 0.25f; u[300] = 0.0f; u[9] = -0.0f; u[12] = -INFINITY; u[2] = -INFINITY;
        nan_case("R9 4 finite (+0/-0 tie by index), 2 -inf, the rest NaN", u, {40, 7, 9, 300, 2, 12, -1, -1, -1, -1});
        // R10: n_expert 40 (not a multiple of 32): the lanes' slots past n must never win.
        std::vector<float> s(40, NAN);
        s[39] = 0.5f; s[0] = 0.25f; s[33] = -INFINITY;
        nan_case("R10 n_expert 40, 3 non-NaN: nothing past n picked", s, {39, 0, 33, -1, -1, -1, -1, -1, -1, -1});
    }
}

// Host-mapped coherent words, as the engine's halloc_mapped makes them.
int32_t* mapped_words(int n, int32_t** dev) {
    void* p = nullptr;
    void* d = nullptr;
#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    cu(hipHostMalloc(&p, n * sizeof(int32_t), hipHostMallocMapped | hipHostMallocCoherent), "hipHostMalloc");
    cu(hipHostGetDevicePointer(&d, p, 0), "hipHostGetDevicePointer");
#else
    cu(cudaHostAlloc(&p, n * sizeof(int32_t), cudaHostAllocMapped), "cudaHostAlloc");
    cu(cudaHostGetDevicePointer(&d, p, 0), "cudaHostGetDevicePointer");
#endif
    *dev = static_cast<int32_t*>(d);
    return static_cast<int32_t*>(p);
}

void test_router_mailbox() {
    constexpr int32_t kCanary = 0x7eadbeef;
    Rng r(11);
    int32_t* hdev = nullptr;
    int32_t* host = mapped_words(kMaxExpertUsed + 1, &hdev);
    Dev<int32_t> counter(1);
    cu(cudaMemset(counter.p, 0, sizeof(int32_t)), "counter");
    RouterMailbox mail;
    mail.counter = counter.p;
    mail.host = hdev;
    uint64_t seq = 0;
    struct Case { const char* name; int n_expert, n_used; bool nan; };
    const Case cases[] = {{"n_expert 512, n_used 10, launch 1", 512, 10, false},
                          {"n_expert 512, n_used 10, launch 2", 512, 10, false},
                          {"n_expert 300, n_used 16", 300, 16, false},
                          {"n_expert 512, n_used 10, all NaN", 512, 10, true}};
    for (const Case& c : cases) {
        RouterParams p; p.n_expert = c.n_expert; p.n_used = c.n_used;
        std::vector<float> in(c.n_expert);
        for (auto& v : in) v = c.nan ? NAN : r.gauss() * 3.0f;
        for (int k = 0; k <= kMaxExpertUsed; ++k) host[k] = kCanary;
        Dev<float> din(in.size()); din.up(in);
        Dev<int32_t> i0(c.n_used), i1(c.n_used); Dev<float> w0(c.n_used), w1(c.n_used);
        launch_router_topk(din.p, p, i0.p, w0.p, nullptr, nullptr);
        launch_router_topk(din.p, p, i1.p, w1.p, nullptr, nullptr, &mail);
        cu(cudaDeviceSynchronize(), "router mailbox");
        ++seq;
        const auto ids0 = i0.down(c.n_used), ids1 = i1.down(c.n_used);
        const auto ws0 = w0.down(c.n_used), ws1 = w1.down(c.n_used);
        bool words = true, stale = true, past = true;
        std::string detail;
        for (int k = 0; k < c.n_used; ++k) {
            const int got = router_mail_id(host[k], seq);
            words &= got == ids1[k] && (!c.nan || got == -1);
            stale &= router_mail_id(host[k], seq - 1) == -2 && router_mail_id(host[k], seq + 1) == -2;
            detail += " " + std::to_string(got);
        }
        for (int k = c.n_used; k <= kMaxExpertUsed; ++k) past &= host[k] == kCanary;
        const bool same = ids0 == ids1 && !std::memcmp(ws0.data(), ws1.data(), c.n_used * sizeof(float));
        check(words, (std::string("M1/M5 mailbox words carry this launch's ids, ") + c.name).c_str(), detail);
        check(stale, (std::string("M2 words carry exactly this launch's tag, ") + c.name).c_str());
        check(past, (std::string("M3 no word past n_used written, ") + c.name).c_str());
        check(same, (std::string("M4 ids and weights bitwise equal without the mailbox, ") + c.name).c_str());
    }
    const auto cnt = counter.down(1);
    check((uint64_t)cnt[0] == seq, "M2 counter advanced once per mailbox launch",
          std::to_string(cnt[0]) + " vs " + std::to_string(seq));
    {   // per-launch time of the decode router alone, without and with the mailbox (information only)
        RouterParams p;
        std::vector<float> in(p.n_expert);
        for (auto& v : in) v = r.gauss() * 3.0f;
        Dev<float> din(in.size()); din.up(in);
        Dev<int32_t> di(p.n_used); Dev<float> dw(p.n_used);
        const double plain = time_us([&] { launch_router_topk(din.p, p, di.p, dw.p, nullptr, nullptr); }, 200);
        const double mailed = time_us([&] { launch_router_topk(din.p, p, di.p, dw.p, nullptr, nullptr, &mail); }, 200);
        std::printf("INFO router top-k per launch (back to back, 200): %.2f us plain, %.2f us with the mailbox\n",
                    plain, mailed);
    }
#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    (void)hipHostFree(host);
#else
    (void)cudaFreeHost(host);
#endif
}

// --------------------------------------------------------------- K4-K6 ----

struct Experts {
    static constexpr int H = 2560, F = 640;
    static constexpr size_t kSlice = (size_t)F * (H / 32) * 34;   // 1,740,800 B
    int n;
    std::vector<std::vector<uint8_t>> gate, up, down;   // host copies
    std::vector<size_t> in_off;
    std::vector<Dev<uint8_t>*> slot;                    // one VRAM slot per matrix
    Dev<const uint8_t*>* tab = nullptr;

    explicit Experts(int n_, Rng& r) : n(n_) {
        std::vector<const uint8_t*> h_tab(3 * n);
        for (int k = 0; k < 3 * n; ++k) {
            const int mat = k / n;
            std::vector<uint8_t> w(kSlice);
            fill_q8(w.data(), mat == 2 ? H : F, mat == 2 ? F : H, r);
            const size_t off = (k % 2) ? 3584 : 1536;   // inventory residues
            auto* d = new Dev<uint8_t>(off + kSlice);
            cu(cudaMemset(d->p, 0xA5, off), "memset");   // garbage before the slice
            cu(cudaMemcpy(d->p + off, w.data(), kSlice, cudaMemcpyHostToDevice), "h2d");
            h_tab[k] = d->p + off;
            slot.push_back(d); in_off.push_back(off);
            (mat == 0 ? gate : mat == 1 ? up : down).push_back(std::move(w));
        }
        tab = new Dev<const uint8_t*>(3 * n);
        tab->up(h_tab);
    }
    ~Experts() { for (auto* d : slot) delete d; delete tab; }
};

void test_experts(int n) {
    const int H = Experts::H, F = Experts::F;
    Rng r(100 + n);
    Experts ex(n, r);
    std::vector<float> x(H);
    for (auto& v : x) v = r.gauss();
    Dev<float> dx(H); dx.up(x);
    Dev<float> dg((size_t)n * F), du((size_t)n * F), dh((size_t)n * F), dyd((size_t)n * H);
    Dev<float> dout(H), dout2(H);
    std::vector<float> w(n);
    {
        float s = 0;
        for (auto& v : w) { v = 0.05f + r.uni(); s += v; }
        for (auto& v : w) v /= s;
    }
    Dev<float> dw(n); dw.up(w);
    const ExpertShape shape;
    const std::string tag = " n=" + std::to_string(n);

    // ---- f32 activations ----
    launch_expert_gate_up(ex.tab->p, n, 0, n, dx.p, nullptr, Q8DotOrder::Avx2, dg.p, du.p, shape, nullptr);
    launch_expert_silu_glu(dg.p, du.p, dh.p, n * F, nullptr);
    launch_expert_down(ex.tab->p, n, 0, n, dh.p, nullptr, Q8DotOrder::Avx2, dyd.p, shape, nullptr);
    launch_expert_weighted_sum(dw.p, dyd.p, n, H, dout.p, nullptr);
    cu(cudaDeviceSynchronize(), "experts f32");
    auto g = dg.down((size_t)n * F), u = du.down((size_t)n * F), h = dh.down((size_t)n * F);
    auto yd = dyd.down((size_t)n * H), out = dout.down(H);
    double gu = 0, dn = 0, sl = 0;
    for (int k = 0; k < n; ++k)
        for (int i = 0; i < F; ++i) {
            double m;
            const double rg = ref::dot_q8f32(ex.gate[k].data() + (size_t)i * (H / 32) * 34, x.data(), H, &m);
            gu = std::max(gu, std::fabs(g[(size_t)k * F + i] - rg) / m);
            const double ru = ref::dot_q8f32(ex.up[k].data() + (size_t)i * (H / 32) * 34, x.data(), H, &m);
            gu = std::max(gu, std::fabs(u[(size_t)k * F + i] - ru) / m);
            sl = std::max(sl, rel_err(h[(size_t)k * F + i], ref::silu_glu(g[(size_t)k * F + i], u[(size_t)k * F + i])));
        }
    for (int k = 0; k < n; ++k)
        for (int i = 0; i < H; ++i) {
            double m;
            const double rd = ref::dot_q8f32(ex.down[k].data() + (size_t)i * (F / 32) * 34, h.data() + (size_t)k * F, F, &m);
            dn = std::max(dn, std::fabs(yd[(size_t)k * H + i] - rd) / m);
        }
    st.f32_gu_rel = std::max(st.f32_gu_rel, gu);
    st.f32_down_rel = std::max(st.f32_down_rel, dn);
    st.silu_rel = std::max(st.silu_rel, sl);
    check(gu <= 4e-6, ("G2-G5 batched gate/up GEMV (f32 act) vs CPU" + tag).c_str(), std::to_string(gu));
    check(sl <= 2e-6, ("G7 SiLU-GLU silu(g)*u, no clamp" + tag).c_str(), std::to_string(sl));
    check(dn <= 4e-6, ("G2-G5 batched down GEMV (f32 act) vs CPU" + tag).c_str(), std::to_string(dn));
    {
        long mism = 0;
        for (int i = 0; i < H; ++i) {
            float acc = ref::mul_rn(w[0], yd[i]);
            for (int k = 1; k < n; ++k) acc = ref::add_rn(acc, ref::mul_rn(w[k], yd[(size_t)k * H + i]));
            mism += std::memcmp(&acc, &out[i], 4) != 0;
        }
        check(mism == 0, ("S1/S2 weighted sum in slot order, bitwise" + tag).c_str(), std::to_string(mism));
        // Sensitivity: reversed order must differ somewhere, or S1 cannot fail.
        long differ = 0;
        for (int i = 0; i < H; ++i) {
            float acc = ref::mul_rn(w[n - 1], yd[(size_t)(n - 1) * H + i]);
            for (int k = n - 2; k >= 0; --k) acc = ref::add_rn(acc, ref::mul_rn(w[k], yd[(size_t)k * H + i]));
            differ += std::memcmp(&acc, &out[i], 4) != 0;
        }
        check(differ > 0, ("S1 reversed slot order gives different bits (check is sensitive)" + tag).c_str(),
              std::to_string(differ) + " of " + std::to_string(H));
    }

    // ---- S1 permuted completion order: per-slot launches, two streams ----
    {
        cudaStream_t s[2];
        cu(cudaStreamCreateWithFlags(&s[0], cudaStreamNonBlocking), "stream");
        cu(cudaStreamCreateWithFlags(&s[1], cudaStreamNonBlocking), "stream");
        cu(cudaMemset(dyd.p, 0, (size_t)n * H * 4), "memset");
        cu(cudaDeviceSynchronize(), "memset sync");   // non-blocking streams below
        std::vector<int> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = n - 1; i > 0; --i) std::swap(perm[i], perm[r.next() % (i + 1)]);
        for (int j = 0; j < n; ++j) {
            const int k = perm[j];
            cudaStream_t st_ = s[j & 1];
            launch_expert_gate_up(ex.tab->p, n, k, 1, dx.p, nullptr, Q8DotOrder::Avx2, dg.p, du.p, shape, st_);
            launch_expert_silu_glu(dg.p + (size_t)k * F, du.p + (size_t)k * F, dh.p + (size_t)k * F, F, st_);
            launch_expert_down(ex.tab->p, n, k, 1, dh.p, nullptr, Q8DotOrder::Avx2, dyd.p, shape, st_);
        }
        cu(cudaStreamSynchronize(s[0]), "sync");
        cu(cudaStreamSynchronize(s[1]), "sync");
        launch_expert_weighted_sum(dw.p, dyd.p, n, H, dout2.p, nullptr);
        cu(cudaDeviceSynchronize(), "permuted");
        auto out2 = dout2.down(H);
        check(!std::memcmp(out.data(), out2.data(), H * 4),
              ("S1 permuted per-slot completion order gives bitwise-identical moe_out" + tag).c_str());
        (void)cudaStreamDestroy(s[0]);
        (void)cudaStreamDestroy(s[1]);
    }

    // ---- Q4X_ACT_Q8 modes: bitwise against the CPU ports ----
    for (Q8DotOrder o : {Q8DotOrder::Generic, Q8DotOrder::Avx2}) {
        const char* on = o == Q8DotOrder::Generic ? "Generic" : "Avx2";
        Dev<int8_t> dqx(H); Dev<float> ddx(H / 32);
        Dev<int8_t> dqh((size_t)n * F); Dev<float> ddh((size_t)n * F / 32);
        launch_q8_act_quantize(dx.p, H, dqx.p, ddx.p, ActQ8Round::X86, nullptr);
        Q8Act ax{dqx.p, ddx.p};
        launch_expert_gate_up(ex.tab->p, n, 0, n, nullptr, &ax, o, dg.p, du.p, shape, nullptr);
        launch_expert_silu_glu(dg.p, du.p, dh.p, n * F, nullptr);
        launch_q8_act_quantize(dh.p, n * F, dqh.p, ddh.p, ActQ8Round::X86, nullptr);
        Q8Act ah{dqh.p, ddh.p};
        launch_expert_down(ex.tab->p, n, 0, n, nullptr, &ah, o, dyd.p, shape, nullptr);
        cu(cudaDeviceSynchronize(), "experts q8");
        auto g8 = dg.down((size_t)n * F), u8 = du.down((size_t)n * F), h8 = dh.down((size_t)n * F);
        auto y8 = dyd.down((size_t)n * H);
        std::vector<int8_t> qx(H); std::vector<float> dxs(H / 32);
        ref::quantize(x.data(), H, qx.data(), dxs.data(), ActQ8Round::X86);
        std::vector<float> rg((size_t)n * F), ru((size_t)n * F), ry((size_t)n * H);
        for (int k = 0; k < n; ++k)
            for (int i = 0; i < F; ++i) {
                rg[(size_t)k * F + i] = ref::vec_dot(ex.gate[k].data() + (size_t)i * (H / 32) * 34, qx.data(), dxs.data(), H / 32, o);
                ru[(size_t)k * F + i] = ref::vec_dot(ex.up[k].data() + (size_t)i * (H / 32) * 34, qx.data(), dxs.data(), H / 32, o);
            }
        // Down: quantize the GPU's h per slot on the CPU (Q5: blocks never straddle slots).
        std::vector<int8_t> qh((size_t)n * F); std::vector<float> dh_s((size_t)n * F / 32);
        for (int k = 0; k < n; ++k)
            ref::quantize(h8.data() + (size_t)k * F, F, qh.data() + (size_t)k * F, dh_s.data() + (size_t)k * F / 32, ActQ8Round::X86);
        for (int k = 0; k < n; ++k)
            for (int i = 0; i < H; ++i)
                ry[(size_t)k * H + i] = ref::vec_dot(ex.down[k].data() + (size_t)i * (F / 32) * 34,
                                                     qh.data() + (size_t)k * F, dh_s.data() + (size_t)k * F / 32, F / 32, o);
        std::vector<float> gpu_gu(g8); gpu_gu.insert(gpu_gu.end(), u8.begin(), u8.end());
        std::vector<float> ref_gu(rg); ref_gu.insert(ref_gu.end(), ru.begin(), ru.end());
        k2_compare(gpu_gu, ref_gu, ("Q4X_ACT_Q8 gate/up " + std::string(on) + tag + " vs CPU port").c_str());
        k2_compare(y8, ry, ("Q4X_ACT_Q8 down " + std::string(on) + tag + " vs CPU port").c_str());
    }

    if (n == 10) {
        // Decode MoE path for one layer, slots already resident.
        st.us_experts_f32 = time_us([&] {
            launch_expert_gate_up(ex.tab->p, n, 0, n, dx.p, nullptr, Q8DotOrder::Avx2, dg.p, du.p, shape, nullptr);
            launch_expert_silu_glu(dg.p, du.p, dh.p, n * F, nullptr);
            launch_expert_down(ex.tab->p, n, 0, n, dh.p, nullptr, Q8DotOrder::Avx2, dyd.p, shape, nullptr);
            launch_expert_weighted_sum(dw.p, dyd.p, n, H, dout.p, nullptr);
        });
        Dev<int8_t> dqx(H); Dev<float> ddx(H / 32);
        Dev<int8_t> dqh((size_t)n * F); Dev<float> ddh((size_t)n * F / 32);
        for (Q8DotOrder o : {Q8DotOrder::Avx2, Q8DotOrder::Generic}) {
            const Q8Act ax{dqx.p, ddx.p}, ah{dqh.p, ddh.p};
            const double us = time_us([&] {
                launch_q8_act_quantize(dx.p, H, dqx.p, ddx.p, ActQ8Round::X86, nullptr);
                launch_expert_gate_up(ex.tab->p, n, 0, n, nullptr, &ax, o, dg.p, du.p, shape, nullptr);
                launch_expert_silu_glu(dg.p, du.p, dh.p, n * F, nullptr);
                launch_q8_act_quantize(dh.p, n * F, dqh.p, ddh.p, ActQ8Round::X86, nullptr);
                launch_expert_down(ex.tab->p, n, 0, n, nullptr, &ah, o, dyd.p, shape, nullptr);
                launch_expert_weighted_sum(dw.p, dyd.p, n, H, dout.p, nullptr);
            });
            (o == Q8DotOrder::Avx2 ? st.us_experts_q8_avx2 : st.us_experts_q8_generic) = us;
        }
    }

    // ---- G6 partial range: slots [first, first+count) only ----
    {
        cu(cudaMemset(dg.p, 0xFF, (size_t)n * F * 4), "memset");   // NaN pattern
        const int first = n / 2, count = n - n / 2;
        launch_expert_gate_up(ex.tab->p, n, first, count, dx.p, nullptr, Q8DotOrder::Avx2, dg.p, du.p, shape, nullptr);
        cu(cudaDeviceSynchronize(), "partial");
        auto gp = dg.down((size_t)n * F);
        bool untouched = true, computed = true;
        for (int k = 0; k < n; ++k)
            for (int i = 0; i < F; ++i) {
                uint32_t bits; std::memcpy(&bits, &gp[(size_t)k * F + i], 4);
                if (k < first) untouched &= bits == 0xFFFFFFFFu;
                else computed &= !std::memcmp(&gp[(size_t)k * F + i], &g[(size_t)k * F + i], 4);
            }
        check(untouched && computed, ("G6 slot range [n/2, n) computes only those slots, same bits" + tag).c_str());
    }
}

// ------------------------------------------------------------------ K8 ----

void test_shared_gate() {
    const int H = 2560;
    Rng r(5);
    std::vector<float> wg(H), x(H), moe(H), sh(H);
    for (auto& v : wg) v = r.gauss() * 0.02f;
    for (auto& v : x) v = r.gauss();
    for (auto& v : moe) v = r.gauss();
    for (auto& v : sh) v = r.gauss();
    Dev<float> dwg(H), dx(H), dmoe(H), dsh(H), dlog(1), dout(H);
    dwg.up(wg); dx.up(x); dmoe.up(moe); dsh.up(sh);
    launch_f32_gemv(dwg.p, dx.p, dlog.p, 1, H, nullptr);   // ffn_gate_inp_shexp F32 [2560]
    launch_shared_gate_add(dmoe.p, dsh.p, dlog.p, dout.p, H, nullptr);
    cu(cudaDeviceSynchronize(), "shared");
    const float gl = dlog.down(1)[0];
    auto out = dout.down(H);
    double s = 0;
    for (int c = 0; c < H; ++c) s += (double)wg[c] * x[c];
    const float sig = ref::sigmoid(gl);
    double worst = 0;
    for (int i = 0; i < H; ++i) {
        const float e = ref::add_rn(moe[i], ref::mul_rn(sh[i], sig));
        worst = std::max(worst, std::fabs((double)out[i] - e) / (std::fabs(moe[i]) + std::fabs(sh[i]) + 1e-30));
    }
    st.shared_rel = worst;
    check(std::fabs(gl - s) <= 1e-5 * (std::fabs(s) + 1), "H1 shared gate logit K3 rows = 1",
          std::to_string(gl) + " vs " + std::to_string(s));
    check(worst <= 1e-6, "H1 shared out = moe + sh * sigmoid(gate)", std::to_string(worst));
    // In place, negative logit: sigmoid(-3) is not sigmoid(3).
    const float neg = -3.0f;
    dlog.up(&neg, 1);
    launch_shared_gate_add(dmoe.p, dsh.p, dlog.p, dmoe.p, H, nullptr);
    cu(cudaDeviceSynchronize(), "shared in place");
    auto o2 = dmoe.down(H);
    double w2 = 0;
    const float s2 = ref::sigmoid(neg);
    for (int i = 0; i < H; ++i) {
        const float e = ref::add_rn(moe[i], ref::mul_rn(sh[i], s2));
        w2 = std::max(w2, std::fabs((double)o2[i] - e) / (std::fabs(moe[i]) + std::fabs(sh[i]) + 1e-30));
    }
    check(w2 <= 1e-6, "H1 shared gate in place (out aliases moe), logit -3", std::to_string(w2));
}

// ----------------------------------------------------------------- K26 ----

void test_head() {
    const int V = 248320, H = 2560;
    const size_t wbytes = (size_t)V * (H / 32) * 34;   // 675,430,400 B (output.weight)
    Rng r(9);
    std::vector<uint8_t> W(wbytes);
    fill_q8(W.data(), V, H, r);
    std::vector<float> x(H);
    for (auto& v : x) v = r.gauss();
    Dev<uint8_t> dW(wbytes); dW.up(W);
    Dev<float> dx(H); dx.up(x);
    Dev<float> dl(V);
    Dev<float> scratch(argmax_scratch_floats(V));
    Dev<int32_t> didx(1);
    launch_lm_head(dW.p, dx.p, nullptr, Q8DotOrder::Avx2, dl.p, V, H, nullptr);
    launch_argmax(dl.p, V, scratch.p, didx.p, nullptr);
    cu(cudaDeviceSynchronize(), "head");
    auto l = dl.down(V);
    const int gi = didx.down(1)[0];
    double worst = 0;
    for (int i = 0; i < V; ++i) {
        double m;
        const double rv = ref::dot_q8f32(W.data() + (size_t)i * (H / 32) * 34, x.data(), H, &m);
        worst = std::max(worst, std::fabs(l[i] - rv) / m);
    }
    st.head_f32_rel = worst;
    check(worst <= 4e-6, "K26 LM head f32 act [2560, 248320] vs CPU double", std::to_string(worst));
    const int ci = (int)(std::max_element(l.begin(), l.end()) - l.begin());
    check(gi == ci, "A1 argmax of the head logits", std::to_string(gi) + " vs " + std::to_string(ci));

    // Q4X_ACT_Q8 head, Avx2 order, bitwise on every row.
    Dev<int8_t> dq(H); Dev<float> dd(H / 32);
    launch_q8_act_quantize(dx.p, H, dq.p, dd.p, ActQ8Round::X86, nullptr);
    Q8Act a{dq.p, dd.p};
    launch_lm_head(dW.p, nullptr, &a, Q8DotOrder::Avx2, dl.p, V, H, nullptr);
    cu(cudaDeviceSynchronize(), "head q8");
    auto l8 = dl.down(V);
    std::vector<int8_t> q(H); std::vector<float> d(H / 32);
    ref::quantize(x.data(), H, q.data(), d.data(), ActQ8Round::X86);
    std::vector<float> lr(V);
    for (int i = 0; i < V; ++i) lr[i] = ref::vec_dot_avx2(W.data() + (size_t)i * (H / 32) * 34, q.data(), d.data(), H / 32);
    k2_compare(l8, lr, "K26 Q4X_ACT_Q8 LM head Avx2 vs CPU port");

    st.us_head_f32 = time_us([&] {
        launch_lm_head(dW.p, dx.p, nullptr, Q8DotOrder::Avx2, dl.p, V, H, nullptr);
        launch_argmax(dl.p, V, scratch.p, didx.p, nullptr);
    }, 10);
    st.us_head_q8_avx2 = time_us([&] {
        launch_q8_act_quantize(dx.p, H, dq.p, dd.p, ActQ8Round::X86, nullptr);
        launch_lm_head(dW.p, nullptr, &a, Q8DotOrder::Avx2, dl.p, V, H, nullptr);
        launch_argmax(dl.p, V, scratch.p, didx.p, nullptr);
    }, 10);

    // Crafted argmax cases (V = 248320 is not a multiple of the 1024 chunk).
    auto run_argmax = [&](const std::vector<float>& v) {
        dl.up(v);
        launch_argmax(dl.p, (int)v.size(), scratch.p, didx.p, nullptr);
        cu(cudaDeviceSynchronize(), "argmax");
        return didx.down(1)[0];
    };
    std::vector<float> v(V, 0.0f);
    v[200000] = 5.0f; v[5000] = 5.0f;
    check(run_argmax(v) == 5000, "A1 tie goes to the lower index");
    v[100] = std::nanf("");
    check(run_argmax(v) == 5000, "A1 NaN never wins");
    v[V - 1] = 6.0f;
    check(run_argmax(v) == V - 1, "A1 max in the partial last chunk");
    std::vector<float> nan_all(V, std::nanf(""));
    check(run_argmax(nan_all) == -1, "A1 all NaN -> -1");
    std::vector<float> ninf(V, -INFINITY);
    check(run_argmax(ninf) == 0, "A1 all -inf -> 0");
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("SKIP: no GPU");
        return 77;
    }
    {
        bool ok = false;
        const ActQ8Mode m1 = parse_act_q8_mode("1", &ok);
        const ActQ8Mode mg = parse_act_q8_mode("generic", &ok);
        const ActQ8Mode m0 = parse_act_q8_mode(nullptr, &ok);
        bool bad_ok = true;
        parse_act_q8_mode("yes", &bad_ok);
        check(m1.enabled && m1.order == Q8DotOrder::Avx2 && m1.round == ActQ8Round::X86 &&
              mg.enabled && mg.order == Q8DotOrder::Generic && !m0.enabled && !bad_ok,
              "Q4X_ACT_Q8 value parsing");
    }
    {
        // 1 + 2^-12 squared minus (1 + 2^-11) is 2^-24 fused, 0 unfused.
        const float u = 1.0f + std::ldexp(1.0f, -12);
        volatile float vu = u, vc = -(1.0f + std::ldexp(1.0f, -11));
        const float lib = std::fma((float)vu, (float)vu, (float)vc);
        const float ex = ref::fma_exact(vu, vu, vc);
        std::printf("INFO host std::fma fused=%d, ref::fma_exact fused=%d\n",
                    lib == std::ldexp(1.0f, -24), ex == std::ldexp(1.0f, -24));
        check(ex == std::ldexp(1.0f, -24), "reference fma_exact is fused");
    }
    test_quantizer();
    test_k2_gemv();
    test_router();
    test_router_mailbox();
    test_experts(10);
    test_experts(16);
    test_shared_gate();
    test_head();
    std::printf("RESULT {\"checks\": %d, \"failed\": %d, \"k3_router_err\": %.3g, "
                "\"router_w_rel\": %.3g, \"router_p_rel\": %.3g, \"f32_gate_up_err\": %.3g, "
                "\"f32_down_err\": %.3g, \"silu_rel\": %.3g, \"shared_rel\": %.3g, "
                "\"head_f32_err\": %.3g, \"k2_max_rel\": %.3g, \"k2_bitwise_mismatch\": %ld, "
                "\"k2_values\": %ld, \"quant_x86_vs_ref_diffs\": %.0f, \"us_router_gemv_topk\": %.1f, "
                "\"us_experts_n10_f32\": %.1f, \"us_experts_n10_q8_avx2\": %.1f, "
                "\"us_experts_n10_q8_generic\": %.1f, \"us_head_f32_argmax\": %.1f, "
                "\"us_head_q8_avx2_argmax\": %.1f}\n",
                g_checks, g_fail, st.k3_router_rel, st.router_w_rel, st.router_p_rel, st.f32_gu_rel,
                st.f32_down_rel, st.silu_rel, st.shared_rel, st.head_f32_rel, st.k2_max_rel,
                st.k2_bitwise_mismatch, st.k2_values, st.quant_mode_diffs, st.us_router,
                st.us_experts_f32, st.us_experts_q8_avx2, st.us_experts_q8_generic, st.us_head_f32,
                st.us_head_q8_avx2);
    std::printf("%s: %d/%d checks passed\n", g_fail ? "FAIL" : "PASS", g_checks - g_fail, g_checks);
    return g_fail ? 1 : 0;
}

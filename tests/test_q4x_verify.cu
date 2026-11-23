// qwen4exp verify-window kernels (DESIGN-v2 5, task Q7a): a window of T = 1 + drafts tokens must
// give, per token, bitwise the outputs of running the same tokens one by one.
//
// Failure modes this test must catch:
//   GDN (launch_gdn_conv / launch_gdn_delta, write_state = false)
//   - the window writes the persistent conv history or recurrent state (flag ignored, or only
//     one of the two kernels honours it), so a rejected draft would leak into the state
//   - token t > 0 of the window reads the persistent state instead of the window's own earlier
//     tokens (conv taps, or the recurrence restarted per token)
//   - per-token outputs (conv out, SiLU, o, final out, beta, g) differ from single steps in any
//     bit, including past the 16-token conv chunk (T = 17)
//   - commit by replay (write_state = true over the window's first n_keep rows) does not give
//     the state and conv history of n_keep single steps, for every n_keep in 0..T
//   Attention + QSA (launch_verify_attn, launch_attn_window)
//   - K18 rows, K19 cells or the QSA ring / pooled keys differ from T single appends
//   - query t sees a cell past p0 + t (causal mask off by one in the window): the caches hold
//     junk past p0 in the single-step run, so any such read changes the output
//   - row t of a window uses another row's cell list, the wrong list stride, or n_sel of
//     another row; a dense row of a mixed window not equal to its dense decode
//   - pools completed by later window tokens visible to an earlier row's scores / selection
//   - the sparse case never exercised (lists that exclude nothing, or all rows equal)
//   - a bad list entry or n_sel faults instead of being clamped (shared-GPU safety)
//   PLE (launch_ple_block over T tokens from a mid-sequence history)
//   - window X differs from T single calls
//
// Router: one CTA per token with no state; a window runs it once per row (no new kernel), so
// it has no window-specific failure mode to test here.
//
// All checks are bitwise (memcmp). Exit 0 pass, 1 fail, 77 skip (no GPU).

#include "model/qwen4exp/q4x_attn.h"
#include "model/qwen4exp/q4x_gdn.h"
#include "model/qwen4exp/q4x_ple.h"
#include "model/qwen4exp/q4x_qsa.h"
#include "model/qwen4exp/q4x_verify.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nt::q4x;

namespace {

int g_failures = 0;
int g_checks = 0;

#define EXPECT(cond, ...)                                    \
    do {                                                     \
        ++g_checks;                                          \
        if (!(cond)) {                                       \
            ++g_failures;                                    \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                        \
            std::printf("\n");                               \
        }                                                    \
    } while (0)

void check(cudaError_t code, const char* what) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(code));
}

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t n) : bytes(n) { check(cudaMalloc(&p, n), "cudaMalloc"); }
    ~DevBuf() {
        if (p) (void)cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    float* f() const { return static_cast<float*>(p); }
    int32_t* i() const { return static_cast<int32_t*>(p); }
    uint8_t* u8() const { return static_cast<uint8_t*>(p); }
    __half* h() const { return static_cast<__half*>(p); }
};

template <class T>
void upload(void* d, const std::vector<T>& h) {
    check(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
}
template <class T>
std::vector<T> download(const void* d, size_t n) {
    std::vector<T> h(n);
    check(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}
void d2d(void* dst, const void* src, size_t bytes) {
    check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice), "D2D");
}

bool same_bits(const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }
template <class T>
bool same(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && same_bits(a.data(), b.data(), a.size() * sizeof(T));
}
template <class T>
bool same_rows(const std::vector<T>& a, size_t a_off, const std::vector<T>& b, size_t b_off, size_t n) {
    return a_off + n <= a.size() && b_off + n <= b.size() && same_bits(&a[a_off], &b[b_off], n * sizeof(T));
}
bool any_nonzero(const std::vector<float>& v) {
    for (float x : v)
        if (x != 0.0f) return true;
    return false;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t)(s >> 16);
    }
    float uniform() { return (next() & 0xFFFFFF) / float(0x1000000) * 2.0f - 1.0f; }  // [-1, 1)
};
std::vector<float> rand_vec(size_t n, Rng& r, float scale, float bias = 0.0f) {
    std::vector<float> v(n);
    for (float& x : v) x = bias + scale * r.uniform();
    return v;
}

// ------------------------------------------------------------------------------------- GDN

constexpr int C = kGdnConvDim, V = kGdnValueDim, H = kGdnVHeads;

struct GdnIn {
    DevBuf qkv, beta, alpha, z, conv_w, dt, A, nw, state0, conv0;
    explicit GdnIn(int Tmax)
        : qkv((size_t)Tmax * C * 4), beta((size_t)Tmax * H * 4), alpha((size_t)Tmax * H * 4), z((size_t)Tmax * V * 4),
          conv_w((size_t)C * 4 * 4), dt(H * 4), A(H * 4), nw(kGdnHeadDim * 4), state0(kGdnStateFloats * 4),
          conv0(kGdnConvStateFloats * 4) {}
};

struct GdnOut {
    std::vector<float> conv, silu, out, o, beta, g;
};

struct GdnBufs {
    DevBuf conv, silu, out, o, beta, g;
    explicit GdnBufs(int T)
        : conv((size_t)T * C * 4), silu((size_t)T * C * 4), out((size_t)T * V * 4), o((size_t)T * V * 4),
          beta((size_t)T * H * 4), g((size_t)T * H * 4) {}
    GdnOut get(int T) const {
        return {download<float>(conv.p, (size_t)T * C), download<float>(silu.p, (size_t)T * C),
                download<float>(out.p, (size_t)T * V),  download<float>(o.p, (size_t)T * V),
                download<float>(beta.p, (size_t)T * H), download<float>(g.p, (size_t)T * H)};
    }
};

// Rows [t0, t0 + T) of the inputs through conv + delta; outputs to rows [0, T) of b (or row
// offset ob), state/conv_state in place.
void gdn_run(const GdnIn& in, int t0, int T, bool write, float* state, float* conv_state, const GdnBufs& b,
             int ob, const float* conv_in = nullptr) {
    GdnConvArgs ca;
    ca.qkv = in.qkv.f() + (size_t)t0 * C;
    ca.conv_w = in.conv_w.f();
    ca.conv_state = conv_state;
    ca.out = b.conv.f() + (size_t)ob * C;
    ca.silu_out = b.silu.f() + (size_t)ob * C;
    ca.T = T;
    ca.write_state = write;
    check(launch_gdn_conv(ca, nullptr), "launch_gdn_conv");
    GdnDeltaArgs da;
    da.qkv_conv = conv_in ? conv_in : b.conv.f() + (size_t)ob * C;
    da.beta_raw = in.beta.f() + (size_t)t0 * H;
    da.alpha_raw = in.alpha.f() + (size_t)t0 * H;
    da.dt_bias = in.dt.f();
    da.ssm_a = in.A.f();
    da.z = in.z.f() + (size_t)t0 * V;
    da.norm_w = in.nw.f();
    da.state = state;
    da.out = b.out.f() + (size_t)ob * V;
    da.o_raw = b.o.f() + (size_t)ob * V;
    da.beta_out = b.beta.f() + (size_t)ob * H;
    da.g_out = b.g.f() + (size_t)ob * H;
    da.T = T;
    da.write_state = write;
    check(launch_gdn_delta(da, nullptr), "launch_gdn_delta");
}

void test_gdn() {
    const int Ts[] = {1, 2, 3, 4, 5, 8, 17};
    const int Tmax = 17;
    Rng rng(0x5EED0001);
    GdnIn in(Tmax);
    upload(in.qkv.p, rand_vec((size_t)Tmax * C, rng, 1.0f));
    upload(in.beta.p, rand_vec((size_t)Tmax * H, rng, 2.0f));
    upload(in.alpha.p, rand_vec((size_t)Tmax * H, rng, 3.0f));
    upload(in.z.p, rand_vec((size_t)Tmax * V, rng, 2.0f));
    upload(in.conv_w.p, rand_vec((size_t)C * 4, rng, 0.6f));
    upload(in.dt.p, rand_vec(H, rng, 1.0f));
    upload(in.A.p, rand_vec(H, rng, 0.5f, -1.0f));   // ssm_a = -exp(A_log) < 0
    upload(in.nw.p, rand_vec(kGdnHeadDim, rng, 0.3f, 1.0f));
    // mid-sequence state: nonzero conv history and recurrent state
    const std::vector<float> state0 = rand_vec(kGdnStateFloats, rng, 0.2f);
    const std::vector<float> conv0 = rand_vec(kGdnConvStateFloats, rng, 1.0f);
    upload(in.state0.p, state0);
    upload(in.conv0.p, conv0);

    // Single steps: Tmax one-token launches, state snapshots after each.
    DevBuf st(kGdnStateFloats * 4), cs(kGdnConvStateFloats * 4);
    d2d(st.p, in.state0.p, st.bytes);
    d2d(cs.p, in.conv0.p, cs.bytes);
    GdnBufs single(Tmax);
    std::vector<std::vector<float>> snap_s{state0}, snap_c{conv0};
    for (int t = 0; t < Tmax; ++t) {
        gdn_run(in, t, 1, true, st.f(), cs.f(), single, t);
        snap_s.push_back(download<float>(st.p, kGdnStateFloats));
        snap_c.push_back(download<float>(cs.p, kGdnConvStateFloats));
    }
    check(cudaDeviceSynchronize(), "single steps");
    const GdnOut ref = single.get(Tmax);
    EXPECT(any_nonzero(ref.out) && !same(snap_s[1], state0), "GDN single steps produced no signal");

    for (int T : Ts) {
        // Window from the persistent state, write_state = false.
        d2d(st.p, in.state0.p, st.bytes);
        d2d(cs.p, in.conv0.p, cs.bytes);
        GdnBufs win(T);
        gdn_run(in, 0, T, false, st.f(), cs.f(), win, 0);
        check(cudaDeviceSynchronize(), "window");
        const GdnOut w = win.get(T);
        EXPECT(same_rows(w.conv, 0, ref.conv, 0, (size_t)T * C), "GDN T=%d conv out != single steps", T);
        EXPECT(same_rows(w.silu, 0, ref.silu, 0, (size_t)T * C), "GDN T=%d silu != single steps", T);
        EXPECT(same_rows(w.out, 0, ref.out, 0, (size_t)T * V), "GDN T=%d final out != single steps", T);
        EXPECT(same_rows(w.o, 0, ref.o, 0, (size_t)T * V), "GDN T=%d o != single steps", T);
        EXPECT(same_rows(w.beta, 0, ref.beta, 0, (size_t)T * H), "GDN T=%d beta != single steps", T);
        EXPECT(same_rows(w.g, 0, ref.g, 0, (size_t)T * H), "GDN T=%d g != single steps", T);
        EXPECT(same(download<float>(st.p, kGdnStateFloats), state0), "GDN T=%d window wrote the state", T);
        EXPECT(same(download<float>(cs.p, kGdnConvStateFloats), conv0), "GDN T=%d window wrote the conv history", T);

        // commit(n_keep): replay the window's first n_keep rows with write_state = true. The
        // delta replays from the conv output the window stored.
        int bad = 0;
        GdnBufs scratch(T);
        DevBuf stored((size_t)T * C * 4);
        d2d(stored.p, win.conv.p, stored.bytes);
        for (int keep = 0; keep <= T; ++keep) {
            d2d(st.p, in.state0.p, st.bytes);
            d2d(cs.p, in.conv0.p, cs.bytes);
            if (keep > 0) gdn_run(in, 0, keep, true, st.f(), cs.f(), scratch, 0, stored.f());
            check(cudaDeviceSynchronize(), "commit");
            const bool ok = same(download<float>(st.p, kGdnStateFloats), snap_s[keep]) &&
                            same(download<float>(cs.p, kGdnConvStateFloats), snap_c[keep]);
            if (!ok) {
                ++bad;
                std::printf("  GDN T=%d commit n_keep=%d: state differs from %d single steps\n", T, keep, keep);
            }
        }
        EXPECT(bad == 0, "GDN T=%d: %d of %d commits differ from single steps", T, bad, T + 1);
        std::printf("[gdn] T=%2d window == single steps, state untouched, commits 0..%d checked\n", T, T);
    }
}

// ---------------------------------------------------------------------------- attention + QSA

constexpr int kCap = 4096;   // KV / indexer capacity

std::vector<__half> rand_half(size_t n, Rng& r, float scale) {
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half(scale * r.uniform());
    return v;
}

struct AttnSide {
    // one copy of the per-layer persistent state
    DevBuf k, v;
    QsaLayerState qsa;
    AttnSide(const AttnShape& s) : k((size_t)s.n_head_kv * kCap * kAttnHeadDim * 2), v(k.bytes) {}
    ~AttnSide() { qsa_state_free(qsa); }
    AttnKvCache cache() const { return AttnKvCache{k.h(), v.h(), kCap}; }
};

void test_attn_window(int p0, int T, uint64_t seed) {
    const AttnShape as;
    const QsaShape qs;
    const int nh = as.n_head, nkv = as.n_head_kv, D = kAttnHeadDim, ih = qs.n_head, id = qs.head_dim;
    const int max_sel = qsa_max_sel(qs);
    Rng rng(seed);

    // Weights and window inputs.
    DevBuf qn(D * 4), kn(D * 4), ikn(id * 4), iqn(id * 4);
    upload(qn.p, rand_vec(D, rng, 0.3f, 1.0f));
    upload(kn.p, rand_vec(D, rng, 0.3f, 1.0f));
    upload(ikn.p, rand_vec(id, rng, 0.3f, 1.0f));
    upload(iqn.p, rand_vec(id, rng, 0.3f, 1.0f));
    DevBuf qf((size_t)T * nh * 2 * D * 4), kr((size_t)T * nkv * D * 4), vr((size_t)T * nkv * D * 4),
        ik((size_t)T * id * 4), iq((size_t)T * ih * id * 4);
    upload(qf.p, rand_vec((size_t)T * nh * 2 * D, rng, 2.0f));
    upload(kr.p, rand_vec((size_t)T * nkv * D, rng, 2.0f));
    upload(vr.p, rand_vec((size_t)T * nkv * D, rng, 1.0f));
    upload(ik.p, rand_vec((size_t)T * id, rng, 1.0f));
    const std::vector<float> iq_h = rand_vec((size_t)T * ih * id, rng, 1.0f);

    // Persistent state at p0: caches full of junk (cells >= p0 included), p0 indexer keys.
    AttnSide one(as), win(as);
    const auto kj = rand_half((size_t)nkv * kCap * D, rng, 1.5f), vj = rand_half((size_t)nkv * kCap * D, rng, 1.0f);
    upload(one.k.p, kj);
    upload(one.v.p, vj);
    upload(win.k.p, kj);
    upload(win.v.p, vj);
    qsa_state_alloc(one.qsa, qs, kCap);
    qsa_state_alloc(win.qsa, qs, kCap);
    {
        DevBuf prefix((size_t)p0 * id * 4 + 4);
        upload(prefix.p, rand_vec((size_t)p0 * id, rng, 1.0f));
        launch_qsa_append_keys(qs, one.qsa, prefix.f(), p0, ikn.f(), nullptr);
        check(cudaDeviceSynchronize(), "indexer prefix");
        d2d(win.qsa.k_ring, one.qsa.k_ring, (size_t)qs.kpool * id * 4);
        d2d(win.qsa.pooled, one.qsa.pooled, (size_t)one.qsa.max_pools * id * 4);
        win.qsa.n_tokens = one.qsa.n_tokens;
    }

    // ---- single steps, as the decode forward runs them
    const int64_t nv_last = qsa_visible_pools(p0 + T - 1, qs.kpool);
    DevBuf q1((size_t)nh * D * 4), g1((size_t)nh * D * 4), k1((size_t)nkv * D * 4), o1((size_t)nh * D * 4),
        iq1((size_t)ih * id * 4), sc1((size_t)nv_last * 4 + 4), cl1((size_t)max_sel * 4), ns1(4), pos1(16);
    std::vector<float> ref_q, ref_g, ref_k, ref_o;
    std::vector<std::vector<int32_t>> ref_cells(T);
    std::vector<std::vector<float>> ref_scores(T);
    std::vector<int> ref_sparse(T, 0);
    for (int t = 0; t < T; ++t) {
        const int r = p0 + t;
        const int32_t pos = r;
        int32_t p4[4];
        attn_text_positions(&pos, 1, p4);
        upload(pos1.p, std::vector<int32_t>(p4, p4 + 4));
        check(launch_attn_qk_norm_rope(as, qf.f() + (size_t)t * nh * 2 * D, kr.f() + (size_t)t * nkv * D, qn.f(),
                                       kn.f(), pos1.i(), 1, q1.f(), g1.f(), k1.f(), nullptr),
              "qk_norm_rope 1");
        check(launch_attn_kv_append(as, k1.f(), vr.f() + (size_t)t * nkv * D, r, 1, one.cache(), nullptr), "kv 1");
        launch_qsa_append_keys(qs, one.qsa, ik.f() + (size_t)t * id, 1, ikn.f(), nullptr);
        const bool sparse = !qsa_is_dense(r, qs);
        int n_cells = r + 1;
        const int32_t* list = nullptr;
        if (sparse) {
            upload(iq1.p, std::vector<float>(iq_h.begin() + (size_t)t * ih * id, iq_h.begin() + (size_t)(t + 1) * ih * id));
            launch_qsa_query(qs, iq1.f(), r, 1, iqn.f(), nullptr);
            const int64_t stride = qsa_visible_pools(r, qs.kpool);
            launch_qsa_scores(qs, iq1.f(), one.qsa.pooled, r, 1, stride, sc1.f(), nullptr);
            launch_qsa_select(qs, sc1.f(), stride, r, 1, cl1.i(), max_sel, ns1.i(), nullptr);
            n_cells = download<int32_t>(ns1.p, 1)[0];
            ref_cells[t] = download<int32_t>(cl1.p, (size_t)n_cells);
            ref_scores[t] = download<float>(sc1.p, (size_t)stride);
            list = cl1.i();
            ref_sparse[t] = 1;
        }
        check(launch_attn_decode(as, q1.f(), g1.f(), one.cache(), list, n_cells, o1.f(), nullptr), "decode 1");
        check(cudaDeviceSynchronize(), "single step");
        auto app = [](std::vector<float>& dst, const DevBuf& b, size_t n) {
            const auto h = download<float>(b.p, n);
            dst.insert(dst.end(), h.begin(), h.end());
        };
        app(ref_q, q1, (size_t)nh * D);
        app(ref_g, g1, (size_t)nh * D);
        app(ref_k, k1, (size_t)nkv * D);
        app(ref_o, o1, (size_t)nh * D);
    }

    // ---- the window
    DevBuf qw((size_t)T * nh * D * 4), gw((size_t)T * nh * D * 4), kw((size_t)T * nkv * D * 4),
        ow((size_t)T * nh * D * 4), iqw((size_t)T * ih * id * 4), scw((size_t)T * nv_last * 4 + 4),
        clw((size_t)T * max_sel * 4), nsw((size_t)T * 4), posw((size_t)4 * T * 4);
    upload(iqw.p, iq_h);
    std::vector<int32_t> pos(T), p4((size_t)4 * T);
    for (int t = 0; t < T; ++t) pos[t] = p0 + t;
    attn_text_positions(pos.data(), T, p4.data());
    upload(posw.p, p4);
    check(cudaMemset(nsw.p, 0, nsw.bytes), "memset n_sel");
    VerifyAttnArgs a;
    a.shape = as;
    a.q_full = qf.f();
    a.k_raw = kr.f();
    a.v_raw = vr.f();
    a.q_norm = qn.f();
    a.k_norm = kn.f();
    a.pos4 = posw.i();
    a.cache = win.cache();
    a.q_out = qw.f();
    a.gate_out = gw.f();
    a.k_out = kw.f();
    a.out = ow.f();
    a.qshape = qs;
    a.qsa = &win.qsa;
    a.idx_k_raw = ik.f();
    a.idx_q = iqw.f();
    a.idx_k_norm = ikn.f();
    a.idx_q_norm = iqn.f();
    a.scores = scw.f();
    a.score_cap = (int64_t)T * nv_last;
    a.cells = clw.i();
    a.n_sel = nsw.i();
    a.p0 = p0;
    a.T = T;
    launch_verify_attn(a, nullptr);
    check(cudaDeviceSynchronize(), "window");

    const char* kind = ref_sparse[T - 1] ? (ref_sparse[0] ? "sparse" : "mixed") : "dense";
    EXPECT(same(download<float>(qw.p, (size_t)T * nh * D), ref_q), "attn p0=%d T=%d K18 q != single", p0, T);
    EXPECT(same(download<float>(gw.p, (size_t)T * nh * D), ref_g), "attn p0=%d T=%d K18 gate != single", p0, T);
    EXPECT(same(download<float>(kw.p, (size_t)T * nkv * D), ref_k), "attn p0=%d T=%d K18 k != single", p0, T);
    EXPECT(same(download<__half>(win.k.p, kj.size()), download<__half>(one.k.p, kj.size())) &&
               same(download<__half>(win.v.p, vj.size()), download<__half>(one.v.p, vj.size())),
           "attn p0=%d T=%d K19 caches differ", p0, T);
    EXPECT(win.qsa.n_tokens == one.qsa.n_tokens &&
               same(download<float>(win.qsa.k_ring, (size_t)qs.kpool * id),
                    download<float>(one.qsa.k_ring, (size_t)qs.kpool * id)) &&
               same(download<float>(win.qsa.pooled, (size_t)win.qsa.max_pools * id),
                    download<float>(one.qsa.pooled, (size_t)one.qsa.max_pools * id)),
           "attn p0=%d T=%d indexer state differs", p0, T);
    const auto o_w = download<float>(ow.p, (size_t)T * nh * D);
    int bad_rows = 0;
    for (int t = 0; t < T; ++t)
        if (!same_rows(o_w, (size_t)t * nh * D, ref_o, (size_t)t * nh * D, (size_t)nh * D)) {
            ++bad_rows;
            std::printf("  attn p0=%d T=%d row %d (r=%d, %s) differs\n", p0, T, t, p0 + t, ref_sparse[t] ? "sparse" : "dense");
        }
    EXPECT(bad_rows == 0, "attn p0=%d T=%d: %d of %d attention rows != single steps", p0, T, bad_rows, T);
    EXPECT(any_nonzero(ref_o), "attn p0=%d T=%d no signal", p0, T);

    if (ref_sparse[T - 1]) {
        const auto ns = download<int32_t>(nsw.p, T);
        const auto cl = download<int32_t>(clw.p, (size_t)T * max_sel);
        const auto sc = download<float>(scw.p, (size_t)T * nv_last);
        int bad = 0, excluded = 0;
        for (int t = 0; t < T; ++t) {
            const int r = p0 + t;
            if (!ref_sparse[t]) {
                // dense row of a mixed window: the list 0..r
                bool ok = ns[t] == r + 1;
                for (int i = 0; ok && i <= r; ++i) ok = cl[(size_t)t * max_sel + i] == i;
                bad += !ok;
                continue;
            }
            const int64_t nv = qsa_visible_pools(r, qs.kpool);
            bad += !(ns[t] == (int)ref_cells[t].size() &&
                     same_rows(cl, (size_t)t * max_sel, ref_cells[t], 0, ref_cells[t].size()) &&
                     same_rows(sc, (size_t)t * nv_last, ref_scores[t], 0, (size_t)nv));
            excluded += ns[t] < r + 1;
        }
        EXPECT(bad == 0, "attn p0=%d T=%d: %d rows' selection / scores != single steps", p0, T, bad);
        int n_sparse = 0;
        for (int t = 0; t < T; ++t) n_sparse += ref_sparse[t];
        EXPECT(excluded == n_sparse, "attn p0=%d T=%d: a sparse row's selection excluded nothing", p0, T);
        if (n_sparse >= 2) {
            int t_a = -1, t_b = -1;
            for (int t = 0; t < T; ++t)
                if (ref_sparse[t]) (t_a < 0 ? t_a : t_b) = t;
            EXPECT(ref_cells[t_a] != ref_cells[t_b], "attn p0=%d T=%d: sparse rows share one list", p0, T);
        }
    }
    std::printf("[attn] p0=%4d T=%d (%s) window == single steps\n", p0, T, kind);
}

// launch_attn_window clamps n_sel to [0, cell_stride] and reads cell 0 for an out-of-range entry.
void test_attn_guard() {
    const AttnShape as;
    const int nh = as.n_head, nkv = as.n_head_kv, D = kAttnHeadDim, stride = 8, T = 2;
    Rng rng(0xBAD5);
    AttnSide side(as);
    upload(side.k.p, rand_half((size_t)nkv * kCap * D, rng, 1.5f));
    upload(side.v.p, rand_half((size_t)nkv * kCap * D, rng, 1.0f));
    DevBuf q((size_t)T * nh * D * 4), g((size_t)T * nh * D * 4), o((size_t)T * nh * D * 4), oref((size_t)nh * D * 4),
        cl((size_t)T * stride * 4), ns(T * 4), clr(stride * 4);
    upload(q.p, rand_vec((size_t)T * nh * D, rng, 1.0f));
    upload(g.p, rand_vec((size_t)T * nh * D, rng, 1.0f));
    const std::vector<int32_t> lists = {0, 1, 2, kCap + 5, 4, 5, 6, 7, /* row 1 */ 0, 1, 2, 3, 4, 5, 6, 7};
    upload(cl.p, lists);
    upload(ns.p, std::vector<int32_t>{stride + 50, -3});
    upload(clr.p, std::vector<int32_t>{0, 1, 2, 0, 4, 5, 6, 7});
    check(launch_attn_window(as, q.f(), g.f(), side.cache(), cl.i(), stride, ns.i(), 100, T, o.f(), nullptr), "guard");
    check(launch_attn_decode(as, q.f(), g.f(), side.cache(), clr.i(), stride, oref.f(), nullptr), "guard ref");
    check(cudaDeviceSynchronize(), "guard");
    const auto ow = download<float>(o.p, (size_t)T * nh * D);
    const auto orf = download<float>(oref.p, (size_t)nh * D);
    EXPECT(same_rows(ow, 0, orf, 0, (size_t)nh * D), "guard: clamped row 0 != list with cell 0 substituted");
    bool zero = true;
    for (size_t i = (size_t)nh * D; i < ow.size(); ++i) zero = zero && ow[i] == 0.0f;
    EXPECT(zero, "guard: n_sel < 0 did not give an empty selection");
    std::printf("[attn] guard: bad entry and n_sel clamped without a fault\n");
}

// --------------------------------------------------------------------------------------- PLE

std::vector<uint8_t> make_q8(int rows, int cols, Rng& rng, float target) {
    const int nb = cols / 32;
    std::vector<uint8_t> w((size_t)rows * nb * 34);
    const int e = (int)std::floor(std::log2(target / (64.0f * std::sqrt((float)cols))));
    for (size_t b = 0; b < (size_t)rows * nb; ++b) {
        const uint16_t h = (uint16_t)(((e + 15) << 10) | (rng.next() & 1023));
        std::memcpy(&w[b * 34], &h, 2);
        for (int i = 0; i < 32; ++i) w[b * 34 + 2 + i] = (uint8_t)(int8_t)((int)(rng.next() % 255) - 127);
    }
    return w;
}

void test_ple() {
    PleDims d;
    const int Tpre = 7, Tmax = 5, n = d.n_embd, hd = d.hc_dim(), ed = d.emb_dim();
    const size_t rb = d.row_bytes();
    Rng rng(0x9E3779B9);
    const auto rows = make_q8((Tpre + Tmax) * d.n_heads, d.head_dim, rng, 8.0f);
    const auto qk = make_q8(hd, ed, rng, 4.0f), qv = make_q8(n, ed, rng, 4.0f);
    DevBuf drows(rows.size()), dqk(qk.size()), dqv(qv.size()), dnk(hd * 4), dnq(hd * 4), dnc(hd * 4),
        dcw((size_t)hd * d.kernel * 4), dX((size_t)(Tpre + Tmax) * hd * 4), dX0(dX.bytes),
        dstate(ple_conv_state_floats(d) * 4), dstate0(dstate.bytes), dscr(ple_scratch_floats(d, Tmax + Tpre) * 4);
    upload(drows.p, rows);
    upload(dqk.p, qk);
    upload(dqv.p, qv);
    upload(dnk.p, rand_vec(hd, rng, 0.3f, 1.0f));
    upload(dnq.p, rand_vec(hd, rng, 0.3f, 1.0f));
    upload(dnc.p, rand_vec(hd, rng, 0.3f, 1.0f));
    upload(dcw.p, rand_vec((size_t)hd * d.kernel, rng, 0.6f));
    upload(dX0.p, rand_vec((size_t)(Tpre + Tmax) * hd, rng, 1.0f));
    PleWeights w;
    w.key = dqk.u8();
    w.value = dqv.u8();
    w.norm_key = dnk.f();
    w.norm_query = dnq.f();
    w.norm_conv = dnc.f();
    w.conv1d = dcw.f();
    // a mid-sequence history: Tpre tokens from a zero history
    check(cudaMemset(dstate0.p, 0, dstate0.bytes), "memset");
    d2d(dX.p, dX0.p, dX.bytes);
    EXPECT(launch_ple_block(dX.f(), drows.u8(), w, d, Tpre, dstate0.f(), ple_scratch_from(dscr.f(), d, Tpre), nullptr),
           "PLE prefix refused");
    check(cudaDeviceSynchronize(), "ple prefix");
    const float* Xw = dX0.f() + (size_t)Tpre * hd;
    const uint8_t* Rw = drows.u8() + (size_t)Tpre * d.n_heads * rb;
    for (int T = 1; T <= Tmax; ++T) {
        // single calls
        d2d(dX.p, dX0.p, dX.bytes);
        d2d(dstate.p, dstate0.p, dstate.bytes);
        for (int t = 0; t < T; ++t)
            EXPECT(launch_ple_block(dX.f() + (size_t)(Tpre + t) * hd, Rw + (size_t)t * d.n_heads * rb, w, d, 1,
                                    dstate.f(), ple_scratch_from(dscr.f(), d, 1), nullptr),
                   "PLE refused");
        const auto ref = download<float>(dX.f() + (size_t)Tpre * hd, (size_t)T * hd);
        // window
        d2d(dX.p, dX0.p, dX.bytes);
        d2d(dstate.p, dstate0.p, dstate.bytes);
        EXPECT(launch_ple_block(dX.f() + (size_t)Tpre * hd, Rw, w, d, T, dstate.f(), ple_scratch_from(dscr.f(), d, T),
                                nullptr),
               "PLE refused");
        const auto got = download<float>(dX.f() + (size_t)Tpre * hd, (size_t)T * hd);
        EXPECT(same(got, ref), "PLE T=%d window X != single calls", T);
        EXPECT(!same(ref, download<float>(Xw, (size_t)T * hd)), "PLE T=%d changed nothing", T);
        std::printf("[ple] T=%d window == single calls\n", T);
    }
}

bool have_gpu() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

} // namespace

int main() {
    if (!have_gpu()) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    try {
        test_gdn();
        test_attn_guard();
        // dense; crossing the QSA threshold (rows r = 2048..2052, sparse from r = 2051); sparse
        const int p0s[] = {37, 2048, 3001};
        uint64_t seed = 0xA77E0000;
        for (int p0 : p0s)
            for (int T = 1; T <= 5; ++T) test_attn_window(p0, T, ++seed);
        test_attn_window(3001, 8, ++seed);
        test_ple();
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

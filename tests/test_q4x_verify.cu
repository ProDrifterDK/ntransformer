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
#include "q4x_gdn_fixture.h"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using namespace nt::q4x;
using namespace nt::q4x::fixture;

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

// Every GDN check runs for the Flash-Next regression geometry, the Qwen4 split and a synthetic
// contrast; the offsets/head maps come from tests/q4x_gdn_fixture.h (also CPU-checked by
// test_q4x_gdn_geom.cpp). The packed form matches this fixture: rows are exactly as wide as the
// kernels need, beta and alpha in separate buffers.
const GdnCase kGdnCases[] = {
    gdn_packed_case("flash-next", kFlashNextDims),
    gdn_packed_case("qwen4", kQwen4Dims),
    gdn_packed_case("synthetic", kSyntheticDims),
};

struct GdnIn {
    DevBuf qkv, beta, alpha, z, conv_w, dt, A, nw, state0, conv0;
    GdnIn(const GdnLayout& L, int Tmax)
        : qkv((size_t)Tmax * L.qkv_stride * 4), beta((size_t)Tmax * L.ba_stride * 4),
          alpha((size_t)Tmax * L.ba_stride * 4), z((size_t)Tmax * L.z_stride * 4),
          conv_w((size_t)L.dims.conv_dim * 4 * 4), dt(L.dims.v_heads * 4), A(L.dims.v_heads * 4),
          nw(kGdnHeadDim * 4), state0(gdn_state_floats(L.dims) * 4),
          conv0(gdn_conv_state_floats(L.dims) * 4) {}
};

struct GdnOut {
    std::vector<float> conv, silu, out, o, beta, g;
};

struct GdnBufs {
    const GdnLayout& L;
    DevBuf conv, silu, out, o, beta, g;
    GdnBufs(const GdnLayout& layout, int T)
        : L(layout), conv((size_t)T * L.dims.conv_dim * 4), silu((size_t)T * L.dims.conv_dim * 4),
          out((size_t)T * L.dims.value_dim * 4), o((size_t)T * L.dims.value_dim * 4),
          beta((size_t)T * L.dims.v_heads * 4), g((size_t)T * L.dims.v_heads * 4) {}
    GdnOut get(int T) const {
        const int C = L.dims.conv_dim, V = L.dims.value_dim, H = L.dims.v_heads;
        return {download<float>(conv.p, (size_t)T * C), download<float>(silu.p, (size_t)T * C),
                download<float>(out.p, (size_t)T * V),  download<float>(o.p, (size_t)T * V),
                download<float>(beta.p, (size_t)T * H), download<float>(g.p, (size_t)T * H)};
    }
};

// Rows [t0, t0 + T) of the inputs through conv + delta; outputs to rows [0, T) of b (or row
// offset ob), state/conv_state in place.
void gdn_run(const GdnLayout& L, const GdnIn& in, int t0, int T, bool write, float* state,
             float* conv_state, const GdnBufs& b, int ob, const float* conv_in = nullptr) {
    const int C = L.dims.conv_dim, H = L.dims.v_heads;
    GdnConvArgs ca;
    ca.dims = L.dims;
    ca.qkv = in.qkv.f() + (size_t)t0 * L.qkv_stride;
    ca.qkv_stride = L.qkv_stride;
    ca.conv_w = in.conv_w.f();
    ca.conv_state = conv_state;
    ca.out = b.conv.f() + (size_t)ob * C;
    ca.silu_out = b.silu.f() + (size_t)ob * C;
    ca.T = T;
    ca.write_state = write;
    check(launch_gdn_conv(ca, nullptr), "launch_gdn_conv");
    GdnDeltaArgs da;
    da.dims = L.dims;
    da.ba_stride = L.ba_stride;
    da.z_stride = L.z_stride;
    da.qkv_conv = conv_in ? conv_in : b.conv.f() + (size_t)ob * C;
    da.beta_raw = in.beta.f() + (size_t)t0 * L.ba_stride;
    da.alpha_raw = in.alpha.f() + (size_t)t0 * L.ba_stride;
    da.dt_bias = in.dt.f();
    da.ssm_a = in.A.f();
    da.z = in.z.f() + (size_t)t0 * L.z_stride;
    da.norm_w = in.nw.f();
    da.state = state;
    da.out = b.out.f() + (size_t)ob * L.dims.value_dim;
    da.o_raw = b.o.f() + (size_t)ob * L.dims.value_dim;
    da.beta_out = b.beta.f() + (size_t)ob * H;
    da.g_out = b.g.f() + (size_t)ob * H;
    da.T = T;
    da.write_state = write;
    check(launch_gdn_delta(da, nullptr), "launch_gdn_delta");
}

void test_gdn(const GdnCase& c) {
    const GdnLayout L = gdn_layout(c);
    const int C = L.dims.conv_dim, V = L.dims.value_dim, H = L.dims.v_heads;
    const int Ts[] = {1, 2, 3, 4, 5, 8, 17};
    const int Tmax = 17;
    Rng rng(0x5EED0001);
    GdnIn in(L, Tmax);
    upload(in.qkv.p, rand_vec((size_t)Tmax * L.qkv_stride, rng, 1.0f));
    upload(in.beta.p, rand_vec((size_t)Tmax * L.ba_stride, rng, 2.0f));
    upload(in.alpha.p, rand_vec((size_t)Tmax * L.ba_stride, rng, 3.0f));
    upload(in.z.p, rand_vec((size_t)Tmax * L.z_stride, rng, 2.0f));
    upload(in.conv_w.p, rand_vec((size_t)C * 4, rng, 0.6f));
    upload(in.dt.p, rand_vec(H, rng, 1.0f));
    upload(in.A.p, rand_vec(H, rng, 0.5f, -1.0f));   // ssm_a = -exp(A_log) < 0
    upload(in.nw.p, rand_vec(kGdnHeadDim, rng, 0.3f, 1.0f));
    // mid-sequence state: nonzero conv history and recurrent state
    const std::vector<float> state0 = rand_vec(gdn_state_floats(L.dims), rng, 0.2f);
    const std::vector<float> conv0 = rand_vec(gdn_conv_state_floats(L.dims), rng, 1.0f);
    upload(in.state0.p, state0);
    upload(in.conv0.p, conv0);

    // Single steps: Tmax one-token launches, state snapshots after each.
    DevBuf st(gdn_state_floats(L.dims) * 4), cs(gdn_conv_state_floats(L.dims) * 4);
    d2d(st.p, in.state0.p, st.bytes);
    d2d(cs.p, in.conv0.p, cs.bytes);
    GdnBufs single(L, Tmax);
    std::vector<std::vector<float>> snap_s{state0}, snap_c{conv0};
    for (int t = 0; t < Tmax; ++t) {
        gdn_run(L, in, t, 1, true, st.f(), cs.f(), single, t);
        snap_s.push_back(download<float>(st.p, gdn_state_floats(L.dims)));
        snap_c.push_back(download<float>(cs.p, gdn_conv_state_floats(L.dims)));
    }
    check(cudaDeviceSynchronize(), "single steps");
    const GdnOut ref = single.get(Tmax);
    EXPECT(any_nonzero(ref.out) && !same(snap_s[1], state0),
           "GDN[%s] single steps produced no signal", c.name);

    for (int T : Ts) {
        // Window from the persistent state, write_state = false.
        d2d(st.p, in.state0.p, st.bytes);
        d2d(cs.p, in.conv0.p, cs.bytes);
        GdnBufs win(L, T);
        gdn_run(L, in, 0, T, false, st.f(), cs.f(), win, 0);
        check(cudaDeviceSynchronize(), "window");
        const GdnOut w = win.get(T);
        EXPECT(same_rows(w.conv, 0, ref.conv, 0, (size_t)T * C), "GDN[%s] T=%d conv out != single steps", c.name, T);
        EXPECT(same_rows(w.silu, 0, ref.silu, 0, (size_t)T * C), "GDN[%s] T=%d silu != single steps", c.name, T);
        EXPECT(same_rows(w.out, 0, ref.out, 0, (size_t)T * V), "GDN[%s] T=%d final out != single steps", c.name, T);
        EXPECT(same_rows(w.o, 0, ref.o, 0, (size_t)T * V), "GDN[%s] T=%d o != single steps", c.name, T);
        EXPECT(same_rows(w.beta, 0, ref.beta, 0, (size_t)T * H), "GDN[%s] T=%d beta != single steps", c.name, T);
        EXPECT(same_rows(w.g, 0, ref.g, 0, (size_t)T * H), "GDN[%s] T=%d g != single steps", c.name, T);
        EXPECT(same(download<float>(st.p, gdn_state_floats(L.dims)), state0),
               "GDN[%s] T=%d window wrote the state", c.name, T);
        EXPECT(same(download<float>(cs.p, gdn_conv_state_floats(L.dims)), conv0),
               "GDN[%s] T=%d window wrote the conv history", c.name, T);

        // commit(n_keep): replay the window's first n_keep rows with write_state = true. The
        // delta replays from the conv output the window stored.
        int bad = 0;
        GdnBufs scratch(L, T);
        DevBuf stored((size_t)T * C * 4);
        d2d(stored.p, win.conv.p, stored.bytes);
        for (int keep = 0; keep <= T; ++keep) {
            d2d(st.p, in.state0.p, st.bytes);
            d2d(cs.p, in.conv0.p, cs.bytes);
            if (keep > 0) gdn_run(L, in, 0, keep, true, st.f(), cs.f(), scratch, 0, stored.f());
            check(cudaDeviceSynchronize(), "commit");
            const bool ok = same(download<float>(st.p, gdn_state_floats(L.dims)), snap_s[keep]) &&
                            same(download<float>(cs.p, gdn_conv_state_floats(L.dims)), snap_c[keep]);
            if (!ok) {
                ++bad;
                std::printf("  GDN[%s] T=%d commit n_keep=%d: state differs from %d single steps\n", c.name, T,
                            keep, keep);
            }
        }
        EXPECT(bad == 0, "GDN[%s] T=%d: %d of %d commits differ from single steps", c.name, T, bad, T + 1);
        std::printf("[gdn %s] T=%2d window == single steps, state untouched, commits 0..%d checked\n", c.name, T, T);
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

// ------------------------------------------------------------------ commit / forced reject (Q7b)
//
// A stack of one GDN layer, one full-attention layer with its QSA indexer and the PLE conv runs
// a sequence twice: the reference decodes only the true tokens, one single step each; the other
// run goes through verify windows whose rows past n_keep are forced-wrong drafts (junk inputs),
// then commit(n_keep). After every commit the whole state of both runs must be bitwise equal
// (GDN state and conv history, every KV cell, the QSA ring, every pooled row and n_tokens, the
// PLE history), and the window's first n_keep rows must equal the reference's outputs.
// Failure modes:
//   - a rejected key left in the QSA ring or a rejected pool's pooled row left behind (it would
//     reach a later pool or, once that pool completes, its score), n_tokens not rewound
//   - the accepted keys not re-appended, or appended twice / one too many
//   - rejected K/V cells left in the cache, or accepted cells restored to the old bytes
//   - GDN replay over the wrong row count, or with the window's state already advanced
//   - PLE history shifted by T instead of n_keep, off by one, or taken from the wrong rows
//   - commit(0) changing anything; commit(T) losing anything
//   - any of the above only across a pool boundary (kpool = 4) or the 2052 QSA threshold

struct TokIn {
    std::vector<float> qkv, beta, alpha, z, qf, kr, vr, ik, iq, X;
    std::vector<uint8_t> rows;
};

// Inputs of the token at pos: variant 0 is the true token, any other a forced-wrong draft.
TokIn make_tok(int pos, uint32_t variant, const GdnLayout& L, const PleDims& d) {
    Rng r(0xC0FFEE00ull ^ ((uint64_t)pos << 20) ^ ((uint64_t)variant << 44));
    const AttnShape as;
    const QsaShape qs;
    const int D = kAttnHeadDim;
    TokIn t;
    t.qkv = rand_vec(L.dims.conv_dim, r, 1.0f);
    t.beta = rand_vec(L.dims.v_heads, r, 2.0f);
    t.alpha = rand_vec(L.dims.v_heads, r, 3.0f);
    t.z = rand_vec(L.dims.value_dim, r, 2.0f);
    t.qf = rand_vec((size_t)as.n_head * 2 * D, r, 2.0f);
    t.kr = rand_vec((size_t)as.n_head_kv * D, r, 2.0f);
    t.vr = rand_vec((size_t)as.n_head_kv * D, r, 1.0f);
    t.ik = rand_vec(qs.head_dim, r, 1.0f);
    t.iq = rand_vec((size_t)qs.n_head * qs.head_dim, r, 1.0f);
    t.X = rand_vec(d.hc_dim(), r, 1.0f);
    t.rows = make_q8(d.n_heads, d.head_dim, r, 8.0f);
    return t;
}

struct StackW {
    GdnLayout gdn;
    // GDN
    DevBuf conv_w, dt, A, nw;
    // attention + indexer
    DevBuf qn, kn, ikn, iqn;
    // PLE
    std::vector<uint8_t> qk_h, qv_h;
    DevBuf qk, qv, nk, nq, nc, cw;
    PleWeights pw;
    StackW(const GdnLayout& L, const PleDims& d, Rng& r)
        : gdn(L), conv_w((size_t)L.dims.conv_dim * 4 * 4), dt(L.dims.v_heads * 4), A(L.dims.v_heads * 4),
          nw(kGdnHeadDim * 4), qn(kAttnHeadDim * 4),
          kn(kAttnHeadDim * 4), ikn(128 * 4), iqn(128 * 4), qk_h(make_q8(d.hc_dim(), d.emb_dim(), r, 4.0f)),
          qv_h(make_q8(d.n_embd, d.emb_dim(), r, 4.0f)), qk(qk_h.size()), qv(qv_h.size()), nk(d.hc_dim() * 4),
          nq(d.hc_dim() * 4), nc(d.hc_dim() * 4), cw((size_t)d.hc_dim() * d.kernel * 4) {
        upload(conv_w.p, rand_vec((size_t)L.dims.conv_dim * 4, r, 0.6f));
        upload(dt.p, rand_vec(L.dims.v_heads, r, 1.0f));
        upload(A.p, rand_vec(L.dims.v_heads, r, 0.5f, -1.0f));
        upload(nw.p, rand_vec(kGdnHeadDim, r, 0.3f, 1.0f));
        upload(qn.p, rand_vec(kAttnHeadDim, r, 0.3f, 1.0f));
        upload(kn.p, rand_vec(kAttnHeadDim, r, 0.3f, 1.0f));
        upload(ikn.p, rand_vec(128, r, 0.3f, 1.0f));
        upload(iqn.p, rand_vec(128, r, 0.3f, 1.0f));
        upload(qk.p, qk_h);
        upload(qv.p, qv_h);
        upload(nk.p, rand_vec(d.hc_dim(), r, 0.3f, 1.0f));
        upload(nq.p, rand_vec(d.hc_dim(), r, 0.3f, 1.0f));
        upload(nc.p, rand_vec(d.hc_dim(), r, 0.3f, 1.0f));
        upload(cw.p, rand_vec((size_t)d.hc_dim() * d.kernel, r, 0.6f));
        pw.key = qk.u8();
        pw.value = qv.u8();
        pw.norm_key = nk.f();
        pw.norm_query = nq.f();
        pw.norm_conv = nc.f();
        pw.conv1d = cw.f();
    }
};

// One copy of the stack's persistent state.
struct StackState {
    GdnLayout gdn;
    DevBuf st, cs, ple;
    AttnSide attn;
    StackState(const AttnShape& as, const GdnLayout& L, const PleDims& d)
        : gdn(L), st(gdn_state_floats(L.dims) * 4), cs(gdn_conv_state_floats(L.dims) * 4),
          ple(ple_conv_state_floats(d) * 4), attn(as) {}
};

// Window-sized device rows (inputs and outputs) for up to Tm tokens.
struct StackRows {
    int Tm;
    DevBuf qkv, beta, alpha, z, qf, kr, vr, ik, iq, X, rows;
    DevBuf conv, gout, q, g, k, ao, sc, cl, ns, pos4, ple_scr, c_conv, c_out, ple_saved, save;
    StackRows(int T, const AttnShape& as, const QsaShape& qs, const GdnLayout& L, const PleDims& d)
        : Tm(T), qkv((size_t)T * L.dims.conv_dim * 4), beta((size_t)T * L.dims.v_heads * 4),
          alpha((size_t)T * L.dims.v_heads * 4), z((size_t)T * L.dims.value_dim * 4),
          qf((size_t)T * as.n_head * 2 * kAttnHeadDim * 4), kr((size_t)T * as.n_head_kv * kAttnHeadDim * 4),
          vr(kr.bytes), ik((size_t)T * qs.head_dim * 4), iq((size_t)T * qs.n_head * qs.head_dim * 4),
          X((size_t)T * d.hc_dim() * 4), rows((size_t)T * d.n_heads * d.row_bytes()),
          conv((size_t)T * L.dims.conv_dim * 4),
          gout((size_t)T * L.dims.value_dim * 4), q((size_t)T * as.n_head * kAttnHeadDim * 4), g(q.bytes),
          k((size_t)T * as.n_head_kv * kAttnHeadDim * 4), ao(q.bytes), sc((size_t)T * (kCap / qs.kpool) * 4),
          cl((size_t)T * qsa_max_sel(qs) * 4), ns((size_t)T * 4), pos4((size_t)4 * T * 4),
          ple_scr(ple_scratch_floats(d, T) * 4), c_conv((size_t)T * L.dims.conv_dim * 4),
          c_out((size_t)T * L.dims.value_dim * 4),
          ple_saved(ple_conv_state_floats(d) * 4), save(verify_attn_save_bytes(as, qs, T)) {}
    void put(const std::vector<TokIn>& toks) {
        auto cat = [&](DevBuf& b, auto field) {
            using E = typename std::remove_reference_t<decltype(toks[0].*field)>::value_type;
            std::vector<E> h;
            for (const TokIn& t : toks) h.insert(h.end(), (t.*field).begin(), (t.*field).end());
            upload(b.p, h);
        };
        cat(qkv, &TokIn::qkv);
        cat(beta, &TokIn::beta);
        cat(alpha, &TokIn::alpha);
        cat(z, &TokIn::z);
        cat(qf, &TokIn::qf);
        cat(kr, &TokIn::kr);
        cat(vr, &TokIn::vr);
        cat(ik, &TokIn::ik);
        cat(iq, &TokIn::iq);
        cat(X, &TokIn::X);
        cat(rows, &TokIn::rows);
    }
};

struct StackOut {
    std::vector<float> gdn, attn, ple;   // [T][value_dim], [T][n_head * D], [T][hc_dim]
};

GdnConvArgs stack_conv(const StackW& w, StackState& s, StackRows& b, int T, bool write) {
    GdnConvArgs ca;
    ca.dims = w.gdn.dims;
    ca.qkv = b.qkv.f();
    ca.qkv_stride = w.gdn.qkv_stride;
    ca.conv_w = w.conv_w.f();
    ca.conv_state = s.cs.f();
    ca.out = b.conv.f();
    ca.T = T;
    ca.write_state = write;
    return ca;
}
GdnDeltaArgs stack_delta(const StackW& w, StackState& s, StackRows& b, int T, bool write) {
    GdnDeltaArgs da;
    da.dims = w.gdn.dims;
    da.ba_stride = w.gdn.ba_stride;
    da.z_stride = w.gdn.z_stride;
    da.qkv_conv = b.conv.f();
    da.beta_raw = b.beta.f();
    da.alpha_raw = b.alpha.f();
    da.dt_bias = w.dt.f();
    da.ssm_a = w.A.f();
    da.z = b.z.f();
    da.norm_w = w.nw.f();
    da.state = s.st.f();
    da.out = b.gout.f();
    da.T = T;
    da.write_state = write;
    return da;
}

// The reference: one single step of the token in row 0 of b at position pos, as decode runs it.
StackOut stack_single(const StackW& w, StackState& s, StackRows& b, int pos, const PleDims& d) {
    const AttnShape as;
    const QsaShape qs;
    const int D = kAttnHeadDim;
    check(launch_gdn_conv(stack_conv(w, s, b, 1, true), nullptr), "conv 1");
    check(launch_gdn_delta(stack_delta(w, s, b, 1, true), nullptr), "delta 1");
    int32_t p4[4];
    attn_text_positions(&pos, 1, p4);
    upload(b.pos4.p, std::vector<int32_t>(p4, p4 + 4));
    check(launch_attn_qk_norm_rope(as, b.qf.f(), b.kr.f(), w.qn.f(), w.kn.f(), b.pos4.i(), 1, b.q.f(), b.g.f(), b.k.f(),
                                   nullptr),
          "qk 1");
    check(launch_attn_kv_append(as, b.k.f(), b.vr.f(), pos, 1, s.attn.cache(), nullptr), "kv 1");
    launch_qsa_append_keys(qs, s.attn.qsa, b.ik.f(), 1, w.ikn.f(), nullptr);
    int n_cells = pos + 1;
    const int32_t* list = nullptr;
    if (!qsa_is_dense(pos, qs)) {
        launch_qsa_query(qs, b.iq.f(), pos, 1, w.iqn.f(), nullptr);
        const int64_t stride = qsa_visible_pools(pos, qs.kpool);
        launch_qsa_scores(qs, b.iq.f(), s.attn.qsa.pooled, pos, 1, stride, b.sc.f(), nullptr);
        launch_qsa_select(qs, b.sc.f(), stride, pos, 1, b.cl.i(), qsa_max_sel(qs), b.ns.i(), nullptr);
        n_cells = download<int32_t>(b.ns.p, 1)[0];
        list = b.cl.i();
    }
    check(launch_attn_decode(as, b.q.f(), b.g.f(), s.attn.cache(), list, n_cells, b.ao.f(), nullptr), "decode 1");
    if (!launch_ple_block(b.X.f(), b.rows.u8(), w.pw, d, 1, s.ple.f(), ple_scratch_from(b.ple_scr.f(), d, 1), nullptr))
        throw std::runtime_error("PLE refused");
    check(cudaDeviceSynchronize(), "single step");
    return {download<float>(b.gout.p, w.gdn.dims.value_dim), download<float>(b.ao.p, (size_t)as.n_head * D),
            download<float>(b.X.p, d.hc_dim())};
}

// A verify window of T rows at p0, then commit(n_keep). Returns the window's outputs (all T rows)
// and, in replay, the GDN commit's replayed outputs (n_keep rows).
StackOut stack_window(const StackW& w, StackState& s, StackRows& b, int p0, int T, int n_keep, const PleDims& d,
                      std::vector<float>* replay) {
    const AttnShape as;
    const QsaShape qs;
    const int D = kAttnHeadDim;
    // GDN window: the persistent state is read, never written.
    const GdnConvArgs ca = stack_conv(w, s, b, T, false);
    const GdnDeltaArgs da = stack_delta(w, s, b, T, false);
    check(launch_gdn_conv(ca, nullptr), "conv window");
    check(launch_gdn_delta(da, nullptr), "delta window");
    // Attention window, saved first.
    std::vector<int32_t> pos(T), p4((size_t)4 * T);
    for (int t = 0; t < T; ++t) pos[t] = p0 + t;
    attn_text_positions(pos.data(), T, p4.data());
    upload(b.pos4.p, p4);
    VerifyAttnSave sv;
    sv.base = b.save.p;
    sv.T_max = b.Tm;
    verify_attn_save(as, qs, s.attn.cache(), s.attn.qsa, p0, T, sv, nullptr);
    VerifyAttnArgs a;
    a.shape = as;
    a.q_full = b.qf.f();
    a.k_raw = b.kr.f();
    a.v_raw = b.vr.f();
    a.q_norm = w.qn.f();
    a.k_norm = w.kn.f();
    a.pos4 = b.pos4.i();
    a.cache = s.attn.cache();
    a.q_out = b.q.f();
    a.gate_out = b.g.f();
    a.k_out = b.k.f();
    a.out = b.ao.f();
    a.qshape = qs;
    a.qsa = &s.attn.qsa;
    a.idx_k_raw = b.ik.f();
    a.idx_q = b.iq.f();
    a.idx_k_norm = w.ikn.f();
    a.idx_q_norm = w.iqn.f();
    a.scores = b.sc.f();
    a.score_cap = (int64_t)T * (kCap / qs.kpool);
    a.cells = b.cl.i();
    a.n_sel = b.ns.i();
    a.p0 = p0;
    a.T = T;
    launch_verify_attn(a, nullptr);
    // PLE window, its history saved first.
    d2d(b.ple_saved.p, s.ple.p, s.ple.bytes);
    const PleScratch ps = ple_scratch_from(b.ple_scr.f(), d, T);
    if (!launch_ple_block(b.X.f(), b.rows.u8(), w.pw, d, T, s.ple.f(), ps, nullptr))
        throw std::runtime_error("PLE refused");
    check(cudaDeviceSynchronize(), "window");
    StackOut o{download<float>(b.gout.p, (size_t)T * w.gdn.dims.value_dim),
               download<float>(b.ao.p, (size_t)T * as.n_head * D),
               download<float>(b.X.p, (size_t)T * d.hc_dim())};
    // commit(n_keep)
    verify_gdn_commit(ca, da, n_keep, b.c_conv.f(), b.c_out.f(), nullptr);
    verify_attn_commit(as, qs, s.attn.cache(), s.attn.qsa, sv, b.ik.f(), w.ikn.f(), n_keep, nullptr);
    verify_ple_commit(d, s.ple.f(), b.ple_saved.f(), ps.normed, n_keep, nullptr);
    check(cudaDeviceSynchronize(), "commit");
    if (replay) *replay = download<float>(b.c_out.p, (size_t)n_keep * w.gdn.dims.value_dim);
    return o;
}

// Every byte of the two states; names the parts that differ.
std::string state_diff(const StackState& a, const StackState& b, const PleDims& d) {
    const AttnShape as;
    const QsaShape qs;
    const size_t kvn = (size_t)as.n_head_kv * kCap * kAttnHeadDim;
    std::string bad;
    auto cmp = [&](const char* name, bool eq) {
        if (!eq) bad += std::string(bad.empty() ? "" : ", ") + name;
    };
    cmp("gdn state", same(download<float>(a.st.p, gdn_state_floats(a.gdn.dims)), download<float>(b.st.p, gdn_state_floats(b.gdn.dims))));
    cmp("gdn conv", same(download<float>(a.cs.p, gdn_conv_state_floats(a.gdn.dims)), download<float>(b.cs.p, gdn_conv_state_floats(b.gdn.dims))));
    cmp("K cache", same(download<__half>(a.attn.k.p, kvn), download<__half>(b.attn.k.p, kvn)));
    cmp("V cache", same(download<__half>(a.attn.v.p, kvn), download<__half>(b.attn.v.p, kvn)));
    cmp("qsa n_tokens", a.attn.qsa.n_tokens == b.attn.qsa.n_tokens);
    cmp("qsa ring", same(download<float>(a.attn.qsa.k_ring, (size_t)qs.kpool * qs.head_dim),
                         download<float>(b.attn.qsa.k_ring, (size_t)qs.kpool * qs.head_dim)));
    cmp("qsa pooled", same(download<float>(a.attn.qsa.pooled, (size_t)a.attn.qsa.max_pools * qs.head_dim),
                           download<float>(b.attn.qsa.pooled, (size_t)b.attn.qsa.max_pools * qs.head_dim)));
    cmp("ple history", same(download<float>(a.ple.p, ple_conv_state_floats(d)), download<float>(b.ple.p, ple_conv_state_floats(d))));
    return bad;
}

void test_forced_reject(int p_start, uint64_t seed, const GdnCase& c) {
    const AttnShape as;
    const QsaShape qs;
    const PleDims d;
    const GdnLayout L = gdn_layout(c);
    const int D = kAttnHeadDim, Tm = 5;
    Rng rng(seed);
    const StackW w(L, d, rng);
    StackState ref(as, L, d), spec(as, L, d);
    // The same mid-sequence state in both: random GDN state and history, caches full of junk
    // (cells >= p_start included), p_start indexer keys, a random PLE history.
    {
        const auto st0 = rand_vec(gdn_state_floats(L.dims), rng, 0.2f);
        const auto cs0 = rand_vec(gdn_conv_state_floats(L.dims), rng, 1.0f);
        const auto pl0 = rand_vec(ple_conv_state_floats(d), rng, 1.0f);
        const size_t kvn = (size_t)as.n_head_kv * kCap * D;
        const auto kj = rand_half(kvn, rng, 1.5f), vj = rand_half(kvn, rng, 1.0f);
        DevBuf prefix((size_t)p_start * qs.head_dim * 4 + 4);
        upload(prefix.p, rand_vec((size_t)p_start * qs.head_dim, rng, 1.0f));
        for (StackState* s : {&ref, &spec}) {
            upload(s->st.p, st0);
            upload(s->cs.p, cs0);
            upload(s->ple.p, pl0);
            upload(s->attn.k.p, kj);
            upload(s->attn.v.p, vj);
            qsa_state_alloc(s->attn.qsa, qs, kCap);
            launch_qsa_append_keys(qs, s->attn.qsa, prefix.f(), p_start, w.ikn.f(), nullptr);
        }
        check(cudaDeviceSynchronize(), "prefix");
    }
    StackRows b(Tm, as, qs, L, d);
    // (T, n_keep): rows < n_keep are the true tokens, rows >= n_keep forced-wrong drafts.
    const int sched[][2] = {{1, 1}, {4, 1}, {3, 3}, {2, 0}, {5, 2}, {4, 4}, {3, 1}, {5, 5}, {4, 2}, {2, 1},
                            {5, 1}, {1, 0}, {3, 2}, {4, 3}, {5, 4}};
    int p = p_start, junk = 0, bad_out = 0, bad_state = 0, bad_replay = 0, windows = 0, sparse_rows = 0;
    for (const auto& e : sched) {
        const int T = e[0], keep = e[1];
        // reference: the n_keep true tokens, one single step each
        StackOut ref_o;
        for (int t = 0; t < keep; ++t) {
            b.put({make_tok(p + t, 0, L, d)});
            const StackOut o = stack_single(w, ref, b, p + t, d);
            ref_o.gdn.insert(ref_o.gdn.end(), o.gdn.begin(), o.gdn.end());
            ref_o.attn.insert(ref_o.attn.end(), o.attn.begin(), o.attn.end());
            ref_o.ple.insert(ref_o.ple.end(), o.ple.begin(), o.ple.end());
            sparse_rows += !qsa_is_dense(p + t, qs);
        }
        // the window: true rows, then forced-wrong drafts
        std::vector<TokIn> rows;
        for (int t = 0; t < T; ++t) rows.push_back(make_tok(p + t, t < keep ? 0u : (uint32_t)++junk, L, d));
        b.put(rows);
        std::vector<float> replay;
        const StackOut win = stack_window(w, spec, b, p, T, keep, d, &replay);
        const bool out_ok = same_rows(win.gdn, 0, ref_o.gdn, 0, (size_t)keep * L.dims.value_dim) &&
                            same_rows(win.attn, 0, ref_o.attn, 0, (size_t)keep * as.n_head * D) &&
                            same_rows(win.ple, 0, ref_o.ple, 0, (size_t)keep * d.hc_dim());
        const bool rep_ok = same_rows(replay, 0, ref_o.gdn, 0, (size_t)keep * L.dims.value_dim);
        const std::string diff = state_diff(ref, spec, d);
        if (!out_ok) std::printf("  reject[%s] p=%d T=%d n_keep=%d: accepted rows != single steps\n", c.name, p, T, keep);
        if (!rep_ok) std::printf("  reject[%s] p=%d T=%d n_keep=%d: GDN replay outputs != single steps\n", c.name, p, T, keep);
        if (!diff.empty()) std::printf("  reject[%s] p=%d T=%d n_keep=%d: state differs: %s\n", c.name, p, T, keep, diff.c_str());
        bad_out += !out_ok;
        bad_replay += !rep_ok;
        bad_state += !diff.empty();
        ++windows;
        p += keep;
    }
    EXPECT(bad_out == 0, "reject[%s] p0=%d: %d of %d windows' accepted rows != single steps", c.name, p_start, bad_out, windows);
    EXPECT(bad_replay == 0, "reject[%s] p0=%d: %d of %d GDN replays != single steps", c.name, p_start, bad_replay, windows);
    EXPECT(bad_state == 0, "reject[%s] p0=%d: %d of %d commits left a state != never seeing the rejected tokens", c.name,
           p_start, bad_state, windows);
    // Not vacuous: rejected rows existed and changed the window state before commit.
    EXPECT(junk > 0, "reject[%s] p0=%d: no forced-wrong draft", c.name, p_start);
    if (p_start >= 2040)
        EXPECT(sparse_rows > 0, "reject[%s] p0=%d: no sparse QSA row reached", c.name, p_start);
    std::printf("[reject %s] p0=%d..%d: %d windows, %d forced-wrong drafts, %d sparse rows; state == never seen\n",
                c.name, p_start, p, windows, junk, sparse_rows);
}

// The window must change the state it saves (or the commit test proves nothing): after a window
// of junk with no commit, the attention, QSA and PLE states differ from before.
void test_reject_not_vacuous(const GdnCase& c) {
    const AttnShape as;
    const QsaShape qs;
    const PleDims d;
    const GdnLayout L = gdn_layout(c);
    Rng rng(0x7E57);
    const StackW w(L, d, rng);
    StackState a(as, L, d), s(as, L, d);
    for (StackState* x : {&a, &s}) {
        check(cudaMemset(x->st.p, 0, x->st.bytes), "memset");
        check(cudaMemset(x->cs.p, 0, x->cs.bytes), "memset");
        check(cudaMemset(x->ple.p, 0, x->ple.bytes), "memset");
        check(cudaMemset(x->attn.k.p, 0, x->attn.k.bytes), "memset");
        check(cudaMemset(x->attn.v.p, 0, x->attn.v.bytes), "memset");
        qsa_state_alloc(x->attn.qsa, qs, kCap);
    }
    StackRows b(4, as, qs, L, d);
    std::vector<TokIn> rows;
    for (int t = 0; t < 4; ++t) rows.push_back(make_tok(t, 1000u + t, L, d));
    b.put(rows);
    // the window's launches without the commit
    check(launch_gdn_conv(stack_conv(w, s, b, 4, false), nullptr), "conv");
    check(launch_gdn_delta(stack_delta(w, s, b, 4, false), nullptr), "delta");
    std::vector<int32_t> pos{0, 1, 2, 3}, p4(16);
    attn_text_positions(pos.data(), 4, p4.data());
    upload(b.pos4.p, p4);
    VerifyAttnArgs va;
    va.shape = as;
    va.q_full = b.qf.f();
    va.k_raw = b.kr.f();
    va.v_raw = b.vr.f();
    va.q_norm = w.qn.f();
    va.k_norm = w.kn.f();
    va.pos4 = b.pos4.i();
    va.cache = s.attn.cache();
    va.q_out = b.q.f();
    va.gate_out = b.g.f();
    va.k_out = b.k.f();
    va.out = b.ao.f();
    va.qshape = qs;
    va.qsa = &s.attn.qsa;
    va.idx_k_raw = b.ik.f();
    va.idx_q = b.iq.f();
    va.idx_k_norm = w.ikn.f();
    va.idx_q_norm = w.iqn.f();
    va.scores = b.sc.f();
    va.score_cap = 4 * (kCap / qs.kpool);
    va.cells = b.cl.i();
    va.n_sel = b.ns.i();
    va.p0 = 0;
    va.T = 4;
    launch_verify_attn(va, nullptr);
    if (!launch_ple_block(b.X.f(), b.rows.u8(), w.pw, d, 4, s.ple.f(), ple_scratch_from(b.ple_scr.f(), d, 4), nullptr))
        throw std::runtime_error("PLE refused");
    check(cudaDeviceSynchronize(), "window");
    const std::string diff = state_diff(a, s, d);
    for (const char* part : {"K cache", "V cache", "qsa n_tokens", "qsa ring", "qsa pooled", "ple history"})
        EXPECT(diff.find(part) != std::string::npos, "a junk window did not change the %s", part);
    EXPECT(diff.find("gdn") == std::string::npos, "the GDN window wrote its state: %s", diff.c_str());
    std::printf("[reject %s] an uncommitted junk window changes: %s\n", c.name, diff.c_str());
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
        // GDN geometry: Flash-Next regression, the Qwen4 split, a synthetic contrast.
        for (const GdnCase& g : kGdnCases) test_gdn(g);
        test_attn_guard();
        // dense; crossing the QSA threshold (rows r = 2048..2052, sparse from r = 2051); sparse
        const int p0s[] = {37, 2048, 3001};
        uint64_t seed = 0xA77E0000;
        for (int p0 : p0s)
            for (int T = 1; T <= 5; ++T) test_attn_window(p0, T, ++seed);
        test_attn_window(3001, 8, ++seed);
        test_ple();
        // Q7b: commit / forced reject; dense, then across pool 512 and the 2052 threshold.
        // The GDN-touching paths run every geometry; the 2052-threshold run stays on Flash-Next
        // (the threshold is a QSA property, not a GDN one).
        for (const GdnCase& g : kGdnCases) test_reject_not_vacuous(g);
        for (size_t i = 0; i < sizeof(kGdnCases) / sizeof(kGdnCases[0]); ++i)
            test_forced_reject(37, 0x5EC0001ull + i, kGdnCases[i]);
        test_forced_reject(2041, 0x5EC0002, kGdnCases[0]);
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

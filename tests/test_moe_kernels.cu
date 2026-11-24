// GPU expert kernels per type pair test (DESIGN-v2b 9, task S4). Owner: S4.
//
// Failure modes this test must catch:
//   E1  a q8_1 instance (IQ2_S, IQ2_XXS, IQ1_M x Q2_0; fused Q2_0) computes the wrong thing: wrong format
//       traits, row stride, gate/up swapped, silu, token or slot indexing: every h and yd row must be bitwise
//       the S3a/S3b GEMV (quant::gemv_fn) of the same row and q8_1 activations followed by K5's silu
//   E2  the fused layout is wrong (up offset, halves swapped, the unused `up` field read): the reference
//       runs one GEMV over the whole 2 ff-row gate_up matrix and splits it; the test sets `up` to the gate
//       pointer so a kernel that reads it computes silu(g) * g
//   E3  the Q8_0 instance differs from K4/K5 in any activation form (f32, Q4X_ACT_Q8 Avx2 and Generic):
//       bitwise against launch_expert_gate_up + launch_expert_silu_glu + launch_expert_down on recorded
//       inputs (the S1 oracle dump's MoE input and routing, the Q8_0 file's experts)
//   E4  a window's bits depend on how it is grouped: the window equals its tokens computed one at a time,
//       with max_nc 1 (one group per pair) and 8, and with the groups in reverse order: bitwise
//   E5  writes outside the window's slots: one spare slot of canaries in h and yd, and every assigned slot
//       written
//   E6  a token or slot index out of range reads or writes out of bounds: it is skipped, canaries intact
//   E7  an unsupported pair, form or shape is accepted: expert_kernels() returns !ok, launchers throw
//   E8  not repeatable: the window is launched twice, bitwise
//   E9  precision regresses beyond GEMV noise against the CPU lane (S5's CpuExperts on S2's exact tier, the
//       parity reference): per (token, expert) output rel-L2 <= 5e-2 and cos >= 0.999 (DESIGN-v2b 7.2,
//       default-mode GEMV column), on real expert rows of the IQ2_XS file and of the MTP pack
//   E11 the f32-h down (expert_down_f32h: h quantized to q8_1 in LDS inside down) differs from
//       quantize_q8_1 + expert_down: wrong block / column in LDS, a partial group's invalid column stored,
//       a barrier missing (a warp reading blocks another warp has not written): bitwise at max_nc 8/1/3,
//       one-token windows, and the out-of-range slot skipped
//   E10 too slow (--bench, not in CTest): expert bytes per second at the real shapes (10 routed experts
//       per token, gate/up [2560 -> 640], down Q2_0 [640 -> 2560]), decode and verify windows, weights
//       rotated over > 512 MB; the gate is 60 % of 640 GB/s for the decode step
//
// Inputs: the S1 oracle dump (Q4X_TEST_DUMP, default the box's s1-oracle-cpu) gives the MoE input
// hc_mixed-<l>.dup1 and the routing ffn_moe_topk-<l> of layer l; models from Q4X_TEST_Q8_MODEL,
// Q4X_TEST_IQ2XS_MODEL and Q4X_TEST_MTP_HEAD (defaults: the box's copies). A missing model skips its case
// with a SKIP line (Q8_0 falls back to synthetic experts); a missing dump uses seeded synthetic inputs.
// Exit 77 when no GPU is present or every real-weight case was skipped.

#include "quant_gpu_common.h"
#include "moe/expert_kernels.h"
#include "moe/cpu_experts.h"
#include "model/qwen4exp/q4x_moe.h"

using namespace qgt;
namespace m = nt::moe;
namespace q4 = nt::q4x;

namespace {

constexpr int kHidden = 2560, kFf = 640, kUsed = 10;
constexpr uint32_t kCanary = 0x7fc0dead;
constexpr int kGuard = 2;   // canary slots past n_slots in the q8_1 cases' output buffers

const Fmt kFmts[] = {
    {GGMLType::Q8_0, "Q8_0", 32, 34, nullptr, nullptr},
    {q::kGGMLTypeQ2_0, "Q2_0", 64, 18, nullptr, nullptr},
    {GGMLType::IQ2_S, "IQ2_S", 256, 82, nullptr, nullptr},
    {GGMLType::IQ2_XXS, "IQ2_XXS", 256, 66, nullptr, nullptr},
    {GGMLType::IQ1_M, "IQ1_M", 256, 56, nullptr, nullptr},
};

size_t row_bytes(GGMLType t, int cols) {
    for (const Fmt& f : kFmts)
        if (f.type == t) return (size_t)(cols / f.qk) * f.bs;
    return 0;
}

std::string env_or(const char* name, const char* def) {
    const char* e = std::getenv(name);
    return e && *e ? e : def;
}

template<typename T>
bool read_file(const std::string& path, std::vector<T>& out, size_t n) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    out.resize(n);
    const bool ok = std::fread(out.data(), sizeof(T), n, f) == n;
    std::fclose(f);
    return ok;
}

// MoE input (T columns of kHidden) and routing (T x kUsed ids) of layer l: recorded, else seeded synthetic.
struct Inputs {
    std::vector<float> x;
    std::vector<int32_t> ids;
    bool recorded = false;
};

Inputs load_inputs(int layer, int T, uint64_t seed) {
    Inputs in;
    const std::string dir = env_or("Q4X_TEST_DUMP", "/home/prodrifterdk/.hermes/workspaces/qwen38-engine/dumps/s1-oracle-cpu");
    std::vector<float> x, ids;
    const std::string l = std::to_string(layer);
    // The dump stores the top-k ids as f32 values (its manifest says i32): exact integers below 2^24.
    if (read_file(dir + "/hc_mixed-" + l + ".dup1.bin", x, (size_t)8 * kHidden) &&
        read_file(dir + "/ffn_moe_topk-" + l + ".bin", ids, (size_t)8 * kUsed)) {
        in.x.assign(x.begin(), x.begin() + (size_t)T * kHidden);
        in.recorded = true;
        for (size_t i = 0; i < (size_t)T * kUsed; ++i) {
            const float v = ids[i];
            if (!(v >= 0.0f && v < 512.0f) || v != std::floor(v)) { in.recorded = false; break; }
            in.ids.push_back((int32_t)v);
        }
        if (in.recorded) return in;
        in.ids.clear();
    }
    Rng rng(seed);
    in.x.resize((size_t)T * kHidden);
    for (float& v : in.x) v = 2.0f * rng.uni() - 1.0f;
    in.ids.resize((size_t)T * kUsed);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < kUsed; ++k) {
            // distinct within a token, shared across tokens now and then
            int e;
            bool dup;
            do {
                e = (int)(rng.next() % 24);
                dup = false;
                for (int j = 0; j < k; ++j) dup |= in.ids[(size_t)t * kUsed + j] == e;
            } while (dup);
            in.ids[(size_t)t * kUsed + k] = e;
        }
    return in;
}

// Distinct experts of a window, in first-use order, and the (tok, slot) pairs of each.
struct Window {
    std::vector<int> experts;                 // expert id per group
    std::vector<std::vector<int>> tok, slot;  // per group
};

Window make_window(const std::vector<int32_t>& ids, int T) {
    Window w;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < kUsed; ++k) {
            const int e = ids[(size_t)t * kUsed + k];
            size_t gi = 0;
            while (gi < w.experts.size() && w.experts[gi] != e) ++gi;
            if (gi == w.experts.size()) { w.experts.push_back(e); w.tok.emplace_back(); w.slot.emplace_back(); }
            w.tok[gi].push_back(t);
            w.slot[gi].push_back(t * kUsed + k);
        }
    return w;
}

// Experts of one layer on host and device: expert i at dev + i * bytes, gate | up | down (fused: gate_up | down).
struct Experts {
    GGMLType gu = GGMLType::F32, dn = GGMLType::F32;
    bool fused = false;
    size_t gu_row = 0, dn_row = 0, bytes = 0;
    std::vector<int> ids;                     // file expert id of each local expert
    std::vector<std::vector<uint8_t>> host;   // per local expert
    uint8_t* dev = nullptr;
    size_t gate_off() const { return 0; }
    size_t up_off() const { return (size_t)kFf * gu_row; }
    size_t down_off() const { return (size_t)2 * kFf * gu_row; }
    int local(int e) const { for (size_t i = 0; i < ids.size(); ++i) if (ids[i] == e) return (int)i; return -1; }
};

void upload(Experts& ex) {
    CK(cudaMalloc((void**)&ex.dev, ex.bytes * ex.host.size()));
    for (size_t i = 0; i < ex.host.size(); ++i)
        CK(cudaMemcpy(ex.dev + i * ex.bytes, ex.host[i].data(), ex.bytes, cudaMemcpyHostToDevice));
}

// Reads the experts `want` of a layer from a GGUF (separate gate/up/down tensors, or fused gate_up + down).
bool read_experts(const Gguf& g, const std::string& gate, const std::string& up, const std::string& down,
                  bool fused, const std::vector<int>& want, Experts& ex) {
    const Fmt* f = nullptr;
    int cols = 0;
    std::vector<uint8_t> a, b, c;
    for (int e : want) {
        if (fused) {
            if (!read_rows(g, gate, e, 0, 2 * kFf, a, cols, f, kFmts) || cols != kHidden) return false;
        } else {
            if (!read_rows(g, gate, e, 0, kFf, a, cols, f, kFmts) || cols != kHidden) return false;
            ex.gu = f->type;
            if (!read_rows(g, up, e, 0, kFf, b, cols, f, kFmts) || cols != kHidden || f->type != ex.gu) return false;
        }
        ex.gu = fused ? f->type : ex.gu;
        if (!read_rows(g, down, e, 0, kHidden, c, cols, f, kFmts) || cols != kFf) return false;
        ex.dn = f->type;
        std::vector<uint8_t> blob(a);
        blob.insert(blob.end(), b.begin(), b.end());
        blob.insert(blob.end(), c.begin(), c.end());
        ex.host.push_back(std::move(blob));
        ex.ids.push_back(e);
    }
    ex.fused = fused;
    ex.gu_row = row_bytes(ex.gu, kHidden);
    ex.dn_row = row_bytes(ex.dn, kFf);
    ex.bytes = 2 * kFf * ex.gu_row + kHidden * ex.dn_row;
    for (const auto& h : ex.host)
        if (h.size() != ex.bytes) return false;
    return true;
}

std::vector<int> distinct(const std::vector<int32_t>& ids) {
    std::vector<int> out;
    for (int e : ids)
        if (std::find(out.begin(), out.end(), e) == out.end()) out.push_back(e);
    return out;
}

// Device group table for a window: groups of at most max_nc pairs (a group with more pairs is split, the
// split parts read the same expert), optionally reversed.
Dev<m::ExpertGroup>* build_groups(const Experts& ex, const Window& w, int max_nc, bool reverse, int& n_groups) {
    std::vector<m::ExpertGroup> gs;
    for (size_t gi = 0; gi < w.experts.size(); ++gi) {
        const uint8_t* base = ex.dev + (size_t)ex.local(w.experts[gi]) * ex.bytes;
        for (size_t p0 = 0; p0 < w.tok[gi].size(); p0 += max_nc) {
            m::ExpertGroup g;
            g.gate = base + ex.gate_off();
            g.up = ex.fused ? base : base + ex.up_off();   // fused: a wrong pointer that is still in bounds (E2)
            g.down = base + ex.down_off();
            g.nc = (int)std::min<size_t>(max_nc, w.tok[gi].size() - p0);
            for (int j = 0; j < g.nc; ++j) { g.tok[j] = w.tok[gi][p0 + j]; g.slot[j] = w.slot[gi][p0 + j]; }
            gs.push_back(g);
        }
    }
    if (reverse) std::reverse(gs.begin(), gs.end());
    n_groups = (int)gs.size();
    auto* d = new Dev<m::ExpertGroup>(gs.size());
    CK(cudaMemcpy(d->p, gs.data(), gs.size() * sizeof(m::ExpertGroup), cudaMemcpyHostToDevice));
    return d;
}

std::vector<float> d2h(const float* p, size_t n) {
    std::vector<float> v(n);
    CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
    return v;
}

void fill_canary(float* p, size_t n) {
    std::vector<uint32_t> c(n, kCanary);
    CK(cudaMemcpy(p, c.data(), n * 4, cudaMemcpyHostToDevice));
}

// Slots [0, used) must all be written, slots [used, total) all canaries.
void check_slots(const std::vector<float>& v, int used, int total, int width, const std::string& what) {
    for (int s = 0; s < total; ++s) {
        int canaries = 0;
        for (int i = 0; i < width; ++i) canaries += f2bits(v[(size_t)s * width + i]) == kCanary;
        if (s < used && canaries == width) { fail(what + ": slot " + std::to_string(s) + " not written"); return; }
        if (s >= used && canaries != width) { fail(what + ": spare slot " + std::to_string(s) + " written"); return; }
    }
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b, size_t n, const std::string& what) {
    if (std::memcmp(a.data(), b.data(), n * 4) == 0) return true;
    size_t i = 0;
    while (f2bits(a[i]) == f2bits(b[i])) ++i;
    char buf[160];
    std::snprintf(buf, sizeof buf, ": differs bitwise at %zu (%.9g vs %.9g)", i, (double)a[i], (double)b[i]);
    fail(what + buf);
    return false;
}

// ------------------------------------------------------------------ q8_1 pairs (E1, E2, E4-E6, E8, E9) ----

struct Stats { double worst_l2 = 0, worst_cos = 1; };

// Window chain: q8_1 x -> gate_up -> q8_1 h -> down. n_slots = T * kUsed + 1 (one spare slot); h and yd
// hold kGuard more slots past n_slots.
// f32h: down quantizes h itself (expert_down_f32h) instead of quantize_q8_1 + expert_down.
void run_q8_1_window(const m::ExpertKernels& k, const Experts& ex, const Window& w, int T, const uint8_t* xq,
                     float* h, uint8_t* hq, float* yd, int max_nc, bool reverse, bool f32h = false) {
    const int n_slots = T * kUsed + 1;
    int ng = 0;
    Dev<m::ExpertGroup>* groups = build_groups(ex, w, max_nc, reverse, ng);
    fill_canary(h, (size_t)(n_slots + kGuard) * kFf);
    fill_canary(yd, (size_t)(n_slots + kGuard) * kHidden);
    m::ExpertActs ax;
    ax.q8_1 = xq;
    m::expert_gate_up(k, groups->p, ng, max_nc, ax, T, h, n_slots, {kHidden, kFf}, nullptr);
    if (f32h) {
        m::expert_down_f32h(k, groups->p, ng, max_nc, h, n_slots, yd, {kHidden, kFf}, nullptr);
    } else {
        q::quantize_q8_1(h, hq, kFf, T * kUsed, nullptr);
        m::ExpertActs ah;
        ah.q8_1 = hq;
        m::expert_down(k, groups->p, ng, max_nc, ah, n_slots, yd, {kHidden, kFf}, nullptr);
    }
    CK(cudaDeviceSynchronize());
    delete groups;
}

bool case_q8_1(const std::string& name, const Gguf* g, const std::string& gate, const std::string& up,
               const std::string& down, bool fused, int layer, nt::CpuPool& pool, Stats& st) {
    const int T = 4;
    const Inputs in = load_inputs(layer, T, 1000 + layer);
    Experts ex;
    if (!g || !read_experts(*g, gate, up, down, fused, distinct(in.ids), ex)) {
        std::printf("SKIP: %s: experts not readable\n", name.c_str());
        return false;
    }
    const m::ExpertKernels k = m::expert_kernels(ex.gu, ex.dn, fused, m::ExpertAct::Q8_1);
    if (!k.ok()) { fail(name + ": pair not supported"); return true; }
    if (m::expert_gate_up_row_bytes(k, {kHidden, kFf}) != ex.gu_row ||
        m::expert_down_row_bytes(k, {kHidden, kFf}) != ex.dn_row)
        fail(name + ": row bytes differ from the file's");
    upload(ex);
    const Window w = make_window(in.ids, T);
    const int n_slots = T * kUsed + 1, nbx = kHidden / 32, nbh = kFf / 32;

    Dev<float> dx((size_t)T * kHidden);
    Dev<uint8_t> dxq((size_t)T * nbx * 36), dhq((size_t)n_slots * nbh * 36);
    Dev<float> dh((size_t)(n_slots + kGuard) * kFf), dyd((size_t)(n_slots + kGuard) * kHidden);
    CK(cudaMemcpy(dx.p, in.x.data(), in.x.size() * 4, cudaMemcpyHostToDevice));
    q::quantize_q8_1(dx.p, dxq.p, kHidden, T, nullptr);

    // Reference: per pair, GEMV of gate and up (fused: one GEMV over the 2 ff rows), K5 silu, q8_1, GEMV down.
    const q::GemvFn gemv_gu = q::gemv_fn(ex.gu), gemv_dn = q::gemv_fn(ex.dn);
    Dev<float> rg((size_t)2 * kFf), rh((size_t)n_slots * kFf), ryd((size_t)n_slots * kHidden);
    Dev<uint8_t> rhq((size_t)n_slots * nbh * 36);
    fill_canary(rh.p, rh.n);
    fill_canary(ryd.p, ryd.n);
    for (size_t gi = 0; gi < w.experts.size(); ++gi) {
        const uint8_t* base = ex.dev + (size_t)ex.local(w.experts[gi]) * ex.bytes;
        for (size_t j = 0; j < w.tok[gi].size(); ++j) {
            const int t = w.tok[gi][j], s = w.slot[gi][j];
            const uint8_t* xt = dxq.p + (size_t)t * nbx * 36;
            if (fused) {
                gemv_gu(base, xt, rg.p, 2 * kFf, kHidden, 1, nullptr);
            } else {
                gemv_gu(base + ex.gate_off(), xt, rg.p, kFf, kHidden, 1, nullptr);
                gemv_gu(base + ex.up_off(), xt, rg.p + kFf, kFf, kHidden, 1, nullptr);
            }
            q4::launch_expert_silu_glu(rg.p, rg.p + kFf, rh.p + (size_t)s * kFf, kFf, nullptr);
            q::quantize_q8_1(rh.p + (size_t)s * kFf, rhq.p + (size_t)s * nbh * 36, kFf, 1, nullptr);
            gemv_dn(base + ex.down_off(), rhq.p + (size_t)s * nbh * 36, ryd.p + (size_t)s * kHidden, kHidden, kFf, 1, nullptr);
        }
    }
    CK(cudaDeviceSynchronize());
    const std::vector<float> ref_h = d2h(rh.p, rh.n), ref_yd = d2h(ryd.p, ryd.n);

    // E1/E2/E5: the window (max_nc 8) against the reference, bitwise; spare slot untouched.
    run_q8_1_window(k, ex, w, T, dxq.p, dh.p, dhq.p, dyd.p, 8, false);
    const std::vector<float> h8 = d2h(dh.p, dh.n), yd8 = d2h(dyd.p, dyd.n);
    same_bits(h8, ref_h, (size_t)T * kUsed * kFf, name + " h vs gemv + K5 silu");
    same_bits(yd8, ref_yd, (size_t)T * kUsed * kHidden, name + " yd vs gemv down");
    check_slots(h8, T * kUsed, n_slots + kGuard, kFf, name + " h");
    check_slots(yd8, T * kUsed, n_slots + kGuard, kHidden, name + " yd");

    // E8: again; E4: max_nc 1 (a group per pair) reversed, and each token alone.
    run_q8_1_window(k, ex, w, T, dxq.p, dh.p, dhq.p, dyd.p, 8, false);
    same_bits(d2h(dyd.p, dyd.n), yd8, yd8.size(), name + " repeat");
    run_q8_1_window(k, ex, w, T, dxq.p, dh.p, dhq.p, dyd.p, 1, true);
    same_bits(d2h(dyd.p, dyd.n), yd8, (size_t)T * kUsed * kHidden, name + " max_nc 1 reversed");
    run_q8_1_window(k, ex, w, T, dxq.p, dh.p, dhq.p, dyd.p, 3, true);
    same_bits(d2h(dyd.p, dyd.n), yd8, (size_t)T * kUsed * kHidden, name + " max_nc 3 reversed");
    {
        std::vector<float> one((size_t)n_slots * kHidden);
        for (int t = 0; t < T; ++t) {
            const Window wt = make_window(std::vector<int32_t>(in.ids.begin() + (size_t)t * kUsed,
                                                               in.ids.begin() + (size_t)(t + 1) * kUsed), 1);
            run_q8_1_window(k, ex, wt, 1, dxq.p + (size_t)t * nbx * 36, dh.p, dhq.p, dyd.p, 1, false);
            const std::vector<float> v = d2h(dyd.p, (size_t)kUsed * kHidden);
            std::memcpy(&one[(size_t)t * kUsed * kHidden], v.data(), v.size() * 4);
        }
        same_bits(one, yd8, (size_t)T * kUsed * kHidden, name + " tokens one at a time vs window");
    }

    // E11: down quantizing h in LDS (expert_down_f32h) gives the two-launch bits, for every group shape
    // (max_nc 8 / 1 reversed / 3 reversed: LDS columns, invalid columns of partial groups), writes only
    // the window's slots, and the decode step's single-token windows too.
    if (m::expert_down_f32h_supported(k, {kHidden, kFf})) {
        for (int mnc : {8, 1, 3}) {
            run_q8_1_window(k, ex, w, T, dxq.p, dh.p, dhq.p, dyd.p, mnc, mnc != 8, true);
            const std::vector<float> v = d2h(dyd.p, dyd.n);
            same_bits(v, yd8, (size_t)T * kUsed * kHidden, name + " f32-h down max_nc " + std::to_string(mnc));
            check_slots(v, T * kUsed, n_slots + kGuard, kHidden, name + " f32-h down yd");
        }
        const Window w0 = make_window(std::vector<int32_t>(in.ids.begin(), in.ids.begin() + kUsed), 1);
        run_q8_1_window(k, ex, w0, 1, dxq.p, dh.p, dhq.p, dyd.p, 1, false, true);
        same_bits(d2h(dyd.p, (size_t)kUsed * kHidden), yd8, (size_t)kUsed * kHidden, name + " f32-h down one token");
    } else {
        fail(name + ": f32-h down not supported at the model shape");
    }

    // E9: against the CPU lane.
    nt::moe::CpuExperts lane(pool, kHidden, kFf);
    m::ExpertTypes types;
    types.gate_up = (nt::quant::QType)(int)ex.gu;
    types.down = (nt::quant::QType)(int)ex.dn;
    std::vector<m::CpuExpertJob> jobs(w.experts.size());
    std::vector<std::vector<int32_t>> toks(w.experts.size());
    std::vector<std::vector<float>> outs(w.experts.size());
    for (size_t gi = 0; gi < w.experts.size(); ++gi) {
        const uint8_t* base = ex.host[ex.local(w.experts[gi])].data();
        toks[gi].assign(w.tok[gi].begin(), w.tok[gi].end());
        outs[gi].assign(toks[gi].size() * kHidden, 0.0f);
        jobs[gi].gate = base + ex.gate_off();
        jobs[gi].up = base + ex.up_off();
        jobs[gi].down = base + ex.down_off();
        jobs[gi].n_tok = (int)toks[gi].size();
        jobs[gi].tok = toks[gi].data();
        jobs[gi].out = outs[gi].data();
    }
    lane.run(types, in.x.data(), T, jobs.data(), (int)jobs.size());
    double worst_l2 = 0, worst_cos = 1;
    for (size_t gi = 0; gi < w.experts.size(); ++gi)
        for (size_t j = 0; j < toks[gi].size(); ++j) {
            const float* c = &outs[gi][j * kHidden];
            const float* gp = &yd8[(size_t)w.slot[gi][j] * kHidden];
            double num = 0, den = 0, dot = 0, nc = 0, ng = 0;
            for (int i = 0; i < kHidden; ++i) {
                const double e = (double)gp[i] - c[i];
                num += e * e; den += (double)c[i] * c[i];
                dot += (double)gp[i] * c[i]; nc += (double)c[i] * c[i]; ng += (double)gp[i] * gp[i];
            }
            const double l2 = std::sqrt(num / std::max(den, 1e-300));
            const double cs = dot / std::sqrt(std::max(nc * ng, 1e-300));
            worst_l2 = std::max(worst_l2, l2);
            worst_cos = std::min(worst_cos, cs);
        }
    st.worst_l2 = std::max(st.worst_l2, worst_l2);
    st.worst_cos = std::min(st.worst_cos, worst_cos);
    char buf[256];
    std::snprintf(buf, sizeof buf, "  %-30s layer %2d %s T=%d groups %zu  vs CPU lane: worst rel-L2 %.3e  worst cos %.7f\n",
                  name.c_str(), layer, in.recorded ? "recorded" : "synthetic", T, w.experts.size(), worst_l2, worst_cos);
    std::printf("%s", buf);
    if (!(worst_l2 <= 5e-2) || !(worst_cos >= 0.999)) fail(name + ": outside the GEMV tolerance of the CPU lane");

    // E6: a pair with an out-of-range token is skipped by gate_up (down reads only its slot, which is in
    // range, so down writes it), a pair with an out-of-range slot by both stages.
    {
        m::ExpertGroup bad;
        const uint8_t* base = ex.dev;
        bad.gate = base; bad.up = fused ? base : base + ex.up_off(); bad.down = base + ex.down_off();
        bad.nc = 3;
        bad.tok[0] = 0; bad.slot[0] = 0;
        bad.tok[1] = T; bad.slot[1] = 1;           // token out of range
        bad.tok[2] = 0; bad.slot[2] = n_slots;     // slot out of range
        Dev<m::ExpertGroup> dg(1);
        CK(cudaMemcpy(dg.p, &bad, sizeof bad, cudaMemcpyHostToDevice));
        fill_canary(dh.p, dh.n);
        fill_canary(dyd.p, dyd.n);
        m::ExpertActs ax;
        ax.q8_1 = dxq.p;
        m::expert_gate_up(k, dg.p, 1, 4, ax, T, dh.p, n_slots, {kHidden, kFf}, nullptr);
        m::ExpertActs ah;
        ah.q8_1 = dhq.p;
        m::expert_down(k, dg.p, 1, 4, ah, n_slots, dyd.p, {kHidden, kFf}, nullptr);
        CK(cudaDeviceSynchronize());
        check_slots(d2h(dh.p, dh.n), 1, n_slots + kGuard, kFf, name + " bad indices h");
        check_slots(d2h(dyd.p, dyd.n), 2, n_slots + kGuard, kHidden, name + " bad indices yd");
        fill_canary(dyd.p, dyd.n);   // E11 + E6: the f32-h down skips the out-of-range slot too
        m::expert_down_f32h(k, dg.p, 1, 4, dh.p, n_slots, dyd.p, {kHidden, kFf}, nullptr);
        CK(cudaDeviceSynchronize());
        check_slots(d2h(dyd.p, dyd.n), 2, n_slots + kGuard, kHidden, name + " bad indices yd (f32-h down)");
    }
    CK(cudaFree(ex.dev));
    return true;
}

// ------------------------------------------------------------------ Q8_0 against K4/K5 (E3, E4) ----

bool case_q8_0(const Gguf* g, int layer) {
    const int T = 2;
    const Inputs in = load_inputs(layer, T, 77);
    const std::vector<int> want = distinct(in.ids);
    Experts ex;
    const std::string l = "blk." + std::to_string(layer) + ".";
    bool real = g && read_experts(*g, l + "ffn_gate_exps.weight", l + "ffn_up_exps.weight", l + "ffn_down_exps.weight",
                                  false, want, ex);
    if (!real) {
        std::printf("SKIP: Q8_0 experts not readable, synthetic Q8_0 experts instead\n");
        ex = Experts{};
        ex.gu = ex.dn = GGMLType::Q8_0;
        ex.gu_row = row_bytes(GGMLType::Q8_0, kHidden);
        ex.dn_row = row_bytes(GGMLType::Q8_0, kFf);
        ex.bytes = 2 * kFf * ex.gu_row + kHidden * ex.dn_row;
        Rng rng(5);
        for (int e : want) {
            std::vector<uint8_t> blob(ex.bytes);
            for (size_t b = 0; b < blob.size() / 34; ++b) {
                const uint16_t d = f2h_bits(0.002f * (float)(1 + rng.next() % 16));
                std::memcpy(&blob[b * 34], &d, 2);
                for (int i = 0; i < 32; ++i) blob[b * 34 + 2 + i] = (uint8_t)(rng.next() & 0xff);
            }
            ex.host.push_back(std::move(blob));
            ex.ids.push_back(e);
        }
    }
    upload(ex);
    const Window w = make_window(in.ids, T);
    const int n_slots = T * kUsed + 1;
    Dev<float> dx((size_t)T * kHidden);
    CK(cudaMemcpy(dx.p, in.x.data(), in.x.size() * 4, cudaMemcpyHostToDevice));
    Dev<int8_t> aqx((size_t)T * kHidden), aqh((size_t)n_slots * kFf);
    Dev<float> adx((size_t)T * kHidden / 32), adh((size_t)n_slots * kFf / 32);
    Dev<float> eg((size_t)kUsed * kFf), eu((size_t)kUsed * kFf), eh((size_t)kUsed * kFf);
    Dev<float> ryd((size_t)kUsed * kHidden), dh((size_t)n_slots * kFf), dyd((size_t)n_slots * kHidden);
    Dev<const uint8_t*> tab((size_t)3 * kUsed);
    q4::launch_q8_act_quantize(dx.p, T * kHidden, aqx.p, adx.p, q4::ActQ8Round::X86, nullptr);

    const struct { m::ExpertAct act; bool q8; q4::Q8DotOrder order; const char* name; } modes[] = {
        {m::ExpertAct::F32, false, q4::Q8DotOrder::Avx2, "f32"},
        {m::ExpertAct::Q8Avx2, true, q4::Q8DotOrder::Avx2, "Q4X_ACT_Q8 avx2"},
        {m::ExpertAct::Q8Generic, true, q4::Q8DotOrder::Generic, "Q4X_ACT_Q8 generic"},
    };
    for (const auto& md : modes) {
        const m::ExpertKernels k = m::expert_kernels(GGMLType::Q8_0, GGMLType::Q8_0, false, md.act);
        if (!k.ok()) { fail(std::string("Q8_0 ") + md.name + ": pair not supported"); continue; }
        // K4/K5, one token at a time, as q4x_forward runs them.
        std::vector<float> kh((size_t)T * kUsed * kFf), kyd((size_t)T * kUsed * kHidden);
        for (int t = 0; t < T; ++t) {
            std::vector<const uint8_t*> ht(3 * kUsed);
            for (int kk = 0; kk < kUsed; ++kk) {
                const uint8_t* base = ex.dev + (size_t)ex.local(in.ids[(size_t)t * kUsed + kk]) * ex.bytes;
                ht[kk] = base + ex.gate_off();
                ht[kUsed + kk] = base + ex.up_off();
                ht[2 * kUsed + kk] = base + ex.down_off();
            }
            CK(cudaMemcpy(tab.p, ht.data(), ht.size() * sizeof(void*), cudaMemcpyHostToDevice));
            const q4::Q8Act ax{aqx.p + (size_t)t * kHidden, adx.p + (size_t)t * kHidden / 32};
            const q4::ExpertShape xs{kHidden, kFf};
            q4::launch_expert_gate_up(tab.p, kUsed, 0, kUsed, dx.p + (size_t)t * kHidden, md.q8 ? &ax : nullptr,
                                      md.order, eg.p, eu.p, xs, nullptr);
            q4::launch_expert_silu_glu(eg.p, eu.p, eh.p, kUsed * kFf, nullptr);
            if (md.q8) {
                q4::launch_q8_act_quantize(eh.p, kUsed * kFf, aqh.p, adh.p, q4::ActQ8Round::X86, nullptr);
                const q4::Q8Act ah{aqh.p, adh.p};
                q4::launch_expert_down(tab.p, kUsed, 0, kUsed, eh.p, &ah, md.order, ryd.p, xs, nullptr);
            } else {
                q4::launch_expert_down(tab.p, kUsed, 0, kUsed, eh.p, nullptr, md.order, ryd.p, xs, nullptr);
            }
            CK(cudaDeviceSynchronize());
            const std::vector<float> a = d2h(eh.p, eh.n), b = d2h(ryd.p, ryd.n);
            std::memcpy(&kh[(size_t)t * kUsed * kFf], a.data(), a.size() * 4);
            std::memcpy(&kyd[(size_t)t * kUsed * kHidden], b.data(), b.size() * 4);
        }
        // The Q8_0 instance: the whole window, max_nc 8, then max_nc 1 reversed.
        for (int pass = 0; pass < 2; ++pass) {
            int ng = 0;
            Dev<m::ExpertGroup>* groups = build_groups(ex, w, pass ? 1 : 8, pass == 1, ng);
            fill_canary(dh.p, dh.n);
            fill_canary(dyd.p, dyd.n);
            m::ExpertActs ax;
            ax.f32 = dx.p; ax.qs = aqx.p; ax.d = adx.p;
            if (!md.q8) ax.qs = nullptr, ax.d = nullptr;
            else ax.f32 = nullptr;
            m::expert_gate_up(k, groups->p, ng, pass ? 1 : 8, ax, T, dh.p, n_slots, {kHidden, kFf}, nullptr);
            m::ExpertActs ah;
            if (md.q8) {
                q4::launch_q8_act_quantize(dh.p, T * kUsed * kFf, aqh.p, adh.p, q4::ActQ8Round::X86, nullptr);
                ah.qs = aqh.p; ah.d = adh.p;
            } else {
                ah.f32 = dh.p;
            }
            m::expert_down(k, groups->p, ng, pass ? 1 : 8, ah, n_slots, dyd.p, {kHidden, kFf}, nullptr);
            CK(cudaDeviceSynchronize());
            delete groups;
            const std::string what = std::string("Q8_0 ") + md.name + (pass ? " (max_nc 1, reversed)" : " (window)");
            const std::vector<float> h = d2h(dh.p, dh.n), yd = d2h(dyd.p, dyd.n);
            same_bits(h, kh, kh.size(), what + " h vs K4 + K5 silu");
            same_bits(yd, kyd, kyd.size(), what + " yd vs K5 down");
            check_slots(h, T * kUsed, n_slots, kFf, what + " h");
            check_slots(yd, T * kUsed, n_slots, kHidden, what + " yd");
        }
        std::printf("  Q8_0 %-20s layer %d %s, %s experts, T=%d: checked against K4/K5\n", md.name, layer,
                    in.recorded ? "recorded inputs" : "synthetic inputs", real ? "real" : "synthetic", T);
    }
    CK(cudaFree(ex.dev));
    return real;
}

// ------------------------------------------------------------------ refusals (E7) ----

void check_refusals() {
    const GGMLType Q2 = q::kGGMLTypeQ2_0, Q8 = GGMLType::Q8_0;
    struct P { GGMLType gu, dn; bool fused; m::ExpertAct act; bool ok; };
    const P ps[] = {
        {GGMLType::IQ2_S, Q2, false, m::ExpertAct::Q8_1, true},
        {GGMLType::IQ2_XXS, Q2, false, m::ExpertAct::Q8_1, true},
        {GGMLType::IQ1_M, Q2, false, m::ExpertAct::Q8_1, true},
        {Q2, Q2, true, m::ExpertAct::Q8_1, true},
        {Q8, Q8, false, m::ExpertAct::F32, true},
        {Q8, Q8, false, m::ExpertAct::Q8Avx2, true},
        {Q8, Q8, false, m::ExpertAct::Q8Generic, true},
        {GGMLType::IQ2_S, Q8, false, m::ExpertAct::Q8_1, false},
        {GGMLType::IQ2_S, Q2, true, m::ExpertAct::Q8_1, false},
        {GGMLType::IQ2_S, Q2, false, m::ExpertAct::F32, false},
        {Q2, Q2, false, m::ExpertAct::Q8_1, false},
        {Q8, Q8, true, m::ExpertAct::F32, false},
        {Q8, Q8, false, m::ExpertAct::Q8_1, false},
        {GGMLType::IQ4_NL, Q2, false, m::ExpertAct::Q8_1, false},
        {GGMLType::IQ2_XS, Q2, false, m::ExpertAct::Q8_1, false},
    };
    for (const P& p : ps)
        if (m::expert_kernels(p.gu, p.dn, p.fused, p.act).ok() != p.ok)
            fail("expert_kernels(" + std::to_string((int)p.gu) + ", " + std::to_string((int)p.dn) + ", fused " +
                 std::to_string(p.fused) + ", act " + std::to_string((int)p.act) + ") ok != " + std::to_string(p.ok));
    // Launch-time refusals (nothing is launched, so the pointers are never read).
    const m::ExpertKernels k = m::expert_kernels(GGMLType::IQ2_S, Q2, false, m::ExpertAct::Q8_1);
    const m::ExpertKernels k8 = m::expert_kernels(Q8, Q8, false, m::ExpertAct::F32);
    const m::ExpertKernels bad = m::expert_kernels(GGMLType::IQ4_NL, Q2, false, m::ExpertAct::Q8_1);
    Dev<uint8_t> s(4096);
    m::ExpertActs a;
    a.q8_1 = s.p;
    m::ExpertActs a8;
    a8.f32 = (float*)s.p;
    const auto* gp = (const m::ExpertGroup*)s.p;
    int refused = 0, n = 0;
    const auto expect = [&](auto&& call) { ++n; try { call(); } catch (const std::invalid_argument&) { ++refused; } };
    expect([&] { m::expert_gate_up(k, gp, 1, 0, a, 1, (float*)s.p, 1, {kHidden, kFf}, nullptr); });
    expect([&] { m::expert_gate_up(k, gp, 1, 9, a, 1, (float*)s.p, 1, {kHidden, kFf}, nullptr); });
    expect([&] { m::expert_gate_up(k, gp, -1, 1, a, 1, (float*)s.p, 1, {kHidden, kFf}, nullptr); });
    expect([&] { m::expert_gate_up(k, gp, 1, 1, a, 1, (float*)s.p, 1, {kHidden + 32, kFf}, nullptr); });
    expect([&] { m::expert_down(k, gp, 1, 1, a, 1, (float*)s.p, {kHidden, kFf + 32}, nullptr); });
    expect([&] { m::expert_gate_up(bad, gp, 1, 1, a, 1, (float*)s.p, 1, {kHidden, kFf}, nullptr); });
    expect([&] { m::expert_gate_up(k, gp, 1, 1, a8, 1, (float*)s.p, 1, {kHidden, kFf}, nullptr); });   // wrong form
    expect([&] { m::expert_down(k8, gp, 1, 1, a, 1, (float*)s.p, {kHidden, kFf}, nullptr); });          // wrong form
    expect([&] { m::expert_down(k8, gp, 1, 1, a8, 1, (float*)s.p, {kHidden, kFf + 16}, nullptr); });
    if (refused != n) fail("bad launches accepted: " + std::to_string(n - refused) + " of " + std::to_string(n));
    CK(cudaDeviceSynchronize());
}

// ------------------------------------------------------------------ bench (E10) ----

struct BenchCase {
    std::string name;
    Experts ex;
    m::ExpertKernels k;
};

struct BenchOut {
    double us = 0, gbps = 0;
};

// Times `fn(step)` (one expert step on the stream): >= 1 s warm-up over every copy, median of 3 x iters.
template<class F>
double time_us(F&& fn, int steps, int iters) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0;; ++i) {
        fn(i % steps);
        if (i >= steps && i % 64 == 63) {
            CK(cudaDeviceSynchronize());
            if (std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(1000)) break;
        }
    }
    CK(cudaDeviceSynchronize());
    float runs[3];
    for (float& ms : runs) {
        CK(cudaEventRecord(e0, nullptr));
        for (int i = 0; i < iters; ++i) fn(i % steps);
        CK(cudaEventRecord(e1, nullptr));
        CK(cudaEventSynchronize(e1));
        CK(cudaGetLastError());
        CK(cudaEventElapsedTime(&ms, e0, e1));
    }
    std::sort(runs, runs + 3);
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return 1000.0 * runs[1] / iters;
}

__global__ void k_empty() {}

void bench(std::vector<BenchCase>& cases, const std::vector<int32_t>& real_ids, const std::string& json) {
    const double gate = 0.6 * 640.0;
    FILE* jf = json.empty() ? nullptr : std::fopen(json.c_str(), "w");
    if (jf) std::fprintf(jf, "{\n  \"shape\": \"10 routed experts per token; gate/up [2560 -> 640], down [640 -> 2560]\",\n"
                             "  \"gate_gbps\": %.1f,\n  \"rows\": [\n", gate);
    bool first_row = true;
    // Launch floor: an empty kernel.
    const double empty_us = time_us([&](int) { k_empty<<<1, 32>>>(); }, 1, 2000);
    std::printf("  bench launch floor (empty kernel)  %.2f us\n", empty_us);
    for (BenchCase& bc : cases) {
        Experts& ex = bc.ex;
        const int base_n = (int)ex.host.size();
        // Rotation pool: copies of the case's real experts, > 512 MB.
        const int n_pool = std::max<int>(base_n, (int)((600ull << 20) / ex.bytes) + 1);
        uint8_t* pool = nullptr;
        CK(cudaMalloc((void**)&pool, (size_t)n_pool * ex.bytes));
        for (int i = 0; i < n_pool; ++i)
            CK(cudaMemcpy(pool + (size_t)i * ex.bytes, ex.host[i % base_n].data(), ex.bytes, cudaMemcpyHostToDevice));
        struct Shape { const char* name; int T; int mode; };   // mode 0: distinct experts, 1: all shared, 2: recorded routing
        const Shape shapes[] = {{"decode T=1", 1, 0}, {"window T=2 distinct", 2, 0}, {"window T=4 distinct", 4, 0},
                                {"window T=4 shared", 4, 1}, {"window T=4 recorded", 4, 2}};
        const bool is_q8 = bc.k.act != m::ExpertAct::Q8_1;
        const int nbx = kHidden / 32, nbh = kFf / 32;
        Dev<float> dx((size_t)4 * kHidden), dh((size_t)40 * kFf), dyd((size_t)40 * kHidden), dout((size_t)4 * kHidden);
        Dev<float> dw(40);
        Dev<uint8_t> dxq((size_t)4 * nbx * 36), dhq((size_t)40 * nbh * 36);
        Dev<int8_t> aq((size_t)40 * kFf);
        Dev<float> ad((size_t)40 * kFf / 32);
        CK(cudaMemset(dx.p, 0, dx.n * 4));
        CK(cudaMemset(dh.p, 0, dh.n * 4));
        CK(cudaMemset(dw.p, 0, dw.n * 4));
        q::quantize_q8_1(dx.p, dxq.p, kHidden, 4, nullptr);
        q::quantize_q8_1(dh.p, dhq.p, kFf, 40, nullptr);
        q4::launch_q8_act_quantize(dh.p, 40 * kFf, aq.p, ad.p, q4::ActQ8Round::X86, nullptr);
        for (const Shape& sh : shapes) {
            if (sh.mode == 2 && real_ids.size() < (size_t)4 * kUsed) continue;
            // Per step: the window's groups over fresh pool experts.
            std::vector<int32_t> ids((size_t)sh.T * kUsed);
            for (int t = 0; t < sh.T; ++t)
                for (int kk = 0; kk < kUsed; ++kk)
                    ids[(size_t)t * kUsed + kk] = sh.mode == 0 ? t * kUsed + kk : sh.mode == 1 ? kk : real_ids[(size_t)t * kUsed + kk];
            const Window w = make_window(ids, sh.T);
            const int per_step = (int)w.experts.size();
            int max_nc = 1;
            for (const auto& tv : w.tok) max_nc = std::max<int>(max_nc, (int)tv.size());
            const int steps = std::max(1, n_pool / per_step);
            std::vector<m::ExpertGroup> all;
            for (int s = 0; s < steps; ++s)
                for (size_t gi = 0; gi < w.experts.size(); ++gi) {
                    const uint8_t* b = pool + (size_t)((s * per_step + (int)gi) % n_pool) * ex.bytes;
                    m::ExpertGroup g;
                    g.gate = b; g.up = ex.fused ? b : b + ex.up_off(); g.down = b + ex.down_off();
                    g.nc = (int)w.tok[gi].size();
                    for (int j = 0; j < g.nc; ++j) { g.tok[j] = w.tok[gi][j]; g.slot[j] = w.slot[gi][j]; }
                    all.push_back(g);
                }
            Dev<m::ExpertGroup> dg(all.size());
            CK(cudaMemcpy(dg.p, all.data(), all.size() * sizeof(m::ExpertGroup), cudaMemcpyHostToDevice));
            const int n_slots = sh.T * kUsed;
            m::ExpertActs ax, ah;
            if (is_q8) { ax.f32 = dx.p; ah.f32 = dh.p; if (bc.k.act != m::ExpertAct::F32) { ax.f32 = ah.f32 = nullptr; ax.qs = aq.p; ax.d = ad.p; ah.qs = aq.p; ah.d = ad.p; } }
            else { ax.q8_1 = dxq.p; ah.q8_1 = dhq.p; }
            const auto gu = [&](int s) {
                m::expert_gate_up(bc.k, dg.p + (size_t)s * per_step, per_step, max_nc, ax, sh.T, dh.p, n_slots, {kHidden, kFf}, nullptr);
            };
            const auto dn = [&](int s) {
                m::expert_down(bc.k, dg.p + (size_t)s * per_step, per_step, max_nc, ah, n_slots, dyd.p, {kHidden, kFf}, nullptr);
            };
            const auto chain = [&](int s) {
                if (is_q8) { if (bc.k.act != m::ExpertAct::F32) q4::launch_q8_act_quantize(dx.p, sh.T * kHidden, aq.p, ad.p, q4::ActQ8Round::X86, nullptr); }
                else q::quantize_q8_1(dx.p, dxq.p, kHidden, sh.T, nullptr);
                gu(s);
                if (is_q8) { if (bc.k.act != m::ExpertAct::F32) q4::launch_q8_act_quantize(dh.p, n_slots * kFf, aq.p, ad.p, q4::ActQ8Round::X86, nullptr); }
                else q::quantize_q8_1(dh.p, dhq.p, kFf, n_slots, nullptr);
                dn(s);
                for (int t = 0; t < sh.T; ++t)
                    q4::launch_expert_weighted_sum(dw.p + t * kUsed, dyd.p + (size_t)t * kUsed * kHidden, kUsed, kHidden,
                                                   dout.p + (size_t)t * kHidden, nullptr);
            };
            const double gu_bytes = (double)per_step * 2 * kFf * ex.gu_row, dn_bytes = (double)per_step * kHidden * ex.dn_row;
            const int iters = 400;
            const double us_gu = time_us(gu, steps, iters), us_dn = time_us(dn, steps, iters);
            const double us_both = time_us([&](int s) { gu(s); dn(s); }, steps, iters);
            const double us_chain = time_us(chain, steps, iters);
            const double us_hot = time_us([&](int) { gu(0); dn(0); }, 1, iters);   // one step's experts: cache-resident
            const double gb = gu_bytes + dn_bytes;
            const double gbps_both = gb / (us_both * 1e3), gbps_chain = gb / (us_chain * 1e3);
            const bool gated = sh.mode == 0 && sh.T == 1 && !is_q8;
            std::printf("  bench %-22s %-20s experts %2d max_nc %d | gate_up %6.2f us %6.1f GB/s | down %6.2f us %6.1f GB/s |"
                        " both %6.2f us %6.1f GB/s | chain %6.2f us %6.1f GB/s | hot %6.2f us%s\n",
                        bc.name.c_str(), sh.name, per_step, max_nc, us_gu, gu_bytes / (us_gu * 1e3), us_dn, dn_bytes / (us_dn * 1e3),
                        us_both, gbps_both, us_chain, gbps_chain, us_hot,
                        gated ? (gbps_both >= gate ? "  gate ok" : "  BELOW 60 %") : "");
            if (gated && gbps_both < gate)
                fail("bench " + bc.name + " decode: " + std::to_string(gbps_both) + " GB/s below the 384 GB/s gate");
            if (jf) {
                std::fprintf(jf, "%s    {\"pair\": \"%s\", \"shape\": \"%s\", \"experts\": %d, \"max_nc\": %d, \"bytes\": %.0f,"
                                 " \"gate_up_us\": %.3f, \"down_us\": %.3f, \"both_us\": %.3f, \"both_gbps\": %.1f,"
                                 " \"chain_us\": %.3f, \"chain_gbps\": %.1f, \"hot_us\": %.3f, \"gated\": %s}",
                             first_row ? "" : ",\n", bc.name.c_str(), sh.name, per_step, max_nc, gb, us_gu, us_dn, us_both,
                             gbps_both, us_chain, gbps_chain, us_hot, gated ? "true" : "false");
                first_row = false;
            }
        }
        CK(cudaFree(pool));
    }
    if (jf) { std::fprintf(jf, "\n  ],\n  \"empty_kernel_us\": %.3f\n}\n", empty_us); std::fclose(jf); }
}

} // namespace

int main(int argc, char** argv) {
    std::string json;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--json" && i + 1 < argc) json = argv[++i];
        else { std::fprintf(stderr, "usage: %s [--bench] [--json <path>]\n", argv[0]); return 2; }
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    check_refusals();

    Gguf giq, gq8, gmtp;
    std::string iq_path;
    const bool have_iq = open_iq2xs_model(iq_path, giq);
    const std::string q8_path = env_or("Q4X_TEST_Q8_MODEL", "/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/"
                                                             "unsloth-Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf");
    const bool have_q8 = ::access(q8_path.c_str(), R_OK) == 0 && load_gguf(q8_path, gq8);
    const std::string mtp_path = env_or("Q4X_TEST_MTP_HEAD", "/home/prodrifterdk/.hermes/workspaces/strata-data/mtp/mtp-q2_0.gguf");
    const bool have_mtp = ::access(mtp_path.c_str(), R_OK) == 0 && load_gguf(mtp_path, gmtp);

    int real_cases = 0;
    if (case_q8_0(have_q8 ? &gq8 : nullptr, 0)) ++real_cases;

    nt::CpuPool pool(m::cpu_expert_pool_options(4, false));
    Stats st;
    // Layers of the IQ2_XS file: 0 IQ2_S, 1 IQ2_XXS, 8 IQ1_M (gate/up), Q2_0 down everywhere.
    const struct { const char* name; int layer; } iq[] = {{"IQ2_S x Q2_0", 0}, {"IQ2_XXS x Q2_0", 1}, {"IQ1_M x Q2_0", 8}};
    for (const auto& c : iq) {
        const std::string l = "blk." + std::to_string(c.layer) + ".";
        if (case_q8_1(c.name, have_iq ? &giq : nullptr, l + "ffn_gate_exps.weight", l + "ffn_up_exps.weight",
                      l + "ffn_down_exps.weight", false, c.layer, pool, st))
            ++real_cases;
    }
    if (case_q8_1("MTP fused Q2_0 x Q2_0", have_mtp ? &gmtp : nullptr, "mtp.layers.0.mlp.experts.gate_up_proj", "",
                  "mtp.layers.0.mlp.experts.down_proj", true, 47, pool, st))
        ++real_cases;
    std::printf("  q8_1 pairs vs CPU lane: worst rel-L2 %.3e, worst cos %.7f (tolerance 5e-2 / 0.999)\n", st.worst_l2, st.worst_cos);

    if (do_bench) {
        std::vector<BenchCase> cases;
        const Inputs rec = load_inputs(0, 4, 1);
        std::vector<int32_t> real_ids = rec.recorded ? rec.ids : std::vector<int32_t>{};
        // The bench reads 16 real experts per pair and replicates them; recorded routing ids are remapped
        // onto those 16 (only the overlap pattern matters).
        if (!real_ids.empty()) {
            std::map<int, int> remap;
            for (int32_t& e : real_ids) { auto it = remap.emplace(e, (int)remap.size()).first; e = it->second; }
        }
        std::vector<int> sixteen(16);
        for (int i = 0; i < 16; ++i) sixteen[i] = i * 31;
        const auto add = [&](const std::string& name, const Gguf* g, const std::string& gate, const std::string& up,
                             const std::string& down, bool fused, m::ExpertAct act) {
            BenchCase bc;
            bc.name = name;
            if (!g || !read_experts(*g, gate, up, down, fused, sixteen, bc.ex)) { std::printf("SKIP: bench %s\n", name.c_str()); return; }
            bc.k = m::expert_kernels(bc.ex.gu, bc.ex.dn, fused, act);
            if (!bc.k.ok()) { fail("bench " + name + ": unsupported"); return; }
            cases.push_back(std::move(bc));
        };
        for (const auto& c : iq) {
            const std::string l = "blk." + std::to_string(c.layer) + ".";
            add(c.name, have_iq ? &giq : nullptr, l + "ffn_gate_exps.weight", l + "ffn_up_exps.weight", l + "ffn_down_exps.weight",
                false, m::ExpertAct::Q8_1);
        }
        add("MTP fused Q2_0", have_mtp ? &gmtp : nullptr, "mtp.layers.0.mlp.experts.gate_up_proj", "",
            "mtp.layers.0.mlp.experts.down_proj", true, m::ExpertAct::Q8_1);
        add("Q8_0 f32", have_q8 ? &gq8 : nullptr, "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight", false, m::ExpertAct::F32);
        add("Q8_0 act_q8 avx2", have_q8 ? &gq8 : nullptr, "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight", false, m::ExpertAct::Q8Avx2);
        bench(cases, real_ids, json);
        // E10: the decode step of every i-quant pair must reach the gate.
        if (!json.empty()) std::printf("  bench json: %s\n", json.c_str());
    }

    if (g_fail) {
        std::printf("FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    if (real_cases == 0) {
        std::printf("SKIP: no real expert weights readable (only synthetic Q8_0 checks ran)\n");
        return 77;
    }
    std::printf("PASS: test_moe_kernels (%d real-weight cases)\n", real_cases);
    return 0;
}

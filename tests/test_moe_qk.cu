// GPU expert kernels of the q4ks type pairs: (Q4_K, Q5_K) and (IQ4_XS, Q5_K), act Q8_1 (the repacked
// Qwen4-35B-A3B UD-Q4_K_S file: hidden 2048, ff 512, Q5_K down in every block).
//
// Failure modes this test must catch:
//   Q1  the pair is not wired: expert_kernels(Q4_K | IQ4_XS, Q5_K) returns !ok, or a pair it must refuse
//       is accepted
//   Q2  the row sizes do not follow the file's blocks: expert_gate_up_row_bytes / expert_down_row_bytes
//       must be (cols / qk) * block bytes (Q5_K: 176 B per 256 values)
//   Q3  the Q5_K down reads the wrong bytes: a wrong row stride, weight block index, qh bit (the fifth
//       bit of a 5-bit weight), or scale/min index. Checked against a host f64 scalar dequant + dot, and
//       bitwise against the S3a/S3b GEMV (quant::gemv_fn) of the same row and q8_1 activation
//   Q4  the gate/up stage of either pair is wrong: format traits, gate/up order, silu. Bitwise against
//       gemv + launch_expert_silu_glu, and rel-L2 against a host f64 dot
//   Q5  a window's bits depend on grouping, or it writes outside its slots: the max_nc 1 reversed window
//       must give the max_nc 2 bits, and one spare slot of canaries must stay intact
//   Q6  the f32-h down of the prefill path (expert_down_f32h, h quantized to q8_1 in LDS) differs from
//       quantize_q8_1 + expert_down: bitwise
//
// The host reference dequantizes the blocks with ggml's layouts (ggml-common.h) in double, so it shares no
// code with the GPU vec_dot traits; the tolerance is the f32 accumulation noise of a 512-term dot
// (rel-L2 1e-5). Exit 77 when no GPU is present.

#include "quant_gpu_common.h"
#include "moe/expert_kernels.h"
#include "model/qwen4exp/q4x_moe.h"

namespace q = nt::quant;
namespace m = nt::moe;
namespace q4 = nt::q4x;
using nt::GGMLType;
using namespace qgt;   // CK, fail, Dev, Rng, f2bits, h2f, rd16, f2h_bits

namespace {

constexpr int kH = 2048, kFf = 512;          // the model's geometry (must be multiples of 256)
constexpr int kT = 2, kUsed = 4, kExperts = 4;
constexpr uint32_t kCanary = 0x7fc0dead;
constexpr int kGuard = 2;                    // canary slots past n_slots

// ---------------------------------------------------------------- host dequant (f64) ----

// kvalues_iq4nl (ggml-common.h).
const int kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// get_scale_min_k4: 6-bit scale and min of sub-block j of the Q4_K / Q5_K scale packing.
void scale_min_k4(int j, const uint8_t* s, int* sc, int* mn) {
    if (j < 4) {
        *sc = s[j] & 63;
        *mn = s[j + 4] & 63;
    } else {
        *sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        *mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// 256 values of one Q4_K block: d * sc * q - dmin * mn.
void deq_q4k(const uint8_t* b, double* y) {
    const double d = h2f(rd16(b)), dmin = h2f(rd16(b + 2));
    const uint8_t* s = b + 4;             // scales[12]
    const uint8_t* qs = b + 16;           // qs[128]
    for (int e = 0; e < 256; ++e) {
        const int g = e / 64, r = e % 64, l = r % 32, is = 2 * g + r / 32;
        int sc, mn;
        scale_min_k4(is, s, &sc, &mn);
        const int v = r < 32 ? (qs[32 * g + l] & 0xF) : (qs[32 * g + l] >> 4);
        y[e] = d * (double)sc * (double)v - dmin * (double)mn;
    }
}

// 256 values of one Q5_K block: the Q4_K layout plus qh's fifth bit per weight.
void deq_q5k(const uint8_t* b, double* y) {
    const double d = h2f(rd16(b)), dmin = h2f(rd16(b + 2));
    const uint8_t* s = b + 4;             // scales[12]
    const uint8_t* qh = b + 16;           // qh[32]
    const uint8_t* qs = b + 48;           // qs[128]
    for (int e = 0; e < 256; ++e) {
        const int g = e / 64, r = e % 64, l = r % 32, is = 2 * g + r / 32;
        int sc, mn;
        scale_min_k4(is, s, &sc, &mn);
        const int lo = r < 32 ? (qs[32 * g + l] & 0xF) : (qs[32 * g + l] >> 4);
        const int u = (r < 32 ? 1 : 2) << (2 * g);
        const int v = lo + ((qh[l] & u) ? 16 : 0);
        y[e] = d * (double)sc * (double)v - dmin * (double)mn;
    }
}

// 256 values of one IQ4_XS block: d * (ls - 32) * kvalues_iq4nl[q].
void deq_iq4xs(const uint8_t* b, double* y) {
    const double d = h2f(rd16(b));
    const int h = rd16(b + 2);            // scales_h
    const uint8_t* sl = b + 4;            // scales_l[4]
    const uint8_t* qs = b + 8;            // qs[128]
    for (int e = 0; e < 256; ++e) {
        const int ib = e / 32, jj = e % 32;
        const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((h >> (2 * ib)) & 3) << 4);
        const int v = jj < 16 ? (qs[16 * ib + jj] & 0xF) : (qs[16 * ib + jj - 16] >> 4);
        y[e] = d * (double)(ls - 32) * (double)kIQ4NL[v];
    }
}

struct FmtK {
    GGMLType type;
    const char* name;
    int qk, bs;
    void (*deq)(const uint8_t*, double*);
};

const FmtK kFmts[] = {
    {GGMLType::Q4_K, "Q4_K", 256, 144, deq_q4k},
    {GGMLType::IQ4_XS, "IQ4_XS", 256, 136, deq_iq4xs},
    {GGMLType::Q5_K, "Q5_K", 256, 176, deq_q5k},
};

const FmtK& fmt_of(GGMLType t) {
    for (const FmtK& f : kFmts)
        if (f.type == t) return f;
    std::fprintf(stderr, "no format for type %d\n", (int)t);
    std::exit(2);
}

size_t row_bytes(GGMLType t, int cols) {
    const FmtK& f = fmt_of(t);
    return (size_t)(cols / f.qk) * (size_t)f.bs;
}

// Valid blocks from random bytes: finite small fp16 scales (d, dmin), every other byte random, so a wrong
// byte anywhere in a block changes the dot.
void gen_matrix(GGMLType t, int rows, int cols, uint64_t seed, std::vector<uint8_t>& out) {
    const FmtK& f = fmt_of(t);
    const size_t rb = row_bytes(t, cols);
    out.assign(rb * (size_t)rows, 0);
    Rng rng(seed);
    for (size_t i = 0; i < out.size(); ++i) out[i] = (uint8_t)(rng.next() & 0xff);
    for (size_t off = 0; off + (size_t)f.bs <= out.size(); off += (size_t)f.bs) {
        uint8_t* b = out.data() + off;
        const uint16_t d = f2h_bits(0.005f * (float)(1 + rng.next() % 8));
        std::memcpy(b, &d, 2);
        if (t != GGMLType::IQ4_XS) {
            const uint16_t dmin = f2h_bits(0.005f * (float)(1 + rng.next() % 8));
            std::memcpy(b + 2, &dmin, 2);
        }
    }
}

// ---------------------------------------------------------------- helpers ----

std::vector<float> d2h(const float* p, size_t n) {
    std::vector<float> v(n);
    CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
    return v;
}

std::vector<uint8_t> d2h(const uint8_t* p, size_t n) {
    std::vector<uint8_t> v(n);
    CK(cudaMemcpy(v.data(), p, n, cudaMemcpyDeviceToHost));
    return v;
}

void fill_canary(float* p, size_t n) {
    std::vector<uint32_t> c(n, kCanary);
    CK(cudaMemcpy(p, c.data(), n * 4, cudaMemcpyHostToDevice));
}

// Slots [0, used) written, [used, total) untouched.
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
    while (i < n && f2bits(a[i]) == f2bits(b[i])) ++i;
    char buf[160];
    std::snprintf(buf, sizeof buf, ": differs bitwise at %zu (%.9g vs %.9g)", i,
                  i < n ? (double)a[i] : 0.0, i < n ? (double)b[i] : 0.0);
    fail(what + buf);
    return false;
}

// rel-L2 of a against the f64 reference r.
double rel_l2(const std::vector<float>& a, const std::vector<double>& r, const std::string& what) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double e = (double)a[i] - r[i];
        num += e * e;
        den += r[i] * r[i];
    }
    const double l2 = std::sqrt(num / std::max(den, 1e-300));
    if (!(l2 <= 1e-5)) {
        char buf[160];
        std::snprintf(buf, sizeof buf, ": rel-L2 %.3e over the f64 reference (tolerance 1e-5)", l2);
        fail(what + buf);
    }
    return l2;
}

// Dequantized weights of one matrix (rows x cols) from its row-major blob.
std::vector<double> dequant_matrix(const uint8_t* blob, int rows, int cols, GGMLType t) {
    const FmtK& f = fmt_of(t);
    const size_t rb = row_bytes(t, cols);
    std::vector<double> w((size_t)rows * cols);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < cols / f.qk; ++b) f.deq(blob + (size_t)r * rb + (size_t)b * f.bs, &w[(size_t)r * cols + (size_t)b * f.qk]);
    return w;
}

double dot(const double* w, const double* a, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += w[i] * a[i];
    return s;
}

// One expert's three matrices on host and device: gate | up | down.
struct Experts {
    GGMLType gu = GGMLType::F32, dn = GGMLType::F32;
    size_t gu_row = 0, dn_row = 0, bytes = 0;
    std::vector<std::vector<uint8_t>> host;   // per expert
    uint8_t* dev = nullptr;
    size_t up_off() const { return (size_t)kFf * gu_row; }
    size_t down_off() const { return (size_t)2 * kFf * gu_row; }
};

void make_experts(GGMLType gu, GGMLType dn, Experts& ex) {
    ex.gu = gu;
    ex.dn = dn;
    ex.gu_row = row_bytes(gu, kH);
    ex.dn_row = row_bytes(dn, kFf);
    ex.bytes = 2 * (size_t)kFf * ex.gu_row + (size_t)kH * ex.dn_row;
    for (int e = 0; e < kExperts; ++e) {
        std::vector<uint8_t> gate, up, down;
        gen_matrix(gu, kFf, kH, 0x1000ull + 3 * (uint64_t)e, gate);
        gen_matrix(gu, kFf, kH, 0x2000ull + 3 * (uint64_t)e, up);
        gen_matrix(dn, kH, kFf, 0x3000ull + 3 * (uint64_t)e, down);
        std::vector<uint8_t> blob(gate);
        blob.insert(blob.end(), up.begin(), up.end());
        blob.insert(blob.end(), down.begin(), down.end());
        ex.host.push_back(std::move(blob));
    }
    CK(cudaMalloc((void**)&ex.dev, ex.bytes * ex.host.size()));
    for (size_t i = 0; i < ex.host.size(); ++i)
        CK(cudaMemcpy(ex.dev + i * ex.bytes, ex.host[i].data(), ex.bytes, cudaMemcpyHostToDevice));
}

// Routing: token t routes to experts (t + k) % kExperts, slots t * kUsed + k.
struct Group {
    int e;
    std::vector<int> tok, slot;
};

std::vector<Group> make_window() {
    std::vector<Group> gs;
    for (int t = 0; t < kT; ++t)
        for (int k = 0; k < kUsed; ++k) {
            const int e = (t + k) % kExperts;
            size_t gi = 0;
            while (gi < gs.size() && gs[gi].e != e) ++gi;
            if (gi == gs.size()) gs.push_back({e, {}, {}});
            gs[gi].tok.push_back(t);
            gs[gi].slot.push_back(t * kUsed + k);
        }
    return gs;
}

// Groups of at most max_nc pairs, optionally reversed.
Dev<m::ExpertGroup>* build_groups(const Experts& ex, const std::vector<Group>& w, int max_nc, bool reverse,
                                  int& n_groups) {
    std::vector<m::ExpertGroup> gs;
    for (const Group& g0 : w) {
        const uint8_t* base = ex.dev + (size_t)g0.e * ex.bytes;
        for (size_t p0 = 0; p0 < g0.tok.size(); p0 += max_nc) {
            m::ExpertGroup g;
            g.gate = base;
            g.up = base + ex.up_off();
            g.down = base + ex.down_off();
            g.nc = (int)std::min<size_t>(max_nc, g0.tok.size() - p0);
            for (int j = 0; j < g.nc; ++j) { g.tok[j] = g0.tok[p0 + j]; g.slot[j] = g0.slot[p0 + j]; }
            gs.push_back(g);
        }
    }
    if (reverse) std::reverse(gs.begin(), gs.end());
    n_groups = (int)gs.size();
    auto* d = new Dev<m::ExpertGroup>(gs.size());
    CK(cudaMemcpy(d->p, gs.data(), gs.size() * sizeof(m::ExpertGroup), cudaMemcpyHostToDevice));
    return d;
}

// ---------------------------------------------------------------- one pair ----

struct Run {
    std::vector<float> h, yd, yd_f32h;
};

bool case_pair(GGMLType gu, GGMLType dn) {
    const std::string name = std::string(fmt_of(gu).name) + " x " + fmt_of(dn).name;
    const m::ExpertKernels k = m::expert_kernels(gu, dn, false, m::ExpertAct::Q8_1);
    if (!k.ok()) { fail(name + ": pair not supported"); return false; }
    const m::ExpertDims dims{kH, kFf};
    // Q2: the row sizes of the file's blocks.
    if (m::expert_gate_up_row_bytes(k, dims) != row_bytes(gu, kH)) {
        fail(name + ": gate/up row bytes " + std::to_string(m::expert_gate_up_row_bytes(k, dims)) + " != " +
             std::to_string(row_bytes(gu, kH)));
    }
    if (m::expert_down_row_bytes(k, dims) != row_bytes(dn, kFf)) {
        fail(name + ": down row bytes " + std::to_string(m::expert_down_row_bytes(k, dims)) + " != " +
             std::to_string(row_bytes(dn, kFf)));
    }

    Experts ex;
    make_experts(gu, dn, ex);
    const std::vector<Group> w = make_window();
    const int n_slots = kT * kUsed + 1, nbx = kH / 32, nbh = kFf / 32;

    // Inputs and their q8_1 form (the bytes the kernels read).
    Rng rng(0x9e3779b9ull ^ (uint64_t)(int)gu);
    std::vector<float> x((size_t)kT * kH);
    for (float& v : x) v = 2.0f * rng.uni() - 1.0f;
    Dev<float> dx((size_t)kT * kH);
    Dev<uint8_t> dxq((size_t)kT * nbx * 36), dhq((size_t)n_slots * nbh * 36);
    Dev<float> dh((size_t)(n_slots + kGuard) * kFf), dyd((size_t)(n_slots + kGuard) * kH);
    Dev<float> dyd2((size_t)(n_slots + kGuard) * kH), dyd3((size_t)(n_slots + kGuard) * kH);
    CK(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    q::quantize_q8_1(dx.p, dxq.p, kH, kT, nullptr);
    CK(cudaDeviceSynchronize());
    const std::vector<uint8_t> xq = d2h(dxq.p, (size_t)kT * nbx * 36);

    // The window: gate_up -> q8_1 h -> down, max_nc 2.
    const auto run_window = [&](int max_nc, bool reverse, bool f32h, float* yd) {
        int ng = 0;
        Dev<m::ExpertGroup>* groups = build_groups(ex, w, max_nc, reverse, ng);
        fill_canary(dh.p, dh.n);
        fill_canary(yd, (size_t)(n_slots + kGuard) * kH);
        m::ExpertActs ax;
        ax.q8_1 = dxq.p;
        m::expert_gate_up(k, groups->p, ng, max_nc, ax, kT, dh.p, n_slots, dims, nullptr);
        if (f32h) {
            m::expert_down_f32h(k, groups->p, ng, max_nc, dh.p, n_slots, yd, dims, nullptr);
        } else {
            q::quantize_q8_1(dh.p, dhq.p, kFf, kT * kUsed, nullptr);
            m::ExpertActs ah;
            ah.q8_1 = dhq.p;
            m::expert_down(k, groups->p, ng, max_nc, ah, n_slots, yd, dims, nullptr);
        }
        CK(cudaDeviceSynchronize());
        delete groups;
    };
    run_window(2, false, false, dyd.p);
    const std::vector<float> h = d2h(dh.p, dh.n), yd = d2h(dyd.p, (size_t)(n_slots + kGuard) * kH);
    const std::vector<uint8_t> hq = d2h(dhq.p, (size_t)n_slots * nbh * 36);

    // Q3/Q4: bitwise against the S3a/S3b GEMV of the same row and activation, then K5's silu.
    const q::GemvFn gemv_gu = q::gemv_fn(gu), gemv_dn = q::gemv_fn(dn);
    if (!gemv_gu || !gemv_dn) { fail(name + ": no GEMV for the pair"); return false; }
    Dev<float> rg((size_t)2 * kFf), rh((size_t)n_slots * kFf), ryd((size_t)n_slots * kH);
    Dev<uint8_t> rhq((size_t)n_slots * nbh * 36);
    fill_canary(rh.p, rh.n);
    fill_canary(ryd.p, ryd.n);
    for (const Group& g0 : w) {
        const uint8_t* base = ex.dev + (size_t)g0.e * ex.bytes;
        for (size_t j = 0; j < g0.tok.size(); ++j) {
            const int t = g0.tok[j], s = g0.slot[j];
            const uint8_t* xt = dxq.p + (size_t)t * nbx * 36;
            gemv_gu(base, xt, rg.p, kFf, kH, 1, nullptr);
            gemv_gu(base + ex.up_off(), xt, rg.p + kFf, kFf, kH, 1, nullptr);
            q4::launch_expert_silu_glu(rg.p, rg.p + kFf, rh.p + (size_t)s * kFf, kFf, nullptr);
            q::quantize_q8_1(rh.p + (size_t)s * kFf, rhq.p + (size_t)s * nbh * 36, kFf, 1, nullptr);
            gemv_dn(base + ex.down_off(), rhq.p + (size_t)s * nbh * 36, ryd.p + (size_t)s * kH, kH, kFf, 1, nullptr);
        }
    }
    CK(cudaDeviceSynchronize());
    const std::vector<float> ref_h = d2h(rh.p, rh.n), ref_yd = d2h(ryd.p, ryd.n);
    same_bits(h, ref_h, (size_t)kT * kUsed * kFf, name + " h vs gemv + silu");
    same_bits(yd, ref_yd, (size_t)kT * kUsed * kH, name + " yd vs gemv down");
    check_slots(h, kT * kUsed, n_slots + kGuard, kFf, name + " h");
    check_slots(yd, kT * kUsed, n_slots + kGuard, kH, name + " yd");

    // Q3: the down stage against the host f64 scalar dequant + dot over the same q8_1 h bytes.
    {
        std::vector<double> ref((size_t)kT * kUsed * kH, 0.0);
        for (const Group& g0 : w) {
            const std::vector<uint8_t>& blob = ex.host[(size_t)g0.e];
            const std::vector<double> wd = dequant_matrix(blob.data() + ex.down_off(), kH, kFf, dn);
            for (size_t j = 0; j < g0.tok.size(); ++j) {
                const int s = g0.slot[j];
                std::vector<double> a((size_t)kFf);
                for (int b = 0; b < nbh; ++b) {
                    const uint8_t* blk = hq.data() + ((size_t)s * nbh + b) * 36;
                    const double da = h2f(rd16(blk));
                    for (int i = 0; i < 32; ++i) a[(size_t)b * 32 + i] = da * (double)(int8_t)blk[4 + i];
                }
                for (int r = 0; r < kH; ++r) ref[(size_t)s * kH + r] = dot(&wd[(size_t)r * kFf], a.data(), kFf);
            }
        }
        std::vector<float> got((size_t)kT * kUsed * kH);
        for (int s = 0; s < kT * kUsed; ++s)
            std::memcpy(&got[(size_t)s * kH], &yd[(size_t)s * kH], (size_t)kH * 4);
        const double l2 = rel_l2(got, ref, name + " down vs f64 dequant + dot");
        std::printf("  %-16s down vs f64: rel-L2 %.3e\n", name.c_str(), l2);
    }

    // Q4: the gate/up stage against the host f64 dot (silu in f64) of the same q8_1 x bytes.
    {
        std::vector<double> ref((size_t)kT * kUsed * kFf, 0.0);
        std::vector<double> a((size_t)kH);
        for (const Group& g0 : w) {
            const std::vector<uint8_t>& blob = ex.host[(size_t)g0.e];
            const std::vector<double> wg = dequant_matrix(blob.data(), kFf, kH, gu);
            const std::vector<double> wu = dequant_matrix(blob.data() + ex.up_off(), kFf, kH, gu);
            for (size_t j = 0; j < g0.tok.size(); ++j) {
                const int t = g0.tok[j], s = g0.slot[j];
                for (int b = 0; b < nbx; ++b) {
                    const uint8_t* blk = xq.data() + ((size_t)t * nbx + b) * 36;
                    const double da = h2f(rd16(blk));
                    for (int i = 0; i < 32; ++i) a[(size_t)b * 32 + i] = da * (double)(int8_t)blk[4 + i];
                }
                for (int r = 0; r < kFf; ++r) {
                    const double gv = dot(&wg[(size_t)r * kH], a.data(), kH);
                    const double uv = dot(&wu[(size_t)r * kH], a.data(), kH);
                    ref[(size_t)s * kFf + r] = gv / (1.0 + std::exp(-gv)) * uv;
                }
            }
        }
        std::vector<float> got((size_t)kT * kUsed * kFf);
        for (int s = 0; s < kT * kUsed; ++s)
            std::memcpy(&got[(size_t)s * kFf], &h[(size_t)s * kFf], (size_t)kFf * 4);
        const double l2 = rel_l2(got, ref, name + " gate_up vs f64 dot + silu");
        std::printf("  %-16s gate/up vs f64: rel-L2 %.3e\n", name.c_str(), l2);
    }

    // Q5: max_nc 1, groups in reverse order: the same bits.
    run_window(1, true, false, dyd2.p);
    same_bits(d2h(dyd2.p, dyd2.n), yd, (size_t)kT * kUsed * kH, name + " max_nc 1 reversed");

    // Q6: the f32-h down of the prefill path gives the two-launch bits.
    if (!m::expert_down_f32h_supported(k, dims)) {
        fail(name + ": f32-h down not supported at the model shape");
    } else {
        run_window(2, false, true, dyd3.p);
        same_bits(d2h(dyd3.p, dyd3.n), yd, (size_t)kT * kUsed * kH, name + " f32-h down");
        check_slots(d2h(dyd3.p, dyd3.n), kT * kUsed, n_slots + kGuard, kH, name + " f32-h down yd");
    }

    // Q5: an out-of-range slot is skipped by both down paths.
    {
        m::ExpertGroup bad;
        bad.gate = ex.dev;
        bad.up = ex.dev + ex.up_off();
        bad.down = ex.dev + ex.down_off();
        bad.nc = 2;
        bad.tok[0] = 0; bad.slot[0] = 0;
        bad.tok[1] = 1; bad.slot[1] = n_slots;
        Dev<m::ExpertGroup> dg(1);
        CK(cudaMemcpy(dg.p, &bad, sizeof bad, cudaMemcpyHostToDevice));
        fill_canary(dyd.p, dyd.n);
        fill_canary(dyd2.p, dyd2.n);
        m::ExpertActs ah;
        ah.q8_1 = dhq.p;
        m::expert_down(k, dg.p, 1, 2, ah, n_slots, dyd.p, dims, nullptr);
        m::expert_down_f32h(k, dg.p, 1, 2, dh.p, n_slots, dyd2.p, dims, nullptr);
        CK(cudaDeviceSynchronize());
        check_slots(d2h(dyd.p, dyd.n), 1, n_slots + kGuard, kH, name + " bad slot yd");
        check_slots(d2h(dyd2.p, dyd2.n), 1, n_slots + kGuard, kH, name + " bad slot yd (f32-h down)");
    }

    CK(cudaFree(ex.dev));
    std::printf("  %-16s %d experts, T=%d, slots %d: bitwise gemv, f64 tolerance met\n", name.c_str(), kExperts,
                kT, n_slots);
    return true;
}

// Q1: the pairs are wired, and the ones that must stay refused do.
void check_admission() {
    struct P { GGMLType gu, dn; bool ok; };
    const P ps[] = {
        {GGMLType::Q4_K, GGMLType::Q5_K, true},
        {GGMLType::IQ4_XS, GGMLType::Q5_K, true},
        {GGMLType::Q4_K, GGMLType::Q8_0, true},     // srv pairs, still wired
        {GGMLType::Q4_K, GGMLType::Q5_1, true},
        {GGMLType::Q5_K, GGMLType::Q8_0, true},
        {GGMLType::Q5_K, GGMLType::Q5_K, false},
        {GGMLType::IQ4_XS, GGMLType::Q8_0, false},
        {GGMLType::Q4_K, GGMLType::Q4_K, false},
        {GGMLType::IQ4_XS, GGMLType::IQ4_XS, false},
    };
    for (const P& p : ps)
        if (m::expert_kernels(p.gu, p.dn, false, m::ExpertAct::Q8_1).ok() != p.ok)
            fail("expert_kernels(" + std::to_string((int)p.gu) + ", " + std::to_string((int)p.dn) + ") ok != " +
                 std::to_string(p.ok));
    // The pair is also refused with an activation form the kernels do not take.
    if (m::expert_kernels(GGMLType::Q4_K, GGMLType::Q5_K, false, m::ExpertAct::F32).ok())
        fail("(Q4_K, Q5_K) accepted with f32 activations");
    if (m::expert_kernels(GGMLType::IQ4_XS, GGMLType::Q5_K, true, m::ExpertAct::Q8_1).ok())
        fail("(IQ4_XS, Q5_K) accepted as a fused pair");
    // A shape that is not a whole number of Q5_K blocks is refused at launch.
    const m::ExpertKernels k = m::expert_kernels(GGMLType::Q4_K, GGMLType::Q5_K, false, m::ExpertAct::Q8_1);
    Dev<uint8_t> s(4096);
    m::ExpertActs a;
    a.q8_1 = s.p;
    bool refused = false;
    try {
        m::expert_down(k, (const m::ExpertGroup*)s.p, 1, 1, a, 1, (float*)s.p, {kH, kFf + 128}, nullptr);
    } catch (const std::invalid_argument&) { refused = true; }
    if (!refused) fail("down accepted ff = 640 (not a whole number of Q5_K blocks)");
    CK(cudaDeviceSynchronize());
}

} // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    check_admission();
    int cases = 0;
    if (case_pair(GGMLType::Q4_K, GGMLType::Q5_K)) ++cases;
    if (case_pair(GGMLType::IQ4_XS, GGMLType::Q5_K)) ++cases;
    if (g_fail) {
        std::printf("FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: test_moe_qk (%d pairs)\n", cases);
    return 0;
}

// GPU formats A test: Q2_0, IQ4_NL, IQ4_XS, Q6_K (DESIGN-v2b 9, task S3a). Owner: S3a lists the failure
// modes before the checks.
//
// Failure modes this test must catch:
//   G1  a vec_dot unpacks a block wrongly (Q2_0 crumb order or offset, IQ4 nibble half or codebook, IQ4_XS
//       6-bit scale bits, Q6_K ql/qh/scale indexing): the GEMV leaves the f64 reference
//   G2  a weight block is paired with the wrong q8_1 blocks (qk 64 and 256 against 32-element q8_1)
//   G3  the activation quantizer differs from llama.cpp's quantize_q8_1 (rint instead of roundf, x * (1/d)
//       instead of x / d, fp32 instead of fp16 d, wrong sum): bitwise q8_1 check against a CPU transcription
//   G4  multi-column GEMV: wrong column stride in or out, or arithmetic that depends on ncols, so a verify
//       window differs from the single-token result: every column of ncols = 1..8 bitwise equal to ncols = 1
//   G5  row and column tails: rows that are not a multiple of anything, rows with few blocks (cols 64, 160,
//       640) or many (6144): real shapes plus odd synthetic shapes; canary words after y must survive
//   G6  FP16 dequant element order or rounding (Q6_K quadrants, IQ4 halves, Q2_0 crumbs): bitwise against
//       ggml's dequantize_row_<type> in float, rounded once to fp16
//   G7  dispatch maps a type to a wrong kernel, or an unsupported type to a non-null one
//   G8  a reduction race: two identical launches give different bits
//   G9  bad shapes accepted (cols % qk != 0, ncols 0 or 9): std::invalid_argument expected
//   G10 too slow (--bench): 2560 x 10240 (GGUF [2560, 10240], 10240 rows of 2560) below 60 % of 640 GB/s
//   G11 the batched lane iterations (U per type) add a clamped out-of-range block or drop a block: caught by
//       G1 on rows of 1 and 3 blocks, where most lanes of a batch are out of range
//
// Checks: synthetic seeded blocks for every type and shape class, then real tensors of the ISTA IQ2_XS file
// (path from --model or Q4X_TEST_IQ2XS_MODEL; skipped with a SKIP line when unreachable). The f64 reference
// is computed from the integer quants (exact products), so the GEMV error is only its float summation:
// max over rows of |y - ref| / sum|w x| and the relative L2 over the output must both be <= 1e-5.
// --bench measures the GEMV at 2560 x 10240 rotating over > 512 MB of weight copies (no Infinity Cache
// reuse) and gates at 384 GB/s; --json <path> writes the measurements. Exit 77 when no GPU is present.

#include "quant/gpu/gemv.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

using nt::GGMLType;
namespace q = nt::quant;

namespace {

int g_fail = 0;

#define CK(call)                                                                                         \
    do {                                                                                                 \
        cudaError_t e_ = (call);                                                                         \
        if (e_ != cudaSuccess) {                                                                         \
            std::printf("FAIL: %s -> %s (%s:%d)\n", #call, cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(1);                                                                                \
        }                                                                                                \
    } while (0)

void fail(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++g_fail;
}

// ------------------------------------------------------------------ host helpers ----

float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const int e = (h >> 10) & 0x1f;
    const uint32_t m = h & 0x3ff;
    float f;
    if (e == 0) {
        f = std::ldexp((float)m, -24);
        if (s) f = -f;
        return f;
    }
    uint32_t bits;
    if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((uint32_t)(e - 15 + 127) << 23) | (m << 13);
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t f2h_bits(float f) {
    const __half h = __float2half_rn(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

uint32_t f2bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); }
    float uni() { return (float)(next() & 0xffffff) / 16777216.0f; }   // [0, 1)
};

const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ------------------------------------------------------------------ formats ----

struct Fmt {
    GGMLType type;
    const char* name;
    int qk;
    int bs;
};

const Fmt kFmts[] = {
    {q::kGGMLTypeQ2_0,  "Q2_0",   64,  18},
    {GGMLType::IQ4_NL,  "IQ4_NL", 32,  18},
    {GGMLType::IQ4_XS,  "IQ4_XS", 256, 136},
    {GGMLType::Q6_K,    "Q6_K",   256, 210},
};

const Fmt* fmt_of(int type) {
    for (const Fmt& f : kFmts)
        if ((int)f.type == type) return &f;
    return nullptr;
}

// ggml dequantize_row_<type> for one block, in ggml's expression order. T = float is ggml's arithmetic;
// T = double is exact (every product is of an fp16 and small integers).
template<typename T>
void dequant_block(int type, const uint8_t* b, T* y) {
    if (type == (int)q::kGGMLTypeQ2_0) {
        const T d = (T)h2f(rd16(b));
        const uint8_t* qs = b + 2;
        for (int j = 0; j < 64; ++j) {
            const int qv = (qs[j / 4] >> ((j % 4) * 2)) & 3;
            y[j] = (T)(qv - 1) * d;                               // ((int)q - 1) * d
        }
    } else if (type == (int)GGMLType::IQ4_NL) {
        const T d = (T)h2f(rd16(b));
        const uint8_t* qs = b + 2;
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * (T)kIQ4NL[qs[j] & 0xf];
            y[j + 16] = d * (T)kIQ4NL[qs[j] >> 4];
        }
    } else if (type == (int)GGMLType::IQ4_XS) {
        const T d = (T)h2f(rd16(b));
        const uint16_t scales_h = rd16(b + 2);
        const uint8_t* scales_l = b + 4;
        const uint8_t* qs = b + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
            const T dl = d * (T)(ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[32 * ib + j]      = dl * (T)kIQ4NL[qs[16 * ib + j] & 0xf];
                y[32 * ib + j + 16] = dl * (T)kIQ4NL[qs[16 * ib + j] >> 4];
            }
        }
    } else {   // Q6_K
        const uint8_t* ql = b;
        const uint8_t* qh = b + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        const T d = (T)h2f(rd16(b + 208));
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[n + l + 0]  = d * (T)sc[is + 0] * (T)q1;
                y[n + l + 32] = d * (T)sc[is + 2] * (T)q2;
                y[n + l + 64] = d * (T)sc[is + 4] * (T)q3;
                y[n + l + 96] = d * (T)sc[is + 6] * (T)q4;
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// llama.cpp quantize_q8_1 for one 32-float block (36-byte output).
void quantize_q8_1_ref(const float* x, uint8_t* out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float d = amax / 127.0f;
    int sum = 0;
    for (int i = 0; i < 32; ++i) {
        const int8_t qv = amax == 0.0f ? 0 : (int8_t)std::roundf(x[i] / d);
        out[4 + i] = (uint8_t)qv;
        sum += qv;
    }
    const uint16_t dh = f2h_bits(d), sh = f2h_bits(d * (float)sum);
    std::memcpy(out, &dh, 2);
    std::memcpy(out + 2, &sh, 2);
}

// ------------------------------------------------------------------ device buffers ----

template<typename T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { CK(cudaMalloc((void**)&p, std::max<size_t>(count, 1) * sizeof(T))); }
    ~Dev() { (void)cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

// ------------------------------------------------------------------ one matrix ----

struct Result {
    double max_rel = 0, l2_rel = 0;
};

// Checks G1-G6, G8 on one matrix of `rows` x `cols` of type f stored at host `w`.
Result check_matrix(const Fmt& f, const uint8_t* w, int rows, int cols, const std::string& label,
                    uint64_t seed, bool check_dequant) {
    Result res;
    const int nc = q::kGemvMaxCols;
    const int nbx = cols / f.qk;                       // weight blocks per row
    const size_t row_bytes = (size_t)nbx * f.bs;
    const int nby = cols / 32;                         // q8_1 blocks per column

    // Activations: uniform [-1, 1) with an outlier every 97 elements; column 2 starts with a zero block
    // (the amax == 0 path).
    Rng rng(seed);
    std::vector<float> x((size_t)nc * cols);
    for (size_t i = 0; i < x.size(); ++i) {
        float v = 2.0f * rng.uni() - 1.0f;
        if (i % 97 == 0) v *= 8.0f;
        x[i] = v;
    }
    for (int i = 0; i < 32; ++i) x[(size_t)2 * cols + i] = 0.0f;

    // G3: q8_1 bitwise.
    Dev<float> dx(x.size());
    Dev<uint8_t> dxq((size_t)nc * nby * q::kQ8_1BlockBytes);
    CK(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    q::quantize_q8_1(dx.p, dxq.p, cols, nc, nullptr);
    CK(cudaGetLastError());
    std::vector<uint8_t> xq(dxq.n), xq_ref(dxq.n);
    CK(cudaMemcpy(xq.data(), dxq.p, xq.size(), cudaMemcpyDeviceToHost));
    for (size_t b = 0; b < (size_t)nc * nby; ++b) quantize_q8_1_ref(&x[b * 32], &xq_ref[b * 36]);
    if (std::memcmp(xq.data(), xq_ref.data(), xq.size()) != 0) {
        size_t i = 0;
        while (xq[i] == xq_ref[i]) ++i;
        fail(label + ": q8_1 activations differ from quantize_q8_1 at byte " + std::to_string(i));
    }

    // f64 reference from the exact dequant and the q8_1 values.
    std::vector<double> wrow(cols), xd((size_t)nc * cols);
    for (int j = 0; j < nc; ++j)
        for (int b = 0; b < nby; ++b) {
            const uint8_t* blk = &xq_ref[((size_t)j * nby + b) * 36];
            const double d = h2f(rd16(blk));
            for (int i = 0; i < 32; ++i) xd[(size_t)j * cols + b * 32 + i] = d * (double)(int8_t)blk[4 + i];
        }
    std::vector<double> ref((size_t)nc * rows), mag((size_t)nc * rows);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wr = w + (size_t)r * row_bytes;
        for (int b = 0; b < nbx; ++b) dequant_block<double>((int)f.type, wr + (size_t)b * f.bs, &wrow[(size_t)b * f.qk]);
        for (int j = 0; j < nc; ++j) {
            double s = 0, m = 0;
            const double* xc = &xd[(size_t)j * cols];
            for (int c = 0; c < cols; ++c) { s += wrow[c] * xc[c]; m += std::fabs(wrow[c] * xc[c]); }
            ref[(size_t)j * rows + r] = s;
            mag[(size_t)j * rows + r] = m;
        }
    }

    // GEMV runs. y has 64 canary words after the last column.
    const q::GemvFn fn = q::gemv_fn(f.type);
    Dev<uint8_t> dw((size_t)rows * row_bytes);
    CK(cudaMemcpy(dw.p, w, dw.n, cudaMemcpyHostToDevice));
    const size_t ny = (size_t)nc * rows, ncanary = 64;
    Dev<float> dy(ny + ncanary);
    const uint32_t canary = 0x7fc0dead;
    std::vector<uint32_t> fill(ny + ncanary, canary);
    std::vector<float> single(ny), multi(ny + ncanary);

    // ncols = 1, one column at a time.
    for (int j = 0; j < nc; ++j) {
        CK(cudaMemcpy(dy.p, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice));
        fn(dw.p, dxq.p + (size_t)j * nby * q::kQ8_1BlockBytes, dy.p, rows, cols, 1, nullptr);
        CK(cudaGetLastError());
        CK(cudaMemcpy(multi.data(), dy.p, multi.size() * 4, cudaMemcpyDeviceToHost));
        std::memcpy(&single[(size_t)j * rows], multi.data(), (size_t)rows * 4);
        for (size_t i = rows; i < multi.size(); ++i)
            if (f2bits(multi[i]) != canary) { fail(label + ": ncols=1 wrote past row " + std::to_string(rows)); break; }
    }

    // G1/G2/G5: accuracy against f64.
    double num = 0, den = 0;
    for (size_t i = 0; i < ny; ++i) {
        const uint32_t bits = f2bits(single[i]);
        if ((bits & 0x7f800000u) == 0x7f800000u) { fail(label + ": non-finite output"); break; }
        const double e = std::fabs((double)single[i] - ref[i]);
        res.max_rel = std::max(res.max_rel, mag[i] > 0 ? e / mag[i] : e);
        num += e * e;
        den += ref[i] * ref[i];
    }
    res.l2_rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    if (!(res.max_rel <= 1e-5) || !(res.l2_rel <= 1e-5)) {
        char buf[160];
        std::snprintf(buf, sizeof buf, ": rel error vs f64 max %.3e l2 %.3e > 1e-5", res.max_rel, res.l2_rel);
        fail(label + buf);
    }

    // G4: every ncols in 1..8, every column bitwise equal to ncols = 1. G8: ncols = 8 twice.
    for (int k = 1; k <= nc; ++k) {
        const int reps = k == nc ? 2 : 1;
        for (int rep = 0; rep < reps; ++rep) {
            CK(cudaMemcpy(dy.p, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice));
            fn(dw.p, dxq.p, dy.p, rows, cols, k, nullptr);
            CK(cudaGetLastError());
            CK(cudaMemcpy(multi.data(), dy.p, multi.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(multi.data(), single.data(), (size_t)k * rows * 4) != 0) {
                fail(label + ": ncols=" + std::to_string(k) + (rep ? " (repeat)" : "") +
                     " differs bitwise from ncols=1");
            }
            for (size_t i = (size_t)k * rows; i < multi.size(); ++i)
                if (f2bits(multi[i]) != canary) {
                    fail(label + ": ncols=" + std::to_string(k) + " wrote past its output");
                    break;
                }
        }
    }

    // G6: FP16 dequant bitwise against ggml's float dequant.
    if (check_dequant) {
        const int64_t n = (int64_t)rows * cols;
        Dev<__half> dh((size_t)n + 64);
        CK(cudaMemset(dh.p, 0x7b, ((size_t)n + 64) * 2));
        q::dequant_f16_fn(f.type)(dw.p, n, dh.p, nullptr);
        CK(cudaGetLastError());
        std::vector<uint16_t> got((size_t)n + 64);
        CK(cudaMemcpy(got.data(), dh.p, got.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> blk(f.qk);
        int64_t bad = -1;
        for (int64_t b = 0; b < n / f.qk && bad < 0; ++b) {
            dequant_block<float>((int)f.type, w + (size_t)b * f.bs, blk.data());
            for (int i = 0; i < f.qk; ++i)
                if (got[(size_t)b * f.qk + i] != f2h_bits(blk[i])) { bad = b * f.qk + i; break; }
        }
        if (bad >= 0) fail(label + ": fp16 dequant differs at element " + std::to_string(bad));
        for (int i = 0; i < 64; ++i)
            if (got[(size_t)n + i] != 0x7b7b) { fail(label + ": dequant wrote past n"); break; }
    }

    std::printf("  %-44s %6d x %-6d max_rel %.2e  l2_rel %.2e\n", label.c_str(), rows, cols, res.max_rel, res.l2_rel);
    return res;
}

// Random but valid blocks: fp16 scales in a realistic range, random quant bytes.
std::vector<uint8_t> synth(const Fmt& f, int rows, int cols, uint64_t seed) {
    Rng rng(seed);
    const size_t nb = (size_t)rows * (cols / f.qk);
    std::vector<uint8_t> w(nb * f.bs);
    for (auto& b : w) b = (uint8_t)rng.next();
    for (size_t i = 0; i < nb; ++i) {
        uint8_t* b = &w[i * f.bs];
        const float d = (0.25f + rng.uni()) * (f.type == GGMLType::Q6_K ? 1e-3f : 1e-2f);
        const uint16_t dh = f2h_bits(rng.next() & 1 ? -d : d);
        std::memcpy(f.type == GGMLType::Q6_K ? b + 208 : b, &dh, 2);
    }
    return w;
}

// ------------------------------------------------------------------ GGUF (header only) ----

struct GTensor {
    int type = -1;
    std::vector<uint64_t> ne;
    uint64_t off = 0;
    int shard = 0;
};

struct Gguf {
    std::vector<std::string> paths;
    std::vector<uint64_t> data_off;
    std::map<std::string, GTensor> t;
};

struct Reader {
    FILE* f;
    bool ok = true;
    template<typename V> V get() { V v{}; ok = ok && std::fread(&v, sizeof v, 1, f) == 1; return v; }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || n > (1u << 20)) { ok = false; return {}; }
        std::string s(n, '\0');
        ok = ok && (n == 0 || std::fread(&s[0], 1, n, f) == n);
        return s;
    }
    void skip(uint64_t n) { ok = ok && fseeko(f, (off_t)n, SEEK_CUR) == 0; }
};

int gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return -1;
    }
}

bool parse_shard(const std::string& path, int shard, Gguf& g, uint64_t& split_count) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    Reader r{f};
    uint32_t alignment = 32;
    if (r.get<uint32_t>() != 0x46554747u) { std::fclose(f); return false; }   // "GGUF"
    r.get<uint32_t>();
    const uint64_t n_tensors = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        const std::string key = r.str();
        const uint32_t vt = r.get<uint32_t>();
        if (vt == 8) { r.str(); continue; }
        if (vt == 9) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            if (et == 8) { for (uint64_t k = 0; k < n && r.ok; ++k) r.str(); }
            else if (gguf_scalar_size(et) > 0) r.skip(n * gguf_scalar_size(et));
            else r.ok = false;
            continue;
        }
        if (key == "general.alignment" && vt == 4) { alignment = r.get<uint32_t>(); continue; }
        if (key == "split.count" && vt == 2) { split_count = r.get<uint16_t>(); continue; }
        if (gguf_scalar_size(vt) < 0) { r.ok = false; break; }
        r.skip(gguf_scalar_size(vt));
    }
    for (uint64_t i = 0; i < n_tensors && r.ok; ++i) {
        const std::string name = r.str();
        GTensor t;
        const uint32_t nd = r.get<uint32_t>();
        for (uint32_t d = 0; d < nd && d < 8; ++d) t.ne.push_back(r.get<uint64_t>());
        t.type = (int)r.get<uint32_t>();
        t.off = r.get<uint64_t>();
        t.shard = shard;
        g.t[name] = t;
    }
    const uint64_t hdr = (uint64_t)ftello(f);
    std::fclose(f);
    if (!r.ok) return false;
    if ((int)g.data_off.size() <= shard) g.data_off.resize(shard + 1);
    g.data_off[shard] = (hdr + alignment - 1) / alignment * alignment;
    return true;
}

bool load_gguf(const std::string& first, Gguf& g) {
    uint64_t count = 1;
    if (!parse_shard(first, 0, g, count)) return false;
    g.paths.push_back(first);
    const size_t of = first.rfind("-of-");
    for (uint64_t s = 1; s < count; ++s) {
        if (of == std::string::npos || of < 5) return false;
        std::string p = first;
        char idx[24];
        std::snprintf(idx, sizeof idx, "%05llu", (unsigned long long)(s + 1));
        p.replace(of - 5, 5, idx);
        if (!parse_shard(p, (int)s, g, count)) return false;
        g.paths.push_back(p);
    }
    return true;
}

// Reads rows [row0, row0 + nrows) of 2-D slice `slice` (the expert index for 3-D tensors).
bool read_rows(const Gguf& g, const std::string& name, uint64_t slice, uint64_t row0, int nrows,
               std::vector<uint8_t>& out, int& cols, const Fmt*& f) {
    auto it = g.t.find(name);
    if (it == g.t.end()) return false;
    const GTensor& t = it->second;
    f = fmt_of(t.type);
    if (!f || t.ne.size() < 2) return false;
    cols = (int)t.ne[0];
    const uint64_t rows_per_slice = t.ne[1];
    if (row0 + nrows > rows_per_slice) return false;
    const uint64_t row_bytes = (uint64_t)(cols / f->qk) * f->bs;
    const uint64_t off = g.data_off[t.shard] + t.off + (slice * rows_per_slice + row0) * row_bytes;
    out.resize((size_t)nrows * row_bytes);
    FILE* fp = std::fopen(g.paths[t.shard].c_str(), "rb");
    if (!fp) return false;
    const bool ok = fseeko(fp, (off_t)off, SEEK_SET) == 0 && std::fread(out.data(), 1, out.size(), fp) == out.size();
    std::fclose(fp);
    return ok;
}

// ------------------------------------------------------------------ bench (G10) ----

struct BenchRow {
    std::string name;
    double gbps1 = 0, us1 = 0, gbps8 = 0, us8 = 0;
};

BenchRow bench_one(const Fmt& f, const std::vector<uint8_t>& w, int rows, int cols, const std::string& name) {
    BenchRow out;
    out.name = name;
    const size_t bytes = w.size();
    const size_t copies = std::max<size_t>(2, (512ull << 20) / bytes + 1);   // > 512 MB rotated
    Dev<uint8_t> dw(bytes * copies);
    for (size_t c = 0; c < copies; ++c) CK(cudaMemcpy(dw.p + c * bytes, w.data(), bytes, cudaMemcpyHostToDevice));
    Dev<uint8_t> dxq((size_t)8 * (cols / 32) * q::kQ8_1BlockBytes);
    CK(cudaMemset(dxq.p, 0, dxq.n));
    Dev<float> dy((size_t)8 * rows);
    const q::GemvFn fn = q::gemv_fn(f.type);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int nc : {1, 8}) {
        // Warm-up: every copy at least once, and at least 1 s of launches. Decode keeps the GPU busy, but
        // a cold start runs the first measured type ~10 % slow (clock ramp, first page touches); the time
        // is the median of three 400-launch runs.
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0;; ++i) {
            fn(dw.p + (i % copies) * bytes, dxq.p, dy.p, rows, cols, nc, nullptr);
            if (i + 1 >= copies + 50 && (i + 1) % 100 == 0) {
                CK(cudaDeviceSynchronize());
                if (std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(1000)) break;
            }
        }
        CK(cudaDeviceSynchronize());
        const int iters = 400;
        float runs[3];
        for (float& ms : runs) {
            CK(cudaEventRecord(e0, nullptr));
            for (int i = 0; i < iters; ++i) fn(dw.p + (i % copies) * bytes, dxq.p, dy.p, rows, cols, nc, nullptr);
            CK(cudaEventRecord(e1, nullptr));
            CK(cudaEventSynchronize(e1));
            CK(cudaGetLastError());
            CK(cudaEventElapsedTime(&ms, e0, e1));
        }
        std::sort(runs, runs + 3);
        const float ms = runs[1];
        const double us = 1000.0 * ms / iters, gbps = (double)bytes / (us * 1e3);
        if (nc == 1) { out.us1 = us; out.gbps1 = gbps; } else { out.us8 = us; out.gbps8 = gbps; }
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::string model, json;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") bench = true;
        else if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--json" && i + 1 < argc) json = argv[++i];
        else { std::fprintf(stderr, "usage: %s [--bench] [--model <IQ2_XS gguf>] [--json <path>]\n", argv[0]); return 2; }
    }
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    if (model.empty())
        if (const char* e = std::getenv("Q4X_TEST_IQ2XS_MODEL")) model = e;
    if (model.empty())
        model = "/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/"
                "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf";
    Gguf g;
    const bool have_model = ::access(model.c_str(), R_OK) == 0 && load_gguf(model, g);

    // G7: dispatch.
    for (const Fmt& f : kFmts)
        if (!q::gemv_fn(f.type) || !q::dequant_f16_fn(f.type)) fail(std::string("no kernel for ") + f.name);
    for (GGMLType t : {GGMLType::Q4_0, GGMLType::Q5_K, GGMLType::F32})
        if (q::gemv_fn(t) || q::dequant_f16_fn(t)) fail("unsupported type " + std::to_string((int)t) + " has a kernel");

    // G9: shape refusals.
    {
        int refused = 0;
        Dev<uint8_t> scratch(1 << 16);
        const q::GemvFn fq6 = q::gemv_fn(GGMLType::Q6_K), fq2 = q::gemv_fn(q::kGGMLTypeQ2_0);
        const auto expect_throw = [&](auto&& call) { try { call(); } catch (const std::invalid_argument&) { ++refused; } };
        expect_throw([&] { fq6(scratch.p, scratch.p, (float*)scratch.p, 4, 255, 1, nullptr); });
        expect_throw([&] { fq2(scratch.p, scratch.p, (float*)scratch.p, 4, 96, 1, nullptr); });
        expect_throw([&] { fq6(scratch.p, scratch.p, (float*)scratch.p, 4, 256, 0, nullptr); });
        expect_throw([&] { fq6(scratch.p, scratch.p, (float*)scratch.p, 4, 256, 9, nullptr); });
        expect_throw([&] { q::quantize_q8_1((const float*)scratch.p, scratch.p, 33, 1, nullptr); });
        if (refused != 5) fail("bad shapes accepted: " + std::to_string(5 - refused) + " of 5");
    }

    if (bench) {
        // G10 at GGUF [2560, 10240]: synthetic blocks of every type, plus the real IQ4_XS attn_qkv.
        std::vector<BenchRow> rows_out;
        const int rows = 10240, cols = 2560;
        for (const Fmt& f : kFmts) rows_out.push_back(bench_one(f, synth(f, rows, cols, 7), rows, cols, std::string(f.name) + " synthetic"));
        if (have_model) {
            std::vector<uint8_t> w;
            int c = 0;
            const Fmt* f = nullptr;
            if (read_rows(g, "blk.0.attn_qkv.weight", 0, 0, rows, w, c, f) && c == cols)
                rows_out.push_back(bench_one(*f, w, rows, cols, "IQ4_XS blk.0.attn_qkv"));
        }
        const double gate = 0.6 * 640.0;
        FILE* jf = json.empty() ? nullptr : std::fopen(json.c_str(), "w");
        if (jf) std::fprintf(jf, "{\n  \"shape\": \"GGUF [2560, 10240]: 10240 rows x 2560 cols\",\n  \"gate_gbps\": %.1f,\n  \"rows\": [\n", gate);
        for (size_t i = 0; i < rows_out.size(); ++i) {
            const BenchRow& b = rows_out[i];
            std::printf("  bench %-24s ncols=1 %7.2f us %6.1f GB/s | ncols=8 %7.2f us %6.1f GB/s  %s\n", b.name.c_str(),
                        b.us1, b.gbps1, b.us8, b.gbps8, b.gbps1 >= gate ? "ok" : "BELOW 60 %");
            if (b.gbps1 < gate) fail(b.name + ": " + std::to_string(b.gbps1) + " GB/s below the 384 GB/s gate");
            if (jf) std::fprintf(jf, "    {\"name\": \"%s\", \"ncols1_us\": %.3f, \"ncols1_gbps\": %.1f, \"ncols8_us\": %.3f, \"ncols8_gbps\": %.1f}%s\n",
                                 b.name.c_str(), b.us1, b.gbps1, b.us8, b.gbps8, i + 1 < rows_out.size() ? "," : "");
        }
        if (jf) { std::fprintf(jf, "  ]\n}\n"); std::fclose(jf); }
        std::printf(g_fail ? "FAIL: %d check(s)\n" : "PASS: bench\n", g_fail);
        return g_fail ? 1 : 0;
    }

    // Synthetic shapes: one block per row, odd row counts, few and many blocks.
    std::printf("synthetic\n");
    for (const Fmt& f : kFmts) {
        const int col_set[] = {f.qk, 3 * f.qk, f.qk == 256 ? 6144 : 640};
        int k = 0;
        for (int cols : col_set) {
            for (int rows : {1, 37, 300}) {
                const auto w = synth(f, rows, cols, 1000 + 17 * k);
                check_matrix(f, w.data(), rows, cols, std::string(f.name) + " synthetic", 50 + k, true);
                ++k;
            }
        }
    }

    // Real tensors of the ISTA IQ2_XS file: {name, slice (expert), first row, rows (0 = all)}.
    if (!have_model) {
        std::printf("SKIP: real tensors (no readable IQ2_XS GGUF at %s; set Q4X_TEST_IQ2XS_MODEL)\n", model.c_str());
    } else {
        std::printf("real tensors (%s)\n", model.c_str());
        struct Pick { const char* name; uint64_t slice, row0; int rows; };
        const Pick picks[] = {
            {"blk.6.ffn_down_shexp.weight", 0, 0, 0},           // Q2_0   [640, 2560]
            {"blk.0.ffn_down_exps.weight", 0, 0, 0},            // Q2_0   [640, 2560, 512] expert 0
            {"blk.47.ffn_down_exps.weight", 511, 0, 0},         // Q2_0   expert 511 (last)
            {"blk.0.ffn_down_shexp.weight", 0, 0, 0},           // IQ4_NL [640, 2560]
            {"per_layer_token_embd.weight", 0, 123456789, 4096}, // IQ4_NL [160, 320001536], 160 cols
            {"blk.0.attn_qkv.weight", 0, 0, 0},                 // IQ4_XS [2560, 10240]
            {"blk.0.ssm_out.weight", 0, 0, 0},                  // IQ4_XS [6144, 2560]
            {"blk.3.attn_v.weight", 0, 0, 0},                   // IQ4_XS [2560, 512]
            {"output.weight", 0, 248320 - 4096, 4096},          // IQ4_XS [2560, 248320], last rows
            {"blk.1.ffn_gate_shexp.weight", 0, 0, 0},           // Q6_K   [2560, 640]
            {"blk.15.attn_output.weight", 0, 0, 0},             // Q6_K   [6144, 2560]
            {"blk.3.attn_k.weight", 0, 0, 0},                   // Q6_K   [2560, 512]
        };
        int k = 0;
        for (const Pick& p : picks) {
            auto it = g.t.find(p.name);
            if (it == g.t.end()) { fail(std::string("tensor missing: ") + p.name); continue; }
            const int rows = p.rows ? p.rows : (int)it->second.ne[1];
            std::vector<uint8_t> w;
            int cols = 0;
            const Fmt* f = nullptr;
            if (!read_rows(g, p.name, p.slice, p.row0, rows, w, cols, f)) {
                fail(std::string("cannot read ") + p.name + " (type " + std::to_string(it->second.type) + ")");
                continue;
            }
            std::string label = std::string(f->name) + " " + p.name;
            if (p.slice) label += " e" + std::to_string(p.slice);
            check_matrix(*f, w.data(), rows, cols, label, 500 + k++, true);
        }
    }

    if (g_fail) {
        std::printf("FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: test_quant_gpu_a\n");
    return 0;
}

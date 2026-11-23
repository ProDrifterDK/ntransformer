#pragma once

// Shared parts of test_quant_gpu_a and test_quant_gpu_b (DESIGN-v2b 9, tasks S3a and S3b): host fp16
// helpers, the llama.cpp quantize_q8_1 transcription, the per-matrix GEMV / dequant check against an exact
// f64 reference, a header-only GGUF tensor index (GGUFLoader refuses type 42, Q2_0) and the GEMV bench.
// Each test supplies its formats: block size, bytes and ggml's dequantize_row_<type> for one block in
// float (ggml's arithmetic) and in double (exact).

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

namespace qgt {

using nt::GGMLType;
namespace q = nt::quant;

inline int g_fail = 0;

#define CK(call)                                                                                         \
    do {                                                                                                 \
        cudaError_t e_ = (call);                                                                         \
        if (e_ != cudaSuccess) {                                                                         \
            std::printf("FAIL: %s -> %s (%s:%d)\n", #call, cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(1);                                                                                \
        }                                                                                                \
    } while (0)

inline void fail(const std::string& what) {
    std::printf("FAIL: %s\n", what.c_str());
    ++g_fail;
}

// ------------------------------------------------------------------ host helpers ----

inline float h2f(uint16_t h) {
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

inline uint16_t f2h_bits(float f) {
    const __half h = __float2half_rn(f);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

inline uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

inline uint32_t f2bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 33); }
    float uni() { return (float)(next() & 0xffffff) / 16777216.0f; }   // [0, 1)
};

// ------------------------------------------------------------------ formats ----

struct Fmt {
    GGMLType type;
    const char* name;
    int qk;
    int bs;
    void (*deq_f)(const uint8_t* block, float* y);    // ggml's float arithmetic
    void (*deq_d)(const uint8_t* block, double* y);   // exact
};

// llama.cpp quantize_q8_1 for one 32-float block (36-byte output).
inline void quantize_q8_1_ref(const float* x, uint8_t* out) {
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

// Checks one matrix of `rows` x `cols` of type f stored at host `w`: q8_1 bitwise, accuracy against f64,
// every column of ncols 1..8 bitwise equal to ncols 1, ncols 8 twice, canaries, and (check_dequant) the
// fp16 dequant bitwise against ggml's float dequant rounded once.
inline Result check_matrix(const Fmt& f, const uint8_t* w, int rows, int cols, const std::string& label,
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

    // q8_1 bitwise.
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
        for (int b = 0; b < nbx; ++b) f.deq_d(wr + (size_t)b * f.bs, &wrow[(size_t)b * f.qk]);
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

    // Accuracy against f64.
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

    // Every ncols in 1..8, every column bitwise equal to ncols = 1; ncols = 8 twice.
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

    // FP16 dequant bitwise against ggml's float dequant.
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
            f.deq_f(w + (size_t)b * f.bs, blk.data());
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

inline int gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return -1;
    }
}

inline bool parse_shard(const std::string& path, int shard, Gguf& g, uint64_t& split_count) {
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

inline bool load_gguf(const std::string& first, Gguf& g) {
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

// The ISTA IQ2_XS file: --model, else Q4X_TEST_IQ2XS_MODEL, else the box's copy. False when unreadable.
inline bool open_iq2xs_model(std::string& model, Gguf& g) {
    if (model.empty())
        if (const char* e = std::getenv("Q4X_TEST_IQ2XS_MODEL")) model = e;
    if (model.empty())
        model = "/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/"
                "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf";
    return ::access(model.c_str(), R_OK) == 0 && load_gguf(model, g);
}

// Reads rows [row0, row0 + nrows) of 2-D slice `slice` (the expert index for 3-D tensors); f is the
// tensor's format among `fmts`.
template<size_t N>
bool read_rows(const Gguf& g, const std::string& name, uint64_t slice, uint64_t row0, int nrows,
               std::vector<uint8_t>& out, int& cols, const Fmt*& f, const Fmt (&fmts)[N]) {
    auto it = g.t.find(name);
    if (it == g.t.end()) return false;
    const GTensor& t = it->second;
    f = nullptr;
    for (const Fmt& c : fmts)
        if ((int)c.type == t.type) f = &c;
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

// ------------------------------------------------------------------ bench ----

struct BenchRow {
    std::string name;
    double gbps1 = 0, us1 = 0, gbps8 = 0, us8 = 0;
};

inline BenchRow bench_one(const Fmt& f, const std::vector<uint8_t>& w, int rows, int cols, const std::string& name) {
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

// Prints the rows, gates ncols = 1 at 60 % of 640 GB/s and writes them to `json` (if not empty).
inline void report_bench(const std::vector<BenchRow>& rows_out, const std::string& json) {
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
}

} // namespace qgt

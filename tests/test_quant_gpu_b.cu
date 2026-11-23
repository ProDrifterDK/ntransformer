// GPU formats B test: IQ3_S, IQ2_S, IQ2_XXS, IQ1_M (DESIGN-v2b 9, task S3b). Owner: S3b lists the failure
// modes before the checks.
//
// Failure modes this test must catch:
//   B1  a vec_dot unpacks a block wrongly: grid index high bits (qh for IQ2_S, IQ3_S, IQ1_M), the wrong half
//       of a 64-bit grid entry, sign bit order or the IQ2_XXS parity bit, a sub-block scale nibble, the
//       IQ1_M 3-bit scales, its fp16 scale assembled from four words, or its delta sign: the GEMV leaves the
//       f64 reference
//   B2  a weight block is paired with the wrong q8_1 blocks (iqs / 2 for the 16-int formats, iqs for IQ1_M)
//   B3  a grid table differs from ggml-common.h: FNV-1a 64 of each device table against the hash of the
//       oracle header's table; a grid byte above 127 would break the g ^ mask sign trick
//   B4  the sub-block scale is folded with llama.cpp's integer divisions (truncation up to one unit of
//       d * d8 per 32 weights): caught by B1's 1e-5 gate on rows of one block
//   B5  multi-column GEMV: wrong column stride, or arithmetic that depends on ncols: every column of
//       ncols = 1..8 bitwise equal to ncols = 1
//   B6  row and column tails: odd row counts, rows of 1, 3 and 24 blocks, real shapes; canaries after y
//   B7  FP16 dequant element order or rounding: bitwise against the test's ggml float dequant, which is
//       itself checked against the oracle: FNV-1a 64 of the float dequant of 14 real tensor slices equals
//       the hash from the oracle's dequantize_row_<type> (libggml-base e6d624b9a, tool
//       iq_dequant_golden.cpp in the S3b lane outputs)
//   B8  dispatch maps a type to the wrong kernel, or an unsupported type (IQ3_XXS, IQ2_XS, IQ1_S) to one
//   B9  a reduction race: two identical ncols = 8 launches differ
//   B10 bad shapes accepted (cols % 256 != 0, ncols 0 or 9, n % 256 != 0): std::invalid_argument expected
//   B11 too slow (--bench): 2560 x 10240 (GGUF [2560, 10240]) below 60 % of 640 GB/s
//
// Checks: synthetic seeded blocks for every type and shape class, then real tensors of the ISTA IQ2_XS file
// (path from --model or Q4X_TEST_IQ2XS_MODEL; SKIP line when unreachable). The f64 reference is computed
// from the integer quants (exact products): max over rows of |y - ref| / sum|w x| and the relative L2 must
// both be <= 1e-5. --bench measures the GEMV at 2560 x 10240 rotating over > 512 MB of weight copies and
// gates at 384 GB/s; --json <path> writes the measurements. Exit 77 when no GPU is present.

#include "quant_gpu_common.h"
#include "quant/gpu/vecdot_iq.cuh"

using nt::GGMLType;
using namespace qgt;

namespace {

// ------------------------------------------------------------------ grids ----

// Host copies of the device grids, read back by kernel; their hashes are checked against the oracle header.
std::vector<uint64_t> g_iq2xxs(256), g_iq2s(1024);
std::vector<uint32_t> g_iq3s(512), g_iq1s_gpu(2048);

__global__ void k_read_grids(uint64_t* iq2xxs, uint64_t* iq2s, uint32_t* iq3s, uint32_t* iq1s) {
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        if (i < 256) iq2xxs[i] = q::kIQ2XXSGrid[i];
        if (i < 1024) iq2s[i] = q::kIQ2SGrid[i];
        if (i < 512) iq3s[i] = q::kIQ3SGrid[i];
        iq1s[i] = q::kIQ1SGridGpu[i];
    }
}

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
    return h;
}

void load_and_check_grids() {
    Dev<uint64_t> a(256), b(1024);
    Dev<uint32_t> c(512), d(2048);
    k_read_grids<<<1, 256>>>(a.p, b.p, c.p, d.p);
    CK(cudaGetLastError());
    CK(cudaMemcpy(g_iq2xxs.data(), a.p, 256 * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_iq2s.data(), b.p, 1024 * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_iq3s.data(), c.p, 512 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(g_iq1s_gpu.data(), d.p, 2048 * 4, cudaMemcpyDeviceToHost));
    // Hashes of ggml-common.h's iq2xxs_grid, iq2s_grid, iq3s_grid, iq1s_grid_gpu at e6d624b9a.
    struct H { const char* name; const void* p; size_t n; uint64_t want; };
    const H hs[] = {
        {"iq2xxs_grid", g_iq2xxs.data(), 256 * 8, 0xbb4ee025b5ac6e8eull},
        {"iq2s_grid", g_iq2s.data(), 1024 * 8, 0x123edd38a3b62b90ull},
        {"iq3s_grid", g_iq3s.data(), 512 * 4, 0xfa37020c25b44829ull},
        {"iq1s_grid_gpu", g_iq1s_gpu.data(), 2048 * 4, 0xa66110dee694d927ull},
    };
    for (const H& h : hs)
        if (fnv1a(h.p, h.n) != h.want) fail(std::string(h.name) + ": device table differs from ggml-common.h");
    const auto bytes_ok = [](const void* p, size_t n) {
        const uint8_t* bp = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i)
            if (bp[i] > 127) return false;
        return true;
    };
    if (!bytes_ok(g_iq2xxs.data(), 256 * 8) || !bytes_ok(g_iq2s.data(), 1024 * 8) || !bytes_ok(g_iq3s.data(), 512 * 4))
        fail("a grid byte is above 127 (signed_dot4 precondition)");
}

// ------------------------------------------------------------------ ggml dequantize_row_<type> ----

// One block each, in ggml's expression order. T = float is ggml's arithmetic; T = double is exact.
template<typename T>
void deq_iq2_xxs(const uint8_t* b, T* y) {
    const T d = (T)h2f(rd16(b));
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux[2];
        std::memcpy(aux, b + 2 + 8 * ib32, 8);
        const T db = d * ((T)0.5 + (T)(aux[1] >> 28)) * (T)0.25;
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = g_iq2xxs[(aux[0] >> (8 * l)) & 0xff];
            const uint32_t v = (aux[1] >> (7 * l)) & 127;
            const uint32_t signs = v | ((uint32_t)(__builtin_popcount(v) & 1) << 7);   // ksigns_iq2xs[v]
            for (int j = 0; j < 8; ++j)
                y[32 * ib32 + 8 * l + j] = db * (T)((grid >> (8 * j)) & 0xff) * (signs & (1u << j) ? (T)-1 : (T)1);
        }
    }
}

template<typename T>
void deq_iq2_s(const uint8_t* b, T* y) {
    const T d = (T)h2f(rd16(b));
    const uint8_t* qs = b + 2;
    const uint8_t* signs = qs + 32;
    const uint8_t* qh = b + 66;
    const uint8_t* scales = b + 74;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const T db[2] = {d * ((T)0.5 + (T)(scales[ib32] & 0xf)) * (T)0.25, d * ((T)0.5 + (T)(scales[ib32] >> 4)) * (T)0.25};
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = g_iq2s[qs[4 * ib32 + l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)];
            for (int j = 0; j < 8; ++j)
                y[32 * ib32 + 8 * l + j] = db[l / 2] * (T)((grid >> (8 * j)) & 0xff) *
                                           (signs[4 * ib32 + l] & (1u << j) ? (T)-1 : (T)1);
        }
    }
}

template<typename T>
void deq_iq3_s(const uint8_t* b, T* y) {
    const T d = (T)h2f(rd16(b));
    const uint8_t* qs = b + 2;
    const uint8_t* qh = b + 66;
    const uint8_t* signs = b + 74;
    const uint8_t* scales = b + 106;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const T db = d * (T)(1 + 2 * ((scales[ib32 / 2] >> (4 * (ib32 & 1))) & 0xf));
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = g_iq3s[qs[8 * ib32 + 2 * l + 0] | ((qh[ib32] << (8 - 2 * l)) & 256)];
            const uint32_t g2 = g_iq3s[qs[8 * ib32 + 2 * l + 1] | ((qh[ib32] << (7 - 2 * l)) & 256)];
            const uint8_t s = signs[4 * ib32 + l];
            for (int j = 0; j < 4; ++j) {
                y[32 * ib32 + 8 * l + j + 0] = db * (T)((g1 >> (8 * j)) & 0xff) * (s & (1u << j) ? (T)-1 : (T)1);
                y[32 * ib32 + 8 * l + j + 4] = db * (T)((g2 >> (8 * j)) & 0xff) * (s & (1u << (j + 4)) ? (T)-1 : (T)1);
            }
        }
    }
}

template<typename T>
void deq_iq1_m(const uint8_t* b, T* y) {
    const uint8_t* qs = b;
    const uint8_t* qh = b + 32;
    uint16_t sc[4];
    std::memcpy(sc, b + 48, 8);
    const uint16_t su = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const T d = (T)h2f(su);
    for (int ib = 0; ib < 8; ++ib) {
        const T dl1 = d * (T)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        const T dl2 = d * (T)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        for (int l = 0; l < 4; ++l) {
            const int h = qh[2 * ib + l / 2] >> (4 * (l % 2));
            const uint32_t gpu = g_iq1s_gpu[qs[4 * ib + l] | ((h & 0x07) << 8)];
            const T delta = h & 0x08 ? (T)-0.125 : (T)0.125;   // IQ1S_DELTA
            for (int j = 0; j < 8; ++j) {
                // iq1s_grid value v = nibble - 1: low nibbles hold elements 0-3, high nibbles 4-7.
                const int v = (int)((gpu >> (8 * (j % 4) + 4 * (j / 4))) & 0xf) - 1;
                y[32 * ib + 8 * l + j] = (l < 2 ? dl1 : dl2) * ((T)v + delta);
            }
        }
    }
}

// ------------------------------------------------------------------ formats ----

#define FMT(type, name, bs, fn) {type, name, 256, bs, fn<float>, fn<double>}
const Fmt kFmts[] = {
    FMT(GGMLType::IQ3_S,   "IQ3_S",   110, deq_iq3_s),
    FMT(GGMLType::IQ2_S,   "IQ2_S",   82,  deq_iq2_s),
    FMT(GGMLType::IQ2_XXS, "IQ2_XXS", 66,  deq_iq2_xxs),
    FMT(GGMLType::IQ1_M,   "IQ1_M",   56,  deq_iq1_m),
};
#undef FMT

// Random blocks with a sane fp16 scale (IQ1_M's lives in the top nibbles of its four scale words).
std::vector<uint8_t> synth(const Fmt& f, int rows, int cols, uint64_t seed) {
    Rng rng(seed);
    const size_t nb = (size_t)rows * (cols / f.qk);
    std::vector<uint8_t> w(nb * f.bs);
    for (auto& b : w) b = (uint8_t)rng.next();
    for (size_t i = 0; i < nb; ++i) {
        uint8_t* b = &w[i * f.bs];
        const float d = (0.25f + rng.uni()) * 1e-3f;
        const uint16_t dh = f2h_bits(rng.next() & 1 ? -d : d);
        if (f.type == GGMLType::IQ1_M) {
            for (int k = 0; k < 4; ++k) b[49 + 2 * k] = (uint8_t)((b[49 + 2 * k] & 0x0f) | (((dh >> (4 * k)) & 0xf) << 4));
        } else {
            std::memcpy(b, &dh, 2);
        }
    }
    return w;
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
    Gguf g;
    const bool have_model = open_iq2xs_model(model, g);

    // B3: grids (the references below use the host copies read back here).
    load_and_check_grids();

    // B8: dispatch.
    for (const Fmt& f : kFmts)
        if (!q::gemv_fn(f.type) || !q::dequant_f16_fn(f.type)) fail(std::string("no kernel for ") + f.name);
    for (GGMLType t : {GGMLType::IQ3_XXS, GGMLType::IQ2_XS, GGMLType::IQ1_S})
        if (q::gemv_fn(t) || q::dequant_f16_fn(t)) fail("unsupported type " + std::to_string((int)t) + " has a kernel");

    // B10: shape refusals.
    {
        int refused = 0;
        Dev<uint8_t> scratch(1 << 16);
        const q::GemvFn f3 = q::gemv_fn(GGMLType::IQ3_S), f1 = q::gemv_fn(GGMLType::IQ1_M);
        const q::DequantF16Fn d2 = q::dequant_f16_fn(GGMLType::IQ2_XXS);
        const auto expect_throw = [&](auto&& call) { try { call(); } catch (const std::invalid_argument&) { ++refused; } };
        expect_throw([&] { f3(scratch.p, scratch.p, (float*)scratch.p, 4, 128, 1, nullptr); });
        expect_throw([&] { f1(scratch.p, scratch.p, (float*)scratch.p, 4, 640, 1, nullptr); });
        expect_throw([&] { f1(scratch.p, scratch.p, (float*)scratch.p, 4, 256, 0, nullptr); });
        expect_throw([&] { f3(scratch.p, scratch.p, (float*)scratch.p, 4, 256, 9, nullptr); });
        expect_throw([&] { d2(scratch.p, 100, (__half*)scratch.p, nullptr); });
        if (refused != 5) fail("bad shapes accepted: " + std::to_string(5 - refused) + " of 5");
    }

    if (bench) {
        // B11 at GGUF [2560, 10240]: synthetic blocks of every type, plus the real IQ3_S blk.40.attn_qkv.
        std::vector<BenchRow> rows_out;
        const int rows = 10240, cols = 2560;
        for (const Fmt& f : kFmts) rows_out.push_back(bench_one(f, synth(f, rows, cols, 7), rows, cols, std::string(f.name) + " synthetic"));
        if (have_model) {
            std::vector<uint8_t> w;
            int c = 0;
            const Fmt* f = nullptr;
            if (read_rows(g, "blk.40.attn_qkv.weight", 0, 0, rows, w, c, f, kFmts) && c == cols)
                rows_out.push_back(bench_one(*f, w, rows, cols, "IQ3_S blk.40.attn_qkv"));
        }
        report_bench(rows_out, json);
        std::printf(g_fail ? "FAIL: %d check(s)\n" : "PASS: bench\n", g_fail);
        return g_fail ? 1 : 0;
    }

    // Synthetic shapes: one block per row, odd row counts, few and many blocks.
    std::printf("synthetic\n");
    for (const Fmt& f : kFmts) {
        int k = 0;
        for (int cols : {256, 768, 6144}) {
            for (int rows : {1, 37, 300}) {
                const auto w = synth(f, rows, cols, 1000 + 17 * k);
                check_matrix(f, w.data(), rows, cols, std::string(f.name) + " synthetic", 50 + k, true);
                ++k;
            }
        }
    }

    // Real tensors of the ISTA IQ2_XS file: {name, slice (expert), first row, rows, oracle float-dequant
    // hash}. Hashes from iq_dequant_golden (oracle dequantize_row_<type>) over the same rows.
    if (!have_model) {
        std::printf("SKIP: real tensors (no readable IQ2_XS GGUF at %s; set Q4X_TEST_IQ2XS_MODEL)\n", model.c_str());
    } else {
        std::printf("real tensors (%s)\n", model.c_str());
        struct Pick { const char* name; uint64_t slice, row0; int rows; uint64_t golden; };
        const Pick picks[] = {
            {"blk.0.attn_gate.weight", 0, 0, 6144, 0x48383a12c63584caull},       // IQ3_S   [2560, 6144]
            {"blk.3.attn_output.weight", 0, 0, 2560, 0x6fcfeacbc06d2b0dull},     // IQ3_S   [6144, 2560]
            {"blk.15.attn_k.weight", 0, 0, 512, 0x7537e5ecb83b78feull},          // IQ3_S   [2560, 512]
            {"blk.35.attn_q.weight", 0, 8192, 4096, 0x411ab09f664a21b4ull},      // IQ3_S   [2560, 12288], last rows
            {"blk.40.attn_qkv.weight", 0, 0, 4096, 0x6a0843ee6edebf67ull},       // IQ3_S   [2560, 10240]
            {"blk.43.ffn_gate_shexp.weight", 0, 0, 640, 0x1e647c4ebe3cc343ull},  // IQ3_S   [2560, 640]
            {"blk.0.ffn_gate_exps.weight", 0, 0, 640, 0xb0a62f225264d3feull},    // IQ2_S   [2560, 640, 512] e0
            {"blk.40.ffn_up_exps.weight", 300, 0, 640, 0x0c224f8eb77d194dull},   // IQ2_S   e300
            {"blk.47.ffn_gate_exps.weight", 511, 0, 640, 0x35061807a2b0c5c0ull}, // IQ2_S   e511 (last)
            {"blk.1.ffn_gate_exps.weight", 0, 0, 640, 0x82b50b576a0432bfull},    // IQ2_XXS e0
            {"blk.30.ffn_up_exps.weight", 511, 0, 640, 0x0b19ebeab714f47cull},   // IQ2_XXS e511
            {"blk.8.ffn_gate_exps.weight", 0, 0, 640, 0x3d1a20080a77ac9eull},    // IQ1_M   e0
            {"blk.13.ffn_up_exps.weight", 77, 0, 640, 0x8e702da69702f51dull},    // IQ1_M   e77
            {"blk.37.ffn_up_exps.weight", 511, 0, 640, 0xf6fe566f05c52350ull},   // IQ1_M   e511
        };
        int k = 0;
        for (const Pick& p : picks) {
            auto it = g.t.find(p.name);
            if (it == g.t.end()) { fail(std::string("tensor missing: ") + p.name); continue; }
            std::vector<uint8_t> w;
            int cols = 0;
            const Fmt* f = nullptr;
            if (!read_rows(g, p.name, p.slice, p.row0, p.rows, w, cols, f, kFmts)) {
                fail(std::string("cannot read ") + p.name + " (type " + std::to_string(it->second.type) + ")");
                continue;
            }
            std::string label = std::string(f->name) + " " + p.name;
            if (p.slice) label += " e" + std::to_string(p.slice);
            // B7: the host float dequant (the fp16 check's reference) equals the oracle's.
            std::vector<float> blk(f->qk);
            uint64_t h = 0xcbf29ce484222325ull;
            for (size_t b = 0; b < w.size() / f->bs; ++b) {
                f->deq_f(&w[b * f->bs], blk.data());
                h = fnv1a(blk.data(), blk.size() * 4, h);
            }
            if (h != p.golden) fail(label + ": host float dequant differs from the oracle's dequantize_row");
            check_matrix(*f, w.data(), p.rows, cols, label, 500 + k++, true);
        }
    }

    if (g_fail) {
        std::printf("FAIL: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("PASS: test_quant_gpu_b\n");
    return 0;
}

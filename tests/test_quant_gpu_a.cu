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

#include "quant_gpu_common.h"

using nt::GGMLType;
using namespace qgt;

namespace {

const int8_t kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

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

// ------------------------------------------------------------------ formats ----

template<int T> void deq_f(const uint8_t* b, float* y) { dequant_block<float>(T, b, y); }
template<int T> void deq_d(const uint8_t* b, double* y) { dequant_block<double>(T, b, y); }

#define FMT(type, name, qk, bs) {type, name, qk, bs, deq_f<(int)(type)>, deq_d<(int)(type)>}
const Fmt kFmts[] = {
    FMT(q::kGGMLTypeQ2_0, "Q2_0",   64,  18),
    FMT(GGMLType::IQ4_NL, "IQ4_NL", 32,  18),
    FMT(GGMLType::IQ4_XS, "IQ4_XS", 256, 136),
    FMT(GGMLType::Q6_K,   "Q6_K",   256, 210),
};
#undef FMT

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

    // G7: dispatch.
    for (const Fmt& f : kFmts)
        if (!q::gemv_fn(f.type) || !q::dequant_f16_fn(f.type)) fail(std::string("no kernel for ") + f.name);
    for (GGMLType t : {GGMLType::Q4_0, GGMLType::Q3_K, GGMLType::F32})   // Q5_K has a kernel since srv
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
            if (read_rows(g, "blk.0.attn_qkv.weight", 0, 0, rows, w, c, f, kFmts) && c == cols)
                rows_out.push_back(bench_one(*f, w, rows, cols, "IQ4_XS blk.0.attn_qkv"));
        }
        report_bench(rows_out, json);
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
            if (!read_rows(g, p.name, p.slice, p.row0, rows, w, cols, f, kFmts)) {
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

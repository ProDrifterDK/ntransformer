// qwen4exp BF16 dense GEMV (q4x_dense.cu, launch_dense_gemv with BF16 weights) and f32 GEMV (K3,
// q4x_moe.cu launch_f32_gemv: router, indexer, shared-expert gate): each staged bandwidth kernel
// must give, row by row, the bits of the warp-per-row kernel it replaced. The BF16
// kernel's value is fixed by its order: lane l of a 32-lane warp sums w[c] * x[c] for
// c = l, l + 32, l + 64, ... in increasing c with one fma per term from 0.0f, then an xor butterfly
// over offsets 16, 8, 4, 2, 1; lane 0 holds the row. The f32 kernel's chain is the same; its tree
// is shfl_down (lane l adds lane l + o). The host references below are those orders.
//
// Failure modes this test must catch:
//   - a term summed in another order (split-K partials, a chunk boundary that is not a multiple of
//     32 columns, lanes remapped inside a chunk): the row differs in the last bits
//   - mul + add instead of the fma, or a different butterfly: last-bit differences
//   - chunks: cols below, at and above the chunk (1024 two-row, 512 four-row), cols not a multiple
//     of the chunk, a 32-column tail (the dense API takes whole 32-column blocks only)
//   - rows: one row, rows not a multiple of the block's rows, the real model shapes
//     (8 x 10240 inject, 320 x 10240 hc down, 10240 x 320 hc up, 48 x 10240, 2560 x 10240)
//   - a read past the matrix or past x: the buffers carry NaN guards right after the data, so an
//     over-read turns the row into NaN instead of faulting the shared GPU
//   - a write past y: canaries after the output must stay
//   - misaligned W or x (16-byte loads not allowed), f32 cols % 4 != 0: the fallback must run and
//     give the same bits (it is the old kernel, so this also proves the reference equals it)
//   - f32: cols not a multiple of 32 (partial lane tail), router 256 x 2560, gate 1 x 2560,
//     indexer-sized rows on both block shapes
//
// Built in MOE_TEST_SOURCES (precise math), so the host reference keeps IEEE order. All checks are
// bitwise. Exit 0 pass, 1 fail, 77 skip (no GPU).

#include "model/qwen4exp/q4x_dense.h"
#include "model/qwen4exp/q4x_moe.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace nt::q4x;

namespace {

int g_failures = 0;
int g_checks = 0;

void check(cudaError_t code, const char* what) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(code));
}

bool have_gpu() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint64_t next_u64() {   // splitmix64
    uint64_t z = (g_rng += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
// Mixed signs and magnitudes over ~2^12, so that any reordering changes the rounding. 24-bit
// mantissas, so a bf16 x f32 product is not exact in f32 and an fma differs from mul + add.
float rnd_value() {
    const uint64_t r = next_u64();
    const float m = (float)(int)(r & 0xFFFFFF) / 16777216.0f - 0.5f;
    return std::ldexp(m, (int)((r >> 24) % 13) - 6);
}
uint16_t to_bf16(float v) {   // truncation is enough: any bf16 is a valid weight
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t)(u >> 16);
}
float bf16_val(uint16_t h) {
    const uint32_t u = (uint32_t)h << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}

// The warp-per-row kernel's value of one row.
float ref_row(const uint16_t* w, const float* x, int cols) {
    float acc[32];
    for (int l = 0; l < 32; ++l) {
        float a = 0.0f;
        for (int c = l; c < cols; c += 32) a = std::fma(bf16_val(w[c]), x[c], a);
        acc[l] = a;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float nxt[32];
        for (int l = 0; l < 32; ++l) nxt[l] = acc[l] + acc[l ^ o];
        std::memcpy(acc, nxt, sizeof acc);
    }
    return acc[0];
}

// k_dense_gemv<float>'s value of one row: the same chains, shfl_down tree.
float ref_row_f32(const float* w, const float* x, int cols) {
    float acc[32];
    for (int l = 0; l < 32; ++l) {
        float a = 0.0f;
        for (int c = l; c < cols; c += 32) a = std::fma(w[c], x[c], a);
        acc[l] = a;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float nxt[32];
        for (int l = 0; l < 32; ++l) nxt[l] = acc[l] + (l + o < 32 ? acc[l + o] : acc[l]);
        std::memcpy(acc, nxt, sizeof acc);
    }
    return acc[0];
}

constexpr int kGuard = 64;   // elements of NaN after W and x, canaries after y
constexpr uint16_t kNanBf16 = 0x7FC0;
constexpr uint32_t kCanary = 0xDEADBEEFu;

// One GEMV through launch_dense_gemv (BF16, default mode), W and x placed `w_off` / `x_off`
// elements past a 256-byte aligned base (non-zero offsets force the fallback).
void run_case(int rows, int cols, int w_off, int x_off, const char* what) {
    std::vector<uint16_t> hw((size_t)rows * cols);
    std::vector<float> hx(cols);
    for (auto& v : hw) v = to_bf16(rnd_value());
    for (auto& v : hx) v = rnd_value();

    std::vector<uint16_t> wbuf((size_t)w_off + hw.size() + kGuard, kNanBf16);
    std::memcpy(wbuf.data() + w_off, hw.data(), hw.size() * 2);
    std::vector<float> xbuf((size_t)x_off + cols + kGuard, std::nanf(""));
    std::memcpy(xbuf.data() + x_off, hx.data(), (size_t)cols * 4);
    std::vector<uint32_t> ybuf((size_t)rows + kGuard, kCanary);

    void *dw = nullptr, *dx = nullptr, *dy = nullptr;
    check(cudaMalloc(&dw, wbuf.size() * 2), "malloc w");
    check(cudaMalloc(&dx, xbuf.size() * 4), "malloc x");
    check(cudaMalloc(&dy, ybuf.size() * 4), "malloc y");
    check(cudaMemcpy(dw, wbuf.data(), wbuf.size() * 2, cudaMemcpyHostToDevice), "H2D w");
    check(cudaMemcpy(dx, xbuf.data(), xbuf.size() * 4, cudaMemcpyHostToDevice), "H2D x");
    check(cudaMemcpy(dy, ybuf.data(), ybuf.size() * 4, cudaMemcpyHostToDevice), "H2D y");
    launch_dense_gemv(DenseW{static_cast<uint16_t*>(dw) + w_off, nt::GGMLType::BF16}, static_cast<float*>(dx) + x_off,
                      static_cast<float*>(dy), rows, cols, nullptr, nullptr);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    check(cudaMemcpy(ybuf.data(), dy, ybuf.size() * 4, cudaMemcpyDeviceToHost), "D2H y");
    (void)cudaFree(dw);
    (void)cudaFree(dx);
    (void)cudaFree(dy);

    int bad = 0, first = -1;
    for (int r = 0; r < rows; ++r) {
        const float want = ref_row(&hw[(size_t)r * cols], hx.data(), cols);
        uint32_t wb;
        std::memcpy(&wb, &want, 4);
        if (wb != ybuf[r]) {
            if (first < 0) first = r;
            ++bad;
        }
    }
    int canary_bad = 0;
    for (int i = 0; i < kGuard; ++i) canary_bad += ybuf[(size_t)rows + i] != kCanary;
    ++g_checks;
    if (bad || canary_bad) {
        ++g_failures;
        float got = 0.0f, want = 0.0f;
        if (first >= 0) {
            std::memcpy(&got, &ybuf[first], 4);
            want = ref_row(&hw[(size_t)first * cols], hx.data(), cols);
        }
        std::printf("FAIL %s rows=%d cols=%d w_off=%d x_off=%d: %d rows differ (first %d: got %.9g want %.9g), "
                    "%d canaries overwritten\n", what, rows, cols, w_off, x_off, bad, first, got, want, canary_bad);
    } else {
        std::printf("ok   %s rows=%d cols=%d w_off=%d x_off=%d\n", what, rows, cols, w_off, x_off);
    }
}

// The same for launch_f32_gemv (f32 weights).
void run_case_f32(int rows, int cols, int w_off, int x_off, const char* what) {
    std::vector<float> hw((size_t)rows * cols), hx(cols);
    for (auto& v : hw) v = rnd_value();
    for (auto& v : hx) v = rnd_value();
    std::vector<float> wbuf((size_t)w_off + hw.size() + kGuard, std::nanf(""));
    std::memcpy(wbuf.data() + w_off, hw.data(), hw.size() * 4);
    std::vector<float> xbuf((size_t)x_off + cols + kGuard, std::nanf(""));
    std::memcpy(xbuf.data() + x_off, hx.data(), (size_t)cols * 4);
    std::vector<uint32_t> ybuf((size_t)rows + kGuard, kCanary);
    void *dw = nullptr, *dx = nullptr, *dy = nullptr;
    check(cudaMalloc(&dw, wbuf.size() * 4), "malloc w");
    check(cudaMalloc(&dx, xbuf.size() * 4), "malloc x");
    check(cudaMalloc(&dy, ybuf.size() * 4), "malloc y");
    check(cudaMemcpy(dw, wbuf.data(), wbuf.size() * 4, cudaMemcpyHostToDevice), "H2D w");
    check(cudaMemcpy(dx, xbuf.data(), xbuf.size() * 4, cudaMemcpyHostToDevice), "H2D x");
    check(cudaMemcpy(dy, ybuf.data(), ybuf.size() * 4, cudaMemcpyHostToDevice), "H2D y");
    launch_f32_gemv(static_cast<float*>(dw) + w_off, static_cast<float*>(dx) + x_off, static_cast<float*>(dy), rows,
                    cols, nullptr);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    check(cudaMemcpy(ybuf.data(), dy, ybuf.size() * 4, cudaMemcpyDeviceToHost), "D2H y");
    (void)cudaFree(dw);
    (void)cudaFree(dx);
    (void)cudaFree(dy);
    int bad = 0, first = -1, canary_bad = 0;
    for (int r = 0; r < rows; ++r) {
        const float want = ref_row_f32(&hw[(size_t)r * cols], hx.data(), cols);
        uint32_t wb;
        std::memcpy(&wb, &want, 4);
        if (wb != ybuf[r]) {
            if (first < 0) first = r;
            ++bad;
        }
    }
    for (int i = 0; i < kGuard; ++i) canary_bad += ybuf[(size_t)rows + i] != kCanary;
    ++g_checks;
    if (bad || canary_bad) {
        ++g_failures;
        std::printf("FAIL f32 %s rows=%d cols=%d w_off=%d x_off=%d: %d rows differ (first %d), %d canaries overwritten\n",
                    what, rows, cols, w_off, x_off, bad, first, canary_bad);
    } else {
        std::printf("ok   f32 %s rows=%d cols=%d w_off=%d x_off=%d\n", what, rows, cols, w_off, x_off);
    }
}

} // namespace

int main() {
    if (!have_gpu()) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    try {
        // small sizes first (bounds), both block shapes
        run_case(1, 32, 0, 0, "tiny");
        run_case(3, 96, 0, 0, "short");
        run_case(2049, 64, 0, 0, "four-row block, rows % 4 = 1");
        run_case(2051, 544, 0, 0, "four-row block, chunk + 32");
        run_case(7, 1024, 0, 0, "two-row block, rows odd, cols = chunk");
        run_case(7, 1056, 0, 0, "two-row block, chunk + 32");
        run_case(5, 4128, 0, 0, "two-row block, four chunks + 32");
        run_case(2048, 512, 0, 0, "four-row block, cols = chunk");
        run_case(2048, 1056, 0, 0, "four-row block, two chunks + 32");
        // the model's shapes (Qwen3.8-Flash-Next hc_mix, PLE, head mix)
        run_case(8, 10240, 0, 0, "hc inject 8 x 10240");
        run_case(320, 10240, 0, 0, "hc down 320 x 10240");
        run_case(10240, 320, 0, 0, "hc up 10240 x 320");
        run_case(48, 10240, 0, 0, "48 x 10240");
        run_case(2560, 10240, 0, 0, "2560 x 10240");
        // fallback (no 16-byte loads): misaligned W, misaligned x, cols % 8 != 0
        run_case(9, 1024, 1, 0, "fallback W+2B");
        run_case(9, 1024, 0, 1, "fallback x+4B");
        run_case(2050, 96, 2, 0, "fallback many-row shape");
        run_case(320, 10240, 3, 0, "fallback hc down");
        // f32 (K3)
        run_case_f32(1, 4, 0, 0, "tiny");
        run_case_f32(3, 1028, 0, 0, "partial lane tail, two-row block");
        run_case_f32(2049, 516, 0, 0, "four-row block, rows % 4 = 1, chunk + 4");
        run_case_f32(256, 2560, 0, 0, "router 256 x 2560");
        run_case_f32(1, 2560, 0, 0, "shared gate 1 x 2560");
        run_case_f32(128, 2560, 0, 0, "128 x 2560");
        run_case_f32(4096, 2560, 0, 0, "4096 x 2560");
        run_case_f32(9, 1030, 0, 0, "fallback cols % 4");
        run_case_f32(256, 2560, 1, 0, "fallback W+4B");
        run_case_f32(256, 2560, 0, 2, "fallback x+8B");
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

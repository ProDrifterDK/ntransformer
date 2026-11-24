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
// Verify-window columns (Q7d: launch_dense_gemv_cols / launch_dense_gemv2_cols, default mode),
// column j must equal launch_dense_gemv on column j alone, bitwise:
//   - a column's chain fed another column's x (staging index mixes columns), or a column that
//     reads past its own cols into the next column: that column's bits change
//   - NC-dependent order (an unrolled column loop that reorders terms, a per-NC chunk size): the
//     reference is the single-column order, so any NC 2..8 that drifts fails
//   - strided output (ldy > rows, hc_mix's li rows): a write into the gap or past the last column
//     overwrites a canary; a column written at j * rows instead of j * ldy lands on the wrong row
//   - the pair launch (hc down + inject) for NC columns, both block shapes and the fallback
//   - S3 formats (Q2_0 here): the q8_1 columns prepared once and the strided per-column path must
//     match launch_dense_gemv per column
//   - f32 (launch_f32_gemv_cols: router 512 x 2560, shared gate 1 x 2560, indexer rows, strided):
//     every column must be ref_row_f32's value (the same failure modes as BF16, shfl_down tree)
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

// launch_dense_gemv2 with two BF16 matrices on one x (hc_mix down + inject as one launch): each
// row must equal the single-matrix reference. Failure modes: CTAs of the second matrix offset by
// one block (a row skipped or taken from W1), the last partial CTA of W1 (odd rows1) running W2's
// rows, y2 written at y1's offsets, a read past either matrix (NaN guards), a write past y1 or y2
// (canaries), and the two-launch fallback (rows >= 2048 or misaligned W2) differing.
void run_pair(int rows1, int rows2, int cols, int w2_off, const char* what) {
    std::vector<uint16_t> h1((size_t)rows1 * cols), h2((size_t)rows2 * cols);
    std::vector<float> hx(cols);
    for (auto& v : h1) v = to_bf16(rnd_value());
    for (auto& v : h2) v = to_bf16(rnd_value());
    for (auto& v : hx) v = rnd_value();
    std::vector<uint16_t> b1(h1.size() + kGuard, kNanBf16), b2((size_t)w2_off + h2.size() + kGuard, kNanBf16);
    std::memcpy(b1.data(), h1.data(), h1.size() * 2);
    std::memcpy(b2.data() + w2_off, h2.data(), h2.size() * 2);
    std::vector<float> xbuf((size_t)cols + kGuard, std::nanf(""));
    std::memcpy(xbuf.data(), hx.data(), (size_t)cols * 4);
    std::vector<uint32_t> y1((size_t)rows1 + kGuard, kCanary), y2((size_t)rows2 + kGuard, kCanary);
    void *d1 = nullptr, *d2 = nullptr, *dx = nullptr, *dy1 = nullptr, *dy2 = nullptr;
    check(cudaMalloc(&d1, b1.size() * 2), "malloc w1");
    check(cudaMalloc(&d2, b2.size() * 2), "malloc w2");
    check(cudaMalloc(&dx, xbuf.size() * 4), "malloc x");
    check(cudaMalloc(&dy1, y1.size() * 4), "malloc y1");
    check(cudaMalloc(&dy2, y2.size() * 4), "malloc y2");
    check(cudaMemcpy(d1, b1.data(), b1.size() * 2, cudaMemcpyHostToDevice), "H2D w1");
    check(cudaMemcpy(d2, b2.data(), b2.size() * 2, cudaMemcpyHostToDevice), "H2D w2");
    check(cudaMemcpy(dx, xbuf.data(), xbuf.size() * 4, cudaMemcpyHostToDevice), "H2D x");
    check(cudaMemcpy(dy1, y1.data(), y1.size() * 4, cudaMemcpyHostToDevice), "H2D y1");
    check(cudaMemcpy(dy2, y2.data(), y2.size() * 4, cudaMemcpyHostToDevice), "H2D y2");
    launch_dense_gemv2(DenseW{d1, nt::GGMLType::BF16}, static_cast<float*>(dy1), rows1,
                       DenseW{static_cast<uint16_t*>(d2) + w2_off, nt::GGMLType::BF16}, static_cast<float*>(dy2), rows2,
                       static_cast<float*>(dx), cols, nullptr, nullptr);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    check(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost), "D2H y1");
    check(cudaMemcpy(y2.data(), dy2, y2.size() * 4, cudaMemcpyDeviceToHost), "D2H y2");
    for (void* p : {d1, d2, dx, dy1, dy2}) (void)cudaFree(p);
    int bad1 = 0, bad2 = 0, canary_bad = 0;
    for (int r = 0; r < rows1; ++r) {
        const float want = ref_row(&h1[(size_t)r * cols], hx.data(), cols);
        uint32_t wb;
        std::memcpy(&wb, &want, 4);
        bad1 += wb != y1[r];
    }
    for (int r = 0; r < rows2; ++r) {
        const float want = ref_row(&h2[(size_t)r * cols], hx.data(), cols);
        uint32_t wb;
        std::memcpy(&wb, &want, 4);
        bad2 += wb != y2[r];
    }
    for (int i = 0; i < kGuard; ++i) canary_bad += (y1[(size_t)rows1 + i] != kCanary) + (y2[(size_t)rows2 + i] != kCanary);
    ++g_checks;
    if (bad1 || bad2 || canary_bad) {
        ++g_failures;
        std::printf("FAIL pair %s rows=%d+%d cols=%d w2_off=%d: %d / %d rows differ, %d canaries overwritten\n", what, rows1,
                    rows2, cols, w2_off, bad1, bad2, canary_bad);
    } else {
        std::printf("ok   pair %s rows=%d+%d cols=%d w2_off=%d\n", what, rows1, rows2, cols, w2_off);
    }
}

// launch_dense_gemv_cols with BF16 W: nc columns of x (column j at x + j * cols), output column j at
// y + j * ldy. Every column must be ref_row's value; the gaps between columns and the tail keep
// their canaries. pair: launch_dense_gemv2_cols with a second matrix of rows2 rows (its columns at
// y2 + j * ldy2).
void run_cols(int rows, int cols, int nc, int ldy, int w_off, const char* what, int rows2 = 0) {
    std::vector<uint16_t> hw((size_t)rows * cols), hw2((size_t)rows2 * cols);
    std::vector<float> hx((size_t)nc * cols);
    for (auto& v : hw) v = to_bf16(rnd_value());
    for (auto& v : hw2) v = to_bf16(rnd_value());
    for (auto& v : hx) v = rnd_value();
    std::vector<uint16_t> wbuf(w_off + hw.size() + kGuard, kNanBf16), w2buf(hw2.size() + kGuard, kNanBf16);
    std::memcpy(wbuf.data() + w_off, hw.data(), hw.size() * 2);
    std::memcpy(w2buf.data(), hw2.data(), hw2.size() * 2);
    std::vector<float> xbuf(hx.size() + kGuard, std::nanf(""));
    std::memcpy(xbuf.data(), hx.data(), hx.size() * 4);
    const int ldy2 = rows2 + 3;
    std::vector<uint32_t> ybuf((size_t)nc * ldy + kGuard, kCanary), y2buf((size_t)nc * ldy2 + kGuard, kCanary);
    void *dw = nullptr, *dw2 = nullptr, *dx = nullptr, *dy = nullptr, *dy2 = nullptr, *dq = nullptr;
    check(cudaMalloc(&dw, wbuf.size() * 2), "malloc w");
    check(cudaMalloc(&dw2, w2buf.size() * 2), "malloc w2");
    check(cudaMalloc(&dx, xbuf.size() * 4), "malloc x");
    check(cudaMalloc(&dy, ybuf.size() * 4), "malloc y");
    check(cudaMalloc(&dy2, y2buf.size() * 4), "malloc y2");
    check(cudaMalloc(&dq, 16), "malloc xq");
    check(cudaMemcpy(dw, wbuf.data(), wbuf.size() * 2, cudaMemcpyHostToDevice), "H2D w");
    check(cudaMemcpy(dw2, w2buf.data(), w2buf.size() * 2, cudaMemcpyHostToDevice), "H2D w2");
    check(cudaMemcpy(dx, xbuf.data(), xbuf.size() * 4, cudaMemcpyHostToDevice), "H2D x");
    check(cudaMemcpy(dy, ybuf.data(), ybuf.size() * 4, cudaMemcpyHostToDevice), "H2D y");
    check(cudaMemcpy(dy2, y2buf.data(), y2buf.size() * 4, cudaMemcpyHostToDevice), "H2D y2");
    const DenseW W{static_cast<uint16_t*>(dw) + w_off, nt::GGMLType::BF16};
    if (rows2 > 0)
        launch_dense_gemv2_cols(W, static_cast<float*>(dy), rows, ldy, DenseW{dw2, nt::GGMLType::BF16},
                                static_cast<float*>(dy2), rows2, ldy2, static_cast<float*>(dx), dq, cols, nc, nullptr);
    else
        launch_dense_gemv_cols(W, static_cast<float*>(dx), nullptr, static_cast<float*>(dy), rows, cols, nc, nullptr, ldy);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    check(cudaMemcpy(ybuf.data(), dy, ybuf.size() * 4, cudaMemcpyDeviceToHost), "D2H y");
    check(cudaMemcpy(y2buf.data(), dy2, y2buf.size() * 4, cudaMemcpyDeviceToHost), "D2H y2");
    for (void* p : {dw, dw2, dx, dy, dy2, dq}) (void)cudaFree(p);
    int bad = 0, canary_bad = 0, first = -1;
    auto cmp = [&](const std::vector<uint16_t>& w, const std::vector<uint32_t>& y, int nr, int ld) {
        for (int j = 0; j < nc; ++j) {
            for (int r = 0; r < nr; ++r) {
                const float want = ref_row(&w[(size_t)r * cols], &hx[(size_t)j * cols], cols);
                uint32_t wb;
                std::memcpy(&wb, &want, 4);
                if (wb != y[(size_t)j * ld + r]) {
                    if (first < 0) first = j * nr + r;
                    ++bad;
                }
            }
            for (int r = nr; r < ld; ++r) canary_bad += y[(size_t)j * ld + r] != kCanary;
        }
        for (int i = 0; i < kGuard; ++i) canary_bad += y[(size_t)nc * ld + i] != kCanary;
    };
    cmp(hw, ybuf, rows, ldy);
    if (rows2 > 0) cmp(hw2, y2buf, rows2, ldy2);
    ++g_checks;
    if (bad || canary_bad) {
        ++g_failures;
        std::printf("FAIL cols %s rows=%d(+%d) cols=%d nc=%d ldy=%d w_off=%d: %d values differ (first %d), %d canaries "
                    "overwritten\n",
                    what, rows, rows2, cols, nc, ldy, w_off, bad, first, canary_bad);
    } else {
        std::printf("ok   cols %s rows=%d(+%d) cols=%d nc=%d ldy=%d w_off=%d\n", what, rows, rows2, cols, nc, ldy, w_off);
    }
}

// launch_f32_gemv_cols: nc columns, output column j at y + j * ldy; every column ref_row_f32's value,
// the gaps and the tail keep their canaries, x carries a NaN guard after its last column.
void run_cols_f32(int rows, int cols, int nc, int ldy, int w_off, const char* what) {
    std::vector<float> hw((size_t)rows * cols), hx((size_t)nc * cols);
    for (auto& v : hw) v = rnd_value();
    for (auto& v : hx) v = rnd_value();
    std::vector<float> wbuf(w_off + hw.size() + kGuard, std::nanf("")), xbuf(hx.size() + kGuard, std::nanf(""));
    std::memcpy(wbuf.data() + w_off, hw.data(), hw.size() * 4);
    std::memcpy(xbuf.data(), hx.data(), hx.size() * 4);
    std::vector<uint32_t> ybuf((size_t)nc * ldy + kGuard, kCanary);
    void *dw = nullptr, *dx = nullptr, *dy = nullptr;
    check(cudaMalloc(&dw, wbuf.size() * 4), "malloc w");
    check(cudaMalloc(&dx, xbuf.size() * 4), "malloc x");
    check(cudaMalloc(&dy, ybuf.size() * 4), "malloc y");
    check(cudaMemcpy(dw, wbuf.data(), wbuf.size() * 4, cudaMemcpyHostToDevice), "H2D w");
    check(cudaMemcpy(dx, xbuf.data(), xbuf.size() * 4, cudaMemcpyHostToDevice), "H2D x");
    check(cudaMemcpy(dy, ybuf.data(), ybuf.size() * 4, cudaMemcpyHostToDevice), "H2D y");
    launch_f32_gemv_cols(static_cast<float*>(dw) + w_off, static_cast<float*>(dx), static_cast<float*>(dy), rows, cols,
                         nc, ldy, nullptr);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    check(cudaMemcpy(ybuf.data(), dy, ybuf.size() * 4, cudaMemcpyDeviceToHost), "D2H y");
    for (void* p : {dw, dx, dy}) (void)cudaFree(p);
    int bad = 0, canary_bad = 0;
    for (int j = 0; j < nc; ++j) {
        for (int r = 0; r < rows; ++r) {
            const float want = ref_row_f32(&hw[(size_t)r * cols], &hx[(size_t)j * cols], cols);
            uint32_t wb;
            std::memcpy(&wb, &want, 4);
            bad += wb != ybuf[(size_t)j * ldy + r];
        }
        for (int r = rows; r < ldy; ++r) canary_bad += ybuf[(size_t)j * ldy + r] != kCanary;
    }
    for (int i = 0; i < kGuard; ++i) canary_bad += ybuf[(size_t)nc * ldy + i] != kCanary;
    ++g_checks;
    if (bad || canary_bad) {
        ++g_failures;
        std::printf("FAIL cols f32 %s rows=%d cols=%d nc=%d ldy=%d w_off=%d: %d values differ, %d canaries overwritten\n",
                    what, rows, cols, nc, ldy, w_off, bad, canary_bad);
    } else {
        std::printf("ok   cols f32 %s rows=%d cols=%d nc=%d ldy=%d w_off=%d\n", what, rows, cols, nc, ldy, w_off);
    }
}

// S3 format (Q2_0: 64 weights per 18-byte block, fp16 d then 2-bit codes): launch_dense_gemv_cols
// (one q8_1 prepare of nc columns, strided or not) against launch_dense_gemv per column.
void run_cols_q2(int rows, int cols, int nc, int ldy, const char* what) {
    const nt::GGMLType q2 = static_cast<nt::GGMLType>(42);
    const size_t row_bytes = (size_t)cols / 64 * 18;
    std::vector<uint8_t> hw((size_t)rows * row_bytes);
    for (size_t b = 0; b < hw.size(); b += 18) {
        const uint16_t d = (uint16_t)(0x2000 + next_u64() % 0x0C00);   // positive normal fp16 scales
        std::memcpy(&hw[b], &d, 2);
        for (int i = 2; i < 18; ++i) hw[b + i] = (uint8_t)next_u64();
    }
    std::vector<float> hx((size_t)nc * cols);
    for (auto& v : hx) v = rnd_value();
    std::vector<uint32_t> ybuf((size_t)nc * ldy + kGuard, kCanary), yref((size_t)nc * rows, 0);
    void *dw = nullptr, *dx = nullptr, *dy = nullptr, *dr = nullptr, *dq = nullptr, *dq1 = nullptr;
    check(cudaMalloc(&dw, hw.size()), "malloc w");
    check(cudaMalloc(&dx, hx.size() * 4), "malloc x");
    check(cudaMalloc(&dy, ybuf.size() * 4), "malloc y");
    check(cudaMalloc(&dr, yref.size() * 4), "malloc yref");
    check(cudaMalloc(&dq, (size_t)nc * dense_xq_bytes(cols)), "malloc xq");
    check(cudaMalloc(&dq1, dense_xq_bytes(cols)), "malloc xq1");
    check(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "H2D w");
    check(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "H2D x");
    check(cudaMemcpy(dy, ybuf.data(), ybuf.size() * 4, cudaMemcpyHostToDevice), "H2D y");
    ActQ8Ctx act;   // default mode: only the q8_1 scratch
    act.xq = dq1;
    for (int j = 0; j < nc; ++j)
        launch_dense_gemv(DenseW{dw, q2}, static_cast<float*>(dx) + (size_t)j * cols, static_cast<float*>(dr) + (size_t)j * rows,
                          rows, cols, &act, nullptr);
    launch_dense_prepare_cols(q2, static_cast<float*>(dx), cols, nc, dq, nullptr);
    launch_dense_gemv_cols(DenseW{dw, q2}, static_cast<float*>(dx), dq, static_cast<float*>(dy), rows, cols, nc, nullptr, ldy);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    check(cudaMemcpy(ybuf.data(), dy, ybuf.size() * 4, cudaMemcpyDeviceToHost), "D2H y");
    check(cudaMemcpy(yref.data(), dr, yref.size() * 4, cudaMemcpyDeviceToHost), "D2H yref");
    for (void* p : {dw, dx, dy, dr, dq, dq1}) (void)cudaFree(p);
    int bad = 0, canary_bad = 0;
    for (int j = 0; j < nc; ++j) {
        for (int r = 0; r < rows; ++r) bad += ybuf[(size_t)j * ldy + r] != yref[(size_t)j * rows + r];
        for (int r = rows; r < ldy; ++r) canary_bad += ybuf[(size_t)j * ldy + r] != kCanary;
    }
    for (int i = 0; i < kGuard; ++i) canary_bad += ybuf[(size_t)nc * ldy + i] != kCanary;
    ++g_checks;
    if (bad || canary_bad) {
        ++g_failures;
        std::printf("FAIL cols q2_0 %s rows=%d cols=%d nc=%d ldy=%d: %d values differ, %d canaries overwritten\n", what,
                    rows, cols, nc, ldy, bad, canary_bad);
    } else {
        std::printf("ok   cols q2_0 %s rows=%d cols=%d nc=%d ldy=%d\n", what, rows, cols, nc, ldy);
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
        // two matrices on one x (launch_dense_gemv2)
        run_pair(3, 2, 96, 0, "tiny, rows1 odd");
        run_pair(321, 4, 10240, 0, "hc down + inject, rows1 odd");
        run_pair(320, 4, 10240, 0, "hc down 320 + inject 4 x 10240");
        run_pair(2048, 4, 64, 0, "fallback: rows1 >= 2048");
        run_pair(320, 4, 1024, 1, "fallback: W2 misaligned");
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
        // verify-window columns (Q7d): small first, then the model's shapes, every NC 1..8
        for (int nc = 1; nc <= 8; ++nc) run_cols(3, 96, nc, 3, 0, "tiny");
        for (int nc = 2; nc <= 8; ++nc) run_cols(2049, 544, nc, 2049, 0, "four-row block, chunk + 32");
        for (int nc = 2; nc <= 8; ++nc) run_cols(7, 1056, nc, 9, 0, "two-row block, strided");
        run_cols(320, 10240, 5, 324, 0, "hc down 320 x 10240, li stride");
        run_cols(10240, 320, 5, 10240, 0, "hc up 10240 x 320");
        run_cols(10240, 2560, 4, 10240, 0, "PLE key 10240 x 2560");
        run_cols(48, 2560, 3, 48, 0, "ssm alpha 48 x 2560");
        run_cols(9, 1024, 4, 11, 1, "fallback W+2B, strided");
        for (int nc = 2; nc <= 5; ++nc) run_cols(320, 10240, nc, 324, 0, "pair hc down + inject", 4);
        run_cols(3, 96, 2, 3, 0, "pair tiny", 2);
        run_cols(2048, 64, 3, 2050, 0, "pair fallback rows1 >= 2048", 4);
        run_cols_q2(5, 128, 1, 5, "tiny");
        for (int nc = 2; nc <= 8; ++nc) run_cols_q2(37, 2560, nc, 37, "contiguous");
        run_cols_q2(320, 2560, 5, 324, "strided");
        run_cols_q2(2560, 6144, 5, 2560, "ssm_out-like 2560 x 6144");
        for (int nc = 1; nc <= 8; ++nc) run_cols_f32(3, 1028, nc, 5, 0, "tiny, strided, partial lane tail");
        for (int nc = 2; nc <= 5; ++nc) run_cols_f32(512, 2560, nc, 512, 0, "router 512 x 2560");
        run_cols_f32(1, 2560, 5, 1, 0, "shared gate 1 x 2560");
        run_cols_f32(128, 2560, 4, 128, 0, "indexer k 128 x 2560");
        run_cols_f32(2049, 516, 3, 2051, 0, "four-row block, strided");
        run_cols_f32(9, 1030, 3, 9, 0, "fallback cols % 4");
        run_cols_f32(256, 2560, 4, 256, 1, "fallback W+4B");
    } catch (const std::exception& e) {
        std::printf("FAIL: exception: %s\n", e.what());
        return 1;
    }
    std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
}

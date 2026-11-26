// y6 scratch: IQ4_XS GEMV (U, R) sweep at the decode shapes (rows x cols), rotating over > 384 MB of weight copies.
// U and R must not change bits: every variant's y is compared bitwise with U=1 R=1.
#include "quant/gpu/gemv.cu"
#include <cstdio>
#include <vector>
#include <cstring>
#include <chrono>
using namespace nt::quant;
template<int U, int R>
static void run(const void* W, const void* xq, float* y, int rows, int cols, hipStream_t s) {
    gemv_launch<FmtIQ4_XS, U, R>(W, xq, y, rows, cols, 1, s);
}
typedef void (*Fn)(const void*, const void*, float*, int, int, hipStream_t);
int main() {
    const int shapes[][2] = {{2560, 4096}, {10240, 2560}, {6144, 2560}, {12288, 2560}, {640, 2560}, {512, 2560}};
    struct V { const char* n; Fn f; } vs[] = {{"U1R1", run<1, 1>}, {"U2R1", run<2, 1>}, {"U3R1", run<3, 1>}, {"U4R1", run<4, 1>},
                                              {"U1R2", run<1, 2>}, {"U2R2", run<2, 2>}};
    const int NV = sizeof(vs) / sizeof(vs[0]);
    hipStream_t s; hipStreamCreate(&s);
    for (auto& sh : shapes) {
        const int rows = sh[0], cols = sh[1];
        const size_t bs = 136, nbx = cols / 256, wbytes = (size_t)rows * nbx * bs;
        const int copies = (int)std::max<size_t>(2, (384u << 20) / wbytes);
        std::vector<uint8_t> h(wbytes);
        uint64_t z = 0x9E3779B97F4A7C15ull;
        for (size_t i = 0; i < wbytes; ++i) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; h[i] = (uint8_t)z; }
        for (size_t b = 0; b < (size_t)rows * nbx; ++b) { h[b * bs] = 0x00; h[b * bs + 1] = 0x20; }   // d = fp16 0x2000 (small, finite)
        uint8_t* dw; hipMalloc(&dw, wbytes * copies);
        for (int c = 0; c < copies; ++c) hipMemcpy(dw + c * wbytes, h.data(), wbytes, hipMemcpyHostToDevice);
        std::vector<float> x(cols);
        for (int i = 0; i < cols; ++i) x[i] = (float)((i * 37) % 101 - 50) / 25.0f;
        float* dx; hipMalloc(&dx, cols * 4); hipMemcpy(dx, x.data(), cols * 4, hipMemcpyHostToDevice);
        void* dq; hipMalloc(&dq, cols / 32 * 36 + 64);
        quantize_q8_1(dx, dq, cols, 1, s);
        float* dy; hipMalloc(&dy, rows * 4 * NV);
        std::vector<std::vector<float>> ys(NV, std::vector<float>(rows));
        double best[16];
        for (int v = 0; v < NV; ++v) {
            vs[v].f(dw, dq, dy + v * rows, rows, cols, s);
            hipStreamSynchronize(s);
            hipMemcpy(ys[v].data(), dy + v * rows, rows * 4, hipMemcpyDeviceToHost);
        }
        // warm-up 1 s, then 5 interleaved rounds of 200 launches each per variant; median per variant
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.0; ++it)
            vs[it % NV].f(dw + (it % copies) * wbytes, dq, dy, rows, cols, s);
        hipStreamSynchronize(s);
        std::vector<std::vector<double>> tt(NV);
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        for (int round = 0; round < 5; ++round)
            for (int v = 0; v < NV; ++v) {
                hipEventRecord(e0, s);
                for (int k = 0; k < 200; ++k) vs[v].f(dw + (k % copies) * wbytes, dq, dy, rows, cols, s);
                hipEventRecord(e1, s); hipEventSynchronize(e1);
                float ms; hipEventElapsedTime(&ms, e0, e1);
                tt[v].push_back(ms * 1e3 / 200);
            }
        printf("rows %5d cols %5d (%.2f MB, %d copies):", rows, cols, wbytes / 1e6, copies);
        for (int v = 0; v < NV; ++v) {
            std::sort(tt[v].begin(), tt[v].end());
            best[v] = tt[v][2];
            const bool same = std::memcmp(ys[v].data(), ys[0].data(), rows * 4) == 0;
            printf("  %s %.2f us%s", vs[v].n, best[v], same ? "" : " (BITS DIFFER)");
        }
        printf("\n");
        hipFree(dw); hipFree(dx); hipFree(dq); hipFree(dy);
    }
    return 0;
}

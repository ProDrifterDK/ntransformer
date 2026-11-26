// qwen4exp layer-major ubatch prefill: options and the FP16 / F32 GEMM over token rows. Owner: Q8a.
// The per-chunk orchestration is the template in q4x_prefill.h (it runs on the engine's state).

#include "q4x_prefill.h"

#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include <hipblas/hipblas.h>
#else
#include <cublas_v2.h>
#endif

#include <cstdlib>

namespace nt::q4x {

namespace {

long env_long(const char* name, long fallback, long lo, long hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const long d = std::strtol(v, &end, 10);
    if (end == v || *end || d < lo || d > hi) {
        fprintf(stderr, "qwen4exp: ignoring %s=%s (want %ld..%ld)\n", name, v, lo, hi);
        return fallback;
    }
    return d;
}

#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
using BlasHandle = hipblasHandle_t;
inline bool blas_ok(hipblasStatus_t st) { return st == HIPBLAS_STATUS_SUCCESS; }
#else
using BlasHandle = cublasHandle_t;
inline bool blas_ok(cublasStatus_t st) { return st == CUBLAS_STATUS_SUCCESS; }
#endif

void need(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("qwen4exp prefill: ") + what);
}

} // namespace

PrefillOptions PrefillOptions::from_env() {
    PrefillOptions o;
    o.on = env_long("Q4X_PREFILL", 1, 0, 1) != 0;
    o.ring_bytes = (size_t)env_long("Q4X_PREFILL_RING_MB", (long)(o.ring_bytes >> 20), 0, 1 << 20) << 20;
    if (const char* v = std::getenv("Q4X_PREFILL_CPU_SHARE"); v && *v) {
        char* end = nullptr;
        const double d = std::strtod(v, &end);
        if (end == v || *end || !(d >= 0.0 && d <= 1.0))
            fprintf(stderr, "qwen4exp: ignoring Q4X_PREFILL_CPU_SHARE=%s (want 0..1)\n", v);
        else
            o.cpu_share = d;
    }
    o.exact = env_long("Q4X_PREFILL_EXACT", 0, 0, 1) != 0;
    o.q8 = env_long("Q4X_PREFILL_Q8", 1, 0, 1) != 0;
    if (o.exact) o.cpu_share = 0.0;   // the share's lanes follow the chunk's routing counts
    if (const char* v = std::getenv("Q4X_PREFILL_SCORES"); v && *v) o.scores_path = v;
    if (const char* v = std::getenv("Q4X_PREFILL_DUMP"); v && *v) o.dump_dir = v;
    if (const char* v = std::getenv("Q4X_PREFILL_MOE"); v && *v) {
        if (std::string(v) == "gemv" || std::string(v) == "f16")
            o.moe_gemv = std::string(v) == "gemv";
        else
            fprintf(stderr, "qwen4exp: ignoring Q4X_PREFILL_MOE=%s (want gemv or f16)\n", v);
    }
    o.predict = env_long("Q4X_PREFILL_PREDICT", 1, 0, 1) != 0;
    o.predict_min = (int)env_long("Q4X_PREFILL_PREDICT_MIN", o.predict_min, 1, 1 << 20);
    o.keep_tokens = (int)env_long("Q4X_PREFILL_KEEP_TOKENS", o.keep_tokens, 0, 1 << 20);
    o.admit = env_long("Q4X_PREFILL_ADMIT", 0, 0, 1) != 0;
    o.cancel = env_long("Q4X_PREFILL_CANCEL", 1, 0, 1) != 0;
    return o;
}

void prefill_dump_scores(const std::string& path, int layer, int p0, int T, int64_t stride, const float* scores,
                         cudaStream_t s) {
    std::vector<float> h((size_t)T * stride);
    need(cudaMemcpyAsync(h.data(), scores, h.size() * sizeof(float), cudaMemcpyDeviceToHost, s) == cudaSuccess,
         "scores D2H");
    need(cudaStreamSynchronize(s) == cudaSuccess, "scores sync");
    const int32_t hdr[4] = {layer, p0, T, (int32_t)stride};
    FILE* f = fopen(path.c_str(), "ab");
    need(f != nullptr, "cannot open Q4X_PREFILL_SCORES");
    const bool ok = fwrite(hdr, sizeof hdr, 1, f) == 1 && fwrite(h.data(), sizeof(float), h.size(), f) == h.size();
    need(fclose(f) == 0 && ok, "short write to Q4X_PREFILL_SCORES");
}

void prefill_dump_rows(const std::string& dir, const char* name, int layer, int occ, const float* dev, size_t n,
                       cudaStream_t s) {
    std::vector<float> h(n);
    need(cudaMemcpyAsync(h.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost, s) == cudaSuccess, "dump D2H");
    need(cudaStreamSynchronize(s) == cudaSuccess, "dump sync");
    prefill_dump_host(dir, name, layer, occ, h.data(), n);
}

void prefill_dump_host(const std::string& dir, const char* name, int layer, int occ, const float* h, size_t n) {
    std::string key = name;
    if (layer >= 0) key += "-" + std::to_string(layer);
    if (occ > 0) key += ".dup" + std::to_string(occ);
    FILE* f = fopen((dir + "/" + key + ".bin").c_str(), "ab");
    need(f != nullptr, "cannot open a Q4X_PREFILL_DUMP file");
    const bool ok = fwrite(h, sizeof(float), n, f) == n;
    need(fclose(f) == 0 && ok, "short write to Q4X_PREFILL_DUMP");
}

PrefillGemm::PrefillGemm(cudaStream_t s, __half* wh, size_t wh_n, __half* xh, size_t xh_n, int tile, void* xpad,
                         size_t xpad_bytes, float* ypad, size_t ypad_n)
    : s_(s), wh_(wh), xh_(xh), wh_n_(wh_n), xh_n_(xh_n), tile_(tile), xpad_(xpad), xpad_bytes_(xpad_bytes),
      ypad_(ypad), ypad_n_(ypad_n) {
    need(tile <= 0 || (xpad && ypad), "exact GEMM tile without scratch");
    BlasHandle h{};
#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    need(blas_ok(hipblasCreate(&h)), "hipblasCreate");
    need(blas_ok(hipblasSetStream(h, s)), "hipblasSetStream");
    // Repeatable bits: no split-K kernels that accumulate with atomics (rocBLAS allows them by default).
    need(blas_ok(hipblasSetAtomicsMode(h, HIPBLAS_ATOMICS_NOT_ALLOWED)), "hipblasSetAtomicsMode");
#else
    need(blas_ok(cublasCreate(&h)), "cublasCreate");
    need(blas_ok(cublasSetStream(h, s)), "cublasSetStream");
    need(blas_ok(cublasSetAtomicsMode(h, CUBLAS_ATOMICS_NOT_ALLOWED)), "cublasSetAtomicsMode");
#endif
    h_ = h;
}

PrefillGemm::~PrefillGemm() {
    if (!h_) return;
#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    (void)hipblasDestroy(static_cast<BlasHandle>(h_));
#else
    (void)cublasDestroy(static_cast<BlasHandle>(h_));
#endif
}

// Exact mode: calls of exactly tile_ tokens, so the library's kernel choice (by shape) and thus a
// token's bits do not depend on the chunk. Full tiles read x and write y in place; a partial last
// tile copies its n input rows into xpad (the rest of the tile is stale and only feeds output columns
// that are dropped) and copies n output rows back from ypad (same ldy, so the same call).
template <class X, class Call>
void PrefillGemm::tiled(const X* x, float* y, int rows, int cols, int T, int ldy, Call call) {
    for (int t0 = 0; t0 < T; t0 += tile_) {
        const int n = std::min(tile_, T - t0);
        const X* xt = x + (size_t)t0 * cols;
        if (n == tile_) {
            call(xt, y + (size_t)t0 * ldy);
            continue;
        }
        need((size_t)tile_ * cols * sizeof(X) <= xpad_bytes_, "exact GEMM input wider than its scratch");
        need((size_t)tile_ * ldy <= ypad_n_, "exact GEMM output wider than its scratch");
        need(cudaMemcpyAsync(xpad_, xt, (size_t)n * cols * sizeof(X), cudaMemcpyDeviceToDevice, s_) == cudaSuccess,
             "exact GEMM input copy");
        call(static_cast<const X*>(xpad_), ypad_);
#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
        const bool ok = hipMemcpy2DAsync(y + (size_t)t0 * ldy, (size_t)ldy * sizeof(float), ypad_, (size_t)ldy * sizeof(float),
                                         (size_t)rows * sizeof(float), (size_t)n, hipMemcpyDeviceToDevice, s_) == hipSuccess;
#else
        const bool ok = cudaMemcpy2DAsync(y + (size_t)t0 * ldy, (size_t)ldy * sizeof(float), ypad_, (size_t)ldy * sizeof(float),
                                          (size_t)rows * sizeof(float), (size_t)n, cudaMemcpyDeviceToDevice, s_) == cudaSuccess;
#endif
        need(ok, "exact GEMM output copy");
    }
}

void PrefillGemm::f16(const __half* W, const __half* x, float* y, int rows, int cols, int T, int ldy) {
    if (T <= 0) return;
    need(W && x && y && rows > 0 && cols > 0, "f16 GEMM arguments");
    if (ldy <= 0) ldy = rows;
    need(ldy >= rows, "f16 GEMM ldy < rows");
    if (tile_ <= 0) return f16_call(W, x, y, rows, cols, T, ldy);
    tiled(x, y, rows, cols, T, ldy, [&](const __half* xt, float* yt) { f16_call(W, xt, yt, rows, cols, tile_, ldy); });
}

void PrefillGemm::f32(const float* W, const float* x, float* y, int rows, int cols, int T, int ldy) {
    if (T <= 0) return;
    need(W && x && y && rows > 0 && cols > 0, "f32 GEMM arguments");
    if (ldy <= 0) ldy = rows;
    need(ldy >= rows, "f32 GEMM ldy < rows");
    if (tile_ <= 0) return f32_call(W, x, y, rows, cols, T, ldy);
    tiled(x, y, rows, cols, T, ldy, [&](const float* xt, float* yt) { f32_call(W, xt, yt, rows, cols, tile_, ldy); });
}

// C (column-major rows x T, ldc = ldy) = op_T(A: W viewed column-major cols x rows) * B (cols x T):
// the convention test_blas_gemm checks bitwise (B4).
void PrefillGemm::f16_call(const __half* W, const __half* x, float* y, int rows, int cols, int T, int ldy) {
    const float alpha = 1.0f, beta = 0.0f;
    BlasHandle h = static_cast<BlasHandle>(h_);
#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    need(blas_ok(hipblasGemmEx(h, HIPBLAS_OP_T, HIPBLAS_OP_N, rows, T, cols, &alpha, W, HIP_R_16F, cols, x, HIP_R_16F,
                               cols, &beta, y, HIP_R_32F, ldy, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT)),
         "hipblasGemmEx");
#else
    need(blas_ok(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &alpha, W, CUDA_R_16F, cols, x, CUDA_R_16F,
                              cols, &beta, y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)),
         "cublasGemmEx");
#endif
}

void PrefillGemm::f32_call(const float* W, const float* x, float* y, int rows, int cols, int T, int ldy) {
    const float alpha = 1.0f, beta = 0.0f;
    BlasHandle h = static_cast<BlasHandle>(h_);
#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    need(blas_ok(hipblasSgemm(h, HIPBLAS_OP_T, HIPBLAS_OP_N, rows, T, cols, &alpha, W, cols, x, cols, &beta, y, ldy)),
         "hipblasSgemm");
#else
    need(blas_ok(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, T, cols, &alpha, W, cols, x, cols, &beta, y, ldy)),
         "cublasSgemm");
#endif
}

void PrefillGemm::dense(const DenseW& W, const float* x, float* y, int rows, int cols, int T, int ldy) {
    if (T <= 0) return;
    need((size_t)rows * cols <= wh_n_, "dense weight larger than the FP16 scratch");
    need((size_t)T * cols <= xh_n_, "activation rows larger than the FP16 scratch");
    launch_prefill_dequant_f16(W.type, W.w, (int64_t)rows * cols, wh_, s_);
    launch_prefill_to_f16(x, xh_, (size_t)T * cols, s_);
    f16(wh_, xh_, y, rows, cols, T, ldy);
}

} // namespace nt::q4x

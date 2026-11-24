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
    return o;
}

PrefillGemm::PrefillGemm(cudaStream_t s, __half* wh, size_t wh_n, __half* xh, size_t xh_n)
    : s_(s), wh_(wh), xh_(xh), wh_n_(wh_n), xh_n_(xh_n) {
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

// C (column-major rows x T, ldc = ldy) = op_T(A: W viewed column-major cols x rows) * B (cols x T):
// the convention test_blas_gemm checks bitwise (B4).
void PrefillGemm::f16(const __half* W, const __half* x, float* y, int rows, int cols, int T, int ldy) {
    if (T <= 0) return;
    need(W && x && y && rows > 0 && cols > 0, "f16 GEMM arguments");
    if (ldy <= 0) ldy = rows;
    need(ldy >= rows, "f16 GEMM ldy < rows");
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

void PrefillGemm::f32(const float* W, const float* x, float* y, int rows, int cols, int T, int ldy) {
    if (T <= 0) return;
    need(W && x && y && rows > 0 && cols > 0, "f32 GEMM arguments");
    if (ldy <= 0) ldy = rows;
    need(ldy >= rows, "f32 GEMM ldy < rows");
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

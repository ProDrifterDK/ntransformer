// hipBLAS/cuBLAS link check (DESIGN-v2b 6, task S0). The FP16 prefill path (Q8a) dequantizes into a ring
// slot and calls the vendor GEMM directly; this test proves the link and the call convention it will use.
//
// Failure modes this test must catch:
//   B1 the BLAS header or library is missing from the build (compile/link error, caught by the build)
//   B2 the shared library is not found at run time (the process fails to start; CTest reports it)
//   B3 the BLAS build has no kernels for this GPU (rocBLAS/Tensile code objects per arch): handle
//      creation or the GEMM returns an error
//   B4 wrong operand convention for row-major weights [m rows of k] times column-major activations
//      [k x n]: transposes, leading dimensions or m/n/k swapped give a different C
//   B5 FP16 accumulation instead of FP32: the partial sums here exceed FP16's exact range
// Check: one GemmEx with A transposed (m=64, n=48, k=96), FP16 inputs, FP32 output and compute, against a
// CPU reference. Inputs are multiples of 1/4 in [-3.75, 3.75], so every product and sum is exact in FP32
// and the comparison is bitwise. Exit 77 when no GPU is present.

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#include <hipblas/hipblas.h>
#define blasHandle_t hipblasHandle_t
#define blasCreate hipblasCreate
#define blasDestroy hipblasDestroy
#define BLAS_OK HIPBLAS_STATUS_SUCCESS
#define BLAS_OP_N HIPBLAS_OP_N
#define BLAS_OP_T HIPBLAS_OP_T
#define BLAS_GEMM_EX(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc)                                   \
    hipblasGemmEx(h, ta, tb, m, n, k, al, A, HIP_R_16F, lda, B, HIP_R_16F, ldb, be, C, HIP_R_32F, ldc,    \
                  HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT)
#else
#include <cublas_v2.h>
#define blasHandle_t cublasHandle_t
#define blasCreate cublasCreate
#define blasDestroy cublasDestroy
#define BLAS_OK CUBLAS_STATUS_SUCCESS
#define BLAS_OP_N CUBLAS_OP_N
#define BLAS_OP_T CUBLAS_OP_T
#define BLAS_GEMM_EX(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc)                                   \
    cublasGemmEx(h, ta, tb, m, n, k, al, A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb, be, C, CUDA_R_32F, ldc,  \
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int fail(const char* what, int code) {
    std::printf("FAIL: %s (%d)\n", what, code);
    return 1;
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }
    const int m = 64, n = 48, k = 96;

    // W: m rows of k (row-major, the weight layout); X: n columns of k (column-major activations).
    std::vector<float> w(size_t(m) * k), x(size_t(k) * n);
    uint32_t s = 12345;
    auto next = [&s]() {
        s = s * 1664525u + 1013904223u;
        return float(int((s >> 8) % 31u) - 15) * 0.25f;
    };
    for (float& v : w) v = next();
    for (float& v : x) v = next();
    // Bias the first output's terms to one sign so its partial sums reach ~1350, beyond FP16's exact range
    // at a 1/16 step (B5).
    for (int l = 0; l < k; ++l) {
        w[l] = 3.75f;
        x[l] = 3.75f;
    }

    std::vector<__half> wh(w.size()), xh(x.size());
    for (size_t i = 0; i < w.size(); ++i) wh[i] = __float2half(w[i]);
    for (size_t i = 0; i < x.size(); ++i) xh[i] = __float2half(x[i]);

    // C (column-major m x n): C[i + j*m] = sum_l W[i*k + l] * X[l + j*k].
    std::vector<float> ref(size_t(m) * n);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
            float acc = 0.0f;
            for (int l = 0; l < k; ++l) acc += w[size_t(i) * k + l] * x[size_t(j) * k + l];
            ref[size_t(j) * m + i] = acc;
        }

    __half *d_w = nullptr, *d_x = nullptr;
    float* d_c = nullptr;
    if (cudaMalloc(&d_w, wh.size() * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_x, xh.size() * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&d_c, ref.size() * sizeof(float)) != cudaSuccess)
        return fail("cudaMalloc", 0);
    if (cudaMemcpy(d_w, wh.data(), wh.size() * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_x, xh.data(), xh.size() * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(d_c, 0, ref.size() * sizeof(float)) != cudaSuccess)
        return fail("upload", 0);

    blasHandle_t h{};
    int st = int(blasCreate(&h));
    if (st != int(BLAS_OK)) return fail("BLAS handle creation (B3)", st);
    const float alpha = 1.0f, beta = 0.0f;
    // A = W viewed column-major as k x m (lda = k), transposed; B = X, k x n (ldb = k).
    st = int(BLAS_GEMM_EX(h, BLAS_OP_T, BLAS_OP_N, m, n, k, &alpha, d_w, k, d_x, k, &beta, d_c, m));
    if (st != int(BLAS_OK)) return fail("GemmEx F16 x F16 -> F32 (B3)", st);
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("GemmEx execution (B3)", 0);

    std::vector<float> got(ref.size());
    if (cudaMemcpy(got.data(), d_c, got.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return fail("download", 0);
    (void)blasDestroy(h);
    (void)cudaFree(d_w);
    (void)cudaFree(d_x);
    (void)cudaFree(d_c);

    int bad = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            if (bad < 5)
                std::printf("  C[%zu] (row %zu, col %zu): got %.9g, want %.9g\n", i, i % m, i / m, got[i],
                            ref[i]);
            ++bad;
        }
    }
    std::printf("gemm %dx%dx%d F16->F32: C[0] = %.9g (want %.9g), %d/%zu mismatches\n", m, n, k, got[0], ref[0],
                bad, ref.size());
    if (bad) return fail("GemmEx result differs from the CPU reference (B4/B5)", bad);
    std::printf("PASS\n");
    return 0;
}

// qwen4exp gated DeltaNet kernels K12-K17. Owner: T1.1.
// Built in ntransformer_q4x_precise (no fast math): expf, log1pf and sqrtf stay IEEE so the
// results track llama.cpp's CPU ops (DESIGN 5.3 tolerances).
//
// Kernel map (DESIGN section 4):
//   k_gdn_conv   K12 conv + SiLU + state shift, fused with K14 (per-head L2 norm of q, k).
//   k_gdn_delta  K13 gates, K15/K16 delta rule (decode is the T = 1 case of the scan),
//                fused with K17 (gated RMSNorm, sigmoid gate).
// Every token goes through the same instruction sequence whatever T and the chunking are, so
// results do not depend on ubatch boundaries.

#include "q4x_gdn.h"
#include "q4x_gemv.cuh"

#include <cstdint>

namespace nt::q4x {
namespace {

#if defined(USE_HIP) || defined(__HIP_PLATFORM_AMD__)
constexpr cudaError_t kInvalidValue = hipErrorInvalidValue;
#else
constexpr cudaError_t kInvalidValue = cudaErrorInvalidValue;
#endif

constexpr unsigned kFullMask = 0xffffffffu;

// ---------------------------------------------------------------- K12 + K14

constexpr int kConvThreads = kGdnHeadDim;          // one thread per channel of one head
constexpr int kConvTokensPerBlock = 16;            // >= kGdnConvK - 1, see the state note below
static_assert(kConvTokensPerBlock >= kGdnConvK - 1, "only token chunk 0 may read the conv state");
static_assert(kGdnConvK == 4, "the conv window below is unrolled for K = 4");

// grid (conv_dim / 128 heads, ceil(T / 16) token chunks), 128 threads. Thread c owns channel
// head * 128 + c for the chunk's tokens. Window of token t is seq[t .. t + 3] where
// seq = [state slot 0, 1, 2 | x_0, x_1, ...]; ssm_conv sums k = 0..3 in order
// (ops.cpp:9981-9988). Only chunk 0 touches the conv state: it reads the old slots first and
// writes the new ones (the last 3 raw inputs, seq[T .. T + 2]) after its own tokens, and no
// other chunk reads the state, so there is no cross-block race. kWriteState = false (verify
// window) skips that write and nothing else.
template <bool kWriteState>
__global__ void __launch_bounds__(kConvThreads)
k_gdn_conv(const float* __restrict__ qkv, int qkv_stride, const float* __restrict__ conv_w,
           float* __restrict__ conv_state, float* __restrict__ out, float* __restrict__ silu_out,
           int T, float l2_eps, int C, int k_heads) {
    const int head = blockIdx.x;
    const int c = head * kGdnHeadDim + threadIdx.x;
    const int t0 = blockIdx.y * kConvTokensPerBlock;
    const int t1 = min(T, t0 + kConvTokensPerBlock);
    const bool is_qk = head < 2 * k_heads;    // block-uniform
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    __shared__ float red[2][kConvThreads / 32];

    const float4 w = *reinterpret_cast<const float4*>(conv_w + (size_t)c * kGdnConvK);
    auto seq = [&](int i) -> float {
        return i < kGdnConvK - 1 ? conv_state[(size_t)i * C + c] : qkv[(size_t)(i - 3) * qkv_stride + c];
    };
    float a0 = seq(t0), a1 = seq(t0 + 1), a2 = seq(t0 + 2);
    const float s_old[3] = {a0, a1, a2};   // equal to the old state in chunk 0 (t0 == 0)

    for (int t = t0; t < t1; ++t) {
        const float x = qkv[(size_t)t * qkv_stride + c];
        float sumf = 0.0f;
        sumf += a0 * w.x;
        sumf += a1 * w.y;
        sumf += a2 * w.z;
        sumf += x * w.w;
        const float y = sumf / (1.0f + expf(-sumf));
        if (silu_out) silu_out[(size_t)t * C + c] = y;
        float r = y;
        if (is_qk) {
            // build_gdn_l2_norm = ggml_scale(ggml_rms_norm(x, eps / n), 1 / sqrt(n)).
            float ss = y * y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(kFullMask, ss, o);
            if (lane == 0) red[t & 1][warp] = ss;
            __syncthreads();   // red is double-buffered by token parity: one barrier per token
            const float sum = red[t & 1][0] + red[t & 1][1] + red[t & 1][2] + red[t & 1][3];
            const float mean = sum / (float)kGdnHeadDim;
            const float scale = 1.0f / sqrtf(mean + l2_eps / (float)kGdnHeadDim);
            r = (y * scale) * (1.0f / sqrtf((float)kGdnHeadDim));
        }
        out[(size_t)t * C + c] = r;
        a0 = a1;
        a1 = a2;
        a2 = x;
    }

    if (kWriteState && blockIdx.y == 0) {
#pragma unroll
        for (int i = 0; i < kGdnConvK - 1; ++i) {
            const int idx = T + i;
            conv_state[(size_t)i * C + c] =
                idx < kGdnConvK - 1 ? s_old[idx] : qkv[(size_t)(idx - 3) * qkv_stride + c];
        }
    }
}

// ---------------------------------------------------------------- K13 + K15/K16 + K17

constexpr int kDeltaWarps = 16;
constexpr int kDeltaThreads = kDeltaWarps * 32;
constexpr int kRowsPerWarp = kGdnHeadDim / kDeltaWarps;   // 8 value dims j per warp
static_assert(kGdnHeadDim == 32 * 4, "a lane holds 4 consecutive key dims i of each row");

struct DeltaParams {
    const float* qkv_conv;
    const float* beta_raw;
    const float* alpha_raw;
    int ba_stride;
    const float* dt_bias;
    const float* ssm_a;
    const float* z;
    int z_stride;
    const float* norm_w;
    float* state;
    float* out;
    float* o_raw;
    float* beta_out;
    float* g_out;
    int conv_dim;
    int key_dim;
    int value_dim;
    int k_heads;
    int v_heads;
    int T;
    float eps;
};

__device__ __forceinline__ float dot4(const float4& a, const float4& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// grid 48 (one block per v-head h), 512 threads. Warp w owns value dims j = 8w .. 8w+7; lane
// l holds S[4l .. 4l+3][j] of those 8 rows, so the whole 128 x 128 head state (64 KB) lives
// in registers across all T tokens and LDS holds only 128 B of reductions (R13). The stored
// layout is s[h][j][i] = S[i][j] (ops.cpp:11226-11227), read and written once per launch with
// coalesced float4 accesses. Per token, in the reference order (ops.cpp:11238-11271):
//   S *= exp(g); d_j = (v_j - sum_i S[i][j] k_i) * beta; S[i][j] += k_i d_j;
//   o_j = sum_i S[i][j] q_i / sqrt(128), with q and k from k-head h % 16 (tiled broadcast).
// The xor butterflies leave the same sum in every lane, so all lanes update with the same d_j.
// kWriteState = false (verify window) skips the final state store and nothing else.
template <bool kWriteState>
__global__ void __launch_bounds__(kDeltaThreads)
k_gdn_delta(DeltaParams p) {
    const int C = p.conv_dim;
    constexpr int D = kGdnHeadDim;
    const int h = blockIdx.x;
    const int kh = h % p.k_heads;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j0 = warp * kRowsPerWarp;
    __shared__ float red[2][kDeltaWarps];

    float* S = p.state + (size_t)h * D * D;
    float4 s[kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r)
        s[r] = *reinterpret_cast<const float4*>(S + (size_t)(j0 + r) * D + lane * 4);

    const float dt = p.dt_bias[h];
    const float A = p.ssm_a[h];
    // Lanes 0..7 write the outputs of rows j0 + lane.
    const int jw = j0 + (lane & (kRowsPerWarp - 1));
    const float nw = p.norm_w[jw];
    const float o_scale = 1.0f / sqrtf((float)D);

    for (int t = 0; t < p.T; ++t) {
        const float* row = p.qkv_conv + (size_t)t * C;
        const float4 q4 = *reinterpret_cast<const float4*>(row + kh * D + lane * 4);
        const float4 k4 = *reinterpret_cast<const float4*>(row + p.key_dim + kh * D + lane * 4);
        const float* v = row + 2 * p.key_dim + h * D + j0;

        // K13: beta = sigmoid(b), g = softplus(a + dt) * A (unary-ops.cpp:31, 80).
        const float b_in = p.beta_raw[(size_t)t * p.ba_stride + h];
        const float a_in = p.alpha_raw[(size_t)t * p.ba_stride + h] + dt;
        const float beta = 1.0f / (1.0f + expf(-b_in));
        const float g = ((a_in > 20.0f) ? a_in : log1pf(expf(a_in))) * A;
        const float eg = expf(g);
        if (threadIdx.x == 0) {
            if (p.beta_out) p.beta_out[(size_t)t * p.v_heads + h] = beta;
            if (p.g_out) p.g_out[(size_t)t * p.v_heads + h] = g;
        }

        float part[kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            s[r].x *= eg; s[r].y *= eg; s[r].z *= eg; s[r].w *= eg;
            part[r] = dot4(s[r], k4);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) part[r] += __shfl_xor_sync(kFullMask, part[r], o);
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            const float d = (v[r] - part[r]) * beta;
            s[r].x += k4.x * d; s[r].y += k4.y * d; s[r].z += k4.z * d; s[r].w += k4.w * d;
            part[r] = dot4(s[r], q4);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) part[r] += __shfl_xor_sync(kFullMask, part[r], o);

        // K17: rms over the 128 o_j of the head, then * norm_w * sigmoid(z) (qwen4exp.cpp:706-716).
        float ss = 0.0f;
        float oj = 0.0f;
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
            part[r] *= o_scale;
            ss += part[r] * part[r];
            if ((lane & (kRowsPerWarp - 1)) == r) oj = part[r];   // static indexing, no scratch
        }
        if (lane == 0) red[t & 1][warp] = ss;
        __syncthreads();   // double-buffered by token parity: one barrier per token
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kDeltaWarps; ++w) sum += red[t & 1][w];
        const float scale = 1.0f / sqrtf(sum / (float)D + p.eps);
        if (lane < kRowsPerWarp) {
            const size_t oi = (size_t)t * p.value_dim + (size_t)h * D + jw;
            const float zv = p.z[(size_t)t * p.z_stride + h * D + jw];
            if (p.o_raw) p.o_raw[oi] = oj;
            p.out[oi] = (oj * scale * nw) * (1.0f / (1.0f + expf(-zv)));
        }
    }

    if (kWriteState) {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r)
            *reinterpret_cast<float4*>(S + (size_t)(j0 + r) * D + lane * 4) = s[r];
    }
}

// ---------------------------------------------------------------- ggml forms (GdnConvArgs / GdnDeltaArgs::ggml)
// The llama.cpp CPU oracle's arithmetic (libggml-cpu at e6d624b9a; for d_conv = 4 its ssm_conv runs the
// scalar loop as an fma chain). Same grids and state layout as the kernels above.

// ssm_conv (sum = 0; sum = fma(s_k, w_k, sum)), ggml_silu (ggml_v_silu on 16-wide runs: the 10240 channels are
// whole runs), then for q / k build_gdn_l2_norm: rms_norm with eps / 128 (double sum in channel order,
// one thread), times 1 / sqrtf(128).
template <bool kWriteState>
__global__ void __launch_bounds__(kConvThreads)
k_gdn_conv_ggml(const float* __restrict__ qkv, int qkv_stride, const float* __restrict__ conv_w,
                float* __restrict__ conv_state, float* __restrict__ out, float* __restrict__ silu_out, int T,
                float l2_eps, int C, int k_heads) {
    Q4X_NO_CONTRACT
    const int head = blockIdx.x;
    const int c = head * kGdnHeadDim + threadIdx.x;
    const int t0 = blockIdx.y * kConvTokensPerBlock;
    const int t1 = min(T, t0 + kConvTokensPerBlock);
    const bool is_qk = head < 2 * k_heads;
    __shared__ float sq[kGdnHeadDim];
    __shared__ float s_scale;
    const float* wc = conv_w + (size_t)c * kGdnConvK;
    auto seq = [&](int i) -> float {
        return i < kGdnConvK - 1 ? conv_state[(size_t)i * C + c] : qkv[(size_t)(i - 3) * qkv_stride + c];
    };
    float a0 = seq(t0), a1 = seq(t0 + 1), a2 = seq(t0 + 2);
    const float s_old[3] = {a0, a1, a2};
    const float eps_n = __fdiv_rn(l2_eps, (float)kGdnHeadDim);
    const float inv_sqrt_n = __fdiv_rn(1.0f, sqrtf((float)kGdnHeadDim));
    for (int t = t0; t < t1; ++t) {
        const float x = qkv[(size_t)t * qkv_stride + c];
        // ssm_conv's scalar loop for d_conv = 4: sumf = fma(s_k, c_k, sumf) from 0 (vfmadd231ss)
        float sumf = __fmaf_rn(a0, wc[0], 0.0f);
        sumf = __fmaf_rn(a1, wc[1], sumf);
        sumf = __fmaf_rn(a2, wc[2], sumf);
        sumf = __fmaf_rn(x, wc[3], sumf);
        const float y = __fdiv_rn(sumf, gemv::add_rn(1.0f, gemv::expf_ggml_avx512(gemv::add_rn(0.0f, -sumf))));
        if (silu_out) silu_out[(size_t)t * C + c] = y;
        float r = y;
        if (is_qk) {
            sq[threadIdx.x] = gemv::mul_rn(y, y);
            __syncthreads();
            if (threadIdx.x == 0) {
                double sum = 0.0;
                for (int i = 0; i < kGdnHeadDim; ++i) sum = __dadd_rn(sum, (double)sq[i]);
                const float mean = (float)(sum / (double)kGdnHeadDim);
                s_scale = __fdiv_rn(1.0f, sqrtf(gemv::add_rn(mean, eps_n)));
            }
            __syncthreads();
            r = gemv::mul_rn(gemv::mul_rn(y, s_scale), inv_sqrt_n);
        }
        out[(size_t)t * C + c] = r;
        a0 = a1;
        a1 = a2;
        a2 = x;
    }
    if (kWriteState && blockIdx.y == 0) {
#pragma unroll
        for (int i = 0; i < kGdnConvK - 1; ++i) {
            const int idx = T + i;
            conv_state[(size_t)i * C + c] = idx < kGdnConvK - 1 ? s_old[idx] : qkv[(size_t)(idx - 3) * qkv_stride + c];
        }
    }
}

// ggml_vec_dot_f32 on AVX-512 for 128 entries: 64 chains q = i mod 64 (i, then i + 64, by fma), folded
// (s0 + s2) + (s1 + s3) per lane, then _mm512_reduce_add_ps.
__device__ __forceinline__ float vec_dot128_ggml(const float* a, const float* b) {
    Q4X_NO_CONTRACT
    float v[16];
#pragma unroll
    for (int p = 0; p < 16; ++p) {
        float s[4];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int i = jj * 16 + p;
            s[jj] = __fmaf_rn(a[i + 64], b[i + 64], gemv::mul_rn(a[i], b[i]));
        }
        v[p] = gemv::add_rn(gemv::add_rn(s[0], s[2]), gemv::add_rn(s[1], s[3]));
    }
#pragma unroll
    for (int p = 0; p < 8; ++p) v[p] = gemv::add_rn(v[p + 8], v[p]);
#pragma unroll
    for (int p = 0; p < 4; ++p) v[p] = gemv::add_rn(v[p + 4], v[p]);
    return gemv::add_rn(gemv::add_rn(v[0], v[2]), gemv::add_rn(v[1], v[3]));
}

// One block per v-head, thread j owns column j of S (s[h][j][i] = S[i][j], 128 registers). Per token as
// ggml_compute_forward_gated_delta_net_one_chunk (K = 1, scalar g): S *= expf(g); d_j = (v_j - S[:, j] . k)
// * beta; S[i][j] = fma(k_i, d_j, S[i][j]) (ggml_vec_mad_f32); o_j = (S[:, j] . q) * (1 / sqrtf(128)).
// Gates: beta = sigmoid(b), g = softplus(a + dt) * A with softplus = x > 20 ? x : log1pf(expf(x)) (libm).
// Output: build_norm_gated = rms_norm (double sum over j in order) * norm_w * sigmoid(z).
template <bool kWriteState>
__global__ void __launch_bounds__(kGdnHeadDim)
k_gdn_delta_ggml(DeltaParams p) {
    Q4X_NO_CONTRACT
    const int C = p.conv_dim;
    constexpr int D = kGdnHeadDim;
    const int h = blockIdx.x, kh = h % p.k_heads, j = threadIdx.x;
    __shared__ float sk[D], sqv[D], so[D];
    __shared__ float s_scale;
    float* S = p.state + (size_t)h * D * D + (size_t)j * D;
    float col[D];
#pragma unroll
    for (int i = 0; i < D; ++i) col[i] = S[i];
    const float dt = p.dt_bias[h], A = p.ssm_a[h], nw = p.norm_w[j];
    const float o_scale = __fdiv_rn(1.0f, sqrtf((float)D));
    for (int t = 0; t < p.T; ++t) {
        const float* row = p.qkv_conv + (size_t)t * C;
        __syncthreads();   // sk / sqv / so of the previous token are consumed
        sk[j] = row[p.key_dim + kh * D + j];
        sqv[j] = row[kh * D + j];
        __syncthreads();
        const float b_in = p.beta_raw[(size_t)t * p.ba_stride + h];
        const float a_in = gemv::add_rn(p.alpha_raw[(size_t)t * p.ba_stride + h], dt);
        const float beta = gemv::sigmoid_glibc(b_in);
        const float sp = a_in > 20.0f ? a_in : gemv::log1pf_glibc(gemv::expf_glibc(a_in));
        const float gg = gemv::mul_rn(sp, A);
        const float eg = gemv::expf_glibc(gg);
        if (j == 0) {
            if (p.beta_out) p.beta_out[(size_t)t * p.v_heads + h] = beta;
            if (p.g_out) p.g_out[(size_t)t * p.v_heads + h] = gg;
        }
#pragma unroll
        for (int i = 0; i < D; ++i) col[i] = gemv::mul_rn(col[i], eg);
        const float vj = row[2 * p.key_dim + h * D + j];
        const float d = gemv::mul_rn(gemv::add_rn(vj, -vec_dot128_ggml(col, sk)), beta);
#pragma unroll
        for (int i = 0; i < D; ++i) col[i] = __fmaf_rn(sk[i], d, col[i]);
        const float oj = gemv::mul_rn(vec_dot128_ggml(col, sqv), o_scale);
        so[j] = gemv::mul_rn(oj, oj);
        __syncthreads();
        if (j == 0) {
            double sum = 0.0;
            for (int i = 0; i < D; ++i) sum = __dadd_rn(sum, (double)so[i]);
            const float mean = (float)(sum / (double)D);
            s_scale = __fdiv_rn(1.0f, sqrtf(gemv::add_rn(mean, p.eps)));
        }
        __syncthreads();
        const size_t oi = (size_t)t * p.value_dim + (size_t)h * D + j;
        const float zv = p.z[(size_t)t * p.z_stride + h * D + j];
        if (p.o_raw) p.o_raw[oi] = oj;
        p.out[oi] = gemv::mul_rn(gemv::mul_rn(gemv::mul_rn(oj, s_scale), nw), gemv::sigmoid_glibc(zv));
    }
    if (kWriteState) {
#pragma unroll
        for (int i = 0; i < D; ++i) S[i] = col[i];
    }
}

bool aligned16(const void* ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0; }

} // namespace

cudaError_t launch_gdn_conv(const GdnConvArgs& a, cudaStream_t stream) {
    const GdnDims& d = a.dims;
    if (a.T < 0 || !d.valid() || !a.qkv || !a.conv_w || !a.conv_state || !a.out ||
        a.qkv_stride < d.conv_dim || !aligned16(a.conv_w))
        return kInvalidValue;
    if (a.T == 0) return cudaSuccess;
    const dim3 grid(d.conv_dim / kGdnHeadDim, (a.T + kConvTokensPerBlock - 1) / kConvTokensPerBlock);
    if (a.ggml) {
        if (a.write_state)
            k_gdn_conv_ggml<true><<<grid, kConvThreads, 0, stream>>>(a.qkv, a.qkv_stride, a.conv_w, a.conv_state,
                                                                     a.out, a.silu_out, a.T, a.eps, d.conv_dim,
                                                                     d.k_heads);
        else
            k_gdn_conv_ggml<false><<<grid, kConvThreads, 0, stream>>>(a.qkv, a.qkv_stride, a.conv_w, a.conv_state,
                                                                      a.out, a.silu_out, a.T, a.eps, d.conv_dim,
                                                                      d.k_heads);
        return cudaGetLastError();
    }
    if (a.write_state)
        k_gdn_conv<true><<<grid, kConvThreads, 0, stream>>>(a.qkv, a.qkv_stride, a.conv_w, a.conv_state, a.out,
                                                            a.silu_out, a.T, a.eps, d.conv_dim, d.k_heads);
    else
        k_gdn_conv<false><<<grid, kConvThreads, 0, stream>>>(a.qkv, a.qkv_stride, a.conv_w, a.conv_state, a.out,
                                                             a.silu_out, a.T, a.eps, d.conv_dim, d.k_heads);
    return cudaGetLastError();
}

cudaError_t launch_gdn_delta(const GdnDeltaArgs& a, cudaStream_t stream) {
    const GdnDims& d = a.dims;
    if (a.T < 0 || !d.valid() || !a.qkv_conv || !a.beta_raw || !a.alpha_raw || !a.dt_bias || !a.ssm_a || !a.z ||
        !a.norm_w || !a.state || !a.out || a.ba_stride < d.v_heads || a.z_stride < d.value_dim ||
        !aligned16(a.qkv_conv) || !aligned16(a.state))
        return kInvalidValue;
    if (a.T == 0) return cudaSuccess;
    DeltaParams p{a.qkv_conv, a.beta_raw, a.alpha_raw, a.ba_stride, a.dt_bias, a.ssm_a, a.z,
                  a.z_stride, a.norm_w, a.state, a.out, a.o_raw, a.beta_out, a.g_out,
                  d.conv_dim, d.key_dim, d.value_dim, d.k_heads, d.v_heads, a.T, a.eps};
    if (a.ggml) {
        if (a.write_state)
            k_gdn_delta_ggml<true><<<d.v_heads, kGdnHeadDim, 0, stream>>>(p);
        else
            k_gdn_delta_ggml<false><<<d.v_heads, kGdnHeadDim, 0, stream>>>(p);
        return cudaGetLastError();
    }
    if (a.write_state)
        k_gdn_delta<true><<<d.v_heads, kDeltaThreads, 0, stream>>>(p);
    else
        k_gdn_delta<false><<<d.v_heads, kDeltaThreads, 0, stream>>>(p);
    return cudaGetLastError();
}

} // namespace nt::q4x

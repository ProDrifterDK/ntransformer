// GPU expert kernels per present type pair (DESIGN-v2b 2.3). Owner: S4.
// Built in ntransformer_q4x_precise (no fast math), like the K4/K5 kernels its Q8_0 instance must match.
//
// The q8_1 instances run S3a's GEMV body (quant/gpu/gemv.cu k_gemv_q8_1: one warp per row, lane layout
// and kbx-ordered sums fixed per type, U lane iterations issued together) on the expert's rows: gate/up
// is its R = 2 form with the gate row and the up row of the same index as the two rows, down its R-row
// form; each column is one (token, expert) pair of the group. The vec_dot traits are S3a/S3b's
// (vecdot_q.cuh, vecdot_iq.cuh: llama.cpp e6d624b9a vecdotq.cuh, MIT, Copyright (c) 2023-2026 The ggml
// authors). The Q8_0 instance runs K4/K5's row helpers (q4x_gemv.cuh) per pair.

#include "expert_kernels.h"

#include "quant/gpu/gemv.h"
#include "quant/gpu/vecdot_q.cuh"
#include "quant/gpu/vecdot_iq.cuh"
#include "model/qwen4exp/q4x_gemv.cuh"

#include <stdexcept>
#include <string>

namespace nt::moe {
namespace {

using quant::BlockQ8_1;

constexpr int kWarps   = 8;
constexpr int kThreads = 32 * kWarps;

void require(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("expert kernels: ") + what);
}

enum Inst : int { kIQ2_S = 0, kIQ2_XXS = 1, kIQ1_M = 2, kQ2_0Fused = 3, kQ8F32 = 4, kQ8Avx2 = 5, kQ8Generic = 6,
                  kQ4K_Q5_1 = 7, kQ4K_Q8_0 = 8, kQ5K_Q8_0 = 9,   // srv: the Unsloth UD-Q4_K_XL file's pairs (q8_1)
                  kQ4K_Q5_K = 10, kIQ4XS_Q5_K = 11 };             // q4ks: the UD-Q4_K_S repack's pairs (q8_1)

// Column j of a group: its token and slot when both are in range, else (0, -1): computed on column 0 and not
// stored, so nothing outside the activations or the outputs is ever touched.
struct Col {
    int t, s;
};

__device__ __forceinline__ Col group_col(const ExpertGroup* g, int nc, int j, int n_tok, int n_slots) {
    if (j >= nc) return {0, -1};
    const int t = g->tok[j], s = g->slot[j];
    if (t < 0 || t >= n_tok || s < 0 || s >= n_slots) return {0, -1};
    return {t, s};
}

__device__ __forceinline__ float silu_mul(float g, float u) {
    Q4X_NO_CONTRACT
    return q4x::gemv::mul_rn(g / (1.0f + expf(-g)), u);   // K5 k_silu_glu (ggml_vec_swiglu_f32 form)
}

// ------------------------------------------------------------------ q8_1 instances ----

// h[slot][row] = silu(gate_row . x[tok]) * (up_row . x[tok]). up_off != 0: fused, up rows at gate + up_off.
// A warp computes P consecutive rows of gate and of up (R = 2 P GEMV rows sharing the q8_1 loads); a row
// past the end is computed on the last row and not stored.
template<class F, int NC, int U, int P>
__global__ void __launch_bounds__(kThreads) k_gate_up_q8_1(const ExpertGroup* __restrict__ groups,
                                                           const BlockQ8_1* __restrict__ xq, float* __restrict__ h,
                                                           int ff, int nbx, int nby, int n_tok, int n_slots,
                                                           size_t up_off) {
    NT_QUANT_NO_CONTRACT
    constexpr int tpb   = F::qi / F::vdr;
    constexpr int bstep = 32 / tpb;
    static_assert(32 % tpb == 0, "lanes per block must divide the warp");
    const ExpertGroup* g = groups + blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * P;
    if (row0 >= ff) return;   // whole warps
    const int nc = min(max(g->nc, 0), NC);
    const size_t rb = (size_t)nbx * F::bs;
    const uint8_t* up = up_off ? g->gate + up_off : g->up;
    const uint8_t* wr[2 * P];
#pragma unroll
    for (int p = 0; p < P; ++p) {
        const size_t r = (size_t)min(row0 + p, ff - 1);
        wr[2 * p] = g->gate + r * rb;
        wr[2 * p + 1] = up + r * rb;
    }
    Col col[NC];
    const BlockQ8_1* xc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        col[j] = group_col(g, nc, j, n_tok, n_slots);
        xc[j] = xq + (size_t)col[j].t * nby;
    }
    const int kqs = F::vdr * (lane % tpb);
    float acc[2 * P][NC];
#pragma unroll
    for (int r = 0; r < 2 * P; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
    for (int kb0 = lane / tpb; kb0 < nbx; kb0 += U * bstep) {
        float v[U][2 * P][NC];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kbx = min(kb0 + u * bstep, nbx - 1);
            const int kby = kbx * (F::qk / 32);
#pragma unroll
            for (int r = 0; r < 2 * P; ++r)
#pragma unroll
                for (int j = 0; j < NC; ++j) v[u][r][j] = F::vec_dot(wr[r], xc[j] + kby, kbx, kqs);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (kb0 + u * bstep < nbx) {
#pragma unroll
                for (int r = 0; r < 2 * P; ++r)
#pragma unroll
                    for (int j = 0; j < NC; ++j) acc[r][j] = quant::add_rn(acc[r][j], v[u][r][j]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2 * P; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[r][j] = quant::add_rn(acc[r][j], __shfl_xor_sync(0xffffffffu, acc[r][j], o));
        }
#pragma unroll
    for (int p = 0; p < P; ++p) {
        if (row0 + p < ff) {
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j && col[j].s >= 0)
                    h[(size_t)col[j].s * ff + row0 + p] = silu_mul(acc[2 * p][j], acc[2 * p + 1][j]);
        }
    }
}

// h blocks per column the fused-quantize down kernel holds in LDS (ff <= 1024).
constexpr int kDownQhMaxBlocks = 32;

// yd[slot][row] = down_row . h[slot], R rows per warp (a row past the end is computed on the last row and
// not stored). QH: h is f32 (hf) and every CTA first quantizes its columns to q8_1 in LDS with
// quant::quantize_q8_1's per-block arithmetic (the same expression, so the same bytes), instead of
// reading blocks a separate quantize launch wrote (hq).
template<class F, int NC, int U, int R, bool QH = false>
__global__ void __launch_bounds__(kThreads) k_down_q8_1(const ExpertGroup* __restrict__ groups,
                                                        const BlockQ8_1* __restrict__ hq, float* __restrict__ yd,
                                                        int hidden, int nbx, int nby, int n_slots,
                                                        const float* __restrict__ hf = nullptr) {
    NT_QUANT_NO_CONTRACT
    constexpr int tpb   = F::qi / F::vdr;
    constexpr int bstep = 32 / tpb;
    static_assert(32 % tpb == 0, "lanes per block must divide the warp");
    const ExpertGroup* g = groups + blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int nc = min(max(g->nc, 0), NC);
    int slot[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        // down reads column slot only, so a slot in range is valid here whatever the token
        int s = j < nc ? g->slot[j] : -1;
        if (s < 0 || s >= n_slots) s = -1;
        slot[j] = s;
    }
    const BlockQ8_1* xc[NC];
    if constexpr (QH) {
        // raw storage: __half has constructors, which nvcc refuses on a __shared__ array
        __shared__ __align__(4) unsigned char sq_raw[NC * kDownQhMaxBlocks * sizeof(BlockQ8_1)];
        BlockQ8_1 (*sq)[kDownQhMaxBlocks] = reinterpret_cast<BlockQ8_1 (*)[kDownQhMaxBlocks]>(sq_raw);
        const int ff = nby * 32;
        // warp w quantizes blocks w, w + kWarps, ... of every valid column (k_quantize_q8_1's body). The
        // loads of kQhBatch rounds go out together: one load-then-wait per round left the warp waiting
        // out the L2 latency once per block.
        constexpr int kQhBatch = 4;
        for (int i0 = threadIdx.x >> 5; i0 < NC * nby; i0 += kWarps * kQhBatch) {
            float xs[kQhBatch];
#pragma unroll
            for (int u = 0; u < kQhBatch; ++u) {
                const int i = i0 + u * kWarps;
                const int j = i / nby, b = i % nby;
                xs[u] = (i < NC * nby && slot[j] >= 0) ? hf[(size_t)slot[j] * ff + b * 32 + lane] : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < kQhBatch; ++u) {
                const int i = i0 + u * kWarps;
                if (i >= NC * nby) break;    // warp-uniform
                const int j = i / nby, b = i % nby;
                if (slot[j] < 0) continue;   // warp-uniform
                const float xi = xs[u];
                float amax = fabsf(xi);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float d = amax / 127.0f;
                const int q = amax == 0.0f ? 0 : (int)roundf(xi / d);
                int sum = q;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                sq[j][b].qs[lane] = (int8_t)q;
                if (lane == 0) {
                    sq[j][b].d = __float2half_rn(d);
                    sq[j][b].s = __float2half_rn(quant::mul_rn(d, (float)sum));
                }
            }
        }
        __syncthreads();   // before any warp leaves: every warp reads every column's blocks
#pragma unroll
        for (int j = 0; j < NC; ++j) xc[j] = sq[j];   // an invalid column is computed and not stored
    } else {
#pragma unroll
        for (int j = 0; j < NC; ++j) xc[j] = hq + (size_t)(slot[j] < 0 ? 0 : slot[j]) * nby;
    }
    const int row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * R;
    if (row0 >= hidden) return;
    const size_t rb = (size_t)nbx * F::bs;
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = g->down + (size_t)min(row0 + r, hidden - 1) * rb;
    const int kqs = F::vdr * (lane % tpb);
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
    for (int kb0 = lane / tpb; kb0 < nbx; kb0 += U * bstep) {
        float v[U][R][NC];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kbx = min(kb0 + u * bstep, nbx - 1);
            const int kby = kbx * (F::qk / 32);
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int j = 0; j < NC; ++j) v[u][r][j] = F::vec_dot(wr[r], xc[j] + kby, kbx, kqs);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (kb0 + u * bstep < nbx) {
#pragma unroll
                for (int r = 0; r < R; ++r)
#pragma unroll
                    for (int j = 0; j < NC; ++j) acc[r][j] = quant::add_rn(acc[r][j], v[u][r][j]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[r][j] = quant::add_rn(acc[r][j], __shfl_xor_sync(0xffffffffu, acc[r][j], o));
        }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r < hidden) {
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j && slot[j] >= 0) yd[(size_t)slot[j] * hidden + row0 + r] = acc[r][j];
        }
    }
}

// ------------------------------------------------------------------ Q8_0 instance ----

enum Q8Mode : int { kModeF32 = 0, kModeAvx2 = 1, kModeGeneric = 2 };

// One K4/K5 row dot for column (f32 x | qs, d) at element offset `off` (block offset off / 32).
template<int MODE>
__device__ __forceinline__ float q8_row(const uint8_t* row, const float* x, const int8_t* qs, const float* d,
                                        size_t off, int nb, int lane) {
    if constexpr (MODE == kModeF32) return q4x::gemv::q8f32_row(row, x + off, nb, lane);
    else if constexpr (MODE == kModeGeneric) return q4x::gemv::q8q8_row_generic(row, qs + off, d + (off >> 5), nb, lane);
    else return q4x::gemv::q8q8_row_avx2(row, qs + off, d + (off >> 5), nb, lane & 7);
}

// Rows per warp: 4 in the Avx2 order (8 lanes per row, K4's kTabAvx2 layout), 1 otherwise. The result of
// a row is valid in its first lane.
template<int MODE> constexpr int kQ8RowsPerWarp = MODE == kModeAvx2 ? 4 : 1;

template<int MODE>
__device__ __forceinline__ int q8_row_of(int warp_row0, int lane) {
    return MODE == kModeAvx2 ? warp_row0 + (lane >> 3) : warp_row0;
}

template<int MODE>
__device__ __forceinline__ bool q8_first_lane(int lane) {
    return MODE == kModeAvx2 ? (lane & 7) == 0 : lane == 0;
}

template<int MODE, int NC>
__global__ void __launch_bounds__(kThreads) k_gate_up_q8_0(const ExpertGroup* __restrict__ groups,
                                                           const float* __restrict__ x, const int8_t* __restrict__ qs,
                                                           const float* __restrict__ d, float* __restrict__ h, int ff,
                                                           int hidden, int n_tok, int n_slots) {
    constexpr int RPW = kQ8RowsPerWarp<MODE>;
    const ExpertGroup* g = groups + blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp_row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * RPW;
    if (warp_row0 >= ff) return;   // whole warps
    const int row = q8_row_of<MODE>(warp_row0, lane);
    const int nb = hidden >> 5;
    const size_t rb = (size_t)nb * 34u;
    const bool in = row < ff;   // Avx2: a row past the end gets nullptr (zero), as in K4
    const uint8_t* gr = in ? g->gate + (size_t)row * rb : nullptr;
    const uint8_t* ur = in ? g->up + (size_t)row * rb : nullptr;
    const int nc = min(max(g->nc, 0), NC);
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const Col c = group_col(g, nc, j, n_tok, n_slots);
        const size_t off = (size_t)c.t * hidden;
        const float gv = q8_row<MODE>(gr, x, qs, d, off, nb, lane);
        const float uv = q8_row<MODE>(ur, x, qs, d, off, nb, lane);
        if (in && c.s >= 0 && q8_first_lane<MODE>(lane)) h[(size_t)c.s * ff + row] = silu_mul(gv, uv);
    }
}

template<int MODE, int NC>
__global__ void __launch_bounds__(kThreads) k_down_q8_0(const ExpertGroup* __restrict__ groups,
                                                        const float* __restrict__ hf, const int8_t* __restrict__ qs,
                                                        const float* __restrict__ d, float* __restrict__ yd, int hidden,
                                                        int ff, int n_slots) {
    constexpr int RPW = kQ8RowsPerWarp<MODE>;
    const ExpertGroup* g = groups + blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp_row0 = (blockIdx.x * kWarps + (threadIdx.x >> 5)) * RPW;
    if (warp_row0 >= hidden) return;
    const int row = q8_row_of<MODE>(warp_row0, lane);
    const int nb = ff >> 5;
    const bool in = row < hidden;
    const uint8_t* dr = in ? g->down + (size_t)row * nb * 34u : nullptr;
    const int nc = min(max(g->nc, 0), NC);
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        int s = j < nc ? g->slot[j] : -1;
        if (s >= n_slots) s = -1;
        const float v = q8_row<MODE>(dr, hf, qs, d, (size_t)(s < 0 ? 0 : s) * ff, nb, lane);
        if (in && s >= 0 && q8_first_lane<MODE>(lane)) yd[(size_t)s * hidden + row] = v;
    }
}

// ------------------------------------------------------------------ launchers ----

int nc_bucket(int max_nc) { return max_nc <= 1 ? 1 : max_nc <= 2 ? 2 : max_nc <= 4 ? 4 : 8; }

#define NT_EXPERT_NC_SWITCH(nc, KERNEL, ...)                         \
    switch (nc_bucket(nc)) {                                         \
        case 1: KERNEL(1, __VA_ARGS__); break;                       \
        case 2: KERNEL(2, __VA_ARGS__); break;                       \
        case 4: KERNEL(4, __VA_ARGS__); break;                       \
        default: KERNEL(8, __VA_ARGS__); break;                      \
    }

// U (lane iterations batched) and P (row pairs per warp) per type, and R for down, chosen at the decode
// shape (1 token, 10 experts, weights rotated over > 512 MB, gfx1201) from interleaved medians of U 1..3 x
// P 1, 2, 4 and R 1, 2, 4, 8: IQ2_S U1 (U2/U3 10-15 % slower, P2 equal), IQ2_XXS U3, IQ1_M U3 (8 % over
// U1), down R4 (R2 within 1 %, R1 25 % slower). None of them changes bits. The q4ks pairs (Q4_K | IQ4_XS
// gate/up, Q5_K down) take the same U as their sibling types: U2, untuned here.
template<class F, int U, int P>
void gate_up_q8_1(const ExpertGroup* g, int ng, int max_nc, const void* xq, float* h, ExpertDims dims, int n_tok,
                  int n_slots, bool fused, cudaStream_t s) {
    const int nbx = dims.hidden / F::qk, nby = dims.hidden / 32;
    const size_t up_off = fused ? (size_t)dims.ff * nbx * F::bs : 0;
    const dim3 grid((unsigned)((dims.ff + kWarps * P - 1) / (kWarps * P)), (unsigned)ng);
    const BlockQ8_1* x = static_cast<const BlockQ8_1*>(xq);
#define NT_GU(NC, ...) k_gate_up_q8_1<F, NC, U, P><<<grid, kThreads, 0, s>>>(g, x, h, dims.ff, nbx, nby, n_tok, n_slots, up_off)
    NT_EXPERT_NC_SWITCH(max_nc, NT_GU, 0)
#undef NT_GU
}

template<class F, int U, int R>
void down_q8_1(const ExpertGroup* g, int ng, int max_nc, const void* hq, float* yd, ExpertDims dims, int n_slots,
               cudaStream_t s) {
    const int nbx = dims.ff / F::qk, nby = dims.ff / 32;
    const dim3 grid((unsigned)((dims.hidden + kWarps * R - 1) / (kWarps * R)), (unsigned)ng);
    const BlockQ8_1* x = static_cast<const BlockQ8_1*>(hq);
#define NT_DN(NC, ...) k_down_q8_1<F, NC, U, R><<<grid, kThreads, 0, s>>>(g, x, yd, dims.hidden, nbx, nby, n_slots)
    NT_EXPERT_NC_SWITCH(max_nc, NT_DN, 0)
#undef NT_DN
}

template<class F, int U, int R>
void down_q8_1_qh(const ExpertGroup* g, int ng, int max_nc, const float* h, float* yd, ExpertDims dims, int n_slots,
                  cudaStream_t s) {
    const int nbx = dims.ff / F::qk, nby = dims.ff / 32;
    const dim3 grid((unsigned)((dims.hidden + kWarps * R - 1) / (kWarps * R)), (unsigned)ng);
#define NT_DNQ(NC, ...) \
    k_down_q8_1<F, NC, U, R, true><<<grid, kThreads, 0, s>>>(g, nullptr, yd, dims.hidden, nbx, nby, n_slots, h)
    NT_EXPERT_NC_SWITCH(max_nc, NT_DNQ, 0)
#undef NT_DNQ
}

template<int MODE>
void gate_up_q8_0(const ExpertGroup* g, int ng, int max_nc, const ExpertActs& a, float* h, ExpertDims dims, int n_tok,
                  int n_slots, cudaStream_t s) {
    constexpr int rows_per_cta = kWarps * kQ8RowsPerWarp<MODE>;
    const dim3 grid((unsigned)((dims.ff + rows_per_cta - 1) / rows_per_cta), (unsigned)ng);
#define NT_GU8(NC, ...) k_gate_up_q8_0<MODE, NC><<<grid, kThreads, 0, s>>>(g, a.f32, a.qs, a.d, h, dims.ff, dims.hidden, n_tok, n_slots)
    NT_EXPERT_NC_SWITCH(max_nc, NT_GU8, 0)
#undef NT_GU8
}

template<int MODE>
void down_q8_0(const ExpertGroup* g, int ng, int max_nc, const ExpertActs& a, float* yd, ExpertDims dims, int n_slots,
               cudaStream_t s) {
    constexpr int rows_per_cta = kWarps * kQ8RowsPerWarp<MODE>;
    const dim3 grid((unsigned)((dims.hidden + rows_per_cta - 1) / rows_per_cta), (unsigned)ng);
#define NT_DN8(NC, ...) k_down_q8_0<MODE, NC><<<grid, kThreads, 0, s>>>(g, a.f32, a.qs, a.d, yd, dims.hidden, dims.ff, n_slots)
    NT_EXPERT_NC_SWITCH(max_nc, NT_DN8, 0)
#undef NT_DN8
}

#undef NT_EXPERT_NC_SWITCH

struct InstInfo {
    int gu_qk, gu_bs, dn_qk, dn_bs;
};

InstInfo inst_info(int id) {
    switch (id) {
        case kIQ2_S:     return {quant::FmtIQ2_S::qk, quant::FmtIQ2_S::bs, quant::FmtQ2_0::qk, quant::FmtQ2_0::bs};
        case kIQ2_XXS:   return {quant::FmtIQ2_XXS::qk, quant::FmtIQ2_XXS::bs, quant::FmtQ2_0::qk, quant::FmtQ2_0::bs};
        case kIQ1_M:     return {quant::FmtIQ1_M::qk, quant::FmtIQ1_M::bs, quant::FmtQ2_0::qk, quant::FmtQ2_0::bs};
        case kQ2_0Fused: return {quant::FmtQ2_0::qk, quant::FmtQ2_0::bs, quant::FmtQ2_0::qk, quant::FmtQ2_0::bs};
        case kQ4K_Q5_1:  return {quant::FmtQ4_K::qk, quant::FmtQ4_K::bs, quant::FmtQ5_1::qk, quant::FmtQ5_1::bs};
        case kQ4K_Q8_0:  return {quant::FmtQ4_K::qk, quant::FmtQ4_K::bs, quant::FmtQ8_0::qk, quant::FmtQ8_0::bs};
        case kQ5K_Q8_0:  return {quant::FmtQ5_K::qk, quant::FmtQ5_K::bs, quant::FmtQ8_0::qk, quant::FmtQ8_0::bs};
        case kQ4K_Q5_K:  return {quant::FmtQ4_K::qk, quant::FmtQ4_K::bs, quant::FmtQ5_K::qk, quant::FmtQ5_K::bs};
        case kIQ4XS_Q5_K: return {quant::FmtIQ4_XS::qk, quant::FmtIQ4_XS::bs, quant::FmtQ5_K::qk, quant::FmtQ5_K::bs};
        default:         return {32, 34, 32, 34};   // Q8_0
    }
}

// Shape, count and activation-form checks shared by both stages.
void check_launch(const ExpertKernels& k, int n_groups, int max_nc, const ExpertActs& a, ExpertDims dims, int n_cols,
                  int n_slots, bool gate_up) {
    require(k.ok(), "unsupported pair");
    require(n_groups >= 0, "n_groups must be >= 0");
    require(max_nc >= 1 && max_nc <= kExpertMaxCols, "max_nc must be in 1..8");
    require(n_cols >= 1 && n_slots >= 1, "activation columns and slots must be >= 1");
    const InstInfo ii = inst_info(k.id);
    require(dims.hidden > 0 && dims.ff > 0, "empty shape");
    require(dims.hidden % ii.gu_qk == 0 && dims.hidden % 32 == 0, "hidden must be a multiple of the gate/up block");
    require(dims.ff % ii.dn_qk == 0 && dims.ff % 32 == 0, "ff must be a multiple of the down block and of 32");
    switch (k.act) {
        case ExpertAct::Q8_1: require(a.q8_1 != nullptr, "q8_1 activations required"); break;
        case ExpertAct::F32:  require(a.f32 != nullptr, "f32 activations required"); break;
        default:              require(a.qs != nullptr && a.d != nullptr, "Q8_0 activations (qs, d) required"); break;
    }
    (void)gate_up;
}

} // namespace

ExpertKernels expert_kernels(GGMLType gate_up, GGMLType down, bool fused, ExpertAct act) {
    ExpertKernels k;
    k.gate_up = gate_up;
    k.down = down;
    k.fused = fused;
    k.act = act;
    if (act == ExpertAct::Q8_1 && down == quant::kGGMLTypeQ2_0) {
        if (!fused) {
            switch (gate_up) {
                case GGMLType::IQ2_S:   k.id = kIQ2_S; break;
                case GGMLType::IQ2_XXS: k.id = kIQ2_XXS; break;
                case GGMLType::IQ1_M:   k.id = kIQ1_M; break;
                default: break;
            }
        } else if (gate_up == quant::kGGMLTypeQ2_0) {
            k.id = kQ2_0Fused;
        }
    } else if (act == ExpertAct::Q8_1 && gate_up == GGMLType::Q4_K && !fused) {
        if (down == GGMLType::Q5_1) k.id = kQ4K_Q5_1;
        if (down == GGMLType::Q8_0) k.id = kQ4K_Q8_0;
        if (down == GGMLType::Q5_K) k.id = kQ4K_Q5_K;   // q4ks: UD-Q4_K_S blocks 8..39
    } else if (act == ExpertAct::Q8_1 && gate_up == GGMLType::IQ4_XS && down == GGMLType::Q5_K && !fused) {
        k.id = kIQ4XS_Q5_K;                             // q4ks: UD-Q4_K_S blocks 0..7
    } else if (act == ExpertAct::Q8_1 && gate_up == GGMLType::Q5_K && down == GGMLType::Q8_0 && !fused) {
        k.id = kQ5K_Q8_0;
    } else if (gate_up == GGMLType::Q8_0 && down == GGMLType::Q8_0 && !fused) {
        switch (act) {
            case ExpertAct::F32:       k.id = kQ8F32; break;
            case ExpertAct::Q8Avx2:    k.id = kQ8Avx2; break;
            case ExpertAct::Q8Generic: k.id = kQ8Generic; break;
            default: break;
        }
    }
    return k;
}

size_t expert_gate_up_row_bytes(const ExpertKernels& k, ExpertDims dims) {
    if (!k.ok()) return 0;
    const InstInfo ii = inst_info(k.id);
    return (size_t)(dims.hidden / ii.gu_qk) * ii.gu_bs;
}

size_t expert_down_row_bytes(const ExpertKernels& k, ExpertDims dims) {
    if (!k.ok()) return 0;
    const InstInfo ii = inst_info(k.id);
    return (size_t)(dims.ff / ii.dn_qk) * ii.dn_bs;
}

void expert_gate_up(const ExpertKernels& k, const ExpertGroup* groups, int n_groups, int max_nc,
                    const ExpertActs& x, int n_tok, float* h, int n_slots, ExpertDims dims, cudaStream_t stream) {
    check_launch(k, n_groups, max_nc, x, dims, n_tok, n_slots, true);
    require(n_groups <= 65535, "n_groups must be <= 65535");
    if (n_groups == 0) return;
    switch (k.id) {
        case kIQ2_S:     gate_up_q8_1<quant::FmtIQ2_S, 1, 1>(groups, n_groups, max_nc, x.q8_1, h, dims, n_tok, n_slots, false, stream); break;
        case kIQ2_XXS:   gate_up_q8_1<quant::FmtIQ2_XXS, 3, 1>(groups, n_groups, max_nc, x.q8_1, h, dims, n_tok, n_slots, false, stream); break;
        case kIQ1_M:     gate_up_q8_1<quant::FmtIQ1_M, 3, 1>(groups, n_groups, max_nc, x.q8_1, h, dims, n_tok, n_slots, false, stream); break;
        case kQ2_0Fused: gate_up_q8_1<quant::FmtQ2_0, 3, 1>(groups, n_groups, max_nc, x.q8_1, h, dims, n_tok, n_slots, true, stream); break;
        case kQ4K_Q5_1:
        case kQ4K_Q8_0:
        case kQ4K_Q5_K:  gate_up_q8_1<quant::FmtQ4_K, 2, 1>(groups, n_groups, max_nc, x.q8_1, h, dims, n_tok, n_slots, false, stream); break;
        case kQ5K_Q8_0:  gate_up_q8_1<quant::FmtQ5_K, 2, 1>(groups, n_groups, max_nc, x.q8_1, h, dims, n_tok, n_slots, false, stream); break;
        case kIQ4XS_Q5_K: gate_up_q8_1<quant::FmtIQ4_XS, 2, 1>(groups, n_groups, max_nc, x.q8_1, h, dims, n_tok, n_slots, false, stream); break;
        case kQ8F32:     gate_up_q8_0<kModeF32>(groups, n_groups, max_nc, x, h, dims, n_tok, n_slots, stream); break;
        case kQ8Avx2:    gate_up_q8_0<kModeAvx2>(groups, n_groups, max_nc, x, h, dims, n_tok, n_slots, stream); break;
        default:         gate_up_q8_0<kModeGeneric>(groups, n_groups, max_nc, x, h, dims, n_tok, n_slots, stream); break;
    }
}

void expert_down(const ExpertKernels& k, const ExpertGroup* groups, int n_groups, int max_nc,
                 const ExpertActs& h, int n_slots, float* yd, ExpertDims dims, cudaStream_t stream) {
    check_launch(k, n_groups, max_nc, h, dims, n_slots, n_slots, false);
    require(n_groups <= 65535, "n_groups must be <= 65535");
    if (n_groups == 0) return;
    switch (k.id) {
        case kIQ2_S:
        case kIQ2_XXS:
        case kIQ1_M:
        case kQ2_0Fused: down_q8_1<quant::FmtQ2_0, 1, 4>(groups, n_groups, max_nc, h.q8_1, yd, dims, n_slots, stream); break;
        case kQ4K_Q5_1:  down_q8_1<quant::FmtQ5_1, 1, 4>(groups, n_groups, max_nc, h.q8_1, yd, dims, n_slots, stream); break;
        case kQ4K_Q8_0:
        case kQ5K_Q8_0:  down_q8_1<quant::FmtQ8_0, 1, 4>(groups, n_groups, max_nc, h.q8_1, yd, dims, n_slots, stream); break;
        case kQ4K_Q5_K:
        case kIQ4XS_Q5_K: down_q8_1<quant::FmtQ5_K, 1, 4>(groups, n_groups, max_nc, h.q8_1, yd, dims, n_slots, stream); break;
        case kQ8F32:     down_q8_0<kModeF32>(groups, n_groups, max_nc, h, yd, dims, n_slots, stream); break;
        case kQ8Avx2:    down_q8_0<kModeAvx2>(groups, n_groups, max_nc, h, yd, dims, n_slots, stream); break;
        default:         down_q8_0<kModeGeneric>(groups, n_groups, max_nc, h, yd, dims, n_slots, stream); break;
    }
}

bool expert_down_f32h_supported(const ExpertKernels& k, ExpertDims dims) {
    return k.ok() && k.act == ExpertAct::Q8_1 && dims.ff > 0 && dims.ff % 32 == 0 && dims.ff / 32 <= kDownQhMaxBlocks;
}

void expert_down_f32h(const ExpertKernels& k, const ExpertGroup* groups, int n_groups, int max_nc, const float* h,
                      int n_slots, float* yd, ExpertDims dims, cudaStream_t stream) {
    require(expert_down_f32h_supported(k, dims), "f32-h down needs a q8_1 pair and ff / 32 <= 32");
    require(h != nullptr, "f32 h required");
    ExpertActs a;
    a.q8_1 = h;   // only for check_launch's form check; the kernel reads h as f32
    check_launch(k, n_groups, max_nc, a, dims, n_slots, n_slots, false);
    require(n_groups <= 65535, "n_groups must be <= 65535");
    if (n_groups == 0) return;
    switch (k.id) {
        case kQ4K_Q5_1: down_q8_1_qh<quant::FmtQ5_1, 1, 4>(groups, n_groups, max_nc, h, yd, dims, n_slots, stream); break;
        case kQ4K_Q8_0:
        case kQ5K_Q8_0:  down_q8_1_qh<quant::FmtQ8_0, 1, 4>(groups, n_groups, max_nc, h, yd, dims, n_slots, stream); break;
        case kQ4K_Q5_K:
        case kIQ4XS_Q5_K: down_q8_1_qh<quant::FmtQ5_K, 1, 4>(groups, n_groups, max_nc, h, yd, dims, n_slots, stream); break;
        default:        down_q8_1_qh<quant::FmtQ2_0, 1, 4>(groups, n_groups, max_nc, h, yd, dims, n_slots, stream); break;
    }
}

} // namespace nt::moe

// qwen4exp batched prefill Q8_0 x q8_0 GEMM (Q4X_PREFILL_Q8, launch_prefill_q8q8_gemm). Owner: KL8.
//
// Failure modes this test must catch (written before the kernel):
//   M1 an output's arithmetic is not K2 Generic's (block terms float(sumi) * (d_w * d_a) added in
//      block order from 0): every column is compared bitwise with launch_q8q8_gemv(Generic) run on
//      that column alone
//   M2 tile edges: rows, columns or K blocks that are not whole tiles / K chunks drop or repeat work
//      (rows 1..300, T 1..70, nb 1..9 around the 4-block chunk, the four tile shapes)
//   M3 the column -> activation row map (tok) misread: permuted, repeated rows from a larger set
//   M4 a tok entry outside [0, n_act) reads memory or leaves stale data: its column must be NaN
//   M5 writes outside the output: rows >= rows inside the ldy stride and columns >= T keep canaries
//   M6 int8 extremes (-128 in weights and activations) overflow or sign errors in the int dot
//   M7 the bits depend on T or the tile: the same column at T = 1 and inside T = 70 must agree
//      (implied by M1, whose reference is one column at a time)
// The block scales span 2^-12..2^6 so that another float order or association changes the bits.
//
// Exit 0 = pass, 1 = fail, 77 = skip (no GPU).

#include "model/qwen4exp/q4x_moe.h"
#include "model/qwen4exp/q4x_prefill.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace nt::q4x;

namespace {

int g_fail = 0;
int g_checks = 0;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);   \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

uint64_t g_rng = 0x9e3779b97f4a7c15ull;
uint64_t next_u64() {   // splitmix64
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
int8_t rand_i8() {
    const int v = (int)(next_u64() % 256) - 128;
    return (int8_t)v;
}
// fp16-exact scale with a wide exponent spread (sign included)
float rand_scale() {
    const int e = (int)(next_u64() % 19) - 12;   // 2^-12 .. 2^6
    const float m = 1.0f + (float)(next_u64() % 1024) / 1024.0f;
    const float v = std::ldexp(m, e) * ((next_u64() & 1) ? -1.0f : 1.0f);
    return __half2float(__float2half_rn(v));
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
bool is_nan(float f) { return (bits(f) & 0x7f800000u) == 0x7f800000u && (bits(f) & 0x007fffffu) != 0; }

struct Case {
    int rows, nb, T, n_act;
    bool gather;
    int bad;   // number of bad tok entries (gather only)
    int pad;   // ldy - rows
};

void run_case(const Case& c) {
    const int cols = c.nb * 32, ldy = c.rows + c.pad;
    // weights: rows x nb blocks of 34 bytes
    std::vector<uint8_t> w((size_t)c.rows * c.nb * 34);
    for (int r = 0; r < c.rows; ++r)
        for (int b = 0; b < c.nb; ++b) {
            uint8_t* blk = &w[((size_t)r * c.nb + b) * 34];
            const __half h = __float2half_rn(rand_scale());
            std::memcpy(blk, &h, 2);
            for (int k = 0; k < 32; ++k) blk[2 + k] = (uint8_t)rand_i8();
            if (((r + b) & 7) == 0) blk[2 + (r % 32)] = (uint8_t)0x80;   // M6: -128
        }
    std::vector<int8_t> aq((size_t)c.n_act * cols);
    std::vector<float> ad((size_t)c.n_act * c.nb);
    for (auto& v : aq) v = rand_i8();
    for (size_t i = 0; i < aq.size(); i += 97) aq[i] = -128;   // M6
    for (auto& v : ad) v = rand_scale();
    std::vector<int32_t> tok(c.T);
    for (int j = 0; j < c.T; ++j) tok[j] = c.gather ? (int32_t)(next_u64() % c.n_act) : j;
    if (c.gather)   // M4: bad rows at deterministic places
        for (int k = 0; k < c.bad && k < c.T; ++k) tok[(k * 7 + 3) % c.T] = (k & 1) ? c.n_act : -1;
    if (c.gather && c.T > 2) tok[1] = tok[0];   // M3: a repeated row (unless overwritten as bad)

    uint8_t* dw = nullptr;
    int8_t* daq = nullptr;
    float *dad = nullptr, *dy = nullptr, *dref = nullptr;
    int32_t* dtok = nullptr;
    const int Tcap = c.T + 3;   // M5: canary columns past T
    CK(cudaMalloc(&dw, w.size()));
    CK(cudaMalloc(&daq, aq.size()));
    CK(cudaMalloc(&dad, ad.size() * 4));
    CK(cudaMalloc(&dtok, tok.size() * 4));
    CK(cudaMalloc(&dy, (size_t)Tcap * ldy * 4));
    CK(cudaMalloc(&dref, (size_t)c.rows * 4));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(daq, aq.data(), aq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dad, ad.data(), ad.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
    float canary;   // a NaN payload the kernel never writes
    {
        const uint32_t u = 0x7f8dead1u;
        std::memcpy(&canary, &u, 4);
    }
    std::vector<float> y((size_t)Tcap * ldy, canary);
    CK(cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice));
    launch_prefill_q8q8_gemm(dw, c.rows, cols, Q8Act{daq, dad}, c.gather ? dtok : nullptr, c.n_act, c.T, dy, ldy, 0);
    CK(cudaGetLastError());
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));

    int bad_cols = 0, mism = 0, canary_hits = 0, nonzero = 0;
    std::vector<float> ref(c.rows);
    for (int j = 0; j < c.T; ++j) {
        const int a = tok[j];
        const bool bad = a < 0 || a >= c.n_act;
        if (bad) {
            ++bad_cols;
            for (int r = 0; r < c.rows; ++r)
                if (!is_nan(y[(size_t)j * ldy + r]) || bits(y[(size_t)j * ldy + r]) == bits(canary)) ++mism;
        } else {
            launch_q8q8_gemv(dw, Q8Act{daq + (size_t)a * cols, dad + (size_t)a * c.nb}, dref, c.rows, cols,
                             Q8DotOrder::Generic, 0);
            CK(cudaMemcpy(ref.data(), dref, (size_t)c.rows * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < c.rows; ++r) {
                if (bits(y[(size_t)j * ldy + r]) != bits(ref[r])) ++mism;
                if (ref[r] != 0.0f) ++nonzero;
            }
        }
        for (int r = c.rows; r < ldy; ++r)
            if (bits(y[(size_t)j * ldy + r]) != bits(canary)) ++canary_hits;
    }
    for (size_t i = (size_t)c.T * ldy; i < y.size(); ++i)
        if (bits(y[i]) != bits(canary)) ++canary_hits;
    const bool ok = mism == 0 && canary_hits == 0 && (bad_cols == c.T || nonzero > 0);
    ++g_checks;
    if (!ok) ++g_fail;
    printf("%s rows %d nb %d T %d n_act %d gather %d bad %d pad %d: mismatches %d canary hits %d nonzero %d\n",
           ok ? "PASS" : "FAIL", c.rows, c.nb, c.T, c.n_act, (int)c.gather, bad_cols, c.pad, mism, canary_hits,
           nonzero);
    CK(cudaFree(dw));
    CK(cudaFree(daq));
    CK(cudaFree(dad));
    CK(cudaFree(dtok));
    CK(cudaFree(dy));
    CK(cudaFree(dref));
}

} // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        printf("SKIP: no GPU\n");
        return 77;
    }
    // M2: tile edges across the four tile shapes (T <= 4, <= 8, <= 16, > 16) and K chunk remainders
    const int rows_set[] = {1, 31, 33, 129, 300};
    const int T_set[] = {1, 3, 4, 5, 8, 9, 16, 17, 31, 32, 33, 70};
    const int nb_set[] = {1, 3, 4, 5, 9};
    int k = 0;
    for (int r : rows_set)
        for (int T : T_set) {
            const int nb = nb_set[k++ % 5];
            run_case(Case{r, nb, T, T, false, 0, (k % 3) * 5});
        }
    // M3/M4: gathered columns from a larger activation set, with bad entries
    run_case(Case{65, 5, 37, 50, true, 0, 3});
    run_case(Case{65, 5, 37, 50, true, 4, 0});
    run_case(Case{7, 2, 3, 9, true, 1, 1});
    run_case(Case{200, 3, 12, 20, true, 2, 0});
    // real expert and dense shapes: gate/up (640 x 2560), down (2560 x 640), hc down (324 x 10240)
    run_case(Case{640, 80, 37, 60, true, 0, 0});
    run_case(Case{2560, 20, 11, 11, false, 0, 0});
    run_case(Case{324, 320, 70, 70, false, 0, 0});
    printf("RESULT {\"checks\": %d, \"failed\": %d}\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

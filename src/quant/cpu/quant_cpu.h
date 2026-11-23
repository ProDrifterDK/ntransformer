#pragma once

// CPU expert quant kernels: vec_dot for Q8_0, Q2_0 (Q8_0 activations) and IQ2_XXS, IQ2_S, IQ1_M
// (Q8_K activations), the activation quantizers and the i-quant grids; AVX2 exact tier, scalar
// fallback, AVX-512 opt-in tier (DESIGN-v2b 2.2, 2.4). Owners: S2 (exact tier), S2c (x86_avx512.cpp).
//
// Exact tier contract: every function returns the bits of the oracle's ggml-cpu (llama.cpp e6d624b9a)
// built for x86 with AVX2 (GGML_NATIVE on Zen 3 or Zen 4): same integer lanes, same FMA chain, same
// horizontal sum. The scalar functions emulate that AVX2 order lane by lane, so the bits do not depend
// on the ISA the process picks. Block structs are layout-identical to ggml-common.h. Valid inputs: weight
// and activation int8 values in [-127, 127] (what the quantizers produce), finite scales.

#include <cstddef>
#include <cstdint>

namespace nt::quant {

constexpr int QK8_0 = 32;
constexpr int QK2_0 = 64;
constexpr int QK_K  = 256;

struct block_q8_0    { uint16_t d; int8_t qs[QK8_0]; };
struct block_q2_0    { uint16_t d; uint8_t qs[QK2_0 / 4]; };
struct block_q8_K    { float d; int8_t qs[QK_K]; int16_t bsums[QK_K / 16]; };
struct block_iq2_xxs { uint16_t d; uint16_t qs[QK_K / 8]; };
struct block_iq2_s   { uint16_t d; uint8_t qs[QK_K / 4]; uint8_t qh[QK_K / 32]; uint8_t scales[QK_K / 32]; };
struct block_iq1_m   { uint8_t qs[QK_K / 8]; uint8_t qh[QK_K / 16]; uint8_t scales[QK_K / 32]; };
static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q2_0) == 18 && sizeof(block_q8_K) == 292);
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_s) == 82 && sizeof(block_iq1_m) == 56);

// GGML type ids (ggml.h) of the expert weight types and of the two activation types.
enum class QType : uint32_t { Q8_0 = 8, Q8_K = 15, IQ2_XXS = 16, IQ2_S = 22, IQ1_M = 29, Q2_0 = 42 };

// Grids and sign masks from ggml-common.h. ksigns64[i] byte j is 0xff where sign pattern i negates value j.
extern const uint64_t ksigns64[128];
extern const uint64_t iq2xxs_grid[256];
extern const uint64_t iq2s_grid[1024];
extern const uint64_t iq1s_grid[2048];
constexpr float IQ1M_DELTA = 0.125f;

// *s = dot(weight row vx of n values, activation row vy of n values); n is a multiple of the weight
// block size (and of the activation block size).
using VecDotFn = void (*)(int n, float* s, const void* vx, const void* vy);
// Quantize k floats into activation blocks; k is a multiple of the activation block size.
using QuantizeRowFn = void (*)(const float* x, void* y, int64_t k);

// Multi-token rows: out[t][r] = dot(weight row r, act[t]) for r in [0, nrows) and t in [0, nt); weight row r
// starts at w + r * row_stride, act[t] is one activation row of n values. Window-invariant on every tier:
// out[t][r] has the bits of vec_dot_fn(weight, isa) on that row and token for any nt, nrows or split of
// tokens and rows into calls.
using VecDotRowsFn = void (*)(int n, const void* w, size_t row_stride, int nrows, const void* const* act, int nt,
                              float* const* out);

enum class CpuIsa { generic, avx2, avx512 };

// Picked once per process from Q4X_CPU_ISA (cpu_isa_from with the CPU's features): generic | avx2 | avx512.
// Default (unset) avx2 when the CPU has AVX2+FMA+F16C, else generic; avx512 only when asked and supported
// (AVX-512 F/BW/VL/DQ/VNNI/VBMI/VPOPCNTDQ + BMI2), else the default; unknown values give the default with a
// warning on stderr. Every tier gives the oracle's bits; avx512 is faster per token on multi-token rows.
CpuIsa cpu_isa();
CpuIsa cpu_isa_from(const char* env, bool has_avx2, bool has_avx512);
bool cpu_supports(CpuIsa isa);
const char* cpu_isa_name(CpuIsa isa);

// Kernel for a weight type (nullptr when the type has no CPU kernel), the activation type it consumes,
// and that activation type's quantizer (nullptr for other types). The avx512 tier uses the avx2 quantizers.
VecDotFn vec_dot_fn(QType weight, CpuIsa isa);
VecDotRowsFn vec_dot_rows_fn(QType weight, CpuIsa isa);
QType vec_dot_type(QType weight);
QuantizeRowFn quantize_row_fn(QType act, CpuIsa isa);
size_t row_bytes(QType t, int64_t n);  // bytes of n values of type t; 0 for an unknown type

// Scalar tier (scalar.cpp, act.cpp).
void vec_dot_q8_0_q8_0_scalar(int n, float* s, const void* vx, const void* vy);
void vec_dot_q2_0_q8_0_scalar(int n, float* s, const void* vx, const void* vy);
void vec_dot_iq2_xxs_q8_K_scalar(int n, float* s, const void* vx, const void* vy);
void vec_dot_iq2_s_q8_K_scalar(int n, float* s, const void* vx, const void* vy);
void vec_dot_iq1_m_q8_K_scalar(int n, float* s, const void* vx, const void* vy);
void quantize_row_q8_0_scalar(const float* x, void* y, int64_t k);
void quantize_row_q8_K_scalar(const float* x, void* y, int64_t k);

#if defined(__x86_64__) || defined(_M_X64)
// AVX2 tier (x86_avx2.cpp); call only when cpu_isa() == CpuIsa::avx2.
void vec_dot_q8_0_q8_0_avx2(int n, float* s, const void* vx, const void* vy);
void vec_dot_q2_0_q8_0_avx2(int n, float* s, const void* vx, const void* vy);
void vec_dot_iq2_xxs_q8_K_avx2(int n, float* s, const void* vx, const void* vy);
void vec_dot_iq2_s_q8_K_avx2(int n, float* s, const void* vx, const void* vy);
void vec_dot_iq1_m_q8_K_avx2(int n, float* s, const void* vx, const void* vy);
void quantize_row_q8_0_avx2(const float* x, void* y, int64_t k);
void quantize_row_q8_K_avx2(const float* x, void* y, int64_t k);

// AVX-512 tier (x86_avx512.cpp, S2c); call only when cpu_supports(CpuIsa::avx512). Same bits as the AVX2 tier.
void vec_dot_q8_0_q8_0_avx512(int n, float* s, const void* vx, const void* vy);
void vec_dot_q2_0_q8_0_avx512(int n, float* s, const void* vx, const void* vy);
void vec_dot_iq2_xxs_q8_K_avx512(int n, float* s, const void* vx, const void* vy);
void vec_dot_iq2_s_q8_K_avx512(int n, float* s, const void* vx, const void* vy);
void vec_dot_iq1_m_q8_K_avx512(int n, float* s, const void* vx, const void* vy);
void vec_dot_rows_q8_0_q8_0_avx512(int n, const void* w, size_t row_stride, int nrows, const void* const* act, int nt, float* const* out);
void vec_dot_rows_q2_0_q8_0_avx512(int n, const void* w, size_t row_stride, int nrows, const void* const* act, int nt, float* const* out);
void vec_dot_rows_iq2_xxs_q8_K_avx512(int n, const void* w, size_t row_stride, int nrows, const void* const* act, int nt, float* const* out);
void vec_dot_rows_iq2_s_q8_K_avx512(int n, const void* w, size_t row_stride, int nrows, const void* const* act, int nt, float* const* out);
void vec_dot_rows_iq1_m_q8_K_avx512(int n, const void* w, size_t row_stride, int nrows, const void* const* act, int nt, float* const* out);
#endif

} // namespace nt::quant

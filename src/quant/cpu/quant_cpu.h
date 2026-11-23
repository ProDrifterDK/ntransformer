#pragma once

// CPU expert quant kernels: vec_dot for Q8_0, Q2_0 (Q8_0 activations) and IQ2_XXS, IQ2_S, IQ1_M
// (Q8_K activations), the activation quantizers and the i-quant grids; AVX2 exact tier, scalar
// fallback, AVX-512 opt-in tier (DESIGN-v2b 2.2, 2.4). Owners: S2 (exact tier), S2c (x86_avx512.cpp).

namespace nt::quant {
} // namespace nt::quant

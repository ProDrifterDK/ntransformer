#pragma once

// GPU dense GEMV (q8_1 activations, ncols 1..8) and FP16 dequant entry points for the formats present in
// the supported files (DESIGN-v2b 2.2, 2.3). Owners: S3a (Q2_0, IQ4_NL, IQ4_XS, Q6_K), S3b (IQ3_S, IQ2_S,
// IQ2_XXS, IQ1_M).

namespace nt::quant {
} // namespace nt::quant

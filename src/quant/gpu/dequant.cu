// GPU dequantization to FP16 for the prefill GEMM path (DESIGN-v2b 2.3, 6). Owners: S3a, S3b.
// Built in ntransformer_q4x_precise (no fast math).

#include "gemv.h"

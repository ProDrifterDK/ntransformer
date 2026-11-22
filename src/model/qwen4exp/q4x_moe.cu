// qwen4exp router and expert kernels K4-K8 (Phase 4: expert type dispatch).
// Owner: T1.4, then T4.1. Built in ntransformer_q4x_precise (no fast math).

#include "q4x_moe.h"
#include "q4x_gemv.cuh"
#include "q4x_iq.cuh"

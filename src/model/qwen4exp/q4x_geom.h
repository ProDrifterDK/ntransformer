#pragma once

// qwen4exp geometry derived from Config (P1). Owner: lane geom.
//
// The engine was written around the Qwen3.8-Flash-Next numbers (hidden 2560, low_rank 320,
// 48 value heads, conv_dim 10240). Those now come from Config: this header holds the derived
// gated-DeltaNet geometry plus the three constants the device code is genuinely written
// around (a 128-wide GDN head, an unrolled 4-tap conv, a 256-wide attention head) and the
// expert batch bounds. They are kernel contracts, not model facts: check_config_dims
// (q4x_config.h) rejects a Config that breaks one, so a wrong hparam set fails at load.
//
// CPU-only on purpose (no cuda_runtime.h): the loader and the geometry test include it.

#include <cstddef>

namespace nt::q4x {

// GDN kernels: one float4 lane per 128-wide head, conv window unrolled for K = 4.
constexpr int kGdnHeadDim = 128;   // must equal ssm.state_size
constexpr int kGdnConvK   = 4;     // must equal ssm.conv_kernel

// Full-attention kernels: one query head is 256 wide (K18-K21, the MTP block).
constexpr int kAttnHeadDim = 256;  // must equal attention.key_length / value_length

// Batched expert kernels and the router bounds.
constexpr int kMaxExpertUsed    = 16;
constexpr int kRouterMaxExperts = 1024;

// Per-layer gated-DeltaNet geometry: ssm.group_count key heads (128 wide each) feed
// ssm.time_step_rank value heads (128 wide each), so the conv sees q | k | v channels.
struct GdnDims {
    int conv_dim  = 0;   // 2 * key_dim + value_dim
    int key_dim   = 0;   // ssm.state_size * ssm.group_count
    int value_dim = 0;   // ssm.state_size * ssm.time_step_rank
    int k_heads   = 0;   // ssm.group_count
    int v_heads   = 0;   // ssm.time_step_rank

    bool valid() const {
        return conv_dim > 0 && key_dim > 0 && value_dim > 0 && k_heads > 0 && v_heads > 0 &&
               conv_dim == 2 * key_dim + value_dim && key_dim % kGdnHeadDim == 0 &&
               value_dim % kGdnHeadDim == 0 && key_dim / kGdnHeadDim == k_heads &&
               value_dim / kGdnHeadDim == v_heads;
    }
};

// Per-layer, per-sequence recurrent state sizes in floats. Both start at zero.
inline size_t gdn_conv_state_floats(const GdnDims& d) {
    return size_t(kGdnConvK - 1) * (size_t)d.conv_dim;
}
inline size_t gdn_state_floats(const GdnDims& d) {
    return (size_t)d.v_heads * kGdnHeadDim * kGdnHeadDim;
}

} // namespace nt::q4x

#pragma once

// Fixture geometry for the gated-DeltaNet tests (test_q4x_gdn.cu, test_q4x_verify.cu) and the
// CPU check of its arithmetic (test_q4x_gdn_geom.cpp).
//
// Why this header exists: the GDN kernels take GdnDims per launch, but the two GPU fixtures used
// to hard-code the Qwen3.8-Flash-Next numbers. With those numbers (`2 * 2048 + 6144 == 10240`,
// 48 v-heads) an offset or head-index bug that only shows up for the Qwen4 split
// (`2 * 2048 + 4096 == 8192`, 32 v-heads) still passes: every wrong constant that equalled a
// Flash-Next one is invisible. The cases below make each fixture run the shipped geometries and a
// synthetic contrast; the offset/head arithmetic lives here, CPU-only and pure, so it can be
// checked without a GPU.
//
// Failure modes this header + test_q4x_gdn_geom.cpp must catch:
//   - v channels taken at 3 * key_dim (= 6144) instead of 2 * key_dim + ... : right for Flash-Next
//     (2 * 2048 + 6144 == 10240 makes 3 * 2048 look plausible), wrong for Qwen4 (v starts at 4096)
//   - the q|k split or the conv row width kept at the Flash-Next numbers for Qwen4
//   - the v-head -> q/k-head map not tiled (`h % k_heads`) or allowed past k_heads heads, so a
//     48-head geometry hides an index that runs to 32 on Qwen4
//   - the L2 norm applied to the wrong channel range (2 * key_dim) or to the wrong head count
//     (2 * k_heads)
//   - strides dropped: token t and t + 1 overlapping, or beta/alpha/z rows packed so a padded
//     caller reads another token's channels
//   - the merged beta | alpha row (alpha at v_heads, not at ba_stride) mis-addressed
//   - a geometry whose conv_dim does not equal 2 * key_dim + value_dim accepted
//
// CPU-only on purpose: no cuda_runtime.h, no device calls.

#include <cstddef>

#include "model/qwen4exp/q4x_geom.h"

namespace nt::q4x::fixture {

// The two shipped models plus a synthetic contrast (v_heads is deliberately not a multiple of
// k_heads, so the tiled broadcast is exercised off its shipped alignment).
inline constexpr GdnDims kFlashNextDims{10240, 2048, 6144, 16, 48};
inline constexpr GdnDims kQwen4Dims{8192, 2048, 4096, 16, 32};
inline constexpr GdnDims kSyntheticDims{4608, 1024, 2560, 8, 20};

// A fixture case: geometry plus the row strides the test hands to the kernels. name is only for
// PASS/FAIL labels.
struct GdnCase {
    const char* name;
    GdnDims dims;
    int qkv_stride;
    int ba_stride;
    int z_stride;
};

// Non-default strides: test_q4x_gdn hands over wider rows than the kernels need. They are derived
// from dims, never from a shipped literal, so a Qwen4 run pads Qwen4 rows.
inline constexpr GdnCase gdn_padded_case(const char* name, const GdnDims& d) {
    return GdnCase{name, d, d.conv_dim + 64, 2 * d.v_heads, d.value_dim + 32};
}

// Packed rows with beta and alpha in separate buffers: test_q4x_verify's layout.
inline constexpr GdnCase gdn_packed_case(const char* name, const GdnDims& d) {
    return GdnCase{name, d, d.conv_dim, d.v_heads, d.value_dim};
}

// Offsets, head indices and row addresses of one fixture geometry. Pure: same input, same integer
// result, on host or device, no state.
struct GdnLayout {
    GdnDims dims{};
    int qkv_stride = 0;
    int ba_stride = 0;
    int z_stride = 0;

    // The relations a fixture relies on. The merged beta | alpha form additionally needs
    // merged_ba_valid(); the packed verify layout keeps alpha in its own buffer, so ba_stride
    // there is only v_heads wide.
    bool valid() const {
        return dims.valid() && qkv_stride >= dims.conv_dim && ba_stride >= dims.v_heads &&
               z_stride >= dims.value_dim;
    }
    bool merged_ba_valid() const { return ba_stride >= 2 * dims.v_heads; }

    // conv output row: [0, key_dim) = q, [key_dim, 2 * key_dim) = k, [2 * key_dim, conv_dim) = v.
    int q_off() const { return 0; }
    int k_off() const { return dims.key_dim; }
    int v_off() const { return 2 * dims.key_dim; }
    // Channels the q/k L2 norm covers (2 * key_dim) and the heads it runs over (2 * k_heads).
    int qk_channels() const { return 2 * dims.key_dim; }
    int qk_heads() const { return 2 * dims.k_heads; }

    // tiled broadcast: v-head h reads q/k head h % k_heads (q4x_gdn.cu:151, ops.cpp:11210-11211).
    int q_head_of(int v_head) const { return v_head % dims.k_heads; }
    int k_head_of(int v_head) const { return v_head % dims.k_heads; }
    bool v_head_in_range(int v_head) const { return v_head >= 0 && v_head < dims.v_heads; }

    // Element (float) offsets. row_at is the generic strided address; the named ones are the
    // addresses the fixtures use.
    size_t row_at(int t, int stride, int col) const { return size_t(t) * size_t(stride) + size_t(col); }
    size_t head_at(int t, int stride, int head) const {
        return row_at(t, stride, head * kGdnHeadDim);
    }
    size_t q_at(int t) const { return row_at(t, qkv_stride, q_off()); }
    size_t k_at(int t) const { return row_at(t, qkv_stride, k_off()); }
    size_t v_at(int t) const { return row_at(t, qkv_stride, v_off()); }
    size_t q_head_at(int t, int v_head) const { return row_at(t, qkv_stride, q_off() + q_head_of(v_head) * kGdnHeadDim); }
    size_t k_head_at(int t, int v_head) const { return row_at(t, qkv_stride, k_off() + k_head_of(v_head) * kGdnHeadDim); }
    size_t v_head_at(int t, int v_head) const { return row_at(t, qkv_stride, v_off() + v_head * kGdnHeadDim); }
    size_t beta_at(int t, int h) const { return row_at(t, ba_stride, h); }
    size_t alpha_at(int t, int h) const { return row_at(t, ba_stride, h); }              // separate row
    size_t alpha_merged_at(int t, int h) const { return row_at(t, ba_stride, dims.v_heads + h); }
    size_t z_at(int t, int h) const { return head_at(t, z_stride, h); }
    size_t out_at(int t, int h) const { return head_at(t, dims.value_dim, h); }
};

inline constexpr GdnLayout gdn_layout(const GdnCase& c) {
    return GdnLayout{c.dims, c.qkv_stride, c.ba_stride, c.z_stride};
}

} // namespace nt::q4x::fixture

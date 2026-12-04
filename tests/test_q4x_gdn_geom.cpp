// CPU check of the GDN fixture geometry arithmetic (tests/q4x_gdn_fixture.h): the q|k|v split,
// the v-head -> q/k-head map, the L2 norm range and the strided row addresses, for the
// Flash-Next, Qwen4 and synthetic geometries. Host only: no GPU, no model file.
//
// Failure modes this test must catch (the ones the GPU fixtures cannot, without a GPU):
//   - v channels addressed at 3 * key_dim: 6144 for Flash-Next (right by coincidence, since
//     2 * 2048 + 6144 == 10240) but 6144 for Qwen4, where v starts at 4096
//   - conv_dim / value_dim / v_heads left at the Flash-Next numbers for Qwen4 (10240, 6144, 48)
//   - the head map not tiled or reaching past k_heads heads for 32 v-heads / 16 k-heads
//   - the L2 norm covering the wrong channels (2 * key_dim) or heads (2 * k_heads)
//   - a padded qkv / z row or the merged beta | alpha row mis-addressed, so token t reads the
//     stray padding columns or alpha is read at ba_stride instead of v_heads
//   - rows of consecutive tokens overlapping
//   - a geometry where conv_dim != 2 * key_dim + value_dim accepted
//
// Output: PASS/FAIL per check plus a JSON receipt at $TMPDIR/q4x_gdn_geom.json (path printed), so
// a rerun of the same tree can be diffed byte for byte.

#include "q4x_gdn_fixture.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace nt::q4x;
using namespace nt::q4x::fixture;

namespace {

int g_failures = 0;
std::vector<std::string> g_receipt;

void expect(bool ok, const std::string& name, const std::string& detail = std::string()) {
    if (!ok) ++g_failures;
    std::printf("%s %-46s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    std::string line = "  {\"check\": \"" + name + "\", \"ok\": " + (ok ? "true" : "false");
    if (!detail.empty()) line += ", \"detail\": \"" + detail + "\"";
    g_receipt.push_back(line + "}");
}

std::string num(long v) {
    char b[32];
    std::snprintf(b, sizeof(b), "%ld", v);
    return b;
}

// The three geometries, padded (the merged-stride form of test_q4x_gdn).
const GdnCase kCases[] = {
    gdn_padded_case("flash-next", kFlashNextDims),
    gdn_padded_case("qwen4", kQwen4Dims),
    gdn_padded_case("synthetic", kSyntheticDims),
};

struct Looks {
    long conv_dim, key_dim, value_dim, k_heads, v_heads;
    long q_off, k_off, v_off, qk_channels, qk_heads;
};

Looks looks(const GdnLayout& L) {
    return Looks{L.dims.conv_dim, L.dims.key_dim, L.dims.value_dim, L.dims.k_heads,
                 L.dims.v_heads, L.q_off(), L.k_off(), L.v_off(), L.qk_channels(), L.qk_heads()};
}

// The shipped Flash-Next numbers must not move: this is the regression bar for the fixtures.
void check_flash_regression() {
    const GdnLayout L = gdn_layout(kCases[0]);
    const Looks l = looks(L);
    expect(l.conv_dim == 10240 && l.key_dim == 2048 && l.value_dim == 6144 && l.k_heads == 16 &&
               l.v_heads == 48,
           "flash_literals_unchanged",
           "conv=10240 key=2048 value=6144 k=16 v=48");
    expect(l.q_off == 0 && l.k_off == 2048 && l.v_off == 4096,
           "flash_qkv_offsets_unchanged", "q=0 k=2048 v=4096");
    expect(l.qk_channels == 4096 && l.qk_heads == 32, "flash_l2_range_unchanged",
           "channels=4096 heads=32");
    expect(l.v_off + l.value_dim == l.conv_dim, "flash_v_fills_conv", "4096+6144=10240");
    // The padded fixture strides of the pre-parametrisation file: C+64, 2*H, V+32.
    expect(L.qkv_stride == 10304 && L.ba_stride == 96 && L.z_stride == 6176,
           "flash_fixture_strides_unchanged", "qkv=10304 ba=96 z=6176");
}

// The split that motivated the case table.
void check_qwen4_split() {
    const Looks l = looks(gdn_layout(kCases[1]));
    expect(l.conv_dim == 8192 && l.value_dim == 4096 && l.v_heads == 32, "qwen4_literals",
           "conv=8192 value=4096 v=32");
    expect(l.q_off == 0 && l.k_off == 2048 && l.v_off == 4096, "qwen4_qkv_offsets",
           "q=0 k=2048 v=4096");
    expect(l.v_off + l.value_dim == l.conv_dim, "qwen4_v_fills_conv", "4096+4096=8192");
    // The old Flash-Next v offset (3 * 2048) and conv width must be visible as wrong here.
    expect(l.v_off != 3 * l.key_dim, "qwen4_rejects_3x_key_dim_v_off", "3*2048=6144 != 4096");
    expect(l.conv_dim != 10240, "qwen4_is_not_flash_conv_dim", "8192");
}

void check_synthetic() {
    const Looks l = looks(gdn_layout(kCases[2]));
    expect(l.conv_dim == 4608 && l.v_off + l.value_dim == l.conv_dim, "synthetic_split",
           "key=1024 value=2560 conv=4608");
    expect(l.v_heads % l.k_heads != 0, "synthetic_contrast_not_a_shipped_multiple",
           "20 v-heads, 8 k-heads: the broadcast is not a whole number of tiles");
}

// Every v head must map to an in-range q/k head, and its channel range must land inside the q|k|v
// split of the conv row.
void check_head_map(const GdnLayout& L, const char* case_name) {
    const int HK = L.dims.k_heads, HV = L.dims.v_heads;
    bool map_ok = true, q_range_ok = true, k_range_ok = true, v_range_ok = true, reached = true;
    std::vector<int> hits(size_t(HK), 0);
    for (int h = 0; h < HV; ++h) {
        const int iq = L.q_head_of(h), ik = L.k_head_of(h);
        map_ok = map_ok && iq == (h % HK) && ik == (h % HK) && iq >= 0 && iq < HK;
        const long q_end = long(L.q_head_at(0, h)) + kGdnHeadDim;
        const long k_start = long(L.k_head_at(0, h));
        const long k_end = k_start + kGdnHeadDim;
        const long v_start = long(L.v_head_at(0, h));
        const long v_end = v_start + kGdnHeadDim;
        q_range_ok = q_range_ok && long(L.q_head_at(0, h)) >= L.q_off() && q_end <= L.k_off();
        k_range_ok = k_range_ok && k_start >= L.k_off() && k_end <= L.v_off();
        v_range_ok = v_range_ok && v_start >= L.v_off() && v_end <= L.dims.conv_dim;
        if (iq >= 0 && iq < HK) ++hits[size_t(iq)];
    }
    for (int i = 0; i < HK; ++i) reached = reached && hits[size_t(i)] > 0;
    expect(map_ok, std::string("head_map_tiled[") + case_name + "]", "iq = ik = h % " + num(HK));
    expect(q_range_ok, std::string("q_head_channels_in_q[") + case_name + "]");
    expect(k_range_ok, std::string("k_head_channels_in_k[") + case_name + "]");
    expect(v_range_ok, std::string("v_head_channels_in_v[") + case_name + "]");
    expect(reached || HV < HK, std::string("every_k_head_reached[") + case_name + "]",
           num(HK) + " k-heads over " + num(HV) + " v-heads");
}

// Strided rows: the narrowest row that still holds conv_dim floats, no overlap between tokens,
// the merged beta | alpha rows inside ba_stride and correct packed output addressing.
void check_rows(const GdnCase& c) {
    const GdnLayout L = gdn_layout(c);
    const int T = 4;
    const long qkv_span = long(L.row_at(T - 1, L.qkv_stride, L.dims.conv_dim - 1)) + 1;
    expect(qkv_span <= long(T) * L.qkv_stride, std::string("qkv_rows_do_not_overlap[") + c.name + "]",
           "span=" + num(qkv_span) + " <= " + num(long(T) * L.qkv_stride));
    expect(long(L.q_at(1)) - long(L.q_at(0)) == L.qkv_stride,
           std::string("qkv_row_stride[") + c.name + "]", num(L.qkv_stride));
    expect(long(L.k_at(0)) == L.q_off() + L.dims.key_dim &&
               long(L.v_at(0)) == L.q_off() + 2 * L.dims.key_dim,
           std::string("qkv_split_within_row[") + c.name + "]");
    expect(long(L.z_at(1, 0)) - long(L.z_at(0, 0)) == L.z_stride,
           std::string("z_row_stride[") + c.name + "]", num(L.z_stride));
    expect(long(L.z_at(0, L.dims.v_heads - 1)) + kGdnHeadDim <= L.z_stride,
           std::string("z_rows_hold_all_heads[") + c.name + "]");
    expect(long(L.out_at(1, 0)) - long(L.out_at(0, 0)) == L.dims.value_dim,
           std::string("out_packed_stride[") + c.name + "]");
    expect(L.valid(), std::string("layout_valid[") + c.name + "]");

    if (L.merged_ba_valid()) {
        expect(long(L.alpha_merged_at(0, 0)) == long(L.beta_at(0, 0)) + L.dims.v_heads,
               std::string("merged_alpha_at_v_heads[") + c.name + "]", num(L.dims.v_heads));
        expect(long(L.alpha_merged_at(0, L.dims.v_heads - 1)) + 1 <= L.ba_stride,
               std::string("merged_ba_row_fits[") + c.name + "]", num(L.ba_stride));
    } else {
        expect(long(L.beta_at(1, 0)) - long(L.beta_at(0, 0)) == L.ba_stride,
               std::string("beta_row_stride[") + c.name + "]", num(L.ba_stride));
        expect(!L.merged_ba_valid(), std::string("packed_ba_is_separate[") + c.name + "]",
               "ba_stride == v_heads; alpha has its own buffer");
    }
}

// The relation check must refuse a layout whose split or stride cannot hold the geometry.
void check_rejects() {
    GdnLayout bad = gdn_layout(kCases[1]);
    bad.dims.conv_dim = 10240;   // the Flash-Next width on Qwen4 dims
    expect(!bad.valid(), "reject_flash_conv_dim_on_qwen4", "conv=10240 != 2*2048+4096");

    bad = gdn_layout(kCases[1]);
    bad.qkv_stride = bad.dims.conv_dim - 1;
    expect(!bad.valid(), "reject_qkv_stride_short", "stride 8191 < conv_dim 8192");

    bad = gdn_layout(kCases[1]);
    bad.z_stride = bad.dims.value_dim - 1;
    expect(!bad.valid(), "reject_z_stride_short", "stride 4095 < value_dim 4096");

    bad = gdn_layout(kCases[0]);
    bad.dims.v_heads = 32;      // value_dim says 48 heads
    expect(!bad.valid(), "reject_head_count_mismatch", "value_dim 6144 / 128 = 48");

    const GdnLayout packed = gdn_layout(gdn_packed_case("qwen4-packed", kQwen4Dims));
    expect(packed.valid() && !packed.merged_ba_valid(), "packed_layout_valid_separate_ba");
}

void write_receipt() {
    const char* tmp = std::getenv("TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/q4x_gdn_geom.json";
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
        std::printf("WARN cannot write receipt %s\n", path.c_str());
        return;
    }
    std::fprintf(f, "{\n  \"failures\": %d,\n  \"cases\": [\"flash-next\", \"qwen4\", \"synthetic\"],\n"
                    "  \"checks\": [\n", g_failures);
    for (size_t i = 0; i < g_receipt.size(); ++i)
        std::fprintf(f, "%s%s\n", g_receipt[i].c_str(), i + 1 < g_receipt.size() ? "," : "");
    std::fprintf(f, "  ]\n}\n");
    std::fclose(f);
    std::printf("receipt: %s\n", path.c_str());
}

} // namespace

int main() {
    check_flash_regression();
    check_qwen4_split();
    check_synthetic();
    for (const GdnCase& c : kCases) {
        const GdnLayout L = gdn_layout(c);
        check_head_map(L, c.name);
        check_rows(c);
    }
    check_rejects();
    write_receipt();
    if (g_failures) {
        std::printf("test_q4x_gdn_geom: %d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::puts("test_q4x_gdn_geom: all checks passed");
    return 0;
}

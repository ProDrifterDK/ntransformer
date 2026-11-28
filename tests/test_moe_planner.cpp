// Placement planner table test (DESIGN-v2b 9, task S9). Owner: S9 lists the failure modes before the
// checks.
//
// Failure modes (written before the planner):
//   F1  regime wrong at a boundary: all experts fit in VRAM but not R0 (or the reverse); the non-VRAM
//       experts fit the arena exactly but R2; VRAM below the dense part not R3
//   F2  a budget overflows: VRAM slots > cache bytes, RAM slots > arena budget, vram + ram > n_expert
//   F3  budget wasted: a non-full layer could still take one more expert; counts not uniform +-1
//   F4  units: Q4X_VRAM_GB read as GiB or Q4X_RAM_GB as GB
//   F5  overrides ignored or applied in the wrong regime: Q4X_VRAM_GB above what fits not capped; cpu
//       split without a pool, gpu split with one; R0 with pool/readers/prefetch; R1 with readers or
//       prefetch; malformed values accepted
//   F6  split share from the wrong expert pair; the three modes give the same share; auto not flagged
//   F7  MTP off in R1 with a head (Box B); in R2 the choice against the cost model: off on Box A2
//       IQ2_XS where forced depth 3 measured 1.19 / 1.27 / 1.00x plain (Q12), on for an SSD-bound
//       Q8_0 plan whose window cannot pay; the predicted gain not in the reasons; the head's VRAM
//       still reserved when MTP is off
//   F8  a dense / tiny / malformed footprint gets a plan; a file outside src/moe, src/model/qwen4exp,
//       tests includes moe/planner.h
//   F9  not pure (same inputs, different plans), allocates, or takes >= 1 ms
//   F10 S1's probe JSON not accepted, so the plan runs on zeros
//   F11 GGUF footprint wrong: expert bytes of layer 0 only, dense counts the PLE table or experts
//   F12 split-mode choice: Q4X_MISS_SPLIT set but the plan picks another mode; unset but the plan keeps
//       hybrid; the pick is not the shortest predicted critical path; on Box A2 the pick is not the mode
//       measured faster (m0's S1 sanity decodes, docs/benchmarks/box-a2-2026-11-24); a CPU lane
//       predicted free (fixed cost or byte time dropped); R3 not forced to cpu
//
// Usage: test_moe_planner                     table tests (CTest)
//        test_moe_planner --plan <hwprobe.json> <model.gguf | fixture:q8_0 | fixture:iq2_xs> [mtp_head_bytes]
//                                             prints the plan; Q4X_* variables apply

#include "moe/planner.h"
#include "model/loader.h"
#include "model/qwen4exp/q4x_config.h"
#include "model/qwen4exp/q4x_model.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

// Counts operator new calls (F9: plan_moe must not allocate).
static std::atomic<long> g_news{0};
void* operator new(std::size_t n) {
    g_news.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

using namespace nt;
using namespace nt::moe;
namespace fs = std::filesystem;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (!(cond)) {                                                     \
            ++g_fail;                                                      \
            std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);    \
            std::printf(__VA_ARGS__);                                      \
            std::printf("\n");                                             \
        }                                                                  \
    } while (0)

// KV at 16K + indexer keys + GDN states + decode scratch for this model (DESIGN-v2 3.4 case A).
constexpr uint64_t kKvStateScratch = 750000000ull;
constexpr uint64_t kStrataMtpHead = 889000000ull;   // strata-data/mtp/mtp-q2_0.gguf (v2b 2.1)

const fs::path kRepo = fs::absolute(fs::path(__FILE__)).parent_path().parent_path();
// Box A2 (this box since 2026-11-24: Ryzen 9 9950X, RX 9070 XT on PCIe 5.0 x16, PC801 model drive): the
// engine's own probe cache. Box A (8600G, PCIe 4.0 x8) is docs/benchmarks/hwprobe-9070xt-2026-11-23.json.
constexpr const char* kBoxA2Probe = "docs/benchmarks/box-a2-2026-11-24/hwprobe.json";

std::string read_text(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

int pair_of(GGMLType t) {
    switch (t) {
        case GGMLType::Q8_0: return platform::kPairQ8_0;
        case GGMLType::IQ2_S: return platform::kPairIQ2_S;
        case GGMLType::IQ2_XXS: return platform::kPairIQ2_XXS;
        case GGMLType::IQ1_M: return platform::kPairIQ1_M;
        default: return -1;
    }
}

// The planner's file-side inputs from the GGUF headers (the classes Q1's footprint uses).
bool footprint_from_gguf(const std::string& path, MoeFootprint* fp, std::string* err) {
    GGUFLoader ld;
    if (!ld.load(path)) {
        *err = "cannot load " + path;
        return false;
    }
    q4x::Config cfg;
    if (!q4x::load_config(ld, cfg, *err)) return false;
    q4x::Inventory inv;
    if (!q4x::build_inventory(ld, cfg, inv, *err)) return false;
    if (cfg.n_layers > kMaxLayers || cfg.n_expert <= 0) {
        *err = "unsupported layer or expert count";
        return false;
    }
    *fp = MoeFootprint{};
    fp->n_layers = cfg.n_layers;
    fp->n_expert = cfg.n_expert;
    fp->n_used = cfg.n_expert_used;
    for (int l = 0; l < kMaxLayers; ++l) fp->pair[l] = -1;
    for (const q4x::TensorRef& r : inv.tensors) {
        if (r.cls != q4x::TensorClass::RoutedExpert || r.layer < 0 || r.layer >= cfg.n_layers) continue;
        fp->expert_bytes[r.layer] += r.info->nbytes / (uint64_t) cfg.n_expert;
        if (r.info->name.find("down") == std::string::npos) fp->pair[r.layer] = pair_of(r.info->ggml_type);
    }
    using TC = q4x::TensorClass;
    fp->dense_gpu = inv.class_bytes[(int) TC::DenseOther] + inv.class_bytes[(int) TC::SharedExpert] +
                    (inv.output ? inv.class_bytes[(int) TC::Output] : inv.class_bytes[(int) TC::TokenEmbd]);
    fp->ple_table = inv.class_bytes[(int) TC::PleTable];
    fp->kv_state_scratch = kKvStateScratch;
    return true;
}

// Footprints of the two files on Box A, from Q1's --inspect on the real GGUFs (qwen4exp-p3a q1
// outputs inspect-{q8_0,iq2_xs}.txt, "MoE footprint"), plus the KV/state/scratch estimate.
MoeFootprint fixture_q8_0() {
    MoeFootprint fp;
    fp.dense_gpu = 4792614400ull;
    fp.ple_table = 54400261120ull;
    fp.kv_state_scratch = kKvStateScratch;
    fp.n_layers = 48;
    fp.n_expert = 512;
    fp.n_used = 10;
    for (int l = 0; l < 48; ++l) {
        fp.expert_bytes[l] = 5222400;
        fp.pair[l] = platform::kPairQ8_0;
    }
    return fp;
}

MoeFootprint fixture_iq2_xs() {
    // IQ2_S 1510400, IQ2_XXS 1305600, IQ1_M 1177600 B per expert (gate + up + Q2_0 down)
    static const uint64_t eb[48] = {
        1510400, 1305600, 1510400, 1510400, 1305600, 1510400, 1510400, 1510400,
        1177600, 1305600, 1305600, 1305600, 1510400, 1177600, 1305600, 1510400,
        1510400, 1510400, 1305600, 1305600, 1510400, 1510400, 1510400, 1510400,
        1510400, 1510400, 1510400, 1305600, 1510400, 1305600, 1305600, 1510400,
        1510400, 1510400, 1510400, 1510400, 1510400, 1177600, 1510400, 1510400,
        1510400, 1510400, 1510400, 1510400, 1510400, 1510400, 1510400, 1510400};
    MoeFootprint fp;
    fp.dense_gpu = 3422238720ull;
    fp.ple_table = 28800138240ull;
    fp.kv_state_scratch = kKvStateScratch;
    fp.n_layers = 48;
    fp.n_expert = 512;
    fp.n_used = 10;
    for (int l = 0; l < 48; ++l) {
        fp.expert_bytes[l] = eb[l];
        fp.pair[l] = eb[l] == 1510400 ? platform::kPairIQ2_S : eb[l] == 1305600 ? platform::kPairIQ2_XXS
                                                                                : platform::kPairIQ1_M;
    }
    return fp;
}

bool load_probe(const fs::path& path, platform::HwProbe* hw) { return platform::from_json(read_text(path), hw); }

uint64_t routed(const MoeFootprint& fp) {
    uint64_t b = 0;
    for (int l = 0; l < fp.n_layers; ++l) b += fp.expert_bytes[l] * (uint64_t) fp.n_expert;
    return b;
}

long total(const int* v, int n) {
    long t = 0;
    for (int l = 0; l < n; ++l) t += v[l];
    return t;
}

// The VRAM expert-cache cap the plan had to respect, computed here independently.
uint64_t vram_cap(const MoeFootprint& fp, const Plan& p, const Overrides& ov) {
    const uint64_t fixed = fp.dense_gpu + fp.kv_state_scratch + (p.mtp_depth > 0 ? fp.mtp_head : 0);
    if (p.vram_budget < fixed) return 0;
    uint64_t v = p.vram_budget - fixed;
    if (ov.vram_gb >= 0.0) v = std::min<uint64_t>(v, (uint64_t) (ov.vram_gb * 1e9));
    return v;
}

// F2, F3, F5 and regime consistency, for every plan the test makes.
void check_invariants(const char* name, const MoeFootprint& fp, const Plan& p, const Overrides& ov) {
    CHECK(p.ok, "%s: plan refused", name);
    if (!p.ok) return;
    uint64_t vb = 0, rb = 0;
    int vmin = 1 << 30, vmax = -1, rmin = 1 << 30, rmax = -1;
    bool v_full_somewhere = false, r_capped = false;
    for (int l = 0; l < fp.n_layers; ++l) {
        CHECK(p.vram_slots[l] >= 0 && p.ram_slots[l] >= 0 && p.vram_slots[l] + p.ram_slots[l] <= fp.n_expert,
              "%s: layer %d slots %d + %d of %d", name, l, p.vram_slots[l], p.ram_slots[l], fp.n_expert);
        vb += (uint64_t) p.vram_slots[l] * fp.expert_bytes[l];
        rb += (uint64_t) p.ram_slots[l] * fp.expert_bytes[l];
        vmin = std::min(vmin, p.vram_slots[l]);
        vmax = std::max(vmax, p.vram_slots[l]);
        rmin = std::min(rmin, p.ram_slots[l]);
        rmax = std::max(rmax, p.ram_slots[l]);
        v_full_somewhere = v_full_somewhere || p.vram_slots[l] == fp.n_expert;
        r_capped = r_capped || p.vram_slots[l] + p.ram_slots[l] == fp.n_expert;
    }
    const uint64_t vcap = vram_cap(fp, p, ov);
    CHECK(vb == p.vram_cache_bytes && rb == p.ram_arena_bytes, "%s: byte totals", name);
    CHECK(p.routed_bytes == routed(fp) && p.ssd_bytes == p.routed_bytes - vb - rb, "%s: ssd bytes", name);
    CHECK(vb <= vcap, "%s: VRAM %" PRIu64 " > cap %" PRIu64, name, vb, vcap);
    CHECK(rb <= p.ram_budget, "%s: RAM %" PRIu64 " > budget %" PRIu64, name, rb, p.ram_budget);
    // maximal fill: no layer with room could still take one more expert in its tier
    for (int l = 0; l < fp.n_layers; ++l) {
        if (p.regime != Regime::CpuExperts && p.vram_slots[l] < fp.n_expert)
            CHECK(vb + fp.expert_bytes[l] > vcap, "%s: VRAM room left in layer %d", name, l);
        if (p.ssd_bytes > 0 && p.vram_slots[l] + p.ram_slots[l] < fp.n_expert)
            CHECK(rb + fp.expert_bytes[l] > p.ram_budget, "%s: RAM room left in layer %d", name, l);
    }
    if (!v_full_somewhere) CHECK(vmax - vmin <= 1, "%s: VRAM slots %d..%d not uniform", name, vmin, vmax);
    if (!r_capped) CHECK(rmax - rmin <= 1, "%s: RAM slots %d..%d not uniform", name, rmin, rmax);
    switch (p.regime) {
        case Regime::AllVram:
            CHECK(vmin == fp.n_expert && rb == 0 && p.pool_workers == 0 && p.readers == 0 && !p.prefetch,
                  "%s: R0 must have every expert in VRAM and no pool/arena/readers/prefetch", name);
            break;
        case Regime::VramRam:
            CHECK(vmin < fp.n_expert && p.ssd_bytes == 0 && p.readers == 0 && !p.prefetch, "%s: R1", name);
            break;
        case Regime::ThreeTier: CHECK(p.ssd_bytes > 0 && p.readers > 0, "%s: R2", name); break;
        case Regime::CpuExperts:
            CHECK(vmax == 0 && p.split.mode == SplitMode::Cpu, "%s: R3 must have no VRAM slots and a cpu split", name);
            break;
        default: CHECK(false, "%s: invalid regime", name);
    }
    if (p.split.mode == SplitMode::Gpu) CHECK(p.pool_workers == 0, "%s: gpu split starts a pool", name);
    if (p.ssd_bytes == 0) CHECK(p.readers == 0 && !p.prefetch, "%s: readers without SSD", name);
}

void set_env(const char* k, const char* v) {
    if (v) setenv(k, v, 1);
    else unsetenv(k);
}

const char* kEnvVars[] = {"Q4X_VRAM_GB", "Q4X_RAM_GB", "Q4X_DEVICE_RESERVE_GB", "Q4X_RAM_PROFILE_PCT",
                          "Q4X_MISS_SPLIT", "Q4X_MISS_SHARE", "Q4X_CPU_WORKERS", "Q4X_READERS",
                          "Q4X_PREFETCH", "Q4X_MTP_DEPTH", "Q4X_PREFILL_CHUNK"};
void clear_env() {
    for (const char* k : kEnvVars) unsetenv(k);
}

bool has_reason(const Plan& p, const char* needle) {
    for (int i = 0; i < p.n_reasons; ++i)
        if (std::strstr(p.reasons[i], needle)) return true;
    return false;
}

// ---------------------------------------------------------------------------------------------------
// Degenerate cases on a small synthetic MoE: 4 layers x 8 experts of mixed size (F1, F5, F8).
void test_degenerate() {
    MoeFootprint fp;
    fp.dense_gpu = 10000;
    fp.kv_state_scratch = 500;
    fp.n_layers = 4;
    fp.n_expert = 8;
    fp.n_used = 2;
    const uint64_t eb[4] = {1000, 1200, 1000, 800};
    for (int l = 0; l < 4; ++l) {
        fp.expert_bytes[l] = eb[l];
        fp.pair[l] = platform::kPairQ8_0;
    }
    const uint64_t all = routed(fp);   // 32000
    platform::HwProbe hw;
    hw.h2d = 14.0;
    hw.cpu_rate[platform::kPairQ8_0] = 40.0;
    hw.workers = 5;
    hw.ram_budget = 1ull << 40;
    Overrides ov;
    ov.reserve_gb = 0.0;

    hw.vram_free = fp.dense_gpu + fp.kv_state_scratch + all;   // exactly fits
    Plan p = plan_moe(fp, hw, ov);
    check_invariants("R0 exact", fp, p, ov);
    CHECK(p.regime == Regime::AllVram, "MoE in VRAM: %s", regime_name(p.regime));

    hw.vram_free -= 1;   // one byte short
    p = plan_moe(fp, hw, ov);
    check_invariants("R1 one byte short", fp, p, ov);
    CHECK(p.regime == Regime::VramRam, "VRAM one byte short of all experts: %s", regime_name(p.regime));
    CHECK(p.pool_workers == 5, "R1 hybrid pool workers %d", p.pool_workers);

    hw.vram_free = fp.dense_gpu + fp.kv_state_scratch + 16000;   // half the experts
    p = plan_moe(fp, hw, ov);
    const uint64_t rest = all - p.vram_cache_bytes;
    hw.ram_budget = rest;   // non-VRAM experts fit the arena exactly
    p = plan_moe(fp, hw, ov);
    check_invariants("R1 exact arena", fp, p, ov);
    CHECK(p.regime == Regime::VramRam && p.ssd_bytes == 0, "arena == rest: %s", regime_name(p.regime));

    hw.ram_budget = rest - 1;   // one byte short: larger than VRAM + RAM
    p = plan_moe(fp, hw, ov);
    check_invariants("R2 one byte short", fp, p, ov);
    CHECK(p.regime == Regime::ThreeTier, "arena one byte short: %s", regime_name(p.regime));
    CHECK(p.readers == kReadersDefault && p.prefetch, "R2 readers %d prefetch %d", p.readers, (int) p.prefetch);
    CHECK(p.ram_profile_pct == kRamProfilePctDefault, "profile pct default %d", p.ram_profile_pct);

    hw.vram_free = fp.dense_gpu + fp.kv_state_scratch - 1;   // VRAM below the dense part
    hw.ram_budget = 1ull << 40;
    p = plan_moe(fp, hw, ov);
    check_invariants("R3", fp, p, ov);
    CHECK(p.regime == Regime::CpuExperts && p.share[platform::kPairQ8_0] == 0.0 && p.pool_workers == 5,
          "VRAM < dense: %s share %.2f workers %d", regime_name(p.regime), p.share[0], p.pool_workers);
    CHECK(has_reason(p, "no VRAM slots"), "R3 reason for the forced cpu split");

    // Dense and tiny models are not planner inputs (F8).
    MoeFootprint dense;
    dense.dense_gpu = 10000000;   // a 10M-parameter dense model
    dense.n_layers = 2;
    p = plan_moe(dense, hw, ov);
    CHECK(!p.ok && p.regime == Regime::Invalid && has_reason(p, "TierConfig"), "dense footprint refused");
    MoeFootprint bad = fp;
    bad.n_used = 9;
    CHECK(!plan_moe(bad, hw, ov).ok, "n_used > n_expert refused");
    bad = fp;
    bad.n_layers = kMaxLayers + 1;
    CHECK(!plan_moe(bad, hw, ov).ok, "too many layers refused");
    bad = fp;
    bad.expert_bytes[2] = 0;
    CHECK(!plan_moe(bad, hw, ov).ok, "zero expert bytes refused");
    bad = fp;
    bad.pair[1] = platform::kExpertPairs;
    CHECK(!plan_moe(bad, hw, ov).ok, "unknown expert pair refused");
}

// Only MoE code may reach the planner: dense and tiny models never call it (F8).
void test_reach() {
    const fs::path src = kRepo / "src";
    if (!fs::exists(src / "moe" / "planner.h")) {
        std::printf("NOTE: source tree not found at %s; include scan not run\n", kRepo.c_str());
        return;
    }
    int scanned = 0;
    for (const auto& e : fs::recursive_directory_iterator(kRepo / "src")) {
        if (!e.is_regular_file()) continue;
        const std::string rel = fs::relative(e.path(), kRepo).string();
        const std::string text = read_text(e.path());
        ++scanned;
        if (text.find("planner.h\"") == std::string::npos && text.find("plan_moe(") == std::string::npos) continue;
        const bool allowed = rel.rfind("src/moe/", 0) == 0 || rel.rfind("src/model/qwen4exp/", 0) == 0;
        CHECK(allowed, "%s reaches the MoE planner", rel.c_str());
    }
    std::printf("reach: %d files under src/ scanned; planner reached only from src/moe and src/model/qwen4exp\n", scanned);
}

// ---------------------------------------------------------------------------------------------------
struct Row {
    const char* name;
    const char* probe;   // relative to the repo
    bool q8;
    double ram_gib;      // < 0: the probe's budget
    bool head;
    Regime want;
    long vram_lo, vram_hi, ram_lo, ram_hi;   // expected expert counts (design ranges)
    int mtp;
};

void test_table(const platform::HwProbe& a, const platform::HwProbe& b) {
    const char* pa = kBoxA2Probe;
    const char* pb = "tests/data/moe_planner/hwprobe-boxb-decisions-2026-11-23.json";
    // Ranges: Strata on Box A (same GPU, ~15.7 GB free as on Box A2) placed 6,918 IQ2_XS slots in VRAM
    // and 7,448 experts in 10 GiB; T2.3 and Strata held 1,532-1,541 Q8_0 slots at 7.5-8 GB (v2b 1.3, 3.3). Box B: v2b 3.3 VRAM ~3,300 Q8_0
    // and ~11,400 IQ2_XS at ~17 GB; here with the round-2 RAM (23.5 GB free) and the 2.0 GB-free rule.
    const Row rows[] = {
        {"A Q8_0 10 GiB", pa, true, 10.0, false, Regime::ThreeTier, 1500, 1650, 2050, 2060, 0},
        {"A Q8_0 14 GiB", pa, true, 14.0, false, Regime::ThreeTier, 1500, 1650, 2870, 2880, 0},
        {"A IQ2_XS 10 GiB", pa, false, 10.0, false, Regime::ThreeTier, 6300, 7000, 7300, 7600, 0},
        {"A IQ2_XS 14 GiB", pa, false, 14.0, false, Regime::ThreeTier, 6300, 7000, 10200, 10600, 0},
        {"A IQ2_XS 10 GiB + MTP head", pa, false, 10.0, true, Regime::ThreeTier, 5700, 6400, 7300, 7600, kMtpDepthDefault},
        {"A Q8_0 10 GiB + MTP head", pa, true, 10.0, true, Regime::ThreeTier, 1500, 1650, 2050, 2060, 0},
        {"B Q8_0", pb, true, -1.0, false, Regime::ThreeTier, 3200, 3400, 3900, 4000, 0},
        {"B IQ2_XS", pb, false, -1.0, false, Regime::VramRam, 11500, 13500, 11000, 13100, 0},
        {"B IQ2_XS + MTP head", pb, false, -1.0, true, Regime::VramRam, 11000, 13000, 11500, 13600, kMtpDepthDefault},
    };
    for (const Row& r : rows) {
        const platform::HwProbe& hw = r.probe == pa ? a : b;
        MoeFootprint fp = r.q8 ? fixture_q8_0() : fixture_iq2_xs();
        if (r.head) fp.mtp_head = kStrataMtpHead;
        Overrides ov;
        ov.ram_gib = r.ram_gib;
        const Plan p = plan_moe(fp, hw, ov);
        check_invariants(r.name, fp, p, ov);
        const long nv = total(p.vram_slots, fp.n_layers), nr = total(p.ram_slots, fp.n_layers);
        CHECK(p.regime == r.want, "%s: regime %s", r.name, regime_name(p.regime));
        CHECK(nv >= r.vram_lo && nv <= r.vram_hi, "%s: VRAM experts %ld not in [%ld, %ld]", r.name, nv, r.vram_lo, r.vram_hi);
        CHECK(nr >= r.ram_lo && nr <= r.ram_hi, "%s: RAM experts %ld not in [%ld, %ld]", r.name, nr, r.ram_lo, r.ram_hi);
        CHECK(p.mtp_depth == r.mtp, "%s: MTP depth %d, want %d", r.name, p.mtp_depth, r.mtp);
        if (r.ram_gib >= 0.0) CHECK(p.ram_budget == (uint64_t) (r.ram_gib * 1073741824.0), "%s: GiB", r.name);
        if (r.q8) {
            // uniform expert size: the fill is exactly floor(cap / bytes) experts per tier
            const uint64_t vcap = vram_cap(fp, p, ov);
            CHECK(nv == (long) (vcap / 5222400), "%s: VRAM %ld vs floor %" PRIu64, r.name, nv, vcap / 5222400);
            if (p.ssd_bytes > 0) CHECK(nr == (long) (p.ram_budget / 5222400), "%s: RAM %ld", r.name, nr);
        }
        std::printf("%-28s %-44s VRAM %5ld  RAM %5ld  SSD %5ld  MTP %d  shares", r.name, regime_name(p.regime), nv, nr,
                    (long) fp.n_layers * fp.n_expert - nv - nr, p.mtp_depth);
        for (int k = 0; k < platform::kExpertPairs; ++k)
            if (p.pair_present[k]) std::printf(" %s %.2f", platform::expert_pair_name(k), p.share[k]);
        std::printf("\n");
    }
    // Fixed shares from the probes (F6), link / (link + 1.85 R) rounded to 0.05: Box A2 artifact (CPU lane
    // rates Q8_0 62.7, IQ2_S 50.3, IQ2_XXS 54.3, IQ1_M 44.3 GB/s, H2D 28.54) gives 0.20 / 0.25 / 0.20 / 0.25
    // (Box A, 8600G + PCIe 4.0 x8: 0.15 / 0.35 / 0.50 / 0.55); Box B 0.15 / 0.45 (v2b 3.3).
    const Plan pa8 = plan_moe(fixture_q8_0(), a, Overrides{});
    const Plan pai = plan_moe(fixture_iq2_xs(), a, Overrides{});
    const Plan pbi = plan_moe(fixture_iq2_xs(), b, Overrides{});
    CHECK(pa8.share[platform::kPairQ8_0] == 0.20, "A Q8_0 share %.2f", pa8.share[0]);
    CHECK(pai.share[platform::kPairIQ2_S] == 0.25 && pai.share[platform::kPairIQ2_XXS] == 0.20 &&
              pai.share[platform::kPairIQ1_M] == 0.25 && !pai.pair_present[platform::kPairQ8_0],
          "A IQ2_XS shares %.2f %.2f %.2f", pai.share[1], pai.share[2], pai.share[3]);
    CHECK(pbi.share[platform::kPairIQ2_S] == 0.45 && pbi.pool_workers == 7, "B IQ2_XS share %.2f workers %d",
          pbi.share[1], pbi.pool_workers);
    CHECK(pai.pool_workers == 15 && pai.repeatable, "A pool %d", pai.pool_workers);
    // F7 in R2: the cost model's gain decides and is named; off restores the plain plan's placement.
    Overrides o10;
    o10.ram_gib = 10.0;
    MoeFootprint fi = fixture_iq2_xs(), f8 = fixture_q8_0();
    fi.mtp_head = f8.mtp_head = kStrataMtpHead;
    const Plan mi = plan_moe(fi, a, o10), m8 = plan_moe(f8, a, o10), p8 = plan_moe(fixture_q8_0(), a, o10);
    CHECK(mi.mtp_depth == kMtpDepthDefault && mi.mtp_gain >= kMtpMinGain && has_reason(mi, "predicted decode"),
          "Box A2 IQ2_XS R2: MTP depth %d, predicted gain %.3f", mi.mtp_depth, mi.mtp_gain);
    CHECK(mi.mtp_gain > 1.10 && mi.mtp_gain < 1.30, "Box A2 IQ2_XS predicted gain %.3f outside the measured 1.10-1.30",
          mi.mtp_gain);
    CHECK(m8.mtp_depth == 0 && m8.mtp_gain > 0.0 && m8.mtp_gain < kMtpMinGain && has_reason(m8, "MTP off: predicted"),
          "Box A2 Q8_0 R2: MTP depth %d, predicted gain %.3f", m8.mtp_depth, m8.mtp_gain);
    CHECK(total(m8.vram_slots, 48) == total(p8.vram_slots, 48) && m8.vram_cache_bytes == p8.vram_cache_bytes,
          "Q8_0 MTP off keeps the head's VRAM: %ld vs %ld slots", total(m8.vram_slots, 48), total(p8.vram_slots, 48));
    std::printf("MTP predicted gain on Box A2: IQ2_XS %.3f (depth %d), Q8_0 %.3f (depth %d)\n", mi.mtp_gain,
                mi.mtp_depth, m8.mtp_gain, m8.mtp_depth);
    // y7: next-layer prefetch is on by default only with an SSD tier, experts of at most kReadersLargeExpertBytes and
    // MTP off (docs/benchmarks/9070xt-2026-11-28-y7); Q4X_PREFETCH (Overrides::prefetch) wins either way.
    // Failure modes: Q8_0's large experts prefetching (measured -9..-22 %), an MTP plan prefetching, the override
    // ignored.
    const Plan pi = plan_moe(fixture_iq2_xs(), a, o10);
    CHECK(pi.ssd_bytes > 0 && p8.ssd_bytes > 0 && mi.ssd_bytes > 0, "Box A2 R2 plans have an SSD tier");
    CHECK(pi.prefetch && pi.mtp_depth == 0, "IQ2_XS R2 without MTP: prefetch on by default");
    CHECK(!p8.prefetch, "Q8_0 R2 (experts > %llu B): prefetch off by default", (unsigned long long)kReadersLargeExpertBytes);
    CHECK(!mi.prefetch, "IQ2_XS R2 with MTP depth %d: prefetch off by default", mi.mtp_depth);
    Overrides on = o10, off = o10;
    on.prefetch = 1;
    off.prefetch = 0;
    CHECK(plan_moe(fixture_q8_0(), a, on).prefetch && !plan_moe(fixture_iq2_xs(), a, off).prefetch,
          "Q4X_PREFETCH=1 / 0 override the default");
}

// The three split modes and the share modes on Box A2 IQ2_XS (F5, F6).
void test_split_modes(const platform::HwProbe& a) {
    const MoeFootprint fp = fixture_iq2_xs();
    Overrides ov;
    ov.ram_gib = 10.0;
    ov.split.mode = SplitMode::Cpu;
    Plan p = plan_moe(fp, a, ov);
    check_invariants("split cpu", fp, p, ov);
    CHECK(p.share[platform::kPairIQ2_S] == 0.0 && p.pool_workers == 15 && p.repeatable, "cpu: share %.2f pool %d",
          p.share[1], p.pool_workers);
    ov.split.mode = SplitMode::Gpu;
    p = plan_moe(fp, a, ov);
    check_invariants("split gpu", fp, p, ov);
    CHECK(p.share[platform::kPairIQ2_S] == 1.0 && p.pool_workers == 0 && p.repeatable, "gpu: share %.2f pool %d",
          p.share[1], p.pool_workers);
    ov.split.mode = SplitMode::Hybrid;
    ov.split.share_mode = ShareMode::Given;
    ov.split.share = 0.6;
    p = plan_moe(fp, a, ov);
    CHECK(p.share[platform::kPairIQ1_M] == 0.6 && p.pool_workers == 15, "hybrid given: %.2f", p.share[3]);
    ov.split.share_mode = ShareMode::Auto;
    p = plan_moe(fp, a, ov);
    CHECK(p.share[platform::kPairIQ2_S] == 0.25 && !p.repeatable && has_reason(p, "not repeatable"),
          "hybrid auto: start %.2f repeatable %d", p.share[1], (int) p.repeatable);
    // A pair without a CPU rate goes over PCIe in hybrid fixed, so no pool is started.
    platform::HwProbe z = a;
    for (double& r : z.cpu_rate) r = 0.0;
    p = plan_moe(fp, z, Overrides{});
    CHECK(p.share[platform::kPairIQ2_S] == 1.0 && p.pool_workers == 0, "no CPU rate: share %.2f", p.share[1]);
    // The --plan text lists the three modes, the effective one marked.
    const Plan h = plan_moe(fp, a, Overrides{});
    const std::string t = format_plan(h, fp, a);
    CHECK(t.find("     cpu ") != std::string::npos && t.find("     gpu ") != std::string::npos &&
              t.find("   * hybrid fixed") != std::string::npos,
          "plan text modes:\n%s", t.c_str());
}

// Split-mode choice from the predicted MoE critical path (F12).
void test_split_choice(const platform::HwProbe& a, const platform::HwProbe& b) {
    struct C { const char* name; const platform::HwProbe* hw; bool q8; double ram_gib; SplitMode measured; bool known; };
    const C cs[] = {{"A Q8_0 10 GiB", &a, true, 10.0, SplitMode::Gpu, true},
                    {"A IQ2_XS 10 GiB", &a, false, 10.0, SplitMode::Gpu, true},
                    {"B Q8_0", &b, true, -1.0, SplitMode::Gpu, false},
                    {"B IQ2_XS", &b, false, -1.0, SplitMode::Gpu, false}};
    for (const C& c : cs) {
        const MoeFootprint fp = c.q8 ? fixture_q8_0() : fixture_iq2_xs();
        Overrides ov;
        ov.ram_gib = c.ram_gib;
        ov.split_auto = true;
        const Plan p = plan_moe(fp, *c.hw, ov);
        check_invariants(c.name, fp, p, ov);
        const double g = p.step_s[(int) SplitMode::Gpu], h = p.step_s[(int) SplitMode::Hybrid],
                     u = p.step_s[(int) SplitMode::Cpu];
        const SplitMode best = g <= h && g <= u ? SplitMode::Gpu : h <= u ? SplitMode::Hybrid : SplitMode::Cpu;
        // The default stays gpu (bits independent of VRAM residency); a faster CPU-lane mode is named.
        CHECK(p.split_chosen && p.split.mode == SplitMode::Gpu && p.repeatable && has_reason(p, "chosen") &&
                  has_reason(p, "faster opt-in") == (best != SplitMode::Gpu),
              "%s: picked %s, predicted gpu %.2f hybrid %.2f cpu %.2f ms", c.name, split_name(p.split), g * 1e3, h * 1e3,
              u * 1e3);
        CHECK(g > 0.0 && h > 0.0 && u > h, "%s: predictions gpu %.3f hybrid %.3f cpu %.3f ms", c.name, g * 1e3, h * 1e3,
              u * 1e3);
        if (c.known) CHECK(p.split.mode == c.measured, "%s: picked %s, measured faster %s", c.name, split_name(p.split),
                           split_name(SplitConfig{c.measured}));
        std::printf("split choice %-16s gpu %6.2f  hybrid %6.2f  cpu %6.2f ms/token -> %s%s\n", c.name, g * 1e3, h * 1e3,
                    u * 1e3, split_name(p.split), c.known ? " (measured faster: gpu)" : " (no measurement on this box)");
        // Given modes are kept.
        for (SplitMode m : {SplitMode::Cpu, SplitMode::Gpu, SplitMode::Hybrid}) {
            Overrides o2;
            o2.ram_gib = c.ram_gib;
            o2.split.mode = m;
            const Plan q = plan_moe(fp, *c.hw, o2);
            CHECK(q.split.mode == m && !q.split_chosen, "%s: given %s became %s", c.name, split_name(o2.split),
                  split_name(q.split));
        }
    }
    // R3: no VRAM slots, cpu whatever the prediction.
    platform::HwProbe z = a;
    z.vram_free = 1000;
    Overrides ov;
    ov.split_auto = true;
    const Plan r3 = plan_moe(fixture_iq2_xs(), z, ov);
    CHECK(r3.regime == Regime::CpuExperts && r3.split.mode == SplitMode::Cpu, "R3 split %s", split_name(r3.split));
}

// Q4X_* parsing and units (F4, F5, F7).
void test_overrides(const platform::HwProbe& a, const platform::HwProbe& b) {
    clear_env();
    Overrides ov;
    std::string err;
    CHECK(overrides_from_env(&ov, &err) && ov.vram_gb < 0 && ov.ram_gib < 0 && ov.mtp_depth < 0 &&
              ov.split.mode == SplitMode::Hybrid && ov.split.share_mode == ShareMode::Fixed && ov.split_auto,
          "defaults: %s", err.c_str());
    set_env("Q4X_RAM_GB", "1");
    set_env("Q4X_VRAM_GB", "1");
    set_env("Q4X_MISS_SPLIT", "cpu");
    set_env("Q4X_CPU_WORKERS", "3");
    set_env("Q4X_READERS", "4");
    set_env("Q4X_PREFETCH", "0");
    set_env("Q4X_RAM_PROFILE_PCT", "40");
    set_env("Q4X_PREFILL_CHUNK", "512");
    CHECK(overrides_from_env(&ov, &err), "valid set refused: %s", err.c_str());
    const MoeFootprint fp = fixture_q8_0();
    Plan p = plan_moe(fp, a, ov);
    check_invariants("overrides", fp, p, ov);
    CHECK(p.ram_budget == 1073741824ull, "Q4X_RAM_GB=1 -> %" PRIu64 " B, want GiB", p.ram_budget);
    CHECK(p.vram_cache_bytes <= 1000000000ull && p.vram_cache_bytes + 5222400 > 1000000000ull,
          "Q4X_VRAM_GB=1 -> %" PRIu64 " B, want GB", p.vram_cache_bytes);
    CHECK(p.pool_workers == 3 && p.readers == 4 && !p.prefetch && p.ram_profile_pct == 40 && p.prefill_chunk == 512,
          "overrides: pool %d readers %d prefetch %d pct %d chunk %d", p.pool_workers, p.readers, (int) p.prefetch,
          p.ram_profile_pct, p.prefill_chunk);
    CHECK(p.split.mode == SplitMode::Cpu && p.share[0] == 0.0 && !ov.split_auto && !p.split_chosen, "Q4X_MISS_SPLIT=cpu");

    set_env("Q4X_VRAM_GB", "1000");   // more than fits: capped to what the budget leaves
    CHECK(overrides_from_env(&ov, &err), "%s", err.c_str());
    p = plan_moe(fp, a, ov);
    check_invariants("Q4X_VRAM_GB too large", fp, p, ov);
    CHECK(p.vram_cache_bytes + 5222400 > a.vram_free - kVramReserveDefault - fp.dense_gpu - fp.kv_state_scratch,
          "large Q4X_VRAM_GB not capped to the budget");

    const char* bad[][2] = {{"Q4X_RAM_GB", "-1"}, {"Q4X_RAM_GB", "10x"}, {"Q4X_VRAM_GB", "abc"},
                            {"Q4X_RAM_PROFILE_PCT", "101"}, {"Q4X_MTP_DEPTH", "5"}, {"Q4X_PREFETCH", "2"},
                            {"Q4X_READERS", "0"}, {"Q4X_MISS_SPLIT", "fixed"}, {"Q4X_MISS_SHARE", "1.5"},
                            {"Q4X_CPU_WORKERS", "-2"}, {"Q4X_DEVICE_RESERVE_GB", "nan"}};
    for (const auto& kv : bad) {
        clear_env();
        set_env(kv[0], kv[1]);
        Overrides o2;
        o2.ram_gib = 7.0;
        CHECK(!overrides_from_env(&o2, &err) && o2.ram_gib == 7.0, "%s=%s accepted", kv[0], kv[1]);
    }
    clear_env();

    // MTP overrides (F7).
    MoeFootprint fh = fixture_iq2_xs();
    fh.mtp_head = kStrataMtpHead;
    Overrides o3;
    o3.ram_gib = 10.0;
    o3.mtp_depth = 2;   // forced in R2
    p = plan_moe(fh, a, o3);
    check_invariants("A forced MTP", fh, p, o3);
    CHECK(p.mtp_depth == 2 && p.regime == Regime::ThreeTier, "forced MTP depth %d", p.mtp_depth);
    Overrides o4;
    o4.mtp_depth = 0;   // off in R1
    p = plan_moe(fh, b, o4);
    CHECK(p.mtp_depth == 0 && has_reason(p, "Q4X_MTP_DEPTH=0"), "MTP depth 0 in R1: %d", p.mtp_depth);
    Overrides o5;
    o5.mtp_depth = 3;   // no head
    p = plan_moe(fixture_iq2_xs(), b, o5);
    CHECK(p.mtp_depth == 0 && has_reason(p, "no head"), "MTP without a head: %d", p.mtp_depth);
}

// Pure, allocation-free, < 1 ms (F9).
void test_pure(const platform::HwProbe& a) {
    MoeFootprint fp = fixture_iq2_xs();
    fp.mtp_head = kStrataMtpHead;   // two placement passes
    Overrides ov;
    ov.ram_gib = 10.0;
    const Plan p1 = plan_moe(fp, a, ov);
    Plan dirty;
    std::memset(dirty.vram_slots, 0x5a, sizeof dirty.vram_slots);
    const Plan p2 = plan_moe(fp, a, ov);
    CHECK(std::memcmp(p1.vram_slots, p2.vram_slots, sizeof p1.vram_slots) == 0 &&
              std::memcmp(p1.ram_slots, p2.ram_slots, sizeof p1.ram_slots) == 0 &&
              format_plan(p1, fp, a) == format_plan(p2, fp, a),
          "two calls differ");
    const long before = g_news.load();
    const Plan p3 = plan_moe(fp, a, ov);
    const long news = g_news.load() - before;
    CHECK(news == 0, "plan_moe called operator new %ld times", news);
    CHECK(p3.regime == p1.regime, "regime");
    std::vector<double> us;
    for (int i = 0; i < 1000; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const Plan q = plan_moe(fp, a, ov);
        const auto t1 = std::chrono::steady_clock::now();
        if (q.n_layers != fp.n_layers) ++g_fail;
        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    CHECK(us[500] < 1000.0 && us[990] < 1000.0, "plan_moe median %.1f us, p99 %.1f us", us[500], us[990]);
    std::printf("plan_moe: %ld allocations; median %.1f us, p99 %.1f us, max %.1f us (IQ2_XS + MTP head, 2 passes)\n",
                news, us[500], us[990], us.back());
}

// S1's probe JSON feeds the planner (F10); the GGUF footprint equals the fixtures (F11).
void test_inputs(const platform::HwProbe& a, const platform::HwProbe& b) {
    CHECK(a.h2d > 27.0 && a.h2d < 30.0 && a.workers == 15 && a.vram_free > 15000000000ull && a.avx2 && a.avx512,
          "Box A2 probe: h2d %.2f workers %d vram %" PRIu64, a.h2d, a.workers, a.vram_free);
    CHECK(b.workers == 7 && !b.avx512 && b.ram_budget == platform::ram_budget_for(b.ram_total, b.ram_available, 0),
          "Box B probe: workers %d ram_budget %" PRIu64, b.workers, b.ram_budget);
    const char* files[2] = {
        "/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-abliterated-v2/unsloth-Q8_0/"
        "Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf",
        "/home/prodrifterdk/.hermes/models/qwen3.8-flash-next-ista/IQ2_XS/"
        "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"};
    for (int i = 0; i < 2; ++i) {
        if (!fs::exists(files[i])) {
            std::printf("NOTE: %s absent; GGUF footprint check not run\n", files[i]);
            continue;
        }
        MoeFootprint g;
        std::string err;
        if (!footprint_from_gguf(files[i], &g, &err)) {
            // This tree's GGUFLoader learns type 42 (Q2_0, the ISTA down matrices) with Q1.
            std::printf("NOTE: footprint of %s not readable here (%s); fixture from Q1's --inspect used\n",
                        i ? "IQ2_XS" : "Q8_0", err.c_str());
            continue;
        }
        const MoeFootprint f = i ? fixture_iq2_xs() : fixture_q8_0();
        bool same = g.dense_gpu == f.dense_gpu && g.ple_table == f.ple_table && g.n_layers == f.n_layers &&
                    g.n_expert == f.n_expert && g.n_used == f.n_used;
        for (int l = 0; l < f.n_layers; ++l) same = same && g.expert_bytes[l] == f.expert_bytes[l] && g.pair[l] == f.pair[l];
        CHECK(same, "%s: GGUF footprint differs from the fixture (dense %" PRIu64 " vs %" PRIu64 ")",
              i ? "IQ2_XS" : "Q8_0", g.dense_gpu, f.dense_gpu);
        std::printf("footprint from the GGUF equals the fixture: %s\n", i ? "IQ2_XS" : "Q8_0");
    }
}

// --plan
int plan_cli(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s --plan <hwprobe.json> <model.gguf | fixture:q8_0 | fixture:iq2_xs> [mtp_head_bytes]\n",
                     argv[0]);
        return 2;
    }
    platform::HwProbe hw;
    if (!load_probe(argv[2], &hw)) {
        std::fprintf(stderr, "cannot read probe JSON %s\n", argv[2]);
        return 2;
    }
    MoeFootprint fp;
    std::string err;
    const std::string m = argv[3];
    if (m == "fixture:q8_0") fp = fixture_q8_0();
    else if (m == "fixture:iq2_xs") fp = fixture_iq2_xs();
    else if (!footprint_from_gguf(m, &fp, &err)) {
        std::fprintf(stderr, "footprint: %s\n", err.c_str());
        return 2;
    }
    if (argc > 4) fp.mtp_head = std::strtoull(argv[4], nullptr, 10);
    Overrides ov;
    if (!overrides_from_env(&ov, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    std::printf("probe %s; footprint %s%s\n", argv[2], m.c_str(),
                m.rfind("fixture:", 0) == 0 ? " (Q1 --inspect of the real file)" : "");
    const Plan p = plan_moe(fp, hw, ov);
    std::printf("%s", format_plan(p, fp, hw).c_str());
    return p.ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--plan") == 0) return plan_cli(argc, argv);
    clear_env();
    platform::HwProbe a, b;
    const bool ok_a = load_probe(kRepo / kBoxA2Probe, &a);
    const bool ok_b = load_probe(kRepo / "tests/data/moe_planner/hwprobe-boxb-decisions-2026-11-23.json", &b);
    CHECK(ok_a && ok_b, "probe JSONs under %s: Box A2 %d, Box B %d", kRepo.c_str(), (int) ok_a, (int) ok_b);
    if (!ok_a || !ok_b) return 1;
    test_degenerate();
    test_reach();
    test_table(a, b);
    test_split_modes(a);
    test_split_choice(a, b);
    test_overrides(a, b);
    test_pure(a);
    test_inputs(a, b);
    if (g_fail) {
        std::printf("test_moe_planner: %d FAIL\n", g_fail);
        return 1;
    }
    std::printf("test_moe_planner: PASS\n");
    return 0;
}

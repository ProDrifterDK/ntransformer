// Placement planner for MoE models (DESIGN-v2b 3.1, 3.2). Owners: S9, Q8b (prefill part).

#include "planner.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace nt::moe {

namespace {

constexpr double kGB = 1e9;
constexpr double kGiB = 1073741824.0;

#if defined(__GNUC__)
#define NT_PLAN_PRINTF(a, b) __attribute__((format(printf, a, b)))
#else
#define NT_PLAN_PRINTF(a, b)
#endif

void why(Plan* p, const char* fmt, ...) NT_PLAN_PRINTF(2, 3);
void why(Plan* p, const char* fmt, ...) {
    if (p->n_reasons >= kMaxReasons) return;
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(p->reasons[p->n_reasons++], kReasonLen, fmt, ap);
    va_end(ap);
}

// Fills `budget` bytes with the same slot count c in every layer (capped by cap[l]), c as large as fits,
// then one more slot per layer in layer order while it fits. Returns the bytes used.
uint64_t fill(const MoeFootprint& fp, const int* cap, uint64_t budget, int* out) {
    auto bytes_at = [&](int c) {
        uint64_t b = 0;
        for (int l = 0; l < fp.n_layers; ++l) b += (uint64_t) std::min(c, cap[l]) * fp.expert_bytes[l];
        return b;
    };
    int lo = 0, hi = fp.n_expert;   // bytes_at(lo) <= budget
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (bytes_at(mid) <= budget) lo = mid;
        else hi = mid - 1;
    }
    uint64_t used = 0;
    for (int l = 0; l < fp.n_layers; ++l) {
        out[l] = std::min(lo, cap[l]);
        used += (uint64_t) out[l] * fp.expert_bytes[l];
    }
    for (int l = 0; l < fp.n_layers; ++l) {
        if (out[l] < cap[l] && used + fp.expert_bytes[l] <= budget) {
            ++out[l];
            used += fp.expert_bytes[l];
        }
    }
    return used;
}

// Steps 1, 3, 4 for a given MTP reservation. Sets regime, slots and byte totals.
void place(const MoeFootprint& fp, const Overrides& ov, uint64_t mtp_bytes, Plan* p) {
    const uint64_t fixed = fp.dense_gpu + fp.kv_state_scratch + mtp_bytes;
    int cap[kMaxLayers];
    if (p->vram_budget < fixed) {
        p->regime = Regime::CpuExperts;
        p->vram_cache_bytes = 0;
        for (int l = 0; l < fp.n_layers; ++l) {
            p->vram_slots[l] = 0;
            cap[l] = fp.n_expert;
        }
    } else {
        uint64_t v = p->vram_budget - fixed;
        if (ov.vram_gb >= 0.0 && (uint64_t) (ov.vram_gb * kGB) < v) v = (uint64_t) (ov.vram_gb * kGB);
        for (int l = 0; l < fp.n_layers; ++l) cap[l] = fp.n_expert;
        p->vram_cache_bytes = fill(fp, cap, v, p->vram_slots);
        bool all = true;
        for (int l = 0; l < fp.n_layers; ++l) {
            cap[l] = fp.n_expert - p->vram_slots[l];
            all = all && cap[l] == 0;
        }
        if (all) {
            p->regime = Regime::AllVram;
            for (int l = 0; l < fp.n_layers; ++l) p->ram_slots[l] = 0;
            p->ram_arena_bytes = 0;
            p->ssd_bytes = 0;
            return;
        }
        p->regime = Regime::VramRam;   // ThreeTier below when the rest does not fit the arena
    }
    const uint64_t rest = p->routed_bytes - p->vram_cache_bytes;
    if (rest <= p->ram_budget) {
        for (int l = 0; l < fp.n_layers; ++l) p->ram_slots[l] = cap[l];
        p->ram_arena_bytes = rest;
    } else {
        p->ram_arena_bytes = fill(fp, cap, p->ram_budget, p->ram_slots);
        if (p->regime == Regime::VramRam) p->regime = Regime::ThreeTier;
    }
    p->ssd_bytes = p->routed_bytes - p->vram_cache_bytes - p->ram_arena_bytes;
}

// One decode forward pass of T tokens on the placement in p (v2 3.3, gpu lane): the fixed cost and the
// dense weights once, and the routed experts' work, uploads and SSD reads times the union factor of
// the T tokens' experts. Seconds.
double predict_pass(const MoeFootprint& fp, const Plan& p, const platform::HwProbe& hw, int T) {
    double experts = 0.0;
    for (int l = 0; l < fp.n_layers; ++l) {
        const double b = (double) fp.expert_bytes[l];
        const double cv = (double) p.vram_slots[l] / p.n_expert;
        const double cvr = (double) (p.vram_slots[l] + p.ram_slots[l]) / p.n_expert;
        const double m = fp.n_used * (1.0 - std::pow(cv, kMissSkewAlpha));
        const double m_ssd = fp.n_used * (1.0 - std::pow(cvr, kMissSkewAlpha));
        experts += fp.n_used * b / (kGpuExpertGBs * kGB);
        if (hw.h2d > 0.0) experts += m * b / (hw.h2d * kGB);
        if (hw.nvme_rd > 0.0) experts += m_ssd * b / (hw.nvme_rd * kGB);
    }
    return kDecodePassFixedS + (double) fp.dense_gpu / (kGpuExpertGBs * kGB) + kMtpUnion[T] * experts;
}

// Appends one formatted line.
void line(std::string* s, const char* fmt, ...) NT_PLAN_PRINTF(2, 3);
void line(std::string* s, const char* fmt, ...) {
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    *s += b;
    *s += '\n';
}

double gb(uint64_t b) { return (double) b / kGB; }
double gib(uint64_t b) { return (double) b / kGiB; }

} // namespace

double predict_moe_step(const MoeFootprint& fp, const Plan& p, const platform::HwProbe& hw, const SplitConfig& sc) {
    if (p.regime == Regime::AllVram || p.n_expert <= 0) return 0.0;
    double t = 0.0;
    for (int l = 0; l < fp.n_layers; ++l) {
        const double b = (double) fp.expert_bytes[l];
        const double cv = (double) p.vram_slots[l] / p.n_expert;
        const double cvr = (double) (p.vram_slots[l] + p.ram_slots[l]) / p.n_expert;
        const double m = fp.n_used * (1.0 - std::pow(cv, kMissSkewAlpha));      // non-VRAM experts
        const double m_ssd = fp.n_used * (1.0 - std::pow(cvr, kMissSkewAlpha));  // of which SSD reads
        const double r = hw.cpu_rate[fp.pair[l]] * kGB;
        const double share = p.regime == Regime::CpuExperts ? 0.0 : start_share(sc, hw.h2d, hw.cpu_rate[fp.pair[l]]);
        const double n_pcie = m * share, n_cpu = m - n_pcie;
        const double gpu_own = (fp.n_used - n_cpu) * b / (kGpuExpertGBs * kGB);
        const double ssd = hw.nvme_rd > 0.0 ? m_ssd * b / (hw.nvme_rd * kGB) : 0.0;
        const double pcie = hw.h2d > 0.0 ? std::max(0.0, n_pcie * b / (hw.h2d * kGB) - ssd) : 0.0;
        const double cpu = n_cpu > 0.0 ? (r > 0.0 ? kCpuLaneFixedS + n_cpu * b / r : 1.0) : 0.0;
        t += gpu_own + std::max(pcie, cpu - gpu_own);
    }
    return t;
}

const char* regime_name(Regime r) {
    switch (r) {
        case Regime::AllVram: return "R0 all experts in VRAM";
        case Regime::VramRam: return "R1 VRAM + RAM, no SSD on the decode path";
        case Regime::ThreeTier: return "R2 VRAM + RAM + SSD";
        case Regime::CpuExperts: return "R3 VRAM below the dense part, experts on the CPU";
        default: return "invalid";
    }
}

Plan plan_moe(const MoeFootprint& fp, const platform::HwProbe& hw, const Overrides& ov) {
    Plan p;
    p.n_layers = fp.n_layers;
    p.n_expert = fp.n_expert;
    if (fp.n_expert <= 0 || fp.n_used <= 0 || fp.n_used > fp.n_expert || fp.n_layers <= 0 ||
        fp.n_layers > kMaxLayers) {
        why(&p, "not a MoE footprint (layers %d, experts %d, used %d; at most %d layers): dense and tiny "
                "models use TierConfig::compute and never call the planner",
            fp.n_layers, fp.n_expert, fp.n_used, kMaxLayers);
        p.n_layers = 0;
        return p;
    }
    for (int l = 0; l < fp.n_layers; ++l) {
        if (fp.expert_bytes[l] == 0 || fp.pair[l] < 0 || fp.pair[l] >= platform::kExpertPairs) {
            why(&p, "layer %d: expert bytes %" PRIu64 ", pair %d: not a planner input", l, fp.expert_bytes[l],
                fp.pair[l]);
            p.n_layers = 0;
            return p;
        }
        p.routed_bytes += fp.expert_bytes[l] * (uint64_t) fp.n_expert;
        p.pair_present[fp.pair[l]] = true;
    }
    p.ok = true;

    const uint64_t reserve = ov.reserve_gb >= 0.0 ? (uint64_t) (ov.reserve_gb * kGB) : kVramReserveDefault;
    p.vram_budget = hw.vram_free > reserve ? hw.vram_free - reserve : 0;
    p.ram_budget = ov.ram_gib >= 0.0 ? (uint64_t) (ov.ram_gib * kGiB) : hw.ram_budget;
    why(&p, "VRAM budget %.2f GB = free %.2f - reserve %.2f (%s); dense %.2f + KV/state/scratch %.2f GB",
        gb(p.vram_budget), gb(hw.vram_free), gb(reserve), ov.reserve_gb >= 0.0 ? "Q4X_DEVICE_RESERVE_GB" : "2.0 GB-free rule",
        gb(fp.dense_gpu), gb(fp.kv_state_scratch));
    why(&p, "RAM arena budget %.2f GiB (%s)", gib(p.ram_budget),
        ov.ram_gib >= 0.0 ? "Q4X_RAM_GB" : "probe: min(MemAvailable, cgroup) - (2 GiB + RAM/64)");

    // Step 2: MTP head. Kept where no SSD sits on the decode path; in R2 where the predicted decode
    // gain (Plan::mtp_gain, planner.h) reaches kMtpMinGain.
    const bool forced_mtp = ov.mtp_depth > 0;
    if (fp.mtp_head > 0 && ov.mtp_depth != 0) {
        Plan plain = p;
        place(fp, ov, 0, &plain);
        place(fp, ov, fp.mtp_head, &p);
        const bool fast = p.regime == Regime::AllVram || p.regime == Regime::VramRam;
        if (!fast && p.regime == Regime::ThreeTier) {
            // tokens per window over the window's time, against plain steps on the plan without the head
            const int d = kMtpDepthDefault;
            double a = 1.0, tokens = 1.0;
            for (int i = 0; i < d; ++i) tokens += (a *= kMtpAcceptPrior);
            p.mtp_gain = tokens * predict_pass(fp, plain, hw, 1) / (predict_pass(fp, p, hw, d + 1) + d * kMtpDraftS);
        }
        const bool pays = fast || p.mtp_gain >= kMtpMinGain;
        if (pays || (forced_mtp && p.regime != Regime::CpuExperts)) {
            p.mtp_depth = forced_mtp ? ov.mtp_depth : kMtpDepthDefault;
            if (fast || forced_mtp)
                why(&p, "MTP depth %d (%s), head %.2f GB reserved in VRAM", p.mtp_depth,
                    forced_mtp ? "Q4X_MTP_DEPTH" : "no SSD on the decode path", gb(fp.mtp_head));
            else
                why(&p, "MTP depth %d: predicted decode %.2fx plain with the head in %s (>= %.2f), head %.2f GB in VRAM",
                    p.mtp_depth, p.mtp_gain, regime_name(p.regime), kMtpMinGain, gb(fp.mtp_head));
        } else {
            const Regime with_head = p.regime;
            const double gain = p.mtp_gain;
            p = plain;
            p.mtp_gain = gain;
            if (with_head == Regime::ThreeTier)
                why(&p, "MTP off: predicted decode %.2fx plain with the head in %s (< %.2f; Q4X_MTP_DEPTH forces it)",
                    gain, regime_name(with_head), kMtpMinGain);
            else
                why(&p, "MTP off: with the head the plan is %s%s", regime_name(with_head),
                    forced_mtp ? "; Q4X_MTP_DEPTH ignored, VRAM below the dense part" : "");
        }
    } else {
        place(fp, ov, 0, &p);
        if (fp.mtp_head == 0) why(&p, forced_mtp ? "MTP off: Q4X_MTP_DEPTH set but no head (Q4X_MTP_HEAD)" : "MTP off: no head");
        else why(&p, "MTP off: Q4X_MTP_DEPTH=0");
    }
    if (ov.vram_gb >= 0.0 && p.regime != Regime::CpuExperts) {
        why(&p, "Q4X_VRAM_GB %.2f GB asked, cache %.2f GB placed", ov.vram_gb, gb(p.vram_cache_bytes));
    }

    switch (p.regime) {
        case Regime::AllVram: why(&p, "every routed expert fits in VRAM: no pool threads, no arena, no readers"); break;
        case Regime::VramRam: why(&p, "the %.2f GB outside VRAM fit the arena: exclusive placement, no SSD reads after load",
                                  gb(p.ram_arena_bytes)); break;
        case Regime::ThreeTier: why(&p, "%.2f GB stay on the SSD: O_DIRECT demand reads, next-layer prefetch, SLRU admission",
                                    gb(p.ssd_bytes)); break;
        case Regime::CpuExperts: why(&p, "VRAM budget %.2f GB below dense + KV %.2f GB: no expert slots, misses on the CPU",
                                     gb(p.vram_budget), gb(fp.dense_gpu + fp.kv_state_scratch)); break;
        default: break;
    }

    // Arena split, PLE table.
    p.ram_profile_pct = ov.ram_profile_pct >= 0 ? ov.ram_profile_pct : kRamProfilePctDefault;
    if (p.ssd_bytes == 0) {
        if (p.ram_arena_bytes > 0) why(&p, "arena holds every non-VRAM expert: no admission (profile pct %d unused)", p.ram_profile_pct);
    } else {
        why(&p, "arena: %d %% profile-ranked, %d %% SLRU admission of SSD reads (%s)", p.ram_profile_pct,
            100 - p.ram_profile_pct, ov.ram_profile_pct >= 0 ? "Q4X_RAM_PROFILE_PCT" : "SIM default");
    }
    const uint64_t spare = p.ram_budget - p.ram_arena_bytes;
    p.ple_in_ram = fp.ple_table > 0 && spare >= fp.ple_table + kPleRamSpare;
    if (fp.ple_table > 0) {
        why(&p, "PLE table %.2f GB %s (arena spare %.2f GiB, needs table + 8 GiB)", gb(fp.ple_table),
            p.ple_in_ram ? "in RAM" : "by direct reads", gib(spare));
    }

    // Step 6: miss split. Predicted critical path of each mode (hybrid with the given share mode, or
    // fixed). Unset Q4X_MISS_SPLIT -> gpu: the default's bits must not follow VRAM residency (a miss on
    // the CPU lane rounds differently from a hit on the GPU, and residency follows the tier size and
    // the swaps), so hybrid and cpu are opt-in even where predicted faster; the reason says by how much.
    SplitConfig cand[3];
    cand[(int) SplitMode::Hybrid] = ov.split.mode == SplitMode::Hybrid ? ov.split : SplitConfig{};
    cand[(int) SplitMode::Gpu].mode = SplitMode::Gpu;
    cand[(int) SplitMode::Cpu].mode = SplitMode::Cpu;
    for (int m = 0; m < 3; ++m) p.step_s[m] = predict_moe_step(fp, p, hw, cand[m]);
    p.split = ov.split;
    if (ov.split_auto && p.regime != Regime::CpuExperts) {
        SplitMode best = SplitMode::Gpu;
        for (SplitMode m : {SplitMode::Hybrid, SplitMode::Cpu})
            if (p.step_s[(int) m] < p.step_s[(int) best]) best = m;
        p.split = cand[(int) SplitMode::Gpu];
        p.split_chosen = true;
        why(&p, "split gpu chosen (default: bits independent of VRAM residency): predicted MoE critical path per "
                "decode token gpu %.1f, hybrid %.1f, cpu %.1f ms%s%s", p.step_s[(int) SplitMode::Gpu] * 1e3,
            p.step_s[(int) SplitMode::Hybrid] * 1e3, p.step_s[(int) SplitMode::Cpu] * 1e3,
            best == SplitMode::Gpu ? "" : "; faster opt-in: Q4X_MISS_SPLIT=",
            best == SplitMode::Gpu ? "" : split_name(cand[(int) best]));
    }
    if (p.regime == Regime::CpuExperts && p.split.mode != SplitMode::Cpu) {
        why(&p, "split %s -> cpu: no VRAM slots to upload misses into", split_name(p.split));
        p.split.mode = SplitMode::Cpu;
    }
    p.repeatable = repeatable(p.split);
    bool cpu_lane = false;
    for (int k = 0; k < platform::kExpertPairs; ++k) {
        if (!p.pair_present[k]) continue;
        p.share[k] = start_share(p.split, hw.h2d, hw.cpu_rate[k]);
        cpu_lane = cpu_lane || p.share[k] < 1.0;
        if (p.split.mode == SplitMode::Hybrid && p.split.share_mode != ShareMode::Given && !(hw.cpu_rate[k] > 0.0)) {
            why(&p, "%s: no CPU rate in the probe, every miss over PCIe", platform::expert_pair_name(k));
        }
    }
    if (!p.repeatable) why(&p, "hybrid auto refines the share online: not repeatable (breaks I7)");
    if (p.regime == Regime::AllVram || !cpu_lane) {
        p.pool_workers = 0;
        why(&p, "no CPU pool: %s", p.regime == Regime::AllVram ? "no misses" : "every miss over PCIe");
    } else {
        p.pool_workers = ov.workers >= 0 ? ov.workers : hw.workers;
        why(&p, "CPU pool: %d workers + host (%s)", p.pool_workers, ov.workers >= 0 ? "Q4X_CPU_WORKERS" : "physical cores - 1");
    }
    if (p.ssd_bytes > 0) {
        uint64_t eb = 0;
        for (int l = 0; l < fp.n_layers; ++l) eb = std::max(eb, fp.expert_bytes[l]);
        p.readers = ov.readers >= 0 ? ov.readers : eb > kReadersLargeExpertBytes ? kReadersLargeExperts : kReadersDefault;
        // Next-layer prefetch (Q10; y7 made it the default for small experts without MTP: its reads hide part of
        // the decode's SSD wait behind the layer's compute. Q8_0's large experts lost 9-22 % with it, and the MTP
        // rows were not measured with it on: off there unless Q4X_PREFETCH=1.)
        p.prefetch = ov.prefetch >= 0 ? ov.prefetch != 0 : eb <= kReadersLargeExpertBytes && p.mtp_depth == 0;
    }
    p.prefill_chunk = ov.prefill_chunk > 0 ? ov.prefill_chunk : 0;
    return p;
}

namespace {

bool env_double(const char* name, double* out, std::string* err) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == 0) return true;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s, &end);
    if (end == s || *end != 0 || errno != 0 || !(v >= 0.0) || v > 1e6) {
        *err = std::string(name) + "=" + s + ": not a number >= 0";
        return false;
    }
    *out = v;
    return true;
}

bool env_int(const char* name, int lo, int hi, int* out, std::string* err) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == 0) return true;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != 0 || errno != 0 || v < lo || v > hi) {
        *err = std::string(name) + "=" + s + ": not an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]";
        return false;
    }
    *out = (int) v;
    return true;
}

} // namespace

bool overrides_from_env(Overrides* out, std::string* err) {
    Overrides o;
    if (!parse_miss_split(std::getenv("Q4X_MISS_SPLIT"), std::getenv("Q4X_MISS_SHARE"), &o.split)) {
        *err = "Q4X_MISS_SPLIT / Q4X_MISS_SHARE: expected cpu|gpu|hybrid and fixed|auto|<0..1>";
        return false;
    }
    const char* ms = std::getenv("Q4X_MISS_SPLIT");
    o.split_auto = ms == nullptr || ms[0] == 0;
    if (!env_double("Q4X_VRAM_GB", &o.vram_gb, err) || !env_double("Q4X_RAM_GB", &o.ram_gib, err) ||
        !env_double("Q4X_DEVICE_RESERVE_GB", &o.reserve_gb, err) ||
        !env_int("Q4X_RAM_PROFILE_PCT", 0, 100, &o.ram_profile_pct, err) ||
        !env_int("Q4X_CPU_WORKERS", 0, 1024, &o.workers, err) || !env_int("Q4X_READERS", 1, 64, &o.readers, err) ||
        !env_int("Q4X_PREFETCH", 0, 1, &o.prefetch, err) || !env_int("Q4X_MTP_DEPTH", 0, 4, &o.mtp_depth, err) ||
        !env_int("Q4X_PREFILL_CHUNK", 1, 1 << 20, &o.prefill_chunk, err)) {
        return false;
    }
    *out = o;
    return true;
}

int prefill_chunk_for(const Plan& p, int prompt_tokens, int ctx) {
    int c = p.prefill_chunk > 0 ? p.prefill_chunk : kPrefillChunkMax;
    if (prompt_tokens > 0) c = std::min(c, prompt_tokens);
    return std::max(1, std::min(c, ctx));
}

std::string format_plan(const Plan& p, const MoeFootprint& fp, const platform::HwProbe& hw) {
    std::string s;
    char b[160];
    line(&s, "plan_moe: %s", p.ok ? regime_name(p.regime) : "refused");
    if (!p.ok) {
        for (int i = 0; i < p.n_reasons; ++i) line(&s, "  - %s", p.reasons[i]);
        return s;
    }
    const double n_all = (double) p.n_layers * p.n_expert;
    long vram_n = 0, ram_n = 0;
    for (int l = 0; l < p.n_layers; ++l) {
        vram_n += p.vram_slots[l];
        ram_n += p.ram_slots[l];
    }
    const long ssd_n = (long) n_all - vram_n - ram_n;
    line(&s, "  model: %d layers x %d experts, %d used; routed %.2f GB; dense GPU %.2f GB; KV/state/scratch %.2f GB; "
         "MTP head %.2f GB; PLE table %.2f GB", fp.n_layers, fp.n_expert, fp.n_used, gb(p.routed_bytes), gb(fp.dense_gpu),
         gb(fp.kv_state_scratch), gb(fp.mtp_head), gb(fp.ple_table));
    line(&s, "  hardware: %s | %s; VRAM free %.2f GB; H2D %.2f GB/s; SSD %.2f GB/s; RAM read %.1f GB/s; workers %d; %s%s",
         hw.cpu_model.c_str(), hw.gpu_name.c_str(), gb(hw.vram_free), hw.h2d, hw.nvme_rd, hw.ram_rd, hw.workers,
         hw.avx2 ? "avx2" : "no-avx2", hw.avx512 ? " avx512" : "");
    line(&s, "  VRAM: budget %.2f GB; expert cache %.2f GB = %ld experts (%.1f %%)", gb(p.vram_budget), gb(p.vram_cache_bytes),
         vram_n, 100.0 * vram_n / n_all);
    line(&s, "  RAM:  arena budget %.2f GiB; arena %.2f GiB = %ld experts (%.1f %%); profile part %d %%, admission part %d %%",
         gib(p.ram_budget), gib(p.ram_arena_bytes), ram_n, 100.0 * ram_n / n_all, p.ram_profile_pct, 100 - p.ram_profile_pct);
    line(&s, "  SSD:  %.2f GB = %ld experts (%.1f %%); decode readers %d; prefetch %s", gb(p.ssd_bytes), ssd_n,
         100.0 * ssd_n / n_all, p.readers, p.prefetch ? "on" : "off");
    line(&s, "  PLE table: %s", fp.ple_table == 0 ? "none" : p.ple_in_ram ? "in RAM" : "direct reads");
    // Per-layer slots, runs of equal (vram, ram).
    for (int l = 0; l < p.n_layers;) {
        int e = l;
        while (e + 1 < p.n_layers && p.vram_slots[e + 1] == p.vram_slots[l] && p.ram_slots[e + 1] == p.ram_slots[l] &&
               fp.expert_bytes[e + 1] == fp.expert_bytes[l]) ++e;
        line(&s, "  layers %2d-%2d (%s, %" PRIu64 " B/expert): VRAM %d, RAM %d, SSD %d", l, e,
             platform::expert_pair_name(fp.pair[l]), fp.expert_bytes[l], p.vram_slots[l], p.ram_slots[l],
             p.n_expert - p.vram_slots[l] - p.ram_slots[l]);
        l = e + 1;
    }
    // The three split modes; the effective one marked with '*'.
    line(&s, "  miss split (Q4X_MISS_SPLIT %s), PCIe share of the misses per expert pair (link %.2f GB/s), predicted "
             "MoE critical path per decode token:", p.split_chosen ? "unset: the plan picks the shortest" : "given", hw.h2d);
    SplitConfig modes[3];
    modes[0].mode = SplitMode::Cpu;
    modes[1].mode = SplitMode::Gpu;
    modes[2] = p.split.mode == SplitMode::Hybrid ? p.split : SplitConfig{};
    const char* what[3] = {"every miss on the CPU pool", "every miss uploaded and computed on the GPU",
                           "leading share over PCIe, rest on the CPU"};
    for (int m = 0; m < 3; ++m) {
        std::string row;
        for (int k = 0; k < platform::kExpertPairs; ++k) {
            if (!p.pair_present[k]) continue;
            std::snprintf(b, sizeof b, " %s %.2f (R %.1f)", platform::expert_pair_name(k),
                          start_share(modes[m], hw.h2d, hw.cpu_rate[k]), hw.cpu_rate[k]);
            row += b;
        }
        const bool eff = modes[m].mode == p.split.mode;
        line(&s, "   %c %-13s%s; %.1f ms; %s%s", eff ? '*' : ' ', split_name(modes[m]), row.c_str(),
             p.step_s[(int) modes[m].mode] * 1e3, what[m], repeatable(modes[m]) ? "" : "; not repeatable");
    }
    line(&s, "  CPU pool workers %d; repeatable (I7) %s", p.pool_workers, p.repeatable ? "yes" : "no");
    line(&s, "  MTP: %s", p.mtp_depth > 0 ? (std::string("depth ") + std::to_string(p.mtp_depth)).c_str() : "off");
    line(&s, "  prefill: chunk = the prompt, at most %d tokens%s", p.prefill_chunk > 0 ? p.prefill_chunk : kPrefillChunkMax,
         p.prefill_chunk > 0 ? " (Q4X_PREFILL_CHUNK)" : "");
    line(&s, "  reasons:");
    for (int i = 0; i < p.n_reasons; ++i) line(&s, "  - %s", p.reasons[i]);
    return s;
}

} // namespace nt::moe

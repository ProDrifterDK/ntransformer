#pragma once

// Placement planner for MoE models: plan_moe(MoeFootprint, HwProbe, Overrides) -> Plan, pure, no
// allocation; dense and tiny models never call it (DESIGN-v2b 3.1). Owners: S9, Q8b (prefill part).
//
// Decision procedure (DESIGN-v2 3.2 without the dense regime Rd, which stays in TierConfig::compute):
//   1. VRAM: V = VRAM budget - (dense_gpu + kv_state_scratch). V < 0 -> R3 (VRAM below the dense part,
//      experts on the CPU). V >= every routed expert -> R0 (all resident: no pool threads, no arena,
//      no readers, no prefetch).
//   2. MTP: only with a head (mtp_head > 0), reserved out of V and kept when the plan stays R0 or R1.
//      In R2 the SSD wait dominates and MTP is worth 0.9-1.1x (v2b 1.5), so it is off there.
//   3. VRAM expert cache = the rest of V (or Q4X_VRAM_GB if smaller): the same slot count in every
//      layer, then one more slot per layer in layer order while it fits.
//   4. RAM arena (Q4X_RAM_GB, else the probe's ram_budget): every non-VRAM expert fits -> R1 (no SSD on
//      the decode path); else R2 with the same per-layer fill and the rest on the SSD (O_DIRECT reads,
//      next-layer prefetch, SLRU admission over the arena's non-profile part).
//   5. PLE table in RAM only if the arena leaves table + 8 GiB (Strata's rule); else direct reads.
//   6. Miss split (miss_split.h, Q4X_MISS_SPLIT / Q4X_MISS_SHARE): the share of every expert type pair
//      present, from the probe's H2D rate and CPU rate. R3 has no VRAM slots, so its misses run on the
//      CPU whatever the mode.
//   7. Prefill chunk and ring: prompt-sized, set by Q8b; here only Q4X_PREFILL_CHUNK passes through.
// Units: GB = 1e9 B (Q4X_VRAM_GB, Q4X_DEVICE_RESERVE_GB), GiB = 2^30 B (Q4X_RAM_GB), as the engine's
// existing variables (q4x_forward.h).

#include "miss_split.h"
#include "../platform/hw_probe.h"

#include <cstdint>
#include <string>

namespace nt::moe {

inline constexpr int kMaxLayers = 128;
inline constexpr int kMaxReasons = 24;
inline constexpr int kReasonLen = 200;
inline constexpr uint64_t kVramReserveDefault = 2000000000ull;   // Strata's >= 2.0 GB-free rule
inline constexpr uint64_t kPleRamSpare = 8ull << 30;             // PLE table to RAM only with 8 GiB spare
inline constexpr int kReadersDefault = 6;                        // T2.3 sweep
inline constexpr int kMtpDepthDefault = 3;                       // v2b 8: depth by planner <= 3
inline constexpr int kRamProfilePctDefault = 0;                  // SIM recommendation

// File-side inputs (Q1 builds them from the GGUF) plus the context-dependent GPU bytes.
struct MoeFootprint {
    uint64_t dense_gpu = 0;          // weights read every token on the GPU (dense trunk, shared expert, head)
    uint64_t kv_state_scratch = 0;   // KV cache at the context, indexer keys, GDN states, decode scratch
    uint64_t mtp_head = 0;           // MTP head on the GPU; 0 = no head given
    uint64_t ple_table = 0;          // PLE table bytes (RAM or direct reads)
    int n_layers = 0, n_expert = 0, n_used = 0;
    uint64_t expert_bytes[kMaxLayers] = {};   // gate + up + down of one expert, per layer
    int pair[kMaxLayers] = {};                // platform::ExpertPair of each layer
};

// Values set by Q4X_* variables; negative = not set.
struct Overrides {
    double vram_gb = -1.0;      // Q4X_VRAM_GB: VRAM expert cache, GB
    double ram_gib = -1.0;      // Q4X_RAM_GB: pinned RAM arena, GiB
    double reserve_gb = -1.0;   // Q4X_DEVICE_RESERVE_GB: device memory left free, GB
    int ram_profile_pct = -1;   // Q4X_RAM_PROFILE_PCT 0-100
    SplitConfig split;          // Q4X_MISS_SPLIT, Q4X_MISS_SHARE (default hybrid fixed)
    int workers = -1;           // Q4X_CPU_WORKERS
    int readers = -1;           // Q4X_READERS
    int prefetch = -1;          // Q4X_PREFETCH 0/1
    int mtp_depth = -1;         // Q4X_MTP_DEPTH 0-4
    int prefill_chunk = -1;     // Q4X_PREFILL_CHUNK tokens
};

enum class Regime { Invalid, AllVram, VramRam, ThreeTier, CpuExperts };   // -, R0, R1, R2, R3
const char* regime_name(Regime r);   // "R0 all experts in VRAM", ...

struct Plan {
    bool ok = false;
    Regime regime = Regime::Invalid;
    int n_layers = 0, n_expert = 0;
    int vram_slots[kMaxLayers] = {};   // experts per layer in VRAM
    int ram_slots[kMaxLayers] = {};    // experts per layer in the pinned arena; the rest are on the SSD
    uint64_t vram_budget = 0;          // VRAM free - reserve
    uint64_t vram_cache_bytes = 0;     // bytes of the VRAM slots
    uint64_t ram_budget = 0;           // arena budget
    uint64_t ram_arena_bytes = 0;      // bytes of the RAM slots
    uint64_t ssd_bytes = 0;            // routed experts left on the SSD
    uint64_t routed_bytes = 0;         // every routed expert
    int ram_profile_pct = 0;           // profile-ranked share of the arena; the rest is SLRU admission
    SplitConfig split;                 // effective (R3 forces cpu)
    bool pair_present[platform::kExpertPairs] = {};
    double share[platform::kExpertPairs] = {};   // PCIe share of the misses per expert type pair
    bool repeatable = true;            // false only in hybrid auto (breaks I7)
    int pool_workers = 0;              // 0 = no CPU pool started
    int readers = 0;                   // decode-path SSD readers; 0 = no SSD on the decode path
    bool prefetch = false;             // next-layer SSD prefetch
    bool ple_in_ram = false;
    int mtp_depth = 0;                 // 0 = off
    int prefill_chunk = 0;             // 0 = prompt-sized (Q8b)
    uint64_t ring_bytes = 0;           // 0 = sized by Q8b
    int n_reasons = 0;
    char reasons[kMaxReasons][kReasonLen] = {};
};

// Pure: the result depends only on the arguments; no heap allocation, no I/O.
Plan plan_moe(const MoeFootprint& fp, const platform::HwProbe& hw, const Overrides& ov);

// Reads the Q4X_* variables above. False with *err naming the variable on a malformed value.
bool overrides_from_env(Overrides* out, std::string* err);

// --plan text: regime, budgets, per-layer slots, the three split modes with their shares (the
// effective one marked), threads, MTP, prefill and the reasons.
std::string format_plan(const Plan& p, const MoeFootprint& fp, const platform::HwProbe& hw);

} // namespace nt::moe

#pragma once

// Placement planner for MoE models: plan_moe(MoeFootprint, HwProbe, Overrides) -> Plan, pure, no
// allocation; dense and tiny models never call it (DESIGN-v2b 3.1). Owners: S9, Q8b (prefill part).
//
// Decision procedure (DESIGN-v2 3.2 without the dense regime Rd, which stays in TierConfig::compute):
//   1. VRAM: V = VRAM budget - (dense_gpu + kv_state_scratch). V < 0 -> R3 (VRAM below the dense part,
//      experts on the CPU). V >= every routed expert -> R0 (all resident: no pool threads, no arena,
//      no readers, no prefetch).
//   2. MTP: only with a head (mtp_head > 0), reserved out of V and kept when the plan stays R0 or R1,
//      or in R2 when the predicted decode gain reaches kMtpMinGain (cost model below kMtpDepthDefault).
//   3. VRAM expert cache = the rest of V (or Q4X_VRAM_GB if smaller): the same slot count in every
//      layer, then one more slot per layer in layer order while it fits.
//   4. RAM arena (Q4X_RAM_GB, else the probe's ram_budget): every non-VRAM expert fits -> R1 (no SSD on
//      the decode path); else R2 with the same per-layer fill and the rest on the SSD (O_DIRECT reads,
//      next-layer prefetch, SLRU admission over the arena's non-profile part).
//   5. PLE table in RAM only if the arena leaves table + 8 GiB (Strata's rule); else direct reads.
//   6. Miss split (miss_split.h, Q4X_MISS_SPLIT / Q4X_MISS_SHARE): Q4X_MISS_SPLIT, when set, is taken as
//      given. Unset, the plan picks gpu, whose bits do not depend on VRAM residency (the default's
//      contract); it still predicts the MoE critical path per decode token of cpu, gpu and hybrid fixed
//      (predict_moe_step below) and names a faster CPU-lane mode as an opt-in. The share of every expert
//      type pair present comes from the probe's H2D rate and CPU rate. R3 has no VRAM slots, so its
//      misses run on the CPU whatever the mode. Every mode is exact; all but hybrid auto are repeatable
//      at a given VRAM residency (I7), and gpu (and R3's cpu) whatever the residency.
//   7. Prefill chunk: the prompt, at most Q4X_PREFILL_CHUNK (prefill_chunk_for below).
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
// T2.3 swept 6 on the old box. Box A2 (PC801, kyber, 128 KiB max request), O_DIRECT reads of IQ2_XS expert parts
// (516 / 516 / 456 KiB, random offsets, 3 interleaved reps): 6 threads 2.60 GB/s, 8 2.70, 12 3.07, 16 3.22 (pfx).
// IQ2_XS P512 prompt on the rewritten files (x7, Q4X_READ_TRACE, 2 sessions each): the drive reads 4.29-4.33 GB/s
// while busy with 16 readers, 4.50-4.52 with 32, 4.32-4.34 with 48; decode equal.
inline constexpr int kReadersDefault = 32;
// Experts above this size (Q8_0: 3 x 1.7 MB parts) keep 6 readers: their parts read 5.8 GB/s at 6 and 16 (pfx),
// and 16 cost Q8_0 decode 5-8 % (Q12 attribution c133: P1 / S1 4.46 / 3.60 vs 4.70 / 3.93 tok/s).
inline constexpr uint64_t kReadersLargeExpertBytes = 3000000;
inline constexpr int kReadersLargeExperts = 6;
inline constexpr int kMtpDepthDefault = 3;                       // v2b 8: depth by planner <= 3

// MTP in R2 (v2 3.3 cost model). A window of T = depth + 1 tokens reads the dense weights once and the
// union of its tokens' routed experts; it commits A tokens on average. The plan keeps the head when
//   A * pass(plain plan, 1) / (pass(plan with the head, T) + depth * kMtpDraftS) >= kMtpMinGain,
// A = 1 + a + ... + a^depth with a = kMtpAcceptPrior; pass() = kDecodePassFixedS + the dense bytes at
// kGpuExpertGBs + kMtpUnion[T] * (the routed experts' bytes at kGpuExpertGBs, the expected uploads at
// the probe's H2D rate and the expected SSD reads at its NVMe rate; misses as predict_moe_step).
// Calibration, Box A2 IQ2_XS at Strata's budgets (Q12 gate, 6 sessions each): plain S1 44.8 ms/token
// (work 28, SSD wait 16; the model 43 ms with the fixed cost below); forced depth 3 gave 1.19 / 1.27 /
// 1.00x plain on S1 / S2 / P512 (the model: 1.19 at the prior). Q8_0 there: the model gives < 1 (SSD
// wait ~85 % of the token), as Strata measured (MTP 1.92 -> 1.50 tok/s, v2b 1.3).
inline constexpr double kMtpAcceptPrior = 0.79;   // Strata's acceptance on S1 / S2 / P512 0.805 / 0.921 / 0.656
inline constexpr double kMtpUnion[5] = {0.0, 1.0, 1.75, 2.4, 3.05};   // Strata verify.hpp:10-11 (traces)
inline constexpr double kMtpDraftS = 2.5e-3;      // per draft: Q12 c1-oa, 5.86 ms per chain of 2.33 drafts
inline constexpr double kDecodePassFixedS = 10e-3;   // Box A2 IQ2_XS S1 work 28 ms vs ~18 ms of byte time
inline constexpr double kMtpMinGain = 1.05;       // v2 3.3: on when the window is >= 5 % faster
inline constexpr int kRamProfilePctDefault = 0;                  // SIM recommendation

// Split-mode prediction (predict_moe_step). Per layer and decode token (T = 1), with m expected
// non-VRAM experts of which the share goes over PCIe:
//   GPU own work  (n_used - n_cpu) experts at kGpuExpertGBs (S4's decode-shape expert bandwidth)
//   PCIe lane     n_pcie * bytes / H2D. The uploads are copy-engine DMA queued at classify time: they
//                 overlap the GPU's work and the layer's SSD wait, so only the part beyond the SSD
//                 read time counts (in R2 the SSD-tier misses take n_ssd * bytes / SSD rate).
//   CPU lane      kCpuLaneFixedS + n_cpu * bytes / R. It runs on the host thread between the router
//                 readback and the ordered sum, and the next layer's dense segment needs its output,
//                 so it is on the critical path except where the layer's GPU expert work covers it.
//   step = GPU own + max(exposed PCIe, CPU lane - GPU own).
// Expected misses: m = n_used (1 - c^kMissSkewAlpha), c = the tier's share of the layer's experts
// (VRAM for misses, VRAM + RAM for SSD reads). Routing is skewed, so the hit rate is far above c: the
// measured VRAM hit rates on Box A (Q4, Strata's budgets, gpu split) fit c^0.12-0.24 (IQ2_XS 0.774-0.919
// at c = 0.236, Q8_0 0.511-0.572 at c = 0.059; Strata's IQ2_XS 0.831 at c = 0.281 gives 0.15).
inline constexpr double kMissSkewAlpha = 0.15;
inline constexpr double kGpuExpertGBs = 370.0;   // S4: IQ2_S/IQ1_M decode-shape experts, 368-370 GB/s
// The CPU lane's cost per layer that does not scale with bytes: pool dispatch and join, the pinned
// output upload and its wait. Box A, idle, IQ2_XS S1 hybrid (fx2): CPU lane 8.83 ms per token for 96
// CPU experts = 184 us per layer for 2.0 experts, of which the probe's rates explain about 150 us.
inline constexpr double kCpuLaneFixedS = 35e-6;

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
    SplitConfig split;          // Q4X_MISS_SPLIT, Q4X_MISS_SHARE
    bool split_auto = false;    // the plan picks split.mode (overrides_from_env: Q4X_MISS_SPLIT unset)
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
    bool split_chosen = false;         // true: the plan picked split.mode (Q4X_MISS_SPLIT unset)
    double step_s[3] = {};             // predicted MoE critical path per decode token, by SplitMode
                                       // (Hybrid fixed, Gpu, Cpu); see predict_moe_step
    bool pair_present[platform::kExpertPairs] = {};
    double share[platform::kExpertPairs] = {};   // PCIe share of the misses per expert type pair
    bool repeatable = true;            // false only in hybrid auto (breaks I7)
    int pool_workers = 0;              // 0 = no CPU pool started
    int readers = 0;                   // decode-path SSD readers; 0 = no SSD on the decode path
    bool prefetch = false;             // next-layer SSD prefetch
    bool ple_in_ram = false;
    int mtp_depth = 0;                 // 0 = off
    double mtp_gain = 0.0;             // R2 with a head: predicted decode with MTP / plain (kMtpMinGain)
    int prefill_chunk = 0;             // Q4X_PREFILL_CHUNK: the largest chunk; 0 = kPrefillChunkMax
    int n_reasons = 0;
    char reasons[kMaxReasons][kReasonLen] = {};
};

// Pure: the result depends only on the arguments; no heap allocation, no I/O.
Plan plan_moe(const MoeFootprint& fp, const platform::HwProbe& hw, const Overrides& ov);

// Predicted MoE critical path of one decode token (seconds) for split `sc` on the placement in p (see
// the constants above). Pure.
double predict_moe_step(const MoeFootprint& fp, const Plan& p, const platform::HwProbe& hw, const SplitConfig& sc);

// Prefill chunk (Q8b, DESIGN-v2b 6): the longest prompt the caller will prefill at once, at most
// p.prefill_chunk (Q4X_PREFILL_CHUNK; unset: kPrefillChunkMax) and the context; prompt_tokens <= 0
// (unknown) gives that maximum. The chunk sizes the prefill scratch the engine allocates before its
// VRAM expert tier, so a short prompt never takes VRAM from the tier it cannot use (Strata's 8,192
// chunk lent 2,910 slots to a 512-token prompt here, #669). Pure.
constexpr int kPrefillChunkMax = 512;
int prefill_chunk_for(const Plan& p, int prompt_tokens, int ctx);

// Reads the Q4X_* variables above. False with *err naming the variable on a malformed value.
bool overrides_from_env(Overrides* out, std::string* err);

// --plan text: regime, budgets, per-layer slots, the three split modes with their shares (the
// effective one marked), threads, MTP, prefill and the reasons.
std::string format_plan(const Plan& p, const MoeFootprint& fp, const platform::HwProbe& hw);

} // namespace nt::moe

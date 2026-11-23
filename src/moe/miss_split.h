#pragma once

// Miss split between the PCIe and CPU lanes (DESIGN-v2b 2.5, 4.3, 4.4, 8). Owner: S7.
//
// The share of a layer's non-VRAM experts that go over PCIe (the GPU lane) is link / (link + k R),
// R the CPU pool's rate in GB/s of expert bytes, rounded to 0.05 and kept in [0.10, ceiling].
// Q4X_MISS_SPLIT picks the mode:
//   fixed (default, exact)  share from the cached hardware probe's link and R per expert type pair;
//                           never changes during a run or between runs (invariant I7)
//   auto                    the same start, refined online from the pool's measured time (at most
//                           3 updates after 48/96/96 windows); not repeatable, breaks I7
//   <0..1>, gpu, cpu        a fixed share, all misses to PCIe, all to the CPU
// Within a layer the misses are ordered by (window routing count desc, expert id asc), whatever tier
// holds them; the leading pcie_count() go to PCIe, the rest to the CPU (I7 rule 1).
//
// Ported from Strata v0.2.19 (c6f6427d9de9), MIT, Copyright (c) 2026 Niko1221 and the Strata
// contributors: engine/include/strata/core/pcie_share_rule.hpp (pcie_pool_k, pcie_share_for) and
// PcieAuto in engine/src/program/generate.cpp (the refinement), with the discrete-card defaults
// (ceiling 0.95, k rule on). Pure functions, no allocation, no GPU.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace nt::moe {

inline constexpr double kShareCeilingDiscrete = 0.95;   // Strata kPcieCeilingFollow
inline constexpr double kShareCeilingShipped = 0.60;    // Strata kPcieCeilingShipped (rule off)

// k: 1.85 at R >= 30 GB/s (or with the rule off), 0.8 at R <= 12, linear between.
inline double pool_k(double r, bool k_rule) {
    if (!k_rule || r >= 30.0) return 1.85;
    if (r <= 12.0) return 0.8;
    return 0.8 + (r - 12.0) / 18.0 * (1.85 - 0.8);
}

inline double pcie_share_for(double link, double r, double ceiling = kShareCeilingDiscrete, bool k_rule = true) {
    const double raw = link / (link + pool_k(r, k_rule) * r);
    return std::min(ceiling, std::max(0.10, std::round(raw * 20.0) / 20.0));
}

enum class SplitMode { Fixed, Auto, Share, Gpu, Cpu };
struct SplitConfig {
    SplitMode mode = SplitMode::Fixed;
    double share = -1.0;   // SplitMode::Share only
};

// Parses a Q4X_MISS_SPLIT value; null or empty is `fixed`. False (out untouched) on anything else
// than fixed|auto|gpu|cpu or a plain decimal in [0, 1].
inline bool parse_miss_split(const char* s, SplitConfig* out) {
    if (s == nullptr || s[0] == 0) { *out = {SplitMode::Fixed, -1.0}; return true; }
    if (std::strcmp(s, "fixed") == 0) { *out = {SplitMode::Fixed, -1.0}; return true; }
    if (std::strcmp(s, "auto") == 0) { *out = {SplitMode::Auto, -1.0}; return true; }
    if (std::strcmp(s, "gpu") == 0) { *out = {SplitMode::Gpu, -1.0}; return true; }
    if (std::strcmp(s, "cpu") == 0) { *out = {SplitMode::Cpu, -1.0}; return true; }
    if (std::strspn(s, "0123456789.") != std::strlen(s)) return false;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s || *end != 0 || !(v >= 0.0 && v <= 1.0)) return false;
    *out = {SplitMode::Share, v};
    return true;
}

// The share a layer starts with: link and cpu_gbps (R of the layer's expert type pair) from the probe.
// Without a measured R (0) fixed/auto send everything over PCIe.
inline double start_share(const SplitConfig& c, double link_gbps, double cpu_gbps) {
    switch (c.mode) {
        case SplitMode::Gpu: return 1.0;
        case SplitMode::Cpu: return 0.0;
        case SplitMode::Share: return c.share;
        default: return cpu_gbps > 0.0 ? pcie_share_for(link_gbps, cpu_gbps) : 1.0;
    }
}

// Strata's integer form: the share in 256ths, and the PCIe part of n misses.
inline int share_num(double share) { return std::max(0, std::min(256, (int) (share * 256.0 + 0.5))); }
inline int pcie_count(int n_miss, double share) { return (n_miss * share_num(share)) >> 8; }

struct MissExpert {
    int32_t id;      // expert id within the layer (distinct)
    int32_t count;   // tokens of the window that route it
};

// Sorts m[0..n) into the stable order (count desc, id asc) and returns how many leading entries go
// to PCIe; the rest go to the CPU. Depends only on the set and the share.
inline int split_misses(MissExpert* m, int n, double share) {
    if (n <= 0) return 0;
    std::sort(m, m + n, [](const MissExpert& a, const MissExpert& b) {
        return a.count != b.count ? a.count > b.count : a.id < b.id;
    });
    return pcie_count(n, share);
}

// Strata PcieAuto. The caller adds the pool's wall time (ms) and missed-expert jobs to ms_run / jobs
// as it runs, then calls window() after each decode window. window() returns the new share or -1.
struct ShareRefiner {
    bool on = false;
    double link_gbps = 0.0, expert_bytes = 0.0;   // probe link; mean expert bytes over the layers
    double ms_run = 0.0;                          // running totals, fed by the caller
    int64_t jobs = 0;
    double mark_ms = 0.0, acc_ms = 0.0;
    int64_t mark_jobs = 0, acc_jobs = 0;
    int acc_win = 0, updates = 0;

    double window(double cur) {
        if (!on) return -1.0;
        acc_ms += ms_run - mark_ms;
        acc_jobs += jobs - mark_jobs;
        mark_ms = ms_run;
        mark_jobs = jobs;
        ++acc_win;
        if (acc_win < (updates == 0 ? 48 : 96)) return -1.0;
        if (acc_jobs < 300) {   // too few misses to read the pool's speed: look again
            if (acc_win >= 2000) on = false;
            return -1.0;
        }
        const double tc_us = acc_ms * 1000.0 / (double) acc_jobs;
        acc_ms = 0.0;
        acc_jobs = 0;
        acc_win = 0;
        if (++updates >= 3) on = false;
        if (!(tc_us > 1.0) || !(expert_bytes > 0.0) || !(link_gbps > 0.0)) return -1.0;
        const double r = expert_bytes / (tc_us * 1e-6) / 1e9;
        const double f = pcie_share_for(link_gbps, r);
        return std::fabs(f - cur) < 0.025 ? -1.0 : f;
    }
};

inline ShareRefiner make_refiner(SplitMode mode, double link_gbps, double expert_bytes) {
    ShareRefiner r;
    r.on = mode == SplitMode::Auto;
    r.link_gbps = link_gbps;
    r.expert_bytes = expert_bytes;
    return r;
}

// Lane of an expert that lands from the SSD: the planned one in every exact mode (I7 rule 1); in
// auto, the lane projected to finish first (ties keep the plan).
inline bool landed_on_cpu(bool planned_cpu, SplitMode mode, double cpu_finish_s, double gpu_finish_s) {
    if (mode != SplitMode::Auto || cpu_finish_s == gpu_finish_s) return planned_cpu;
    return cpu_finish_s < gpu_finish_s;
}

} // namespace nt::moe

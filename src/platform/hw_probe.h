#pragma once

// Hardware probe: planner inputs only (DESIGN-v2b 3.1, 4.3, 8, 9). Owner: S1.
//
// Measured once per machine and cached as flat JSON (default ~/.cache/ntransformer/hwprobe.json):
// pinned H2D/D2H, RAM read bandwidth alone and while an H2D copy runs, SSD O_DIRECT reads per
// (request size, queue depth) through the engine's reader pool, the CPU expert rate per expert
// type pair, cores/SMT/ISA. Re-read on every probe_hw() call (cheap, they change): VRAM free,
// MemAvailable, cgroup limits, the RAM budget and the worker count.
// The cache is reused only when its `key` (CPU, GPU, PCI slot, RAM size, SSD, probe sizes) matches.
// Units: GB/s are 1e9 bytes per second; byte counts are bytes.

#include <cstdint>
#include <string>
#include <vector>

namespace nt::platform {

// Expert (gate/up, down) type pairs that run on the CPU (DESIGN-v2b 2.2).
enum ExpertPair : int { kPairQ8_0 = 0, kPairIQ2_S, kPairIQ2_XXS, kPairIQ1_M, kExpertPairs };
const char* expert_pair_name(int pair);   // "q8_0_q8_0", "iq2_s_q2_0", ...

struct NvmeRate {
    uint64_t bytes = 0;   // wanted bytes per request (the aligned span read is up to one sector more)
    int qd = 0;           // reader threads = requests in flight
    double gbps = 0.0;    // wanted bytes over wall time
    double lat_us = 0.0;  // mean wall time per request per reader
};

struct HwProbe {
    int format = 1;
    std::string key;
    // ---- re-read on every probe_hw() call ----
    uint64_t vram_total = 0, vram_free = 0;   // free = min(runtime free, sysfs total - used)
    uint64_t ram_total = 0, ram_available = 0;
    uint64_t cgroup_mem_limit = 0;            // min memory.max/high up the cgroup tree; 0 = none
    double cpu_quota = 0.0;                   // cgroup cpu.max in cores; 0 = none
    uint64_t ram_budget = 0;                  // ram_budget_for(...)
    int workers = 0;                          // pool workers: physical cores - 1, within the quota
    // ---- measured, cached ----
    std::string cpu_model, gpu_name, gpu_pci, nvme_dev;
    int logical = 0, phys_cores = 0, smt = 1;
    bool avx2 = false;     // avx2 + fma + f16c
    bool avx512 = false;   // f, bw, vl, dq, vnni, vbmi, bmi2 (the x86_avx512.cpp flags)
    double h2d = 0.0, d2h = 0.0;              // pinned, 64 MiB copies, best of 4
    double ram_rd = 0.0;                      // one thread per physical core
    double ram_rd_concurrent = 0.0;           // same, while H2D copies run back to back
    double h2d_concurrent = 0.0;              // the H2D rate during that run
    bool nvme_direct = false;
    std::vector<NvmeRate> nvme;
    double nvme_rd = 0.0;                     // first size at QD 6 (the engine's read setting), else best row
    double cpu_rate[kExpertPairs] = {};       // GB/s of expert bytes, workers + host thread, one token
    std::string cpu_rate_src[kExpertPairs];   // "measured" or where the number comes from
    double probe_s = 0.0;                     // wall time of the measurement
};

struct ProbeOptions {
    std::string cache_path;                              // empty: default_cache_path()
    std::string nvme_file;                               // a file on the model's drive; empty: no SSD rows
    std::vector<uint64_t> nvme_sizes{1740800, 5222400};  // Q8_0 expert matrix, whole Q8_0 expert
    std::vector<int> nvme_qd{1, 3, 6};
    double nvme_seconds = 0.3;                           // per (size, QD) row
    bool force = false;                                  // measure even when the cache matches
    bool save = true;                                    // write the cache after measuring
};

std::string default_cache_path();   // $XDG_CACHE_HOME (or ~/.cache) /ntransformer/hwprobe.json
std::string host_key(const ProbeOptions& opt);

// The cached probe when its key matches (and !opt.force), else a fresh measurement (saved when
// opt.save). Dynamic fields are always re-read. *from_cache tells which. A forced re-measure over a
// cache with the same key keeps the share inputs within kShareInputBand (keep_share_inputs).
HwProbe probe_hw(const ProbeOptions& opt, bool* from_cache = nullptr);

// Re-probe hysteresis for the `hybrid fixed` miss share (Q4X_MISS_SHARE=fixed, src/moe/miss_split.h):
// the share is a step function of H2D and the CPU rate, so a reading that lands next to a 0.05 step
// flips the share, and the output bits, on load noise: a 0.05 step is about +-8 % wide in R, and CPU lane
// readings on Box A spread up to 1.43x between probe runs under desktop load. A fresh measurement of the
// same machine therefore keeps the cached H2D and each cached measured CPU rate unless the new reading
// differs by more than `band` of the cached value; placeholders (src other than "measured") and zero
// values are always replaced. A change of hardware changes the key and is measured afresh; after a
// smaller change (say a cgroup CPU quota that removes one worker), delete the cache to take the new
// rate. Deterministic: (cached, fresh) -> one result.
constexpr double kShareInputBand = 0.35;
void keep_share_inputs(const HwProbe& cached, HwProbe* fresh, double band = kShareInputBand);
// Always measures; touches no cache.
HwProbe measure_hw(const ProbeOptions& opt);
void read_dynamic(HwProbe* p);

std::string to_json(const HwProbe& p);
bool from_json(const std::string& text, HwProbe* out);   // false on a malformed or incomplete cache
bool save_json(const std::string& path, const HwProbe& p);   // atomic (temp + rename)

// cgroup v2: `proc_self_cgroup` is the text of /proc/self/cgroup, `root` the cgroup2 mount.
uint64_t cgroup_memory_limit(const std::string& root, const std::string& proc_self_cgroup);
double cgroup_cpu_quota(const std::string& root, const std::string& proc_self_cgroup);
// min(MemAvailable, cgroup limit) - (2 GiB + RAM/64), floored at 0 (DESIGN-v2b 8, Q4X_RAM_GB default).
uint64_t ram_budget_for(uint64_t ram_total, uint64_t ram_available, uint64_t cgroup_limit);

} // namespace nt::platform

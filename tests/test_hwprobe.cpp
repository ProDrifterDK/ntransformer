// Hardware probe test (DESIGN-v2b 9, task S1).
//
// Failure modes this test is written against:
//  F1  the JSON cache loses or rounds a field (a double, a string with spaces, an SSD row), so the
//      planner sees other inputs after a restart than in the run that measured them.
//  F2  a malformed, truncated, older-format or incomplete cache is accepted (stale or zero inputs).
//  F3  the cache is reused on another machine or another drive (key mismatch ignored), or a
//      matching cache is measured again (start-up cost, run-to-run drift of the `fixed` share).
//  F4  dynamic inputs (VRAM free, MemAvailable, cgroup) are served from the cache.
//  F5  cgroup limit parsing: "max" taken as a number, a parent's lower limit missed, memory.high
//      ignored, a cgroup-v1-only /proc/self/cgroup crashes or invents a limit.
//  F6  RAM budget formula differs from DESIGN-v2b 8 or underflows.
//  F7  units off by 1e3 / 2^30 (GB/s vs MB/s vs GiB/s): numbers outside physical ranges.
//  F8  SSD rows served by the page cache (buffered fallback) without saying so.
//  F9  SMT siblings counted as physical cores (wrong worker count), ISA flags not matching CPUID.
//  F10 the probe takes more than 10 s.
//  F11 a forced re-probe of the same machine moves a `hybrid fixed` share on load noise (a share input
//      within kShareInputBand of the cached one replaced), keeps a stale input after a real change
//      (outside the band), keeps a placeholder or zero rate, or keeps inputs across another machine.
//  F12 a CPU expert rate that is not measured on the CPU lane (a placeholder) reaches the planner.
// Live checks use the GPU when present (skipped parts are printed); `--file <path> --out <json>`
// probes the real model drive and writes the artifact; `--boxa` also checks the Box A acceptance
// (H2D and best SSD row within 15 % of 14.5 and 3.34 GB/s).

#include "platform/hw_probe.h"

#include "moe/miss_split.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace nt::platform;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static std::string tmp_dir() {
    const char* t = std::getenv("TMPDIR");
    std::string base = (t != nullptr && t[0] != 0) ? t : "/tmp";
    std::string d = base + "/test_hwprobe." + std::to_string(getpid());
    mkdir(d.c_str(), 0700);
    return d;
}

static void write_text(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << text;
}

static std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static bool same_measured(const HwProbe& a, const HwProbe& b) {
    bool ok = a.key == b.key && a.cpu_model == b.cpu_model && a.gpu_name == b.gpu_name && a.gpu_pci == b.gpu_pci &&
              a.nvme_dev == b.nvme_dev && a.logical == b.logical && a.phys_cores == b.phys_cores && a.smt == b.smt &&
              a.avx2 == b.avx2 && a.avx512 == b.avx512 && a.h2d == b.h2d && a.d2h == b.d2h && a.ram_rd == b.ram_rd &&
              a.ram_rd_concurrent == b.ram_rd_concurrent && a.h2d_concurrent == b.h2d_concurrent &&
              a.nvme_direct == b.nvme_direct && a.nvme_rd == b.nvme_rd && a.probe_s == b.probe_s &&
              a.nvme.size() == b.nvme.size();
    for (size_t i = 0; ok && i < a.nvme.size(); ++i)
        ok = a.nvme[i].bytes == b.nvme[i].bytes && a.nvme[i].qd == b.nvme[i].qd && a.nvme[i].gbps == b.nvme[i].gbps &&
             a.nvme[i].lat_us == b.nvme[i].lat_us;
    for (int i = 0; ok && i < kExpertPairs; ++i) ok = a.cpu_rate[i] == b.cpu_rate[i] && a.cpu_rate_src[i] == b.cpu_rate_src[i];
    return ok;
}

static HwProbe synthetic() {
    HwProbe p;
    p.key = "cpu|AMD Ryzen 5 8600G w/ Radeon 760M Graphics|12|30|gpu \"x\"\\y";
    p.vram_total = 17095983104ull; p.vram_free = 15000000000ull;
    p.ram_total = 32000000000ull; p.ram_available = 20000000000ull; p.cgroup_mem_limit = 12884901888ull;
    p.cpu_quota = 3.5; p.ram_budget = 1234567890123ull; p.workers = 5;
    p.cpu_model = "AMD Ryzen 5 8600G w/ Radeon 760M Graphics"; p.gpu_name = "AMD Radeon RX 9070 XT";
    p.gpu_pci = "0000:03:00.0"; p.nvme_dev = "nvme0n1";
    p.logical = 12; p.phys_cores = 6; p.smt = 2; p.avx2 = true; p.avx512 = true;
    p.h2d = 0.1 + 0.2; p.d2h = 13.000000000000002; p.ram_rd = 1.0 / 3.0; p.ram_rd_concurrent = 41.25e-3;
    p.h2d_concurrent = 1e-300; p.nvme_direct = true; p.nvme_rd = 3.0999999999999996;
    p.nvme = {{1740800, 1, 1.25, 1392.5}, {1740800, 6, 3.0999999999999996, 3370.0}, {5222400, 3, 2.9, 5402.123}};
    for (int i = 0; i < kExpertPairs; ++i) { p.cpu_rate[i] = 17.1 + i / 7.0; p.cpu_rate_src[i] = "src with spaces " + std::to_string(i); }
    p.probe_s = 4.321;
    return p;
}

static void check_json() {
    // F1
    const HwProbe p = synthetic();
    HwProbe q;
    CHECK(from_json(to_json(p), &q));
    CHECK(same_measured(p, q));
    CHECK(q.vram_free == p.vram_free && q.ram_budget == p.ram_budget && q.workers == p.workers && q.cpu_quota == p.cpu_quota);
    // F2
    const std::string good = to_json(p);
    HwProbe r;
    CHECK(!from_json("", &r));
    CHECK(!from_json("{", &r));
    CHECK(!from_json(good.substr(0, good.size() / 2), &r));
    CHECK(!from_json("not json at all", &r));
    std::string old = good;
    const size_t fpos = old.find("\"format\": 1");
    CHECK(fpos != std::string::npos);
    if (fpos != std::string::npos) old.replace(fpos, 11, "\"format\": 0");
    CHECK(!from_json(old, &r));
    std::string missing = good;
    const size_t hpos = missing.find("\"h2d_gbps\":");
    CHECK(hpos != std::string::npos);
    if (hpos != std::string::npos) missing.replace(hpos, 11, "\"hxd_gbps\":");
    CHECK(!from_json(missing, &r));
}

static void check_cgroup_and_budget(const std::string& dir) {
    // F5: a cgroup2 tree root/a/b; the process sits in /a/b
    const std::string root = dir + "/cg";
    mkdir(root.c_str(), 0700);
    mkdir((root + "/a").c_str(), 0700);
    mkdir((root + "/a/b").c_str(), 0700);
    write_text(root + "/a/memory.max", "12884901888\n");
    write_text(root + "/a/b/memory.max", "max\n");
    write_text(root + "/a/b/memory.high", "8589934592\n");
    write_text(root + "/a/cpu.max", "400000 100000\n");
    write_text(root + "/a/b/cpu.max", "max 100000\n");
    CHECK(cgroup_memory_limit(root, "0::/a/b\n") == 8589934592ull);
    CHECK(cgroup_memory_limit(root, "0::/a\n") == 12884901888ull);
    CHECK(cgroup_memory_limit(root, "0::/\n") == 0);
    CHECK(cgroup_memory_limit(root, "12:memory:/a/b\n") == 0);   // v1-only line: no limit invented
    CHECK(cgroup_memory_limit(root, "") == 0);
    CHECK(std::fabs(cgroup_cpu_quota(root, "0::/a/b\n") - 4.0) < 1e-12);
    CHECK(cgroup_cpu_quota(root, "0::/\n") == 0.0);
    // F6
    const uint64_t GiB = 1ull << 30;
    CHECK(ram_budget_for(32 * GiB, 20 * GiB, 12 * GiB) == 12 * GiB - (2 * GiB + GiB / 2));
    CHECK(ram_budget_for(32 * GiB, 20 * GiB, 0) == 20 * GiB - (2 * GiB + GiB / 2));
    CHECK(ram_budget_for(32 * GiB, 2 * GiB, 0) == 0);
}

static void check_share_hysteresis() {
    // F11, on the Box A numbers: Q8_0 readings 49.1-55.8 GB/s around the 0.15 -> 0.10 step at 54.6
    HwProbe cached = synthetic();
    cached.h2d = 14.44;
    for (int i = 0; i < kExpertPairs; ++i) { cached.cpu_rate[i] = 54.5; cached.cpu_rate_src[i] = "measured"; }
    cached.cpu_rate[kPairIQ2_S] = 19.55;
    cached.cpu_rate_src[kPairIQ2_S] = "strata-boxA-iq2xs-mix*6/6";   // a placeholder
    cached.cpu_rate[kPairIQ1_M] = 0.0;
    HwProbe fresh = cached;
    fresh.h2d = 14.42;
    fresh.cpu_rate[kPairQ8_0] = 55.8;                                // noise, crosses the step
    fresh.cpu_rate[kPairIQ2_S] = 13.7;
    fresh.cpu_rate_src[kPairIQ2_S] = "measured";
    fresh.cpu_rate[kPairIQ2_XXS] = 80.0;                             // a real change: +47 %
    fresh.cpu_rate[kPairIQ1_M] = 11.0;
    CHECK(nt::moe::pcie_share_for(fresh.h2d, fresh.cpu_rate[kPairQ8_0]) !=
          nt::moe::pcie_share_for(cached.h2d, cached.cpu_rate[kPairQ8_0]));   // the flip being prevented
    HwProbe kept = fresh;
    keep_share_inputs(cached, &kept);
    CHECK(kept.h2d == 14.44 && kept.cpu_rate[kPairQ8_0] == 54.5);
    CHECK(nt::moe::pcie_share_for(kept.h2d, kept.cpu_rate[kPairQ8_0]) == 0.15);
    CHECK(kept.cpu_rate[kPairIQ2_S] == 13.7 && kept.cpu_rate_src[kPairIQ2_S] == "measured");
    CHECK(kept.cpu_rate[kPairIQ2_XXS] == 80.0);
    CHECK(kept.cpu_rate[kPairIQ1_M] == 11.0);
    // the band edges: just inside 35 % keeps, just past it replaces
    HwProbe edge = fresh;
    edge.cpu_rate[kPairQ8_0] = 54.5 * 0.651;
    edge.cpu_rate[kPairIQ2_XXS] = 54.5 * 1.3501;
    keep_share_inputs(cached, &edge);
    CHECK(edge.cpu_rate[kPairQ8_0] == 54.5 && edge.cpu_rate[kPairIQ2_XXS] == 54.5 * 1.3501);
    // a zero or placeholder fresh reading is never replaced by the cached one
    HwProbe none = fresh;
    none.cpu_rate[kPairQ8_0] = 0.0;
    none.cpu_rate_src[kPairIQ2_XXS] = "placeholder";
    none.cpu_rate[kPairIQ2_XXS] = 54.0;
    keep_share_inputs(cached, &none);
    CHECK(none.cpu_rate[kPairQ8_0] == 0.0 && none.cpu_rate[kPairIQ2_XXS] == 54.0);
    // only the share inputs move: everything else is the fresh measurement
    CHECK(kept.d2h == fresh.d2h && kept.ram_rd == fresh.ram_rd && kept.nvme_rd == fresh.nvme_rd);
}

static bool within(double v, double ref, double tol) { return v >= ref * (1.0 - tol) && v <= ref * (1.0 + tol); }

static void print_probe(const HwProbe& p) {
    std::printf("probe: %.2f s; cpu '%s' logical %d phys %d smt %d workers %d avx2 %d avx512 %d quota %.2f\n",
                p.probe_s, p.cpu_model.c_str(), p.logical, p.phys_cores, p.smt, p.workers, p.avx2, p.avx512, p.cpu_quota);
    std::printf("probe: gpu '%s' %s vram free %.2f / %.2f GB; H2D %.2f GB/s, D2H %.2f GB/s\n", p.gpu_name.c_str(),
                p.gpu_pci.c_str(), p.vram_free / 1e9, p.vram_total / 1e9, p.h2d, p.d2h);
    std::printf("probe: RAM read %.2f GB/s alone, %.2f GB/s with H2D running (H2D %.2f GB/s meanwhile)\n", p.ram_rd,
                p.ram_rd_concurrent, p.h2d_concurrent);
    std::printf("probe: RAM total %.2f GiB, available %.2f GiB, cgroup %.2f GiB, budget %.2f GiB\n", p.ram_total / 1073741824.0,
                p.ram_available / 1073741824.0, p.cgroup_mem_limit / 1073741824.0, p.ram_budget / 1073741824.0);
    std::printf("probe: SSD %s direct %d, nvme_rd %.2f GB/s\n", p.nvme_dev.c_str(), p.nvme_direct, p.nvme_rd);
    for (const auto& r : p.nvme)
        std::printf("probe:   %8llu B QD %d: %.3f GB/s, %.0f us/request\n", (unsigned long long) r.bytes, r.qd, r.gbps, r.lat_us);
    for (int i = 0; i < kExpertPairs; ++i)
        std::printf("probe: CPU expert rate %-13s %.2f GB/s (%s)\n", expert_pair_name(i), p.cpu_rate[i], p.cpu_rate_src[i].c_str());
}

static bool isa_avx512() {
#if defined(__x86_64__) || defined(__i386__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("bmi2");
#else
    return false;
#endif
}

static void check_live(const ProbeOptions& base, bool boxa, const std::string& out) {
    ProbeOptions opt = base;
    opt.force = true;
    const auto t0 = std::chrono::steady_clock::now();
    bool hit = true;
    HwProbe p = probe_hw(opt, &hit);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    print_probe(p);
    std::printf("probe: wall %.2f s (incl. GPU runtime init)\n", wall);
    CHECK(!hit);
    CHECK(wall < 10.0);   // F10
    // F9
    CHECK(p.logical >= 1 && p.phys_cores >= 1 && p.phys_cores <= p.logical);
    CHECK(p.phys_cores * p.smt == p.logical);
    {
        // an independent source: the SMT siblings of the first CPU ("0-1", "0,6", "3")
        cpu_set_t set;
        CPU_ZERO(&set);
        int first = -1;
        if (sched_getaffinity(0, sizeof set, &set) == 0)
            for (int i = 0; i < CPU_SETSIZE && first < 0; ++i)
                if (CPU_ISSET(i, &set)) first = i;
        const std::string sib = read_text("/sys/devices/system/cpu/cpu" + std::to_string(first) + "/topology/thread_siblings_list");
        if (!sib.empty()) {
            int n = 0, a = 0, b = 0;
            std::istringstream in(sib);
            std::string part;
            while (std::getline(in, part, ','))
                n += std::sscanf(part.c_str(), "%d-%d", &a, &b) == 2 ? b - a + 1 : 1;
            CHECK(p.smt == n);
        }
    }
    CHECK(p.workers == (p.cpu_quota > 0 ? std::max(0, std::min(p.phys_cores - 1, (int) p.cpu_quota - 1)) : p.phys_cores - 1));
    CHECK(p.avx512 == isa_avx512());
#if defined(__x86_64__)
    CHECK(p.avx2 == (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")));
#endif
    // F7
    CHECK(p.ram_rd > 2.0 && p.ram_rd < 1000.0);
    CHECK(p.ram_rd_concurrent > 1.0 && p.ram_rd_concurrent < 1000.0);
    // F7, F12: every pair measured through the CPU lane, none from a placeholder
    for (int i = 0; i < kExpertPairs; ++i)
        CHECK(p.cpu_rate[i] > 0.5 && p.cpu_rate[i] < 1000.0 && p.cpu_rate_src[i] == "measured");
    CHECK(p.ram_total > (1ull << 30) && p.ram_available <= p.ram_total);
    CHECK(p.ram_budget == ram_budget_for(p.ram_total, p.ram_available, p.cgroup_mem_limit));
    if (!p.gpu_name.empty()) {
        CHECK(p.h2d > 1.0 && p.h2d < 128.0);
        CHECK(p.d2h > 1.0 && p.d2h < 128.0);
        CHECK(p.h2d_concurrent > 0.5 && p.h2d_concurrent < 128.0);
        CHECK(p.vram_total > (1ull << 30) && p.vram_free > 0 && p.vram_free <= p.vram_total);
    } else {
        std::printf("SKIP part: no GPU, H2D/D2H/VRAM not measured\n");
        CHECK(p.h2d == 0.0 && p.vram_total == 0);
    }
    // F8
    CHECK(p.nvme.size() == opt.nvme_sizes.size() * opt.nvme_qd.size());
    for (const auto& r : p.nvme) CHECK(r.gbps > 0.0 && r.gbps < 100.0 && r.lat_us > 0.0);
    if (!p.nvme_direct) std::printf("NOTE: %s has no O_DIRECT; SSD rows are buffered reads\n", opt.nvme_file.c_str());

    // F3, F4: the cache now matches: reused, not measured again, dynamic fields re-read
    const auto t1 = std::chrono::steady_clock::now();
    ProbeOptions again = base;
    again.force = false;
    again.nvme_seconds = 0.02;   // not part of the key; keeps the re-measurements below short
    HwProbe c = probe_hw(again, &hit);
    const double wall2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    CHECK(hit);
    CHECK(same_measured(p, c));
    CHECK(wall2 < 2.0);
    std::printf("probe: cached reload %.3f s\n", wall2);
    {
        // F4: a cache whose dynamic fields are absurd still yields live values
        HwProbe tampered = c;
        tampered.ram_available = 1;
        tampered.vram_free = 1;
        tampered.workers = 999;
        CHECK(save_json(base.cache_path, tampered));
        HwProbe d = probe_hw(again, &hit);
        CHECK(hit && d.ram_available > 1 && d.workers != 999 && (p.gpu_name.empty() || d.vram_free > 1));
    }
    {
        // F11 wiring: a forced re-probe over this machine's cache leaves every share input either equal
        // to the cached one or more than kShareInputBand away from it (true whatever the new readings)
        CHECK(save_json(base.cache_path, c));
        ProbeOptions redo = again;
        redo.force = true;
        HwProbe r = probe_hw(redo, &hit);
        CHECK(!hit);
        auto kept_or_far = [](double cached, double now) {
            return now == cached || std::fabs(now - cached) > kShareInputBand * cached;
        };
        CHECK(kept_or_far(c.h2d, r.h2d) || c.h2d == 0.0);
        int kept = 0;
        for (int i = 0; i < kExpertPairs; ++i) {
            CHECK(kept_or_far(c.cpu_rate[i], r.cpu_rate[i]));
            kept += r.cpu_rate[i] == c.cpu_rate[i];
        }
        std::printf("probe: forced re-probe kept %d of %d CPU rates within the %.0f %% band\n", kept, kExpertPairs,
                    kShareInputBand * 100);
    }
    {
        // F3: another machine's cache is not reused
        HwProbe other = c;
        other.key += "|other";
        other.h2d = 99.0;
        CHECK(save_json(base.cache_path, other));
        HwProbe e = probe_hw(again, &hit);
        CHECK(!hit && e.key == p.key && e.h2d != 99.0);
        HwProbe f;
        CHECK(from_json(read_text(base.cache_path), &f) && f.key == p.key);   // re-saved with this key
        // a corrupt cache file is measured again, not trusted
        write_text(base.cache_path, "{\"format\": 1, \"key\": ");
        HwProbe g = probe_hw(again, &hit);
        CHECK(!hit && g.key == p.key);
        if (!out.empty()) {
            // the artifact is the measurement of the forced run (no second run mixed in)
            CHECK(save_json(out, p));
            std::printf("probe: wrote %s\n", out.c_str());
        }
    }
    if (boxa) {
        // 3.34 GB/s is the Phase 1 bench on real 1,740,800 B slices, the plateau from 2 threads up
        // (its 4 MiB control read 3.82-3.84), so it is compared with the 1.74 MB rows at QD > 1.
        double slice = 0.0, best = 0.0;
        for (const auto& r : p.nvme) {
            best = std::max(best, r.gbps);
            if (r.bytes == 1740800 && r.qd > 1) slice = std::max(slice, r.gbps);
        }
        std::printf("Box A acceptance: H2D %.2f vs 14.5 GB/s (%+.1f %%), 1.74 MB SSD rows QD>1 %.2f vs 3.34 GB/s (%+.1f %%); "
                    "best row %.2f vs the 4 MiB control 3.83\n",
                    p.h2d, (p.h2d / 14.5 - 1) * 100, slice, (slice / 3.34 - 1) * 100, best);
        CHECK(within(p.h2d, 14.5, 0.15));
        CHECK(within(slice, 3.34, 0.15));
    }
}

int main(int argc, char** argv) {
    std::string file, out;
    bool boxa = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--file") && i + 1 < argc) file = argv[++i];
        else if (!std::strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else if (!std::strcmp(argv[i], "--boxa")) boxa = true;
        else { std::printf("usage: test_hwprobe [--file <path on the model drive>] [--out <json>] [--boxa]\n"); return 2; }
    }
    const std::string dir = tmp_dir();
    check_json();
    check_cgroup_and_budget(dir);
    check_share_hysteresis();

    ProbeOptions opt;
    opt.cache_path = dir + "/hwprobe.json";
    std::string scratch;
    if (file.empty()) {
        // A small scratch file exercises the SSD path; its rates say nothing about the model drive.
        scratch = dir + "/nvme.bin";
        std::vector<char> buf(1 << 20, 0x5a);
        FILE* f = std::fopen(scratch.c_str(), "wb");
        for (int i = 0; f != nullptr && i < 32; ++i) std::fwrite(buf.data(), 1, buf.size(), f);
        if (f != nullptr) { std::fflush(f); fsync(fileno(f)); std::fclose(f); }
        opt.nvme_file = scratch;
        opt.nvme_seconds = 0.05;
    } else {
        opt.nvme_file = file;
    }
    check_live(opt, boxa, out);

    if (!scratch.empty()) unlink(scratch.c_str());
    unlink(opt.cache_path.c_str());
    unlink((dir + "/cg/a/b/memory.max").c_str()); unlink((dir + "/cg/a/b/memory.high").c_str());
    unlink((dir + "/cg/a/b/cpu.max").c_str()); unlink((dir + "/cg/a/memory.max").c_str());
    unlink((dir + "/cg/a/cpu.max").c_str());
    rmdir((dir + "/cg/a/b").c_str()); rmdir((dir + "/cg/a").c_str()); rmdir((dir + "/cg").c_str()); rmdir(dir.c_str());
    if (fails != 0) {
        std::printf("test_hwprobe: %d FAIL\n", fails);
        return 1;
    }
    std::printf("test_hwprobe: ok\n");
    return 0;
}

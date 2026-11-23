// Expert store E2E on a synthetic mixed-size file (DESIGN-v2b 9, task S8a). Owner: S8a.
// The T1.5 scenarios (reader, fences, prefetch, unions, errors, stress) stay in
// tests/test_q4x_streamer.cpp, which drives the same nt::moe::ExpertStore.
//
// Failure modes this test must catch:
//   - per-layer slot sizes: a layer served from another slot class (wrong length or part count),
//     classes sharing slots of different sizes, or a wrong in_off on 32 B-misaligned offsets in
//     one of the three sizes
//   - capacity counted over the wrong class or lane (CPU-lane experts need no VRAM slot)
//   - exclusive tiers: an expert left in both VRAM and RAM after its upload; a demoted VRAM
//     victim copied back with the wrong bytes (or with the next occupant's bytes, if the H2D
//     into its slot does not wait for the D2H)
//   - profile part: a profile expert evicted by admission traffic, demoted into the wrong slot,
//     or not restored to its own slot after a trip through VRAM
//   - CPU lane: host pointers off by in_off, a CPU-lane expert given a VRAM slot, an SSD read
//     for the CPU lane not admitted to the arena
//   - I7: VRAM membership depending on reader timing, on prefetch, or on a consumer fence
//     (Ordered policy); refs out of the caller's order (I4)
//   - the store's full-state scans (check_invariants, on here) throwing on a legal sequence
//
// Checks (each phase prints PASS/FAIL; any FAIL exits 1): every expert served is hashed
// against the file (GPU lane: VRAM slot copied back; CPU lane: host[] in the arena), tier
// membership checked over every (layer, expert) after every batch, and two runs of one random
// sequence with different reader timing compared batch by batch (sources, VRAM slots, digest).
// Artifact: JSON log (--log or MOE_STORE_LOG, default <dir>/moe_store_log.json).
// Fill mode (--fill <gguf>, not registered with CTest): see fill() below.
//
// The synthetic file (~0.55 GB in --dir or MOE_STORE_DIR, default $TMPDIR or /var/tmp) has
// 6 layers x 64 experts in three slot classes: 3 x 368,672 B, 3 x 430,112 B, and 2 parts
// (1,105,952 + 552,992 B, a fused gate_up). Every tensor starts at a 32 B multiple that is not
// 4 KiB-aligned. Its bytes are a function of the file offset.
//
// Exit 77 (SKIP) when no GPU is visible.

#include "io/direct_reader.h"
#include "model/loader.h"
#include "moe/expert_store.h"

#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__)
#define moe_test_launch_host_func hipLaunchHostFunc
#else
#define moe_test_launch_host_func cudaLaunchHostFunc
#endif

using namespace nt::io;
using namespace nt::moe;
using Clock = std::chrono::steady_clock;

namespace {

int g_fail = 0;
std::vector<std::string> g_failures;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        g_failures.push_back(what);
        std::printf("  FAIL: %s\n", what.c_str());
        std::fflush(stdout);
    }
}

void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double secs_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}
constexpr uint64_t kSeed = 0x3a1f00d5eed5ull;
inline uint64_t file_word(uint64_t i) { return splitmix64(i ^ kSeed); }
inline uint64_t hash_step(uint64_t h, uint64_t w) {
    h = (h ^ w) * 0x100000001b3ull;
    return h ^ (h >> 29);
}
constexpr uint64_t kHashInit = 0xcbf29ce484222325ull;
uint64_t hash_bytes(const uint8_t* p, size_t n) {
    uint64_t h = kHashInit;
    for (size_t i = 0; i < n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = hash_step(h, w);
    }
    return h;
}
uint64_t hash_file_range(uint64_t off, size_t n) {
    uint64_t h = kHashInit;
    for (size_t i = 0; i < n / 8; ++i) h = hash_step(h, file_word(off / 8 + i));
    return h;
}
std::string hex64(uint64_t v) {
    char b[20];
    std::snprintf(b, sizeof b, "%016" PRIx64, v);
    return b;
}

// ------------------------------------------------------------ mixed file

constexpr int kL = 6, kE = 64;
struct ClassDef { int parts; size_t len[3]; };
const ClassDef kClass[3] = {{3, {368672, 368672, 368672}}, {3, {430112, 430112, 430112}}, {2, {1105952, 552992, 0}}};
inline const ClassDef& cdef(int layer) { return kClass[layer % 3]; }
constexpr size_t kMaxSlot = 3 * 430112 + 3 * 256;

struct Synth {
    std::string path;
    uint64_t base[kL][3] = {};
    uint64_t size = 0;
};

Synth make_layout(const std::string& dir) {
    Synth s;
    s.path = dir + "/moe_store_mixed_v1.bin";
    uint64_t off = 4096;
    int t = 0;
    for (int l = 0; l < kL; ++l)
        for (int p = 0; p < cdef(l).parts; ++p, ++t) {
            off = (off + 4095) / 4096 * 4096 + 32ull * (1 + (uint64_t)(t * 37) % 127);   // never aligned
            s.base[l][p] = off;
            off += (uint64_t)kE * cdef(l).len[p];
        }
    s.size = (off + 4095) / 4096 * 4096 + 4096;
    return s;
}

void* aligned_buf(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, n)) throw std::bad_alloc();
    return p;
}
void fill_words(uint8_t* p, uint64_t off, size_t n) {
    for (size_t i = 0; i < n / 8; ++i) {
        const uint64_t w = file_word(off / 8 + i);
        std::memcpy(p + i * 8, &w, 8);
    }
}
bool synth_valid(const Synth& s) {
    const int fd = ::open(s.path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    bool ok = lseek(fd, 0, SEEK_END) == (off_t)s.size;
    const size_t n = 1 << 20;
    auto* buf = static_cast<uint8_t*>(aligned_buf(n));
    auto* want = static_cast<uint8_t*>(aligned_buf(n));
    std::mt19937_64 rng(11);
    for (int i = 0; ok && i < 8; ++i) {
        const uint64_t off = (i == 7 ? s.size - n : rng() % (s.size - n)) / 4096 * 4096;
        ok = pread(fd, buf, n, (off_t)off) == (ssize_t)n;
        fill_words(want, off, n);
        ok = ok && std::memcmp(buf, want, n) == 0;
    }
    free(buf);
    free(want);
    ::close(fd);
    return ok;
}
bool synth_create(const Synth& s) {
    if (synth_valid(s)) return true;
    std::printf("creating %s (%.3f GB)\n", s.path.c_str(), s.size / 1e9);
    const int fd = ::open(s.path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { std::perror("open"); return false; }
    const size_t chunk = 8u << 20;
    auto* buf = static_cast<uint8_t*>(aligned_buf(chunk));
    bool ok = true;
    for (uint64_t off = 0; ok && off < s.size; off += chunk) {
        const size_t n = (size_t)std::min<uint64_t>(chunk, s.size - off);
        fill_words(buf, off, n);
        ok = pwrite(fd, buf, n, (off_t)off) == (ssize_t)n;
    }
    fsync(fd);
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    free(buf);
    return ok && synth_valid(s);
}

struct Env {
    Synth sy;
    std::mutex mu;
    std::unordered_map<uint64_t, uint64_t> exp;   // offset -> hash
    uint8_t* check_host = nullptr;
    cudaStream_t vs = nullptr;

    uint64_t expected(int l, int e, int p) {
        const uint64_t off = sy.base[l][p] + (uint64_t)e * cdef(l).len[p];
        std::lock_guard<std::mutex> lk(mu);
        auto it = exp.find(off);
        if (it != exp.end()) return it->second;
        return exp[off] = hash_file_range(off, cdef(l).len[p]);
    }
    // Per-layer slot counts; the store sums them per class (layers l, l+3 share one).
    ExpertStoreConfig config(int fid, size_t vram_per_layer, size_t ram_per_layer) const {
        ExpertStoreConfig c;
        c.n_layers = kL;
        c.n_experts = kE;
        c.layers.resize(kL);
        for (int l = 0; l < kL; ++l)
            for (int p = 0; p < cdef(l).parts; ++p)
                c.layers[(size_t)l].push_back({fid, sy.base[l][p], cdef(l).len[p], cdef(l).len[p]});
        c.vram_slots.assign(kL, vram_per_layer);
        c.ram_slots.assign(kL, ram_per_layer);
        c.vram_protected_percent = 0;
        c.ram_arena_bytes = 8ull << 20;
        c.check_invariants = true;
        return c;
    }
};

uint64_t verify(Env& env, ExpertStore& s, int k, int layer, int expert, const char* phase) {
    const ExpertRef& r = s.ref(k);
    uint64_t h = kHashInit;
    bool ok = r.key == s.key(layer, expert);
    for (int p = 0; p < cdef(layer).parts; ++p) {
        const size_t len = cdef(layer).len[p];
        const uint8_t* src;
        if (r.cpu) {
            ok = ok && r.host_ready && !r.dev && r.vram_slot < 0;
            src = r.host[p];
        } else {
            if (r.ready) cuda_ok(cudaStreamWaitEvent(env.vs, r.ready, 0), "wait ready");
            cuda_ok(cudaMemcpyAsync(env.check_host, r.dev + s.part_offset(layer, p), len, cudaMemcpyDeviceToHost, env.vs),
                    "D2H verify");
            cuda_ok(cudaStreamSynchronize(env.vs), "sync verify");
            src = env.check_host;
        }
        const uint64_t got = src ? hash_bytes(src, len) : 0;
        ok = ok && got == env.expected(layer, expert, p);
        h = hash_step(h, got);
    }
    if (!ok)
        check(false, std::string(phase) + ": bytes of layer " + std::to_string(layer) + " expert " +
                         std::to_string(expert) + (r.cpu ? " (CPU lane)" : " (GPU lane)") + " differ from the file");
    return h;
}

// One batch end to end; sources: V/R/N per k, lowercase for the CPU lane.
std::vector<uint64_t> run_batch(Env& env, ExpertStore& s, int layer, const std::vector<int32_t>& ids,
                                const std::vector<uint8_t>& cpu, const char* phase, std::string* sources = nullptr,
                                std::vector<int>* slots = nullptr) {
    s.begin_layer(layer, ids.data(), (int)ids.size(), cpu.empty() ? nullptr : cpu.data());
    std::vector<uint64_t> h(ids.size(), 0);
    std::vector<bool> done(ids.size(), false);
    for (size_t k = 0; k < ids.size(); ++k) {
        const ExpertRef& r = s.ref((int)k);
        if (r.cpu ? r.host_ready : r.uploaded) { h[k] = verify(env, s, (int)k, layer, ids[k], phase); done[k] = true; }
    }
    for (int k; (k = s.next_ready()) >= 0;) {
        h[(size_t)k] = verify(env, s, k, layer, ids[(size_t)k], phase);
        done[(size_t)k] = true;
    }
    for (size_t k = 0; k < ids.size(); ++k) {
        if (!done[k]) h[k] = verify(env, s, (int)k, layer, ids[k], phase);
        const ExpertRef& r = s.ref((int)k);
        char c = "VRN"[(int)r.source];
        if (r.cpu) c = (char)(c - 'A' + 'a');
        if (sources) *sources += c;
        if (slots) slots->push_back(r.vram_slot);
    }
    s.end_layer(env.vs);
    return h;
}

// Exclusive tiers over every expert, independent of the store's own scan.
bool exclusive(ExpertStore& s) {
    for (int l = 0; l < kL; ++l)
        for (int e = 0; e < kE; ++e)
            if (s.in_vram(l, e) && s.in_ram(l, e)) return false;
    return true;
}

std::string stats_json(const StoreStats& st) {
    char b[768];
    std::snprintf(b, sizeof b,
                  "{\"batches\":%" PRIu64 ",\"vram_hits\":%" PRIu64 ",\"ram_hits\":%" PRIu64 ",\"nvme_misses\":%" PRIu64
                  ",\"cpu_refs\":%" PRIu64 ",\"h2d_bytes\":%" PRIu64 ",\"read_bytes\":%" PRIu64 ",\"ram_moves\":%" PRIu64
                  ",\"demotions\":%" PRIu64 ",\"demotions_dropped\":%" PRIu64 ",\"vram_fence_waits\":%" PRIu64
                  ",\"vram_fence_skips\":%" PRIu64 ",\"profile_loaded\":%" PRIu64 ",\"admission_seeded\":%" PRIu64 ",\"vram_digest\":\"%s\"}",
                  st.batches, st.vram_hits, st.ram_hits, st.nvme_misses, st.cpu_refs, st.h2d_bytes, st.read_bytes,
                  st.ram_moves, st.demotions, st.demotions_dropped, st.vram_fence_waits, st.vram_fence_skips,
                  st.profile_loaded, st.admission_seeded, hex64(st.vram_digest).c_str());
    return b;
}

std::vector<int32_t> range_ids(int from, int n) {
    std::vector<int32_t> v;
    for (int i = 0; i < n; ++i) v.push_back(from + i);
    return v;
}

// ------------------------------------------------------------------ phases

void test_mixed(Env& env, std::string& js) {
    std::printf("[mixed] three slot sizes, per-class capacity, 32 B-misaligned offsets, CPU-lane capacity\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    ExpertStore s(env.config(f, 4, 6), rd);   // 8 VRAM and 12 RAM slots per class
    check(s.slot_classes() == 3, "three slot classes");
    check(s.slot_class(0) == s.slot_class(3) && s.slot_class(1) == s.slot_class(4) && s.slot_class(0) != s.slot_class(1),
          "layers with equal part lengths share a class");
    check(s.vram_slots(0) == 8 && s.ram_slots(5) == 12, "per-layer counts summed per class");
    check(s.parts(2) == 2 && s.part_len(2, 0) == 1105952 && s.part_len(1, 2) == 430112, "per-layer part layout");
    check(s.vram_slot_bytes(0) < s.vram_slot_bytes(1) && s.vram_slot_bytes(1) < s.vram_slot_bytes(2),
          "slot size follows the class");
    for (int l = 0; l < kL; ++l) check(s.ram_slot_bytes(l) % 4096 == 0, "RAM slot size aligned (I5)");
    std::string src;
    // Every tensor residue, every class, twice (second round: VRAM hits and cross-layer evictions).
    for (int round = 0; round < 2; ++round)
        for (int l = 0; l < kL; ++l) run_batch(env, s, l, range_ids(round * 8, 8), {}, "mixed", &src);
    check(exclusive(s), "exclusive after mixed rounds");
    // Layers 0 and 3 share 8 VRAM slots: layer 3's batch evicted layer 0's experts.
    check(!s.in_vram(0, 8) && s.in_vram(3, 8), "classes share slots across their layers");
    std::vector<int32_t> nine = range_ids(20, 9);
    bool threw = false;
    try { s.begin_layer(1, nine.data(), 9); } catch (const std::length_error&) { threw = true; }
    check(threw, "9 GPU-lane experts > 8 VRAM slots of the class: length_error");
    std::vector<uint8_t> cpu(9, 0);
    cpu[0] = cpu[4] = cpu[8] = 1;
    run_batch(env, s, 1, nine, cpu, "mixed-cpu", &src);   // 6 GPU + 3 CPU fit
    check(exclusive(s), "exclusive after a mixed-lane batch");
    js += ",\"mixed\":{\"sources\":\"" + src + "\",\"stats\":" + stats_json(s.stats()) + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

void test_exclusive_cpu(Env& env, std::string& js) {
    std::printf("[exclusive_cpu] demotion bytes, moves out of the arena, CPU lane host pointers and admission\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    ExpertStore s(env.config(f, 3, 8), rd);   // class 2 (layers 2, 5): 6 VRAM, 16 RAM slots
    std::string src;
    run_batch(env, s, 2, range_ids(0, 6), {}, "excl-fill", &src);
    check(s.in_vram(2, 0) && !s.in_ram(2, 0), "file read for the GPU lane left the arena (staging only)");
    check(s.stats().ram_moves == 6, "six arena entries moved out after upload");
    run_batch(env, s, 5, range_ids(10, 6), {}, "excl-flush", &src);   // evicts layer 2's six
    check(!s.in_vram(2, 0) && s.in_ram(2, 0) && s.stats().demotions == 6, "VRAM victims demoted into the arena");
    // Demoted bytes, read by the CPU lane straight from the arena.
    const uint64_t cpu0 = s.stats().cpu_refs;
    run_batch(env, s, 2, {0, 1}, {1, 1}, "excl-cpu-demoted", &src);
    check(s.stats().cpu_refs == cpu0 + 2 && !s.in_vram(2, 0) && s.in_ram(2, 0), "CPU-lane RAM hit stays in the arena");
    // GPU-lane RAM hit on a demoted expert: H2D from the arena, then the expert leaves it.
    run_batch(env, s, 2, {1}, {}, "excl-gpu-demoted", &src);
    check(s.in_vram(2, 1) && !s.in_ram(2, 1), "GPU-lane RAM hit moved the expert to VRAM");
    // CPU lane, file miss: admitted to the arena (L1) and a RAM hit next time, never in VRAM.
    run_batch(env, s, 5, {40, 41, 40}, {1, 1, 1}, "excl-cpu-miss", &src);
    check(s.in_ram(5, 40) && !s.in_vram(5, 40), "CPU-lane file read admitted to the arena");
    const uint64_t rh = s.stats().ram_hits;
    run_batch(env, s, 5, {40}, {1}, "excl-cpu-rehit", &src);
    check(s.stats().ram_hits == rh + 1, "admitted CPU-lane expert is a RAM hit");
    // The lane flag is ignored for a VRAM-resident expert.
    run_batch(env, s, 2, {1}, {1}, "excl-cpu-vram", &src);
    check(src.back() == 'V', "CPU lane on a VRAM-resident expert is served from VRAM");
    // Churn with prefetch, both lanes, then every expert of the class read back.
    std::mt19937_64 rng(5);
    for (int b = 0; b < 40; ++b) {
        const int layer = (b & 1) ? 5 : 2;
        std::vector<int32_t> ids;
        std::set<int32_t> used;
        while (ids.size() < 6) {
            const int32_t e = (int32_t)(rng() % 24);
            if (used.insert(e).second) ids.push_back(e);
        }
        std::vector<uint8_t> cpu(6);
        for (auto& c : cpu) c = (uint8_t)(rng() % 2);
        if (b % 4 == 0) {
            const int32_t pf[3] = {(int32_t)(rng() % 24), (int32_t)(rng() % 24), (int32_t)(rng() % 24)};
            s.prefetch(7 - layer, pf, 3);
        }
        run_batch(env, s, layer, ids, cpu, "excl-churn", &src);
        if (!exclusive(s)) { check(false, "exclusive after churn batch " + std::to_string(b)); break; }
    }
    s.drain_reads();
    for (int e = 0; e < 24; e += 6) run_batch(env, s, 2, range_ids(e, 6), {1, 0, 1, 0, 1, 0}, "excl-readback", &src);
    const StoreStats st = s.stats();
    check(st.demotions > 6 && st.ram_moves > 6 && st.cpu_refs > 0, "demotions, moves and CPU refs exercised");
    js += ",\"exclusive_cpu\":{\"sources\":\"" + src + "\",\"stats\":" + stats_json(st) + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

void test_profile(Env& env, std::string& js) {
    std::printf("[profile] profile part filled, protected from admission traffic, restored after VRAM trips\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    ExpertStore s(env.config(f, 4, 6), rd);   // per class: 8 VRAM, 12 RAM -> 6 profile + 6 admission
    std::vector<std::pair<int, int>> ranked;
    for (int e = 0; e < 10; ++e)
        for (int l = 0; l < kL; ++l) ranked.emplace_back(l, 50 + e);   // layers interleaved
    s.load_profile(ranked, 50);
    StoreStats st = s.stats();
    check(st.profile_slots == 18 && st.profile_loaded == 18, "6 profile slots per class, all loaded");
    // Per class the best six: layers l and l+3 alternate in the ranking -> experts 50..52 of each.
    check(s.in_profile(0, 50) && s.in_profile(3, 52) && !s.in_profile(0, 53) && s.in_ram(3, 52), "best-ranked fill");
    check(st.admission_seeded == 18 && s.in_ram(0, 53) && !s.in_profile(0, 53) && s.in_ram(3, 55),
          "admission part seeded with the next ranks");
    bool threw = false;
    try { s.load_profile(ranked, 50); } catch (const std::logic_error&) { threw = true; }
    check(threw, "load_profile runs once");
    std::string src;
    // Seeded in rank order with the hottest at the MRU end: 4 CPU-lane misses in class 0 evict
    // the 4 lowest seeds ((3,55), (0,55), (3,54), (0,54)) and keep (0,53), (3,53).
    run_batch(env, s, 0, range_ids(0, 4), {1, 1, 1, 1}, "profile-seed", &src);
    check(s.in_ram(0, 53) && s.in_ram(3, 53) && !s.in_ram(0, 54) && !s.in_ram(3, 55), "seed order: hottest kept");
    // Admission churn: CPU-lane misses and prefetches far above the 6 admission slots.
    for (int b = 0; b < 12; ++b) {
        const int layer = b % kL;
        run_batch(env, s, layer, range_ids(b * 3 % 40, 4), {1, 1, 1, 1}, "profile-churn", &src);
        const std::vector<int32_t> pf = range_ids(30 + b, 6);
        s.prefetch(layer, pf.data(), 6);
    }
    s.drain_reads();
    bool kept = true;
    for (int l = 0; l < kL; ++l)
        for (int e = 50; e < 53; ++e) kept = kept && s.in_ram(l, e);
    check(kept, "profile experts survive admission traffic");
    // A profile expert goes up to VRAM (leaves its slot), is evicted, and comes back to its slot.
    run_batch(env, s, 1, {51}, {}, "profile-up", &src);
    check(s.in_vram(1, 51) && !s.in_ram(1, 51) && s.in_profile(1, 51), "profile expert moved to VRAM");
    run_batch(env, s, 4, range_ids(0, 4), {}, "profile-flush", &src);   // 4 + 1 of 8 slots used
    run_batch(env, s, 4, range_ids(4, 4), {}, "profile-flush", &src);   // the LRU end, (1, 51), goes
    check(!s.in_vram(1, 51) && s.in_ram(1, 51), "evicted profile expert demoted back to its slot");
    run_batch(env, s, 1, {51, 50}, {1, 1}, "profile-cpu", &src);
    check(exclusive(s), "exclusive with a profile part");
    js += ",\"profile\":{\"sources\":\"" + src + "\",\"stats\":" + stats_json(s.stats()) + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

struct Hold {
    int ms;
    static void fn(void* p) { std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<Hold*>(p)->ms)); }
};

// The T1.5 fence-skip scene under the Ordered policy: A (LRU end) is fenced by a held consumer,
// B is touched on a free stream, then C needs 8 slots. Ordered must evict exactly what it evicts
// with no consumer held (A), waiting for the fence; SkipFenced would keep A and evict B.
void test_i7_fence(Env& env, std::string& js) {
    std::printf("[i7_fence] Ordered victims do not depend on consumer fences\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    cudaStream_t held, other = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&held, cudaStreamNonBlocking), "stream");
    Hold hold{1500};
    std::vector<cudaStream_t> made;
    cudaEvent_t probe;
    cuda_ok(cudaEventCreateWithFlags(&probe, cudaEventDisableTiming), "event");
    cuda_ok(moe_test_launch_host_func(held, &Hold::fn, &hold), "host func");
    for (int i = 0; i < 4 && !other; ++i) {   // a stream not serialized behind the held one
        cudaStream_t t;
        cuda_ok(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking), "stream");
        made.push_back(t);
        cuda_ok(cudaEventRecord(probe, t), "probe");
        const auto tp = Clock::now();
        while (cudaEventQuery(probe) == cudaErrorNotReady && secs_since(tp) < 0.15)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if (cudaEventQuery(probe) == cudaSuccess) other = t;
    }
    cuda_ok(cudaStreamSynchronize(held), "drain held");
    if (!other) {
        std::printf("  note: every probed stream is serialized behind the held stream; scene not checkable\n");
        js += ",\"i7_fence\":{\"applicable\":false}";
    } else {
        auto scene = [&](bool with_hold, std::string& membership) {
            ExpertStoreConfig cfg = env.config(f, 8, 8);   // class 0: 16 VRAM slots
            ExpertStore s(cfg, rd);
            const std::vector<int32_t> a = range_ids(0, 8), b = range_ids(8, 8), c = range_ids(16, 8);
            run_batch(env, s, 0, a, {}, "i7-A");
            run_batch(env, s, 0, b, {}, "i7-B");
            s.begin_layer(0, a.data(), 8);   // touch A, fence it on the (held) consumer
            if (with_hold) cuda_ok(moe_test_launch_host_func(held, &Hold::fn, &hold), "host func");
            s.end_layer(held);
            s.begin_layer(0, b.data(), 8);   // touch B on the free stream: A is now the LRU end
            s.end_layer(other);
            cuda_ok(cudaStreamSynchronize(other), "sync other");
            const auto t0 = Clock::now();
            run_batch(env, s, 0, c, {}, "i7-C");
            const double dt = secs_since(t0);
            for (int e = 0; e < 24; ++e) membership += s.in_vram(0, e) ? '1' : '0';
            cuda_ok(cudaStreamSynchronize(held), "sync held");
            return std::make_pair(s.stats(), dt);
        };
        std::string m_free, m_held;
        const auto r_free = scene(false, m_free);
        const auto r_held = scene(true, m_held);
        check(m_free == m_held, "VRAM membership identical with and without a held consumer (" + m_free + " vs " +
                                    m_held + ")");
        check(r_free.first.vram_digest == r_held.first.vram_digest, "VRAM digest identical with and without a hold");
        check(r_held.first.vram_fence_waits > 0 && r_held.second > 0.3, "Ordered waited for the fenced victim");
        check(m_held.substr(0, 8) == "00000000", "A (LRU end) evicted despite its fence");
        js += ",\"i7_fence\":{\"applicable\":true,\"membership\":\"" + m_held + "\",\"held_wait_s\":" +
              std::to_string(r_held.second) + ",\"stats_held\":" + stats_json(r_held.first) + "}";
    }
    for (auto t : made) cuda_ok(cudaStreamDestroy(t), "destroy");
    cuda_ok(cudaEventDestroy(probe), "destroy event");
    cuda_ok(cudaStreamDestroy(held), "destroy");
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

struct Run {
    std::vector<std::string> sources;
    std::vector<std::vector<int>> slots;
    std::vector<std::vector<uint64_t>> hashes;
    StoreStats st;
    double seconds = 0;
};

Run stress(Env& env, int threads, int max_delay_us, uint64_t seed, int batches) {
    Run out;
    std::atomic<uint64_t> dseed{seed};
    Reader rd(ReaderConfig{threads, false, [&, max_delay_us](const ReadRequest&) {
                               thread_local std::mt19937 rng((uint32_t)dseed.fetch_add(1));
                               std::this_thread::sleep_for(std::chrono::microseconds(rng() % (uint32_t)max_delay_us));
                           }});
    const int f = rd.open_file(env.sy.path);
    ExpertStoreConfig cfg = env.config(f, 4, 6);
    cfg.vram_protected_percent = 50;
    cfg.ram_protected_percent = 25;
    ExpertStore s(cfg, rd);
    std::vector<std::pair<int, int>> ranked;
    for (int e = 0; e < 6; ++e)
        for (int l = 0; l < kL; ++l) ranked.emplace_back(l, (l * 7 + e) % kE);
    s.load_profile(ranked, 30);
    std::mt19937_64 rng(0x5eedull);   // the same sequence in every run
    const auto t0 = Clock::now();
    for (int b = 0; b < batches; ++b) {
        const int layer = (int)(rng() % kL);
        std::vector<int32_t> ids;
        std::set<int32_t> used;
        while (ids.size() < 8) {
            const int32_t e = (rng() % 2) ? (int32_t)((layer * 7 + rng() % 12) % kE) : (int32_t)(rng() % kE);
            if (used.insert(e).second || rng() % 8 == 0) ids.push_back(e);   // occasional repeats
        }
        std::vector<uint8_t> cpu(ids.size());
        for (auto& c : cpu) c = (uint8_t)(rng() % 3 == 0);
        if (b % 3 == 0) {
            int32_t pf[4];
            for (auto& p : pf) p = (int32_t)(rng() % kE);
            s.prefetch((layer + 1) % kL, pf, 4);
        }
        std::string src;
        std::vector<int> sl;
        out.hashes.push_back(run_batch(env, s, layer, ids, cpu, "stress", &src, &sl));
        out.sources.push_back(src);
        out.slots.push_back(sl);
    }
    s.drain_reads();
    out.seconds = secs_since(t0);
    out.st = s.stats();
    check(exclusive(s), "exclusive after stress");
    return out;
}

void test_i7_stress(Env& env, std::string& js) {
    std::printf("[i7_stress] same sequence, different reader timing: identical VRAM decisions (I7), I4 hashes\n");
    const int before = g_fail;
    const int batches = 200;
    const Run a = stress(env, 6, 1500, 1, batches);
    const Run b = stress(env, 2, 200, 999, batches);
    int first_diff = -1;
    for (int i = 0; i < batches && first_diff < 0; ++i) {
        // VRAM decisions only: 'V' vs not, and the slot of every GPU-lane expert.
        std::string va = a.sources[(size_t)i], vb = b.sources[(size_t)i];
        for (auto* v : {&va, &vb})
            for (auto& c : *v) c = c == 'V' ? 'V' : (c >= 'a' ? 'c' : 'g');
        if (va != vb || a.slots[(size_t)i] != b.slots[(size_t)i]) first_diff = i;
    }
    check(first_diff < 0, "VRAM hits and slots identical across reader timings (first difference at batch " +
                              std::to_string(first_diff) + ")");
    check(a.st.vram_digest == b.st.vram_digest, "VRAM digest identical across reader timings");
    check(a.hashes == b.hashes, "I4: per-batch hashes in k order identical");
    check(a.st.vram_hits && a.st.ram_hits && a.st.nvme_misses && a.st.cpu_refs && a.st.demotions,
          "stress exercised every tier, both lanes and demotions");
    std::printf("  run A %.1f s, run B %.1f s; %s\n", a.seconds, b.seconds, stats_json(a.st).c_str());
    js += ",\"i7_stress\":{\"batches\":" + std::to_string(batches) + ",\"identical\":" +
          (first_diff < 0 && a.st.vram_digest == b.st.vram_digest ? "true" : "false") + ",\"run_a\":" +
          stats_json(a.st) + ",\"run_b\":" + stats_json(b.st) + ",\"seconds\":[" + std::to_string(a.seconds) + "," +
          std::to_string(b.seconds) + "]}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// Fill measurement (DESIGN-v2b 9 row S8a): every expert of a real GGUF read once through the
// store's arena (prefetch path, O_DIRECT, no VRAM copies), window by window.
//   test_moe_store --fill <shard-00001.gguf> [--ram-gib G] [--json out.json]
int fill(int argc, char** argv) {
    std::string shard, json_out;
    double ram_gib = 1.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--fill" && i + 1 < argc) shard = argv[++i];
        else if (a == "--ram-gib" && i + 1 < argc) ram_gib = std::atof(argv[++i]);
        else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
    }
    nt::GGUFLoader loader;
    if (shard.empty() || ram_gib <= 0 || !loader.load(shard)) {
        std::fprintf(stderr, "usage: --fill <shard1.gguf> [--ram-gib G] [--json f]\n");
        return 2;
    }
    Reader rd(ReaderConfig{reader_threads_from_env(6), false, {}});
    std::unordered_map<int, int> fid;
    ExpertStoreConfig cfg;
    const char* names[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    uint64_t expert_bytes = 0;
    for (int l = 0;; ++l) {
        std::vector<ExpertTensorPart> parts;
        for (const char* n : names) {
            const std::string name = "blk." + std::to_string(l) + "." + n + ".weight";
            const nt::GGUFTensorInfo* ti = loader.tensor_info(name);
            if (!ti) continue;
            const int sh = loader.tensor_shard(name);
            if (!fid.count(sh)) fid[sh] = rd.open_file(loader.shard_path(sh));
            const uint64_t ne = (uint64_t)ti->shape.back();
            if (!cfg.n_experts) cfg.n_experts = (int)ne;
            parts.push_back({fid[sh], loader.tensor_file_offset(name), ti->nbytes / ne, (size_t)(ti->nbytes / ne)});
            expert_bytes += ti->nbytes;
        }
        if (parts.empty()) break;
        cfg.layers.push_back(parts);
    }
    cfg.n_layers = (int)cfg.layers.size();
    if (!cfg.n_layers) { std::fprintf(stderr, "no expert tensors\n"); return 2; }
    size_t slot_host = 0;
    for (const auto& p : cfg.layers[0]) slot_host += dio_span_max(p.len, 4096);
    const size_t ram_total = std::max<size_t>(16, (size_t)(ram_gib * 1073741824.0 / (double)slot_host));
    cfg.vram_slots.assign((size_t)cfg.n_layers, 1);
    cfg.ram_slots.assign((size_t)cfg.n_layers, ram_total / (size_t)cfg.n_layers + 1);   // summed per class
    cfg.vram_protected_percent = 0;
    ExpertStore s(cfg, rd);
    const auto t0 = Clock::now();
    for (int l = 0; l < cfg.n_layers; ++l) {
        const size_t cap = s.ram_slots(l);
        for (int e0 = 0; e0 < cfg.n_experts;) {
            const int n = (int)std::min<size_t>(cap, (size_t)(cfg.n_experts - e0));
            const std::vector<int32_t> ids = range_ids(e0, n);
            s.prefetch(l, ids.data(), n);
            s.drain_reads();
            e0 += n;
        }
    }
    const double dt = secs_since(t0);
    const StoreStats st = s.stats();
    char line[512];
    std::snprintf(line, sizeof line,
                  "{\"mode\":\"fill\",\"file\":\"%s\",\"layers\":%d,\"experts\":%d,\"slot_classes\":%d,\"readers\":%d,"
                  "\"expert_bytes\":%" PRIu64 ",\"read_bytes\":%" PRIu64 ",\"read_errors\":%" PRIu64
                  ",\"prefetch_issued\":%" PRIu64 ",\"prefetch_dropped\":%" PRIu64 ",\"seconds\":%.3f,"
                  "\"expert_GBps\":%.3f,\"device_GBps\":%.3f}",
                  shard.c_str(), cfg.n_layers, cfg.n_experts, s.slot_classes(), rd.threads(), expert_bytes,
                  st.read_bytes, st.read_errors, st.prefetch_issued, st.prefetch_dropped, dt, expert_bytes / dt / 1e9,
                  st.read_bytes / dt / 1e9);
    std::printf("%s\n", line);
    if (!json_out.empty())
        if (FILE* fo = std::fopen(json_out.c_str(), "w")) { std::fprintf(fo, "%s\n", line); std::fclose(fo); }
    const bool ok = st.read_errors == 0 && st.prefetch_dropped == 0 &&
                    st.prefetch_issued == (uint64_t)cfg.n_layers * (uint64_t)cfg.n_experts;
    std::printf("%s: every expert read once\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--fill") {
            int nd = 0;
            if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) return 77;
            return fill(argc, argv);
        }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::puts("SKIP: no GPU visible");
        return 77;
    }
    cuda_ok(cudaSetDevice(0), "set device");
    syscall(SYS_ioprio_set, 1 /*IOPRIO_WHO_PROCESS*/, 0, 3 << 13 /*IDLE*/);
    std::string dir, log;
    if (const char* d = std::getenv("MOE_STORE_DIR")) dir = d;
    else if (const char* t = std::getenv("TMPDIR")) dir = t;
    else dir = "/var/tmp";
    if (const char* l = std::getenv("MOE_STORE_LOG")) log = l;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--dir") dir = argv[++i];
        else if (std::string(argv[i]) == "--log") log = argv[++i];
    }
    if (log.empty()) log = dir + "/moe_store_log.json";
    Env env;
    env.sy = make_layout(dir);
    if (!synth_create(env.sy)) {
        std::puts("FAIL: cannot create the synthetic file");
        return 1;
    }
    cuda_ok(cudaMallocHost((void**)&env.check_host, kMaxSlot), "pinned check buffer");
    cuda_ok(cudaStreamCreateWithFlags(&env.vs, cudaStreamNonBlocking), "verify stream");
    std::string js = "{\"test\":\"test_moe_store\",\"file\":\"" + env.sy.path + "\",\"file_bytes\":" +
                     std::to_string(env.sy.size) + ",\"offset_mod_4096\":[";
    for (int l = 0; l < kL; ++l)
        for (int p = 0; p < cdef(l).parts; ++p) js += (l || p ? "," : "") + std::to_string(env.sy.base[l][p] % 4096);
    js += "]";
    const auto t0 = Clock::now();
    try {
        test_mixed(env, js);
        test_exclusive_cpu(env, js);
        test_profile(env, js);
        test_i7_fence(env, js);
        test_i7_stress(env, js);
    } catch (const std::exception& e) {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    js += ",\"seconds\":" + std::to_string(secs_since(t0)) + ",\"failures\":[";
    for (size_t i = 0; i < g_failures.size(); ++i) {
        std::string f = g_failures[i];
        for (auto& c : f) if (c == '"' || c == '\\') c = '\'';
        js += (i ? ",\"" : "\"") + f + "\"";
    }
    js += std::string("],\"result\":\"") + (g_fail ? "FAIL" : "PASS") + "\"}\n";
    if (FILE* fo = std::fopen(log.c_str(), "w")) {
        std::fputs(js.c_str(), fo);
        std::fclose(fo);
        std::printf("log: %s\n", log.c_str());
    }
    cuda_ok(cudaFreeHost(env.check_host), "free");
    cuda_ok(cudaStreamDestroy(env.vs), "destroy");
    std::printf("%s: %d failure(s) in %.1f s\n", g_fail ? "FAIL" : "PASS", g_fail, secs_since(t0));
    return g_fail ? 1 : 0;
}

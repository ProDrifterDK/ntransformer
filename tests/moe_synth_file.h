#pragma once

// Test-only helpers shared by test_moe_store and test_moe_profile (moved from test_moe_store.cpp,
// S8a; also the synthetic-file helper Q3t reuses): the synthetic mixed-size expert file, byte
// verification of served experts against the file, one batch end to end, and stats as JSON.
// Include once per test, after the test's own includes.
//
// The synthetic file (~0.55 GB) has 6 layers x 64 experts in three slot classes: 3 x 368,672 B,
// 3 x 430,112 B, and 2 parts (1,105,952 + 552,992 B, a fused gate_up). Every tensor starts at a
// 32 B multiple that is not 4 KiB-aligned. Its bytes are a function of the file offset.

#include "io/direct_reader.h"
#include "moe/expert_store.h"

#include <cuda_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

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
                                std::vector<int>* slots = nullptr, bool stream = false) {
    s.begin_layer(layer, ids.data(), (int)ids.size(), cpu.empty() ? nullptr : cpu.data(), stream);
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

} // namespace

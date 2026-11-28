// qwen4exp O_DIRECT reader and expert streamer, I/O E2E on a synthetic file
// (DESIGN 5.4). Owner: T1.5. Since S8a it drives nt::io::Reader and nt::moe::ExpertStore
// (moved from q4x_reader / q4x_streamer); the store's new behaviour (slot classes, exclusive
// tiers, profile part, CPU lane, I7) is covered by tests/test_moe_store.cpp.
//
// Failure modes this test must catch:
//   - misaligned O_DIRECT request (EINVAL) for offsets misaligned by 32 B
//   - wrong in_off into the page-aligned superset
//   - eviction of a fenced slot (I1): a consumer still reading a VRAM slot
//     sees the next expert's bytes
//   - prefetch stealing a demand slot (I2)
//   - union batch larger than the slab
//   - reader exceptions lost instead of surfaced, or a failed expert left
//     behind in a tier as if it were valid
//   - priority inversion: PREFETCH served before DEMAND
//   - refs returned in I/O arrival order instead of the caller's k order (I4)
//   - stale or torn bytes under random read latency (stress)
//
// Checks (each phase prints PASS/FAIL; any FAIL exits 1):
//   reader_*   : dio_span math, EINVAL from the kernel on a raw misaligned
//                O_DIRECT pread, I5 rejection in submit(), priority order,
//                exceptions surfaced through ReadGroup and callbacks.
//   streamer_* : every expert that reaches VRAM is copied back and hashed
//                against the file bytes (all parts, VRAM hits included);
//                fenced-slot skip and wait (I1) with a consumer held on the
//                GPU stream; prefetch vs demand (I2); oversize unions; read
//                failure recovery; random-sequence stress with injected read
//                delays, run twice with different reader timing and compared
//                batch by batch (I4).
// Artifact: a JSON log of per-batch hashes and stats (--log or
// Q4X_STREAMER_LOG, default <dir>/q4x_streamer_log.json).
//
// The synthetic file (~3 GB, in --dir or Q4X_STREAMER_DIR, default $TMPDIR or /var/tmp)
// holds 6 layers x 96 experts x 3 parts of 1,740,800 B (the Q8_0 expert
// stride); every tensor starts at a 32 B multiple that is not 4 KiB-aligned,
// like GGUF tensors. Its bytes are a function of the file offset, so expected
// hashes come from the generator. It is created once (O_DIRECT writes) and
// reused when its size and sampled blocks match.
//
// Bench mode (decision data for the repack gate; no GPU calls):
//   test_q4x_streamer --bench <shard-00001.gguf> [--threads N] [--seconds S]
//                     [--aligned4m] [--json out.json]
// reads random real expert slices (aligned superset of 1,740,800 B at their
// real offsets) or, with --aligned4m, 4 MiB-aligned 4 MiB blocks inside the
// same expert tensors, O_DIRECT only.
//
// Exit 77 (SKIP) when no GPU is visible.

#include "model/loader.h"
#include "io/direct_reader.h"
#include "moe/expert_store.h"

#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__HIP_PLATFORM_AMD__)
#define q4x_test_launch_host_func hipLaunchHostFunc
#else
#define q4x_test_launch_host_func cudaLaunchHostFunc
#endif

using namespace nt::io;
using namespace nt::moe;
using Streamer = ExpertStore;
using StreamerConfig = ExpertStoreConfig;
using StreamerStats = StoreStats;
using Clock = std::chrono::steady_clock;

namespace {

// ------------------------------------------------------------------ helpers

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

double secs_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

constexpr uint64_t kSeed = 0x51a5eed0f00d1234ull;
inline uint64_t file_word(uint64_t word_index) { return splitmix64(word_index ^ kSeed); }

inline uint64_t hash_step(uint64_t h, uint64_t w) {
    h = (h ^ w) * 0x100000001b3ull;
    return h ^ (h >> 29);
}
constexpr uint64_t kHashInit = 0xcbf29ce484222325ull;

uint64_t hash_bytes(const uint8_t* p, size_t n) {   // n % 8 == 0
    uint64_t h = kHashInit;
    for (size_t i = 0; i < n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = hash_step(h, w);
    }
    return h;
}

uint64_t hash_file_range(uint64_t off, size_t n) {   // off, n % 8 == 0
    uint64_t h = kHashInit;
    const uint64_t w0 = off / 8;
    for (size_t i = 0; i < n / 8; ++i) h = hash_step(h, file_word(w0 + i));
    return h;
}

std::string hex64(uint64_t v) {
    char b[20];
    std::snprintf(b, sizeof b, "%016" PRIx64, v);
    return b;
}

// ----------------------------------------------------------- synthetic file

constexpr int kL = 6, kE = 96, kP = 3;
constexpr size_t kLen = 1740800;   // Q8_0 2560 x 640 expert slice

struct Synth {
    std::string path;
    uint64_t base[kL][kP] = {};
    uint64_t size = 0;
};

Synth make_layout(const std::string& dir) {
    Synth s;
    s.path = dir + "/q4x_streamer_synth_v1.bin";
    uint64_t off = 4096;
    for (int t = 0; t < kL * kP; ++t) {
        const uint64_t residue = 32ull * (1 + (uint64_t)(t * 37) % 127);   // 32..4064, never 0
        off = (off + 4095) / 4096 * 4096 + residue;
        s.base[t / kP][t % kP] = off;
        off += (uint64_t)kE * kLen;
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

// Validates a few sampled blocks of an existing file with O_DIRECT reads.
bool synth_valid(const Synth& s) {
    const int fd = ::open(s.path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) return false;
    bool ok = lseek(fd, 0, SEEK_END) == (off_t)s.size;
    const size_t n = 1 << 20;
    auto* buf = static_cast<uint8_t*>(aligned_buf(n));
    auto* want = static_cast<uint8_t*>(aligned_buf(n));
    std::mt19937_64 rng(7);
    for (int i = 0; ok && i < 16; ++i) {
        const uint64_t off = (i == 0 ? 0 : (i == 15 ? s.size - n : rng() % (s.size - n))) / 4096 * 4096;
        if (pread(fd, buf, n, (off_t)off) != (ssize_t)n) { ok = false; break; }
        fill_words(want, off, n);
        ok = std::memcmp(buf, want, n) == 0;
    }
    free(buf);
    free(want);
    ::close(fd);
    return ok;
}

bool synth_create(const Synth& s) {
    if (synth_valid(s)) {
        std::printf("synthetic file reused: %s (%.3f GB)\n", s.path.c_str(), s.size / 1e9);
        return true;
    }
    std::printf("creating synthetic file %s (%.3f GB)...\n", s.path.c_str(), s.size / 1e9);
    int fd = ::open(s.path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    const bool direct = fd >= 0;
    if (fd < 0) fd = ::open(s.path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { std::perror("open synthetic file"); return false; }
    const size_t chunk = 8u << 20;
    auto* buf = static_cast<uint8_t*>(aligned_buf(chunk));
    const auto t0 = Clock::now();
    for (uint64_t off = 0; off < s.size; off += chunk) {
        const size_t n = (size_t)std::min<uint64_t>(chunk, s.size - off);
        fill_words(buf, off, n);
        if (pwrite(fd, buf, n, (off_t)off) != (ssize_t)n) { std::perror("pwrite"); free(buf); ::close(fd); return false; }
    }
    fsync(fd);
    if (!direct) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    free(buf);
    std::printf("  written in %.1f s (%s)\n", secs_since(t0), direct ? "O_DIRECT" : "buffered");
    return synth_valid(s);
}

// ------------------------------------------------------------- JSON builder

struct Json {
    std::string s;
    void raw(const std::string& v) { s += v; }
    static std::string str(const std::string& v) {
        std::string o = "\"";
        for (char c : v) {
            if (c == '"' || c == '\\') { o += '\\'; o += c; }
            else if ((unsigned char)c < 0x20) o += ' ';
            else o += c;
        }
        return o + "\"";
    }
};

std::string stats_json(const StreamerStats& st) {
    char b[1024];
    std::snprintf(b, sizeof b,
                  "{\"batches\":%" PRIu64 ",\"vram_hits\":%" PRIu64 ",\"ram_hits\":%" PRIu64
                  ",\"nvme_misses\":%" PRIu64 ",\"h2d_copies\":%" PRIu64 ",\"h2d_bytes\":%" PRIu64
                  ",\"read_requests\":%" PRIu64 ",\"read_bytes\":%" PRIu64 ",\"read_errors\":%" PRIu64
                  ",\"prefetch_issued\":%" PRIu64 ",\"prefetch_skipped\":%" PRIu64 ",\"prefetch_dropped\":%" PRIu64
                  ",\"demand_waits_on_prefetch\":%" PRIu64 ",\"vram_fence_skips\":%" PRIu64
                  ",\"vram_fence_waits\":%" PRIu64 ",\"ram_busy_skips\":%" PRIu64 ",\"ram_waits\":%" PRIu64
                  ",\"vram_evictions\":%" PRIu64 ",\"ram_evictions\":%" PRIu64 "}",
                  st.batches, st.vram_hits, st.ram_hits, st.nvme_misses, st.h2d_copies, st.h2d_bytes,
                  st.read_requests, st.read_bytes, st.read_errors, st.prefetch_issued, st.prefetch_skipped,
                  st.prefetch_dropped, st.demand_waits_on_prefetch, st.vram_fence_skips, st.vram_fence_waits,
                  st.ram_busy_skips, st.ram_waits, st.vram_evictions, st.ram_evictions);
    return b;
}

// ---------------------------------------------------------------- fixtures

struct Env {
    Synth sy;
    int file = -1;            // file id in each Reader (always the first file opened)
    bool direct = false;
    size_t dio_align = 0;
    std::mutex exp_mu;
    std::unordered_map<uint64_t, uint64_t> exp_cache;   // file offset -> hash of kLen bytes
    uint8_t* check_host = nullptr;   // pinned D2H buffer, one VRAM slot
    cudaStream_t vs = nullptr;       // verification / consumer stream

    uint64_t expected(int l, int e, int p) {
        const uint64_t off = sy.base[l][p] + (uint64_t)e * kLen;
        std::lock_guard<std::mutex> lk(exp_mu);
        auto it = exp_cache.find(off);
        if (it != exp_cache.end()) return it->second;
        const uint64_t h = hash_file_range(off, kLen);
        exp_cache.emplace(off, h);
        return h;
    }

    StreamerConfig config(int fid, size_t vram, size_t ram) const {
        StreamerConfig c;
        c.n_layers = kL;
        c.n_experts = kE;
        c.vram_slots.assign(kL, 0);   // every layer is one slot class: the counts are summed
        c.ram_slots.assign(kL, 0);
        c.vram_slots[0] = vram;
        c.ram_slots[0] = ram;
        c.layers.resize(kL);
        for (int l = 0; l < kL; ++l)
            for (int p = 0; p < kP; ++p) c.layers[(size_t)l].push_back({fid, sy.base[l][p], kLen, kLen});
        c.ram_arena_bytes = 64ull << 20;   // several arenas even in small tests
        return c;
    }
};

// Copies the VRAM slot of ref k back and hashes every part against the file.
// Returns the combined hash (order: parts), or 0 on mismatch.
uint64_t verify_ref(Env& env, Streamer& s, int k, int layer, int expert, const char* phase) {
    const ExpertRef& r = s.ref(k);
    if (r.ready) cuda_ok(cudaStreamWaitEvent(env.vs, r.ready, 0), "wait ready");
    for (int p = 0; p < kP; ++p)
        cuda_ok(cudaMemcpyAsync(env.check_host + s.part_offset(layer, p), r.dev + s.part_offset(layer, p), kLen,
                                cudaMemcpyDeviceToHost, env.vs), "D2H verify");
    cuda_ok(cudaStreamSynchronize(env.vs), "sync verify");
    uint64_t h = kHashInit;
    bool ok = r.key == s.key(layer, expert);
    for (int p = 0; p < kP; ++p) {
        const uint64_t got = hash_bytes(env.check_host + s.part_offset(layer, p), kLen);
        const uint64_t want = env.expected(layer, expert, p);
        if (got != want) ok = false;
        h = hash_step(h, got);
    }
    if (!ok) {
        check(false, std::string(phase) + ": VRAM bytes of layer " + std::to_string(layer) + " expert " +
                         std::to_string(expert) + " (k=" + std::to_string(k) + ", source " +
                         std::to_string((int)r.source) + ") differ from the file");
        return 0;
    }
    return h;
}

// Runs one demand batch end to end, verifying every expert; returns hashes in k order.
std::vector<uint64_t> run_batch(Env& env, Streamer& s, int layer, const std::vector<int32_t>& ids, const char* phase,
                                std::string* sources = nullptr, double* begin_secs = nullptr) {
    const auto tb = Clock::now();
    s.begin_layer(layer, ids.data(), (int)ids.size());
    if (begin_secs) *begin_secs = secs_since(tb);
    std::vector<uint64_t> h(ids.size(), 0);
    std::vector<bool> done(ids.size(), false);
    for (size_t k = 0; k < ids.size(); ++k)
        if (s.ref((int)k).uploaded) { h[k] = verify_ref(env, s, (int)k, layer, ids[k], phase); done[k] = true; }
    int k;
    while ((k = s.next_ready()) >= 0) {
        h[(size_t)k] = verify_ref(env, s, k, layer, ids[(size_t)k], phase);
        done[(size_t)k] = true;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        if (!done[i]) {   // repeated ids become ready with their first occurrence
            check(s.ref((int)i).uploaded, std::string(phase) + ": ref not uploaded after wait");
            h[i] = verify_ref(env, s, (int)i, layer, ids[i], phase);
        }
        if (sources) *sources += "VRN"[(int)s.ref((int)i).source];
    }
    s.end_layer(env.vs);
    return h;
}

// ------------------------------------------------------------ reader checks

void test_reader(Env& env) {
    std::printf("[reader] dio_span / EINVAL / I5 / priority / errors\n");
    const int before = g_fail;
    {
        const DioSpan a = dio_span(4096 * 3 + 32, kLen, 4096);
        check(a.offset == 4096 * 3 && a.in_off == 32 && a.len == kLen + 4096, "dio_span misaligned by 32");
        const DioSpan b = dio_span(4096 * 5, kLen, 4096);
        check(b.offset == 4096 * 5 && b.in_off == 0 && b.len == kLen, "dio_span aligned");
        const DioSpan c = dio_span(511, 2, 512);
        check(c.offset == 0 && c.in_off == 511 && c.len == 1024, "dio_span straddling a sector");
        check(dio_span_max(kLen, 4096) >= a.len, "dio_span_max covers the misaligned span");
    }
    // The kernel itself rejects a misaligned O_DIRECT read: proves the failure
    // mode is real on this filesystem (skipped when the fs has no O_DIRECT).
    if (env.direct) {
        const int fd = ::open(env.sy.path.c_str(), O_RDONLY | O_DIRECT);
        auto* buf = static_cast<uint8_t*>(aligned_buf(kLen + 8192));
        errno = 0;
        const ssize_t r = pread(fd, buf, kLen, (off_t)env.sy.base[0][0]);   // offset % 4096 == 32
        check(r < 0 && errno == EINVAL, "raw O_DIRECT pread at a 32 B-misaligned offset must fail with EINVAL");
        free(buf);
        ::close(fd);
    }
    Reader rd(ReaderConfig{2, false, {}});
    const int f = rd.open_file(env.sy.path);
    check(rd.is_direct(f) == env.direct, "reader direct mode matches the probe");
    auto* buf = static_cast<uint8_t*>(aligned_buf(4 * kLen));
    // I5: submit() rejects misaligned offset, length and address synchronously.
    auto rejects = [&](uint64_t off, size_t len, void* dst) {
        try {
            ReadGroup g;
            rd.submit(ReadRequest{f, off, len, dst, ReadPriority::Demand, 0, {}}, &g);
            g.wait();
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    check(rejects(env.sy.base[0][0], kLen, buf), "I5: misaligned offset rejected");
    check(rejects(4096, kLen + 32, buf), "I5: misaligned length rejected");
    check(rejects(4096, 4096, buf + 32), "I5: misaligned buffer rejected");
    check(rejects(env.sy.size, 4096, buf), "read past EOF rejected");
    // In-place read of a misaligned slice through its aligned superset.
    {
        const DioSpan sp = dio_span(env.sy.base[2][1] + 17 * kLen, kLen, 4096);
        ReadGroup g;
        rd.submit(ReadRequest{f, sp.offset, sp.len, buf, ReadPriority::Demand, 0, {}}, &g);
        g.wait();
        check(hash_bytes(buf + sp.in_off, kLen) == env.expected(2, 17, 1), "superset read + in_off gives the slice");
        check(hash_bytes(buf, kLen) != env.expected(2, 17, 1), "in_off = 0 would give wrong bytes");
    }
    // Errors from the hook and from the callback surface through the group.
    {
        std::atomic<bool> arm{true};
        Reader bad(ReaderConfig{1, false, [&](const ReadRequest& q) {
                                    if (arm && q.tag == 99) throw std::runtime_error("injected reader failure");
                                }});
        const int bf = bad.open_file(env.sy.path);
        ReadGroup g;
        std::atomic<int> cb_err{0};
        auto cb = [&](const ReadRequest&, std::exception_ptr e) { if (e) ++cb_err; };
        bad.submit(ReadRequest{bf, 0, 4096, buf, ReadPriority::Demand, 99, cb}, &g);
        bad.submit(ReadRequest{bf, 4096, 4096, buf + 4096, ReadPriority::Demand, 1, cb}, &g);
        bool threw = false;
        try { g.wait(); } catch (const std::runtime_error& e) { threw = std::strstr(e.what(), "injected") != nullptr; }
        check(threw, "reader exception surfaces from ReadGroup::wait");
        check(cb_err == 1, "callback sees the error of the failed request only");
        check(bad.stats().errors == 1, "reader counts the error");
        ReadGroup g2;
        bad.submit(ReadRequest{bf, 8192, 4096, buf, ReadPriority::Demand, 1,
                               [](const ReadRequest&, std::exception_ptr) { throw std::runtime_error("cb throws"); }},
                   &g2);
        threw = false;
        try { g2.wait(); } catch (const std::runtime_error& e) { threw = std::strstr(e.what(), "cb throws") != nullptr; }
        check(threw, "callback exception surfaces from ReadGroup::wait");
        ReadGroup g3;
        bad.submit(ReadRequest{bf, 0, 4096, buf, ReadPriority::Demand, 2, {}}, &g3);
        g3.wait();
        check(hash_bytes(buf, 4096) == hash_file_range(0, 4096), "reader thread survives failures");
    }
    // Priority: DEMAND > PLE > PREFETCH among queued requests.
    {
        std::mutex m;
        std::condition_variable cv;
        bool release = false;
        std::vector<uint64_t> order;
        Reader one(ReaderConfig{1, false, [&](const ReadRequest& q) {
                                    if (q.tag == 0) {
                                        std::unique_lock<std::mutex> lk(m);
                                        cv.wait(lk, [&] { return release; });
                                    }
                                }});
        const int of = one.open_file(env.sy.path);
        ReadGroup g;
        auto rec = [&](const ReadRequest& q, std::exception_ptr) { std::lock_guard<std::mutex> lk(m); order.push_back(q.tag); };
        one.submit(ReadRequest{of, 0, 4096, buf, ReadPriority::Prefetch, 0, rec}, &g);   // blocks the only thread
        while (one.queued() != 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        one.submit(ReadRequest{of, 4096, 4096, buf + 4096, ReadPriority::Prefetch, 31, rec}, &g);
        one.submit(ReadRequest{of, 8192, 4096, buf + 8192, ReadPriority::Ple, 21, rec}, &g);
        one.submit(ReadRequest{of, 12288, 4096, buf + 12288, ReadPriority::Demand, 11, rec}, &g);
        one.submit(ReadRequest{of, 16384, 4096, buf + 16384, ReadPriority::Prefetch, 32, rec}, &g);
        one.submit(ReadRequest{of, 20480, 4096, buf + 20480, ReadPriority::Demand, 12, rec}, &g);
        { std::lock_guard<std::mutex> lk(m); release = true; }
        cv.notify_all();
        g.wait();
        const std::vector<uint64_t> want{0, 11, 12, 21, 31, 32};
        check(order == want, "priority order DEMAND > PLE > PREFETCH (FIFO within a class)");
    }
    // PREFETCH cap (y7, Reader::set_prefetch_cap). Failure modes: more than cap PREFETCH requests run at once;
    // a DEMAND request waits behind capped PREFETCH work while a reader is idle; a capped request is never picked
    // up again (lost wakeup: hang); cap 0 no longer runs PREFETCH requests side by side; the destructor returns
    // with capped requests still queued (their callbacks never run).
    {
        std::mutex m;
        std::condition_variable cv;
        int running = 0, peak = 0;
        bool gate = false;   // false: PREFETCH requests with tag 7 block in the hook
        auto hook = [&](const ReadRequest& q) {
            if (q.prio != ReadPriority::Prefetch) return;
            std::unique_lock<std::mutex> lk(m);
            peak = std::max(peak, ++running);
            if (q.tag == 7) cv.wait_for(lk, std::chrono::seconds(10), [&] { return gate; });
            else cv.wait_for(lk, std::chrono::milliseconds(3), [] { return false; });
            --running;
        };
        auto until = [&](const std::function<bool()>& pred) {
            const auto t0 = std::chrono::steady_clock::now();
            while (!pred()) {
                if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return true;
        };
        std::atomic<int> done{0};
        auto cb = [&](const ReadRequest&, std::exception_ptr) { ++done; };
        {
            Reader capped(ReaderConfig{4, false, hook});
            capped.set_prefetch_cap(1);
            const int cf = capped.open_file(env.sy.path);
            for (int i = 0; i < 6; ++i)
                capped.submit(ReadRequest{cf, (uint64_t)i * 4096, 4096, buf + i * 4096, ReadPriority::Prefetch, 1, cb},
                              nullptr);
            check(until([&] { return done == 6; }), "capped PREFETCH requests all complete (no lost wakeup)");
            { std::lock_guard<std::mutex> lk(m); check(peak == 1, "cap 1: one PREFETCH request in flight at a time"); }
            // One PREFETCH blocked in the hook, one more queued behind the cap: a DEMAND still starts at once.
            done = 0;
            capped.submit(ReadRequest{cf, 0, 4096, buf, ReadPriority::Prefetch, 7, cb}, nullptr);
            check(until([&] { std::lock_guard<std::mutex> lk(m); return running == 1; }), "blocking PREFETCH started");
            capped.submit(ReadRequest{cf, 4096, 4096, buf + 4096, ReadPriority::Prefetch, 1, cb}, nullptr);
            ReadGroup g;
            capped.submit(ReadRequest{cf, 8192, 4096, buf + 8192, ReadPriority::Demand, 2, {}}, &g);
            check(until([&] { return g.done(); }), "DEMAND is not held behind the PREFETCH cap");
            check(capped.queued() == 1, "the second PREFETCH waits for the cap");
            { std::lock_guard<std::mutex> lk(m); gate = true; }
            cv.notify_all();
            // the destructor drains the capped queue: both PREFETCH callbacks have run when it returns
        }
        check(done == 2, "destructor drains capped PREFETCH requests");
        // cap 0 (default): PREFETCH requests run side by side
        {
            std::lock_guard<std::mutex> lk(m);
            peak = 0;
            gate = false;
        }
        done = 0;
        {
            Reader open(ReaderConfig{4, false, hook});
            const int of = open.open_file(env.sy.path);
            for (int i = 0; i < 3; ++i)
                open.submit(ReadRequest{of, (uint64_t)i * 4096, 4096, buf + i * 4096, ReadPriority::Prefetch, 7, cb},
                            nullptr);
            check(until([&] { std::lock_guard<std::mutex> lk(m); return running == 3; }),
                  "cap 0: three PREFETCH requests in flight together");
            { std::lock_guard<std::mutex> lk(m); gate = true; }
            cv.notify_all();
        }
        check(done == 3, "cap 0: every PREFETCH completes");
    }
    free(buf);
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// ---------------------------------------------------------- streamer checks

void test_basic(Env& env, Json& js) {
    std::printf("[streamer_basic] hits/misses per tier, duplicates, in_off on every residue\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    // Plain LRU in VRAM so the flush below evicts deterministically; RAM holds
    // every expert this phase touches (49 < 64).
    StreamerConfig cfg = env.config(f, 24, 64);
    cfg.vram_protected_percent = 0;
    Streamer s(cfg, rd);
    check(s.parts(0) == 3 && s.part_len(0, 0) == kLen && s.vram_slot_bytes(0) == 3 * kLen, "slot layout");
    check(s.ram_slot_bytes(0) % 4096 == 0 && s.ram_slot_bytes(0) >= 3 * (kLen + 4096), "RAM slot sizing (I5)");
    std::string src;
    // Every layer touches all 3 tensors: 18 distinct residues.
    for (int l = 0; l < kL; ++l) run_batch(env, s, l, {0, (int32_t)(kE - 1), (int32_t)(l * 7 % kE)}, "basic", &src);
    // VRAM hits, then a repeated id inside one batch.
    run_batch(env, s, 0, {0, (int32_t)(kE - 1), 5, 5, 0}, "basic-dup", &src);
    const StreamerStats st = s.stats();
    check(st.vram_hits >= 2, "repeat of resident experts hits VRAM");
    // Flush VRAM (24 slots) with 30 new experts of layer 5, then layer 0 expert 0
    // must come back from the RAM tier.
    for (int b = 0; b < 3; ++b) {
        std::vector<int32_t> ids;
        for (int i = 0; i < 10; ++i) ids.push_back(10 + b * 10 + i);
        run_batch(env, s, 5, ids, "basic-flush", &src);
    }
    const uint64_t ram_hits0 = s.stats().ram_hits;
    check(!s.in_vram(0, 0) && s.in_ram(0, 0), "flushed expert left VRAM but stayed in RAM");
    run_batch(env, s, 0, {0}, "basic-ramhit", &src);
    check(s.stats().ram_hits == ram_hits0 + 1, "RAM tier hit after VRAM eviction");
    js.raw(",\"basic\":{\"sources\":" + Json::str(src) + ",\"stats\":" + stats_json(s.stats()) + "}");
    std::printf("  sources %s\n  %s\n", src.c_str(), g_fail == before ? "PASS" : "FAIL");
}

struct Hold {
    int ms;
    static void fn(void* p) { std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<Hold*>(p)->ms)); }
};

// A consumer stream is held by a host function, then copies the slots of
// batch A back. The fence recorded after that copy must keep A's slots alive.
void test_fence(Env& env, Json& js) {
    std::printf("[streamer_fence] I1: skip fenced victims; wait when every victim is fenced\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    cudaStream_t consumer;
    cuda_ok(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking), "stream");
    uint8_t* cap = nullptr;
    cuda_ok(cudaMallocHost((void**)&cap, 10 * 3 * kLen), "pinned capture");
    Hold hold{2000};

    // Re-opens a resident batch (all VRAM hits), holds the consumer stream,
    // then copies every slot back on it; the fence lands after the held copies.
    auto held_batch = [&](Streamer& s, int layer, const std::vector<int32_t>& ids) {
        s.begin_layer(layer, ids.data(), (int)ids.size());
        cuda_ok(q4x_test_launch_host_func(consumer, &Hold::fn, &hold), "host func");
        for (size_t k = 0; k < ids.size(); ++k) {
            const ExpertRef& r = s.ref((int)k);
            if (r.ready) cuda_ok(cudaStreamWaitEvent(consumer, r.ready, 0), "wait");
            cuda_ok(cudaMemcpyAsync(cap + k * 3 * kLen, r.dev, 3 * kLen, cudaMemcpyDeviceToHost, consumer), "D2H cap");
        }
        s.end_layer(consumer);   // fence = after the held copies
    };
    auto check_capture = [&](int layer, const std::vector<int32_t>& ids, const char* what) {
        cuda_ok(cudaStreamSynchronize(consumer), "sync consumer");
        bool ok = true;
        for (size_t k = 0; k < ids.size(); ++k)
            for (int p = 0; p < kP; ++p)
                ok = ok && hash_bytes(cap + k * 3 * kLen + (size_t)p * kLen, kLen) == env.expected(layer, ids[k], p);
        check(ok, what);
    };

    // Case 1: the LRU victims are fenced, other slots are free of fences: the
    // streamer must pass over the fenced ones without waiting. Plain LRU (no
    // protected segment). A and B are loaded first; A is then held, and B is
    // touched afterwards so that A sits at the LRU end. B's touch records its
    // fence on a stream that is not queued behind the held one: runtimes may
    // map streams onto shared hardware queues (this harness sets
    // GPU_MAX_HW_QUEUES=2), so such a stream is probed for first.
    {
        StreamerConfig cfg = env.config(f, 20, 24);
        cfg.vram_protected_percent = 0;
        cfg.vram_victims = VictimPolicy::SkipFenced;   // the T1.5 policy (Ordered waits instead)
        Streamer s(cfg, rd);
        std::vector<int32_t> a, b, c;
        for (int i = 0; i < 10; ++i) { a.push_back(i); b.push_back(10 + i); c.push_back(20 + i); }
        run_batch(env, s, 1, a, "fence-A");
        run_batch(env, s, 1, b, "fence-B");
        held_batch(s, 1, a);   // A: fenced while the consumer is held
        cudaEvent_t probe;
        cuda_ok(cudaEventCreateWithFlags(&probe, cudaEventDisableTiming), "event");
        std::vector<cudaStream_t> made;
        cudaStream_t other = nullptr;
        for (int i = 0; i < 4 && !other; ++i) {
            cudaStream_t t;
            cuda_ok(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking), "stream");
            made.push_back(t);
            cuda_ok(cudaEventRecord(probe, t), "probe record");
            const auto tp = Clock::now();
            while (cudaEventQuery(probe) == cudaErrorNotReady && secs_since(tp) < 0.15)
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            if (cudaEventQuery(probe) == cudaSuccess) other = t;
        }
        if (!other) {
            std::printf("  note: every probed stream is serialized behind the held stream; skip path not checkable\n");
            js.raw(",\"fence_skip\":{\"applicable\":false}");
        } else {
            s.begin_layer(1, b.data(), (int)b.size());   // all VRAM hits: no copies
            bool resident = true;
            for (size_t k = 0; k < b.size(); ++k) resident = resident && s.ref((int)k).uploaded && !s.ref((int)k).ready;
            check(resident, "touch of B is all resident hits");
            s.end_layer(other);
            cuda_ok(cudaStreamSynchronize(other), "sync other");
            double dt = 0;
            run_batch(env, s, 1, c, "fence-C", nullptr, &dt);   // C must evict B's slots
            check(dt < 0.3, "fenced victims skipped without waiting (begin_layer took " + std::to_string(dt) + " s)");
            check(s.stats().vram_fence_skips > 0, "fence skips counted");
            check(s.in_vram(1, 0) && !s.in_vram(1, 10), "A (fenced, LRU end) kept, B evicted");
            js.raw(",\"fence_skip\":{\"applicable\":true,\"probed_streams\":" + std::to_string(made.size()) +
                   ",\"begin_seconds\":" + std::to_string(dt) + ",\"stats\":" + stats_json(s.stats()) + "}");
        }
        check_capture(1, a, "I1: held consumer read A's bytes (no overwrite while fenced)");
        for (auto t : made) cuda_ok(cudaStreamDestroy(t), "destroy stream");
        cuda_ok(cudaEventDestroy(probe), "destroy event");
    }
    // Case 2: every candidate is fenced: begin_layer waits on the oldest fence.
    {
        StreamerConfig cfg = env.config(f, 10, 24);
        cfg.vram_protected_percent = 0;
        Streamer s(cfg, rd);
        std::vector<int32_t> a, b;
        for (int i = 0; i < 10; ++i) { a.push_back(40 + i); b.push_back(50 + i); }
        run_batch(env, s, 2, a, "fence-A2");
        held_batch(s, 2, a);
        double dt = 0;
        run_batch(env, s, 2, b, "fence-wait", nullptr, &dt);
        check(dt > 0.3, "all-fenced batch waited for the fence (begin_layer took " + std::to_string(dt) + " s)");
        check(s.stats().vram_fence_waits > 0, "fence waits counted");
        check_capture(2, a, "I1: held consumer read A's bytes when every slot was fenced");
        js.raw(",\"fence_wait\":{\"seconds\":" + std::to_string(dt) + ",\"stats\":" + stats_json(s.stats()) + "}");
    }
    cuda_ok(cudaFreeHost(cap), "free capture");
    cuda_ok(cudaStreamDestroy(consumer), "destroy consumer");
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

void test_prefetch(Env& env, Json& js) {
    std::printf("[streamer_prefetch] I2: prefetch never steals demand slots; demand joins in-flight prefetch\n");
    const int before = g_fail;
    std::atomic<int> demand_ms{0}, prefetch_ms{0};
    Reader rd(ReaderConfig{2, false, [&](const ReadRequest& q) {
                               const int ms = q.prio == ReadPriority::Demand ? demand_ms.load() : prefetch_ms.load();
                               if (ms) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
                           }});
    const int f = rd.open_file(env.sy.path);
    Streamer s(env.config(f, 16, 12), rd);
    // 10 demand misses claim 10 of 12 RAM slots and read slowly.
    demand_ms = 15;
    std::vector<int32_t> ids;
    for (int i = 0; i < 10; ++i) ids.push_back(i * 3);
    s.begin_layer(3, ids.data(), (int)ids.size());
    std::vector<int32_t> pf;
    for (int i = 0; i < 40; ++i) pf.push_back(60 + i % 36);
    s.prefetch(3, pf.data(), (int)pf.size());
    StreamerStats st = s.stats();
    check(st.prefetch_issued <= 2, "prefetch used at most the 2 unclaimed RAM slots (issued " +
                                       std::to_string(st.prefetch_issued) + ")");
    check(st.prefetch_dropped + st.prefetch_issued + st.prefetch_skipped == 40, "every prefetch accounted");
    s.wait_all();
    for (size_t i = 0; i < ids.size(); ++i) verify_ref(env, s, (int)i, 3, ids[i], "prefetch-demand");
    s.end_layer(env.vs);
    // A second prefetch storm while nothing is claimed may evict ready slots.
    demand_ms = 0;
    s.prefetch(3, pf.data(), (int)pf.size());
    s.drain_reads();
    // Demand joins a slow in-flight prefetch of the same expert (RAM hit while READING).
    prefetch_ms = 60;
    const int32_t px = 90;
    s.prefetch(4, &px, 1);
    run_batch(env, s, 4, {px, 1, 2}, "prefetch-join");
    prefetch_ms = 0;
    st = s.stats();
    check(st.demand_waits_on_prefetch >= 1, "demand waited on the in-flight prefetch read");
    js.raw(",\"prefetch\":{\"stats\":" + stats_json(st) + "}");
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

void test_union_and_errors(Env& env, Json& js) {
    std::printf("[streamer_union_errors] oversize unions rejected; read failures surface and are dropped\n");
    const int before = g_fail;
    std::atomic<uint64_t> fail_off{UINT64_MAX};
    Reader rd(ReaderConfig{3, false, [&](const ReadRequest& q) {
                               if (q.offset == fail_off.load()) throw std::runtime_error("injected expert read failure");
                           }});
    const int f = rd.open_file(env.sy.path);
    {
        Streamer s(env.config(f, 12, 8), rd);
        std::vector<int32_t> big;
        for (int i = 0; i < 13; ++i) big.push_back(i);
        bool threw = false;
        try { s.begin_layer(0, big.data(), (int)big.size()); } catch (const std::length_error&) { threw = true; }
        check(threw, "13 distinct experts > 12 VRAM slots: length_error");
        big.resize(10);
        threw = false;
        try { s.begin_layer(0, big.data(), (int)big.size()); } catch (const std::length_error&) { threw = true; }
        check(threw, "10 VRAM misses > 8 RAM slots: length_error");
        check(s.stats().batches == 0 && !s.in_vram(0, 0), "rejected unions left no state");
        // Repeats count once: 8 distinct ids in 12 entries fit.
        run_batch(env, s, 0, {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3}, "union-dups");
        // A key out of range is rejected (I3).
        threw = false;
        const int32_t bad = kE;
        try { s.begin_layer(0, &bad, 1); } catch (const std::logic_error&) { threw = true; }
        check(threw, "I3: expert id out of range rejected");
    }
    {
        ExpertStoreConfig ec = env.config(f, 12, 12);
        ec.merge_max = 0;   // one failed request = one failed expert here (merged failures: test_moe_store [merge])
        Streamer s(ec, rd);
        fail_off = dio_span(env.sy.base[5][1] + 33 * kLen, kLen, 4096).offset;   // layer 5 expert 33, part up
        std::vector<int32_t> ids{31, 32, 33, 34};
        bool threw = false;
        try {
            s.begin_layer(5, ids.data(), (int)ids.size());
            s.wait_all();
            s.end_layer(env.vs);
        } catch (const std::runtime_error& e) {
            threw = std::strstr(e.what(), "injected") != nullptr;
        }
        check(threw, "read failure surfaces from wait_all");
        check(!s.in_vram(5, 33) && !s.in_ram(5, 33), "failed expert dropped from both tiers");
        check(s.stats().read_errors == 1, "read error counted");
        fail_off = UINT64_MAX;
        s.drain_reads();
        run_batch(env, s, 5, ids, "error-retry");   // same experts, now readable
        js.raw(",\"errors\":{\"stats\":" + stats_json(s.stats()) + "}");
    }
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

struct StressRun {
    std::vector<std::string> batch_json;
    std::vector<std::vector<uint64_t>> hashes;
    StreamerStats stats;
    ReaderStats rstats;
    double seconds = 0;
};

StressRun stress(Env& env, int threads, int max_delay_us, uint64_t delay_seed, int batches) {
    StressRun out;
    std::atomic<uint64_t> dseed{delay_seed};
    Reader rd(ReaderConfig{threads, false, [&, max_delay_us](const ReadRequest&) {
                               if (!max_delay_us) return;
                               thread_local std::mt19937 rng((uint32_t)dseed.fetch_add(1));
                               std::this_thread::sleep_for(std::chrono::microseconds(rng() % (uint32_t)max_delay_us));
                           }});
    const int f = rd.open_file(env.sy.path);
    Streamer s(env.config(f, 48, 64), rd);
    std::mt19937_64 rng(0xabcdefull);   // same sequence in every run
    const auto t0 = Clock::now();
    for (int b = 0; b < batches; ++b) {
        const int layer = (int)(rng() % kL);
        const int n = (b % 9 == 8) ? 24 : 10;   // occasional prefill-like union
        std::vector<int32_t> ids;
        std::set<int32_t> used;
        while ((int)ids.size() < n) {
            // Half from a per-layer hot set of 16, half uniform: hits in both tiers.
            const int32_t e = (rng() % 2) ? (int32_t)((layer * 11 + rng() % 16) % kE) : (int32_t)(rng() % kE);
            if (used.insert(e).second) ids.push_back(e);
        }
        if (b % 3 == 0) {
            std::vector<int32_t> pf;
            for (int i = 0; i < 6; ++i) pf.push_back((int32_t)(rng() % kE));
            s.prefetch((layer + 1) % kL, pf.data(), (int)pf.size());
        }
        std::string src;
        auto h = run_batch(env, s, layer, ids, "stress", &src);
        std::string j = "{\"layer\":" + std::to_string(layer) + ",\"ids\":[";
        for (size_t i = 0; i < ids.size(); ++i) j += (i ? "," : "") + std::to_string(ids[i]);
        j += "],\"sources\":" + Json::str(src) + ",\"hashes\":[";
        for (size_t i = 0; i < h.size(); ++i) j += (i ? ",\"" : "\"") + hex64(h[i]) + "\"";
        j += "]}";
        out.batch_json.push_back(j);
        out.hashes.push_back(std::move(h));
    }
    s.drain_reads();
    out.seconds = secs_since(t0);
    out.stats = s.stats();
    out.rstats = rd.stats();
    return out;
}

void test_stress(Env& env, Json& js) {
    std::printf("[streamer_stress] random layer/expert sequences, injected read delays, every expert verified\n");
    const int before = g_fail;
    const int batches = 240;
    StressRun a = stress(env, 6, 2000, 1, batches);
    std::printf("  run A: %.1f s, vram %" PRIu64 " ram %" PRIu64 " nvme %" PRIu64 ", read %.2f GB\n", a.seconds,
                a.stats.vram_hits, a.stats.ram_hits, a.stats.nvme_misses, a.rstats.bytes / 1e9);
    StressRun b = stress(env, 2, 300, 1000, batches);
    std::printf("  run B: %.1f s, vram %" PRIu64 " ram %" PRIu64 " nvme %" PRIu64 ", read %.2f GB\n", b.seconds,
                b.stats.vram_hits, b.stats.ram_hits, b.stats.nvme_misses, b.rstats.bytes / 1e9);
    check(a.hashes == b.hashes, "I4: per-batch hashes in k order identical across reader timings");
    check(a.stats.vram_hits > 0 && a.stats.ram_hits > 0 && a.stats.nvme_misses > 0, "stress exercised all tiers");
    check(a.stats.read_errors == 0 && b.stats.read_errors == 0, "no read errors in stress");
    js.raw(",\"stress\":{\"batches\":" + std::to_string(batches) + ",\"repeat_identical\":" +
           (a.hashes == b.hashes ? "true" : "false") + ",\"run_a\":{\"threads\":6,\"max_delay_us\":2000,\"seconds\":" +
           std::to_string(a.seconds) + ",\"read_bytes\":" + std::to_string(a.rstats.bytes) +
           ",\"stats\":" + stats_json(a.stats) + "},\"run_b\":{\"threads\":2,\"max_delay_us\":300,\"seconds\":" +
           std::to_string(b.seconds) + ",\"read_bytes\":" + std::to_string(b.rstats.bytes) +
           ",\"stats\":" + stats_json(b.stats) + "},\"batch_log\":[");
    for (size_t i = 0; i < a.batch_json.size(); ++i) js.raw((i ? "," : "") + a.batch_json[i]);
    js.raw("]}");
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// ------------------------------------------------------------------- bench

int bench(int argc, char** argv) {
    std::string shard, json_out;
    int threads = 6;
    double seconds = 10;
    bool aligned4m = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench" && i + 1 < argc) shard = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else if (a == "--aligned4m") aligned4m = true;
        else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
    }
    if (shard.empty() || threads < 1 || seconds <= 0 || seconds > 55) {
        std::fprintf(stderr, "usage: --bench <shard1.gguf> [--threads N] [--seconds S<=55] [--aligned4m] [--json f]\n");
        return 2;
    }
    nt::GGUFLoader loader;
    if (!loader.load(shard)) { std::fprintf(stderr, "cannot load %s\n", shard.c_str()); return 2; }
    Reader rd(ReaderConfig{threads, false, {}});
    std::map<int, int> fid;   // shard -> reader file id
    struct T { int file; uint64_t off; uint64_t stride; uint64_t bytes; };
    std::vector<T> tensors;
    const char* names[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
    for (int l = 0;; ++l) {
        bool any = false;
        for (const char* n : names) {
            const std::string name = "blk." + std::to_string(l) + "." + n + ".weight";
            const nt::GGUFTensorInfo* ti = loader.tensor_info(name);
            if (!ti) continue;
            any = true;
            const int sh = loader.tensor_shard(name);
            if (!fid.count(sh)) fid[sh] = rd.open_file(loader.shard_path(sh));
            const uint64_t ne = (uint64_t)ti->shape.back();
            tensors.push_back({fid[sh], loader.tensor_file_offset(name), ti->nbytes / ne, ti->nbytes});
        }
        if (!any) break;
    }
    if (tensors.empty()) { std::fprintf(stderr, "no expert tensors\n"); return 2; }
    for (auto& [sh, f] : fid)
        if (!rd.is_direct(f)) { std::fprintf(stderr, "shard %d not opened with O_DIRECT\n", sh); return 2; }
    const uint64_t stride = tensors[0].stride;
    const size_t block = aligned4m ? (4u << 20) : dio_span_max(stride, 4096);
    const int qd = 2 * threads;   // keep every reader busy
    std::vector<uint8_t*> bufs((size_t)qd);
    for (auto& b : bufs) b = static_cast<uint8_t*>(aligned_buf(block));

    std::mutex m;
    std::condition_variable cv;
    std::vector<int> free_bufs;
    for (int i = 0; i < qd; ++i) free_bufs.push_back(i);
    std::vector<double> lat;
    uint64_t reads = 0, span_bytes = 0, useful_bytes = 0;
    std::exception_ptr err;
    std::mt19937_64 rng(42);
    const auto t0 = Clock::now();
    const auto deadline = t0 + std::chrono::duration<double>(seconds);
    while (Clock::now() < deadline) {
        int bi;
        {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&] { return !free_bufs.empty(); });
            if (err) break;
            bi = free_bufs.back();
            free_bufs.pop_back();
        }
        const T& t = tensors[rng() % tensors.size()];
        ReadRequest q;
        q.file = t.file;
        q.prio = ReadPriority::Demand;
        q.dst = bufs[(size_t)bi];
        q.tag = (uint64_t)bi;
        size_t useful;
        if (aligned4m) {
            const uint64_t lo = (t.off + block - 1) / block * block, hi = (t.off + t.bytes) / block * block;
            if (hi <= lo) { std::lock_guard<std::mutex> lk(m); free_bufs.push_back(bi); continue; }
            q.offset = lo + (rng() % ((hi - lo) / block)) * block;
            q.len = block;
            useful = block;
        } else {
            const uint64_t e = rng() % (t.bytes / t.stride);
            const DioSpan sp = dio_span(t.off + e * t.stride, t.stride, 4096);
            q.offset = sp.offset;
            q.len = sp.len;
            useful = t.stride;
        }
        const auto ts = Clock::now();
        q.on_done = [&, ts, useful](const ReadRequest& r, std::exception_ptr e) {
            std::lock_guard<std::mutex> lk(m);
            if (e && !err) err = e;
            lat.push_back(std::chrono::duration<double, std::milli>(Clock::now() - ts).count());
            ++reads;
            span_bytes += r.len;
            useful_bytes += useful;
            free_bufs.push_back((int)r.tag);
            cv.notify_one();
        };
        rd.submit(q, nullptr);
    }
    {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return (int)free_bufs.size() == qd; });
    }
    const double dt = secs_since(t0);
    for (auto* b : bufs) free(b);
    if (err) {
        try { std::rethrow_exception(err); } catch (const std::exception& e) { std::fprintf(stderr, "read error: %s\n", e.what()); }
        return 1;
    }
    std::sort(lat.begin(), lat.end());
    auto pct = [&](double p) { return lat.empty() ? 0.0 : lat[std::min(lat.size() - 1, (size_t)(p * lat.size()))]; };
    const ReaderStats rs = rd.stats();
    char line[1024];
    std::snprintf(line, sizeof line,
                  "{\"mode\":\"%s\",\"threads\":%d,\"queue_depth\":%d,\"read_bytes_each\":%zu,\"useful_bytes_each\":%zu,"
                  "\"seconds\":%.3f,\"reads\":%" PRIu64 ",\"device_GBps\":%.3f,\"useful_GBps\":%.3f,"
                  "\"lat_ms_p50\":%.2f,\"lat_ms_p99\":%.2f,\"busy_s\":%.2f,\"tensors\":%zu}",
                  aligned4m ? "aligned_4MiB" : "expert_slice", threads, qd, block,
                  aligned4m ? block : (size_t)stride, dt, reads, span_bytes / dt / 1e9, useful_bytes / dt / 1e9,
                  pct(0.5), pct(0.99), rs.busy_seconds, tensors.size());
    std::printf("%s\n", line);
    if (!json_out.empty()) {
        FILE* fo = std::fopen(json_out.c_str(), "w");
        if (fo) { std::fprintf(fo, "%s\n", line); std::fclose(fo); }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") return bench(argc, argv);

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::puts("SKIP: no GPU visible");
        return 77;
    }
    cuda_ok(cudaSetDevice(0), "set device");
    // Idle I/O class for the synthetic-file traffic: the NVMe is shared with
    // interactive work. Threads created later inherit it. Q4X_TEST_IOPRIO=keep skips.
    const char* iop = std::getenv("Q4X_TEST_IOPRIO");
    if (!iop || std::string(iop) != "keep") syscall(SYS_ioprio_set, 1 /*IOPRIO_WHO_PROCESS*/, 0, 3 << 13 /*IDLE*/);

    std::string dir, log;
    if (const char* d = std::getenv("Q4X_STREAMER_DIR")) dir = d;
    else if (const char* t = std::getenv("TMPDIR")) dir = t;
    else dir = "/var/tmp";
    if (const char* l = std::getenv("Q4X_STREAMER_LOG")) log = l;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--dir") dir = argv[++i];
        else if (std::string(argv[i]) == "--log") log = argv[++i];
    }
    if (log.empty()) log = dir + "/q4x_streamer_log.json";
    Env env;
    env.sy = make_layout(dir);
    if (!synth_create(env.sy)) {
        std::puts("FAIL: cannot create the synthetic file");
        return 1;
    }
    {
        Reader probe(ReaderConfig{1, false, {}});
        const int f = probe.open_file(env.sy.path);
        env.direct = probe.is_direct(f);
        env.dio_align = probe.dio_align(f);
    }
    std::printf("file %s: %.3f GB, O_DIRECT %s, dio_align %zu\n", env.sy.path.c_str(), env.sy.size / 1e9,
                env.direct ? "yes" : "NO (buffered fallback)", env.dio_align);
    cuda_ok(cudaMallocHost((void**)&env.check_host, 3 * kLen), "pinned check buffer");
    cuda_ok(cudaStreamCreateWithFlags(&env.vs, cudaStreamNonBlocking), "verify stream");

    Json js;
    js.raw("{\"test\":\"test_q4x_streamer\",\"file\":" + Json::str(env.sy.path) + ",\"file_bytes\":" +
           std::to_string(env.sy.size) + ",\"o_direct\":" + (env.direct ? "true" : "false") +
           ",\"dio_align\":" + std::to_string(env.dio_align) + ",\"layout\":{\"layers\":" + std::to_string(kL) +
           ",\"experts\":" + std::to_string(kE) + ",\"parts\":" + std::to_string(kP) +
           ",\"part_bytes\":" + std::to_string(kLen) + ",\"tensor_offset_mod_4096\":[");
    for (int t = 0; t < kL * kP; ++t) js.raw((t ? "," : "") + std::to_string(env.sy.base[t / kP][t % kP] % 4096));
    js.raw("]}");

    const auto t0 = Clock::now();
    try {
        test_reader(env);
        test_basic(env, js);
        test_fence(env, js);
        test_prefetch(env, js);
        test_union_and_errors(env, js);
        test_stress(env, js);
    } catch (const std::exception& e) {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    check(env.direct, "O_DIRECT available on the test filesystem (the EINVAL failure mode is untested otherwise)");

    js.raw(",\"seconds\":" + std::to_string(secs_since(t0)) + ",\"failures\":[");
    for (size_t i = 0; i < g_failures.size(); ++i) js.raw((i ? "," : "") + Json::str(g_failures[i]));
    js.raw("],\"result\":" + std::string(g_fail ? "\"FAIL\"" : "\"PASS\"") + "}\n");
    if (FILE* fo = std::fopen(log.c_str(), "w")) {
        std::fputs(js.s.c_str(), fo);
        std::fclose(fo);
        std::printf("log: %s\n", log.c_str());
    } else {
        std::printf("WARN: cannot write log %s\n", log.c_str());
    }
    cuda_ok(cudaFreeHost(env.check_host), "free check buffer");
    cuda_ok(cudaStreamDestroy(env.vs), "destroy verify stream");
    std::printf("%s: %d failure(s) in %.1f s\n", g_fail ? "FAIL" : "PASS", g_fail, secs_since(t0));
    return g_fail ? 1 : 0;
}

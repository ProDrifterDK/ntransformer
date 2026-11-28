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
//   - adaptive chunking (Q10, chunk_min): a piece read to the wrong offset or destination, a
//     part's request count wrong (an H2D before every piece landed, or a batch that never ends),
//     chunking changing a VRAM decision (stress run A has it on, run B off), or chunking not
//     happening when a miss finds idle readers (deterministic idle-store case: exact request count)
//   - next_ready(false) (pfx): blocking while reads are outstanding, reporting the batch done while
//     experts are pending, or handing out a landed expert without its H2D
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

#include "moe_synth_file.h"   // synthetic file, verify(), run_batch(), stats_json()

namespace {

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

Run stress(Env& env, int threads, int max_delay_us, uint64_t seed, int batches, size_t chunk_min = 0) {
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
    cfg.chunk_min = chunk_min;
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
            s.prefetch((layer + 1) % kL, pf, 4, b % 2 == 0);   // every other one transient (stream reads)
        }
        std::string src;
        std::vector<int> sl;
        // every fifth batch a stream batch (the prefill's): staged misses, VRAM decisions still I7
        out.hashes.push_back(run_batch(env, s, layer, ids, cpu, "stress", &src, &sl, b % 5 == 4));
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
    std::printf("[i7_stress] same sequence, different reader timing and chunking: identical VRAM decisions (I7), I4 hashes\n");
    const int before = g_fail;
    const int batches = 200;
    const Run a = stress(env, 6, 1500, 1, batches, 64 << 10);   // adaptive chunking (Q10) on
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
    std::printf("  requests: run A (chunking) %" PRIu64 " for %" PRIu64 " misses, run B %" PRIu64 " for %" PRIu64 "\n",
                a.st.read_requests, a.st.nvme_misses, b.st.read_requests, b.st.nvme_misses);
    {   // Deterministic: a miss submitted on an idle store is split over the 6 idle readers: 3 parts x 2
        // pieces (layer 0) and 2 parts x 3 pieces (layer 2, fused gate_up), bytes verified by run_batch.
        Reader rd(ReaderConfig{6, false, {}});
        ExpertStoreConfig cfg = env.config(rd.open_file(env.sy.path), 4, 6);
        cfg.chunk_min = 64 << 10;
        ExpertStore s(cfg, rd);
        run_batch(env, s, 0, {5}, {0}, "chunk");
        const uint64_t r0 = s.stats().read_requests;
        run_batch(env, s, 2, {7}, {1}, "chunk");   // CPU lane: host[] bytes checked
        const StoreStats st = s.stats();
        check(r0 == 6 && st.read_requests == 12 && st.nvme_misses == 2,
              "adaptive chunking: idle-store misses split into 6 + 6 requests (got " + std::to_string(r0) + " + " +
                  std::to_string(st.read_requests - r0) + ")");
        check(exclusive(s), "exclusive after chunked reads");
    }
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

// next_ready(false) (the prefill's grouped launches, pfx). Failure modes: the poll blocks while reads are
// outstanding (the caller cannot launch what it holds); it reports the batch done (-1) while experts are
// pending; a landed expert is returned only by a blocking call, or without its H2D (wrong bytes).
void test_poll(Env& env, std::string& js) {
    std::printf("[poll] next_ready(false): -2 while reads are outstanding, every landed expert, then -1\n");
    const int before = g_fail;
    ReaderConfig rc{4, false, {}};
    rc.test_hook = [](const ReadRequest&) { std::this_thread::sleep_for(std::chrono::milliseconds(150)); };
    Reader rd(rc);
    const int f = rd.open_file(env.sy.path);
    ExpertStore s(env.config(f, 4, 6), rd);
    const std::vector<int32_t> ids = {0, 1, 2};
    s.begin_layer(0, ids.data(), (int)ids.size());   // a fresh store: three file reads
    const auto t0 = Clock::now();
    const int k0 = s.next_ready(false);
    const double dt = secs_since(t0);
    check(k0 == -2, "poll with every read outstanding returns -2 (got " + std::to_string(k0) + ")");
    check(dt < 0.05, "poll does not wait for the 150 ms reads (" + std::to_string(dt) + " s)");
    std::vector<bool> seen(ids.size(), false);
    int polls = 0, got = 0;
    for (const auto t1 = Clock::now(); secs_since(t1) < 10.0;) {
        const int k = s.next_ready(false);
        if (k == -2) { ++polls; std::this_thread::sleep_for(std::chrono::milliseconds(5)); continue; }
        if (k < 0) break;
        check(k < (int)ids.size() && !seen[(size_t)k], "poll returns each expert once");
        if (k >= (int)ids.size() || seen[(size_t)k]) break;
        seen[(size_t)k] = true;
        verify(env, s, k, 0, ids[(size_t)k], "poll");
        ++got;
    }
    check(got == (int)ids.size(), "every expert came through the poll (" + std::to_string(got) + " of 3)");
    check(polls > 0, "the poll saw pending reads more than once");
    check(s.next_ready(false) == -1, "-1 once the batch is usable");
    s.end_layer(env.vs);
    js += ",\"poll\":{\"first_poll_s\":" + std::to_string(dt) + ",\"polls\":" + std::to_string(polls) + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// Stream batches (the prefill's, Q4X_PREFILL_ADMIT=0). Failure modes: a staged miss left in VRAM after
// end_layer (the prompt grows into the tier); a VRAM-resident expert evicted, or an arena entry evicted, by a
// stream batch that finds the free slots it needs; a RAM hit moved out of the arena (exclusive-tier upload);
// a stream file read (either lane) or a consumed transient prefetch left in the arena; a non-transient arena
// entry freed because a stream batch read it; wrong bytes from a staging slot; a normal batch after a stream
// one not admitting again; VRAM decisions of stream batches depending on reader timing (I7, in i7_stress).
std::string tiers_of(ExpertStore& s, int l0, int l1) {
    std::string m;
    for (int l : {l0, l1})
        for (int e = 0; e < kE; ++e) m += s.in_vram(l, e) ? (s.in_ram(l, e) ? 'B' : 'V') : (s.in_ram(l, e) ? 'R' : '.');
    return m;
}

void test_stream(Env& env, std::string& js) {
    std::printf("[stream] stream batches stage their misses: tier membership unchanged once free slots exist\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    ExpertStore s(env.config(f, 4, 6), rd);   // class 0 (layers 0, 3): 8 VRAM, 12 RAM slots
    std::string src;
    run_batch(env, s, 0, range_ids(0, 8), {}, "stream-fill", &src);
    run_batch(env, s, 3, range_ids(0, 6), {}, "stream-fill", &src);   // (0,0..5) demoted into the arena
    check(s.in_vram(0, 6) && s.in_ram(0, 0) && !s.in_vram(0, 0), "setup: VRAM (0,6..7) (3,0..5), arena (0,0..5)");
    const std::vector<int32_t> mix = {6, 0, 1, 20, 21};   // VRAM hit, two RAM hits, two file reads
    // First stream batch: no free slot yet, so its 4 staged experts take the 4 coldest VRAM slots (their
    // experts demoted into the arena, not lost); afterwards those slots and the 2 file staging slots are free.
    run_batch(env, s, 0, mix, {}, "stream-1", &src, nullptr, true);
    check(src.substr(src.size() - 5) == "VRRNN", "stream sources V R R N N (got " + src.substr(src.size() - 5) + ")");
    check(s.in_vram(0, 6) && !s.in_vram(0, 0) && !s.in_vram(0, 20) && !s.in_vram(0, 21),
          "staged experts left VRAM at end_layer, the hit stayed");
    check(s.in_ram(0, 0) && s.in_ram(0, 1), "RAM hits stayed in the arena");
    check(!s.in_ram(0, 20) && !s.in_ram(0, 21), "stream file reads left the arena");
    check(exclusive(s), "exclusive after a stream batch");
    // Second identical stream batch: free slots exist, so nothing is evicted or demoted.
    const std::string m1 = tiers_of(s, 0, 3);
    const StoreStats a = s.stats();
    run_batch(env, s, 0, mix, {}, "stream-2", &src, nullptr, true);
    const StoreStats b = s.stats();
    check(tiers_of(s, 0, 3) == m1, "membership unchanged by a stream batch with free slots");
    check(b.vram_evictions == a.vram_evictions && b.ram_evictions == a.ram_evictions && b.demotions == a.demotions,
          "no eviction or demotion (" + std::to_string(b.vram_evictions - a.vram_evictions) + " / " +
              std::to_string(b.ram_evictions - a.ram_evictions) + " / " + std::to_string(b.demotions - a.demotions) + ")");
    check(b.nvme_misses == a.nvme_misses + 2 && b.ram_hits == a.ram_hits + 2 && b.vram_hits == a.vram_hits + 1,
          "the second stream batch read its 2 misses again");
    // CPU lane in a stream batch: the file read is transient, the RAM hit stays.
    run_batch(env, s, 0, {40, 0}, {1, 1}, "stream-cpu", &src, nullptr, true);
    check(!s.in_ram(0, 40) && !s.in_vram(0, 40) && s.in_ram(0, 0), "CPU-lane stream read left the arena, hit stayed");
    // Transient prefetch: freed once a stream batch used it; an unused one stays as an admission entry; a
    // normal prefetch read by a stream batch stays.
    const int32_t tp[2] = {30, 31}, np[1] = {32};
    s.prefetch(0, tp, 2, true);
    s.prefetch(0, np, 1);
    s.drain_reads();
    check(s.in_ram(0, 30) && s.in_ram(0, 31) && s.in_ram(0, 32), "prefetches landed in the arena");
    run_batch(env, s, 0, {30, 32}, {}, "stream-prefetched", &src, nullptr, true);
    check(src.substr(src.size() - 2) == "RR", "prefetched experts are RAM hits");
    check(!s.in_ram(0, 30) && s.in_ram(0, 31) && s.in_ram(0, 32) && !s.in_vram(0, 30) && !s.in_vram(0, 32),
          "consumed transient prefetch freed; unused transient and normal prefetch kept");
    // A normal batch afterwards admits as before (into a free slot: no eviction).
    const uint64_t ev = s.stats().vram_evictions;
    run_batch(env, s, 0, {20, 31}, {}, "stream-then-admit", &src);
    check(s.in_vram(0, 20) && s.in_vram(0, 31) && !s.in_ram(0, 31) && s.stats().vram_evictions == ev,
          "normal batch admits into the free slots");
    // keep[k] (Q4X_PREFILL_KEEP_TOKENS): that expert of a stream batch is admitted like a normal batch's.
    {
        const int32_t kid[2] = {50, 51};
        const uint8_t keep[2] = {1, 0};
        s.begin_layer(0, kid, 2, nullptr, true, keep);
        s.wait_all();
        for (int k = 0; k < 2; ++k) verify(env, s, k, 0, kid[k], "stream-keep");
        s.end_layer(env.vs);
        check(s.in_vram(0, 50) && !s.in_vram(0, 51) && !s.in_ram(0, 51), "kept expert admitted, the other staged");
    }
    check(exclusive(s), "exclusive after the stream phase");
    js += ",\"stream\":{\"sources\":\"" + src + "\",\"stats\":" + stats_json(s.stats()) + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// Merged reads (merge_max, the default; every other phase but i7_stress run A reads merged and checks the bytes).
// Failure modes: consecutive experts' parts not merged (one request per part), parts merged across a gap (bytes
// read for nothing) or past merge_max, a merged piece copied to the wrong slot or offset (the shared page of two
// touching spans), a part completed twice or never (an H2D before its bytes, or a batch that never ends).
void test_merge(Env& env, std::string& js) {
    std::printf("[merge] touching parts of consecutive experts read in one request, gaps and merge_max respected\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    auto requests = [&](size_t merge_max, int layer, const std::vector<int32_t>& ids, const std::vector<uint8_t>& cpu) {
        ExpertStoreConfig cfg = env.config(f, 8, 8);
        cfg.merge_max = merge_max;
        ExpertStore s(cfg, rd);
        run_batch(env, s, layer, ids, cpu, "merge");   // every expert's bytes checked against the file
        const StoreStats st = s.stats();
        check(exclusive(s), "exclusive after a merged batch");
        return st.read_requests;
    };
    const uint64_t m4 = requests(4 << 20, 0, range_ids(10, 4), {});   // 3 parts x 4 x 368,672 B: one request per part
    const uint64_t m0 = requests(0, 0, range_ids(10, 4), {});
    const uint64_t gap = requests(4 << 20, 0, {10, 12, 14}, {});        // no two spans touch
    const uint64_t cap = requests(800 << 10, 0, range_ids(10, 4), {});  // two parts per request at most
    const uint64_t cpu = requests(4 << 20, 2, range_ids(20, 3), {1, 1, 1});   // fused gate_up layer, CPU lane
    check(m4 == 3 && m0 == 12, "4 consecutive misses: 3 merged requests (got " + std::to_string(m4) + "), 12 unmerged (" +
                                   std::to_string(m0) + ")");
    check(gap == 9, "spans with gaps are not merged (got " + std::to_string(gap) + " requests for 9 parts)");
    check(cap == 6, "merge_max caps a request (got " + std::to_string(cap) + ", want 6)");
    check(cpu == 2, "CPU-lane reads merge too (got " + std::to_string(cpu) + ", want 2)");
    {   // a failed merged request fails every expert in it: all dropped, the batch aborts, a retry reads them
        std::atomic<bool> fail{true};
        Reader bad(ReaderConfig{2, false, [&](const ReadRequest& q) {
                                    if (fail.load() && !q.pieces.empty()) throw std::runtime_error("injected merged failure");
                                }});
        ExpertStore s(env.config(bad.open_file(env.sy.path), 8, 8), bad);
        const std::vector<int32_t> ids = range_ids(10, 4);
        bool threw = false;
        try {
            s.begin_layer(0, ids.data(), (int)ids.size());
            s.wait_all();
            s.end_layer(env.vs);
        } catch (const std::runtime_error& e) {
            threw = std::strstr(e.what(), "injected") != nullptr;
        }
        // The batch aborts at the first failed request; the other merged requests may still be completing (each
        // one's per-slot completions raise read_errors), so the count is final only once every read has landed.
        s.drain_reads();
        bool dropped = true;
        for (int e : ids) dropped = dropped && !s.in_vram(0, e) && !s.in_ram(0, e);
        check(threw && dropped && s.stats().read_errors == 4, "merged failure: surfaced, 4 experts dropped (" +
                                                                   std::to_string(s.stats().read_errors) + " errors)");
        fail = false;
        s.drain_reads();
        run_batch(env, s, 0, ids, {}, "merge-retry");
        check(exclusive(s) && s.in_vram(0, 10), "merged retry after a failure");
    }
    js += ",\"merge\":{\"requests\":[" + std::to_string(m4) + "," + std::to_string(m0) + "," + std::to_string(gap) + "," +
          std::to_string(cap) + "," + std::to_string(cpu) + "]}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// Rank-aware arena victims (ram_rank_window, Q4X_RAM_RANK_WINDOW). Failure modes: the window ignored (the SLRU
// tail evicted although a worse-ranked entry sits inside the window); the rank order inverted (the best-ranked
// evicted); the window one entry too long or too short; ties going to the newer entry; the default (0) or a store
// without a loaded profile not the plain SLRU tail; a VRAM decision changed by the window (I7: the digest of a
// VRAM-touching sequence must not depend on it). A busy slot chosen (I2) throws in reserve_ram's invariant check.
void test_rank(Env& env, std::string& js) {
    std::printf("[rank] arena victim = worst profile rank among the window's oldest evictable entries\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    std::string out;
    // Class 0 (layers 0, 3): 12 admission slots. Profile ranks 0..5 = layer-0 experts 0..5, seeded into the arena
    // hottest at the MRU end (tail: 5, 4, .., 0); then 6 unranked prefetches 40..45 fill it (MRU end). Order from the
    // tail: 5 4 3 2 1 0 40 41 42 43 44 45. The next insert evicts per the window: W <= 1 or 6: expert 5 (the worst of
    // ranks 5..0); W 7: 40 (unranked = last); W 8: 40 again (ties: the older of 40 / 41).
    auto victim = [&](size_t w, bool profile) {
        ExpertStoreConfig cfg = env.config(f, 4, 6);
        cfg.ram_rank_window = w;
        ExpertStore s(cfg, rd);
        std::vector<std::pair<int, int>> ranked;
        for (int e = 0; e < 6; ++e) ranked.emplace_back(0, e);
        if (profile) s.load_profile(ranked, 0);
        else {   // the same arena order without a profile: CPU-lane misses 5..0, admitted in that order
            for (int e = 5; e >= 0; --e) run_batch(env, s, 0, {e}, {1}, "rank-fill");
        }
        for (int e = 40; e < 46; ++e) {
            const int32_t id = e;
            s.prefetch(0, &id, 1);
            s.drain_reads();
        }
        bool full = true;
        for (int e : {0, 1, 2, 3, 4, 5, 40, 41, 42, 43, 44, 45}) full = full && s.in_ram(0, e);
        check(full, "setup: arena holds 0..5 and 40..45");
        const uint64_t ev0 = s.stats().ram_evictions;
        const int32_t nid = 50;
        s.prefetch(0, &nid, 1);
        s.drain_reads();
        check(s.stats().ram_evictions == ev0 + 1 && s.in_ram(0, 50), "one eviction for the new entry");
        check(exclusive(s), "exclusive after the rank phase");
        std::string gone;
        for (int e : {0, 1, 2, 3, 4, 5, 40, 41, 42, 43, 44, 45})
            if (!s.in_ram(0, e)) gone += (gone.empty() ? "" : ",") + std::to_string(e);
        return gone;
    };
    const std::string w0 = victim(0, true), w1 = victim(1, true), w6 = victim(6, true);
    const std::string w7 = victim(7, true), w8 = victim(8, true), np = victim(7, false);
    check(w0 == "5" && w1 == "5", "W 0 / 1: the SLRU tail (got " + w0 + " / " + w1 + ")");
    check(w6 == "5", "W 6: the worst rank among 5..0 is 5 (got " + w6 + ")");
    check(w7 == "40", "W 7: the unranked 40 inside the window (got " + w7 + ")");
    check(w8 == "40", "W 8: ties go to the older entry (got " + w8 + ")");
    check(np == "5", "no profile loaded: the SLRU tail whatever the window (got " + np + ")");
    // I7: VRAM membership after the same demand sequence does not depend on the window.
    auto digest = [&](size_t w) {
        ExpertStoreConfig cfg = env.config(f, 4, 6);
        cfg.ram_rank_window = w;
        ExpertStore s(cfg, rd);
        std::vector<std::pair<int, int>> ranked;
        for (int e = 0; e < 64; e += 3) ranked.emplace_back(0, e);
        s.load_profile(ranked, 0);
        for (int b = 0; b < 16; ++b) run_batch(env, s, b % 2 ? 3 : 0, range_ids(b * 5 % 50, 6), {}, "rank-i7");
        return s.stats().vram_digest;
    };
    check(digest(0) == digest(9), "VRAM digest equal for windows 0 and 9 (I7)");
    out = w0 + "|" + w1 + "|" + w6 + "|" + w7 + "|" + w8 + "|" + np;
    js += ",\"rank\":{\"evicted\":\"" + out + "\"}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// cancel_prefetch (Q4X_PREFILL_CANCEL). Failure modes: a queued request that fills only unrouted experts still read;
// a request that also fills a kept expert cancelled (the kept expert never lands: a hang or wrong bytes); a dropped
// expert left indexed (a later demand "hits" a slot that will never be ready) or its slot reused while a read in
// flight still writes it (I2, the store's scans); the in-flight count off (drain_reads hangs or returns early); a
// landed unrouted transient prefetch left in the arena; a non-transient prefetch, another layer's prefetch, or a
// kept one dropped; a later demand for a dropped expert not read again with the file's bytes; a cancel counted as a
// read error. The one reader thread is held on its first request, so which requests are queued is deterministic.
void test_cancel(Env& env, std::string& js) {
    std::printf("[cancel] a routed layer's unrouted transient prefetches: queued reads dropped, landed ones freed\n");
    const int before = g_fail;
    std::atomic<bool> hold{true};
    std::atomic<int> reads{0};
    Reader rd(ReaderConfig{1, false, [&](const ReadRequest&) {
                               ++reads;
                               while (hold.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                           }});
    const int f = rd.open_file(env.sy.path);
    ExpertStore s(env.config(f, 4, 6), rd);   // class 0 (layers 0, 3): 12 RAM slots
    const int32_t tp[4] = {10, 12, 14, 16}, np1[1] = {20}, np2[2] = {22, 24}, other[1] = {40};
    s.prefetch(0, tp, 4, true);   // 12 requests (no two experts touch); the reader holds the first (10's gate)
    s.prefetch(0, np1, 1);        // non-transient
    s.prefetch(0, np2, 2);
    s.prefetch(3, other, 1, true);   // another layer of the class
    // The reader thread must hold the first request before the cancel, or that request is still queued and is
    // cancelled too (seen on a loaded box: 9 never read, 15 run)
    for (int i = 0; i < 5000 && reads.load() == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(reads.load() == 1, "setup: the reader holds the first request");
    const StoreStats a = s.stats();
    const int32_t keep[1] = {12};
    const size_t dropped = s.cancel_prefetch(0, keep, 1);
    const StoreStats b = s.stats();
    check(dropped == 3 && b.prefetch_cancelled == a.prefetch_cancelled + 3,
          "10, 14, 16 dropped (got " + std::to_string(dropped) + ")");
    check(!s.in_ram(0, 10) && !s.in_ram(0, 14) && !s.in_ram(0, 16), "dropped experts left the index");
    check(s.in_ram(0, 12) && s.in_ram(0, 20) && s.in_ram(0, 22) && s.in_ram(3, 40), "kept, non-transient, other layer");
    const size_t part_sp = 3;   // class 0: 3 parts, one request each
    check(b.read_requests == a.read_requests - (2 + 2 * part_sp), "8 queued requests never read (" +
                                                                      std::to_string(a.read_requests - b.read_requests) + ")");
    hold = false;
    s.drain_reads();
    check(reads.load() == (int)(a.read_requests - (2 + 2 * part_sp)) && s.stats().read_errors == 0,
          "the reader ran only the rest (" + std::to_string(reads.load()) + "), no read error");
    check(!s.in_ram(0, 10) && s.in_ram(0, 12), "the in-flight dropped expert freed when its read landed");
    check(exclusive(s), "exclusive after the cancel");
    std::string src;
    run_batch(env, s, 0, {12, 10, 14}, {}, "cancel-after", &src, nullptr, true);   // bytes checked
    check(src.substr(src.size() - 3) == "RNN", "kept one a RAM hit, dropped ones read again (" + src + ")");
    // landed and unrouted: freed at once
    const int32_t lp[2] = {30, 32};
    s.prefetch(0, lp, 2, true);
    s.drain_reads();
    check(s.in_ram(0, 30) && s.in_ram(0, 32), "setup: landed prefetches");
    s.cancel_prefetch(0, keep, 0);
    check(!s.in_ram(0, 30) && !s.in_ram(0, 32) && s.in_ram(3, 40) && s.in_ram(0, 20), "landed unrouted ones freed");
    run_batch(env, s, 0, {30}, {}, "cancel-landed", &src, nullptr, true);
    check(exclusive(s) && src.back() == 'N', "a freed one is read again");
    js += ",\"cancel\":{\"dropped\":" + std::to_string(dropped) + ",\"stats\":" + stats_json(s.stats()) + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// y7: a demand batch that routes an expert whose prefetch requests are still queued behind the reader's PREFETCH cap
// moves them to DEMAND priority. Failure modes: the batch waits for the capped prefetch queue (here: until the
// watchdog opens the held prefetch, then FAIL); promoted requests read twice or into the wrong slot (bytes checked);
// requests of experts nobody routes promoted too (they stay queued: exact count); the promotion losing a completion
// (drain_reads hangs or a slot never lands).
void test_promote(Env& env, std::string& js) {
    std::printf("[promote] a routed expert's queued prefetch requests jump the PREFETCH cap\n");
    const int before = g_fail;
    std::atomic<bool> hold{true};
    std::atomic<int> pf_started{0};
    Reader rd(ReaderConfig{2, false, [&](const ReadRequest& q) {
                               if (q.prio != ReadPriority::Prefetch) return;
                               if (pf_started++ == 0)
                                   while (hold.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                           }});
    rd.set_prefetch_cap(1);
    const int f = rd.open_file(env.sy.path);
    ExpertStore s(env.config(f, 4, 6), rd);   // class 0 (layers 0, 3): 3 parts per expert, one request each
    const int32_t pf[3] = {10, 12, 14};
    s.prefetch(0, pf, 3);   // 9 requests: the first runs (held), 8 wait for the cap
    for (int i = 0; i < 5000 && pf_started.load() == 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(pf_started.load() == 1 && rd.queued() == 8, "setup: one prefetch held, 8 queued behind the cap");
    bool timed_out = false;
    std::thread watchdog([&] {
        for (int i = 0; i < 10000 && hold.load(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (hold.exchange(false)) timed_out = true;
    });
    // 12's parts are all queued (10's first part is the held one)
    std::string src;
    run_batch(env, s, 0, {12}, {}, "promote", &src);   // a normal batch; bytes checked
    const bool held_during = hold.load();
    const StoreStats a = s.stats();
    check(held_during && !timed_out, "the batch finished while the capped prefetch was still held");
    check(a.prefetch_promoted == 3, "12's 3 queued requests promoted (got " + std::to_string(a.prefetch_promoted) + ")");
    check(rd.queued() == 5, "10's and 14's requests still queued (got " + std::to_string(rd.queued()) + ")");
    check(!src.empty() && src.back() == 'R', "12 served as the RAM hit its prefetch made (" + src + ")");
    hold = false;
    watchdog.join();
    s.drain_reads();
    check(s.in_ram(0, 10) && s.in_ram(0, 14) && s.stats().read_errors == 0, "the other prefetches land");
    check(exclusive(s), "exclusive after the promotion");
    run_batch(env, s, 0, {10, 14}, {}, "promote-after", &src);
    check(src.substr(src.size() - 2) == "RR", "the other prefetches are RAM hits (" + src + ")");
    js += ",\"promote\":{\"stats\":" + stats_json(s.stats()) + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// y7: a decode's next-layer prefetch (transient, in rank order) and drop_predicted at the layer's readback.
// Failure modes: in_order requests merged or queued by offset instead of rank; a routed prediction dropped; an
// unrouted one left in the arena (it keeps an admission slot) or still read when it was queued; an unrouted one in
// flight freed before its read lands (I2) or never freed; a dropped expert served stale bytes later.
void test_drop_predicted(Env& env, std::string& js) {
    std::printf("[drop_predicted] transient rank-ordered prediction: unrouted ones dropped, queued ones never read\n");
    const int before = g_fail;
    std::atomic<bool> hold{true};
    std::mutex m;
    std::vector<uint64_t> order;   // offsets in the order the reader started them
    Reader rd(ReaderConfig{1, false, [&](const ReadRequest& q) {
                               {
                                   std::lock_guard<std::mutex> lk(m);
                                   order.push_back(q.offset);
                               }
                               if (order.size() == 1)
                                   while (hold.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                           }});
    const int f = rd.open_file(env.sy.path);
    const ExpertStoreConfig sc = env.config(f, 4, 6);
    ExpertStore s(sc, rd);   // class 0 (layers 0, 3): 3 parts per expert, one request each
    const int32_t pred[3] = {14, 10, 12};   // rank order, not offset order
    s.prefetch(0, pred, 3, true, true);
    for (int i = 0; i < 5000 && order.empty(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto off = [&](int e, int p) { return dio_span(sc.layers[0][(size_t)p].base + (uint64_t)e * sc.layers[0][(size_t)p].stride,
                                                         sc.layers[0][(size_t)p].len, sc.io_align).offset; };
    {
        std::lock_guard<std::mutex> lk(m);
        check(order.size() == 1 && order[0] == off(14, 0), "the best-ranked prediction (14) is read first");
    }
    check(rd.queued() == 8, "9 unmerged requests: one in flight, 8 queued (got " + std::to_string(rd.queued()) + ")");
    const StoreStats a = s.stats();
    const int32_t routed[2] = {10, 40};   // 10 routed; 14 (in flight) and 12 (queued) not
    const size_t dropped = s.drop_predicted(0, pred, 3, routed, 2);
    const StoreStats b = s.stats();
    check(dropped == 2, "14 and 12 dropped (got " + std::to_string(dropped) + ")");
    check(!s.in_ram(0, 14) && !s.in_ram(0, 12) && s.in_ram(0, 10), "dropped ones left the index, the routed one kept");
    check(b.read_requests == a.read_requests - 5, "12's 3 and 14's 2 queued requests never read");
    hold = false;
    s.drain_reads();
    {
        std::lock_guard<std::mutex> lk(m);
        bool no12 = true;
        for (uint64_t o : order) no12 = no12 && o != off(12, 0) && o != off(12, 1) && o != off(12, 2);
        check(order.size() == 4 && no12, "the reader ran 14's held part and 10's 3 only (" + std::to_string(order.size()) + ")");
    }
    check(s.stats().read_errors == 0 && exclusive(s), "no read error, exclusive");
    std::string src;
    run_batch(env, s, 0, {10, 14, 12}, {}, "drop-after", &src);   // bytes checked
    check(src.substr(src.size() - 3) == "RNN", "10 a RAM hit, the dropped ones read again (" + src + ")");
    js += ",\"drop_predicted\":{\"dropped\":" + std::to_string(dropped) + ",\"stats\":" + stats_json(s.stats()) + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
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
        test_poll(env, js);
        test_stream(env, js);
        test_merge(env, js);
        test_rank(env, js);
        test_cancel(env, js);
        test_promote(env, js);
        test_drop_predicted(env, js);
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

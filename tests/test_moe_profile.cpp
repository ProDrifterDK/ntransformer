// Expert store swaps and STRP profile test (DESIGN-v2b 4.4 rule 2, 8, 9 row S8b). Owner: S8b.
//
// Failure modes this test must catch (listed before the code was written):
//   STRP profile (host only, runs without a GPU)
//   P1  Strata's shipped data/expert-profile.bin (48 x 512, 24,576 pairs) rejected or misread
//   P2  a written file not byte-compatible with Strata: write(read(shipped)) != shipped bytes
//   P3  malformed files accepted (bad magic, version 2, other dimensions, n_ranked > slots,
//       truncated pair list, pair out of range, short header) or crashing instead of an error
//   P4  a non-atomic write: a failed write damages the existing file or leaves <path>.tmp
//   P5  learned ranking wrong: residents not first, heat not descending, prior/index tie-breaks
//       wrong, a pair missing or repeated
//   Swap policy (host only)
//   S1  choose_swaps differs from Strata's rule (replay_cache_policy.adapt_round / generate.cpp
//       adapt()): candidate below min_count, margin not respected (or its boundary: equality
//       swaps), per-layer pairing not best candidate vs worst resident, ties not broken by
//       expert id / layer, more than K, not the K largest gains
//   Swaps in the store (GPU, synthetic mixed-size file of test_moe_store)
//   S2  a round at the wrong committed-token count (off by one, a multi-token commit that
//       crosses one or two multiples of N), or swaps with swaps off
//   S3  wrong bytes after a swap: the swapped-in expert's VRAM copy (from the arena, from the
//       file, or a profile slot), or the demoted victim's bytes (an H2D into the victim's slot
//       that does not wait for the victim's D2H)
//   S4  exclusive tiers broken by a swap (swapped-in expert left in the arena, victim lost)
//   S5  VRAM membership changed outside begin_layer / commit_tokens (I7 rule 2), or swap
//       choices depending on RAM-vs-SSD membership or reader timing: two runs of one sequence
//       with different reader timing and extra prefetch traffic must give identical VRAM
//       decisions, slots and digest
//   S6  commit_tokens during an active batch accepted
//   S7  decay or heat wrong: learned profile after a session not residents-first by heat, a
//       written learned profile not reloaded bit-identically (same pairs, same bytes when
//       written again, same store state after load_profile)
//
// Checks print PASS/FAIL per phase; any FAIL exits 1. Exit 77 (SKIP) only for the GPU phases
// when no GPU is visible and every host phase passed. Artifact: JSON log (--log or
// MOE_PROFILE_LOG, default <dir>/moe_profile_log.json). Optional: --strata <expert-profile.bin>
// (default: STRATA_PROFILE; without either the P1/P2 checks are reported as skipped).
// --dir / MOE_STORE_DIR: where the synthetic file and the written profiles go.

#include "moe/expert_profile.h"
#include "moe/expert_store.h"

#include <sys/stat.h>
#include <sys/syscall.h>

#include <algorithm>
#include <atomic>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "moe_synth_file.h"   // synthetic file, verify(), run_batch(), check()

namespace {

std::vector<uint8_t> slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}
bool spit(const std::string& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    return (bool)f;
}
bool exists(const std::string& p) {
    struct stat sb;
    return ::stat(p.c_str(), &sb) == 0;
}
uint64_t hash_vec(const std::vector<uint8_t>& b) {
    uint64_t h = kHashInit;
    for (uint8_t c : b) h = hash_step(h, c);
    return h;
}
void put32(std::vector<uint8_t>& b, size_t at, uint32_t v) { std::memcpy(b.data() + at, &v, 4); }
void put16(std::vector<uint8_t>& b, size_t at, uint16_t v) { std::memcpy(b.data() + at, &v, 2); }

// A version-`ver` STRP file built byte by byte (independent of write_expert_profile).
std::vector<uint8_t> make_strp(uint32_t ver, uint32_t nl, uint32_t ne, uint32_t slots, const RankedExperts& r,
                               bool table) {
    std::vector<uint8_t> b(24 + 4 * r.size() + (table ? 4ull * nl * ne : 0), 0);
    std::memcpy(b.data(), "STRP", 4);
    put32(b, 4, ver);
    put32(b, 8, nl);
    put32(b, 12, ne);
    put32(b, 16, slots);
    put32(b, 20, (uint32_t)r.size());
    for (size_t i = 0; i < r.size(); ++i) {
        put16(b, 24 + 4 * i, (uint16_t)r[i].first);
        put16(b, 26 + 4 * i, (uint16_t)r[i].second);
    }
    if (table) {
        for (size_t i = 0; i < (size_t)nl * ne; ++i) put32(b, 24 + 4 * r.size() + 4 * i, 0xffffffffu);
        for (size_t i = 0; i < r.size(); ++i)
            put32(b, 24 + 4 * r.size() + 4 * ((size_t)r[i].first * ne + (size_t)r[i].second), (uint32_t)i);
    }
    return b;
}

std::string pairs_str(const RankedExperts& r, size_t n) {
    std::string s;
    for (size_t i = 0; i < std::min(n, r.size()); ++i)
        s += "(" + std::to_string(r[i].first) + "," + std::to_string(r[i].second) + ")";
    return s;
}

// ------------------------------------------------------------ host phases

void test_strata(const std::string& path, const std::string& dir, std::string& js) {
    std::printf("[strata] Strata's shipped expert-profile.bin: read, rewritten byte-identically (P1, P2)\n");
    if (path.empty() || !exists(path)) {
        std::printf("  SKIP: no Strata profile (--strata <expert-profile.bin> or STRATA_PROFILE)\n");
        js += ",\"strata\":{\"present\":false}";
        return;
    }
    const int before = g_fail;
    RankedExperts r;
    int64_t slots = -1;
    std::string err;
    const bool ok = read_expert_profile(path, 48, 512, r, slots, err);
    check(ok, "read Strata's profile: " + err);
    check(r.size() == 24576 && slots == 24576, "24,576 ranked pairs and slots");
    check(std::set<std::pair<int, int>>(r.begin(), r.end()).size() == 24576, "every (layer, expert) pair once");
    RankedExperts tmp;
    check(!read_expert_profile(path, 48, 256, tmp, slots, err) && !err.empty(), "refused for a 48 x 256 model");
    const std::string out = dir + "/s8b_strata_rewrite.bin";
    check(write_expert_profile(out, 48, 512, r, err), "rewrite: " + err);
    const std::vector<uint8_t> a = slurp(path), b = slurp(out);
    check(a.size() == 196632 && a == b, "write(read(shipped)) byte-identical (" + std::to_string(a.size()) + " vs " +
                                            std::to_string(b.size()) + " bytes)");
    js += ",\"strata\":{\"present\":true,\"path\":\"" + path + "\",\"pairs\":" + std::to_string(r.size()) +
          ",\"first\":\"" + pairs_str(r, 3) + "\",\"bytes\":" + std::to_string(a.size()) + ",\"fnv\":\"" +
          hex64(hash_vec(a)) + "\",\"rewrite_identical\":" + (a == b ? "true" : "false") + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

void test_malformed(const std::string& dir, std::string& js) {
    std::printf("[malformed] valid variants accepted, malformed files refused with an error (P3)\n");
    const int before = g_fail;
    const std::string p = dir + "/s8b_profile_case.bin";
    const RankedExperts three = {{0, 1}, {1, 3}, {0, 0}};
    RankedExperts r;
    int64_t slots = 0;
    std::string err;
    auto read_ok = [&](const std::vector<uint8_t>& b) {
        spit(p, b);
        r.clear();
        err.clear();
        return read_expert_profile(p, 2, 4, r, slots, err);
    };
    check(read_ok(make_strp(1, 2, 4, 3, three, true)) && r == three && slots == 3, "valid 2 x 4 file");
    check(read_ok(make_strp(1, 2, 4, 5, three, true)) && r == three && slots == 5, "slots > n_ranked accepted");
    check(read_ok(make_strp(1, 2, 4, 3, three, false)) && r == three, "no rank table (the reader ignores it)");
    const RankedExperts dup = {{1, 1}, {1, 1}};
    check(read_ok(make_strp(1, 2, 4, 2, dup, true)) && r == dup, "duplicates kept, as in Strata");
    check(read_ok(make_strp(1, 2, 4, 0, {}, true)) && r.empty() && slots == 0, "empty ranking");
    const std::vector<uint8_t> good = make_strp(1, 2, 4, 3, three, true);
    std::vector<std::pair<std::string, std::vector<uint8_t>>> bad;
    auto variant = [&](const std::string& name, auto&& mutate) {
        std::vector<uint8_t> b = good;
        mutate(b);
        bad.emplace_back(name, b);
    };
    variant("bad magic", [](std::vector<uint8_t>& b) { b[0] = 'X'; });
    variant("version 2", [](std::vector<uint8_t>& b) { put32(b, 4, 2); });
    variant("3 layers", [](std::vector<uint8_t>& b) { put32(b, 8, 3); });
    variant("5 experts", [](std::vector<uint8_t>& b) { put32(b, 12, 5); });
    variant("n_ranked > slots", [](std::vector<uint8_t>& b) { put32(b, 16, 2); });
    variant("truncated pairs", [](std::vector<uint8_t>& b) { b.resize(24 + 4 * 2); });
    variant("layer out of range", [](std::vector<uint8_t>& b) { put16(b, 24, 2); });
    variant("expert out of range", [](std::vector<uint8_t>& b) { put16(b, 30, 4); });
    variant("short header", [](std::vector<uint8_t>& b) { b.resize(20); });
    variant("empty file", [](std::vector<uint8_t>& b) { b.clear(); });
    std::string refused;
    for (auto& [name, b] : bad) {
        const bool ok = read_ok(b);
        check(!ok && !err.empty(), "malformed file accepted: " + name);
        if (!ok) refused += (refused.empty() ? "" : "|") + name;
    }
    check(!read_expert_profile(dir + "/s8b_no_such_profile.bin", 2, 4, r, slots, err) && !err.empty(), "missing file");
    const std::string w = dir + "/s8b_profile_oor.bin";
    std::remove(w.c_str());
    check(!write_expert_profile(w, 2, 4, {{0, 4}}, err) && !exists(w) && !exists(w + ".tmp"),
          "write refuses an out-of-range pair, creates nothing");
    check(!write_expert_profile(w, 70000, 4, {}, err) && !exists(w), "write refuses dimensions above 65535");
    js += ",\"malformed\":{\"refused\":\"" + refused + "\"}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

void test_atomic(const std::string& dir, std::string& js) {
    std::printf("[atomic] a failed write leaves the old file and no temporary (P4)\n");
    const int before = g_fail;
    const std::string p = dir + "/s8b_atomic.bin", t = p + ".tmp";
    std::remove(p.c_str());
    ::rmdir(t.c_str());
    std::remove(t.c_str());
    const RankedExperts a = {{0, 0}, {1, 1}}, b = {{1, 2}, {0, 3}, {1, 0}};
    std::string err;
    check(write_expert_profile(p, 2, 4, a, err) && !exists(t), "first write");
    const std::vector<uint8_t> bytes_a = slurp(p);
    check(bytes_a == make_strp(1, 2, 4, 2, a, true), "written bytes equal the hand-built file");
    check(::mkdir(t.c_str(), 0700) == 0, "block the temporary with a directory");
    check(!write_expert_profile(p, 2, 4, b, err) && !err.empty(), "write fails when the temporary cannot be created");
    check(slurp(p) == bytes_a, "the old file is untouched");
    ::rmdir(t.c_str());
    // rename over a non-empty directory fails after the temporary is complete: it must be removed
    const std::string d = dir + "/s8b_atomic_dir";
    ::mkdir(d.c_str(), 0700);
    spit(d + "/keep", {1});
    check(!write_expert_profile(d, 2, 4, b, err) && !exists(d + ".tmp") && exists(d + "/keep"),
          "failed rename removes the temporary");
    std::remove((d + "/keep").c_str());
    ::rmdir(d.c_str());
    check(!write_expert_profile(dir + "/s8b_no_dir/x.bin", 2, 4, b, err), "missing directory");
    check(write_expert_profile(p, 2, 4, b, err) && !exists(t), "overwrite");
    RankedExperts r;
    int64_t slots = 0;
    check(read_expert_profile(p, 2, 4, r, slots, err) && r == b && slots == 3, "overwritten file reads back");
    js += ",\"atomic\":{\"ok\":" + std::string(g_fail == before ? "true" : "false") + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

RankedExperts brute_rank(int nl, int ne, const std::vector<uint8_t>& res, const std::vector<double>& heat,
                         const RankedExperts& prior) {
    std::vector<std::tuple<int, double, int64_t, int>> keys;
    for (int i = 0; i < nl * ne; ++i) {
        int64_t pr = INT64_MAX;
        for (size_t r = 0; r < prior.size(); ++r)
            if (prior[r].first * ne + prior[r].second == i && prior[r].first < nl && prior[r].second < ne &&
                prior[r].first >= 0 && prior[r].second >= 0) {
                pr = (int64_t)r;
                break;
            }
        keys.emplace_back(res[(size_t)i] ? 0 : 1, -heat[(size_t)i], pr, i);
    }
    std::sort(keys.begin(), keys.end());
    RankedExperts out;
    for (const auto& k : keys) out.emplace_back(std::get<3>(k) / ne, std::get<3>(k) % ne);
    return out;
}

void test_rank(const std::string& dir, std::string& js) {
    std::printf("[rank] learned ranking: residents, heat, prior, index (P5)\n");
    const int before = g_fail;
    {
        std::vector<uint8_t> res(6, 0);
        std::vector<double> heat(6, 0.0);
        res[1 * 3 + 2] = res[0 * 3 + 1] = 1;
        heat[0] = 5;
        heat[1 * 3 + 2] = 1;
        heat[0 * 3 + 1] = 4;
        heat[1 * 3 + 0] = 5;
        const RankedExperts prior = {{1, 1}, {0, 2}, {1, 1}, {9, 9}};
        const RankedExperts want = {{0, 1}, {1, 2}, {0, 0}, {1, 0}, {1, 1}, {0, 2}};
        const RankedExperts got = rank_learned_profile(2, 3, res, heat, prior);
        check(got == want, "hand case: got " + pairs_str(got, 6));
        check(rank_learned_profile(2, 3, {}, {}, {}) == RankedExperts({{0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {1, 2}}),
              "no residents, heat or prior: index order");
    }
    std::mt19937_64 rng(77);
    int cases = 0;
    for (int c = 0; c < 100; ++c, ++cases) {
        const int nl = 1 + (int)(rng() % 4), ne = 1 + (int)(rng() % 16);
        std::vector<uint8_t> res((size_t)nl * ne);
        std::vector<double> heat((size_t)nl * ne);
        for (auto& v : res) v = (uint8_t)(rng() % 3 == 0);
        for (auto& v : heat) v = (double)(rng() % 4) * 0.5;
        RankedExperts prior;
        for (int i = 0, n = (int)(rng() % (nl * ne + 3)); i < n; ++i)
            prior.emplace_back((int)(rng() % (nl + 1)), (int)(rng() % ne));
        const RankedExperts got = rank_learned_profile(nl, ne, res, heat, prior);
        if (got != brute_rank(nl, ne, res, heat, prior)) {
            check(false, "random case " + std::to_string(c) + " differs from the brute-force ranking");
            break;
        }
    }
    // A full-size learned profile for the out-of-tree cross-check with Strata's make_profile.py.
    std::vector<uint8_t> res(48 * 512, 0);
    std::vector<double> heat(48 * 512, 0.0);
    for (size_t i = 0; i < heat.size(); ++i) {
        res[i] = (uint8_t)(splitmix64(i) % 5 == 0);
        heat[i] = (double)(splitmix64(i ^ 0x77) % 7);
    }
    const RankedExperts full = rank_learned_profile(48, 512, res, heat, {});
    std::string err;
    const std::string out = dir + "/s8b_learned_48x512.bin";
    check(write_expert_profile(out, 48, 512, full, err), "write the 48 x 512 learned profile: " + err);
    js += ",\"rank\":{\"random_cases\":" + std::to_string(cases) + ",\"learned_48x512\":\"" + out + "\",\"first\":\"" +
          pairs_str(full, 3) + "\",\"fnv\":\"" + hex64(hash_vec(slurp(out))) + "\"}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// Strata's rule restated with full sorts and explicit keys (replay_cache_policy.adapt_round).
std::vector<SwapPick> ref_choose(int nl, int ne, const std::vector<float>& u, const std::vector<uint8_t>& res,
                                 const SwapConfig& cfg) {
    std::vector<std::tuple<float, int, int, int, int>> all;   // -gain, layer, rank, in, out
    if (cfg.every <= 0 || cfg.max <= 0) return {};
    for (int l = 0; l < nl; ++l) {
        std::vector<std::pair<float, int>> cand, vict;   // (-u, e), (u, e)
        for (int e = 0; e < ne; ++e) {
            const float v = u[(size_t)l * ne + e];
            if (res[(size_t)l * ne + e]) vict.emplace_back(v, e);
            else if (v >= cfg.min_count) cand.emplace_back(-v, e);
        }
        std::sort(cand.begin(), cand.end());
        std::sort(vict.begin(), vict.end());
        for (size_t i = 0; i < std::min(cand.size(), vict.size()); ++i) {
            const float ci = -cand[i].first, vi = vict[i].first;
            if (!(ci >= vi + cfg.min_gain)) break;
            all.emplace_back(-(ci - vi), l, (int)i, cand[i].second, vict[i].second);
        }
    }
    std::sort(all.begin(), all.end());
    std::vector<SwapPick> out;
    for (size_t i = 0; i < all.size() && (int)i < cfg.max; ++i)
        out.push_back({std::get<1>(all[i]), std::get<3>(all[i]), std::get<4>(all[i]), -std::get<0>(all[i])});
    return out;
}

bool same_picks(const std::vector<SwapPick>& a, const std::vector<SwapPick>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].layer != b[i].layer || a[i].in != b[i].in || a[i].out != b[i].out || a[i].gain != b[i].gain) return false;
    return true;
}

void test_choose(std::string& js) {
    std::printf("[choose] swap policy = Strata's adaptive-tier rule (S1)\n");
    const int before = g_fail;
    SwapConfig cfg;   // every 16, max 96, decay 0.7, gain 1.5, floor 2.0
    {   // floor, pairing, stop at the first pair below the margin
        std::vector<float> u = {0, 1, 3, 2.4f, 1.9f};
        std::vector<uint8_t> r = {1, 1, 0, 0, 0};
        const auto p = choose_swaps(1, 5, u.data(), r.data(), cfg);
        check(p.size() == 1 && p[0].in == 2 && p[0].out == 0 && p[0].gain == 3.0f, "best candidate vs worst resident");
        // The margin boundary: Strata stops on cand < vict + min_gain, so equality swaps.
        std::vector<float> u2 = {1.0f, 2.5f};
        std::vector<uint8_t> r2 = {1, 0};
        const auto q = choose_swaps(1, 2, u2.data(), r2.data(), cfg);
        check(q.size() == 1 && q[0].gain == 1.5f, "candidate exactly min_gain above its victim swaps");
        u2[1] = 2.49f;
        check(choose_swaps(1, 2, u2.data(), r2.data(), cfg).empty(), "candidate below the margin does not");
    }
    {   // cross-layer order by gain, then layer; cap K
        std::vector<float> u = {0, 2, 0, 5, 1, 3};
        std::vector<uint8_t> r = {1, 0, 1, 0, 1, 0};
        auto p = choose_swaps(3, 2, u.data(), r.data(), cfg);
        check(p.size() == 3 && p[0].layer == 1 && p[1].layer == 0 && p[2].layer == 2, "largest gains first, ties by layer");
        SwapConfig one = cfg;
        one.max = 2;
        p = choose_swaps(3, 2, u.data(), r.data(), one);
        check(p.size() == 2 && p[0].layer == 1 && p[1].layer == 0, "at most K swaps");
        one.every = 0;
        check(choose_swaps(3, 2, u.data(), r.data(), one).empty(), "swaps off");
        std::vector<uint8_t> none(6, 0);
        check(choose_swaps(3, 2, u.data(), none.data(), cfg).empty(), "no residents, no swaps");
    }
    std::mt19937_64 rng(4242);
    const float vals[] = {0.0f, 0.49f, 0.7f, 1.0f, 1.5f, 2.0f, 2.1f, 3.0f, 3.5f, 4.9f, 6.0f};
    int cases = 0, picks = 0;
    for (int c = 0; c < 300; ++c, ++cases) {
        const int nl = 1 + (int)(rng() % 5), ne = 1 + (int)(rng() % 40);
        std::vector<float> u((size_t)nl * ne);
        std::vector<uint8_t> r((size_t)nl * ne);
        for (auto& v : u) v = vals[rng() % 11];
        for (auto& v : r) v = (uint8_t)(rng() % 2);
        SwapConfig k = cfg;
        k.max = 1 + (int)(rng() % 10);
        const auto got = choose_swaps(nl, ne, u.data(), r.data(), k);
        picks += (int)got.size();
        if (!same_picks(got, ref_choose(nl, ne, u, r, k))) {
            check(false, "random case " + std::to_string(c) + " differs from the reference rule");
            break;
        }
    }
    js += ",\"choose\":{\"random_cases\":" + std::to_string(cases) + ",\"picks\":" + std::to_string(picks) + "}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

// ------------------------------------------------------------ GPU phases

std::string swap_json(const StoreStats& st) {
    char b[512];
    std::snprintf(b, sizeof b,
                  "{\"committed_tokens\":%" PRIu64 ",\"swap_rounds\":%" PRIu64 ",\"swaps\":%" PRIu64
                  ",\"swap_ram\":%" PRIu64 ",\"swap_reads\":%" PRIu64 ",\"swap_failed\":%" PRIu64
                  ",\"demotions\":%" PRIu64 ",\"vram_hits\":%" PRIu64 ",\"ram_hits\":%" PRIu64 ",\"nvme_misses\":%" PRIu64
                  ",\"vram_digest\":\"%s\"}",
                  st.committed_tokens, st.swap_rounds, st.swaps, st.swap_ram, st.swap_reads, st.swap_failed, st.demotions,
                  st.vram_hits, st.ram_hits, st.nvme_misses, hex64(st.vram_digest).c_str());
    return b;
}

std::string membership(ExpertStore& s) {
    std::string m;
    for (int l = 0; l < kL; ++l)
        for (int e = 0; e < kE; ++e) m += (char)('0' + (s.in_vram(l, e) ? 1 : 0) + (s.in_ram(l, e) ? 2 : 0) + (s.in_profile(l, e) ? 4 : 0));
    return m;
}

// The routing of the swap scenes: class 0 (layers 0 and 3, 8 VRAM and 12 RAM slots).
// After it: VRAM holds (0,0..5) and (3,0..1), usage 1 each except (0,5) = 2 (the refused
// commit's batch); (3,30) used 3 times but evicted from the arena by 14 single-use fillers
// (0,40..53); (0,20), (0,21) used 3 times and in the arena; (0,22) used once.
void swap_setup(Env& env, ExpertStore& s, std::string& src, bool& commit_refused) {
    run_batch(env, s, 0, range_ids(0, 6), {}, "swap-setup", &src);
    run_batch(env, s, 3, {0, 1}, {}, "swap-setup", &src);
    for (int i = 0; i < 3; ++i) run_batch(env, s, 3, {30}, {1}, "swap-setup", &src);
    for (int e = 40; e < 54; ++e) run_batch(env, s, 0, {e}, {1}, "swap-setup", &src);
    for (int i = 0; i < 3; ++i) run_batch(env, s, 0, {20, 21}, {1, 1}, "swap-setup", &src);
    run_batch(env, s, 0, {22}, {1}, "swap-setup", &src);
    s.commit_tokens(3);
    const int32_t five = 5;
    s.begin_layer(0, &five, 1);
    commit_refused = false;
    try { s.commit_tokens(1); } catch (const std::logic_error&) { commit_refused = true; }
    s.wait_all();
    s.end_layer(env.vs);
}

void test_swap_scene(Env& env, std::string& js, const std::string& dir) {
    std::printf("[swap] round at N committed tokens, Strata's picks, bytes, exclusive tiers, learned profile (S2-S4, S6, S7)\n");
    const int before = g_fail;
    Reader rd(ReaderConfig{4, false, {}});
    const int f = rd.open_file(env.sy.path);
    ExpertStoreConfig cfg = env.config(f, 4, 6);
    cfg.swaps.every = 4;
    cfg.swaps.max = 8;
    ExpertStore s(cfg, rd);
    std::string src;
    bool refused = false;
    swap_setup(env, s, src, refused);
    check(refused, "commit_tokens during a batch refused (S6)");
    check(!s.in_ram(3, 30) && !s.in_vram(3, 30) && s.in_ram(0, 20) && s.in_ram(0, 21),
          "setup: (3,30) in neither tier, (0,20) and (0,21) in the arena");
    StoreStats st = s.stats();
    check(st.committed_tokens == 3 && st.swap_rounds == 0, "no round before 4 committed tokens (S2)");
    const uint64_t d0 = st.vram_digest;
    s.commit_tokens(1);
    st = s.stats();
    check(st.swap_rounds == 1 && st.swaps == 3 && st.swap_ram == 2 && st.swap_reads == 1 && st.swap_failed == 0,
          "one round, three swaps: two from the arena, one read from the file");
    check(st.vram_digest != d0, "the round changed VRAM membership at the boundary");
    check(s.in_vram(0, 20) && s.in_vram(0, 21) && s.in_vram(3, 30), "candidates admitted");
    check(!s.in_vram(0, 0) && !s.in_vram(0, 1) && !s.in_vram(3, 0) && s.in_vram(0, 2) && s.in_vram(0, 5) && s.in_vram(3, 1),
          "victims: the least-used residents of each layer, lower id first");
    check(s.in_ram(0, 0) && s.in_ram(0, 1) && s.in_ram(3, 0), "victims demoted into the arena");
    check(!s.in_ram(0, 20) && !s.in_ram(0, 21) && !s.in_ram(3, 30) && exclusive(s), "exclusive tiers after the round (S4)");
    // Learned profile right after the round (S7): VRAM residents by heat, then non-residents by heat, then index.
    const RankedExperts learned = s.learned_profile({});
    RankedExperts want = {{0, 20}, {0, 21}, {3, 30}, {0, 5}, {0, 2}, {0, 3}, {0, 4}, {3, 1}, {0, 0}, {0, 1}, {0, 22}};
    for (int e = 40; e < 54; ++e) want.emplace_back(0, e);
    want.emplace_back(3, 0);
    std::set<std::pair<int, int>> seen(want.begin(), want.end());
    for (int l = 0; l < kL; ++l)
        for (int e = 0; e < kE; ++e)
            if (!seen.count({l, e})) want.emplace_back(l, e);
    check(learned == want, "learned profile order: got " + pairs_str(learned, 12));
    // Written, reloaded, rewritten: identical pairs and bytes; identical store state when loaded.
    std::string err;
    const std::string p1 = dir + "/s8b_learned.bin", p2 = dir + "/s8b_learned_again.bin";
    check(write_expert_profile(p1, kL, kE, learned, err), "write learned: " + err);
    RankedExperts back;
    int64_t slots = 0;
    check(read_expert_profile(p1, kL, kE, back, slots, err) && back == learned && slots == (int64_t)learned.size(),
          "learned profile reads back identically");
    check(write_expert_profile(p2, kL, kE, back, err) && slurp(p1) == slurp(p2), "rewritten bytes identical");
    std::string m1, m2;
    StoreStats l1, l2;
    for (int i = 0; i < 2; ++i) {
        ExpertStore t(env.config(f, 4, 6), rd);
        t.load_profile(i ? back : learned, 50);
        (i ? m2 : m1) = membership(t);
        (i ? l2 : l1) = t.stats();
        std::string tsrc;
        run_batch(env, t, 0, {20, 21}, {1, 1}, "reload-verify", &tsrc);
        run_batch(env, t, 3, {30}, {1}, "reload-verify", &tsrc);
        // class 0's six profile slots hold the six best ranks of layers 0 and 3
        if (i) check(tsrc == "rrr" && t.in_profile(3, 30) && t.in_profile(0, 3) && !t.in_profile(0, 4),
                     "reloaded profile serves its best ranks from the arena (" + tsrc + ")");
    }
    check(m1 == m2 && l1.profile_loaded == l2.profile_loaded && l1.admission_seeded == l2.admission_seeded &&
              l1.profile_loaded == 18,
          "store state after load_profile identical for the learned and the reloaded profile");
    // Bytes after the round (S3): the demoted victim through the CPU lane, swapped-in and demoted
    // experts through the GPU lane, the file-read candidate.
    run_batch(env, s, 3, {0}, {1}, "swap-victim-cpu", &src);
    check(src.back() == 'r', "demoted victim read by the CPU lane from the arena");
    std::string vs;
    run_batch(env, s, 0, {20, 21, 0, 1}, {}, "swap-verify", &vs);
    check(vs == "VVRR", "swapped-in experts are VRAM hits, victims come back from the arena (" + vs + ")");
    run_batch(env, s, 3, {30}, {}, "swap-verify-file", &vs);
    check(vs.back() == 'V', "file-read candidate is a VRAM hit");
    check(exclusive(s), "exclusive after verification");
    js += ",\"swap\":{\"stats\":" + swap_json(s.stats()) + ",\"learned_first\":\"" + pairs_str(learned, 8) +
          "\",\"learned_fnv\":\"" + hex64(hash_vec(slurp(p1))) + "\",\"sources\":\"" + src + vs + "\"}";

    // K = 1: only the largest gain, (0,20) for (0,0).
    {
        ExpertStoreConfig c1 = env.config(f, 4, 6);
        c1.swaps.every = 4;
        c1.swaps.max = 1;
        ExpertStore t(c1, rd);
        std::string tsrc;
        bool r1 = false;
        swap_setup(env, t, tsrc, r1);
        t.commit_tokens(1);
        check(t.stats().swaps == 1 && t.in_vram(0, 20) && !t.in_vram(0, 0) && !t.in_vram(0, 21) && !t.in_vram(3, 30),
              "K = 1: one swap, the first pick");
        std::string kv;
        run_batch(env, t, 0, {20, 21, 0, 1}, {}, "swap-k1", &kv);
        check(kv == "VRRV", "K = 1 sources (" + kv + ")");
    }
    // Cadence (S2): multi-token commits and swaps off.
    {
        ExpertStoreConfig c4 = env.config(f, 4, 6);
        c4.swaps.every = 4;
        ExpertStore t(c4, rd);
        t.commit_tokens(3);
        const uint64_t r0 = t.stats().swap_rounds;
        t.commit_tokens(3);
        const uint64_t r1 = t.stats().swap_rounds;
        t.commit_tokens(9);
        const uint64_t r2 = t.stats().swap_rounds;
        check(r0 == 0 && r1 == 1 && r2 == 3, "rounds at 4, 8, 12 committed tokens (" + std::to_string(r0) + "," +
                                                 std::to_string(r1) + "," + std::to_string(r2) + ")");
        ExpertStoreConfig c0 = env.config(f, 4, 6);
        c0.swaps.every = 0;
        ExpertStore z(c0, rd);
        std::string zs;
        bool rz = false;
        swap_setup(env, z, zs, rz);
        const uint64_t dz = z.stats().vram_digest;
        z.commit_tokens(100);
        check(z.stats().swap_rounds == 0 && z.stats().vram_digest == dz, "swaps off: no rounds");
        js += ",\"cadence\":{\"rounds\":[" + std::to_string(r0) + "," + std::to_string(r1) + "," + std::to_string(r2) + "]}";
    }
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

struct SwapRun {
    std::vector<std::string> vram;   // per batch: V / g (GPU lane, not VRAM) / c (CPU lane)
    std::vector<std::vector<int>> slots;
    std::vector<std::vector<uint64_t>> hashes;
    std::vector<uint64_t> digests;   // after each commit
    StoreStats st;
    double seconds = 0;
};

SwapRun swap_run(Env& env, int threads, int max_delay_us, uint64_t seed, bool noise, int tokens) {
    SwapRun out;
    std::atomic<uint64_t> dseed{seed};
    Reader rd(ReaderConfig{threads, false, [&, max_delay_us](const ReadRequest&) {
                               thread_local std::mt19937 rng((uint32_t)dseed.fetch_add(1));
                               std::this_thread::sleep_for(std::chrono::microseconds(rng() % (uint32_t)max_delay_us));
                           }});
    const int f = rd.open_file(env.sy.path);
    ExpertStoreConfig cfg = env.config(f, 3, 6);   // per class: 6 VRAM, 12 RAM
    cfg.vram_protected_percent = 50;
    cfg.swaps.every = 4;
    cfg.swaps.max = 6;
    ExpertStore s(cfg, rd);
    std::mt19937_64 rng(0x5eed8bull), nrng(seed);
    const auto t0 = Clock::now();
    for (int t = 0; t < tokens; ++t) {
        for (int l = 0; l < kL; ++l) {
            std::vector<int32_t> ids;
            std::set<int32_t> used;
            while (ids.size() < 3) {
                const int32_t e = rng() % 4 ? (int32_t)((l * 5 + rng() % 8) % kE) : (int32_t)(rng() % kE);
                if (used.insert(e).second) ids.push_back(e);
            }
            std::vector<uint8_t> cpu(3);
            for (auto& c : cpu) c = (uint8_t)(rng() % 2);
            std::string src;
            std::vector<int> sl;
            out.hashes.push_back(run_batch(env, s, l, ids, cpu, "swap-i7", &src, &sl));
            for (auto& c : src) c = c == 'V' ? 'V' : (c >= 'a' ? 'c' : 'g');
            out.vram.push_back(src);
            out.slots.push_back(sl);
            if (noise && nrng() % 2) {
                int32_t pf[3];
                for (auto& p : pf) p = (int32_t)(nrng() % kE);
                s.prefetch((l + 1) % kL, pf, 3);
            }
        }
        s.commit_tokens(1);
        out.digests.push_back(s.stats().vram_digest);
    }
    s.drain_reads();
    out.seconds = secs_since(t0);
    out.st = s.stats();
    check(exclusive(s), "exclusive after the swap stress");
    return out;
}

void test_swap_i7(Env& env, std::string& js) {
    std::printf("[swap_i7] same routing, different reader timing and prefetch traffic: identical VRAM decisions (S5)\n");
    const int before = g_fail;
    const int tokens = 60;
    const SwapRun a = swap_run(env, 6, 1500, 1, false, tokens);
    const SwapRun b = swap_run(env, 2, 300, 999, true, tokens);
    int first = -1;
    for (size_t i = 0; i < a.vram.size() && first < 0; ++i)
        if (a.vram[i] != b.vram[i] || a.slots[i] != b.slots[i]) first = (int)i;
    check(first < 0, "VRAM hits and slots identical per batch (first difference at batch " + std::to_string(first) + ")");
    check(a.digests == b.digests, "VRAM digest identical after every commit");
    check(a.hashes == b.hashes, "I4: per-batch hashes identical");
    check(a.st.swap_rounds == (uint64_t)tokens / 4 && a.st.swaps == b.st.swaps && a.st.swaps > 0, "swaps happened, same count");
    check(a.st.swap_ram + b.st.swap_ram > 0 && a.st.swap_reads + b.st.swap_reads > 0,
          "both swap sources exercised (arena and file)");
    std::printf("  run A %.1f s %s\n  run B %.1f s %s\n", a.seconds, swap_json(a.st).c_str(), b.seconds,
                swap_json(b.st).c_str());
    js += ",\"swap_i7\":{\"tokens\":" + std::to_string(tokens) + ",\"identical\":" +
          (first < 0 && a.digests == b.digests ? "true" : "false") + ",\"run_a\":" + swap_json(a.st) +
          ",\"run_b\":" + swap_json(b.st) + ",\"seconds\":[" + std::to_string(a.seconds) + "," +
          std::to_string(b.seconds) + "]}";
    std::printf("  %s\n", g_fail == before ? "PASS" : "FAIL");
}

} // namespace

int main(int argc, char** argv) {
    std::string dir, log, strata;
    if (const char* d = std::getenv("MOE_STORE_DIR")) dir = d;
    else if (const char* t = std::getenv("TMPDIR")) dir = t;
    else dir = "/var/tmp";
    if (const char* l = std::getenv("MOE_PROFILE_LOG")) log = l;
    if (const char* p = std::getenv("STRATA_PROFILE")) strata = p;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dir") dir = argv[++i];
        else if (a == "--log") log = argv[++i];
        else if (a == "--strata") strata = argv[++i];
    }
    if (log.empty()) log = dir + "/moe_profile_log.json";
    std::string js = "{\"test\":\"test_moe_profile\"";
    const auto t0 = Clock::now();
    bool gpu = false;
    try {
        test_strata(strata, dir, js);
        test_malformed(dir, js);
        test_atomic(dir, js);
        test_rank(dir, js);
        test_choose(js);
        int ndev = 0;
        gpu = cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0;
        if (!gpu) {
            std::puts("SKIP: no GPU visible, store swap phases not run");
            js += ",\"gpu\":false";
        } else {
            cuda_ok(cudaSetDevice(0), "set device");
            syscall(SYS_ioprio_set, 1 /*IOPRIO_WHO_PROCESS*/, 0, 3 << 13 /*IDLE*/);
            Env env;
            env.sy = make_layout(dir);
            if (!synth_create(env.sy)) throw std::runtime_error("cannot create the synthetic file");
            cuda_ok(cudaMallocHost((void**)&env.check_host, kMaxSlot), "pinned check buffer");
            cuda_ok(cudaStreamCreateWithFlags(&env.vs, cudaStreamNonBlocking), "verify stream");
            js += ",\"gpu\":true,\"file\":\"" + env.sy.path + "\"";
            test_swap_scene(env, js, dir);
            test_swap_i7(env, js);
            cuda_ok(cudaFreeHost(env.check_host), "free");
            cuda_ok(cudaStreamDestroy(env.vs), "destroy");
        }
    } catch (const std::exception& e) {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    js += ",\"seconds\":" + std::to_string(secs_since(t0)) + ",\"failures\":[";
    for (size_t i = 0; i < g_failures.size(); ++i) {
        std::string f = g_failures[i];
        for (auto& c : f) if (c == '"' || c == '\\') c = '\'';
        js += (i ? ",\"" : "\"") + f + "\"";
    }
    js += std::string("],\"result\":\"") + (g_fail ? "FAIL" : gpu ? "PASS" : "SKIP") + "\"}\n";
    if (FILE* fo = std::fopen(log.c_str(), "w")) {
        std::fputs(js.c_str(), fo);
        std::fclose(fo);
        std::printf("log: %s\n", log.c_str());
    }
    std::printf("%s: %d failure(s) in %.1f s\n", g_fail ? "FAIL" : gpu ? "PASS" : "SKIP (host phases passed)", g_fail,
                secs_since(t0));
    return g_fail ? 1 : gpu ? 0 : 77;
}

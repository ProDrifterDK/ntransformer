// Miss split rule test (DESIGN-v2b 4.3, 9, task S7). Pure functions, no GPU, no files.
//
// Failure modes this test is written against:
//  F1  k(R) wrong: endpoint, slope, or the k_rule switch (Strata's pcie_share_rule_test values).
//  F2  share rounding or clamp wrong: not 0.05 steps, below 0.10, above the ceiling.
//  F3  shares differ from the ones Strata printed on this box for the same link and pool rate
//      (the 12 "PCIe share:" lines of strata-data/runs/*.engine.log) or from its documented test.
//  F4  parsing: Q4X_MISS_SPLIT unset/empty must be `hybrid` and Q4X_MISS_SHARE unset/empty `fixed`;
//      a bad split (incl. the v2b-only values fixed/auto/<x>) or share (out of 0..1, trailing junk,
//      NaN) must be refused, in every split mode, never silently mapped to some mode or share.
//  F5  start share per mode wrong: gpu must send every miss to PCIe, cpu none, whatever the share
//      setting; hybrid <x> exactly x.
//  F11 the default is not exact and repeatable (not hybrid fixed), or a mode other than hybrid
//      auto is reported as not repeatable (or the reverse); two modes print the same name.
//  F6  PCIe count from the share is not Strata's 256ths rule ((n * round(s * 256)) >> 8).
//  F7  assignment not stable: depends on the input order, or does not give PCIe the most-routed
//      misses (count desc, then expert id asc), or changes between two identical calls (I7).
//  F8  refinement outside hybrid auto changes the share (breaks repeatability, I7); cpu or gpu with
//      Q4X_MISS_SHARE=auto must not refine.
//  F9  auto refinement cadence wrong: not 48/96/96 windows, not at most 3 updates, moves on fewer
//      than 300 jobs, moves by less than one 0.05 step, or never gives up when nothing misses.
//  F10 the SSD-landed lane choice by projected finish leaks into exact modes.

#include "moe/miss_split.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
static bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

using namespace nt::moe;

static void check_rule() {
    // F1: Strata pcie_share_rule_test.cpp
    CHECK(near(pool_k(30.0, true), 1.85));
    CHECK(near(pool_k(65.0, true), 1.85));
    CHECK(near(pool_k(10.3, true), 0.8));
    CHECK(near(pool_k(12.0, true), 0.8));
    CHECK(near(pool_k(21.0, true), 0.8 + 9.0 / 18.0 * 1.05));
    CHECK(near(pool_k(5.0, false), 1.85));
    // F3: Strata's documented shares (RTX PRO 6000 box and its weak-pool cases)
    CHECK(near(pcie_share_for(56.1, 61.2, kShareCeilingShipped, false), 0.35));
    CHECK(near(pcie_share_for(56.1, 61.2, kShareCeilingDiscrete, true), 0.35));
    CHECK(near(pcie_share_for(56.3, 10.3, kShareCeilingShipped, false), 0.60));
    CHECK(near(pcie_share_for(56.3, 10.3, kShareCeilingDiscrete, true), 0.85));
    CHECK(near(pcie_share_for(56.2, 8.0, kShareCeilingDiscrete, true), 0.90));
    CHECK(near(pcie_share_for(56.0, 22.3, kShareCeilingDiscrete, true), 0.65));
    for (double link = 4.0; link <= 64.0; link += 0.5)
        for (double r = 30.0; r <= 120.0; r += 0.5)
            CHECK(near(pcie_share_for(link, r, kShareCeilingShipped, false),
                       pcie_share_for(link, r, kShareCeilingDiscrete, true)));
    // F3: every distinct "PCIe share:" line Strata printed on Box A (IQ2_XS and Q8_0 runs):
    // {link GB/s, pool GB/s of expert bytes, pcie_frac}
    const double boxa[][3] = {
        {14.5, 44.2, 0.15}, {14.5, 44.1, 0.15}, {14.5, 43.3, 0.15}, {14.5, 40.9, 0.15},
        {14.4, 20.7, 0.35}, {14.5, 20.2, 0.35}, {14.5, 20.3, 0.35}, {14.5, 20.0, 0.35},
        {14.5, 19.1, 0.40}, {14.4, 19.0, 0.40}, {14.5, 18.5, 0.40}, {14.5, 17.1, 0.45},
    };
    for (const auto& b : boxa) CHECK(near(pcie_share_for(b[0], b[1]), b[2]));
    // F3: the fixed shares docs/QWEN4EXP.md gives for our probe runs (H2D 14.42-14.44, Q8_0
    // R 49.07-55.82, IQ2_XS pairs at Strata's 19.55). Q8_0 sits next to the 0.125 rounding edge,
    // R = 7 link / 1.85 (54.6 GB/s here): the fastest run rounds down to 0.10.
    for (double link : {14.42, 14.43, 14.44}) {
        for (double r : {49.07, 50.66, 54.19, 54.53}) CHECK(near(pcie_share_for(link, r), 0.15));
        CHECK(near(pcie_share_for(link, 55.82), 0.10));
        CHECK(near(pcie_share_for(link, 19.55), 0.35));
    }
    // F2: ceiling, floor, 0.05 steps
    CHECK(near(pcie_share_for(56.0, 0.5), 0.95));
    CHECK(near(pcie_share_for(1.0, 200.0), 0.10));
    for (double r = 1.0; r <= 100.0; r += 1.0) {
        const double s = pcie_share_for(50.0, r);
        CHECK(s >= 0.10 - 1e-9 && s <= 0.95 + 1e-9 && near(std::round(s * 20.0) / 20.0, s));
    }
}

static SplitConfig cfg(SplitMode m, ShareMode s, double share = -1.0) {
    SplitConfig c;
    c.mode = m;
    c.share_mode = s;
    c.share = share;
    return c;
}

static bool parsed(const char* split, const char* share, SplitMode m, ShareMode s, double v = -1.0) {
    SplitConfig c;
    c.mode = SplitMode::Cpu;   // not the default, so a parse that forgets to set a field shows
    c.share_mode = ShareMode::Given;
    c.share = 0.77;
    return parse_miss_split(split, share, &c) && c.mode == m && c.share_mode == s && near(c.share, v);
}

static void check_parse() {
    using M = SplitMode;
    using S = ShareMode;
    // F4, F11: the default is hybrid fixed
    CHECK(parsed(nullptr, nullptr, M::Hybrid, S::Fixed));
    CHECK(parsed("", "", M::Hybrid, S::Fixed));
    CHECK(parsed("hybrid", "fixed", M::Hybrid, S::Fixed));
    CHECK(parsed("hybrid", "auto", M::Hybrid, S::Auto));
    CHECK(parsed(nullptr, "auto", M::Hybrid, S::Auto));
    CHECK(parsed("gpu", nullptr, M::Gpu, S::Fixed));
    CHECK(parsed("cpu", nullptr, M::Cpu, S::Fixed));
    CHECK(parsed("cpu", "auto", M::Cpu, S::Auto));
    CHECK(parsed("hybrid", "0.3", M::Hybrid, S::Given, 0.3));
    CHECK(parsed("hybrid", "0", M::Hybrid, S::Given, 0.0));
    CHECK(parsed("hybrid", "1", M::Hybrid, S::Given, 1.0));
    CHECK(parsed("gpu", "0.25", M::Gpu, S::Given, 0.25));
    // F4: refused values leave the config untouched
    const char* bad_split[] = {"fixed", "auto", "0.3", "1", "Hybrid", "CPU", " gpu", "gpu ", "hybrid,auto", "none"};
    for (const char* b : bad_split) {
        SplitConfig d = cfg(M::Gpu, S::Given, 0.6);
        CHECK(!parse_miss_split(b, nullptr, &d));
        CHECK(d.mode == M::Gpu && d.share_mode == S::Given && near(d.share, 0.6));
    }
    const char* bad_share[] = {"1.5", "-0.1", "0.3x", "abc", "nan", "inf", "Fixed", " 0.3", "0.3 ", "hybrid", "cpu"};
    for (const char* split : {"hybrid", "gpu", "cpu"})
        for (const char* b : bad_share) {
            SplitConfig d = cfg(M::Gpu, S::Given, 0.6);
            CHECK(!parse_miss_split(split, b, &d));
            CHECK(d.mode == M::Gpu && d.share_mode == S::Given && near(d.share, 0.6));
        }
    // F11: only hybrid auto is not repeatable; names are distinct
    SplitConfig def;
    CHECK(def.mode == M::Hybrid && def.share_mode == S::Fixed && repeatable(def));
    CHECK(!repeatable(cfg(M::Hybrid, S::Auto)));
    for (M m : {M::Cpu, M::Gpu})
        for (S s : {S::Fixed, S::Auto, S::Given}) CHECK(repeatable(cfg(m, s, 0.5)));
    CHECK(repeatable(cfg(M::Hybrid, S::Given, 0.5)));
    const SplitConfig all[] = {cfg(M::Cpu, S::Fixed), cfg(M::Gpu, S::Fixed), cfg(M::Hybrid, S::Fixed),
                               cfg(M::Hybrid, S::Auto), cfg(M::Hybrid, S::Given, 0.5)};
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j) CHECK(std::strcmp(split_name(all[i]), split_name(all[j])) != 0);
    CHECK(std::strcmp(split_name(def), "hybrid fixed") == 0);
    CHECK(near(start_share(cfg(M::Hybrid, S::Fixed), 14.5, 20.2), 0.35));
    CHECK(near(start_share(cfg(M::Hybrid, S::Auto), 14.5, 44.2), 0.15));
    // F5: cpu and gpu ignore every share setting
    for (S s : {S::Fixed, S::Auto, S::Given}) {
        CHECK(near(start_share(cfg(M::Gpu, s, 0.3), 14.5, 20.2), 1.0));
        CHECK(near(start_share(cfg(M::Cpu, s, 0.3), 14.5, 20.2), 0.0));
    }
    CHECK(near(start_share(cfg(M::Hybrid, S::Given, 0.3), 14.5, 20.2), 0.3));
    // Fixed with no measured pool rate: nothing to balance against, everything over PCIe.
    CHECK(near(start_share(cfg(M::Hybrid, S::Fixed), 14.5, 0.0), 1.0));
}

static void check_count_and_assign() {
    // F6: Strata's 256ths
    CHECK(share_num(0.35) == 90 && share_num(0.0) == 0 && share_num(1.0) == 256 && share_num(0.15) == 38);
    CHECK(pcie_count(10, 0.35) == 3);    // 900 >> 8
    CHECK(pcie_count(3, 0.35) == 1);     // 270 >> 8
    CHECK(pcie_count(2, 0.35) == 0);     // 180 >> 8
    CHECK(pcie_count(7, 1.0) == 7 && pcie_count(7, 0.0) == 0);
    for (int n = 0; n <= 64; ++n)
        for (int s = 0; s <= 20; ++s) {
            const int m = pcie_count(n, s / 20.0);
            CHECK(m >= 0 && m <= n);
        }

    // F7: stable order and PCIe = leading (most routed) part
    std::vector<MissExpert> ref = {{40, 1}, {7, 3}, {300, 2}, {12, 3}, {5, 1}, {511, 1}, {99, 2}};
    std::vector<MissExpert> a = ref;
    const int m = split_misses(a.data(), (int) a.size(), 0.45);
    CHECK(m == pcie_count(7, 0.45));
    const int want_ids[] = {7, 12, 99, 300, 5, 40, 511};
    for (int i = 0; i < 7; ++i) CHECK(a[i].id == want_ids[i]);
    std::mt19937 rng(1234);
    for (int t = 0; t < 200; ++t) {
        std::vector<MissExpert> b = ref;
        std::shuffle(b.begin(), b.end(), rng);
        const int mb = split_misses(b.data(), (int) b.size(), 0.45);
        CHECK(mb == m);
        for (int i = 0; i < 7; ++i) CHECK(b[i].id == a[i].id && b[i].count == a[i].count);
    }
    // a random routing: two calls on the same set give the same split, lanes are a partition
    std::uniform_int_distribution<int> eid(0, 511), cnt(1, 4);
    for (int t = 0; t < 100; ++t) {
        std::vector<MissExpert> r;
        for (int i = 0; i < 40; ++i) {
            const int id = eid(rng);
            if (std::none_of(r.begin(), r.end(), [&](const MissExpert& e) { return e.id == id; }))
                r.push_back({id, cnt(rng)});
        }
        std::vector<MissExpert> r2 = r;
        std::reverse(r2.begin(), r2.end());
        const int m1 = split_misses(r.data(), (int) r.size(), 0.35);
        const int m2 = split_misses(r2.data(), (int) r2.size(), 0.35);
        CHECK(m1 == m2);
        for (size_t i = 0; i < r.size(); ++i) CHECK(r[i].id == r2[i].id);
        for (size_t i = 1; i < r.size(); ++i)
            CHECK(r[i - 1].count > r[i].count || (r[i - 1].count == r[i].count && r[i - 1].id < r[i].id));
    }
    // gpu / cpu modes as shares
    std::vector<MissExpert> g = ref;
    CHECK(split_misses(g.data(), (int) g.size(), 1.0) == 7);
    CHECK(split_misses(g.data(), (int) g.size(), 0.0) == 0);
    CHECK(split_misses(nullptr, 0, 0.5) == 0);
}

// Feeds n windows to the refiner with `jobs_per_win` missed experts each taking `us_per_job`.
static void feed(ShareRefiner& r, int n, int jobs_per_win, double us_per_job, double& cur,
                 int* changes, int* change_at) {
    for (int w = 0; w < n; ++w) {
        r.ms_run += jobs_per_win * us_per_job / 1000.0;
        r.jobs += jobs_per_win;
        const double f = r.window(cur);
        if (f >= 0.0) {
            cur = f;
            if (change_at != nullptr && *changes < 8) change_at[*changes] = w;
            ++*changes;
        }
    }
}

static void check_refiner() {
    const double blob = 1.4336e6;   // IQ2_XS mean expert bytes: 71 us per expert -> 20.2 GB/s
    const SplitConfig hauto = cfg(SplitMode::Hybrid, ShareMode::Auto);
    // F8: every repeatable mode never moves, including cpu/gpu with Q4X_MISS_SHARE=auto
    const SplitConfig exact[] = {cfg(SplitMode::Hybrid, ShareMode::Fixed), cfg(SplitMode::Hybrid, ShareMode::Given, 0.11),
                                 cfg(SplitMode::Gpu, ShareMode::Auto), cfg(SplitMode::Cpu, ShareMode::Auto),
                                 cfg(SplitMode::Gpu, ShareMode::Fixed), cfg(SplitMode::Cpu, ShareMode::Fixed)};
    for (const SplitConfig& md : exact) {
        ShareRefiner r = make_refiner(md, 14.5, blob);
        double cur = 0.11;
        int changes = 0;
        feed(r, 3000, 10, 71.0, cur, &changes, nullptr);
        CHECK(changes == 0 && near(cur, 0.11));
    }
    // F9: auto: first update after 48 windows, at Strata's Box A reading (71 us -> 0.35)
    {
        ShareRefiner r = make_refiner(hauto, 14.5, blob);
        double cur = 0.11;
        int changes = 0, at[8] = {};
        feed(r, 48, 10, 71.0, cur, &changes, at);
        CHECK(changes == 1 && at[0] == 47 && near(cur, 0.35));
        // the pool slows to 84 us (17.1 GB/s): second update 96 windows later -> 0.45
        feed(r, 95, 10, 84.0, cur, &changes, at);
        CHECK(changes == 1);
        feed(r, 1, 10, 84.0, cur, &changes, at);
        CHECK(changes == 2 && near(cur, 0.45));
        // third reading at the same speed: within 0.025 of the share, no change, but it counts
        feed(r, 96, 10, 84.0, cur, &changes, at);
        CHECK(changes == 2 && !r.on);
        // no more updates after the third reading, whatever the pool does
        feed(r, 1000, 10, 20.0, cur, &changes, at);
        CHECK(changes == 2 && near(cur, 0.45));
    }
    // F9: fewer than 300 jobs per reading: keep looking, give up after 2000 windows
    {
        ShareRefiner r = make_refiner(hauto, 14.5, blob);
        double cur = 0.11;
        int changes = 0;
        feed(r, 1999, 0, 71.0, cur, &changes, nullptr);
        CHECK(r.on && changes == 0);
        feed(r, 1, 0, 71.0, cur, &changes, nullptr);
        CHECK(!r.on && changes == 0);
    }
    {
        // 299 jobs over the first 48 windows: no reading yet; the 49th window brings it to 305
        ShareRefiner r = make_refiner(hauto, 14.5, blob);
        double cur = 0.11;
        int changes = 0;
        for (int w = 0; w < 48; ++w) {
            const int j = w < 47 ? 6 : 17;
            r.ms_run += j * 0.071;
            r.jobs += j;
            const double f = r.window(cur);
            if (f >= 0) { cur = f; ++changes; }
        }
        CHECK(r.jobs == 299 && changes == 0);
        feed(r, 1, 6, 71.0, cur, &changes, nullptr);
        CHECK(changes == 1 && near(cur, 0.35));
    }
}

static void check_landed() {
    // F10: repeatable modes keep the planned lane (cpu/gpu even with share auto); hybrid auto picks
    // the earlier projected finish
    for (SplitMode m : {SplitMode::Hybrid, SplitMode::Gpu, SplitMode::Cpu})
        for (ShareMode s : {ShareMode::Fixed, ShareMode::Auto, ShareMode::Given}) {
            const SplitConfig c = cfg(m, s, 0.5);
            if (!repeatable(c)) continue;
            CHECK(landed_on_cpu(true, c, 9.0, 1.0));
            CHECK(!landed_on_cpu(false, c, 1.0, 9.0));
        }
    const SplitConfig hauto = cfg(SplitMode::Hybrid, ShareMode::Auto);
    CHECK(!landed_on_cpu(true, hauto, 9.0, 1.0));
    CHECK(landed_on_cpu(false, hauto, 1.0, 9.0));
    CHECK(landed_on_cpu(true, hauto, 2.0, 2.0));   // tie keeps the plan
    CHECK(!landed_on_cpu(false, hauto, 2.0, 2.0));
}

int main() {
    check_rule();
    check_parse();
    check_count_and_assign();
    check_refiner();
    check_landed();
    if (fails != 0) {
        std::printf("test_moe_split: %d FAIL\n", fails);
        return 1;
    }
    std::printf("test_moe_split: ok\n");
    return 0;
}

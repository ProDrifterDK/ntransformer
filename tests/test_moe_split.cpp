// Miss split rule test (DESIGN-v2b 4.3, 9, task S7). Pure functions, no GPU, no files.
//
// Failure modes this test is written against:
//  F1  k(R) wrong: endpoint, slope, or the k_rule switch (Strata's pcie_share_rule_test values).
//  F2  share rounding or clamp wrong: not 0.05 steps, below 0.10, above the ceiling.
//  F3  shares differ from the ones Strata printed on this box for the same link and pool rate
//      (the 12 "PCIe share:" lines of strata-data/runs/*.engine.log) or from its documented test.
//  F4  Q4X_MISS_SPLIT parsing: unset/empty must be `fixed`; a bad value (out of 0..1, trailing
//      junk, NaN) must be refused, never silently mapped to some share.
//  F5  start share per mode wrong: gpu must send every miss to PCIe, cpu none, <x> exactly x.
//  F6  PCIe count from the share is not Strata's 256ths rule ((n * round(s * 256)) >> 8).
//  F7  assignment not stable: depends on the input order, or does not give PCIe the most-routed
//      misses (count desc, then expert id asc), or changes between two identical calls (I7).
//  F8  refinement in a non-auto mode changes the share (breaks `fixed` repeatability, I7).
//  F9  auto refinement cadence wrong: not 48/96/96 windows, not at most 3 updates, moves on fewer
//      than 300 jobs, moves by less than one 0.05 step, or never gives up when nothing misses.
//  F10 the SSD-landed lane choice by projected finish leaks into exact modes.

#include "moe/miss_split.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
    // F2: ceiling, floor, 0.05 steps
    CHECK(near(pcie_share_for(56.0, 0.5), 0.95));
    CHECK(near(pcie_share_for(1.0, 200.0), 0.10));
    for (double r = 1.0; r <= 100.0; r += 1.0) {
        const double s = pcie_share_for(50.0, r);
        CHECK(s >= 0.10 - 1e-9 && s <= 0.95 + 1e-9 && near(std::round(s * 20.0) / 20.0, s));
    }
}

static void check_parse() {
    SplitConfig c;
    // F4
    CHECK(parse_miss_split(nullptr, &c) && c.mode == SplitMode::Fixed);
    CHECK(parse_miss_split("", &c) && c.mode == SplitMode::Fixed);
    CHECK(parse_miss_split("fixed", &c) && c.mode == SplitMode::Fixed);
    CHECK(parse_miss_split("auto", &c) && c.mode == SplitMode::Auto);
    CHECK(parse_miss_split("gpu", &c) && c.mode == SplitMode::Gpu);
    CHECK(parse_miss_split("cpu", &c) && c.mode == SplitMode::Cpu);
    CHECK(parse_miss_split("0.3", &c) && c.mode == SplitMode::Share && near(c.share, 0.3));
    CHECK(parse_miss_split("0", &c) && c.mode == SplitMode::Share && near(c.share, 0.0));
    CHECK(parse_miss_split("1", &c) && c.mode == SplitMode::Share && near(c.share, 1.0));
    const char* bad[] = {"1.5", "-0.1", "0.3x", "abc", "nan", "inf", "Fixed", " 0.3", "0.3 "};
    for (const char* b : bad) {
        SplitConfig d;
        CHECK(!parse_miss_split(b, &d));
    }
    CHECK(near(start_share({SplitMode::Fixed, -1}, 14.5, 20.2), 0.35));
    CHECK(near(start_share({SplitMode::Auto, -1}, 14.5, 44.2), 0.15));
    // F5
    CHECK(near(start_share({SplitMode::Gpu, -1}, 14.5, 20.2), 1.0));
    CHECK(near(start_share({SplitMode::Cpu, -1}, 14.5, 20.2), 0.0));
    CHECK(near(start_share({SplitMode::Share, 0.3}, 14.5, 20.2), 0.3));
    // Fixed with no measured pool rate: nothing to balance against, everything over PCIe.
    CHECK(near(start_share({SplitMode::Fixed, -1}, 14.5, 0.0), 1.0));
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
    // F8: exact modes never move
    for (SplitMode md : {SplitMode::Fixed, SplitMode::Share, SplitMode::Gpu, SplitMode::Cpu}) {
        ShareRefiner r = make_refiner(md, 14.5, blob);
        double cur = 0.11;
        int changes = 0;
        feed(r, 3000, 10, 71.0, cur, &changes, nullptr);
        CHECK(changes == 0 && near(cur, 0.11));
    }
    // F9: auto: first update after 48 windows, at Strata's Box A reading (71 us -> 0.35)
    {
        ShareRefiner r = make_refiner(SplitMode::Auto, 14.5, blob);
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
        ShareRefiner r = make_refiner(SplitMode::Auto, 14.5, blob);
        double cur = 0.11;
        int changes = 0;
        feed(r, 1999, 0, 71.0, cur, &changes, nullptr);
        CHECK(r.on && changes == 0);
        feed(r, 1, 0, 71.0, cur, &changes, nullptr);
        CHECK(!r.on && changes == 0);
    }
    {
        // 299 jobs over the first 48 windows: no reading yet; the 49th window brings it to 305
        ShareRefiner r = make_refiner(SplitMode::Auto, 14.5, blob);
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
    // F10: exact modes keep the planned lane; auto picks the earlier projected finish
    for (SplitMode md : {SplitMode::Fixed, SplitMode::Share, SplitMode::Gpu, SplitMode::Cpu}) {
        CHECK(landed_on_cpu(true, md, 9.0, 1.0));
        CHECK(!landed_on_cpu(false, md, 1.0, 9.0));
    }
    CHECK(!landed_on_cpu(true, SplitMode::Auto, 9.0, 1.0));
    CHECK(landed_on_cpu(false, SplitMode::Auto, 1.0, 9.0));
    CHECK(landed_on_cpu(true, SplitMode::Auto, 2.0, 2.0));   // tie keeps the plan
    CHECK(!landed_on_cpu(false, SplitMode::Auto, 2.0, 2.0));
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

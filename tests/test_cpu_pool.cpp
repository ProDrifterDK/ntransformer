// CPU pool and CPU miss lane test (DESIGN-v2b 4.1, 4.4, 9 task S5). Owner: S5.
//
// Failure modes, then the checks that catch them:
//   F1  an index is skipped or runs twice (claim race, grain edge)        P1 exactly-once over n x workers x grain x spin
//   F2  run() returns before every worker is done (join race)              P1 counts read right after return; P2 slow items
//   F3  lost wakeup between park and dispatch, or at the join (hang)       P3 alternating parked/spinning runs, watchdog
//   F4  a nested run() deadlocks                                           P4
//   F5  the destructor hangs with parked or spinning workers               P5 create/destroy loop, watchdog
//   F6  a worker is unpinned, shares a physical core, or sits on the core
//       left to the caller                                                  P6 affinity read inside the work items
//   F7  an idle pool keeps spinning                                         P7 process CPU time over 0.5 s idle < 0.1 core
//   F8  the physical-core rule gives a wrong count, or Q4X_CPU_WORKERS is
//       ignored or trusted when invalid                                     P8 against S1's probe and sysfs siblings
//   F9  expert outputs depend on the worker count or the token grouping     E1 1..12 threads, three groupings, bitwise
//   F10 expert assembly is wrong (offsets, token map, gate/up order,
//       quantizer, swiglu argument order)                                   E2 serial scalar reference (bitwise), E3 f64
//   F11 the swiglu emulation differs from ggml's intrinsics or the oracle   E4 copied intrinsics (when the build has the ISA)
//                                                                              and the oracle binary's golden hash
//   F12 bad input is accepted                                               E5 throws
//
// --bench [--workers N] [--seconds S] [--no-pin]: CPU lane rates (Q8_0, the ISTA IQ2_XS mix) and dispatch + join per layer.
// Exit 0 pass, 1 fail.

#include "core/cpu_pool.h"
#include "moe/cpu_experts.h"
#include "platform/hw_probe.h"
#include "quant/cpu/quant_cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace {

using nt::CpuPool;
using nt::CpuPoolOptions;
using nt::quant::QType;
using Clock = std::chrono::steady_clock;

int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

double process_cpu_s() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double) ts.tv_sec + ts.tv_nsec * 1e-9;
}

// Aborts the process with FAIL if a section does not finish in time (F3, F5 hangs).
class Watchdog {
public:
    Watchdog(const char* what, int seconds) : what_(what), th_([this, seconds] {
        std::unique_lock<std::mutex> lk(m_);
        if (!cv_.wait_for(lk, std::chrono::seconds(seconds), [&] { return done_; })) {
            std::printf("FAIL: %s did not finish in %d s (hang)\n", what_, seconds);
            std::fflush(stdout);
            _exit(1);
        }
    }) {}
    ~Watchdog() {
        {
            std::lock_guard<std::mutex> lk(m_);
            done_ = true;
        }
        cv_.notify_all();
        th_.join();
    }

private:
    const char* what_;
    std::mutex m_;
    std::condition_variable cv_;
    bool done_ = false;
    std::thread th_;
};

struct Rng {   // splitmix64
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    int range(int lo, int hi) { return lo + (int) (next() % (uint64_t) (hi - lo + 1)); }
};

uint64_t fnv(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

// ------------------------------------------------------------------------------------- topology

// "0,6" / "0-1" / "3"
std::set<int> read_cpu_list(const std::string& path) {
    std::set<int> out;
    std::ifstream f(path);
    std::string s;
    if (!(f >> s)) return out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string part = s.substr(i, j - i);
        const size_t dash = part.find('-');
        if (dash == std::string::npos) out.insert(std::atoi(part.c_str()));
        else for (int c = std::atoi(part.substr(0, dash).c_str()); c <= std::atoi(part.substr(dash + 1).c_str()); ++c) out.insert(c);
        i = j + 1;
    }
    return out;
}

std::set<int> siblings_of(int cpu) {
    return read_cpu_list("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
}

int this_thread_single_cpu() {   // the only CPU of this thread's affinity mask, or -1
    cpu_set_t s;
    CPU_ZERO(&s);
    if (pthread_getaffinity_np(pthread_self(), sizeof s, &s) != 0) return -1;
    if (CPU_COUNT(&s) != 1) return -1;
    for (int i = 0; i < CPU_SETSIZE; ++i)
        if (CPU_ISSET(i, &s)) return i;
    return -1;
}

// ------------------------------------------------------------------------------------- pool checks

void p1_exactly_once() {
    Watchdog wd("P1", 120);
    for (int workers : {0, 1, 3, 11}) {
        for (int spin : {0, 300}) {
            for (int64_t grain : {(int64_t) 0, (int64_t) 1, (int64_t) 7}) {
                CpuPoolOptions o;
                o.workers = workers;
                o.spin_us = spin;
                o.grain = grain;
                CpuPool pool(o);
                for (int n : {0, 1, 2, 5, 31, 64, 65, 257, 4099}) {
                    std::vector<std::atomic<int>> v(n);
                    for (auto& a : v) a.store(0);
                    pool.run(n, [&](int64_t i) { v[i].fetch_add(1, std::memory_order_relaxed); });
                    bool ok = true;
                    for (auto& a : v) ok &= a.load(std::memory_order_relaxed) == 1;
                    check(ok, "P1 exactly-once: workers " + std::to_string(workers) + " spin " + std::to_string(spin) +
                                  " grain " + std::to_string(grain) + " n " + std::to_string(n));
                }
            }
        }
    }
}

void p2_slow_items() {
    Watchdog wd("P2", 60);
    for (int spin : {0, 300}) {
        CpuPoolOptions o;
        o.workers = 5;
        o.spin_us = spin;
        o.grain = 1;
        CpuPool pool(o);
        for (int rep = 0; rep < 20; ++rep) {
            const int n = 13 + rep;
            std::vector<std::atomic<int>> v(n);
            for (auto& a : v) a.store(0);
            pool.run(n, [&](int64_t i) {
                std::this_thread::sleep_for(std::chrono::microseconds(50 * (i % 7)));
                v[i].store(1, std::memory_order_relaxed);
            });
            int done = 0;
            for (auto& a : v) done += a.load(std::memory_order_relaxed);
            check(done == n, "P2 run returned before slow items finished (spin " + std::to_string(spin) + ")");
        }
    }
}

void p3_park_wakeup() {
    Watchdog wd("P3", 120);
    for (int spin : {0, 200}) {
        CpuPoolOptions o;
        o.workers = 7;
        o.spin_us = spin;
        CpuPool pool(o);
        std::atomic<int64_t> sum{0};
        int64_t want = 0;
        Rng rng(11 + spin);
        for (int rep = 0; rep < 3000; ++rep) {
            const int n = rng.range(2, 40);
            pool.run(n, [&](int64_t i) { sum.fetch_add(i + 1, std::memory_order_relaxed); });
            want += (int64_t) n * (n + 1) / 2;
            // every 8th run lets the workers pass the spin budget and park
            if (rep % 8 == 7) std::this_thread::sleep_for(std::chrono::microseconds(spin + 300));
        }
        check(sum.load() == want, "P3 lost or repeated work across park/unpark (spin " + std::to_string(spin) + ")");
    }
}

void p4_nested() {
    Watchdog wd("P4", 60);
    CpuPoolOptions o;
    o.workers = 4;
    o.spin_us = 100;
    CpuPool pool(o);
    std::vector<int> cells(257 * 17, 0);
    pool.run(257, [&](int64_t outer) {
        pool.run(17, [&](int64_t inner) { ++cells[outer * 17 + inner]; });
    });
    bool ok = true;
    for (int c : cells) ok &= c == 1;
    check(ok, "P4 nested dispatch");
}

void p5_create_destroy() {
    Watchdog wd("P5", 60);
    for (int rep = 0; rep < 60; ++rep) {
        CpuPoolOptions o;
        o.workers = rep % 6;
        o.spin_us = (rep % 3) * 500;
        CpuPool pool(o);
        if (rep % 2) {
            std::atomic<int> c{0};
            pool.run(100, [&](int64_t) { c.fetch_add(1); });
            check(c.load() == 100, "P5 run before destroy");
        }
        if (rep % 4 == 3) std::this_thread::sleep_for(std::chrono::milliseconds(2));   // let them park
    }
}

void p6_pinning() {
    Watchdog wd("P6", 60);
    const std::vector<int> cores = nt::physical_core_cpus();
    const std::vector<int> order = nt::physical_first_pin_order();
    const int phys = (int) cores.size();
    check(phys >= 1, "P6 physical_core_cpus empty");
    if (phys < 2) {
        std::printf("note: P6 needs 2+ physical cores, have %d\n", phys);
        return;
    }
    CpuPoolOptions o = nt::moe::cpu_expert_pool_options(phys - 1, false);
    check(o.workers == phys - 1 && o.spin_us == nt::moe::kCpuExpertSpinUs && o.grain == 1,
          "P6 cpu_expert_pool_options fields");
    check(o.pin == order, "P6 pin order is physical_first_pin_order()");
    // the order is a permutation of the affinity set: P-1 other physical cores first (no two siblings,
    // none on the caller's core), then the SMT siblings, the caller's core last
    {
        cpu_set_t s;
        CPU_ZERO(&s);
        sched_getaffinity(0, sizeof s, &s);
        std::set<int> want, got(order.begin(), order.end());
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &s)) want.insert(i);
        check(got == want && order.size() == want.size(), "P6 pin order is not a permutation of the affinity set");
        check(!order.empty() && order.back() == cores.front(), "P6 the caller's core is not last in the pin order");
        for (int i = 0; i + 1 < phys && i < (int) order.size(); ++i) {
            check(!siblings_of(order[i]).count(cores.front()), "P6 pin order puts the caller's core early");
            for (int k = 0; k < i; ++k)
                check(!siblings_of(order[i]).count(order[k]), "P6 pin order has SMT siblings among the first P-1");
        }
    }
    CpuPool pool(o);
    std::mutex m;
    std::map<std::thread::id, int> seen;   // thread -> single CPU or -1
    const auto caller = std::this_thread::get_id();
    pool.run(64 * phys, [&](int64_t) {
        const int cpu = this_thread_single_cpu();
        {
            std::lock_guard<std::mutex> lk(m);
            seen[std::this_thread::get_id()] = cpu;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(300));
    });
    std::set<int> worker_cpus;
    int workers_seen = 0;
    for (const auto& [id, cpu] : seen) {
        if (id == caller) continue;
        ++workers_seen;
        check(cpu >= 0, "P6 a worker is not pinned to one CPU");
        if (cpu >= 0) worker_cpus.insert(cpu);
    }
    check(workers_seen == phys - 1, "P6 expected every worker to take items: saw " + std::to_string(workers_seen));
    check((int) worker_cpus.size() == workers_seen, "P6 two workers pinned to one CPU");
    for (int a : worker_cpus) {
        const std::set<int> sib = siblings_of(a);
        for (int b : worker_cpus)
            if (b != a) check(!sib.count(b), "P6 workers on SMT siblings " + std::to_string(a) + "," + std::to_string(b));
        check(!sib.count(cores.front()), "P6 a worker sits on the caller's core (cpu " + std::to_string(a) + ")");
    }
    std::printf("P6 workers %d pinned to CPUs:", workers_seen);
    for (int c : worker_cpus) std::printf(" %d", c);
    std::printf(" (caller's core: cpu %d)\n", cores.front());
}

double p7_idle_cores(int spin_us) {
    CpuPoolOptions o = nt::moe::cpu_expert_pool_options(std::max(1, (int) nt::physical_core_cpus().size() - 1), false);
    o.spin_us = spin_us;
    CpuPool pool(o);
    std::atomic<int> c{0};
    pool.run(1000, [&](int64_t) { c.fetch_add(1); });
    std::this_thread::sleep_for(std::chrono::microseconds(spin_us) + std::chrono::milliseconds(20));
    const double c0 = process_cpu_s();
    const auto t0 = Clock::now();
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    return (process_cpu_s() - c0) / secs(t0, Clock::now());
}

void p7_idle() {
    const double cores = p7_idle_cores(nt::moe::kCpuExpertSpinUs);
    std::printf("P7 idle pool after the spin budget: %.4f cores\n", cores);
    check(cores < 0.1, "P7 idle pool uses " + std::to_string(cores) + " cores (limit 0.1)");
}

void p8_probe_rule() {
    nt::platform::HwProbe p;
    nt::platform::read_dynamic(&p);
    const std::vector<int> cores = nt::physical_core_cpus();
    int want = std::max(0, (int) cores.size() - 1);
    if (p.cpu_quota > 0.0) want = std::max(0, std::min(want, (int) p.cpu_quota - 1));
    check(p.workers == want, "P8 probe workers " + std::to_string(p.workers) + " != physical cores - 1 (" +
                                 std::to_string(want) + ")");
    // every physical core counted once: no two entries are SMT siblings, and every CPU has a sibling entry
    for (size_t i = 0; i < cores.size(); ++i)
        for (size_t j = i + 1; j < cores.size(); ++j)
            check(!siblings_of(cores[i]).count(cores[j]), "P8 physical_core_cpus lists SMT siblings");
    unsetenv("Q4X_CPU_WORKERS");
    check(nt::moe::cpu_expert_pool_options(p).workers == p.workers, "P8 pool workers follow the probe");
    setenv("Q4X_CPU_WORKERS", "3", 1);
    check(nt::moe::cpu_expert_pool_options(p).workers == 3, "P8 Q4X_CPU_WORKERS=3 ignored");
    setenv("Q4X_CPU_WORKERS", "3x", 1);
    check(nt::moe::cpu_expert_pool_options(p).workers == p.workers, "P8 invalid Q4X_CPU_WORKERS trusted");
    setenv("Q4X_CPU_WORKERS", "-1", 1);
    check(nt::moe::cpu_expert_pool_options(p).workers == p.workers, "P8 negative Q4X_CPU_WORKERS trusted");
    unsetenv("Q4X_CPU_WORKERS");
    std::printf("P8 probe: phys_cores %zu, workers %d, cpu quota %.2f\n", cores.size(), p.workers, p.cpu_quota);
}

// ------------------------------------------------------------------------------------- expert data

constexpr int kEmbd = 2560, kFf = 640;   // qwen4exp expert shape (both files)

uint16_t fp16_pow2(int e) { return (uint16_t) ((e + 15) << 10); }   // 2^e, normal fp16

// One matrix of `rows` rows x `cols` values of type t with valid random blocks.
std::vector<uint8_t> make_matrix(QType t, int rows, int cols, Rng& rng) {
    const size_t rb = nt::quant::row_bytes(t, cols);
    std::vector<uint8_t> m((size_t) rows * rb);
    for (auto& b : m) b = (uint8_t) rng.next();
    using namespace nt::quant;
    const size_t nb = (size_t) rows * cols / (t == QType::Q8_0 ? QK8_0 : t == QType::Q2_0 ? QK2_0 : QK_K);
    for (size_t i = 0; i < nb; ++i) {
        const uint16_t d = fp16_pow2(rng.range(-12, -7));
        switch (t) {
            case QType::Q8_0: {
                auto* b = reinterpret_cast<block_q8_0*>(m.data()) + i;
                b->d = d;
                for (auto& q : b->qs) if (q == -128) q = -127;
                break;
            }
            case QType::Q2_0: reinterpret_cast<block_q2_0*>(m.data())[i].d = d; break;
            case QType::IQ2_XXS: reinterpret_cast<block_iq2_xxs*>(m.data())[i].d = d; break;
            case QType::IQ2_S: reinterpret_cast<block_iq2_s*>(m.data())[i].d = d; break;
            case QType::IQ1_M: {
                auto* b = reinterpret_cast<block_iq1_m*>(m.data()) + i;
                uint16_t sc[4];
                std::memcpy(sc, b->scales, sizeof sc);
                for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0fff) | (((d >> (4 * k)) & 0xf) << 12));
                std::memcpy(b->scales, sc, sizeof sc);
                break;
            }
            default: break;
        }
    }
    return m;
}

std::vector<float> make_x(int rows, Rng& rng) {
    std::vector<float> x((size_t) rows * kEmbd);
    for (auto& v : x) v = (float) ((int) (rng.next() % 4097) - 2048) * (1.0f / 1024.0f);
    return x;
}

struct Expert {
    std::vector<uint8_t> gate, up, down;
};

Expert make_expert(const nt::moe::ExpertTypes& ty, Rng& rng) {
    return {make_matrix(ty.gate_up, kFf, kEmbd, rng), make_matrix(ty.gate_up, kFf, kEmbd, rng),
            make_matrix(ty.down, kEmbd, kFf, rng)};
}

// Serial reference from the scalar tier: one token through one expert.
void ref_expert(const nt::moe::ExpertTypes& ty, const Expert& e, const float* x, float* y) {
    using namespace nt::quant;
    const QType a = vec_dot_type(ty.gate_up), ha = vec_dot_type(ty.down);
    const VecDotFn dgu = vec_dot_fn(ty.gate_up, CpuIsa::generic), dd = vec_dot_fn(ty.down, CpuIsa::generic);
    const QuantizeRowFn qa = quantize_row_fn(a, CpuIsa::generic), qh = quantize_row_fn(ha, CpuIsa::generic);
    std::vector<uint8_t> xq(row_bytes(a, kEmbd)), hq(row_bytes(ha, kFf));
    std::vector<float> g(kFf), u(kFf), h(kFf);
    qa(x, xq.data(), kEmbd);
    const size_t rgu = row_bytes(ty.gate_up, kEmbd), rd = row_bytes(ty.down, kFf);
    for (int r = 0; r < kFf; ++r) {
        dgu(kEmbd, &g[r], e.gate.data() + r * rgu, xq.data());
        dgu(kEmbd, &u[r], e.up.data() + r * rgu, xq.data());
    }
    nt::moe::swiglu_row(nt::moe::silu_form(), kFf, h.data(), g.data(), u.data());
    qh(h.data(), hq.data(), kFf);
    for (int r = 0; r < kEmbd; ++r) dd(kFf, &y[r], e.down.data() + r * rd, hq.data());
}

const char* type_name(QType t) {
    switch (t) {
        case QType::Q8_0: return "Q8_0";
        case QType::Q2_0: return "Q2_0";
        case QType::IQ2_XXS: return "IQ2_XXS";
        case QType::IQ2_S: return "IQ2_S";
        case QType::IQ1_M: return "IQ1_M";
        default: return "?";
    }
}

const nt::moe::ExpertTypes kTypeSets[] = {
    {QType::Q8_0, QType::Q8_0}, {QType::IQ2_S, QType::Q2_0}, {QType::IQ2_XXS, QType::Q2_0}, {QType::IQ1_M, QType::Q2_0}};

// A window: T tokens, jobs with their token lists (one job has none).
struct Window {
    int T = 0;
    std::vector<float> x;
    std::vector<std::vector<int32_t>> toks;
};

Window make_window(int T, int n_jobs, Rng& rng) {
    Window w;
    w.T = T;
    w.x = make_x(T, rng);
    w.toks.resize(n_jobs);
    for (int jb = 0; jb < n_jobs; ++jb) {
        if (jb == 2) continue;   // a job with no tokens
        for (int t = 0; t < T; ++t)
            if (jb == 0 || rng.range(0, 1)) w.toks[jb].push_back(t);
        if (w.toks[jb].empty()) w.toks[jb].push_back(rng.range(0, T - 1));
        // any order
        for (size_t i = w.toks[jb].size(); i > 1; --i) std::swap(w.toks[jb][i - 1], w.toks[jb][rng.next() % i]);
    }
    return w;
}

// out[jb][t][n_embd] by window token t (zeros where the job does not route t)
using Outs = std::vector<std::vector<float>>;

Outs run_lane(CpuPool& pool, const nt::moe::ExpertTypes& ty, const std::vector<Expert>& ex, const Window& w,
              const std::vector<std::vector<int>>& groups) {
    const int n_jobs = (int) ex.size();
    Outs out(n_jobs, std::vector<float>((size_t) w.T * kEmbd, 0.0f));
    nt::moe::CpuExperts lane(pool, kEmbd, kFf);
    for (const std::vector<int>& grp : groups) {   // window tokens of this call
        std::vector<int> local(w.T, -1);
        std::vector<float> xg((size_t) grp.size() * kEmbd);
        for (size_t i = 0; i < grp.size(); ++i) {
            local[grp[i]] = (int) i;
            std::memcpy(&xg[i * kEmbd], &w.x[(size_t) grp[i] * kEmbd], kEmbd * sizeof(float));
        }
        std::vector<std::vector<int32_t>> tok(n_jobs);
        std::vector<std::vector<float>> y(n_jobs);
        std::vector<nt::moe::CpuExpertJob> jobs(n_jobs);
        for (int jb = 0; jb < n_jobs; ++jb) {
            for (int32_t t : w.toks[jb])
                if (local[t] >= 0) tok[jb].push_back(local[t]);
            y[jb].assign(tok[jb].size() * kEmbd, -1.0f);
            jobs[jb] = {ex[jb].gate.data(), ex[jb].up.data(), ex[jb].down.data(), (int) tok[jb].size(),
                        tok[jb].data(), y[jb].data()};
        }
        lane.run(ty, xg.data(), (int) grp.size(), jobs.data(), n_jobs);
        for (int jb = 0; jb < n_jobs; ++jb)
            for (size_t j = 0; j < tok[jb].size(); ++j)
                std::memcpy(&out[jb][(size_t) grp[tok[jb][j]] * kEmbd], &y[jb][j * kEmbd], kEmbd * sizeof(float));
    }
    return out;
}

bool same_bits(const Outs& a, const Outs& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].size() != b[i].size() || std::memcmp(a[i].data(), b[i].data(), a[i].size() * sizeof(float)) != 0)
            return false;
    return true;
}

void e1_e2_invariance() {
    Watchdog wd("E1/E2", 600);
    for (const auto& ty : kTypeSets) {
        Rng rng(1000 + (uint64_t) ty.gate_up);
        const int n_jobs = 6, T = 5;
        std::vector<Expert> ex;
        for (int jb = 0; jb < n_jobs; ++jb) ex.push_back(make_expert(ty, rng));
        const Window w = make_window(T, n_jobs, rng);
        // E2: serial scalar reference
        Outs ref(n_jobs, std::vector<float>((size_t) T * kEmbd, 0.0f));
        for (int jb = 0; jb < n_jobs; ++jb)
            for (int32_t t : w.toks[jb]) ref_expert(ty, ex[jb], &w.x[(size_t) t * kEmbd], &ref[jb][(size_t) t * kEmbd]);
        bool finite = true;
        for (const auto& o : ref)
            for (float v : o) finite &= std::isfinite(v);
        check(finite, std::string("E2 reference not finite for ") + type_name(ty.gate_up));
        const std::vector<std::vector<int>> whole{{0, 1, 2, 3, 4}}, single{{0}, {1}, {2}, {3}, {4}},
            split{{3, 0}, {4, 2, 1}};
        // E1: 1..12 threads (caller + 0..11 workers), the window in one call
        for (int threads = 1; threads <= 12; ++threads) {
            CpuPoolOptions o = nt::moe::cpu_expert_pool_options(threads - 1, false);
            o.spin_us = threads % 2 ? nt::moe::kCpuExpertSpinUs : 0;
            CpuPool pool(o);
            check(same_bits(run_lane(pool, ty, ex, w, whole), ref),
                  std::string("E1/E2 ") + type_name(ty.gate_up) + "/" + type_name(ty.down) + " threads " +
                      std::to_string(threads) + " differs from the serial scalar reference");
            if (threads == 1 || threads == 6 || threads == 12) {
                check(same_bits(run_lane(pool, ty, ex, w, single), ref),
                      std::string("E1 per-token calls differ: ") + type_name(ty.gate_up) + " threads " + std::to_string(threads));
                check(same_bits(run_lane(pool, ty, ex, w, split), ref),
                      std::string("E1 split window differs: ") + type_name(ty.gate_up) + " threads " + std::to_string(threads));
            }
        }
        uint64_t h = 0xcbf29ce484222325ull;
        for (const auto& o : ref) h = fnv(o.data(), o.size() * sizeof(float), h);
        std::printf("E1/E2 %s/%s: 6 experts x 5 tokens, 1..12 threads + 3 groupings bitwise = reference, fnv %016llx\n",
                    type_name(ty.gate_up), type_name(ty.down), (unsigned long long) h);
    }
}

// E3: Q8_0 expert against an f64 evaluation of down . (silu(gate . x) * (up . x)) on dequantized weights.
float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            float f = std::ldexp((float) m, -24);
            std::memcpy(&u, &f, 4);
            u |= s;
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

double dq8(const std::vector<uint8_t>& m, int row, int col, int cols) {
    const auto* b = reinterpret_cast<const nt::quant::block_q8_0*>(m.data()) + (size_t) row * (cols / 32) + col / 32;
    return (double) fp16_to_f32(b->d) * b->qs[col % 32];
}

void e3_f64() {
    const nt::moe::ExpertTypes ty{QType::Q8_0, QType::Q8_0};
    Rng rng(77);
    const Expert e = make_expert(ty, rng);
    const std::vector<float> x = make_x(1, rng);
    std::vector<float> y(kEmbd);
    CpuPool pool(nt::moe::cpu_expert_pool_options(3, false));
    nt::moe::CpuExperts lane(pool, kEmbd, kFf);
    const int32_t tok = 0;
    nt::moe::CpuExpertJob job{e.gate.data(), e.up.data(), e.down.data(), 1, &tok, y.data()};
    lane.run(ty, x.data(), 1, &job, 1);
    std::vector<double> h(kFf);
    for (int r = 0; r < kFf; ++r) {
        double g = 0, u = 0;
        for (int c = 0; c < kEmbd; ++c) {
            g += dq8(e.gate, r, c, kEmbd) * x[c];
            u += dq8(e.up, r, c, kEmbd) * x[c];
        }
        h[r] = g / (1.0 + std::exp(-g)) * u;
    }
    double num = 0, den = 0;
    for (int r = 0; r < kEmbd; ++r) {
        double yr = 0;
        for (int c = 0; c < kFf; ++c) yr += dq8(e.down, r, c, kFf) * h[c];
        num += (y[r] - yr) * (y[r] - yr);
        den += yr * yr;
    }
    const double rel = std::sqrt(num / std::max(den, 1e-300));
    std::printf("E3 Q8_0 expert vs f64 reference: rel L2 %.3e\n", rel);
    check(den > 0 && rel < 0.03, "E3 Q8_0 expert rel L2 " + std::to_string(rel) + " vs f64 (limit 0.03)");
}

// E4: swiglu forms. Inputs: a seeded sweep plus the expf range edges (|x| near 87.3 and 133, where the
// AVX2 form switches branches), signed zeros, tiny values, +-inf.
std::vector<float> swiglu_inputs() {
    std::vector<float> v;
    Rng rng(4242);
    for (int i = 0; i < 1 << 16; ++i) v.push_back((float) ((int64_t) (rng.next() % 400001) - 200000) * (1.0f / 2048.0f));
    for (int i = 0; i < 1 << 14; ++i) v.push_back((float) ((int64_t) (rng.next() % 2000001) - 1000000) * (1.0f / 8192.0f));
    for (float b : {87.0f, 87.3f, 88.5f, 103.0f, 104.0f, 132.0f, 133.0f, 134.0f, 150.0f})
        for (int k = -64; k <= 64; ++k) {
            v.push_back(b + k * (1.0f / 64.0f));
            v.push_back(-(b + k * (1.0f / 64.0f)));
        }
    for (float s : {0.0f, -0.0f, 1e-30f, -1e-30f, 1e-40f, -1e-40f, INFINITY, -INFINITY, 3e38f, -3e38f}) v.push_back(s);
    while (v.size() % 16) v.push_back(0.5f);
    return v;
}

std::vector<float> swiglu_gates(size_t n) {
    std::vector<float> g(n);
    Rng rng(4343);
    for (auto& v : g) v = (float) ((int64_t) (rng.next() % 4097) - 2048) * (1.0f / 1024.0f);
    return g;
}

bool same_floats(const std::vector<float>& a, const std::vector<float>& b, size_t* first_bad) {
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        const bool nan_a = (ua & 0x7fffffffu) > 0x7f800000u, nan_b = (ub & 0x7fffffffu) > 0x7f800000u;
        if (ua != ub && !(nan_a && nan_b)) {
            *first_bad = i;
            return false;
        }
    }
    return true;
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
// Verbatim from ggml/src/ggml-cpu/vec.h (llama.cpp e6d624b9a), __AVX2__ && __FMA__ branch. MIT, the ggml authors.
inline __m256 ggml_v_expf_avx2(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                                                     _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
                                     u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) return _mm256_fmadd_ps(j, k, k);
    const __m256i g = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)), _mm256_set1_epi32(0x82000000u));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000u)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
                        _mm256_andnot_ps(_mm256_castsi256_ps(d),
                                         _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                                                      _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}
void swiglu_intrin_avx2(int n, float* y, const float* x, const float* g) {
    for (int i = 0; i + 7 < n; i += 8) {
        const __m256 xv = _mm256_loadu_ps(x + i);
        const __m256 s = _mm256_div_ps(xv, _mm256_add_ps(_mm256_set1_ps(1), ggml_v_expf_avx2(_mm256_sub_ps(_mm256_setzero_ps(), xv))));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(s, _mm256_loadu_ps(g + i)));
    }
}
#endif

#if defined(__x86_64__) && defined(__AVX512F__) && defined(__AVX512DQ__)
// Verbatim from ggml/src/ggml-cpu/vec.h (llama.cpp e6d624b9a), __AVX512F__ && __AVX512DQ__ branch. MIT, the ggml authors.
inline __m512 ggml_v_expf_avx512(__m512 x) {
    const __m512 r = _mm512_set1_ps(0x1.8p23f);
    const __m512 z = _mm512_fmadd_ps(x, _mm512_set1_ps(0x1.715476p+0f), r);
    const __m512 n = _mm512_sub_ps(z, r);
    const __m512 b = _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.7f7d1cp-20f), _mm512_fnmadd_ps(n, _mm512_set1_ps(0x1.62e4p-1f), x));
    const __mmask16 d = _mm512_cmp_ps_mask(_mm512_abs_ps(n), _mm512_set1_ps(192), _CMP_GT_OQ);
    const __m512 u = _mm512_mul_ps(b, b);
    const __m512 j = _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_set1_ps(0x1.0e4020p-7f), b, _mm512_set1_ps(0x1.573e2ep-5f)), u,
                                                     _mm512_fmadd_ps(_mm512_set1_ps(0x1.555e66p-3f), b, _mm512_set1_ps(0x1.fffdb6p-2f))),
                                     u, _mm512_fmadd_ps(_mm512_set1_ps(0x1.ffffecp-1f), b, _mm512_set1_ps(1.0F)));
    const __m512 res = _mm512_scalef_ps(j, n);
    if (_mm512_kortestz(d, d)) return res;
    const __m512 zero = _mm512_setzero_ps();
    const __m512 alt = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(n, zero, _CMP_LE_OQ), _mm512_set1_ps(INFINITY), zero);
    return _mm512_mask_blend_ps(d, res, alt);
}
void swiglu_intrin_avx512(int n, float* y, const float* x, const float* g) {
    for (int i = 0; i + 15 < n; i += 16) {
        const __m512 xv = _mm512_loadu_ps(x + i);
        const __m512 s = _mm512_div_ps(xv, _mm512_add_ps(_mm512_set1_ps(1), ggml_v_expf_avx512(_mm512_sub_ps(_mm512_setzero_ps(), xv))));
        _mm512_storeu_ps(y + i, _mm512_mul_ps(s, _mm512_loadu_ps(g + i)));
    }
}
#endif

// fnv of ggml_vec_swiglu_f32's output from the oracle binary (libggml-cpu.so of llama.cpp e6d624b9a, GGML_NATIVE
// on the Ryzen 5 8600G, so its AVX-512 branch) on swiglu_inputs() / swiglu_gates(); made by the out-of-tree
// tool kept with the S5 report (swiglu_golden.cpp). NaN outputs are hashed as 0x7fc00000.
constexpr uint64_t kOracleSwigluAvx512Fnv = 0xd07bc4b3669a0430ull;

uint64_t fnv_canon(const std::vector<float>& y) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (float f : y) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) u = 0x7fc00000u;
        h = fnv(&u, 4, h);
    }
    return h;
}

void e4_swiglu() {
    const std::vector<float> x = swiglu_inputs(), g = swiglu_gates(x.size());
    const int n = (int) x.size();
    std::vector<float> y2(n), y5(n);
    nt::moe::swiglu_row(nt::moe::SiluForm::avx2, n, y2.data(), x.data(), g.data());
    nt::moe::swiglu_row(nt::moe::SiluForm::avx512, n, y5.data(), x.data(), g.data());
    size_t bad = 0;
    int diff = 0;
    for (int i = 0; i < n; ++i) diff += std::memcmp(&y2[i], &y5[i], 4) != 0;
    std::printf("E4 swiglu: %d inputs, avx2 and avx512 forms differ on %d\n", n, diff);
    check(diff > 0, "E4 the two silu forms never differ: one emulation ignores its form");
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    {
        std::vector<float> yi(n);
        swiglu_intrin_avx2(n, yi.data(), x.data(), g.data());
        const bool ok = same_floats(y2, yi, &bad);
        check(ok, "E4 avx2 emulation != ggml AVX2 intrinsics at x=" + std::to_string(x[ok ? 0 : bad]));
        std::printf("E4 avx2 form vs ggml AVX2 intrinsics: %s\n", ok ? "bitwise equal" : "DIFFER");
    }
#else
    std::printf("note: E4 AVX2 intrinsics not compiled in this build\n");
#endif
#if defined(__x86_64__) && defined(__AVX512F__) && defined(__AVX512DQ__)
    {
        std::vector<float> yi(n);
        swiglu_intrin_avx512(n, yi.data(), x.data(), g.data());
        const bool ok = same_floats(y5, yi, &bad);
        check(ok, "E4 avx512 emulation != ggml AVX-512 intrinsics at x=" + std::to_string(x[ok ? 0 : bad]));
        std::printf("E4 avx512 form vs ggml AVX-512 intrinsics: %s\n", ok ? "bitwise equal" : "DIFFER");
    }
#else
    std::printf("note: E4 AVX-512 intrinsics not compiled in this build\n");
#endif
    const uint64_t h5 = fnv_canon(y5);
    std::printf("E4 avx512 form fnv %016llx (oracle binary %016llx)\n", (unsigned long long) h5,
                (unsigned long long) kOracleSwigluAvx512Fnv);
    check(h5 == kOracleSwigluAvx512Fnv, "E4 avx512 form != the oracle binary's ggml_vec_swiglu_f32");
    std::printf("E4 silu form in use: %s\n", nt::moe::silu_form_name(nt::moe::silu_form()));
}

void e5_rejects() {
    CpuPool pool(nt::moe::cpu_expert_pool_options(1, false));
    nt::moe::CpuExperts lane(pool, kEmbd, kFf);
    Rng rng(5);
    const nt::moe::ExpertTypes ty{QType::Q8_0, QType::Q8_0};
    const Expert e = make_expert(ty, rng);
    const std::vector<float> x = make_x(2, rng);
    std::vector<float> y(2 * kEmbd);
    auto throws = [&](const nt::moe::ExpertTypes& t, int T, int32_t tok, int n_embd) {
        nt::moe::CpuExperts l(pool, n_embd, kFf);
        nt::moe::CpuExpertJob job{e.gate.data(), e.up.data(), e.down.data(), 1, &tok, y.data()};
        try {
            l.run(t, x.data(), T, &job, 1);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    check(throws(ty, 2, 2, kEmbd), "E5 token index == T accepted");
    check(throws(ty, 2, -1, kEmbd), "E5 negative token index accepted");
    check(throws({QType::Q8_K, QType::Q8_0}, 2, 0, kEmbd), "E5 type without a CPU kernel accepted");
    check(throws({QType::IQ2_S, QType::Q2_0}, 2, 0, 2560 + 32), "E5 n_embd not a multiple of 256 accepted for IQ2_S");
    (void) lane;
}

// ------------------------------------------------------------------------------------- bench

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

int bench(int workers_arg, double seconds, bool no_pin) {
    nt::platform::HwProbe p;
    nt::platform::read_dynamic(&p);
    CpuPoolOptions o = workers_arg >= 0 ? nt::moe::cpu_expert_pool_options(workers_arg, false)
                                        : nt::moe::cpu_expert_pool_options(p);
    if (no_pin) o.pin.clear();
    CpuPool pool(o);
    double load[3] = {0, 0, 0};
    if (getloadavg(load, 3) < 0) load[0] = -1;
    std::printf("{\"bench\":\"setup\",\"workers\":%d,\"pinned\":%s,\"probe_workers\":%d,\"phys_cores\":%zu,\"spin_us\":%d,"
                "\"isa\":\"%s\",\"silu\":\"%s\",\"loadavg1\":%.2f}\n",
                pool.workers(), o.pin.empty() ? "false" : "true", p.workers, nt::physical_core_cpus().size(), o.spin_us,
                nt::quant::cpu_isa_name(nt::quant::cpu_isa()), nt::moe::silu_form_name(nt::moe::silu_form()), load[0]);

    // dispatch + join: a decode layer makes two dispatches (gate/up, down); x is quantized inline
    {
        const int64_t n = 4 * (pool.workers() + 1);
        std::atomic<int64_t> sink{0};
        auto layer = [&] {
            pool.run(n, [&](int64_t i) { sink.fetch_add(i, std::memory_order_relaxed); });
            pool.run(n, [&](int64_t i) { sink.fetch_add(i, std::memory_order_relaxed); });
        };
        std::vector<double> hot, cold;
        for (int i = 0; i < 2000; ++i) {
            const auto t0 = Clock::now();
            layer();
            hot.push_back(secs(t0, Clock::now()) * 1e6);
        }
        for (int i = 0; i < 200; ++i) {
            std::this_thread::sleep_for(std::chrono::microseconds(o.spin_us) + std::chrono::milliseconds(1));
            const auto t0 = Clock::now();
            layer();
            cold.push_back(secs(t0, Clock::now()) * 1e6);
        }
        std::printf("{\"bench\":\"dispatch_join_per_layer_us\",\"dispatches\":2,\"items\":%lld,\"hot_median\":%.2f,"
                    "\"hot_p90\":%.2f,\"parked_median\":%.2f,\"parked_p90\":%.2f,\"c2_trigger_us\":30}\n",
                    (long long) n, median(hot), [&] { auto v = hot; std::sort(v.begin(), v.end()); return v[v.size() * 9 / 10]; }(),
                    median(cold), [&] { auto v = cold; std::sort(v.begin(), v.end()); return v[v.size() * 9 / 10]; }());
    }

    // rates: experts rotate over > 256 MB per type set so the weights come from DRAM, one token
    struct Set {
        nt::moe::ExpertTypes ty;
        int layers;   // layers of this type in the ISTA IQ2_XS file (48 total); 0 = Q8_0 file
        std::vector<Expert> ex;
        size_t bytes = 0;
    };
    std::vector<Set> sets = {{{QType::Q8_0, QType::Q8_0}, 0, {}},
                             {{QType::IQ2_S, QType::Q2_0}, 34, {}},
                             {{QType::IQ2_XXS, QType::Q2_0}, 11, {}},
                             {{QType::IQ1_M, QType::Q2_0}, 3, {}}};
    Rng rng(99);
    for (Set& s : sets) {
        const size_t eb = nt::quant::row_bytes(s.ty.gate_up, kEmbd) * kFf * 2 + nt::quant::row_bytes(s.ty.down, kFf) * kEmbd;
        const int n = (int) std::max<size_t>(16, (300u << 20) / eb);
        for (int i = 0; i < n; ++i) s.ex.push_back(make_expert(s.ty, rng));
        s.bytes = eb;
    }
    nt::moe::CpuExperts lane(pool, kEmbd, kFf);
    const std::vector<float> x = make_x(1, rng);
    std::vector<float> y((size_t) 16 * kEmbd);
    const int32_t tok0 = 0;
    size_t cursor = 0;
    // one layer call of k experts of set s; returns seconds
    auto layer = [&](Set& s, int k) {
        std::vector<nt::moe::CpuExpertJob> jobs(k);
        for (int i = 0; i < k; ++i) {
            const Expert& e = s.ex[(cursor++) % s.ex.size()];
            jobs[i] = {e.gate.data(), e.up.data(), e.down.data(), 1, &tok0, y.data() + (size_t) i * kEmbd};
        }
        const auto t0 = Clock::now();
        lane.run(s.ty, x.data(), 1, jobs.data(), k);
        return secs(t0, Clock::now());
    };
    for (int k : {10, 4}) {
        // Q8_0 file
        {
            Set& s = sets[0];
            const auto w0 = Clock::now();
            while (secs(w0, Clock::now()) < 0.5) layer(s, k);
            std::vector<double> rates;
            for (int rep = 0; rep < 5; ++rep) {
                double t = 0;
                size_t b = 0;
                const auto r0 = Clock::now();
                while (secs(r0, Clock::now()) < seconds / 5) {
                    t += layer(s, k);
                    b += s.bytes * k;
                }
                rates.push_back((double) b / t / 1e9);
            }
            std::printf("{\"bench\":\"rate\",\"file\":\"Q8_0\",\"experts_per_layer\":%d,\"gbps_median\":%.2f,"
                        "\"gbps_min\":%.2f,\"gbps_max\":%.2f,\"target\":40}\n",
                        k, median(rates), *std::min_element(rates.begin(), rates.end()), *std::max_element(rates.begin(), rates.end()));
        }
        // ISTA IQ2_XS: 48 layers in the file's proportions (34 IQ2_S, 11 IQ2_XXS, 3 IQ1_M gate/up; Q2_0 down)
        {
            std::vector<int> order;
            for (int l = 0; l < 48; ++l) order.push_back(l < 34 ? 1 : l < 45 ? 2 : 3);
            for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng.next() % i]);
            const auto w0 = Clock::now();
            while (secs(w0, Clock::now()) < 0.5) for (int si : order) layer(sets[si], k);
            std::vector<double> rates;
            double per_set_t[4] = {0, 0, 0, 0};
            size_t per_set_b[4] = {0, 0, 0, 0};
            for (int rep = 0; rep < 5; ++rep) {
                double t = 0;
                size_t b = 0;
                const auto r0 = Clock::now();
                while (secs(r0, Clock::now()) < seconds / 5) {
                    for (int si : order) {
                        const double dt = layer(sets[si], k);
                        t += dt;
                        b += sets[si].bytes * k;
                        per_set_t[si] += dt;
                        per_set_b[si] += sets[si].bytes * k;
                    }
                }
                rates.push_back((double) b / t / 1e9);
            }
            std::printf("{\"bench\":\"rate\",\"file\":\"IQ2_XS mix\",\"experts_per_layer\":%d,\"gbps_median\":%.2f,"
                        "\"gbps_min\":%.2f,\"gbps_max\":%.2f,\"target\":17,\"iq2_s_q2_0\":%.2f,\"iq2_xxs_q2_0\":%.2f,"
                        "\"iq1_m_q2_0\":%.2f}\n",
                        k, median(rates), *std::min_element(rates.begin(), rates.end()), *std::max_element(rates.begin(), rates.end()),
                        per_set_b[1] / per_set_t[1] / 1e9, per_set_b[2] / per_set_t[2] / 1e9, per_set_b[3] / per_set_t[3] / 1e9);
        }
    }
    const double idle = p7_idle_cores(o.spin_us);
    std::printf("{\"bench\":\"idle_cores\",\"value\":%.4f,\"limit\":0.1}\n", idle);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    int workers = -1;
    double seconds = 5.0;
    bool do_bench = false, no_pin = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--workers" && i + 1 < argc) workers = std::atoi(argv[++i]);
        else if (a == "--no-pin") no_pin = true;
        else if (a == "--seconds" && i + 1 < argc) seconds = std::atof(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s [--bench [--workers N] [--seconds S] [--no-pin]]\n", argv[0]);
            return 2;
        }
    }
    if (do_bench) return bench(workers, seconds, no_pin);
    try {
        p1_exactly_once();
        p2_slow_items();
        p3_park_wakeup();
        p4_nested();
        p5_create_destroy();
        p6_pinning();
        p7_idle();   // before anything starts runtime threads
        e4_swiglu();
        e5_rejects();
        e3_f64();
        e1_e2_invariance();
        p8_probe_rule();
    } catch (const std::exception& e) {
        std::printf("FAIL: exception %s\n", e.what());
        return 1;
    }
    if (g_fail) {
        std::printf("FAIL: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("PASS test_cpu_pool: pool claim/join/park/nesting/pinning/idle, physical-core rule, expert lane bitwise "
                "over 1..12 threads and groupings, swiglu forms vs ggml\n");
    return 0;
}

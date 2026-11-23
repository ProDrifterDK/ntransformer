// Persistent CPU thread pool (DESIGN-v2b 4.1). Owner: S5.

#include "cpu_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <set>
#include <string>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#if defined(_MSC_VER)
#include <immintrin.h>
#endif

namespace nt {

namespace {

// Set while a thread runs inside any pool (a worker, or a caller inside run()): nested run() calls
// from such a thread execute serially instead of waiting on workers that are busy with the outer call.
thread_local bool t_in_pool = false;

using Clock = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#else
    std::this_thread::yield();
#endif
}

// Spins until done() or spin_us have passed. True when done() held.
template <class Done>
bool spin_until(int spin_us, Done done) {
    if (done()) return true;
    if (spin_us <= 0) return false;
    const Clock::time_point t0 = Clock::now();
    const auto budget = std::chrono::microseconds(spin_us);
    for (unsigned i = 1;; ++i) {
        cpu_relax();
        if (done()) return true;
        if ((i & 63u) == 0 && Clock::now() - t0 >= budget) return false;
    }
}

#if defined(__linux__)
int read_int_file(const std::string& path, int fallback) {
    std::ifstream f(path);
    int v = 0;
    return (f >> v) ? v : fallback;
}

std::vector<int> affinity_cpus() {
    std::vector<int> cpus;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) != 0) return cpus;
    for (int i = 0; i < CPU_SETSIZE; ++i)
        if (CPU_ISSET(i, &set)) cpus.push_back(i);
    return cpus;
}
#endif

std::vector<int> all_cpus() {
#if defined(__linux__)
    std::vector<int> c = affinity_cpus();
    if (!c.empty()) return c;
#endif
    std::vector<int> c2;
    const int hw = std::max(1, (int) std::thread::hardware_concurrency());
    for (int i = 0; i < hw; ++i) c2.push_back(i);
    return c2;
}

} // namespace

std::vector<int> physical_core_cpus() {
    const std::vector<int> cpus = all_cpus();
#if defined(__linux__)
    std::vector<int> first;
    std::set<std::pair<int, int>> seen;   // (package, core)
    for (int cpu : cpus) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/";
        const std::pair<int, int> id{read_int_file(base + "physical_package_id", 0),
                                     read_int_file(base + "core_id", cpu)};
        if (seen.insert(id).second) first.push_back(cpu);
    }
    return first;
#else
    return cpus;   // no topology: every logical CPU counts as a core
#endif
}

std::vector<int> physical_first_pin_order() {
    const std::vector<int> cores = physical_core_cpus();
    if (cores.empty()) return {};
    std::vector<int> order(cores.begin() + 1, cores.end());
    for (int cpu : all_cpus())
        if (!std::binary_search(cores.begin(), cores.end(), cpu)) order.push_back(cpu);
    order.push_back(cores.front());
    return order;
}

CpuPool::CpuPool(const CpuPoolOptions& opt) : opt_(opt), nw_(std::max(0, opt.workers)) {
    // nw_ is fixed before the first worker starts (workers_ is still growing while they run)
    for (int t = 0; t < nw_; t++) workers_.emplace_back([this, t] { worker(t); });
}

CpuPool::~CpuPool() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_.store(true, std::memory_order_release);
    }
    cv_start_.notify_all();
    for (auto& w : workers_) w.join();
}

void CpuPool::run(int64_t n, const std::function<void(int64_t)>& fn) {
    if (n <= 0) return;
    const int nw = nw_;
    if (nw == 0 || n == 1 || t_in_pool) {
        // no workers, one index, or a nested call from a worker or a participating caller: run serially
        for (int64_t i = 0; i < n; i++) fn(i);
        return;
    }
    fn_ = &fn;
    n_ = n;
    // Claim adjacent indices together. Keep several chunks per participant for load balancing,
    // without changing any index's work.
    grain_ = opt_.grain > 0 ? opt_.grain : std::clamp<int64_t>(n / (4 * (nw + 1)), 1, 64);
    next_.store(0, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    {
        // Under m_: a worker either sees the new generation in its wait predicate or is counted in
        // parked_ and gets the notify.
        std::lock_guard<std::mutex> lk(m_);
        gen_.fetch_add(1, std::memory_order_release);
        if (parked_ > 0) cv_start_.notify_all();
    }
    // the caller participates too
    t_in_pool = true;
    consume(n, grain_, fn);
    t_in_pool = false;
    if (!spin_until(opt_.spin_us, [&] { return done_.load(std::memory_order_acquire) == nw; })) {
        // caller_waiting_ store / done_ load here and done_ increment / caller_waiting_ load in worker()
        // are seq_cst, so at least one side sees the other: no lost wakeup.
        std::unique_lock<std::mutex> lk(m_);
        caller_waiting_.store(true, std::memory_order_seq_cst);
        cv_done_.wait(lk, [&] { return done_.load(std::memory_order_seq_cst) == nw; });
        caller_waiting_.store(false, std::memory_order_relaxed);
    }
    fn_ = nullptr;
}

void CpuPool::consume(int64_t n, int64_t grain, const std::function<void(int64_t)>& fn) {
    for (;;) {
        const int64_t begin = next_.fetch_add(grain, std::memory_order_relaxed);
        if (begin >= n) break;
        const int64_t end = begin + std::min(grain, n - begin);
        for (int64_t i = begin; i < end; ++i) fn(i);
    }
}

void CpuPool::worker(int index) {
    t_in_pool = true;
#if defined(__linux__)
    if (!opt_.pin.empty()) {
        cpu_set_t s;
        CPU_ZERO(&s);
        CPU_SET(opt_.pin[(size_t) index % opt_.pin.size()], &s);
        (void) pthread_setaffinity_np(pthread_self(), sizeof s, &s);   // best effort: a CPU outside the set fails
    }
#else
    (void) index;
#endif
    const int nw = nw_;
    uint64_t seen = 0;
    for (;;) {
        uint64_t g = seen;
        auto ready = [&] {
            g = gen_.load(std::memory_order_acquire);
            return g != seen || stop_.load(std::memory_order_acquire);
        };
        if (!spin_until(opt_.spin_us, ready)) {
            std::unique_lock<std::mutex> lk(m_);
            ++parked_;
            cv_start_.wait(lk, ready);
            --parked_;
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = g;
        consume(n_, grain_, *fn_);
        if (done_.fetch_add(1, std::memory_order_seq_cst) + 1 == nw &&
            caller_waiting_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(m_);
            cv_done_.notify_one();
        }
    }
}

} // namespace nt

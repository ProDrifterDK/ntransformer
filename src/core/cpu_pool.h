#pragma once

// Persistent CPU thread pool (DESIGN-v2b 4.1). Owner: S5.
//
// Moved from ds41 (ds41_model.cpp ThreadPool): one generation counter, dynamic chunk claim, the calling
// thread participates, nested calls run serially, run() returns only after every worker has checked in.
// ds41 creates it with its old settings (hardware threads - 1 workers, no pinning, no spin, its grain
// rule), so its scheduling and its bits are unchanged.
//
// Added for the qwen4exp CPU miss lane: workers pinned one per physical core (never an SMT sibling while
// a free physical core is left), and spin-then-park: an idle worker (and the caller waiting for the
// join) spins for spin_us, then blocks on a condition variable, so a parked pool costs no CPU.
//
// fn(i) must not depend on which thread runs it; then the results do not depend on the worker count,
// the grain or the timing.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace nt {

struct CpuPoolOptions {
    int workers = 0;        // threads besides the caller
    std::vector<int> pin;   // worker i runs on logical CPU pin[i % pin.size()]; empty = not pinned
    int spin_us = 0;        // spin before parking; 0 = park at once (ds41)
    int64_t grain = 0;      // indices per claim; 0 = clamp(n / (4 (workers + 1)), 1, 64) (ds41)
};

// Logical CPUs of the process's affinity set: the first logical CPU of each physical core, ascending.
std::vector<int> physical_core_cpus();
// Pin order for pool workers: the first CPU of physical cores 2..P, then the SMT siblings (ascending),
// then core 1's first CPU, which is left to the caller's thread for as long as possible.
std::vector<int> physical_first_pin_order();

class CpuPool {
public:
    explicit CpuPool(const CpuPoolOptions& opt);
    ~CpuPool();
    CpuPool(const CpuPool&) = delete;
    CpuPool& operator=(const CpuPool&) = delete;

    // Calls fn(i) once for every i in [0, n) and returns when all calls are done.
    void run(int64_t n, const std::function<void(int64_t)>& fn);

    int workers() const { return nw_; }
    const CpuPoolOptions& options() const { return opt_; }

private:
    void worker(int index);
    void consume(int64_t n, int64_t grain, const std::function<void(int64_t)>& fn);

    CpuPoolOptions opt_;
    int nw_ = 0;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_start_, cv_done_;
    const std::function<void(int64_t)>* fn_ = nullptr;   // published by gen_ (release/acquire)
    int64_t n_ = 0;
    int64_t grain_ = 1;
    std::atomic<int64_t> next_{0};
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> caller_waiting_{false};
    std::atomic<bool> stop_{false};
    int parked_ = 0;   // workers blocked on cv_start_ (under m_)
};

} // namespace nt

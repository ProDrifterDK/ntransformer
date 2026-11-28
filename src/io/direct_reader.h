#pragma once

// O_DIRECT reader pool over model files (DESIGN 2.3-2.4; DESIGN-v2b 9). Owner: T1.5; moved from
// src/model/qwen4exp/q4x_reader.h by S8a (namespace nt::io), shared by the expert store and the
// qwen4exp PLE store.
//
// A fixed pool of reader threads serves positional reads (pread) from files
// opened with O_DIRECT|O_RDONLY. Requests carry a priority: every queued
// DEMAND request is served before any PLE request, and every PLE request before
// any PREFETCH request. A request in flight is never preempted. set_prefetch_cap
// bounds the PREFETCH requests in flight.
//
// O_DIRECT needs the buffer address, the file offset and the length to be
// multiples of the file's DIO alignment (invariant I5). Callers read the
// aligned superset of an unaligned byte range: dio_span() gives the aligned
// [offset, offset + len) and in_off, the position of the first wanted byte
// inside the buffer. submit() rejects a misaligned request with
// std::invalid_argument before it reaches the kernel, which would answer EINVAL.
//
// When open(O_DIRECT) fails with EINVAL (a filesystem without direct I/O), the
// file falls back to buffered pread plus posix_fadvise(DONTNEED) on the range.
//
// Errors (short reads past EOF, pread failures, exceptions from the test hook)
// never escape a reader thread: they are recorded in the request's ReadGroup
// and passed to its callback; ReadGroup::wait() rethrows the first one.
//
// Thread safety: open_file() is called before the first submit(); submit(),
// ReadGroup and stats() are safe from any thread.

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace nt::io {

// Alignment used when statx(STATX_DIOALIGN) reports nothing.
constexpr size_t kDioFallbackAlign = 4096;

enum class ReadPriority : int { Demand = 0, Ple = 1, Prefetch = 2 };
constexpr int kReadPriorityCount = 3;

// The aligned superset of the byte range [off, off + len).
struct DioSpan {
    uint64_t offset = 0;   // off rounded down to align
    size_t   len = 0;      // (off + len) rounded up to align, minus offset
    size_t   in_off = 0;   // off - offset: where the wanted bytes start in the buffer
};
// align must be a power of two.
DioSpan dio_span(uint64_t off, size_t len, size_t align);
// Largest span length dio_span() can return for a range of len bytes.
inline size_t dio_span_max(size_t len, size_t align) {
    return (len + align - 1) / align * align + align;
}
inline size_t round_up(size_t v, size_t align) { return (v + align - 1) / align * align; }

// Completion counter shared by the requests of one batch. Reusable after
// wait() returns. Must outlive every request submitted against it.
class ReadGroup {
public:
    ReadGroup() = default;
    ReadGroup(const ReadGroup&) = delete;
    ReadGroup& operator=(const ReadGroup&) = delete;

    // Blocks until every request submitted against this group has finished.
    // Rethrows the first error, then clears it so the group can be reused.
    void wait();
    // True when no request of this group is pending.
    bool done() const { return pending_.load(std::memory_order_acquire) == 0; }
    // First error recorded so far, without waiting (null when none).
    std::exception_ptr error() const;

private:
    friend class Reader;
    void add();
    void finish(std::exception_ptr err);
    std::atomic<int> pending_{0};
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::exception_ptr err_;
};

// Part of a merged read: bytes [off, off + len) of the request go to dst (any alignment).
struct ReadPiece {
    size_t off = 0, len = 0;
    void*  dst = nullptr;
};

struct ReadRequest {
    int      file = -1;     // id returned by Reader::open_file
    uint64_t offset = 0;    // multiple of the file's dio_align
    size_t   len = 0;       // multiple of the file's dio_align, > 0
    void*    dst = nullptr; // multiple of the file's dio_mem_align, len bytes writable (unused with pieces)
    ReadPriority prio = ReadPriority::Demand;
    uint64_t tag = 0;       // caller data, passed back to the callback
    // Runs on the reader thread after the read, with null err on success.
    // Must not block on other reads; exceptions it throws are swallowed and
    // recorded in the group as the request's error.
    std::function<void(const ReadRequest&, std::exception_ptr err)> on_done;
    // Non-empty: one read of [offset, offset + len) into the reader thread's aligned bounce buffer, then each
    // piece copied out (larger requests read faster on the drive than the same bytes in separate ones).
    std::vector<ReadPiece> pieces;
};

struct ReaderConfig {
    int threads = 6;              // DESIGN default; reader_threads_from_env() reads Q4X_READERS
    bool force_buffered = false;  // tests: skip O_DIRECT even where supported
    // Tests only: runs on the reader thread before each pread. It may sleep to
    // inject latency, or throw to inject a reader failure.
    std::function<void(const ReadRequest&)> test_hook;
};

struct ReaderStats {
    uint64_t requests = 0;            // completed requests
    uint64_t bytes = 0;               // bytes read (aligned spans)
    uint64_t errors = 0;              // requests that finished with an error
    uint64_t by_prio[kReadPriorityCount] = {};
    double   busy_seconds = 0;        // summed time inside pread, all threads
};

class Reader {
public:
    explicit Reader(const ReaderConfig& cfg = {});
    ~Reader();   // drains queued requests, then joins the threads
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    // Opens path read-only (O_DIRECT unless forced buffered or unsupported).
    // Returns the file id; throws std::system_error when the file cannot be opened.
    int open_file(const std::string& path);
    bool is_direct(int file) const;
    size_t dio_align(int file) const;       // offset/length alignment (>= 512)
    size_t dio_mem_align(int file) const;   // buffer address alignment (>= dio_align)
    uint64_t file_size(int file) const;
    int file_count() const;
    int threads() const;

    // Queues one read. Validates I5 synchronously (std::invalid_argument).
    // group may be null when the callback alone tracks completion.
    void submit(const ReadRequest& req, ReadGroup* group);
    // Synchronous read on the calling thread (no queue, no callback, no hook).
    // Same I5 checks; throws std::system_error / std::runtime_error on failure.
    void read_now(int file, uint64_t offset, size_t len, void* dst);

    ReaderStats stats() const;
    // Requests queued but not yet picked up by a reader thread.
    size_t queued() const;
    // At most n PREFETCH requests in flight at once (0 = no cap, the default); the rest wait in the queue while
    // DEMAND and PLE requests still go to any idle reader. A request in flight is never preempted, so on a drive
    // that shares its bandwidth between the requests it holds, this bounds how much a prefetch slows the demand
    // reads submitted after it (y7: a decode's next-layer prefetch). Takes effect at the next pick.
    void set_prefetch_cap(int n);
    // Removes the queued (not started) requests of priority prio that pred accepts and returns them; their
    // on_done is NOT called and no group is finished (the caller owns their completion; use it only for
    // group-less requests). A request in flight is never affected.
    std::vector<ReadRequest> cancel_queued(ReadPriority prio, const std::function<bool(const ReadRequest&)>& pred);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Reads env Q4X_READERS (1..64) or returns fallback.
int reader_threads_from_env(int fallback);

} // namespace nt::io

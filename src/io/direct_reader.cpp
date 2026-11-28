// O_DIRECT reader pool. Owner: T1.5; moved from src/model/qwen4exp/q4x_reader.cpp by S8a.

#include "direct_reader.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

namespace nt::io {

DioSpan dio_span(uint64_t off, size_t len, size_t align) {
    if (!align || (align & (align - 1)))
        throw std::invalid_argument("dio_span: alignment must be a power of two");
    DioSpan s;
    s.offset = off & ~(uint64_t)(align - 1);
    const uint64_t end = (off + len + align - 1) & ~(uint64_t)(align - 1);
    s.len = (size_t)(end - s.offset);
    s.in_off = (size_t)(off - s.offset);
    return s;
}

int reader_threads_from_env(int fallback) {
    const char* v = std::getenv("Q4X_READERS");
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v || *end || n < 1 || n > 64) return fallback;
    return (int)n;
}

// ---------------------------------------------------------------- ReadGroup

void ReadGroup::add() { pending_.fetch_add(1, std::memory_order_acq_rel); }

void ReadGroup::finish(std::exception_ptr err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (err && !err_) err_ = err;
    if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) cv_.notify_all();
}

void ReadGroup::wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return pending_.load(std::memory_order_acquire) == 0; });
    if (err_) {
        auto e = err_;
        err_ = nullptr;
        std::rethrow_exception(e);
    }
}

std::exception_ptr ReadGroup::error() const {
    std::lock_guard<std::mutex> lk(mu_);
    return err_;
}

// ------------------------------------------------------------------- Reader

namespace {

struct File {
    int fd = -1;
    bool direct = false;
    size_t align = kDioFallbackAlign;
    size_t mem_align = kDioFallbackAlign;
    uint64_t size = 0;
    std::string path;
};

struct Pending {
    ReadRequest req;
    ReadGroup* group = nullptr;
    int64_t t_submit = 0;   // steady_clock ns (Q4X_READ_TRACE)
};

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Q4X_READ_TRACE (diagnostic): one record per completed request, written as TSV when the reader is destroyed.
struct TraceRec {
    int64_t t_submit, t_start, t_end;
    uint64_t len;
    int prio, pieces;
};

void query_dio_alignment(File& f) {
    struct statx stx {};
    if (statx(f.fd, "", AT_EMPTY_PATH, STATX_DIOALIGN | STATX_SIZE, &stx) == 0) {
        if (stx.stx_mask & STATX_SIZE) f.size = stx.stx_size;
        if ((stx.stx_mask & STATX_DIOALIGN) && stx.stx_dio_offset_align) {
            f.align = std::max<size_t>(stx.stx_dio_offset_align, 512);
            // The kernel may accept buffers aligned to as little as 4 B; I5 keeps
            // buffers on the offset alignment so code stays portable across devices.
            f.mem_align = std::max<size_t>(stx.stx_dio_mem_align, f.align);
            return;
        }
    }
    struct stat st {};
    if (fstat(f.fd, &st) == 0) f.size = (uint64_t)st.st_size;
    f.align = kDioFallbackAlign;
    f.mem_align = kDioFallbackAlign;
}

// Reads exactly len bytes or throws. Retries on EINTR and partial reads.
void pread_full(const File& f, uint64_t offset, size_t len, void* dst) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(f.fd, p + done, len - done, (off_t)(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(),
                                    "direct reader: pread " + f.path + " @" + std::to_string(offset + done));
        }
        if (r == 0)
            throw std::runtime_error("direct reader: short read (EOF) " + f.path + " @" +
                                     std::to_string(offset + done) + " len " + std::to_string(len));
        done += (size_t)r;
        // O_DIRECT partial reads end on an aligned boundary; a buffered one may not,
        // and the retry below stays correct either way.
    }
    if (!f.direct) posix_fadvise(f.fd, (off_t)offset, (off_t)len, POSIX_FADV_DONTNEED);
}

} // namespace

struct Reader::Impl {
    ReaderConfig cfg;
    std::vector<File> files;
    std::vector<std::thread> workers;

    mutable std::mutex mu;
    std::condition_variable cv;
    std::deque<Pending> queues[kReadPriorityCount];
    bool stop = false;
    int pf_cap = 0;       // set_prefetch_cap (0 = none)
    int pf_running = 0;   // PREFETCH requests picked and not finished

    std::atomic<uint64_t> requests{0}, bytes{0}, errors{0};
    std::atomic<uint64_t> by_prio[kReadPriorityCount] = {};
    std::atomic<uint64_t> busy_ns{0};

    std::string trace_path;   // Q4X_READ_TRACE
    std::mutex trace_mu;
    std::vector<TraceRec> trace;

    const File& file(int id) const {
        if (id < 0 || id >= (int)files.size()) throw std::out_of_range("direct reader: bad file id");
        return files[(size_t)id];
    }

    // Invariant I5: every O_DIRECT buffer address, offset and length is a
    // multiple of the DIO alignment. Checked in every build: the kernel answers
    // EINVAL otherwise, and on a buffered fallback file a bug would go unseen.
    void check_i5(const File& f, uint64_t offset, size_t len, const void* dst) const {
        if (!len) throw std::invalid_argument("direct reader: zero-length read");
        if (!dst) throw std::invalid_argument("direct reader: null destination");
        if ((offset % f.align) || (len % f.align) || ((uintptr_t)dst % f.mem_align))
            throw std::invalid_argument("direct reader: I5 violated: offset " + std::to_string(offset) +
                                        " len " + std::to_string(len) + " dst%" +
                                        std::to_string((uintptr_t)dst % f.mem_align) + " vs align " +
                                        std::to_string(f.align) + "/" + std::to_string(f.mem_align));
        if (offset + len > f.size)
            throw std::invalid_argument("direct reader: read past EOF of " + f.path);
    }

    // The queue a reader may take from now (caller holds mu): the first non-empty one in priority order, PREFETCH
    // only below the cap; -1 when none.
    int pickable() const {
        for (int p = 0; p < kReadPriorityCount; ++p)
            if (!queues[p].empty() &&
                (p != (int)ReadPriority::Prefetch || pf_cap <= 0 || pf_running < pf_cap))
                return p;
        return -1;
    }

    void worker() {
        for (;;) {
            Pending job;
            {
                std::unique_lock<std::mutex> lk(mu);
                // On stop the queues are still drained: a capped request waits for a running one to finish.
                cv.wait(lk, [&] {
                    if (pickable() >= 0) return true;
                    if (!stop) return false;
                    for (auto& q : queues) if (!q.empty()) return false;
                    return true;
                });
                const int p = pickable();
                if (p < 0) return;   // stop requested and every queue drained
                job = std::move(queues[p].front());
                queues[p].pop_front();
                if (p == (int)ReadPriority::Prefetch) ++pf_running;
            }
            run(job);
            if (job.req.prio == ReadPriority::Prefetch) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    --pf_running;
                }
                cv.notify_all();   // a capped request (or a stopping reader waiting for it) may go on now
            }
        }
    }

    void run(Pending& job) {
        std::exception_ptr err;
        try {
            if (cfg.test_hook) cfg.test_hook(job.req);
            const File& f = file(job.req.file);
            const auto t0 = std::chrono::steady_clock::now();
            if (job.req.pieces.empty()) {
                pread_full(f, job.req.offset, job.req.len, job.req.dst);
            } else {   // merged read: this thread's bounce buffer, kept for its next one
                thread_local std::unique_ptr<uint8_t, decltype(&std::free)> bounce(nullptr, &std::free);
                thread_local size_t cap = 0;
                if (job.req.len > cap) {
                    void* p = nullptr;
                    const size_t want = round_up(job.req.len, size_t(1) << 20);
                    if (posix_memalign(&p, std::max<size_t>(f.mem_align, 4096), want) != 0) throw std::bad_alloc();
                    bounce.reset(static_cast<uint8_t*>(p));
                    cap = want;
                }
                pread_full(f, job.req.offset, job.req.len, bounce.get());
                for (const ReadPiece& pc : job.req.pieces) std::memcpy(pc.dst, bounce.get() + pc.off, pc.len);
            }
            const auto t1 = std::chrono::steady_clock::now();
            busy_ns.fetch_add((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(),
                              std::memory_order_relaxed);
            bytes.fetch_add(job.req.len, std::memory_order_relaxed);
            if (!trace_path.empty()) {
                const TraceRec rec{job.t_submit,
                                   std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count(),
                                   std::chrono::duration_cast<std::chrono::nanoseconds>(t1.time_since_epoch()).count(),
                                   (uint64_t)job.req.len, (int)job.req.prio, (int)job.req.pieces.size()};
                std::lock_guard<std::mutex> lk(trace_mu);
                trace.push_back(rec);
            }
        } catch (...) {
            err = std::current_exception();
        }
        if (job.req.on_done) {
            try {
                job.req.on_done(job.req, err);
            } catch (...) {
                if (!err) err = std::current_exception();
            }
        }
        if (err) errors.fetch_add(1, std::memory_order_relaxed);
        requests.fetch_add(1, std::memory_order_relaxed);
        by_prio[(int)job.req.prio].fetch_add(1, std::memory_order_relaxed);
        if (job.group) job.group->finish(err);
    }
};

Reader::Reader(const ReaderConfig& cfg) : impl_(std::make_unique<Impl>()) {
    impl_->cfg = cfg;
    if (const char* v = std::getenv("Q4X_READ_TRACE"); v && *v) impl_->trace_path = v;
    const int n = std::clamp(cfg.threads, 1, 64);
    impl_->workers.reserve((size_t)n);
    for (int i = 0; i < n; ++i) impl_->workers.emplace_back([this] { impl_->worker(); });
}

Reader::~Reader() {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop = true;
    }
    impl_->cv.notify_all();
    for (auto& t : impl_->workers) t.join();
    for (auto& f : impl_->files) if (f.fd >= 0) ::close(f.fd);
    if (!impl_->trace_path.empty()) {
        // diagnostic: t_submit t_start t_end (steady_clock ns), bytes, priority, merged pieces (0 = one part)
        if (FILE* f = std::fopen(impl_->trace_path.c_str(), "w")) {
            for (const TraceRec& r : impl_->trace)
                std::fprintf(f, "%lld\t%lld\t%lld\t%llu\t%d\t%d\n", (long long)r.t_submit, (long long)r.t_start,
                             (long long)r.t_end, (unsigned long long)r.len, r.prio, r.pieces);
            std::fclose(f);
        }
    }
}

int Reader::open_file(const std::string& path) {
    File f;
    f.path = path;
    if (!impl_->cfg.force_buffered) {
        f.fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (f.fd >= 0) f.direct = true;
        else if (errno != EINVAL)
            throw std::system_error(errno, std::generic_category(), "direct reader: open " + path);
    }
    if (f.fd < 0) {
        f.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (f.fd < 0) throw std::system_error(errno, std::generic_category(), "direct reader: open " + path);
    }
    query_dio_alignment(f);
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->files.push_back(std::move(f));
    return (int)impl_->files.size() - 1;
}

bool Reader::is_direct(int file) const { return impl_->file(file).direct; }
size_t Reader::dio_align(int file) const { return impl_->file(file).align; }
size_t Reader::dio_mem_align(int file) const { return impl_->file(file).mem_align; }
uint64_t Reader::file_size(int file) const { return impl_->file(file).size; }
int Reader::file_count() const { return (int)impl_->files.size(); }
int Reader::threads() const { return (int)impl_->workers.size(); }

void Reader::submit(const ReadRequest& req, ReadGroup* group) {
    const File& f = impl_->file(req.file);
    // A merged read's pieces are copied out of the aligned bounce buffer: only offset and length are I5's.
    impl_->check_i5(f, req.offset, req.len, req.pieces.empty() ? req.dst : reinterpret_cast<void*>(f.mem_align));
    for (const ReadPiece& pc : req.pieces)
        if (!pc.dst || !pc.len || pc.off + pc.len > req.len)
            throw std::invalid_argument("direct reader: merged read piece outside the request");
    const int p = (int)req.prio;
    if (p < 0 || p >= kReadPriorityCount) throw std::invalid_argument("direct reader: bad priority");
    if (group) group->add();
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->queues[p].push_back(Pending{req, group, impl_->trace_path.empty() ? 0 : now_ns()});
    }
    impl_->cv.notify_one();
}

void Reader::read_now(int file, uint64_t offset, size_t len, void* dst) {
    const File& f = impl_->file(file);
    impl_->check_i5(f, offset, len, dst);
    pread_full(f, offset, len, dst);
}

ReaderStats Reader::stats() const {
    ReaderStats s;
    s.requests = impl_->requests.load();
    s.bytes = impl_->bytes.load();
    s.errors = impl_->errors.load();
    for (int i = 0; i < kReadPriorityCount; ++i) s.by_prio[i] = impl_->by_prio[i].load();
    s.busy_seconds = (double)impl_->busy_ns.load() * 1e-9;
    return s;
}

std::vector<ReadRequest> Reader::cancel_queued(ReadPriority prio,
                                               const std::function<bool(const ReadRequest&)>& pred) {
    const int p = (int)prio;
    if (p < 0 || p >= kReadPriorityCount) throw std::invalid_argument("direct reader: bad priority");
    std::vector<ReadRequest> out;
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto& q = impl_->queues[p];
    for (auto it = q.begin(); it != q.end();) {
        if (!it->group && pred(it->req)) {
            out.push_back(std::move(it->req));
            it = q.erase(it);
        } else {
            ++it;
        }
    }
    return out;
}

void Reader::set_prefetch_cap(int n) {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->pf_cap = std::max(0, n);
    }
    impl_->cv.notify_all();
}

size_t Reader::queued() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    size_t n = 0;
    for (auto& q : impl_->queues) n += q.size();
    return n;
}

} // namespace nt::io

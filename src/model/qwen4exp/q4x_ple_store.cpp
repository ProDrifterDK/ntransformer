// qwen4exp PLE row store. Owner: T1.6.

#include "q4x_ple_store.h"

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <mutex>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace nt::q4x {

using io::DioSpan;
using io::ReadGroup;
using io::ReadPriority;
using io::ReadRequest;
using io::Reader;
using io::dio_span;
using io::dio_span_max;
using io::round_up;

namespace {
constexpr uint32_t kNil = 0xffffffffu;
}

size_t ple_lru_rows_from_env(size_t row_bytes, size_t fallback_rows) {
    if (!row_bytes) return fallback_rows;
    const char* v = std::getenv("Q4X_PLE_LRU_MB");
    if (!v || !*v) return fallback_rows;
    char* end = nullptr;
    const long mb = std::strtol(v, &end, 10);
    if (end == v || *end || mb < 1 || mb > 65536) return fallback_rows;
    const size_t bytes = (size_t)mb * (size_t(1) << 20);
    const size_t rows = bytes / row_bytes;
    return rows ? rows : 1;
}

struct PleRowStore::Impl {
    Reader* reader = nullptr;
    PleStoreConfig cfg{};
    size_t align = 0;        // file dio_align (DESIGN 2.2: statx, 4 KiB fallback)
    size_t mem_align = 0;    // file dio_mem_align
    size_t span_stride = 0;  // staging bytes per row, a multiple of mem_align
    uint64_t table_end = 0;
    uint64_t readable_rows = 0;   // rows whose full aligned span fits in the file

    // LRU over fixed slab slots: slot i holds one row at slab + i * row_bytes,
    // nodes[i] is its list node. mru/lru_ are list ends (kNil when empty).
    struct Node {
        uint64_t row = 0;
        uint32_t prev = kNil, next = kNil;
    };
    std::vector<uint8_t> slab;
    std::vector<Node> nodes;
    std::vector<uint32_t> free_slots;
    std::unordered_map<uint64_t, uint32_t> map;   // row -> slot
    uint32_t mru = kNil, lru_ = kNil;
    size_t used = 0;

    struct AlignedDeleter {
        void operator()(uint8_t* p) const { ::free(p); }
    };
    std::unique_ptr<uint8_t[], AlignedDeleter> stage;   // wave_rows * span_stride

    mutable std::mutex mu;
    uint64_t batches = 0, rows = 0, lru_hits = 0, lru_misses = 0;
    uint64_t reads = 0, read_bytes = 0, straddle_reads = 0, evictions = 0;

    // --- intrusive LRU list (mu held) ------------------------------------

    void unlink(uint32_t s) {
        Node& n = nodes[s];
        if (n.prev != kNil) nodes[n.prev].next = n.next; else mru = n.next;
        if (n.next != kNil) nodes[n.next].prev = n.prev; else lru_ = n.prev;
        n.prev = n.next = kNil;
    }

    void push_front(uint32_t s) {
        Node& n = nodes[s];
        n.prev = kNil;
        n.next = mru;
        if (mru != kNil) nodes[mru].prev = s;
        mru = s;
        if (lru_ == kNil) lru_ = s;
    }

    void touch(uint32_t s) {
        if (mru != s) {
            unlink(s);
            push_front(s);
        }
    }

    // Inserts (or refreshes) row's bytes from src; evicts the LRU tail when
    // full. Returns the slot holding the row (L2: the caller copies out
    // before another insert can evict it).
    uint32_t insert(uint64_t row, const uint8_t* src) {
        const size_t rb = cfg.row_bytes;
        auto it = map.find(row);
        if (it != map.end()) {
            touch(it->second);
            std::memcpy(&slab[size_t(it->second) * rb], src, rb);
            return it->second;
        }
        uint32_t slot;
        if (!free_slots.empty()) {
            slot = free_slots.back();
            free_slots.pop_back();
        } else if (used < cfg.lru_max_rows) {
            slot = (uint32_t)used++;
        } else {
            if (lru_ == kNil) throw std::logic_error("q4x ple store: LRU full with no victim");
            slot = lru_;
            unlink(slot);
            map.erase(nodes[slot].row);
            ++evictions;
        }
        map[row] = slot;
        nodes[slot].row = row;
        std::memcpy(&slab[size_t(slot) * rb], src, rb);
        push_front(slot);
        return slot;
    }
};

PleRowStore::PleRowStore(Reader& reader, const PleStoreConfig& cfg)
    : impl_(std::make_unique<Impl>()) {
    Impl& I = *impl_;
    if (cfg.file < 0 || cfg.file >= reader.file_count())
        throw std::invalid_argument("q4x ple store: bad file id");
    if (!cfg.n_rows) throw std::invalid_argument("q4x ple store: n_rows is 0");
    if (!cfg.row_bytes) throw std::invalid_argument("q4x ple store: row_bytes is 0");
    if (cfg.wave_rows == 0) throw std::invalid_argument("q4x ple store: wave_rows is 0");
    if (cfg.n_rows > (UINT64_MAX - cfg.table_offset) / cfg.row_bytes)
        throw std::invalid_argument("q4x ple store: table offset overflow");
    if (cfg.lru_max_rows >= kNil)
        throw std::invalid_argument("q4x ple store: lru_max_rows too large");

    I.reader = &reader;
    I.cfg = cfg;
    if (!I.cfg.lru_max_rows) {
        const size_t def_rows = std::max<size_t>(1, (size_t(64) << 20) / cfg.row_bytes);
        I.cfg.lru_max_rows = ple_lru_rows_from_env(cfg.row_bytes, def_rows);
    }
    I.align = reader.dio_align(cfg.file);
    I.mem_align = reader.dio_mem_align(cfg.file);
    I.table_end = cfg.table_offset + cfg.n_rows * (uint64_t)cfg.row_bytes;
    if (I.table_end > reader.file_size(cfg.file))
        throw std::logic_error("q4x ple store: table does not fit in its file");

    // Rows whose aligned span crosses EOF cannot be read as one O_DIRECT
    // request (the reader rejects a read past EOF, I5). The GGUF table ends
    // flush with its shard, so the padding tail rows past the head ranges are
    // unreachable; the hash never addresses them (rows_needed is 90 rows
    // below n_rows on the real Q8_0 file).
    {
        const uint64_t size = reader.file_size(cfg.file);
        const uint64_t last_span_end = size & ~((uint64_t)I.align - 1);
        uint64_t bytes = last_span_end > cfg.table_offset ? last_span_end - cfg.table_offset : 0;
        I.readable_rows = std::min(cfg.n_rows, bytes / cfg.row_bytes);
    }

    // One staging slot per in-flight row: the worst-case aligned span, padded
    // to the buffer alignment so every dst the reader sees is DIO-aligned (I5).
    const size_t span = dio_span_max(cfg.row_bytes, I.align);
    if (span > SIZE_MAX / cfg.wave_rows || I.mem_align > SIZE_MAX / cfg.wave_rows)
        throw std::invalid_argument("q4x ple store: wave too large");
    I.span_stride = round_up(span, I.mem_align);
    void* p = nullptr;
    if (::posix_memalign(&p, I.mem_align > 0 ? I.mem_align : sizeof(void*),
                         cfg.wave_rows * I.span_stride))
        throw std::bad_alloc();
    I.stage.reset(static_cast<uint8_t*>(p));

    I.nodes.assign(I.cfg.lru_max_rows, Impl::Node{});
    I.slab.assign(size_t(I.cfg.lru_max_rows) * cfg.row_bytes, 0);
}

PleRowStore::~PleRowStore() = default;

uint64_t PleRowStore::row_offset(uint64_t row) const {
    if (row >= impl_->cfg.n_rows)
        throw std::out_of_range("q4x ple store: row " + std::to_string(row) + " >= n_rows");
    return impl_->cfg.table_offset + row * (uint64_t)impl_->cfg.row_bytes;
}

DioSpan PleRowStore::row_span(uint64_t row) const {
    return dio_span(row_offset(row), impl_->cfg.row_bytes, impl_->align);
}

bool PleRowStore::row_straddles(uint64_t row) const {
    return row_span(row).len > impl_->align;
}

size_t PleRowStore::row_bytes() const { return impl_->cfg.row_bytes; }
uint64_t PleRowStore::n_rows() const { return impl_->cfg.n_rows; }
uint64_t PleRowStore::readable_rows() const { return impl_->readable_rows; }
size_t PleRowStore::lru_max_rows() const { return impl_->cfg.lru_max_rows; }
size_t PleRowStore::dio_align() const { return impl_->align; }

PleBatchStats PleRowStore::fetch_rows(const uint64_t* rows, size_t n, void* dst) {
    Impl& I = *impl_;
    const size_t rb = I.cfg.row_bytes;
    auto* out = static_cast<uint8_t*>(dst);
    const auto t0 = std::chrono::steady_clock::now();

    // L4: reject every unreadable row before touching the reader.
    for (size_t i = 0; i < n; ++i)
        if (rows[i] >= I.readable_rows)
            throw std::out_of_range("q4x ple store: row " + std::to_string(rows[i]) +
                                    " >= readable_rows (" + std::to_string(I.readable_rows) + ")");

    PleBatchStats bs;
    bs.rows = n;

    // Pass 1: serve the LRU hits and collect the distinct misses.
    std::unordered_map<uint64_t, std::vector<size_t>> want;   // miss row -> dst slots
    {
        std::lock_guard<std::mutex> lk(I.mu);
        ++I.batches;
        I.rows += n;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t r = rows[i];
            auto it = I.map.find(r);
            if (it != I.map.end()) {
                I.touch(it->second);
                std::memcpy(out + i * rb, &I.slab[size_t(it->second) * rb], rb);
                ++bs.lru_hits;
                ++I.lru_hits;
            } else {
                want[r].push_back(i);
            }
        }
        I.lru_misses += want.size();
    }
    if (want.empty()) {
        bs.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return bs;
    }

    // Pass 2: read the misses, deterministic ascending row order, in waves of
    // wave_rows so staging stays bounded for prefill-sized batches.
    std::vector<uint64_t> miss;
    miss.reserve(want.size());
    for (const auto& w : want) miss.push_back(w.first);
    std::sort(miss.begin(), miss.end());

    std::vector<DioSpan> spans;
    spans.reserve(I.cfg.wave_rows);
    size_t done = 0;
    while (done < miss.size()) {
        const size_t k = std::min(I.cfg.wave_rows, miss.size() - done);
        spans.resize(k);
        ReadGroup group;
        for (size_t j = 0; j < k; ++j) {
            const DioSpan sp = row_span(miss[done + j]);
            spans[j] = sp;
            ReadRequest req;
            req.file = I.cfg.file;
            req.offset = sp.offset;
            req.len = sp.len;
            req.dst = I.stage.get() + j * I.span_stride;
            req.prio = ReadPriority::Ple;
            req.tag = miss[done + j];
            I.reader->submit(req, &group);
            ++bs.reads;
            bs.read_bytes += sp.len;
            if (sp.len > I.align) ++bs.straddle_reads;
        }
        // L4: a failed read rethrows here, before anything is cached for it.
        group.wait();
        {
            std::lock_guard<std::mutex> lk(I.mu);
            for (size_t j = 0; j < k; ++j) {
                const uint64_t r = miss[done + j];
                const uint8_t* src = I.stage.get() + j * I.span_stride + spans[j].in_off;
                const uint32_t slot = I.insert(r, src);
                // L2/L3: every duplicate is copied from the entry that was
                // just filled, before the next insert can evict it.
                for (size_t i : want[r])
                    std::memcpy(out + i * rb, &I.slab[size_t(slot) * rb], rb);
            }
        }
        done += k;
    }

    {
        std::lock_guard<std::mutex> lk(I.mu);
        I.reads += bs.reads;
        I.read_bytes += bs.read_bytes;
        I.straddle_reads += bs.straddle_reads;
    }
    bs.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return bs;
}

PleStoreStats PleRowStore::stats() const {
    Impl& I = *impl_;
    std::lock_guard<std::mutex> lk(I.mu);
    PleStoreStats s;
    s.batches = I.batches;
    s.rows = I.rows;
    s.lru_hits = I.lru_hits;
    s.lru_misses = I.lru_misses;
    s.reads = I.reads;
    s.read_bytes = I.read_bytes;
    s.straddle_reads = I.straddle_reads;
    s.evictions = I.evictions;
    s.lru_rows = I.map.size();
    return s;
}

} // namespace nt::q4x

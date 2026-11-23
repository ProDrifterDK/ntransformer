// qwen4exp expert streamer. Owner: T1.5, then T2.3 and T4.2.

#include "q4x_streamer.h"

#include <algorithm>
#include <condition_variable>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace nt::q4x {

namespace {

[[noreturn]] void invariant_failed(const char* inv, const std::string& what) {
    throw std::logic_error(std::string("q4x streamer: ") + inv + " violated: " + what);
}
#define Q4X_INVARIANT(cond, inv, what) \
    do { if (!(cond)) invariant_failed(inv, what); } while (0)

void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("q4x streamer: ") + what + ": " + cudaGetErrorString(e));
}

// True when ev was never recorded or has completed.
bool event_done(cudaEvent_t ev, bool set) {
    if (!set) return true;
    const cudaError_t e = cudaEventQuery(ev);
    if (e == cudaSuccess) return true;
    if (e == cudaErrorNotReady) return false;
    cuda_check(e, "cudaEventQuery");
    return false;
}

constexpr size_t kDevPartAlign = 256;
constexpr size_t npos = SIZE_MAX;

// SLRU over integer keys (the policy of ds41::ExpertCacheIndex: a hit in a later
// batch promotes a probation entry to the protected segment), plus what that
// class cannot do: victim choice that skips slots a predicate rejects (fenced
// or busy slots, I1/I2), and erase of a single key.
class TierIndex {
public:
    void configure(size_t capacity, int protected_percent) {
        if (!capacity || protected_percent < 0 || protected_percent >= 100)
            throw std::invalid_argument("q4x streamer: invalid tier capacity/policy");
        capacity_ = capacity;
        protected_limit_ = capacity * (size_t)protected_percent / 100;
        free_.clear();
        for (size_t s = capacity; s-- > 0;) free_.push_back(s);   // slot 0 first
        map_.reserve(capacity);
    }
    size_t find(uint64_t key) const {
        auto it = map_.find(key);
        return it == map_.end() ? npos : it->second.slot;
    }
    void touch(uint64_t key, uint64_t batch) {
        Entry& e = map_.at(key);
        const bool reused = e.batch != batch;
        e.batch = batch;
        if (e.prot) {
            protected_.splice(protected_.begin(), protected_, e.pos);
        } else if (protected_limit_ && reused) {
            protected_.splice(protected_.begin(), probation_, e.pos);
            e.prot = true;
            if (protected_.size() > protected_limit_) {
                Entry& d = map_.at(protected_.back());
                probation_.splice(probation_.begin(), protected_, d.pos);
                d.prot = false;
            }
        } else {
            probation_.splice(probation_.begin(), probation_, e.pos);
        }
    }
    // can_evict(slot) -> bool. Returns npos when nothing is free or evictable.
    template <class F>
    size_t insert(uint64_t key, uint64_t batch, F&& can_evict, uint64_t* evicted) {
        *evicted = UINT64_MAX;
        size_t slot = npos;
        if (!free_.empty()) {
            slot = free_.back();
            free_.pop_back();
        } else {
            for (std::list<uint64_t>* q : {&probation_, &protected_}) {
                for (auto it = q->end(); it != q->begin();) {
                    --it;
                    Entry& e = map_.at(*it);
                    if (!can_evict(e.slot)) continue;
                    slot = e.slot;
                    *evicted = *it;
                    map_.erase(*it);
                    q->erase(it);
                    break;
                }
                if (slot != npos) break;
            }
            if (slot == npos) return npos;
        }
        probation_.push_front(key);
        map_.emplace(key, Entry{slot, probation_.begin(), batch, false});
        return slot;
    }
    void erase(uint64_t key) {
        auto it = map_.find(key);
        if (it == map_.end()) return;
        (it->second.prot ? protected_ : probation_).erase(it->second.pos);
        free_.push_back(it->second.slot);
        map_.erase(it);
    }
    size_t capacity() const { return capacity_; }

private:
    struct Entry {
        size_t slot;
        std::list<uint64_t>::iterator pos;
        uint64_t batch;
        bool prot;
    };
    size_t capacity_ = 0, protected_limit_ = 0;
    std::vector<size_t> free_;
    std::list<uint64_t> probation_, protected_;
    std::unordered_map<uint64_t, Entry> map_;
};

enum class RamState : int { Free = 0, Reading, Ready, Failed };

struct RamSlot {
    uint8_t* host = nullptr;
    RamState state = RamState::Free;
    uint64_t key = UINT64_MAX;
    bool claimed = false;          // held by the current demand batch (I2)
    int reads_left = 0;
    // Per part (T2.3): requests still reading, and whether the part's H2D is already
    // enqueued. A demand miss copies each part as soon as its own reads land, so the copy
    // of gate/up overlaps the read of down and the per-layer H2D tail is one part, not one
    // expert. The slot stays READING (and claimed, so never stolen: I2) until every part is in.
    int part_left[kMaxExpertParts] = {};
    bool part_copied[kMaxExpertParts] = {};
    std::exception_ptr err;
    size_t in_off[kMaxExpertParts] = {};
    cudaEvent_t fence = nullptr;   // last H2D that reads this slot
    bool fence_set = false;
};

struct VramSlot {
    uint8_t* dev = nullptr;
    uint64_t key = UINT64_MAX;
    uint64_t batch = 0;            // last batch that reserved this slot
    cudaEvent_t copy_done = nullptr;
    cudaEvent_t fence = nullptr;   // consumer done (end_layer)
    uint64_t fence_seq = 0;
    bool copy_set = false, fence_set = false;
};

struct Item {
    ExpertRef ref;
    size_t ram_slot = npos;   // RAM slot feeding the H2D (VRAM misses only)
    int primary = -1;         // first occurrence of a repeated id
};

} // namespace

struct Streamer::Impl {
    StreamerConfig cfg;
    Reader& reader;
    std::vector<size_t> part_len, part_dev_off, part_host_off, part_host_cap;
    size_t vram_slot_bytes = 0, ram_slot_bytes = 0;

    std::vector<uint8_t*> ram_arenas;
    uint8_t* vram_arena = nullptr;
    std::vector<RamSlot> ram;
    std::vector<VramSlot> vram;
    TierIndex ram_idx, vram_idx;
    cudaStream_t copy_stream = nullptr;

    mutable std::mutex mu;
    std::condition_variable cv;
    int inflight_reads = 0;

    bool active = false;
    uint64_t batch_id = 0;
    uint64_t fence_seq = 0;
    std::vector<Item> items;
    std::vector<int> pending;   // primary items whose H2D is not enqueued yet
    StreamerStats st;

    Impl(const StreamerConfig& c, Reader& r) : cfg(c), reader(r) {}

    ~Impl() {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return inflight_reads == 0; });
        }
        // Teardown is best effort: errors here have no caller to report to.
        if (copy_stream) (void)cudaStreamSynchronize(copy_stream);
        for (auto& v : vram) {
            if (v.fence) {
                if (v.fence_set) (void)cudaEventSynchronize(v.fence);
                (void)cudaEventDestroy(v.fence);
            }
            if (v.copy_done) (void)cudaEventDestroy(v.copy_done);
        }
        for (auto& s : ram) if (s.fence) (void)cudaEventDestroy(s.fence);
        if (vram_arena) (void)cudaFree(vram_arena);
        for (auto* a : ram_arenas) (void)cudaFreeHost(a);
        if (copy_stream) (void)cudaStreamDestroy(copy_stream);
    }

    uint64_t key_of(int layer, int expert) const {
        Q4X_INVARIANT(layer >= 0 && layer < cfg.n_layers && expert >= 0 && expert < cfg.n_experts, "I3",
                      "key out of range: layer " + std::to_string(layer) + " expert " + std::to_string(expert));
        return (uint64_t)layer * (uint64_t)cfg.n_experts + (uint64_t)expert;
    }

    void init() {
        if (cfg.n_layers <= 0 || cfg.n_experts <= 0 || (int)cfg.layers.size() != cfg.n_layers)
            throw std::invalid_argument("q4x streamer: layers/experts mismatch");
        if (!cfg.vram_slots || !cfg.ram_slots) throw std::invalid_argument("q4x streamer: empty tier");
        if (!cfg.io_align || (cfg.io_align & (cfg.io_align - 1)))
            throw std::invalid_argument("q4x streamer: io_align must be a power of two");
        if (cfg.read_chunk % cfg.io_align)
            throw std::invalid_argument("q4x streamer: read_chunk must be a multiple of io_align");
        const size_t np = cfg.layers[0].size();
        if (np < 1 || np > (size_t)kMaxExpertParts) throw std::invalid_argument("q4x streamer: 1..3 parts per expert");
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& parts = cfg.layers[(size_t)l];
            if (parts.size() != np) throw std::invalid_argument("q4x streamer: part count differs across layers");
            for (size_t p = 0; p < np; ++p) {
                const auto& t = parts[p];
                if (!t.len || t.len != cfg.layers[0][p].len)
                    throw std::invalid_argument("q4x streamer: part length differs across layers");
                if (t.file < 0 || t.file >= reader.file_count()) throw std::invalid_argument("q4x streamer: bad file id");
                // I5 holds for every span only if io_align covers the file's DIO rules.
                if (cfg.io_align % reader.dio_align(t.file) || cfg.io_align % reader.dio_mem_align(t.file))
                    throw std::invalid_argument("q4x streamer: io_align below the file's DIO alignment");
                const uint64_t last = t.base + (uint64_t)(cfg.n_experts - 1) * t.stride + t.len;
                if (last > reader.file_size(t.file)) throw std::invalid_argument("q4x streamer: expert tensor past EOF");
            }
        }
        size_t dev = 0, host = 0;
        for (size_t p = 0; p < np; ++p) {
            const size_t len = cfg.layers[0][p].len;
            part_len.push_back(len);
            part_dev_off.push_back(dev);
            dev += round_up(len, kDevPartAlign);
            part_host_off.push_back(host);
            part_host_cap.push_back(dio_span_max(len, cfg.io_align));
            host += part_host_cap.back();
        }
        vram_slot_bytes = dev;
        ram_slot_bytes = host;   // a multiple of io_align: slot bases stay aligned (I5)

        cuda_check(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "cudaStreamCreate");

        ram.resize(cfg.ram_slots);
        const size_t per_arena = std::max<size_t>(1, cfg.ram_arena_bytes / ram_slot_bytes);
        for (size_t s = 0; s < cfg.ram_slots; s += per_arena) {
            const size_t n = std::min(per_arena, cfg.ram_slots - s);
            void* p = nullptr;
            cuda_check(cudaHostAlloc(&p, n * ram_slot_bytes, cudaHostAllocDefault), "cudaHostAlloc (RAM tier)");
            ram_arenas.push_back(static_cast<uint8_t*>(p));
            for (size_t i = 0; i < n; ++i) {
                ram[s + i].host = static_cast<uint8_t*>(p) + i * ram_slot_bytes;
                Q4X_INVARIANT((uintptr_t)ram[s + i].host % cfg.io_align == 0, "I5", "pinned slot not aligned");
            }
        }
        for (auto& r : ram) cuda_check(cudaEventCreateWithFlags(&r.fence, cudaEventDisableTiming), "cudaEventCreate");

        void* d = nullptr;
        cuda_check(cudaMalloc(&d, cfg.vram_slots * vram_slot_bytes), "cudaMalloc (VRAM tier)");
        vram_arena = static_cast<uint8_t*>(d);
        vram.resize(cfg.vram_slots);
        for (size_t s = 0; s < cfg.vram_slots; ++s) {
            vram[s].dev = vram_arena + s * vram_slot_bytes;
            cuda_check(cudaEventCreateWithFlags(&vram[s].copy_done, cudaEventDisableTiming), "cudaEventCreate");
            cuda_check(cudaEventCreateWithFlags(&vram[s].fence, cudaEventDisableTiming), "cudaEventCreate");
        }
        vram_idx.configure(cfg.vram_slots, cfg.vram_protected_percent);
        ram_idx.configure(cfg.ram_slots, cfg.ram_protected_percent);
    }

    // --- VRAM tier --------------------------------------------------------

    bool vram_evictable(size_t s) {
        const VramSlot& v = vram[s];
        if (v.batch == batch_id) return false;   // reserved by this batch
        if (!event_done(v.fence, v.fence_set) || !event_done(v.copy_done, v.copy_set)) {
            ++st.vram_fence_skips;
            return false;
        }
        return true;
    }

    size_t reserve_vram(uint64_t key, std::unique_lock<std::mutex>& lk) {
        for (;;) {
            uint64_t evicted;
            const size_t s = vram_idx.insert(key, batch_id, [&](size_t c) { return vram_evictable(c); }, &evicted);
            if (s != npos) {
                VramSlot& v = vram[s];
                // I1: the slot about to be overwritten has no pending consumer or copy.
                Q4X_INVARIANT(event_done(v.fence, v.fence_set) && event_done(v.copy_done, v.copy_set), "I1",
                              "VRAM slot " + std::to_string(s) + " reserved while fenced");
                if (evicted != UINT64_MAX) ++st.vram_evictions;
                v.key = key;
                v.batch = batch_id;
                return s;
            }
            // Every candidate is fenced: wait on the oldest fence, then retry.
            size_t oldest = npos;
            for (size_t c = 0; c < vram.size(); ++c) {
                if (vram[c].batch == batch_id) continue;
                if (oldest == npos || vram[c].fence_seq < vram[oldest].fence_seq) oldest = c;
            }
            Q4X_INVARIANT(oldest != npos, "I1", "no VRAM victim outside the current batch");
            ++st.vram_fence_waits;
            cudaEvent_t f = vram[oldest].fence, c = vram[oldest].copy_done;
            const bool fs = vram[oldest].fence_set, cs = vram[oldest].copy_set;
            lk.unlock();
            if (fs) cuda_check(cudaEventSynchronize(f), "cudaEventSynchronize (fence)");
            if (cs) cuda_check(cudaEventSynchronize(c), "cudaEventSynchronize (copy)");
            lk.lock();
        }
    }

    // --- RAM tier ---------------------------------------------------------

    bool ram_evictable(size_t s) {
        const RamSlot& r = ram[s];
        if (r.claimed || r.state == RamState::Reading || r.state == RamState::Failed ||
            !event_done(r.fence, r.fence_set)) {
            ++st.ram_busy_skips;
            return false;
        }
        return true;
    }

    // Claims a RAM slot for key, waiting when every unclaimed slot is busy.
    // demand=false never waits and returns npos instead.
    size_t reserve_ram(uint64_t key, bool demand, std::unique_lock<std::mutex>* lk) {
        for (;;) {
            uint64_t evicted;
            const size_t s = ram_idx.insert(key, batch_id, [&](size_t c) { return ram_evictable(c); }, &evicted);
            if (s != npos) {
                RamSlot& r = ram[s];
                // I2: never steal a READING slot, a slot with an H2D in flight,
                // or a slot claimed by the demand batch.
                Q4X_INVARIANT(!r.claimed && (r.state == RamState::Free || r.state == RamState::Ready) &&
                                  event_done(r.fence, r.fence_set),
                              "I2", "RAM slot " + std::to_string(s) + " stolen while busy");
                if (evicted != UINT64_MAX) ++st.ram_evictions;
                r.key = key;
                r.state = RamState::Reading;
                r.claimed = demand;
                r.err = nullptr;
                r.fence_set = false;
                return s;
            }
            if (!demand) return npos;
            ++st.ram_waits;
            // Prefer an unclaimed slot whose H2D is the only obstacle.
            size_t fenced = npos;
            bool reading = false;
            for (size_t c = 0; c < ram.size(); ++c) {
                const RamSlot& r = ram[c];
                if (r.claimed) continue;
                if (r.state == RamState::Reading) reading = true;
                else if (r.fence_set && fenced == npos) fenced = c;
            }
            if (fenced != npos) {
                cudaEvent_t f = ram[fenced].fence;
                lk->unlock();
                cuda_check(cudaEventSynchronize(f), "cudaEventSynchronize (RAM fence)");
                lk->lock();
            } else if (reading) {
                cv.wait(*lk);
            } else {
                invariant_failed("I2", "no RAM slot can be freed for a demand read");
            }
        }
    }

    void part_done(size_t s, int part, std::exception_ptr err) {
        std::lock_guard<std::mutex> lk(mu);
        RamSlot& r = ram[s];
        if (err && !r.err) r.err = err;
        --r.part_left[part];
        if (--r.reads_left == 0) {
            if (r.err) {
                ++st.read_errors;
                if (r.claimed) {
                    r.state = RamState::Failed;   // the demand batch reports and frees it
                } else {
                    ram_idx.erase(r.key);
                    r.key = UINT64_MAX;
                    r.state = RamState::Free;
                    r.err = nullptr;
                }
            } else {
                r.state = RamState::Ready;
            }
        }
        --inflight_reads;
        cv.notify_all();
    }

    // Caller holds mu; slot s is in READING state with key set.
    void submit_reads(size_t s, ReadPriority prio) {
        RamSlot& r = ram[s];
        const int layer = (int)(r.key / (uint64_t)cfg.n_experts);
        const uint64_t e = r.key % (uint64_t)cfg.n_experts;
        const auto& parts = cfg.layers[(size_t)layer];
        DioSpan spans[kMaxExpertParts];
        int total = 0;
        for (size_t p = 0; p < parts.size(); ++p) {
            const auto& t = parts[p];
            spans[p] = dio_span(t.base + e * t.stride, t.len, cfg.io_align);
            Q4X_INVARIANT(spans[p].len <= part_host_cap[p], "I5", "span larger than its slot sub-buffer");
            r.in_off[p] = spans[p].in_off;
            r.part_left[p] = cfg.read_chunk ? (int)((spans[p].len + cfg.read_chunk - 1) / cfg.read_chunk) : 1;
            r.part_copied[p] = false;
            total += r.part_left[p];
        }
        // Every request of the slot is counted before the first submit: completions
        // (part_done, which needs mu, held here) can only decrement the full count.
        r.reads_left = total;
        for (size_t p = 0; p < parts.size(); ++p) {
            const DioSpan& span = spans[p];
            const size_t step = cfg.read_chunk ? cfg.read_chunk : span.len;
            for (size_t done = 0; done < span.len; done += step) {
                ReadRequest q;
                q.file = parts[p].file;
                q.offset = span.offset + done;
                q.len = std::min(step, span.len - done);
                q.dst = r.host + part_host_off[p] + done;
                q.prio = prio;
                q.tag = s;
                const int pi = (int)p;
                q.on_done = [this, s, pi](const ReadRequest&, std::exception_ptr err) { part_done(s, pi, err); };
                ++inflight_reads;
                ++st.read_requests;
                st.read_bytes += q.len;
                try {
                    reader.submit(q, nullptr);
                } catch (...) {
                    // Rejected synchronously (I5 check): account it as a failed request
                    // so the failure surfaces through the normal completion path.
                    const auto err = std::current_exception();
                    --inflight_reads;
                    if (!r.err) r.err = err;
                    --r.part_left[p];
                    if (--r.reads_left == 0) {
                        ++st.read_errors;
                        if (r.claimed) r.state = RamState::Failed;
                        else { ram_idx.erase(r.key); r.key = UINT64_MAX; r.state = RamState::Free; r.err = nullptr; }
                    }
                }
            }
        }
    }

    // Enqueues the H2D of one part whose reads have all landed (caller holds mu).
    void copy_part(Item& it, size_t p) {
        VramSlot& v = vram[(size_t)it.ref.vram_slot];
        RamSlot& r = ram[it.ram_slot];
        Q4X_INVARIANT(r.part_left[p] == 0 && !r.part_copied[p] && r.key == it.ref.key && r.claimed && !r.err, "I2",
                      "part H2D from a RAM slot whose part is not read for this key");
        if (std::none_of(r.part_copied, r.part_copied + part_len.size(), [](bool c) { return c; }))
            Q4X_INVARIANT(event_done(v.fence, v.fence_set) && event_done(v.copy_done, v.copy_set), "I1",
                          "H2D into fenced VRAM slot " + std::to_string(it.ref.vram_slot));
        cuda_check(cudaMemcpyAsync(v.dev + part_dev_off[p], r.host + part_host_off[p] + r.in_off[p], part_len[p],
                                   cudaMemcpyHostToDevice, copy_stream),
                   "cudaMemcpyAsync H2D");
        st.h2d_bytes += part_len[p];
        r.part_copied[p] = true;
    }

    // Copies every landed part of a pending demand miss; true when all its parts are copied
    // (the expert is then completed by finish_h2d).
    bool copy_landed_parts(Item& it) {
        RamSlot& r = ram[it.ram_slot];
        if (r.err) return false;   // a part failed: nothing more is copied; next_ready aborts when all land
        if (!cfg.part_h2d && r.state != RamState::Ready) return false;   // whole-expert copies only
        bool all = true;
        for (size_t p = 0; p < part_len.size(); ++p) {
            if (!r.part_copied[p] && r.part_left[p] == 0) copy_part(it, p);
            all = all && r.part_copied[p];
        }
        return all;
    }

    void enqueue_h2d(Item& it) {
        VramSlot& v = vram[(size_t)it.ref.vram_slot];
        RamSlot& r = ram[it.ram_slot];
        Q4X_INVARIANT(event_done(v.fence, v.fence_set) && event_done(v.copy_done, v.copy_set), "I1",
                      "H2D into fenced VRAM slot " + std::to_string(it.ref.vram_slot));
        Q4X_INVARIANT(r.state == RamState::Ready && r.key == it.ref.key && r.claimed, "I2",
                      "H2D from a RAM slot that is not READY for this key");
        for (size_t p = 0; p < part_len.size(); ++p) {
            cuda_check(cudaMemcpyAsync(v.dev + part_dev_off[p], r.host + part_host_off[p] + r.in_off[p], part_len[p],
                                       cudaMemcpyHostToDevice, copy_stream),
                       "cudaMemcpyAsync H2D");
            st.h2d_bytes += part_len[p];
            r.part_copied[p] = true;
        }
        finish_h2d(it);
    }

    // Records the expert's copy_done / RAM fence after its last part H2D.
    void finish_h2d(Item& it) {
        VramSlot& v = vram[(size_t)it.ref.vram_slot];
        RamSlot& r = ram[it.ram_slot];
        Q4X_INVARIANT(r.state == RamState::Ready, "I2", "expert completed while its RAM slot is not READY");
        cuda_check(cudaEventRecord(v.copy_done, copy_stream), "cudaEventRecord");
        v.copy_set = true;
        cuda_check(cudaEventRecord(r.fence, copy_stream), "cudaEventRecord");
        r.fence_set = true;
        ++st.h2d_copies;
        it.ref.ready = v.copy_done;
        it.ref.uploaded = true;
    }

    // Ends the active batch after a failure: drops experts that never reached
    // VRAM from both tiers, releases claims, and rethrows err.
    [[noreturn]] void abort_batch(std::exception_ptr err) {
        // A miss may have some parts copied already: those H2Ds read its RAM slot and write
        // its VRAM slot, both about to be freed, so they must finish first (I1/I2).
        bool partial = false;
        for (auto& it : items) {
            if (it.primary >= 0 || it.ref.uploaded || it.ram_slot == npos) continue;
            const RamSlot& r = ram[it.ram_slot];
            for (size_t p = 0; p < part_len.size(); ++p) partial = partial || r.part_copied[p];
        }
        if (partial) (void)cudaStreamSynchronize(copy_stream);
        for (auto& it : items) {
            if (it.primary >= 0) continue;
            if (!it.ref.uploaded && it.ref.vram_slot >= 0) {
                vram_idx.erase(it.ref.key);
                vram[(size_t)it.ref.vram_slot].key = UINT64_MAX;
                vram[(size_t)it.ref.vram_slot].batch = 0;
            }
            if (it.ram_slot != npos) {
                RamSlot& r = ram[it.ram_slot];
                r.claimed = false;
                if (r.state == RamState::Failed) {
                    ram_idx.erase(r.key);
                    r.key = UINT64_MAX;
                    r.state = RamState::Free;
                    r.err = nullptr;
                }
            }
        }
        pending.clear();
        active = false;
        std::rethrow_exception(err);
    }

    void begin_layer(int layer, const int32_t* ids, int n) {
        std::unique_lock<std::mutex> lk(mu);
        if (active) throw std::logic_error("q4x streamer: begin_layer while a batch is active");
        if (n <= 0 || !ids) throw std::invalid_argument("q4x streamer: empty batch");
        std::vector<uint64_t> keys((size_t)n);
        for (int k = 0; k < n; ++k) keys[(size_t)k] = key_of(layer, ids[k]);
        // Capacity check before any state changes.
        std::unordered_map<uint64_t, int> first;
        size_t unique = 0, misses = 0;
        for (int k = 0; k < n; ++k) {
            if (!first.emplace(keys[(size_t)k], k).second) continue;
            ++unique;
            if (vram_idx.find(keys[(size_t)k]) == npos) ++misses;
        }
        if (unique > vram_idx.capacity())
            throw std::length_error("q4x streamer: batch of " + std::to_string(unique) + " experts exceeds " +
                                    std::to_string(vram_idx.capacity()) + " VRAM slots");
        if (misses > ram_idx.capacity())
            throw std::length_error("q4x streamer: " + std::to_string(misses) + " VRAM misses exceed " +
                                    std::to_string(ram_idx.capacity()) + " RAM slots");

        ++batch_id;
        ++st.batches;
        active = true;
        items.assign((size_t)n, Item{});
        pending.clear();
        try {
            for (int k = 0; k < n; ++k) {
                Item& it = items[(size_t)k];
                it.ref.key = keys[(size_t)k];
                const int f = first.at(it.ref.key);
                if (f != k) { it.primary = f; continue; }
                const size_t vs = vram_idx.find(it.ref.key);
                if (vs != npos) {
                    vram_idx.touch(it.ref.key, batch_id);
                    VramSlot& v = vram[vs];
                    v.batch = batch_id;
                    it.ref.vram_slot = (int)vs;
                    it.ref.dev = v.dev;
                    it.ref.source = ExpertSource::Vram;
                    it.ref.uploaded = true;
                    it.ref.ready = event_done(v.copy_done, v.copy_set) ? nullptr : v.copy_done;
                    ++st.vram_hits;
                    continue;
                }
                const size_t s = reserve_vram(it.ref.key, lk);
                it.ref.vram_slot = (int)s;
                it.ref.dev = vram[s].dev;
                const size_t rs = ram_idx.find(it.ref.key);
                if (rs != npos) {
                    ram_idx.touch(it.ref.key, batch_id);
                    RamSlot& r = ram[rs];
                    Q4X_INVARIANT(!r.claimed && r.state != RamState::Failed, "I2", "RAM hit on a claimed slot");
                    r.claimed = true;
                    it.ram_slot = rs;
                    it.ref.source = ExpertSource::Ram;
                    ++st.ram_hits;
                    if (r.state == RamState::Ready) enqueue_h2d(it);
                    else { ++st.demand_waits_on_prefetch; pending.push_back(k); }
                    continue;
                }
                const size_t ns = reserve_ram(it.ref.key, true, &lk);
                it.ram_slot = ns;
                it.ref.source = ExpertSource::Nvme;
                ++st.nvme_misses;
                submit_reads(ns, ReadPriority::Demand);
                pending.push_back(k);
            }
        } catch (...) {
            abort_batch(std::current_exception());
        }
    }

    int next_ready() {
        std::unique_lock<std::mutex> lk(mu);
        if (!active) throw std::logic_error("q4x streamer: next_ready without an active batch");
        for (;;) {
            if (pending.empty()) return -1;
            // Copy every part that has landed, across all pending experts (k order), and
            // return the first expert whose parts are all copied.
            int done_i = -1;
            for (size_t i = 0; i < pending.size(); ++i) {
                Item& it = items[(size_t)pending[i]];
                RamSlot& r = ram[it.ram_slot];
                if (r.state == RamState::Failed) abort_batch(r.err);
                try {
                    if (copy_landed_parts(it) && done_i < 0) done_i = (int)i;
                } catch (...) {
                    abort_batch(std::current_exception());
                }
            }
            if (done_i >= 0) {
                const int k = pending[(size_t)done_i];
                try {
                    finish_h2d(items[(size_t)k]);
                } catch (...) {
                    abort_batch(std::current_exception());
                }
                pending.erase(pending.begin() + done_i);
                return k;
            }
            cv.wait(lk);
        }
    }

    void end_layer(cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (!active) throw std::logic_error("q4x streamer: end_layer without an active batch");
        if (!pending.empty()) throw std::logic_error("q4x streamer: end_layer before every expert was uploaded");
        ++fence_seq;
        for (auto& it : items) {
            if (it.primary >= 0) continue;
            VramSlot& v = vram[(size_t)it.ref.vram_slot];
            cuda_check(cudaEventRecord(v.fence, stream), "cudaEventRecord (fence)");
            v.fence_set = true;
            v.fence_seq = fence_seq;
            if (it.ram_slot != npos) ram[it.ram_slot].claimed = false;
        }
        active = false;
    }

    void prefetch(int layer, const int32_t* ids, int n) {
        std::lock_guard<std::mutex> lk(mu);
        for (int k = 0; k < n; ++k) {
            const uint64_t key = key_of(layer, ids[k]);
            if (vram_idx.find(key) != npos || ram_idx.find(key) != npos) { ++st.prefetch_skipped; continue; }
            const size_t s = reserve_ram(key, false, nullptr);
            if (s == npos) { ++st.prefetch_dropped; continue; }
            ++st.prefetch_issued;
            submit_reads(s, ReadPriority::Prefetch);
        }
    }
};

Streamer::Streamer(const StreamerConfig& cfg, Reader& reader) : impl_(std::make_unique<Impl>(cfg, reader)) {
    impl_->init();
}

Streamer::~Streamer() = default;

uint64_t Streamer::key(int layer, int expert) const { return impl_->key_of(layer, expert); }
size_t Streamer::vram_slot_bytes() const { return impl_->vram_slot_bytes; }
size_t Streamer::ram_slot_bytes() const { return impl_->ram_slot_bytes; }
int Streamer::parts() const { return (int)impl_->part_len.size(); }
size_t Streamer::part_offset(int part) const { return impl_->part_dev_off.at((size_t)part); }
size_t Streamer::part_len(int part) const { return impl_->part_len.at((size_t)part); }
cudaStream_t Streamer::copy_stream() const { return impl_->copy_stream; }

void Streamer::begin_layer(int layer, const int32_t* ids, int n) { impl_->begin_layer(layer, ids, n); }

const ExpertRef& Streamer::ref(int k) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const Item& it = impl_->items.at((size_t)k);
    return it.primary >= 0 ? impl_->items[(size_t)it.primary].ref : it.ref;
}

int Streamer::batch_size() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return (int)impl_->items.size();
}

int Streamer::next_ready() { return impl_->next_ready(); }

void Streamer::wait_all() {
    while (impl_->next_ready() >= 0) {}
}

void Streamer::end_layer(cudaStream_t stream) { impl_->end_layer(stream); }

void Streamer::prefetch(int layer, const int32_t* ids, int n) { impl_->prefetch(layer, ids, n); }

void Streamer::drain_reads() {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [&] { return impl_->inflight_reads == 0; });
}

StreamerStats Streamer::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->st;
}

bool Streamer::in_vram(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->vram_idx.find(impl_->key_of(layer, expert)) != npos;
}

bool Streamer::in_ram(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->ram_idx.find(impl_->key_of(layer, expert)) != npos;
}

} // namespace nt::q4x

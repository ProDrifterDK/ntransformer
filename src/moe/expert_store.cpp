// MoE expert store. Owner: S8a; moved from src/model/qwen4exp/q4x_streamer.cpp (T1.5, T2.3).

#include "expert_store.h"

#include "expert_profile.h"

#include <algorithm>
#include <condition_variable>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace nt::moe {

using io::DioSpan;
using io::ReadPriority;
using io::ReadRequest;
using io::dio_span;
using io::dio_span_max;
using io::round_up;

namespace {

[[noreturn]] void invariant_failed(const char* inv, const std::string& what) {
    throw std::logic_error(std::string("expert store: ") + inv + " violated: " + what);
}
#define NT_STORE_INVARIANT(cond, inv, what) \
    do { if (!(cond)) invariant_failed(inv, what); } while (0)

void cuda_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("expert store: ") + what + ": " + cudaGetErrorString(e));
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

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h * 0xff51afd7ed558ccdull;
}

// SLRU over integer keys (the policy of ds41::ExpertCacheIndex: a hit in a later batch promotes
// a probation entry to the protected segment), plus what that class cannot do: victim choice
// that skips slots a predicate rejects (I1/I2), free slots a predicate rejects (a slot whose
// last H2D may still read it), erase of a single key, and a slot range [first, first + capacity).
class TierIndex {
public:
    void configure(size_t capacity, int protected_percent, size_t first = 0) {
        if (!capacity || protected_percent < 0 || protected_percent >= 100)
            throw std::invalid_argument("expert store: invalid tier capacity/policy");
        if (!map_.empty()) throw std::logic_error("expert store: reconfiguring a non-empty tier");
        capacity_ = capacity;
        protected_limit_ = capacity * (size_t)protected_percent / 100;
        free_.clear();
        for (size_t s = first + capacity; s-- > first;) free_.push_back(s);   // lowest slot first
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
    // free_ok(slot), can_evict(slot) -> bool. Returns npos when nothing is free or evictable.
    // rank (may be null) with window > 1: the victim is the worst-ranked (largest rank(key)) of the `window`
    // oldest evictable probation entries, the oldest on ties; otherwise the oldest evictable entry.
    template <class G, class F>
    size_t insert(uint64_t key, uint64_t batch, G&& free_ok, F&& can_evict, uint64_t* evicted,
                  const uint32_t* rank = nullptr, size_t window = 0) {
        *evicted = UINT64_MAX;
        size_t slot = npos;
        for (size_t i = free_.size(); i-- > 0;) {
            if (!free_ok(free_[i])) continue;
            slot = free_[i];
            free_.erase(free_.begin() + (std::ptrdiff_t)i);
            break;
        }
        if (slot == npos) {
            for (std::list<uint64_t>* q : {&probation_, &protected_}) {
                const size_t w = rank && q == &probation_ && window > 1 ? window : 1;
                auto pick = q->end();
                size_t seen = 0;
                for (auto it = q->end(); it != q->begin() && seen < w;) {
                    --it;
                    if (!can_evict(map_.at(*it).slot)) continue;
                    ++seen;
                    if (pick == q->end() || rank[*it] > rank[*pick]) pick = it;
                }
                if (pick == q->end()) continue;
                slot = map_.at(*pick).slot;
                *evicted = *pick;
                map_.erase(*pick);
                q->erase(pick);
                break;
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
    template <class F>
    void for_each(F&& f) const {
        for (const auto& kv : map_) f(kv.first, kv.second.slot);
    }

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
    uint64_t owner = UINT64_MAX;   // profile slots: the profile expert that owns the slot
    bool claimed = false;          // held by the current demand batch (I2)
    bool transient = false;        // read for a stream batch: leaves the arena once one used it
    bool cancelled = false;        // cancel_prefetch: unindexed, freed when its last read in flight lands
    int reads_left = 0;
    // Per part (T2.3): requests still reading, and whether the part's H2D is already enqueued.
    // A demand miss copies each part as soon as its own reads land, so the copy of gate/up
    // overlaps the read of down. The slot stays READING (and claimed, so never stolen: I2)
    // until every part is in.
    int part_left[kMaxExpertParts] = {};
    bool part_copied[kMaxExpertParts] = {};
    std::exception_ptr err;
    size_t in_off[kMaxExpertParts] = {};
    cudaEvent_t fence = nullptr;   // last H2D that reads this slot, or the D2H that wrote it
    bool fence_set = false;
};

struct VramSlot {
    uint8_t* dev = nullptr;
    uint64_t key = UINT64_MAX;
    uint64_t batch = 0;            // last batch that reserved this slot
    cudaEvent_t copy_done = nullptr;
    cudaEvent_t fence = nullptr;   // consumer done (end_layer): one of Impl::fence_ring, not owned
    cudaEvent_t demote_done = nullptr;   // D2H of the previous occupant (exclusive tiers)
    uint64_t fence_seq = 0;
    bool copy_set = false, fence_set = false, demote_set = false;
};

// Layers with the same part lengths share a slot layout and the slots themselves.
struct SlotClass {
    std::vector<size_t> part_len, part_dev_off, part_host_off, part_host_cap;
    size_t vram_slot_bytes = 0, ram_slot_bytes = 0;
    size_t n_vram = 0, n_ram = 0;
    std::vector<uint8_t*> ram_arenas;
    uint8_t* vram_arena = nullptr;
    std::vector<RamSlot> ram;
    std::vector<VramSlot> vram;
    TierIndex vram_idx, ram_idx;   // ram_idx: the admission part, slots [ram_profile, n_ram)
    size_t ram_profile = 0;        // slots [0, ram_profile) form the profile part
    std::unordered_map<uint64_t, size_t> profile;   // profile expert -> its fixed slot
};

struct Item {
    ExpertRef ref;
    int cls = -1;
    size_t ram_slot = npos;   // RAM slot feeding the H2D (GPU lane) or holding the data (CPU lane)
    int primary = -1;         // first occurrence of a repeated id
    bool staged = false;      // a stream batch's expert (not kept): staged, the tiers keep their experts
};

} // namespace

struct ExpertStore::Impl {
    ExpertStoreConfig cfg;
    io::Reader& reader;
    std::vector<SlotClass> cls;
    std::vector<int> layer_cls;
    cudaStream_t copy_stream = nullptr;   // H2D
    cudaStream_t d2h_stream = nullptr;    // demotions

    mutable std::mutex mu;
    std::condition_variable cv;
    int inflight_reads = 0;

    bool active = false;
    bool profile_done = false;
    int active_layer = -1;
    uint64_t batch_id = 0;
    uint64_t fence_seq = 0;
    // end_layer records one event per batch (each record on the consumer stream costs the GPU about
    // 4 us, so one per slot stalled it ~45 us per layer) and every GPU-lane slot of the batch points
    // at it. A ring entry recorded again later marks a later point of the same stream, so a wait or
    // query on a slot's fence can only become later (more conservative), never earlier.
    static constexpr size_t kFenceRing = 16;
    std::vector<cudaEvent_t> fence_ring;
    std::vector<Item> items;
    std::vector<int> pending;   // primary items not usable yet
    StoreStats st;
    // Adaptive swaps (S8b), indexed by key: routed entries since the last round (decayed after
    // each round) and the counts summed over the session (heat, for the learned profile).
    std::vector<float> usage;
    std::vector<double> heat;
    // Profile rank by key (load_profile; unranked pairs UINT32_MAX), for cfg.ram_rank_window.
    std::vector<uint32_t> prank;
    const uint32_t* rank_or_null() const { return prank.empty() ? nullptr : prank.data(); }
    // Merged prefetch requests not yet completed, by tag: the (class, slot, part) each one fills (cancel_prefetch).
    struct PfPart { int ci; size_t s; int p; };
    static constexpr uint64_t kPfTag = uint64_t(1) << 63;
    uint64_t pf_seq = 0;
    std::unordered_map<uint64_t, std::vector<PfPart>> pf_reqs;

    Impl(const ExpertStoreConfig& c, io::Reader& r) : cfg(c), reader(r) {}

    ~Impl() {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return inflight_reads == 0; });
        }
        // Teardown is best effort: errors here have no caller to report to.
        if (copy_stream) (void)cudaStreamSynchronize(copy_stream);
        if (d2h_stream) (void)cudaStreamSynchronize(d2h_stream);
        for (auto& c : cls) {
            for (auto& v : c.vram) {
                if (v.fence && v.fence_set) (void)cudaEventSynchronize(v.fence);
                if (v.copy_done) (void)cudaEventDestroy(v.copy_done);
                if (v.demote_done) (void)cudaEventDestroy(v.demote_done);
            }
            for (auto& s : c.ram) if (s.fence) (void)cudaEventDestroy(s.fence);
            if (c.vram_arena) (void)cudaFree(c.vram_arena);
            for (auto* a : c.ram_arenas) (void)cudaFreeHost(a);
        }
        for (cudaEvent_t e : fence_ring) (void)cudaEventDestroy(e);
        if (copy_stream) (void)cudaStreamDestroy(copy_stream);
        if (d2h_stream) (void)cudaStreamDestroy(d2h_stream);
    }

    uint64_t key_of(int layer, int expert) const {
        NT_STORE_INVARIANT(layer >= 0 && layer < cfg.n_layers && expert >= 0 && expert < cfg.n_experts, "I3",
                           "key out of range: layer " + std::to_string(layer) + " expert " + std::to_string(expert));
        return (uint64_t)layer * (uint64_t)cfg.n_experts + (uint64_t)expert;
    }
    int layer_of(uint64_t key) const { return (int)(key / (uint64_t)cfg.n_experts); }
    int cls_of_key(uint64_t key) const { return layer_cls[(size_t)layer_of(key)]; }
    const SlotClass& layer_class(int layer) const {
        NT_STORE_INVARIANT(layer >= 0 && layer < cfg.n_layers, "I3", "layer out of range: " + std::to_string(layer));
        return cls[(size_t)layer_cls[(size_t)layer]];
    }

    void init() {
        if (cfg.n_layers <= 0 || cfg.n_experts <= 0 || (int)cfg.layers.size() != cfg.n_layers)
            throw std::invalid_argument("expert store: layers/experts mismatch");
        if ((int)cfg.vram_slots.size() != cfg.n_layers || (int)cfg.ram_slots.size() != cfg.n_layers)
            throw std::invalid_argument("expert store: vram_slots/ram_slots need one count per layer");
        if (!cfg.io_align || (cfg.io_align & (cfg.io_align - 1)))
            throw std::invalid_argument("expert store: io_align must be a power of two");
        if (cfg.read_chunk % cfg.io_align || cfg.chunk_min % cfg.io_align)
            throw std::invalid_argument("expert store: read_chunk and chunk_min must be multiples of io_align");
        if (adapt_on()) {
            const SwapConfig& w = cfg.swaps;
            if (!(w.decay >= 0.0f && w.decay <= 1.0f) || !(w.min_gain >= 0.0f) || !(w.min_count >= 0.0f))
                throw std::invalid_argument("expert store: swap decay must be 0..1, min_gain and min_count >= 0");
            usage.assign((size_t)cfg.n_layers * (size_t)cfg.n_experts, 0.0f);
            heat.assign(usage.size(), 0.0);
        }
        layer_cls.assign((size_t)cfg.n_layers, -1);
        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& parts = cfg.layers[(size_t)l];
            if (parts.empty() || parts.size() > (size_t)kMaxExpertParts)
                throw std::invalid_argument("expert store: 1..3 parts per expert");
            std::vector<size_t> lens;
            for (const auto& t : parts) {
                if (!t.len) throw std::invalid_argument("expert store: empty expert part");
                if (t.file < 0 || t.file >= reader.file_count()) throw std::invalid_argument("expert store: bad file id");
                // I5 holds for every span only if io_align covers the file's DIO rules.
                if (cfg.io_align % reader.dio_align(t.file) || cfg.io_align % reader.dio_mem_align(t.file))
                    throw std::invalid_argument("expert store: io_align below the file's DIO alignment");
                const uint64_t last = t.base + (uint64_t)(cfg.n_experts - 1) * t.stride + t.len;
                if (last > reader.file_size(t.file)) throw std::invalid_argument("expert store: expert tensor past EOF");
                lens.push_back(t.len);
            }
            int c = -1;
            for (size_t i = 0; i < cls.size() && c < 0; ++i)
                if (cls[i].part_len == lens) c = (int)i;
            if (c < 0) {
                c = (int)cls.size();
                cls.emplace_back();
                SlotClass& n = cls.back();
                n.part_len = lens;
                size_t dev = 0, host = 0;
                for (size_t len : lens) {
                    n.part_dev_off.push_back(dev);
                    dev += round_up(len, kDevPartAlign);
                    n.part_host_off.push_back(host);
                    n.part_host_cap.push_back(dio_span_max(len, cfg.io_align));
                    host += n.part_host_cap.back();
                }
                n.vram_slot_bytes = dev;
                n.ram_slot_bytes = host;   // a multiple of io_align: slot bases stay aligned (I5)
            }
            layer_cls[(size_t)l] = c;
            cls[(size_t)c].n_vram += cfg.vram_slots[(size_t)l];
            cls[(size_t)c].n_ram += cfg.ram_slots[(size_t)l];
        }
        for (const auto& c : cls)
            if (!c.n_vram || !c.n_ram) throw std::invalid_argument("expert store: empty tier in a slot class");

        cuda_check(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking), "cudaStreamCreate");
        cuda_check(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking), "cudaStreamCreate");
        fence_ring.assign(kFenceRing, nullptr);
        for (auto& e : fence_ring) cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");

        for (auto& c : cls) {
            c.ram.resize(c.n_ram);
            const size_t per_arena = std::max<size_t>(1, cfg.ram_arena_bytes / c.ram_slot_bytes);
            for (size_t s = 0; s < c.n_ram; s += per_arena) {
                const size_t n = std::min(per_arena, c.n_ram - s);
                void* p = nullptr;
                cuda_check(cudaHostAlloc(&p, n * c.ram_slot_bytes, cudaHostAllocDefault), "cudaHostAlloc (RAM tier)");
                c.ram_arenas.push_back(static_cast<uint8_t*>(p));
                for (size_t i = 0; i < n; ++i) {
                    c.ram[s + i].host = static_cast<uint8_t*>(p) + i * c.ram_slot_bytes;
                    NT_STORE_INVARIANT((uintptr_t)c.ram[s + i].host % cfg.io_align == 0, "I5", "pinned slot not aligned");
                }
            }
            for (auto& r : c.ram) cuda_check(cudaEventCreateWithFlags(&r.fence, cudaEventDisableTiming), "cudaEventCreate");

            void* d = nullptr;
            cuda_check(cudaMalloc(&d, c.n_vram * c.vram_slot_bytes), "cudaMalloc (VRAM tier)");
            c.vram_arena = static_cast<uint8_t*>(d);
            c.vram.resize(c.n_vram);
            for (size_t s = 0; s < c.n_vram; ++s) {
                VramSlot& v = c.vram[s];
                v.dev = c.vram_arena + s * c.vram_slot_bytes;
                cuda_check(cudaEventCreateWithFlags(&v.copy_done, cudaEventDisableTiming), "cudaEventCreate");
                cuda_check(cudaEventCreateWithFlags(&v.demote_done, cudaEventDisableTiming), "cudaEventCreate");
            }
            c.vram_idx.configure(c.n_vram, cfg.vram_protected_percent);
            c.ram_idx.configure(c.n_ram, cfg.ram_protected_percent);
        }
    }

    // --- RAM arena helpers -------------------------------------------------

    // Slot holding key in the arena (READING or READY), or npos.
    size_t ram_find(const SlotClass& c, uint64_t key) const {
        auto pit = c.profile.find(key);
        if (pit != c.profile.end()) {
            const RamSlot& r = c.ram[pit->second];
            return r.key == key && r.state != RamState::Free ? pit->second : npos;
        }
        return c.ram_idx.find(key);
    }

    // Returns slot s of class c to the free state (profile slots keep their owner).
    void free_ram(SlotClass& c, size_t s) {
        RamSlot& r = c.ram[s];
        if (s >= c.ram_profile) c.ram_idx.erase(r.key);
        r.key = UINT64_MAX;
        r.state = RamState::Free;
        r.claimed = false;
        r.transient = false;
        r.cancelled = false;
        r.err = nullptr;
    }

    void take_ram(RamSlot& r, uint64_t key, bool demand) {
        r.key = key;
        r.state = RamState::Reading;
        r.claimed = demand;
        r.transient = false;
        r.cancelled = false;
        r.err = nullptr;
        r.fence_set = false;
    }

    // --- VRAM tier --------------------------------------------------------

    bool vram_evictable(const SlotClass& c, size_t s) {
        const VramSlot& v = c.vram[s];
        if (v.batch == batch_id) return false;   // reserved by this batch
        if (cfg.vram_victims == VictimPolicy::Ordered) return true;   // I7: order only, fences waited
        if (!event_done(v.fence, v.fence_set) || !event_done(v.copy_done, v.copy_set)) {
            ++st.vram_fence_skips;
            return false;
        }
        return true;
    }

    void wait_vram_slot(VramSlot& v, std::unique_lock<std::mutex>& lk) {
        cudaEvent_t f = v.fence, c = v.copy_done;
        const bool fs = v.fence_set, cs = v.copy_set;
        lk.unlock();
        if (fs) cuda_check(cudaEventSynchronize(f), "cudaEventSynchronize (fence)");
        if (cs) cuda_check(cudaEventSynchronize(c), "cudaEventSynchronize (copy)");
        lk.lock();
    }

    // Copies the evicted VRAM expert back into the arena (exclusive tiers). Never waits on the
    // host; the next H2D into the VRAM slot waits on the copy (demote_done).
    void demote(int ci, size_t vs, uint64_t key) {
        SlotClass& c = cls[(size_t)ci];
        NT_STORE_INVARIANT(ram_find(c, key) == npos, "exclusive",
                           "VRAM victim " + std::to_string(key) + " already in the arena");
        size_t rs = npos;
        auto pit = c.profile.find(key);
        if (pit != c.profile.end()) {
            const RamSlot& r = c.ram[pit->second];
            if (r.state == RamState::Free && !r.claimed) rs = pit->second;
        } else {
            uint64_t evicted;
            rs = c.ram_idx.insert(
                key, batch_id, [&](size_t s) { return ram_free_ok(c, s); }, [&](size_t s) { return ram_evictable(c, s); },
                &evicted, rank_or_null(), cfg.ram_rank_window);
            if (rs != npos && evicted != UINT64_MAX) {
                ++st.ram_evictions;
                c.ram[rs].key = UINT64_MAX;
            }
        }
        if (rs == npos) { ++st.demotions_dropped; return; }
        RamSlot& r = c.ram[rs];
        VramSlot& v = c.vram[vs];
        NT_STORE_INVARIANT(event_done(v.fence, v.fence_set) && event_done(v.copy_done, v.copy_set), "I1",
                           "demotion from a fenced VRAM slot " + std::to_string(vs));
        NT_STORE_INVARIANT(!r.claimed && r.state != RamState::Reading, "I2", "demotion into a busy RAM slot");
        // A profile slot may still be read by the H2D that moved its expert up.
        if (r.fence_set) cuda_check(cudaStreamWaitEvent(d2h_stream, r.fence, 0), "cudaStreamWaitEvent (demote)");
        size_t bytes = 0;
        for (size_t p = 0; p < c.part_len.size(); ++p) {
            cuda_check(cudaMemcpyAsync(r.host + c.part_host_off[p], v.dev + c.part_dev_off[p], c.part_len[p],
                                       cudaMemcpyDeviceToHost, d2h_stream),
                       "cudaMemcpyAsync D2H (demote)");
            r.in_off[p] = 0;
            r.part_left[p] = 0;
            r.part_copied[p] = false;
            bytes += c.part_len[p];
        }
        cuda_check(cudaEventRecord(r.fence, d2h_stream), "cudaEventRecord (demote)");
        r.fence_set = true;
        cuda_check(cudaEventRecord(v.demote_done, d2h_stream), "cudaEventRecord (demote)");
        v.demote_set = true;
        r.key = key;
        r.state = RamState::Ready;
        r.claimed = false;
        r.reads_left = 0;
        r.err = nullptr;
        ++st.demotions;
        st.demotion_bytes += bytes;
    }

    size_t reserve_vram(int ci, uint64_t key, std::unique_lock<std::mutex>& lk) {
        SlotClass& c = cls[(size_t)ci];
        for (;;) {
            uint64_t evicted;
            // A free slot may be fenced (a stream batch's staging slot): the same rule as for a victim.
            // vram_rank_window (Ordered only: vram_evictable is then a function of the batch, so the victim stays a
            // function of the demand sequence and the static profile, I7)
            const bool ranked = cfg.vram_rank_window > 1 && cfg.vram_victims == VictimPolicy::Ordered;
            const size_t s = c.vram_idx.insert(
                key, batch_id, [&](size_t v) { return vram_evictable(c, v); },
                [&](size_t v) { return vram_evictable(c, v); }, &evicted, ranked ? rank_or_null() : nullptr,
                cfg.vram_rank_window);
            if (s != npos) {
                VramSlot& v = c.vram[s];
                if (!event_done(v.fence, v.fence_set) || !event_done(v.copy_done, v.copy_set)) {
                    // Ordered (I7): the victim is fixed by SLRU order; wait for its consumer.
                    NT_STORE_INVARIANT(cfg.vram_victims == VictimPolicy::Ordered, "I1",
                                       "VRAM slot " + std::to_string(s) + " reserved while fenced");
                    ++st.vram_fence_waits;
                    wait_vram_slot(v, lk);
                }
                // I1: the slot about to be overwritten has no pending consumer or copy.
                NT_STORE_INVARIANT(event_done(v.fence, v.fence_set) && event_done(v.copy_done, v.copy_set), "I1",
                                   "VRAM slot " + std::to_string(s) + " reserved while fenced");
                st.vram_digest = mix(mix(mix(st.vram_digest, key), s), evicted);
                if (evicted != UINT64_MAX) {
                    ++st.vram_evictions;
                    demote(ci, s, evicted);
                }
                v.key = key;
                v.batch = batch_id;
                return s;
            }
            // SkipFenced, every candidate fenced: wait on the oldest fence, then retry.
            size_t oldest = npos;
            for (size_t i = 0; i < c.vram.size(); ++i) {
                if (c.vram[i].batch == batch_id) continue;
                if (oldest == npos || c.vram[i].fence_seq < c.vram[oldest].fence_seq) oldest = i;
            }
            NT_STORE_INVARIANT(oldest != npos, "I1", "no VRAM victim outside the current batch");
            ++st.vram_fence_waits;
            wait_vram_slot(c.vram[oldest], lk);
        }
    }

    // --- RAM tier ---------------------------------------------------------

    bool ram_free_ok(const SlotClass& c, size_t s) {
        const RamSlot& r = c.ram[s];
        return !r.claimed && r.state == RamState::Free && event_done(r.fence, r.fence_set);
    }

    bool ram_evictable(const SlotClass& c, size_t s) {
        const RamSlot& r = c.ram[s];
        if (r.claimed || r.state == RamState::Reading || r.state == RamState::Failed ||
            !event_done(r.fence, r.fence_set)) {
            ++st.ram_busy_skips;
            return false;
        }
        return true;
    }

    // Claims a RAM slot for key (its profile slot for a profile expert, else the admission
    // part), waiting when every unclaimed slot is busy. demand=false never waits and returns
    // npos instead.
    size_t reserve_ram(int ci, uint64_t key, bool demand, std::unique_lock<std::mutex>* lk) {
        SlotClass& c = cls[(size_t)ci];
        auto pit = c.profile.find(key);
        if (pit != c.profile.end()) {
            const size_t s = pit->second;
            RamSlot& r = c.ram[s];
            NT_STORE_INVARIANT(r.state == RamState::Free && !r.claimed, "I2",
                               "profile slot " + std::to_string(s) + " reserved while busy");
            while (!event_done(r.fence, r.fence_set)) {
                if (!demand) return npos;
                ++st.ram_waits;
                cudaEvent_t f = r.fence;
                lk->unlock();
                cuda_check(cudaEventSynchronize(f), "cudaEventSynchronize (RAM fence)");
                lk->lock();
            }
            take_ram(r, key, demand);
            return s;
        }
        for (;;) {
            uint64_t evicted;
            const size_t s = c.ram_idx.insert(
                key, batch_id, [&](size_t i) { return ram_free_ok(c, i); }, [&](size_t i) { return ram_evictable(c, i); },
                &evicted, rank_or_null(), cfg.ram_rank_window);
            if (s != npos) {
                RamSlot& r = c.ram[s];
                // I2: never steal a READING slot, a slot with an H2D/D2H in flight, or a slot
                // claimed by the demand batch.
                NT_STORE_INVARIANT(!r.claimed && (r.state == RamState::Free || r.state == RamState::Ready) &&
                                       event_done(r.fence, r.fence_set),
                                   "I2", "RAM slot " + std::to_string(s) + " stolen while busy");
                if (evicted != UINT64_MAX) ++st.ram_evictions;
                take_ram(r, key, demand);
                return s;
            }
            if (!demand) return npos;
            ++st.ram_waits;
            // Prefer an unclaimed slot whose H2D/D2H is the only obstacle.
            size_t fenced = npos;
            bool reading = false;
            for (size_t i = c.ram_profile; i < c.ram.size(); ++i) {
                const RamSlot& r = c.ram[i];
                if (r.claimed) continue;
                if (r.state == RamState::Reading) reading = true;
                else if (r.fence_set && fenced == npos) fenced = i;
            }
            if (fenced != npos) {
                cudaEvent_t f = c.ram[fenced].fence;
                lk->unlock();
                cuda_check(cudaEventSynchronize(f), "cudaEventSynchronize (RAM fence)");
                lk->lock();
                c.ram[fenced].fence_set = !event_done(f, true);
            } else if (reading) {
                cv.wait(*lk);
            } else {
                invariant_failed("I2", "no RAM slot can be freed for a demand read");
            }
        }
    }

    // A cancelled slot (already out of ram_idx, its index on the free list) becomes free once no read
    // writes it any more (I2: ram_free_ok needs state Free).
    static void release_cancelled(RamSlot& r) {
        r.key = UINT64_MAX;
        r.state = RamState::Free;
        r.claimed = false;
        r.transient = false;
        r.cancelled = false;
        r.err = nullptr;
    }

    void part_done(int ci, size_t s, int part, std::exception_ptr err) {
        std::lock_guard<std::mutex> lk(mu);
        SlotClass& c = cls[(size_t)ci];
        RamSlot& r = c.ram[s];
        if (err && !r.err) r.err = err;
        --r.part_left[part];
        if (--r.reads_left == 0) {
            if (r.cancelled) {   // cancel_prefetch took its queued parts: the slot was unindexed then
                release_cancelled(r);
            } else if (r.err) {
                ++st.read_errors;
                if (r.claimed) r.state = RamState::Failed;   // the demand batch reports and frees it
                else free_ram(c, s);
            } else {
                r.state = RamState::Ready;
            }
        }
        --inflight_reads;
        cv.notify_all();
    }

    // Caller holds mu; slot s of class ci is in READING state with key set. chunk == false: no adaptive chunking
    // (a stream batch's reads).
    void submit_reads(int ci, size_t s, ReadPriority prio, bool chunk = true) {
        SlotClass& c = cls[(size_t)ci];
        RamSlot& r = c.ram[s];
        const uint64_t e = r.key % (uint64_t)cfg.n_experts;
        const auto& parts = cfg.layers[(size_t)layer_of(r.key)];
        DioSpan spans[kMaxExpertParts];
        size_t steps[kMaxExpertParts];
        // Adaptive chunking: idle readers this expert's parts alone would not keep busy.
        const int np = (int)parts.size();
        const int idle = reader.threads() - inflight_reads;
        const int pieces =
            chunk && !cfg.read_chunk && cfg.chunk_min && prio == ReadPriority::Demand && idle > np ? idle / np : 1;
        int total = 0;
        for (size_t p = 0; p < parts.size(); ++p) {
            const auto& t = parts[p];
            spans[p] = dio_span(t.base + e * t.stride, t.len, cfg.io_align);
            NT_STORE_INVARIANT(spans[p].len <= c.part_host_cap[p], "I5", "span larger than its slot sub-buffer");
            r.in_off[p] = spans[p].in_off;
            steps[p] = cfg.read_chunk ? cfg.read_chunk : spans[p].len;
            if (pieces > 1)
                steps[p] = std::min(spans[p].len,
                                    std::max(cfg.chunk_min, round_up((spans[p].len + pieces - 1) / pieces, cfg.io_align)));
            r.part_left[p] = (int)((spans[p].len + steps[p] - 1) / steps[p]);
            r.part_copied[p] = false;
            total += r.part_left[p];
        }
        // Every request of the slot is counted before the first submit: completions (part_done,
        // which needs mu, held here) can only decrement the full count.
        r.reads_left = total;
        for (size_t p = 0; p < parts.size(); ++p) {
            const DioSpan& span = spans[p];
            const size_t step = steps[p];
            for (size_t done = 0; done < span.len; done += step) {
                ReadRequest q;
                q.file = parts[p].file;
                q.offset = span.offset + done;
                q.len = std::min(step, span.len - done);
                q.dst = r.host + c.part_host_off[p] + done;
                q.prio = prio;
                q.tag = s;
                const int pi = (int)p;
                if (prio == ReadPriority::Prefetch) {   // cancellable / promotable while queued, as submit_batch's
                    q.tag = kPfTag | ++pf_seq;
                    pf_reqs[q.tag].push_back(PfPart{ci, s, pi});
                    q.on_done = [this, ci, s, pi, tag = q.tag](const ReadRequest&, std::exception_ptr err) {
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            pf_reqs.erase(tag);
                        }
                        part_done(ci, s, pi, err);
                    };
                } else {
                    q.on_done = [this, ci, s, pi](const ReadRequest&, std::exception_ptr err) { part_done(ci, s, pi, err); };
                }
                ++inflight_reads;
                ++st.read_requests;
                st.read_bytes += q.len;
                try {
                    reader.submit(q, nullptr);
                } catch (...) {
                    if (prio == ReadPriority::Prefetch) pf_reqs.erase(q.tag);
                    // Rejected synchronously (I5 check): account it as a failed request so the
                    // failure surfaces through the normal completion path.
                    const auto err = std::current_exception();
                    --inflight_reads;
                    if (!r.err) r.err = err;
                    --r.part_left[p];
                    if (--r.reads_left == 0) {
                        ++st.read_errors;
                        if (r.claimed) r.state = RamState::Failed;
                        else free_ram(c, s);
                    }
                }
            }
        }
    }

    // Submits the file reads of `slots` (each READING with its key set; caller holds mu). With merge_max
    // (and no read chunking) the parts are sorted by file offset and the ones whose aligned spans touch
    // are read in one request of at most merge_max bytes; otherwise one request per part (submit_reads).
    // chunk == false (a stream batch: the prompt reads hundreds of parts per layer, every reader is busy and merged
    // requests read faster): adaptive chunking (chunk_min) is off and the parts merge as without it.
    void submit_batch(const std::vector<std::pair<int, size_t>>& slots, ReadPriority prio, bool chunk = true) {
        if (!cfg.merge_max || cfg.read_chunk || (chunk && cfg.chunk_min) || slots.size() < 2) {
            for (const auto& cs : slots) submit_reads(cs.first, cs.second, prio, chunk);
            return;
        }
        struct Span { int file; uint64_t off; size_t len; int ci; size_t s; int p; };
        std::vector<Span> v;
        for (const auto& cs : slots) {
            SlotClass& c = cls[(size_t)cs.first];
            RamSlot& r = c.ram[cs.second];
            const uint64_t e = r.key % (uint64_t)cfg.n_experts;
            const auto& parts = cfg.layers[(size_t)layer_of(r.key)];
            r.reads_left = (int)parts.size();   // one request per part, merged or not: completions only decrement
            for (size_t p = 0; p < parts.size(); ++p) {
                const DioSpan sp = dio_span(parts[p].base + e * parts[p].stride, parts[p].len, cfg.io_align);
                NT_STORE_INVARIANT(sp.len <= c.part_host_cap[p], "I5", "span larger than its slot sub-buffer");
                r.in_off[p] = sp.in_off;
                r.part_left[p] = 1;
                r.part_copied[p] = false;
                v.push_back({parts[p].file, sp.offset, sp.len, cs.first, cs.second, (int)p});
            }
        }
        std::sort(v.begin(), v.end(),
                  [](const Span& a, const Span& b) { return a.file != b.file ? a.file < b.file : a.off < b.off; });
        for (size_t i = 0; i < v.size();) {
            uint64_t end = v[i].off + v[i].len;
            size_t j = i + 1;
            while (j < v.size() && v[j].file == v[i].file && v[j].off <= end &&
                   std::max<uint64_t>(end, v[j].off + v[j].len) - v[i].off <= cfg.merge_max)
                end = std::max<uint64_t>(end, v[j].off + v[j].len), ++j;
            std::vector<Span> run(v.begin() + (std::ptrdiff_t)i, v.begin() + (std::ptrdiff_t)j);
            ReadRequest q;
            q.file = v[i].file;
            q.offset = v[i].off;
            q.len = (size_t)(end - v[i].off);
            q.prio = prio;
            q.tag = run[0].s;
            auto dst = [&](const Span& x) { return cls[(size_t)x.ci].ram[x.s].host + cls[(size_t)x.ci].part_host_off[(size_t)x.p]; };
            if (run.size() == 1) q.dst = dst(run[0]);
            else
                for (const Span& x : run) q.pieces.push_back(io::ReadPiece{(size_t)(x.off - q.offset), x.len, dst(x)});
            if (prio == ReadPriority::Prefetch) {   // cancellable while queued (cancel_prefetch): its parts by tag
                q.tag = kPfTag | ++pf_seq;   // other requests' tags are slot indices: never this bit
                auto& parts = pf_reqs[q.tag];
                for (const Span& x : run) parts.push_back(PfPart{x.ci, x.s, x.p});
                q.on_done = [this, run, tag = q.tag](const ReadRequest&, std::exception_ptr err) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        pf_reqs.erase(tag);
                    }
                    for (const Span& x : run) part_done(x.ci, x.s, x.p, err);
                };
            } else {
                q.on_done = [this, run](const ReadRequest&, std::exception_ptr err) {
                    for (const Span& x : run) part_done(x.ci, x.s, x.p, err);
                };
            }
            inflight_reads += (int)run.size();
            ++st.read_requests;
            st.read_bytes += q.len;
            try {
                reader.submit(q, nullptr);
            } catch (...) {   // rejected synchronously: every part of the run fails through the usual path
                const auto err = std::current_exception();
                if (prio == ReadPriority::Prefetch) pf_reqs.erase(q.tag);
                for (const Span& x : run) {
                    SlotClass& c = cls[(size_t)x.ci];
                    RamSlot& r = c.ram[x.s];
                    --inflight_reads;
                    if (!r.err) r.err = err;
                    --r.part_left[x.p];
                    if (--r.reads_left == 0) {
                        ++st.read_errors;
                        if (r.claimed) r.state = RamState::Failed;
                        else free_ram(c, x.s);
                    }
                }
            }
            i = j;
        }
    }

    // A demand batch waits on prefetch reads of class ci's slots `slots` (caller holds mu): their requests still in
    // the reader's PREFETCH queue (not started) are moved to DEMAND priority, so they are read before any other
    // prefetch (Reader::set_prefetch_cap may hold them back otherwise). Same request, same completion, same bytes;
    // a request in flight is left alone. Timing only (I7).
    void promote_prefetches(int ci, const std::vector<size_t>& slots) {
        if (slots.empty()) return;
        std::vector<io::ReadRequest> up = reader.cancel_queued(ReadPriority::Prefetch, [&](const io::ReadRequest& q) {
            if (!(q.tag & kPfTag)) return false;
            auto it = pf_reqs.find(q.tag);
            if (it == pf_reqs.end()) return false;
            for (const PfPart& x : it->second)
                if (x.ci == ci && std::find(slots.begin(), slots.end(), x.s) != slots.end()) return true;
            return false;
        });
        for (io::ReadRequest& q : up) {
            q.prio = ReadPriority::Demand;
            reader.submit(q, nullptr);   // validated once already: cannot be rejected
            ++st.prefetch_promoted;
        }
    }

    // Before the first H2D of an expert: the VRAM slot's previous occupant must be copied out
    // (demotion) and a demoted RAM slot's D2H must have landed. Device-side waits only.
    void order_first_h2d(VramSlot& v, RamSlot& r) {
        if (v.demote_set) {
            cuda_check(cudaStreamWaitEvent(copy_stream, v.demote_done, 0), "cudaStreamWaitEvent (demote)");
            v.demote_set = false;
        }
        if (r.fence_set) cuda_check(cudaStreamWaitEvent(copy_stream, r.fence, 0), "cudaStreamWaitEvent (RAM)");
    }

    // Enqueues the H2D of one part whose reads have all landed (caller holds mu).
    void copy_part(Item& it, size_t p) {
        SlotClass& c = cls[(size_t)it.cls];
        VramSlot& v = c.vram[(size_t)it.ref.vram_slot];
        RamSlot& r = c.ram[it.ram_slot];
        NT_STORE_INVARIANT(r.part_left[p] == 0 && !r.part_copied[p] && r.key == it.ref.key && r.claimed && !r.err,
                           "I2", "part H2D from a RAM slot whose part is not read for this key");
        if (std::none_of(r.part_copied, r.part_copied + c.part_len.size(), [](bool x) { return x; })) {
            NT_STORE_INVARIANT(event_done(v.fence, v.fence_set) && event_done(v.copy_done, v.copy_set), "I1",
                               "H2D into fenced VRAM slot " + std::to_string(it.ref.vram_slot));
            order_first_h2d(v, r);
        }
        cuda_check(cudaMemcpyAsync(v.dev + c.part_dev_off[p], r.host + c.part_host_off[p] + r.in_off[p], c.part_len[p],
                                   cudaMemcpyHostToDevice, copy_stream),
                   "cudaMemcpyAsync H2D");
        st.h2d_bytes += c.part_len[p];
        r.part_copied[p] = true;
    }

    // Copies every landed part of a pending GPU-lane miss; true when all its parts are copied
    // (the expert is then completed by finish_h2d).
    bool copy_landed_parts(Item& it) {
        SlotClass& c = cls[(size_t)it.cls];
        RamSlot& r = c.ram[it.ram_slot];
        if (r.err) return false;   // a part failed: nothing more is copied; next_ready aborts when all land
        if (!cfg.part_h2d && r.state != RamState::Ready) return false;   // whole-expert copies only
        bool all = true;
        for (size_t p = 0; p < c.part_len.size(); ++p) {
            if (!r.part_copied[p] && r.part_left[p] == 0) copy_part(it, p);
            all = all && r.part_copied[p];
        }
        return all;
    }

    void enqueue_h2d(Item& it) {
        SlotClass& c = cls[(size_t)it.cls];
        VramSlot& v = c.vram[(size_t)it.ref.vram_slot];
        RamSlot& r = c.ram[it.ram_slot];
        NT_STORE_INVARIANT(event_done(v.fence, v.fence_set) && event_done(v.copy_done, v.copy_set), "I1",
                           "H2D into fenced VRAM slot " + std::to_string(it.ref.vram_slot));
        NT_STORE_INVARIANT(r.state == RamState::Ready && r.key == it.ref.key && r.claimed, "I2",
                           "H2D from a RAM slot that is not READY for this key");
        order_first_h2d(v, r);
        for (size_t p = 0; p < c.part_len.size(); ++p) {
            cuda_check(cudaMemcpyAsync(v.dev + c.part_dev_off[p], r.host + c.part_host_off[p] + r.in_off[p],
                                       c.part_len[p], cudaMemcpyHostToDevice, copy_stream),
                       "cudaMemcpyAsync H2D");
            st.h2d_bytes += c.part_len[p];
            r.part_copied[p] = true;
        }
        finish_h2d(it);
    }

    // Records the expert's copy_done / RAM fence after its last part H2D.
    void finish_h2d(Item& it) {
        SlotClass& c = cls[(size_t)it.cls];
        VramSlot& v = c.vram[(size_t)it.ref.vram_slot];
        RamSlot& r = c.ram[it.ram_slot];
        NT_STORE_INVARIANT(r.state == RamState::Ready, "I2", "expert completed while its RAM slot is not READY");
        cuda_check(cudaEventRecord(v.copy_done, copy_stream), "cudaEventRecord");
        v.copy_set = true;
        cuda_check(cudaEventRecord(r.fence, copy_stream), "cudaEventRecord");
        r.fence_set = true;
        ++st.h2d_copies;
        it.ref.ready = v.copy_done;
        it.ref.uploaded = true;
    }

    // CPU lane: the expert's bytes are in RAM slot it.ram_slot (READY).
    void set_host(Item& it) {
        const SlotClass& c = cls[(size_t)it.cls];
        const RamSlot& r = c.ram[it.ram_slot];
        NT_STORE_INVARIANT(r.state == RamState::Ready && r.key == it.ref.key && r.claimed, "I2",
                           "CPU-lane expert in a RAM slot that is not READY for this key");
        for (size_t p = 0; p < c.part_len.size(); ++p) it.ref.host[p] = r.host + c.part_host_off[p] + r.in_off[p];
        it.ref.host_ready = true;
    }

    // Exclusive tiers: a GPU-lane expert whose upload went through the arena leaves it.
    void move_out(Item& it) {
        SlotClass& c = cls[(size_t)it.cls];
        free_ram(c, it.ram_slot);   // reused only after its H2D fence (ram_free_ok, I2)
        it.ram_slot = npos;
        ++st.ram_moves;
    }

    // Ends the active batch after a failure: drops experts that never reached VRAM from both
    // tiers, releases claims, and rethrows err.
    [[noreturn]] void abort_batch(std::exception_ptr err) {
        drop_batch();
        std::rethrow_exception(err);
    }

    void drop_batch() {
        // A miss may have some parts copied already: those H2Ds read its RAM slot and write its
        // VRAM slot, both about to be freed, so they must finish first (I1/I2).
        bool partial = false;
        for (auto& it : items) {
            if (it.primary >= 0 || it.ref.cpu || it.ref.uploaded || it.ram_slot == npos) continue;
            const RamSlot& r = cls[(size_t)it.cls].ram[it.ram_slot];
            for (size_t p = 0; p < cls[(size_t)it.cls].part_len.size(); ++p) partial = partial || r.part_copied[p];
        }
        if (partial) (void)cudaStreamSynchronize(copy_stream);
        for (auto& it : items) {
            if (it.primary >= 0) continue;
            SlotClass& c = cls[(size_t)it.cls];
            if (!it.ref.cpu && !it.ref.uploaded && it.ref.vram_slot >= 0) {
                c.vram_idx.erase(it.ref.key);
                c.vram[(size_t)it.ref.vram_slot].key = UINT64_MAX;
                c.vram[(size_t)it.ref.vram_slot].batch = 0;
                st.vram_digest = mix(mix(st.vram_digest, it.ref.key), UINT64_MAX - 1);
            }
            if (it.ram_slot != npos) {
                RamSlot& r = c.ram[it.ram_slot];
                r.claimed = false;
                if (r.state == RamState::Failed) free_ram(c, it.ram_slot);
                else if (!it.ref.cpu && it.ref.uploaded) move_out(it);
            }
        }
        pending.clear();
        active = false;
    }

    void begin_layer(int layer, const int32_t* ids, int n, const uint8_t* cpu, bool stream_batch, const uint8_t* keep) {
        std::unique_lock<std::mutex> lk(mu);
        if (active) throw std::logic_error("expert store: begin_layer while a batch is active");
        if (n <= 0 || !ids) throw std::invalid_argument("expert store: empty batch");
        std::vector<uint64_t> keys((size_t)n);
        for (int k = 0; k < n; ++k) keys[(size_t)k] = key_of(layer, ids[k]);
        const int ci = layer_cls[(size_t)layer];
        SlotClass& c = cls[(size_t)ci];
        // Capacity check before any state changes.
        std::unordered_map<uint64_t, int> first;
        size_t gpu = 0, admit = 0;
        for (int k = 0; k < n; ++k) {
            const uint64_t key = keys[(size_t)k];
            if (!first.emplace(key, k).second) continue;
            const bool hit = c.vram_idx.find(key) != npos;
            if (hit || !cpu || !cpu[k]) ++gpu;
            if (!hit && c.profile.find(key) == c.profile.end()) ++admit;
        }
        if (gpu > c.vram_idx.capacity())
            throw std::length_error("expert store: batch of " + std::to_string(gpu) + " GPU-lane experts exceeds " +
                                    std::to_string(c.vram_idx.capacity()) + " VRAM slots");
        if (admit > c.ram_idx.capacity())
            throw std::length_error("expert store: " + std::to_string(admit) + " VRAM misses exceed " +
                                    std::to_string(c.ram_idx.capacity()) + " RAM slots");

        ++batch_id;
        ++st.batches;
        if (adapt_on())
            for (int k = 0; k < n; ++k) usage[(size_t)keys[(size_t)k]] += 1.0f;   // every routed entry
        active = true;
        active_layer = layer;
        items.assign((size_t)n, Item{});
        pending.clear();
        std::vector<std::pair<int, size_t>> reads;   // the batch's file reads, submitted together (merged)
        std::vector<size_t> promote;                  // RAM slots of the batch still being read by a prefetch
        bool submitted = false;
        try {
            // VRAM hits first: they are reserved for this batch before any miss picks a victim,
            // so no expert of the batch is evicted by another one.
            for (int k = 0; k < n; ++k) {
                Item& it = items[(size_t)k];
                it.ref.key = keys[(size_t)k];
                it.cls = ci;
                const int f = first.at(it.ref.key);
                if (f != k) { it.primary = f; continue; }
                it.staged = stream_batch && !(keep && keep[k]);
                const size_t vs = c.vram_idx.find(it.ref.key);
                if (vs == npos) continue;
                c.vram_idx.touch(it.ref.key, batch_id);
                VramSlot& v = c.vram[vs];
                v.batch = batch_id;
                it.ref.vram_slot = (int)vs;
                it.ref.dev = v.dev;
                it.ref.source = ExpertSource::Vram;
                it.ref.uploaded = true;
                it.ref.ready = event_done(v.copy_done, v.copy_set) ? nullptr : v.copy_done;
                ++st.vram_hits;
            }
            for (int k = 0; k < n; ++k) {
                Item& it = items[(size_t)k];
                if (it.primary >= 0 || it.ref.uploaded) continue;
                const bool on_cpu = cpu && cpu[k];
                it.ref.cpu = on_cpu;
                if (!on_cpu) {
                    const size_t s = reserve_vram(ci, it.ref.key, lk);
                    it.ref.vram_slot = (int)s;
                    it.ref.dev = c.vram[s].dev;
                } else {
                    ++st.cpu_refs;
                }
                const size_t rs = ram_find(c, it.ref.key);
                if (rs != npos) {
                    if (rs >= c.ram_profile) c.ram_idx.touch(it.ref.key, batch_id);
                    RamSlot& r = c.ram[rs];
                    NT_STORE_INVARIANT(!r.claimed && r.state != RamState::Failed, "I2", "RAM hit on a claimed slot");
                    r.claimed = true;
                    if (!it.staged) r.transient = false;   // a normal batch keeps (or moves up) what it hits
                    it.ram_slot = rs;
                    it.ref.source = ExpertSource::Ram;
                    ++st.ram_hits;
                    if (r.state == RamState::Ready) {
                        if (!on_cpu) {
                            enqueue_h2d(it);
                        } else {
                            if (!event_done(r.fence, r.fence_set)) {   // a demotion D2H still writing it
                                cudaEvent_t f = r.fence;
                                lk.unlock();
                                cuda_check(cudaEventSynchronize(f), "cudaEventSynchronize (RAM fence)");
                                lk.lock();
                            }
                            set_host(it);
                        }
                    } else {
                        ++st.demand_waits_on_prefetch;
                        if (!stream_batch) promote.push_back(rs);
                        pending.push_back(k);
                    }
                    continue;
                }
                const size_t ns = reserve_ram(ci, it.ref.key, true, &lk);
                c.ram[ns].transient = it.staged;
                it.ram_slot = ns;
                it.ref.source = ExpertSource::Nvme;
                ++st.nvme_misses;
                reads.emplace_back(ci, ns);
                pending.push_back(k);
            }
            submitted = true;
            submit_batch(reads, ReadPriority::Demand, !stream_batch);
            promote_prefetches(ci, promote);
        } catch (...) {
            if (!submitted)   // slots taken for reads never issued: nothing will complete them
                for (const auto& cs : reads) free_ram(cls[(size_t)cs.first], cs.second);
            abort_batch(std::current_exception());
        }
        if (cfg.check_invariants) check_state(ids, n, false);
    }

    int next_ready(bool wait) {
        std::unique_lock<std::mutex> lk(mu);
        if (!active) throw std::logic_error("expert store: next_ready without an active batch");
        const uint64_t digest = st.vram_digest;
        for (;;) {
            if (pending.empty()) return -1;
            // Copy every part that has landed, across all pending GPU-lane experts (k order),
            // and return the first expert that became usable.
            int done_i = -1;
            for (size_t i = 0; i < pending.size(); ++i) {
                Item& it = items[(size_t)pending[i]];
                RamSlot& r = cls[(size_t)it.cls].ram[it.ram_slot];
                if (r.state == RamState::Failed) abort_batch(r.err);
                if (it.ref.cpu) {
                    if (r.state == RamState::Ready && done_i < 0) done_i = (int)i;
                    continue;
                }
                try {
                    if (copy_landed_parts(it) && done_i < 0) done_i = (int)i;
                } catch (...) {
                    abort_batch(std::current_exception());
                }
            }
            if (done_i >= 0) {
                const int k = pending[(size_t)done_i];
                try {
                    if (items[(size_t)k].ref.cpu) set_host(items[(size_t)k]);
                    else finish_h2d(items[(size_t)k]);
                } catch (...) {
                    abort_batch(std::current_exception());
                }
                pending.erase(pending.begin() + done_i);
                if (cfg.check_invariants)
                    NT_STORE_INVARIANT(st.vram_digest == digest, "I7", "VRAM membership changed outside begin_layer");
                return k;
            }
            if (!wait) return -2;
            cv.wait(lk);
        }
    }

    void end_layer(cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (!active) throw std::logic_error("expert store: end_layer without an active batch");
        if (!pending.empty()) throw std::logic_error("expert store: end_layer before every expert was usable");
        ++fence_seq;
        cudaEvent_t fence = nullptr;
        for (auto& it : items) {
            if (it.primary >= 0) continue;
            SlotClass& c = cls[(size_t)it.cls];
            if (!it.ref.cpu) {
                VramSlot& v = c.vram[(size_t)it.ref.vram_slot];
                if (!fence) {
                    fence = fence_ring[(size_t)(fence_seq % kFenceRing)];
                    cuda_check(cudaEventRecord(fence, stream), "cudaEventRecord (fence)");
                }
                v.fence = fence;
                v.fence_set = true;
                v.fence_seq = fence_seq;
                if (it.staged && it.ref.source != ExpertSource::Vram) {   // staged: the slot returns free
                    c.vram_idx.erase(it.ref.key);
                    v.key = UINT64_MAX;
                    st.vram_digest = mix(mix(st.vram_digest, it.ref.key), UINT64_MAX - 2);
                }
            }
            if (it.ram_slot == npos) continue;
            RamSlot& r = c.ram[it.ram_slot];
            r.claimed = false;
            if (it.staged && !r.transient) continue;   // a stream batch's RAM hit stays in the arena
            if (!it.ref.cpu) move_out(it);
            else if (it.staged) free_ram(c, it.ram_slot);   // the CPU lane is done with host[] (contract)
        }
        active = false;
        if (cfg.check_invariants) check_state(nullptr, 0, true);
    }

    void prefetch(int layer, const int32_t* ids, int n, bool transient, bool in_order) {
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t digest = st.vram_digest;
        std::vector<std::pair<int, size_t>> reads;
        for (int k = 0; k < n; ++k) {
            const uint64_t key = key_of(layer, ids[k]);
            const int ci = cls_of_key(key);
            SlotClass& c = cls[(size_t)ci];
            if (c.vram_idx.find(key) != npos || ram_find(c, key) != npos) { ++st.prefetch_skipped; continue; }
            const size_t s = reserve_ram(ci, key, false, nullptr);
            if (s == npos) { ++st.prefetch_dropped; continue; }
            c.ram[s].transient = transient;
            ++st.prefetch_issued;
            reads.emplace_back(ci, s);
        }
        // Chunking is for demand reads only: the parts merge as without it, unless in_order (a decode's next-layer
        // prefetch: the experts are queued in the caller's order, the predictions' rank, best first, so under the
        // reader's PREFETCH cap the likelier ones are read first; its experts seldom touch, merging gains little)
        if (!in_order) submit_batch(reads, ReadPriority::Prefetch, false);
        else
            for (const auto& r : reads) submit_reads(r.first, r.second, ReadPriority::Prefetch, false);
        if (cfg.check_invariants) {
            NT_STORE_INVARIANT(st.vram_digest == digest, "I7", "prefetch changed VRAM membership");
            if (!active) check_state(nullptr, 0, true);
        }
    }

    size_t cancel_prefetch(int layer, const int32_t* keep, int n) {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<uint8_t> kept((size_t)cfg.n_experts, 0);
        for (int k = 0; k < n; ++k) kept[(size_t)(key_of(layer, keep[k]) % (uint64_t)cfg.n_experts)] = 1;
        const int ci = layer_cls[(size_t)layer];
        SlotClass& c = cls[(size_t)ci];
        // the layer's transient prefetches it does not route (admission part only, unclaimed)
        std::vector<size_t> slots;
        for (size_t s = c.ram_profile; s < c.ram.size(); ++s)
            if (droppable(c.ram[s], layer, kept)) slots.push_back(s);
        return drop_transient(ci, slots);
    }

    // The same for the experts pred[0, np) only (a decode's next-layer prediction): no scan of the arena.
    size_t drop_predicted(int layer, const int32_t* pred, int np, const int32_t* keep, int n) {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<uint8_t> kept((size_t)cfg.n_experts, 0);
        for (int k = 0; k < n; ++k) kept[(size_t)(key_of(layer, keep[k]) % (uint64_t)cfg.n_experts)] = 1;
        const int ci = layer_cls[(size_t)layer];
        SlotClass& c = cls[(size_t)ci];
        std::vector<size_t> slots;
        for (int k = 0; k < np; ++k) {
            const size_t s = ram_find(c, key_of(layer, pred[k]));
            if (s != npos && s >= c.ram_profile && droppable(c.ram[s], layer, kept) &&
                std::find(slots.begin(), slots.end(), s) == slots.end())
                slots.push_back(s);
        }
        return slots.empty() ? 0 : drop_transient(ci, slots);
    }

    // A transient prefetch of `layer` that its routing (kept[expert] != 0) does not use, unclaimed and not dropped yet.
    bool droppable(const RamSlot& r, int layer, const std::vector<uint8_t>& kept) const {
        return r.state != RamState::Free && r.state != RamState::Failed && !r.claimed && r.transient && !r.cancelled &&
               r.key != UINT64_MAX && layer_of(r.key) == layer && !kept[(size_t)(r.key % (uint64_t)cfg.n_experts)];
    }

    // Drops the transient prefetches in class ci's admission slots `slots` (caller holds mu; each droppable):
    // landed ones leave the arena now, queued requests that fill only dropped slots are taken out of the reader's
    // queue (never read), an expert with a part still in flight leaves the index and its slot returns free when that
    // read lands (I2). Returns the experts dropped.
    size_t drop_transient(int ci, const std::vector<size_t>& slots) {
        SlotClass& c = cls[(size_t)ci];
        std::unordered_map<size_t, uint8_t> drop;   // slot -> still to drop
        for (size_t s : slots) drop[s] = 1;
        size_t n_drop = 0;
        // landed ones leave the arena now (no consumer will come for them)
        for (size_t s : slots)
            if (c.ram[s].state == RamState::Ready && event_done(c.ram[s].fence, c.ram[s].fence_set)) {
                free_ram(c, s);
                drop[s] = 0;
                ++n_drop;
                ++st.prefetch_cancelled;
            }
        // queued requests whose every part fills a dropped slot are taken out of the reader's queue
        const std::vector<io::ReadRequest> gone =
            reader.cancel_queued(ReadPriority::Prefetch, [&](const io::ReadRequest& q) {
                if (!(q.tag & kPfTag)) return false;
                auto it = pf_reqs.find(q.tag);
                if (it == pf_reqs.end()) return false;
                for (const PfPart& x : it->second) {
                    auto d = drop.find(x.s);
                    if (x.ci != ci || d == drop.end() || !d->second) return false;
                }
                return true;
            });
        std::unordered_map<size_t, uint8_t> touched;
        for (const io::ReadRequest& q : gone) {
            auto it = pf_reqs.find(q.tag);
            for (const PfPart& x : it->second) {
                RamSlot& r = c.ram[x.s];
                --r.part_left[x.p];
                --r.reads_left;
                --inflight_reads;
                touched[x.s] = 1;
            }
            --st.read_requests;
            st.read_bytes -= q.len;
            st.cancelled_bytes += q.len;
            pf_reqs.erase(it);
        }
        // every other dropped expert is still reading (some or all of its parts in flight): it leaves the index too
        for (size_t s : slots) {
            if ((!touched.count(s) && !drop[s]) || c.ram[s].state != RamState::Reading) continue;
            RamSlot& r = c.ram[s];
            c.ram_idx.erase(r.key);   // unindexed now; its slot is reusable once state is Free (I2)
            ++n_drop;
            ++st.prefetch_cancelled;
            if (r.reads_left == 0) release_cancelled(r);
            else r.cancelled = true;   // a part still in flight: part_done frees it
        }
        cv.notify_all();
        if (cfg.check_invariants && !active) check_state(nullptr, 0, true);
        return n_drop;
    }

    void load_profile(const std::vector<std::pair<int, int>>& ranked, int percent) {
        std::unique_lock<std::mutex> lk(mu);
        if (percent < 0 || percent >= 100) throw std::invalid_argument("expert store: profile percent must be 0..99");
        if (active || st.batches || inflight_reads || st.prefetch_issued || profile_done)
            throw std::logic_error("expert store: load_profile must run once, before any batch or prefetch");
        profile_done = true;
        const uint64_t digest = st.vram_digest;
        if (cfg.ram_rank_window > 1 || cfg.vram_rank_window > 1) {   // victims by rank (a pair's first occurrence)
            prank.assign((size_t)cfg.n_layers * (size_t)cfg.n_experts, UINT32_MAX);
            for (size_t i = 0; i < ranked.size(); ++i) {
                uint32_t& r = prank[(size_t)key_of(ranked[i].first, ranked[i].second)];
                if (r == UINT32_MAX) r = (uint32_t)i;
            }
        }
        for (auto& c : cls) {
            c.ram_profile = c.n_ram * (size_t)percent / 100;
            if (!c.ram_profile) continue;
            c.ram_idx = TierIndex();
            c.ram_idx.configure(c.n_ram - c.ram_profile, cfg.ram_protected_percent, c.ram_profile);
            st.profile_slots += c.ram_profile;
        }
        std::vector<std::pair<int, size_t>> loading;
        for (const auto& le : ranked) {
            const uint64_t key = key_of(le.first, le.second);
            const int ci = cls_of_key(key);
            SlotClass& c = cls[(size_t)ci];
            if (c.profile.size() >= c.ram_profile || c.profile.count(key) || c.vram_idx.find(key) != npos) continue;
            const size_t s = c.profile.size();
            c.profile.emplace(key, s);
            c.ram[s].owner = key;
            take_ram(c.ram[s], key, true);   // claimed until landed, so a failure is reported here
            submit_reads(ci, s, ReadPriority::Demand);
            loading.emplace_back(ci, s);
        }
        // Seed the admission part with the next ranks (SIM: with seeding, a small or empty profile
        // part is best), inserted from the lowest rank up so the hottest sits at the MRU end.
        std::vector<std::vector<uint64_t>> seed(cls.size());
        for (const auto& le : ranked) {
            const uint64_t key = key_of(le.first, le.second);
            const int ci = cls_of_key(key);
            SlotClass& c = cls[(size_t)ci];
            auto& v = seed[(size_t)ci];
            if (v.size() >= c.ram_idx.capacity() || c.profile.count(key) || c.vram_idx.find(key) != npos ||
                std::find(v.begin(), v.end(), key) != v.end())
                continue;
            v.push_back(key);
        }
        for (size_t ci = 0; ci < cls.size(); ++ci) {
            SlotClass& c = cls[ci];
            for (auto it = seed[ci].rbegin(); it != seed[ci].rend(); ++it) {
                uint64_t evicted;
                const size_t s = c.ram_idx.insert(
                    *it, 0, [&](size_t i) { return ram_free_ok(c, i); }, [](size_t) { return false; }, &evicted);
                NT_STORE_INVARIANT(s != npos, "I2", "no free admission slot while seeding");
                take_ram(c.ram[s], *it, true);
                submit_reads((int)ci, s, ReadPriority::Demand);
                loading.emplace_back((int)ci, s);
            }
        }
        cv.wait(lk, [&] { return inflight_reads == 0; });
        std::exception_ptr err;
        for (const auto& cs : loading) {
            SlotClass& c = cls[(size_t)cs.first];
            RamSlot& r = c.ram[cs.second];
            r.claimed = false;
            if (r.state == RamState::Failed) {
                if (!err) err = r.err;
                free_ram(c, cs.second);
            } else if (cs.second < c.ram_profile) {
                ++st.profile_loaded;
            } else {
                ++st.admission_seeded;
            }
        }
        if (cfg.check_invariants) {
            NT_STORE_INVARIANT(st.vram_digest == digest, "I7", "load_profile changed VRAM membership");
            check_state(nullptr, 0, true);
        }
        if (err) std::rethrow_exception(err);
    }

    // --- adaptive swaps (S8b; policy in expert_store_adapt.cpp) ------------
    bool adapt_on() const { return cfg.swaps.every > 0 && cfg.swaps.max > 0; }

    std::vector<uint8_t> vram_resident() const {
        std::vector<uint8_t> res((size_t)cfg.n_layers * (size_t)cfg.n_experts, 0);
        for (const auto& c : cls) c.vram_idx.for_each([&](uint64_t key, size_t) { res[(size_t)key] = 1; });
        return res;
    }

    void commit_tokens(int n) {
        std::unique_lock<std::mutex> lk(mu);
        if (active) throw std::logic_error("expert store: commit_tokens during a batch");
        if (n < 0) throw std::invalid_argument("expert store: negative committed token count");
        const uint64_t before = st.committed_tokens;
        st.committed_tokens += (uint64_t)n;
        if (!adapt_on()) return;
        const uint64_t every = (uint64_t)cfg.swaps.every;
        std::exception_ptr err;
        for (uint64_t r = before / every; r < st.committed_tokens / every; ++r) {
            std::exception_ptr e = swap_round(lk);
            if (e && !err) err = e;
        }
        if (cfg.check_invariants) check_state(nullptr, 0, true);
        if (err) std::rethrow_exception(err);
    }

    // One round: choose from (usage, VRAM residency) only (I7), then decay. Swaps run in chunks
    // no larger than the smallest admission part, because every source slot of a chunk stays
    // claimed until its H2D is enqueued. Returns the first read failure (its swaps are dropped).
    std::exception_ptr swap_round(std::unique_lock<std::mutex>& lk) {
        ++st.swap_rounds;
        const std::vector<uint8_t> res = vram_resident();
        const std::vector<SwapPick> picks = choose_swaps(cfg.n_layers, cfg.n_experts, usage.data(), res.data(), cfg.swaps);
        for (size_t i = 0; i < usage.size(); ++i) {
            heat[i] += (double)usage[i];
            usage[i] *= cfg.swaps.decay;
        }
        size_t chunk = SIZE_MAX;
        for (const auto& c : cls) chunk = std::min(chunk, c.ram_idx.capacity());
        std::exception_ptr err;
        std::vector<Item> moves;
        for (size_t i0 = 0; i0 < picks.size(); i0 += chunk) {
            const size_t i1 = std::min(picks.size(), i0 + chunk);
            moves.assign(i1 - i0, Item{});
            // 1. Claim the arena copies first, so no demotion below evicts a source.
            for (size_t i = i0; i < i1; ++i) {
                const SwapPick& p = picks[i];
                Item& it = moves[i - i0];
                it.ref.key = key_of(p.layer, p.in);
                it.cls = layer_cls[(size_t)p.layer];
                SlotClass& c = cls[(size_t)it.cls];
                NT_STORE_INVARIANT(c.vram_idx.find(it.ref.key) == npos &&
                                       c.vram_idx.find(key_of(p.layer, p.out)) != npos,
                                   "I7", "swap pick inconsistent with VRAM residency");
                const size_t rs = ram_find(c, it.ref.key);
                if (rs == npos) continue;
                RamSlot& r = c.ram[rs];
                NT_STORE_INVARIANT(!r.claimed && r.state != RamState::Failed, "I2", "swap source claimed or failed");
                r.claimed = true;   // a prefetch still READING is waited for below
                it.ram_slot = rs;
                ++st.swap_ram;
            }
            // 2. VRAM membership: the candidate takes a free slot of its class or its victim's.
            for (size_t i = i0; i < i1; ++i) {
                Item& it = moves[i - i0];
                SlotClass& c = cls[(size_t)it.cls];
                const size_t out_slot = c.vram_idx.find(key_of(picks[i].layer, picks[i].out));
                uint64_t evicted;
                const size_t s = c.vram_idx.insert(
                    it.ref.key, batch_id, [](size_t) { return true; }, [&](size_t v) { return v == out_slot; },
                    &evicted);
                NT_STORE_INVARIANT(s != npos, "I7", "no VRAM slot for a swap");
                VramSlot& v = c.vram[s];
                if (!event_done(v.fence, v.fence_set) || !event_done(v.copy_done, v.copy_set)) {
                    ++st.vram_fence_waits;   // the last window's consumer; fixed by the pick, not timing
                    wait_vram_slot(v, lk);
                }
                st.vram_digest = mix(mix(mix(st.vram_digest, it.ref.key), s), evicted);
                if (evicted != UINT64_MAX) {
                    ++st.vram_evictions;
                    demote(it.cls, s, evicted);
                }
                v.key = it.ref.key;
                v.batch = batch_id;
                it.ref.vram_slot = (int)s;
                it.ref.dev = v.dev;
            }
            // 3. Candidates in neither tier are read from the file (claimed, so never stolen).
            for (Item& it : moves) {
                if (it.ram_slot != npos) continue;
                it.ram_slot = reserve_ram(it.cls, it.ref.key, true, &lk);
                submit_reads(it.cls, it.ram_slot, ReadPriority::Demand);
                ++st.swap_reads;
            }
            cv.wait(lk, [&] {
                for (const Item& it : moves)
                    if (cls[(size_t)it.cls].ram[it.ram_slot].state == RamState::Reading) return false;
                return true;
            });
            // 4. Copies; the expert leaves the arena (exclusive tiers).
            for (Item& it : moves) {
                SlotClass& c = cls[(size_t)it.cls];
                if (c.ram[it.ram_slot].state == RamState::Failed) {
                    if (!err) err = c.ram[it.ram_slot].err;
                    c.vram_idx.erase(it.ref.key);
                    c.vram[(size_t)it.ref.vram_slot].key = UINT64_MAX;
                    c.vram[(size_t)it.ref.vram_slot].batch = 0;
                    st.vram_digest = mix(mix(st.vram_digest, it.ref.key), UINT64_MAX - 1);
                    free_ram(c, it.ram_slot);
                    ++st.swap_failed;
                    continue;
                }
                enqueue_h2d(it);
                move_out(it);
                ++st.swaps;
            }
        }
        return err;
    }

    std::vector<std::pair<int, int>> learned_profile(const std::vector<std::pair<int, int>>& prior) const {
        std::lock_guard<std::mutex> lk(mu);
        std::vector<double> h = heat;
        for (size_t i = 0; i < h.size(); ++i) h[i] += (double)usage[i];
        return rank_learned_profile(cfg.n_layers, cfg.n_experts, vram_resident(), h, prior);
    }

    // Full-state scan (check_invariants). quiescent: no batch is active, so no expert may be
    // in transit between the tiers.
    void check_state(const int32_t* ids, int n, bool quiescent) {
        for (int k = 0; k < n; ++k) {
            const Item& it = items[(size_t)k];
            const ExpertRef& r = it.primary >= 0 ? items[(size_t)it.primary].ref : it.ref;
            NT_STORE_INVARIANT(r.key == key_of(active_layer, ids[k]), "I4",
                               "ref " + std::to_string(k) + " is not the expert of ids[k]");
        }
        for (size_t ci = 0; ci < cls.size(); ++ci) {
            const SlotClass& c = cls[ci];
            c.vram_idx.for_each([&](uint64_t key, size_t s) {
                NT_STORE_INVARIANT(cls_of_key(key) == (int)ci && s < c.vram.size() && c.vram[s].key == key, "I3",
                                   "VRAM index entry " + std::to_string(key) + " not in its slot/class");
                // Exclusive tiers: outside a batch, nothing in VRAM is also in the arena.
                if (quiescent)
                    NT_STORE_INVARIANT(ram_find(c, key) == npos, "exclusive",
                                       "expert " + std::to_string(key) + " in both VRAM and RAM");
            });
            c.ram_idx.for_each([&](uint64_t key, size_t s) {
                NT_STORE_INVARIANT(cls_of_key(key) == (int)ci && s >= c.ram_profile && s < c.ram.size() &&
                                       c.ram[s].key == key && c.ram[s].state != RamState::Free,
                                   "I3", "admission entry " + std::to_string(key) + " not in its slot/class");
                NT_STORE_INVARIANT(!c.profile.count(key), "I3", "profile expert in the admission part");
            });
            for (const auto& kv : c.profile)
                NT_STORE_INVARIANT(cls_of_key(kv.first) == (int)ci && kv.second < c.ram_profile &&
                                       c.ram[kv.second].owner == kv.first,
                                   "I3", "profile expert " + std::to_string(kv.first) + " not in its own slot");
            for (size_t s = 0; s < c.ram.size(); ++s) {
                const RamSlot& r = c.ram[s];
                if (quiescent) NT_STORE_INVARIANT(!r.claimed, "I2", "RAM slot claimed outside a batch");
                if (r.cancelled) {   // unindexed while a read in flight still writes it
                    NT_STORE_INVARIANT(r.state == RamState::Reading && !r.claimed && ram_find(c, r.key) != s, "I2",
                                       "cancelled RAM slot " + std::to_string(s) + " not a pending unindexed read");
                    continue;
                }
                if (r.state == RamState::Free) continue;
                NT_STORE_INVARIANT(ram_find(c, r.key) == s, "I3", "RAM slot " + std::to_string(s) + " not indexed");
            }
        }
    }
};

ExpertStore::ExpertStore(const ExpertStoreConfig& cfg, io::Reader& reader)
    : impl_(std::make_unique<Impl>(cfg, reader)) {
    impl_->init();
}

ExpertStore::~ExpertStore() = default;

uint64_t ExpertStore::key(int layer, int expert) const { return impl_->key_of(layer, expert); }
int ExpertStore::slot_classes() const { return (int)impl_->cls.size(); }
int ExpertStore::slot_class(int layer) const {
    (void)impl_->layer_class(layer);
    return impl_->layer_cls[(size_t)layer];
}
size_t ExpertStore::vram_slots(int layer) const { return impl_->layer_class(layer).n_vram; }
size_t ExpertStore::ram_slots(int layer) const { return impl_->layer_class(layer).n_ram; }
size_t ExpertStore::vram_slot_bytes(int layer) const { return impl_->layer_class(layer).vram_slot_bytes; }
size_t ExpertStore::ram_slot_bytes(int layer) const { return impl_->layer_class(layer).ram_slot_bytes; }
int ExpertStore::parts(int layer) const { return (int)impl_->layer_class(layer).part_len.size(); }
size_t ExpertStore::part_offset(int layer, int part) const {
    return impl_->layer_class(layer).part_dev_off.at((size_t)part);
}
size_t ExpertStore::part_len(int layer, int part) const { return impl_->layer_class(layer).part_len.at((size_t)part); }
size_t ExpertStore::vram_bytes() const {
    size_t b = 0;
    for (const auto& c : impl_->cls) b += c.n_vram * c.vram_slot_bytes;
    return b;
}
size_t ExpertStore::pinned_bytes() const {
    size_t b = 0;
    for (const auto& c : impl_->cls) b += c.n_ram * c.ram_slot_bytes;
    return b;
}
cudaStream_t ExpertStore::copy_stream() const { return impl_->copy_stream; }

void ExpertStore::load_profile(const std::vector<std::pair<int, int>>& ranked, int percent) {
    impl_->load_profile(ranked, percent);
}

void ExpertStore::begin_layer(int layer, const int32_t* ids, int n, const uint8_t* cpu, bool stream,
                              const uint8_t* keep) {
    impl_->begin_layer(layer, ids, n, cpu, stream, keep);
}

const ExpertRef& ExpertStore::ref(int k) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const Item& it = impl_->items.at((size_t)k);
    return it.primary >= 0 ? impl_->items[(size_t)it.primary].ref : it.ref;
}

int ExpertStore::batch_size() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return (int)impl_->items.size();
}

int ExpertStore::next_ready(bool wait) { return impl_->next_ready(wait); }

void ExpertStore::wait_all() {
    while (impl_->next_ready(true) >= 0) {}
}

void ExpertStore::end_layer(cudaStream_t stream) { impl_->end_layer(stream); }

size_t ExpertStore::cancel_prefetch(int layer, const int32_t* keep, int n) {
    return impl_->cancel_prefetch(layer, keep, n);
}

size_t ExpertStore::drop_predicted(int layer, const int32_t* pred, int np, const int32_t* keep, int n) {
    return impl_->drop_predicted(layer, pred, np, keep, n);
}

void ExpertStore::cancel_batch() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->active) return;
    impl_->drop_batch();
    if (impl_->cfg.check_invariants) impl_->check_state(nullptr, 0, true);
}

void ExpertStore::prefetch(int layer, const int32_t* ids, int n, bool transient, bool in_order) {
    impl_->prefetch(layer, ids, n, transient, in_order);
}

void ExpertStore::drain_reads() {
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv.wait(lk, [&] { return impl_->inflight_reads == 0; });
}

void ExpertStore::commit_tokens(int n) { impl_->commit_tokens(n); }

std::vector<std::pair<int, int>> ExpertStore::learned_profile(const std::vector<std::pair<int, int>>& prior) const {
    return impl_->learned_profile(prior);
}

StoreStats ExpertStore::stats() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->st;
}

bool ExpertStore::in_vram(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint64_t key = impl_->key_of(layer, expert);
    return impl_->cls[(size_t)impl_->cls_of_key(key)].vram_idx.find(key) != npos;
}

std::vector<uint8_t> ExpertStore::vram_resident() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->vram_resident();
}

bool ExpertStore::in_ram(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint64_t key = impl_->key_of(layer, expert);
    return impl_->ram_find(impl_->cls[(size_t)impl_->cls_of_key(key)], key) != npos;
}

bool ExpertStore::in_profile(int layer, int expert) const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uint64_t key = impl_->key_of(layer, expert);
    return impl_->cls[(size_t)impl_->cls_of_key(key)].profile.count(key) != 0;
}

} // namespace nt::moe

#pragma once

// MoE expert store: VRAM slot tier, pinned RAM arena (profile part + SLRU admission part) and
// O_DIRECT reads from the model file (DESIGN 2.4-2.6; DESIGN-v2 7, DESIGN-v2b 4.4, 7.4, 9).
// Owner: S8a, moved from src/model/qwen4exp/q4x_streamer.{h,cpp} (T1.5, T2.3) and extended.
//
// Experts are read in place from the GGUF: expert e of a layer is a list of parts (gate, up,
// down, or gate_up, down), part p at file offset base_p + e * stride_p, len_p bytes, usually
// not sector-aligned. The reader fetches the aligned superset of each part into a pinned RAM
// slot and records in_off; the H2D copies len_p bytes from slot + in_off into the VRAM slot,
// laid out [part0 | part1 | ...] at part_offset(layer, p).
//
// Per-layer slot sizes: layers whose parts have the same lengths form one slot class with its
// own VRAM and RAM slots (a mixed-quant file has several classes; a single-type file has one).
// The per-layer slot counts of the config are summed per class; slots of a class are shared
// by its layers through one SLRU per tier.
//
// Exclusive tiers: once an upload has landed an expert lives in VRAM or in the RAM arena, never
// both. A RAM-tier expert uploaded for the GPU lane leaves the arena at end_layer (its slot is
// reused only after the H2D that reads it completes, I2); an expert read from the file for the
// GPU lane passes through an admission slot as staging and leaves it the same way. A VRAM
// victim is copied back (D2H, on its own stream) into the arena: into its fixed profile slot
// when it is a profile expert, else into the admission part when a slot can be had without
// waiting.
//
// RAM arena of a class = profile part (slots [0, P), filled once by load_profile() with the
// best-ranked experts not in VRAM, each owning one fixed slot, never evicted by traffic; the
// admission part is seeded with the next ranks) +
// admission part (slots [P, ram_slots), SLRU over every other arena entry: file reads for the
// CPU lane, prefetches, demoted VRAM victims, and staging for GPU-lane file reads). Slot
// addresses never move (stable addresses for CPU compute); ref(k).host[p] points at part p
// of a CPU-lane expert.
//
// Decode use, one layer at a time from one orchestrator thread:
//
//   s.begin_layer(l, ids, n, cpu);    // cpu[k] != 0: expert k is computed by the CPU lane
//   GPU lane: if s.ref(k).uploaded, launch expert k (wait on ref(k).ready if set)
//   CPU lane: if s.ref(k).host_ready, compute from ref(k).host[]
//   while ((k = s.next_ready()) >= 0) // blocks until one more expert is usable
//       GPU lane: cudaStreamWaitEvent(compute, s.ref(k).ready); launch expert k
//       CPU lane: compute from ref(k).host[]
//   s.end_layer(compute);             // fences every VRAM slot of the layer, releases claims
//
// Refs stay in the caller's k order whatever the arrival order (I4).
//
// Stream batches (begin_layer(..., stream = true), the prefill's under Q4X_PREFILL_ADMIT=0): a prompt
// routes about half of every layer's experts, more than both tiers hold, so admitting them would evict
// the experts later layers (and the next prompt) hit. A stream batch stages instead: a GPU-lane expert
// not in VRAM takes a VRAM slot (a free one, else the SLRU tail as in a normal batch) and leaves VRAM
// again at end_layer (the slot returns free); a RAM hit is copied up and stays in the arena; a file read
// (either lane) and a consumed transient prefetch (prefetch(..., transient = true)) leave the arena at
// end_layer. Once a prompt's first layers have freed staging slots, later stream batches evict nothing.
//
// Invariants. I1-I3 and I5 are checked in every build (the cost is noise next to a read); a
// violation throws std::logic_error naming the invariant. With check_invariants (default on in
// builds without NDEBUG) the store also scans its whole state after every batch:
//   I1  a VRAM slot is never chosen as a victim or written while its fence (the last compute
//       event recorded by end_layer) or its previous H2D is incomplete.
//   I2  a RAM slot that is READING, or whose H2D or D2H is in flight, is never stolen; a slot
//       claimed by the current demand batch is never reused by a prefetch or a demotion.
//   I3  keys are layer * n_experts + expert integers, range-checked; every index entry sits in
//       the slot class of its layer.
//   I4  ref(k) is the expert of ids[k] (caller's order).
//   I5  every O_DIRECT buffer, offset and length is DIO-aligned (direct_reader).
//   I7  (VictimPolicy::Ordered, the default) the VRAM tier is a function of the demand sequence
//       alone: the victim is the SLRU tail outside the current batch, waited for when fenced,
//       never chosen by fence or I/O timing, and only begin_layer, commit_tokens (swaps) and the
//       end_layer of a stream batch (its staged experts leave) change VRAM membership (prefetch,
//       reads, demotions and other end_layers never do).
//       stats().vram_digest hashes every VRAM membership change so runs can be compared.
//       VictimPolicy::SkipFenced (T1.5)
//       passes over fenced victims and is timing-dependent.
//   Exclusive tiers as above (scan only).
//
// A demand batch with more distinct GPU-lane experts than VRAM slots of the class, or more
// non-VRAM experts than RAM slots of the admission part, throws std::length_error before
// touching any state. A failed read surfaces from next_ready()/wait_all() as the reader's
// exception; the failed experts are dropped from both tiers and the batch ends.

#include "io/direct_reader.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace nt::moe {

constexpr int kMaxExpertParts = 3;

// One expert tensor of one layer: expert e lives at base + e * stride, len bytes.
struct ExpertTensorPart {
    int      file = -1;   // Reader file id
    uint64_t base = 0;    // absolute file offset of expert 0
    uint64_t stride = 0;  // bytes between consecutive experts
    size_t   len = 0;     // bytes per expert (== stride for GGUF expert tensors)
};

enum class VictimPolicy : int {
    Ordered = 0,      // I7: SLRU order only; a fenced victim is waited for
    SkipFenced = 1,   // T1.5: pass over fenced victims, wait only when all are fenced
};

// Adaptive VRAM swaps (task S8b; Strata's adaptive tier, DESIGN-v2 M5, count-based only). Every
// begin_layer adds 1 to the usage of each routed entry; commit_tokens() runs a round each time
// the committed-token count reaches a multiple of `every`: per layer the most-used experts not
// in VRAM (usage >= min_count) are paired with the least-used VRAM experts of the same layer,
// best against worst, stopping at the first pair whose candidate does not beat its victim by
// min_gain; the `max` largest gains over all layers are swapped; then usage *= decay.
// every == 0 or max == 0: no counting, no swaps.
struct SwapConfig {
    int every = 16;           // Q4X_SWAP_EVERY: committed tokens per round
    int max = 96;             // Q4X_SWAP_MAX: swaps per round
    float decay = 0.7f;       // Strata --adapt-decay
    float min_gain = 1.5f;    // Strata --adapt-min-gain
    float min_count = 2.0f;   // Strata's candidate floor
};

struct SwapPick {
    int layer = 0, in = 0, out = 0;   // expert `in` replaces resident expert `out` of `layer`
    float gain = 0;
};

// The policy alone (expert_store_adapt.cpp): usage and resident are indexed by
// layer * n_experts + expert. Deterministic: ties go to the lower expert id within a layer and
// to (layer, candidate) order between layers.
std::vector<SwapPick> choose_swaps(int n_layers, int n_experts, const float* usage, const uint8_t* resident,
                                   const SwapConfig& cfg);

struct ExpertStoreConfig {
    int n_layers = 0;
    int n_experts = 0;
    // layers[l] lists the 1..3 parts of layer l. Part lengths may differ between layers.
    std::vector<std::vector<ExpertTensorPart>> layers;
    // Per layer; summed over the layers of each slot class. Every class needs >= 1 of each.
    std::vector<size_t> vram_slots;
    std::vector<size_t> ram_slots;
    int vram_protected_percent = 50;   // SLRU protected share (DESIGN 2.4)
    int ram_protected_percent = 0;     // of the admission part
    VictimPolicy vram_victims = VictimPolicy::Ordered;
    size_t io_align = 4096;            // superset alignment; >= every file's dio_align
    size_t ram_arena_bytes = size_t(1) << 30;   // pinned allocation unit
    // Largest single read request (T2.3). 0 reads each part's aligned span in one request;
    // otherwise the span is split into requests of at most read_chunk bytes (a multiple of
    // io_align), so the reader pool keeps more reads of one layer in flight.
    size_t read_chunk = 0;
    // Adaptive chunking (row Q10), only with read_chunk == 0: when a demand expert is submitted
    // while the store has fewer reads in flight than reader threads, each part is split into
    // about idle / parts requests of at least chunk_min bytes. 0 = off. Not for a stream batch's reads nor
    // prefetches: those merge as below whatever chunk_min is.
    size_t chunk_min = 0;
    // Merged reads (only with read_chunk == 0, and chunk_min == 0 for a normal batch): the file reads one begin_layer or
    // prefetch call submits are sorted by offset, and parts whose aligned spans touch (the same part of
    // consecutive experts) are read in one request of at most merge_max bytes, copied out of the reader's
    // bounce buffer (Strata's merge rule). 0 = one request per part.
    size_t merge_max = size_t(4) << 20;
    // Rank-aware arena victims (> 1, after load_profile): an admission-part victim is the worst profile rank
    // among the ram_rank_window oldest evictable probation entries (unranked pairs rank last, ties go to the
    // older), so experts every prompt routes stay resident longer. 0/1: the plain SLRU tail. Arena membership
    // never changes VRAM membership or any bits (I7); timing only.
    size_t ram_rank_window = 0;
    // The same rule for VRAM victims (VictimPolicy::Ordered only), over the SLRU's probation segment outside the
    // current batch: still a function of the demand sequence and the static profile (I7). 0/1: the SLRU tail.
    size_t vram_rank_window = 0;
    // Copy each part of a demand miss to VRAM as soon as that part's reads land (T2.3).
    // false: the whole expert is copied once all its parts are in (the T1.5 behavior).
    bool part_h2d = true;
    SwapConfig swaps;
#ifdef NDEBUG
    bool check_invariants = false;     // full-state scans after every batch (see above)
#else
    bool check_invariants = true;
#endif
};

enum class ExpertSource : int { Vram = 0, Ram = 1, Nvme = 2 };

struct ExpertRef {
    uint64_t key = 0;
    const uint8_t* dev = nullptr;   // GPU lane: VRAM slot base; valid until end_layer
    int vram_slot = -1;
    ExpertSource source = ExpertSource::Nvme;
    bool cpu = false;               // CPU lane: no VRAM slot, data in the RAM arena
    bool uploaded = false;          // GPU lane: data resident or its H2D enqueued
    bool host_ready = false;        // CPU lane: host[] holds the expert's bytes
    // GPU lane: when set, the consumer stream must cudaStreamWaitEvent on it before reading
    // dev. Null when the data was resident before the batch.
    cudaEvent_t ready = nullptr;
    // CPU lane: part p of the expert in the pinned arena (the slot address never moves while
    // the expert is resident); valid once host_ready, until end_layer.
    const uint8_t* host[kMaxExpertParts] = {};
};

struct StoreStats {
    uint64_t batches = 0;
    uint64_t vram_hits = 0, ram_hits = 0, nvme_misses = 0;
    uint64_t cpu_refs = 0;            // experts served to the CPU lane
    uint64_t h2d_copies = 0, h2d_bytes = 0;
    uint64_t read_requests = 0, read_bytes = 0, read_errors = 0;
    uint64_t prefetch_issued = 0, prefetch_skipped = 0, prefetch_dropped = 0;
    uint64_t demand_waits_on_prefetch = 0;
    uint64_t prefetch_promoted = 0;   // queued prefetch requests moved to DEMAND priority by a batch waiting on them
    uint64_t prefetch_cancelled = 0, cancelled_bytes = 0;   // cancel_prefetch: experts dropped, request bytes never read
    uint64_t vram_fence_skips = 0;    // fenced VRAM slots passed over as victims (SkipFenced)
    uint64_t vram_fence_waits = 0;    // waits on a fenced victim (I1)
    uint64_t ram_busy_skips = 0;      // busy/claimed RAM slots passed over as victims (I2)
    uint64_t ram_waits = 0;           // demand waits for a RAM slot to become free
    uint64_t vram_evictions = 0, ram_evictions = 0;
    uint64_t ram_moves = 0;           // arena entries released after their upload (exclusive)
    uint64_t demotions = 0, demotion_bytes = 0, demotions_dropped = 0;   // VRAM victims -> arena
    uint64_t profile_slots = 0, profile_loaded = 0, admission_seeded = 0;
    uint64_t committed_tokens = 0, swap_rounds = 0, swaps = 0;
    uint64_t swap_ram = 0, swap_reads = 0;   // swapped-in experts copied from the arena / read from the file
    uint64_t swap_failed = 0;                 // swaps dropped by a failed read
    uint64_t vram_digest = 0;         // hash of every VRAM membership change, in order (I7)
};

class ExpertStore {
public:
    // The reader may be shared with other users (PLE store). Allocates the pinned RAM arenas,
    // the VRAM arenas, events and two copy streams on the current device. Throws on invalid
    // config or allocation failure.
    ExpertStore(const ExpertStoreConfig& cfg, io::Reader& reader);
    ~ExpertStore();   // waits for this store's in-flight reads and copies
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    uint64_t key(int layer, int expert) const;   // I3: range-checked
    int slot_classes() const;
    int slot_class(int layer) const;
    size_t vram_slots(int layer) const;          // slots of the layer's class
    size_t ram_slots(int layer) const;
    size_t vram_slot_bytes(int layer) const;
    size_t ram_slot_bytes(int layer) const;
    int parts(int layer) const;
    size_t part_offset(int layer, int part) const;   // device offset of part p inside a VRAM slot
    size_t part_len(int layer, int part) const;
    size_t vram_bytes() const;                   // all VRAM slots, all classes
    size_t pinned_bytes() const;                 // all RAM slots, all classes
    cudaStream_t copy_stream() const;

    // Fills the profile part: `percent` (0..99) of each class's RAM slots go to the best-ranked
    // experts (ranked[0] first, (layer, expert) pairs) of that class not in VRAM; each owns one
    // fixed slot. The admission part is then seeded with the next ranks, the hottest at the MRU
    // end (task SIM: with seeding, 0-25 % profile is best). Call once, before the first
    // begin_layer or prefetch. Blocks until the reads land; rethrows a read failure.
    void load_profile(const std::vector<std::pair<int, int>>& ranked, int percent);

    // Demand batch for one layer; ids may repeat (repeats share a slot and a lane: the lane of
    // the first occurrence). cpu may be null (all GPU lane); cpu[k] is ignored for experts
    // already in VRAM (the lane split covers non-VRAM experts only, DESIGN-v2b 4.2).
    // Must be followed by end_layer() before the next begin_layer(). stream: a stream batch (above);
    // keep[k] != 0 (may be null) admits expert k of a stream batch as a normal batch would.
    void begin_layer(int layer, const int32_t* ids, int n, const uint8_t* cpu = nullptr, bool stream = false,
                     const uint8_t* keep = nullptr);
    const ExpertRef& ref(int k) const;
    int batch_size() const;
    // GPU lane: enqueues the H2D of every expert part whose reads have landed, as each lands
    // (T2.3). Returns the index k of one more expert that became usable (GPU lane: every part
    // enqueued, ref(k).ready fires after the last; CPU lane: ref(k).host_ready); -1 when every
    // expert of the batch is usable. Blocks while reads are outstanding. Rethrows a read failure
    // (the batch is aborted and needs no end_layer()). wait == false: returns -2 instead of
    // blocking when experts are still pending but none is usable yet (the caller can launch
    // the ones it holds and come back).
    int next_ready(bool wait = true);
    void wait_all();
    // Records the fence of every VRAM slot of the batch on stream (the stream that consumed the
    // experts), releases the batch's RAM claims and moves uploaded experts out of the arena.
    // The CPU lane must be done with host[] before this call.
    void end_layer(cudaStream_t stream);
    // Ends the active batch without end_layer() after a failure outside the store (a no-op
    // without one): as a failed read does, drops the experts that never reached VRAM and
    // releases the claims. Records no fence: every stream that read the batch must be idle.
    void cancel_batch();

    // Prefetch into the admission part at PREFETCH priority (a normal batch that then routes the expert moves its
    // requests still queued to DEMAND priority). Never blocks, never evicts a busy
    // or claimed slot (I2); experts already in either tier are skipped, and requests that find
    // no evictable slot are dropped. transient: the entry leaves the arena once a stream batch used it.
    // in_order: the requests are queued in ids order, unmerged (a decode's prediction, best rank first).
    void prefetch(int layer, const int32_t* ids, int n, bool transient = false, bool in_order = false);
    // The layer's routing is known (keep[0, n) = its experts): its transient prefetches outside keep are dropped.
    // A landed one leaves the arena; a queued merged request whose every part fills a dropped expert is taken out
    // of the reader's queue (never read); an expert with a part still in flight leaves the index now and its slot
    // returns free when that read lands (I2). Requests that also fill a kept expert are left alone. Returns the
    // experts dropped. Never changes VRAM membership (I7) and no expert anyone routes.
    size_t cancel_prefetch(int layer, const int32_t* keep, int n);
    // The same over the experts pred[0, np) only, without scanning the arena (a decode's next-layer prediction,
    // read transient: the predicted experts the layer does not route leave the arena or are never read).
    size_t drop_predicted(int layer, const int32_t* pred, int np, const int32_t* keep, int n);

    // Blocks until every read this store submitted has finished.
    void drain_reads();

    // Window boundary (I7 rule 2): n tokens were committed. Runs one swap round (SwapConfig) for
    // each multiple of swaps.every the committed count reaches. A round changes VRAM membership
    // here and nowhere else: each victim is evicted (demoted to the arena, waiting for its
    // consumer fence) and its expert admitted; the swapped-in bytes come from the arena (H2D,
    // the expert then leaves it) or, when not there, from the file, read and waited for before
    // this call returns. The choice depends only on the routing counted and the VRAM residency,
    // never on RAM-vs-SSD membership or timing. Consumers wait on ref(k).ready as for any upload.
    // Not during a batch. Rethrows a read failure after dropping the failed swaps.
    void commit_tokens(int n);

    // Strata's learned profile (rank_learned_profile): VRAM experts first, then by the usage
    // counted over the session (heat, before each decay, plus the current counts), then by
    // prior, then by index. Every (layer, expert) pair; write it with write_expert_profile.
    std::vector<std::pair<int, int>> learned_profile(const std::vector<std::pair<int, int>>& prior) const;

    StoreStats stats() const;
    // Tier membership without touching LRU order (tests, stats).
    bool in_vram(int layer, int expert) const;
    bool in_ram(int layer, int expert) const;
    bool in_profile(int layer, int expert) const;   // a profile expert (in its slot or in VRAM)
    // VRAM membership of every pair, [n_layers][n_experts], 1 = in VRAM (Q4X_ROUTE_PRIOR).
    std::vector<uint8_t> vram_resident() const;

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

} // namespace nt::moe
